"""Same-size multimodal embedding model zoo: frozen vs. identical-recipe LoRA on the 2025 CMF catalog.

Every model is evaluated on the same physical-cluster split (train/val/test from ``build_catalog_splits``),
with the same query views, the same image views, and — when LoRA is enabled — the same training recipe
(rank, alpha, layer fraction, loss, temperature, optimizer, schedule, early stopping, seeds). This keeps
"model A beats model B" and "LoRA helps model A" claims comparable.

Heavy ML imports (torch, transformers, PIL) are lazy; outputs must reside outside the repository.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import math
import re
import sys
import time
from pathlib import Path
from random import Random
from statistics import mean, pstdev
from typing import Any

from cmf.adapters.audit_v2 import summarize_facet_majority_vs_knn
from cmf.adapters.finetune import (
    _SENT_SPLIT_V2_RE,
    _import_torch,
    _save_outside_json,
    _select_device,
    build_multi_view_queries,
    create_lora_linear_class,
    evaluate_cross_modal_comprehensive,
    paired_bootstrap_significance,
)
from cmf.evidence import discover_default_workbook, load_evidence_cards
from cmf.properties import extract_specimen_properties
from cmf.splits import DEFAULT_CATALOG, build_catalog_splits
from cmf.workbook import read_image_bytes

EG2_QUERY_PREFIX = "task: search result | query: "
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "out_proj")
_LAYER_RE = re.compile(r"^(?P<prefix>.*?\.layers\.)(?P<idx>\d+)\.")

# key -> (hf id, family, params label, license, lora_supported)
MODEL_REGISTRY: dict[str, dict[str, Any]] = {
    "eg2": {"id": "google/embeddinggemma-2", "family": "eg2", "params": "~0.44B (text 270M + vision 170M)", "license": "apache-2.0", "lora": True},
    "siglip2-base": {"id": "google/siglip2-base-patch16-256", "family": "siglip", "params": "0.38B", "license": "apache-2.0", "lora": True},
    "siglip2-so400m": {"id": "google/siglip2-so400m-patch14-384", "family": "siglip", "params": "1.14B", "license": "apache-2.0", "lora": True},
    "clip-ko": {"id": "Bingsu/clip-vit-large-patch14-ko", "family": "clip", "params": "0.43B", "license": "mit", "lora": True},
    "jina-clip-v2": {"id": "jinaai/jina-clip-v2", "family": "jina", "params": "0.87B", "license": "cc-by-nc-4.0", "lora": False},
}


def _first_sentence(text: str) -> str:
    sents = [s.strip() for s in _SENT_SPLIT_V2_RE.split(text) if len(s.strip()) >= 8]
    return sents[0] if sents else text


def _as_features(out: Any) -> Any:
    """transformers may return a tensor or a ModelOutput from get_*_features."""
    if hasattr(out, "dim"):
        return out
    for attr in ("text_embeds", "image_embeds", "pooler_output"):
        val = getattr(out, attr, None)
        if val is not None:
            return val
    raise TypeError(f"Cannot extract features from {type(out)!r}")


class _Backend:
    """Minimal dual-encoder interface: normalized [B, D] text/image features, optionally with grad."""

    key: str
    text_max_tokens: int

    def __init__(self, key: str, dev: str, *, local_files_only: bool) -> None:
        self.key = key
        self.spec = MODEL_REGISTRY[key]
        self.dev = dev
        self.local_files_only = local_files_only
        self.torch = _import_torch()

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer(text)["input_ids"])  # type: ignore[attr-defined]

    def parameters(self) -> Any:
        return self.model.parameters()  # type: ignore[attr-defined]

    def train(self, flag: bool = True) -> None:
        self.model.train(flag)  # type: ignore[attr-defined]


class EG2Backend(_Backend):
    text_max_tokens = 512

    def __init__(self, key: str, dev: str, *, local_files_only: bool) -> None:
        super().__init__(key, dev, local_files_only=local_files_only)
        import transformers  # type: ignore[import-not-found]

        mid = self.spec["id"]
        cfg = transformers.AutoConfig.from_pretrained(mid, local_files_only=local_files_only, audio_config=None)
        self.proc = transformers.AutoProcessor.from_pretrained(mid, local_files_only=local_files_only)
        self.tokenizer = self.proc.tokenizer
        self.model = transformers.AutoModel.from_pretrained(
            mid, config=cfg, dtype=self.torch.bfloat16, local_files_only=local_files_only
        ).to(dev)
        if hasattr(self.model.config, "use_cache"):
            self.model.config.use_cache = False
        self.img_tok = getattr(self.proc, "image_token", "<|image|>")

    def _pool(self, inp: Any) -> Any:
        F = self.torch.nn.functional
        h = self.model(**inp).last_hidden_state.float()
        m = inp["attention_mask"].unsqueeze(-1).expand(h.size()).float()
        return F.normalize((h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9), p=2, dim=-1)

    def encode_text(self, texts: Sequence[str]) -> Any:
        inp = self.proc(
            text=[EG2_QUERY_PREFIX + t for t in texts],
            padding=True,
            truncation=True,
            max_length=self.text_max_tokens,
            return_tensors="pt",
        ).to(self.dev)
        return self._pool(inp)

    def encode_image(self, images: Sequence[Any]) -> Any:
        inp = self.proc(text=[self.img_tok for _ in images], images=[[im] for im in images], padding=True, return_tensors="pt").to(self.dev)
        return self._pool(inp)


class ClipLikeBackend(_Backend):
    """SigLIP2 / CLIP via AutoModel.get_text_features / get_image_features."""

    def __init__(self, key: str, dev: str, *, local_files_only: bool) -> None:
        super().__init__(key, dev, local_files_only=local_files_only)
        import transformers  # type: ignore[import-not-found]

        mid = self.spec["id"]
        self.proc = transformers.AutoProcessor.from_pretrained(mid, local_files_only=local_files_only)
        self.tokenizer = self.proc.tokenizer
        self.model = transformers.AutoModel.from_pretrained(mid, dtype=self.torch.bfloat16, local_files_only=local_files_only).to(dev)
        self.is_siglip = self.spec["family"] == "siglip"
        # SigLIP was trained with max_length padding at 64 tokens; CLIP uses 77 positions.
        self.text_max_tokens = 64 if self.is_siglip else 77

    def encode_text(self, texts: Sequence[str]) -> Any:
        F = self.torch.nn.functional
        inp = self.proc(
            text=list(texts),
            padding="max_length" if self.is_siglip else True,
            truncation=True,
            max_length=self.text_max_tokens,
            return_tensors="pt",
        ).to(self.dev)
        kwargs = {"input_ids": inp["input_ids"]}
        if "attention_mask" in inp and not self.is_siglip:
            kwargs["attention_mask"] = inp["attention_mask"]
        return F.normalize(_as_features(self.model.get_text_features(**kwargs)).float(), p=2, dim=-1)

    def encode_image(self, images: Sequence[Any]) -> Any:
        F = self.torch.nn.functional
        inp = self.proc(images=list(images), return_tensors="pt").to(self.dev)
        pix = inp["pixel_values"].to(self.torch.bfloat16)
        return F.normalize(_as_features(self.model.get_image_features(pixel_values=pix)).float(), p=2, dim=-1)


class JinaClipBackend(_Backend):
    """jina-clip-v2 via its remote-code encode_* helpers (frozen only, CC-BY-NC)."""

    text_max_tokens = 512

    def __init__(self, key: str, dev: str, *, local_files_only: bool) -> None:
        super().__init__(key, dev, local_files_only=local_files_only)
        import transformers  # type: ignore[import-not-found]

        mid = self.spec["id"]
        self.model = transformers.AutoModel.from_pretrained(mid, trust_remote_code=True, local_files_only=local_files_only).to(dev)
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(mid, trust_remote_code=True, local_files_only=local_files_only)

    def encode_text(self, texts: Sequence[str]) -> Any:
        F = self.torch.nn.functional
        tr = [self.tokenizer.decode(self.tokenizer(t, truncation=True, max_length=self.text_max_tokens, add_special_tokens=False)["input_ids"]) for t in texts]
        vec = self.model.encode_text(tr, task="retrieval.query", convert_to_tensor=True)
        return F.normalize(vec.float().to(self.dev), p=2, dim=-1)

    def encode_image(self, images: Sequence[Any]) -> Any:
        F = self.torch.nn.functional
        vec = self.model.encode_image(list(images), convert_to_tensor=True)
        return F.normalize(vec.float().to(self.dev), p=2, dim=-1)


def load_backend(key: str, dev: str, *, local_files_only: bool = True) -> _Backend:
    family = MODEL_REGISTRY[key]["family"]
    if family == "eg2":
        return EG2Backend(key, dev, local_files_only=local_files_only)
    if family in ("siglip", "clip"):
        return ClipLikeBackend(key, dev, local_files_only=local_files_only)
    if family == "jina":
        return JinaClipBackend(key, dev, local_files_only=local_files_only)
    raise ValueError(f"Unknown model family: {family}")


def inject_tower_fraction_lora(
    model: Any,
    torch: Any,
    *,
    fraction: float = 0.25,
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.05,
) -> dict[str, Any]:
    """Wrap attention projections in the last ``fraction`` of every layer stack (text and vision towers alike)."""
    LoRALinear = create_lora_linear_class(torch)
    for p in model.parameters():
        p.requires_grad = False
    depth: dict[str, int] = {}
    for name, _ in model.named_modules():
        m = _LAYER_RE.match(name + ".")
        if m:
            depth[m["prefix"]] = max(depth.get(m["prefix"], 0), int(m["idx"]) + 1)
    cutoff = {pfx: n - max(1, math.ceil(n * fraction)) for pfx, n in depth.items()}

    targets: list[tuple[Any, str, Any]] = []
    for name, child in model.named_modules():
        if not isinstance(child, torch.nn.Linear) or name.rsplit(".", 1)[-1] not in LORA_TARGETS:
            continue
        m = _LAYER_RE.match(name)
        if not m or int(m["idx"]) < cutoff.get(m["prefix"], 10**9):
            continue
        parent = model
        parts = name.split(".")
        for part in parts[:-1]:
            parent = parent[int(part)] if part.isdigit() else getattr(parent, part)
        targets.append((parent, parts[-1], child))
    for parent, attr, lin in targets:
        setattr(parent, attr, LoRALinear(lin, rank=rank, alpha=alpha, dropout=dropout))
    return {
        "stacks": {pfx: {"layers": depth[pfx], "lora_from": cutoff[pfx]} for pfx in sorted(depth)},
        "modules": len(targets),
    }


def _load_catalog(catalog_dir: Path, workbook_path: Path | None) -> dict[str, Any]:
    from cmf.adapters.vision_repr import extract_cmf_image_views

    cat = catalog_dir.expanduser()
    wb = workbook_path.expanduser() if workbook_path else discover_default_workbook(cat)
    if wb is None:
        raise ValueError("Model zoo requires the verified 2025 workbook (.xlsx).")
    cards = load_evidence_cards(cat, workbook_path=wb)
    spec_map = build_catalog_splits(cat, workbook_path=wb)["specimen_splits"]
    members: dict[str, list[str]] = {}
    for sid in sorted(cards):
        members.setdefault(cards[sid].physical_cluster_id or sid, []).append(sid)
    cids = sorted(c for c, ms in members.items() if cards[ms[0]].image_ref is not None)
    rep = {c: members[c][0] for c in cids}
    views: dict[str, dict[str, Any]] = {}
    for c in cids:
        raw = read_image_bytes(wb, cards[rep[c]].image_ref.target)  # type: ignore[union-attr]
        v = extract_cmf_image_views(raw)
        views[c] = {"global": v["global"], "foreground": v["foreground"], "center_crop": v["center_crop"]}
    split = {s: [c for c in cids if spec_map.get(rep[c], "train") == s] for s in ("train", "val", "test")}
    if set(split["train"]) & set(split["test"]) or set(split["train"]) & set(split["val"]) or set(split["val"]) & set(split["test"]):
        raise RuntimeError("Physical cluster leakage detected between splits.")
    return {
        "cards": cards,
        "cids": cids,
        "rep": rep,
        "views": views,
        "split": split,
        "profiles": {c: extract_specimen_properties(cards[rep[c]]) for c in cids},
    }


def _encode_all(backend: _Backend, cids: Sequence[str], data: Mapping[str, Any], *, kind: str, mode: str = "full", bs: int = 16) -> dict[str, list[float]]:
    torch = backend.torch
    backend.train(False)
    out: dict[str, list[float]] = {}
    with torch.no_grad():
        for start in range(0, len(cids), bs):
            ch = list(cids[start : start + bs])
            if kind == "text":
                texts = [str(data["cards"][data["rep"][c]].affective_text or "") for c in ch]
                if mode == "first_sentence":
                    texts = [_first_sentence(t) for t in texts]
                vec = backend.encode_text(texts)
            else:
                view = "global" if mode == "full" else mode
                vec = backend.encode_image([data["views"][c][view] for c in ch])
            for c, v in zip(ch, vec.float().cpu().tolist()):
                out[c] = [float(x) for x in v]
    return out


def _eval_suite(backend: _Backend, data: Mapping[str, Any], *, query_cids: Sequence[str], pools: Mapping[str, Sequence[str]]) -> dict[str, Any]:
    imgs = _encode_all(backend, data["cids"], data, kind="image", mode="global")
    dim = len(next(iter(imgs.values())))
    res: dict[str, Any] = {}
    for mode in ("full", "first_sentence"):
        q = _encode_all(backend, query_cids, data, kind="text", mode=mode)
        for pool_name, pool in pools.items():
            m = evaluate_cross_modal_comprehensive(
                query_cids, pool, q, imgs, cards=data["cards"], rep_sid_by_cid=data["rep"], profiles_by_cid=data["profiles"], dim=dim
            )
            m.pop("per_query_r5", None)
            m.pop("per_query_compat_ndcg5", None)
            res[f"{pool_name}/{mode}"] = m
    return res


def _strip(res: Mapping[str, Any]) -> dict[str, Any]:
    return {k: {kk: vv for kk, vv in v.items() if not kk.startswith("per_query")} for k, v in res.items()}


def train_lora(
    backend: _Backend,
    data: Mapping[str, Any],
    *,
    seed: int,
    fraction: float = 0.25,
    rank: int = 8,
    alpha: float = 16.0,
    lr: float = 1e-4,
    epochs: int = 10,
    passes_per_epoch: int = 2,
    batch_size: int = 16,
    temperature: float = 0.05,
    patience: int = 3,
) -> dict[str, Any]:
    """Identical recipe for every model: symmetric InfoNCE, multi-view text + image views, val-MRR early stop."""
    torch = backend.torch
    F = torch.nn.functional
    torch.manual_seed(seed)
    rng = Random(seed)
    tr, va = data["split"]["train"], data["split"]["val"]
    inj = inject_tower_fraction_lora(backend.model, torch, fraction=fraction, rank=rank, alpha=alpha)  # type: ignore[attr-defined]
    trainable = [p for p in backend.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in backend.parameters())
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-2)
    text_views = {c: [t for _, t in build_multi_view_queries(data["cards"][data["rep"][c]])] or [""] for c in tr}
    img_views = ("global", "foreground", "center_crop")

    def _val_mrr() -> float:
        q = _encode_all(backend, va, data, kind="text")
        i = _encode_all(backend, va, data, kind="image")
        return float(evaluate_cross_modal_comprehensive(va, va, q, i, dim=len(next(iter(i.values()))))["mrr"])

    best = _val_mrr()
    history = [{"epoch": 0, "loss": 0.0, "val_mrr": round(best, 4)}]
    best_state = {k: v.detach().cpu().clone() for k, v in backend.model.state_dict().items() if "lora_" in k}  # type: ignore[attr-defined]
    best_epoch, stale = 0, 0
    steps_per_epoch = passes_per_epoch * max(1, len(tr) // batch_size)
    total = epochs * steps_per_epoch
    warm = max(1, total // 10)
    step = 0
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        backend.train(True)
        losses: list[float] = []
        for _ in range(passes_per_epoch):
            order = list(tr)
            rng.shuffle(order)
            for s in range(0, len(order) - 1, batch_size):
                ch = order[s : s + batch_size]
                if len(ch) < 2:
                    continue
                sc = (step + 1) / warm if step < warm else 0.1 + 0.45 * (1 + math.cos(math.pi * min(1.0, (step - warm) / max(1, total - warm))))
                for g in opt.param_groups:
                    g["lr"] = lr * sc
                texts = [text_views[c][0] if rng.random() < 0.5 else rng.choice(text_views[c]) for c in ch]
                imgs = [data["views"][c][rng.choice(img_views)] for c in ch]
                q = backend.encode_text(texts)
                p = backend.encode_image(imgs)
                logits = (q @ p.T) / temperature
                tgt = torch.arange(len(ch), device=logits.device)
                loss = 0.5 * (F.cross_entropy(logits, tgt) + F.cross_entropy(logits.T, tgt))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                losses.append(float(loss.detach().cpu()))
                step += 1
        vm = _val_mrr()
        history.append({"epoch": ep, "loss": round(mean(losses), 4) if losses else 0.0, "val_mrr": round(vm, 4)})
        print(f"[zoo {backend.key} seed={seed}] ep {ep} loss={history[-1]['loss']:.4f} val_mrr={vm:.4f} {time.perf_counter() - t0:.0f}s", file=sys.stderr, flush=True)
        if vm > best + 1e-4:
            best, best_epoch, stale = vm, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in backend.model.state_dict().items() if "lora_" in k}  # type: ignore[attr-defined]
        else:
            stale += 1
            if stale >= patience:
                break
    sd = backend.model.state_dict()  # type: ignore[attr-defined]
    for k, v in best_state.items():
        sd[k].copy_(v.to(sd[k].device))
    return {
        "seed": seed,
        "lora": inj,
        "trainable_params": n_train,
        "trainable_pct": round(100.0 * n_train / max(1, n_total), 4),
        "best_epoch": best_epoch,
        "best_val_mrr": round(best, 4),
        "history": history,
        "train_seconds": round(time.perf_counter() - t0, 1),
    }


def run_model_zoo(
    *,
    models: Sequence[str],
    seeds: Sequence[int] = (2025, 2026, 2027),
    lora: bool = True,
    catalog_dir: Path = DEFAULT_CATALOG,
    workbook_path: Path | None = None,
    device: str = "auto",
    local_files_only: bool = True,
    out_path: Path | None = None,
    bootstrap: int = 5000,
) -> dict[str, Any]:
    torch = _import_torch()
    dev = _select_device(torch, device)
    data = _load_catalog(catalog_dir, workbook_path)
    te, all_cids = data["split"]["test"], data["cids"]
    report: dict[str, Any] = {
        "mode": "model_zoo_v1",
        "device": dev,
        "torch": torch.__version__,
        "clusters": {k: len(v) for k, v in data["split"].items()} | {"all": len(all_cids)},
        "recipe": {
            "lora_fraction_of_layers": 0.25, "rank": 8, "alpha": 16.0, "lr": 1e-4, "epochs_max": 10, "passes_per_epoch": 2,
            "batch_size": 16, "temperature": 0.05, "loss": "symmetric_infonce", "early_stop": "val_mrr patience 3",
            "train_text_views": "full 50% / random multi-view 50%", "train_image_views": "global|foreground|center_crop", "eval_image_view": "global",
        },
        "models": {},
    }

    def _flush() -> None:
        if out_path is not None:
            _save_outside_json(out_path, report)

    for key in models:
        spec = MODEL_REGISTRY[key]
        entry: dict[str, Any] = {"hf_id": spec["id"], "params": spec["params"], "license": spec["license"]}
        try:
            backend = load_backend(key, dev, local_files_only=local_files_only)
            entry["text_max_tokens"] = backend.text_max_tokens
            lens = [backend.count_tokens(str(data["cards"][data["rep"][c]].affective_text or "")) for c in all_cids]
            entry["query_tokens"] = {"median": sorted(lens)[len(lens) // 2], "truncated_share": round(sum(n > backend.text_max_tokens for n in lens) / len(lens), 4)}
            t0 = time.perf_counter()
            frozen_full = _eval_suite(backend, data, query_cids=all_cids, pools={"full182": all_cids})
            frozen_test = _eval_suite(backend, data, query_cids=te, pools={"unseen36": te, "full182": all_cids})
            img_by_sid = {data["rep"][c]: v for c, v in _encode_all(backend, all_cids, data, kind="image").items()}
            entry["frozen"] = {
                "zero_shot_all182": _strip(frozen_full),
                "test36": _strip(frozen_test),
                "vision_knn_purity": summarize_facet_majority_vs_knn(data["cards"], [data["rep"][c] for c in all_cids], img_by_sid),
                "eval_seconds": round(time.perf_counter() - t0, 1),
            }
            frozen_rr = frozen_test["unseen36/full"]["per_query_rr"]
            del backend
            torch.cuda.empty_cache() if dev == "cuda" else None
            _flush()

            if lora and spec["lora"]:
                runs, rr_by_seed = [], []
                for seed in seeds:
                    backend = load_backend(key, dev, local_files_only=local_files_only)
                    info = train_lora(backend, data, seed=seed)
                    res = _eval_suite(backend, data, query_cids=te, pools={"unseen36": te, "full182": all_cids})
                    rr_by_seed.append(res["unseen36/full"]["per_query_rr"])
                    info["test36"] = _strip(res)
                    runs.append(info)
                    del backend
                    torch.cuda.empty_cache() if dev == "cuda" else None
                    entry["lora_runs"] = runs
                    _flush()
                agg: dict[str, Any] = {}
                for cell in runs[0]["test36"]:
                    agg[cell] = {
                        m: {"mean": round(mean(r["test36"][cell][m] for r in runs), 4), "sd": round(pstdev(r["test36"][cell][m] for r in runs), 4)}
                        for m in ("recall1", "recall5", "recall10", "mrr")
                    }
                seed_mean_rr = [mean(col) for col in zip(*rr_by_seed)]
                entry["lora_summary"] = {
                    "seeds": list(seeds),
                    "test36": agg,
                    "unseen36_full_mrr_vs_frozen": paired_bootstrap_significance(frozen_rr, seed_mean_rr, n_resamples=bootstrap),
                }
        except Exception as exc:  # keep going: one broken model must not sink the comparison
            entry["error"] = f"{type(exc).__name__}: {exc}"[:500]
            print(f"[zoo {key}] ERROR {entry['error']}", file=sys.stderr, flush=True)
        report["models"][key] = entry
        _flush()
    return report


# ---------------------------------------------------------------------------
# Shortcut / fairness probe
# ---------------------------------------------------------------------------

# Surface colour and material vocabulary in Korean catalog prose (longest first so compounds win).
COLOR_WORDS = tuple(sorted({
    "화이트", "흰색", "하얀", "블랙", "검정", "검은", "그레이", "회색", "베이지", "브라운", "갈색", "레드", "빨간", "빨강",
    "블루", "파란", "파랑", "네이비", "그린", "초록", "녹색", "옐로우", "노란", "노랑", "핑크", "분홍", "퍼플", "보라",
    "오렌지", "주황", "실버", "은색", "골드", "금색", "아이보리", "카키", "민트", "크림", "차콜", "투명", "반투명",
    "펄", "로즈", "버건디", "올리브", "샴페인", "브론즈", "구리", "코퍼", "무채색", "파스텔", "다크", "라이트",
}, key=len, reverse=True))
MATERIAL_WORDS = tuple(sorted({
    "플라스틱", "금속", "메탈", "알루미늄", "스테인리스", "스틸", "티타늄", "가죽", "레더", "패브릭", "섬유", "직물",
    "우드", "나무", "원목", "목재", "고무", "러버", "실리콘", "세라믹", "도자기", "유리", "글라스", "석재", "대리석",
    "콘크리트", "종이", "코르크", "대나무", "니트", "린넨", "스웨이드", "아크릴", "폴리카보네이트", "나일론",
}, key=len, reverse=True))


def lexical_probe_variants(text: str) -> dict[str, str]:
    """Return {'color_material_only', 'masked'} variants of an affective description."""
    found: list[str] = []
    masked = text
    for w in (*COLOR_WORDS, *MATERIAL_WORDS):
        if w in masked:
            found.extend([w] * masked.count(w))
            masked = masked.replace(w, " ")
    return {"color_material_only": " ".join(found) or "소재", "masked": re.sub(r"\s+", " ", masked).strip()}


def _chunk_mean_encode(backend: _Backend, texts: Sequence[str]) -> Any:
    """Encode long texts as the renormalized mean of sentence-group chunks that fit the token limit."""
    torch = backend.torch
    F = torch.nn.functional
    outs = []
    for t in texts:
        sents = [s.strip() for s in _SENT_SPLIT_V2_RE.split(t) if s.strip()] or [t]
        chunks: list[str] = []
        cur = ""
        for s in sents:
            cand = f"{cur} {s}".strip()
            if cur and backend.count_tokens(cand) > backend.text_max_tokens:
                chunks.append(cur)
                cur = s
            else:
                cur = cand
        if cur:
            chunks.append(cur)
        v = backend.encode_text(chunks).float().mean(dim=0, keepdim=True)
        outs.append(F.normalize(v, p=2, dim=-1))
    return torch.cat(outs, dim=0)


def _probe_eval(backend: _Backend, data: Mapping[str, Any], query_cids: Sequence[str], pool: Sequence[str], imgs: Mapping[str, Any]) -> dict[str, Any]:
    torch = backend.torch
    texts = {c: str(data["cards"][data["rep"][c]].affective_text or "") for c in query_cids}
    variants: dict[str, dict[str, str]] = {
        "full": texts,
        "color_material_only": {c: lexical_probe_variants(t)["color_material_only"] for c, t in texts.items()},
        "masked": {c: lexical_probe_variants(t)["masked"] for c, t in texts.items()},
    }
    out: dict[str, Any] = {}
    backend.train(False)
    dim = len(next(iter(imgs.values())))

    def enc(tmap: Mapping[str, str], chunked: bool = False) -> dict[str, list[float]]:
        res: dict[str, list[float]] = {}
        with torch.no_grad():
            for s in range(0, len(query_cids), 16):
                ch = list(query_cids[s : s + 16])
                vec = _chunk_mean_encode(backend, [tmap[c] for c in ch]) if chunked else backend.encode_text([tmap[c] for c in ch])
                for c, v in zip(ch, vec.float().cpu().tolist()):
                    res[c] = [float(x) for x in v]
        return res

    for name, tmap in variants.items():
        out[name] = evaluate_cross_modal_comprehensive(query_cids, pool, enc(tmap), imgs, dim=dim)
    if backend.spec["family"] == "eg2":
        keep = backend.text_max_tokens
        backend.text_max_tokens = 64
        out["eg2_64_tokens"] = evaluate_cross_modal_comprehensive(query_cids, pool, enc(texts), imgs, dim=dim)
        backend.text_max_tokens = keep
    else:
        out["chunk_mean"] = evaluate_cross_modal_comprehensive(query_cids, pool, enc(texts, chunked=True), imgs, dim=dim)
    base_rr = out["full"]["per_query_rr"]
    for name, m in list(out.items()):
        m.pop("per_query_r5", None)
        m.pop("per_query_compat_ndcg5", None)
        if name != "full":
            m["vs_full_mrr"] = paired_bootstrap_significance(base_rr, m["per_query_rr"], n_resamples=2000)
    return out


def run_shortcut_probe(
    *,
    models: Sequence[str],
    catalog_dir: Path = DEFAULT_CATALOG,
    workbook_path: Path | None = None,
    device: str = "auto",
    local_files_only: bool = True,
    out_path: Path,
    lora_kfold_seed: int | None = 2025,
) -> dict[str, Any]:
    """Frozen (all 182 queries, 182 pool) lexical-shortcut and token-fairness probe; optionally EG2 LoRA per fold."""
    torch = _import_torch()
    dev = _select_device(torch, device)
    data = _load_catalog(catalog_dir, workbook_path)
    all_cids = data["cids"]
    cov = [lexical_probe_variants(str(data["cards"][data["rep"][c]].affective_text or "")) for c in all_cids]
    report: dict[str, Any] = {
        "mode": "shortcut_probe_v1",
        "lexicon": {"color_words": len(COLOR_WORDS), "material_words": len(MATERIAL_WORDS)},
        "queries_with_any_color_or_material_word": sum(v["color_material_only"] != "소재" for v in cov),
        "models": {},
    }
    for key in models:
        backend = load_backend(key, dev, local_files_only=local_files_only)
        imgs = _encode_all(backend, all_cids, data, kind="image")
        report["models"][key] = {"frozen_all182": {k: _strip({k: v})[k] for k, v in _probe_eval(backend, data, all_cids, all_cids, imgs).items()}}
        del backend
        torch.cuda.empty_cache() if dev == "cuda" else None
        _save_outside_json(out_path, report)
    if lora_kfold_seed is not None and "eg2" in models:
        cat_by_cid = {c: str(data["cards"][data["rep"][c]].category or "") for c in all_cids}
        folds = build_group_folds(all_cids, cat_by_cid, k=5)
        per_variant_rr: dict[str, dict[str, float]] = {}
        for i in range(len(folds)):
            fdata = dict(data)
            fdata["split"] = fold_split(folds, i)
            backend = load_backend("eg2", dev, local_files_only=local_files_only)
            train_lora(backend, fdata, seed=lora_kfold_seed)
            imgs = _encode_all(backend, all_cids, fdata, kind="image")
            res = _probe_eval(backend, fdata, folds[i], all_cids, imgs)
            for name, m in res.items():
                per_variant_rr.setdefault(name, {}).update(dict(zip(folds[i], m["per_query_rr"])))
            del backend
            torch.cuda.empty_cache() if dev == "cuda" else None
            print(f"[probe] eg2 LoRA fold {i} done", file=sys.stderr, flush=True)
        order = [c for f in folds for c in f]
        full = [per_variant_rr["full"][c] for c in order]
        report["eg2_lora_kfold_pool182"] = {
            name: {
                "mrr": round(mean(rr[c] for c in order), 4),
                "r1": round(mean(_rr_to_r1(rr[c]) for c in order), 4),
                **({"vs_full_mrr": paired_bootstrap_significance(full, [rr[c] for c in order], n_resamples=2000)} if name != "full" else {}),
            }
            for name, rr in per_variant_rr.items()
        }
        _save_outside_json(out_path, report)
    return report


def build_group_folds(cids: Sequence[str], category_by_cid: Mapping[str, str], *, k: int = 5, seed: int = 2025) -> list[list[str]]:
    """Category-stratified group folds over physical clusters (same assignment as ``ablation_v2`` Stage 4B)."""
    by_cat: dict[str, list[str]] = {}
    for c in cids:
        by_cat.setdefault(category_by_cid[c], []).append(c)
    folds: list[list[str]] = [[] for _ in range(k)]
    for cat in sorted(by_cat):
        lst = sorted(by_cat[cat])
        Random(seed).shuffle(lst)
        for i, c in enumerate(lst):
            folds[i % k].append(c)
    return [sorted(f) for f in folds]


def fold_split(folds: Sequence[Sequence[str]], i: int) -> dict[str, list[str]]:
    """Fold i is test, fold i+1 is validation (early stopping only), the rest is train."""
    k = len(folds)
    te, va = list(folds[i]), list(folds[(i + 1) % k])
    tr = sorted(c for j in range(k) if j not in (i, (i + 1) % k) for c in folds[j])
    if set(tr) & set(te) or set(tr) & set(va) or set(va) & set(te):
        raise RuntimeError("Physical cluster leakage detected between fold splits.")
    return {"train": tr, "val": va, "test": te}


def run_model_zoo_kfold(
    *,
    models: Sequence[str],
    seeds: Sequence[int] = (2025, 2026, 2027),
    k: int = 5,
    catalog_dir: Path = DEFAULT_CATALOG,
    workbook_path: Path | None = None,
    device: str = "auto",
    local_files_only: bool = True,
    out_path: Path,
    bootstrap: int = 5000,
) -> dict[str, Any]:
    """Group k-fold version of the comparison: every cluster is a test query exactly once per model.

    Resumable: finished (model, fold, seed) cells already in ``out_path`` are skipped.
    Pooled per-query reciprocal ranks (seed-averaged, keyed by cluster) support paired
    frozen-vs-LoRA and model-vs-model bootstrap tests over all clusters.
    """
    import json

    torch = _import_torch()
    dev = _select_device(torch, device)
    data = _load_catalog(catalog_dir, workbook_path)
    all_cids = data["cids"]
    cat_by_cid = {c: str(data["cards"][data["rep"][c]].category or "") for c in all_cids}
    folds = build_group_folds(all_cids, cat_by_cid, k=k)
    report: dict[str, Any] = {}
    if out_path.exists():
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            if prev.get("mode") == "model_zoo_kfold_v1" and prev.get("folds") == folds:
                report = prev
        except (OSError, ValueError):
            report = {}
    if not report:
        report = {
            "mode": "model_zoo_kfold_v1",
            "device": dev,
            "torch": torch.__version__,
            "k": k,
            "seeds": list(seeds),
            "folds": folds,
            "fold_sizes": [len(f) for f in folds],
            "protocol": "category-stratified group k-fold over physical clusters; fold i test, fold i+1 val (early stop only), rest train; recipe fixed a priori (no test-set tuning)",
            "models": {},
        }

    def _flush() -> None:
        _save_outside_json(out_path, report)

    for key in models:
        spec = MODEL_REGISTRY[key]
        entry = report["models"].setdefault(key, {"hf_id": spec["id"], "license": spec["license"], "frozen": {}, "lora": {}})
        try:
            if not entry["frozen"]:
                backend = load_backend(key, dev, local_files_only=local_files_only)
                entry["text_max_tokens"] = backend.text_max_tokens
                for i, f in enumerate(folds):
                    res = _eval_suite(backend, data, query_cids=f, pools={"fold": f, "full182": all_cids})
                    entry["frozen"][str(i)] = {
                        "metrics": _strip(res),
                        "rr_full_fold": dict(zip(f, res["fold/full"]["per_query_rr"])),
                        "rr_full_182": dict(zip(f, res["full182/full"]["per_query_rr"])),
                    }
                del backend
                torch.cuda.empty_cache() if dev == "cuda" else None
                _flush()
            if not spec["lora"]:
                continue
            for i in range(k):
                for seed in seeds:
                    cell = f"{i}/{seed}"
                    if cell in entry["lora"]:
                        continue
                    fdata = dict(data)
                    fdata["split"] = fold_split(folds, i)
                    backend = load_backend(key, dev, local_files_only=local_files_only)
                    info = train_lora(backend, fdata, seed=seed)
                    te = fdata["split"]["test"]
                    res = _eval_suite(backend, fdata, query_cids=te, pools={"fold": te, "full182": all_cids})
                    info.pop("history", None)
                    info["metrics"] = _strip(res)
                    info["rr_full_fold"] = dict(zip(te, res["fold/full"]["per_query_rr"]))
                    info["rr_full_182"] = dict(zip(te, res["full182/full"]["per_query_rr"]))
                    entry["lora"][cell] = info
                    print(f"[zoo-kfold {key}] fold {i} seed {seed}: fold-pool MRR {res['fold/full']['mrr']:.4f}", file=sys.stderr, flush=True)
                    del backend
                    torch.cuda.empty_cache() if dev == "cuda" else None
                    _flush()
        except Exception as exc:
            entry["error"] = f"{type(exc).__name__}: {exc}"[:500]
            print(f"[zoo-kfold {key}] ERROR {entry['error']}", file=sys.stderr, flush=True)
        _flush()

    report["summary"] = summarize_kfold(report, bootstrap=bootstrap)
    _flush()
    return report


def _rr_to_r1(rr: float) -> float:
    return 1.0 if rr >= 0.999 else 0.0


def hierarchical_bootstrap(
    a_by_seed: Sequence[Sequence[float]],
    b_by_seed: Sequence[Sequence[float]],
    *,
    n_resamples: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Two-level bootstrap of mean(b - a): resample query clusters, then seeds of each side independently.

    ``a_by_seed`` / ``b_by_seed`` are lists (one per seed; a frozen model is a single "seed") of per-cluster
    scores in the same cluster order. Captures both query sampling and training-seed variance.
    """
    n = len(a_by_seed[0])
    if any(len(r) != n for r in (*a_by_seed, *b_by_seed)):
        raise ValueError("all score rows must share the same cluster order and length")
    rng = Random(seed)
    obs = mean(mean(col) for col in zip(*b_by_seed)) - mean(mean(col) for col in zip(*a_by_seed))
    boots: list[float] = []
    for _ in range(n_resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        sa = [a_by_seed[rng.randrange(len(a_by_seed))] for _ in a_by_seed]
        sb = [b_by_seed[rng.randrange(len(b_by_seed))] for _ in b_by_seed]
        boots.append(mean(mean(r[i] for r in sb) - mean(r[i] for r in sa) for i in idx))
    boots.sort()
    lo, hi = boots[int(0.025 * (n_resamples - 1))], boots[int(0.975 * (n_resamples - 1))]
    tail = sum(1 for m in boots if (m <= 0.0 if obs >= 0 else m >= 0.0))
    p = min(1.0, max(1.0 / (n_resamples + 1), 2.0 * tail / n_resamples))
    return {"n_clusters": n, "seeds": [len(a_by_seed), len(b_by_seed)], "delta_mean": round(obs, 4), "ci95_low": round(lo, 4), "ci95_high": round(hi, 4), "p_value": round(p, 6)}


def holm_adjust(pvals: Mapping[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    out: dict[str, float] = {}
    running = 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (len(items) - i) * p))
        out[k] = round(running, 6)
    return out


def summarize_kfold(report: Mapping[str, Any], *, bootstrap: int = 5000) -> dict[str, Any]:
    """Pooled (all clusters) and per-fold summaries + paired bootstrap tests. Stdlib-only."""
    folds: list[list[str]] = report["folds"]
    order = [c for f in folds for c in f]
    seeds = [str(s) for s in report["seeds"]]
    out: dict[str, Any] = {"pools": {}, "model_vs_model": {}}
    pooled: dict[str, dict[str, dict[str, list[float]]]] = {}
    for pool in ("fold", "182"):
        key_rr = "rr_full_fold" if pool == "fold" else "rr_full_182"
        pooled[pool] = {}
        rows: dict[str, Any] = {}
        for m, e in report["models"].items():
            fr = e.get("frozen") or {}
            if len(fr) != len(folds):
                continue
            frozen_rr = {c: v for i in fr for c, v in fr[i][key_rr].items()}
            row: dict[str, Any] = {"n": len(frozen_rr)}
            row["frozen"] = {"mrr": round(mean(frozen_rr[c] for c in order), 4), "r1": round(mean(_rr_to_r1(frozen_rr[c]) for c in order), 4)}
            per_fold_frozen = [mean(fr[str(i)][key_rr][c] for c in folds[i]) for i in range(len(folds))]
            row["frozen"]["fold_mrr_mean_sd"] = [round(mean(per_fold_frozen), 4), round(pstdev(per_fold_frozen), 4)]
            pooled[pool][m] = {"frozen": [frozen_rr[c] for c in order]}
            lo = e.get("lora") or {}
            complete = all(f"{i}/{s}" in lo for i in range(len(folds)) for s in seeds)
            if lo and complete:
                lora_rr = {c: mean(lo[f"{i}/{s}"][key_rr][c] for s in seeds) for i, f in enumerate(folds) for c in f}
                per_fold = [mean(lora_rr[c] for c in folds[i]) for i in range(len(folds))]
                seed_runs = [mean(lo[f"{i}/{s}"][key_rr][c] for i, f in enumerate(folds) for c in f) for s in seeds]
                r1_seed = [mean(_rr_to_r1(lo[f"{i}/{s}"][key_rr][c]) for i, f in enumerate(folds) for c in f) for s in seeds]
                row["lora"] = {
                    "mrr": round(mean(lora_rr[c] for c in order), 4),
                    "r1_mean_over_seeds": round(mean(r1_seed), 4),
                    "fold_mrr_mean_sd": [round(mean(per_fold), 4), round(pstdev(per_fold), 4)],
                    "seed_mrr_mean_sd": [round(mean(seed_runs), 4), round(pstdev(seed_runs), 4)],
                }
                row["lora_vs_frozen_mrr"] = paired_bootstrap_significance(
                    [frozen_rr[c] for c in order], [lora_rr[c] for c in order], n_resamples=bootstrap
                )
                by_seed = [[lo[f"{i}/{s}"][key_rr][c] for i, f in enumerate(folds) for c in f] for s in seeds]
                row["lora_vs_frozen_mrr_hier"] = hierarchical_bootstrap([[frozen_rr[c] for c in order]], by_seed, n_resamples=bootstrap)
                pooled[pool][m]["lora"] = [lora_rr[c] for c in order]
                pooled[pool][m]["lora_by_seed"] = by_seed
            elif lo:
                row["lora_partial_cells"] = len(lo)
            rows[m] = row
        out["pools"][pool] = rows
    ref = "eg2"
    for pool, models in pooled.items():
        if ref not in models or "lora" not in models[ref]:
            continue
        cmp_rows: dict[str, Any] = {}
        for m, d in models.items():
            if m == ref or "lora" not in d:
                continue
            cmp_rows[f"{m}_lora_vs_eg2_lora"] = hierarchical_bootstrap(d["lora_by_seed"], models[ref]["lora_by_seed"], n_resamples=bootstrap)
            cmp_rows[f"{m}_lora_vs_eg2_frozen"] = hierarchical_bootstrap(d["lora_by_seed"], [models[ref]["frozen"]], n_resamples=bootstrap)
        if cmp_rows:
            for k2, p in holm_adjust({k2: v["p_value"] for k2, v in cmp_rows.items()}).items():
                cmp_rows[k2]["p_holm"] = p
        out["model_vs_model"][pool] = cmp_rows
    for pool, rows in out["pools"].items():
        ps = {m: r["lora_vs_frozen_mrr_hier"]["p_value"] for m, r in rows.items() if "lora_vs_frozen_mrr_hier" in r}
        for m, p in holm_adjust(ps).items():
            rows[m]["lora_vs_frozen_mrr_hier"]["p_holm"] = p
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Frozen vs identical-recipe LoRA comparison of same-size multimodal embedding models.")
    ap.add_argument("--models", default="eg2,siglip2-base,siglip2-so400m,clip-ko,jina-clip-v2")
    ap.add_argument("--seeds", default="2025,2026,2027")
    ap.add_argument("--no-lora", action="store_true")
    ap.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    ap.add_argument("--workbook", type=Path)
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    ap.add_argument("--allow-download", action="store_true")
    ap.add_argument("--bootstrap", type=int, default=5000)
    ap.add_argument("--probe", action="store_true", help="Lexical-shortcut / token-fairness probe (frozen all-182; EG2 LoRA 5-fold unless --no-lora)")
    ap.add_argument("--kfold", type=int, default=0, help="Run category-stratified group k-fold (e.g. 5) instead of the fixed split; resumable")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    keys = [k.strip() for k in args.models.split(",") if k.strip()]
    unknown = [k for k in keys if k not in MODEL_REGISTRY]
    if unknown:
        ap.error(f"unknown models: {unknown}; choose from {sorted(MODEL_REGISTRY)}")
    if args.probe:
        run_shortcut_probe(
            models=keys,
            catalog_dir=args.catalog,
            workbook_path=args.workbook,
            device=args.device,
            local_files_only=not args.allow_download,
            out_path=args.out,
            lora_kfold_seed=None if args.no_lora else 2025,
        )
        return 0
    if args.kfold:
        run_model_zoo_kfold(
            models=keys,
            seeds=[int(s) for s in args.seeds.split(",") if s.strip()],
            k=args.kfold,
            catalog_dir=args.catalog,
            workbook_path=args.workbook,
            device=args.device,
            local_files_only=not args.allow_download,
            out_path=args.out,
            bootstrap=args.bootstrap,
        )
        return 0
    run_model_zoo(
        models=keys,
        seeds=[int(s) for s in args.seeds.split(",") if s.strip()],
        lora=not args.no_lora,
        catalog_dir=args.catalog,
        workbook_path=args.workbook,
        device=args.device,
        local_files_only=not args.allow_download,
        out_path=args.out,
        bootstrap=args.bootstrap,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
