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
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    keys = [k.strip() for k in args.models.split(",") if k.strip()]
    unknown = [k for k in keys if k not in MODEL_REGISTRY]
    if unknown:
        ap.error(f"unknown models: {unknown}; choose from {sorted(MODEL_REGISTRY)}")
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
