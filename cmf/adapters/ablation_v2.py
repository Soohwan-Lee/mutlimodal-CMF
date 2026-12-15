"""Stage 4 orchestration: Modality/loss LoRA ablations, Group 5-fold/5-seed/LOCO, M0-M7, and Composed CIR."""

import argparse
from collections import defaultdict
from collections.abc import Mapping, Sequence
import io
import json
import math
from pathlib import Path
from random import Random
from statistics import median
import sys
import time
from typing import Any

from cmf.adapters.audit_v2 import extract_material_family
from cmf.adapters.finetune import (
    _eval_cross_modal_clusters,
    _l2_py,
    _save_outside_json,
    _select_device,
    evaluate_cross_modal_comprehensive,
    load_lora_checkpoint,
    paired_bootstrap_significance,
    run_embeddinggemma2_lora_v2,
)
from cmf.adapters.multimodal import CachedEmbeddingIndex, EmbeddingGemma2Backend, l2_normalize
from cmf.adapters.vision_repr import DEFAULT_ALLVIEWS_CACHE, DEFAULT_MULTIVIEW_CACHE, extract_cmf_image_views
from cmf.evidence import EvidenceCard, discover_default_workbook, load_evidence_cards
from cmf.generation import RetrievalIndex
from cmf.properties import (
    SpecimenPropertyProfile,
    compute_property_similarity,
    extract_specimen_properties,
    parse_property_query,
    score_property_compatibility,
)
from cmf.retrieval import reciprocal_rank_fusion
from cmf.splits import DEFAULT_CATALOG, build_catalog_splits
from cmf.workbook import read_image_bytes


DEFAULT_RESULTS_V2 = Path.home() / "Desktop" / "CMF-private" / "results" / "261213-v2"
DEFAULT_CACHE_DIR = Path.home() / "Desktop" / "CMF-private" / "cache" / "embeddings"


_TAG_KO_MAP: dict[str, str] = {
    "glossy": "유광 광택",
    "rough": "거친 입자 질감",
    "brushed": "헤어라인 브러시",
    "wood-like": "우드 나뭇결",
    "stone-like": "석재 스톤 질감",
    "rubber-like": "러버 소프트 무광",
    "metallic": "메탈릭 광택",
    "colorful": "다채로운 컬러",
    "graphic": "그래픽 패턴",
    "fabric-like": "패브릭 직물 느낌",
    "composite": "복합 질감",
    "solid": "단색 솔리드",
    "translucent": "반투명",
    "clear/transparent": "투명",
    "transparent": "투명",
    "pattern": "패턴",
}


def _weighted_rrf(
    streams: Sequence[tuple[float, Sequence[tuple[str, float]]]],
    *,
    k: int = 60,
) -> list[tuple[str, float]]:
    scores: dict[str, float] = defaultdict(float)
    for weight, ranking in streams:
        if weight <= 0.0:
            continue
        for rank_idx, (doc_id, _) in enumerate(ranking, start=1):
            scores[doc_id] += float(weight) / float(k + rank_idx)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def _translate_tags_ko(raw_tags: Sequence[str]) -> list[str]:
    out: list[str] = []
    for raw in raw_tags:
        for part in str(raw).split(","):
            tok = part.strip()
            if not tok:
                continue
            ko = _TAG_KO_MAP.get(tok.casefold(), tok)
            if ko not in out:
                out.append(ko)
    return out


def _load_cluster_context(
    catalog_dir: Path, workbook_path: Path | None
) -> tuple[dict[str, EvidenceCard], dict[str, str], list[str], dict[str, str], dict[str, SpecimenPropertyProfile]]:
    cards = load_evidence_cards(catalog_dir, workbook_path=workbook_path)
    splits = build_catalog_splits(catalog_dir, workbook_path=workbook_path)
    spec_map: Mapping[str, str] = splits["specimen_splits"]  # type: ignore[assignment]
    cluster_members: dict[str, list[str]] = {}
    for sid in sorted(cards):
        cid = cards[sid].physical_cluster_id or sid
        cluster_members.setdefault(cid, []).append(sid)
    all_cids = sorted(cid for cid, members in cluster_members.items() if cards[members[0]].image_ref is not None)
    rep_sid_by_cid = {cid: cluster_members[cid][0] for cid in all_cids}
    profiles_by_cid = {cid: extract_specimen_properties(cards[rep_sid_by_cid[cid]]) for cid in all_cids}
    return cards, dict(spec_map), all_cids, rep_sid_by_cid, profiles_by_cid


def _load_allviews_vecs(path: Path = DEFAULT_ALLVIEWS_CACHE) -> dict[str, Any]:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Stage 3 all-views cache missing: {resolved}. Run stage3 vision_repr audit first.")
    return json.loads(resolved.read_text(encoding="utf-8"))


def _encode_frozen_eval(
    *,
    cards: Mapping[str, EvidenceCard],
    rep_sid_by_cid: Mapping[str, str],
    profiles_by_cid: Mapping[str, SpecimenPropertyProfile],
    all_cids: Sequence[str],
    test_cids: Sequence[str],
    allviews: Mapping[str, Any],
    model_id: str,
    device: str,
) -> dict[str, Any]:
    import torch  # type: ignore[import-not-found]
    import transformers  # type: ignore[import-not-found]

    dev = _select_device(torch, device)
    dtype = torch.bfloat16 if dev in ("mps", "cuda") else torch.float32
    cfg = transformers.AutoConfig.from_pretrained(model_id, vision_config=None, audio_config=None, local_files_only=True)
    proc = transformers.AutoProcessor.from_pretrained(model_id, local_files_only=True)
    try:
        model = transformers.AutoModel.from_pretrained(model_id, config=cfg, dtype=dtype, local_files_only=True)
    except TypeError:
        model = transformers.AutoModel.from_pretrained(model_id, config=cfg, torch_dtype=dtype, local_files_only=True)
    model.to(dev)
    model.eval()
    F = torch.nn.functional

    def _enc_q(q_mode: str, max_len: int) -> dict[str, list[float]]:
        out: dict[str, list[float]] = {}
        with torch.no_grad():
            for start in range(0, len(test_cids), 8):
                ch = test_cids[start : start + 8]
                txts: list[str] = []
                for c in ch:
                    raw = cards[rep_sid_by_cid[c]].affective_text
                    if q_mode == "first_sentence":
                        q_body = raw.split(".", 1)[0].strip() or raw
                    else:
                        q_body = raw
                    txts.append(f"task: search result | query: {q_body}")
                inp = proc(text=txts, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(dev)
                h = model(**inp).last_hidden_state.float()
                m = inp["attention_mask"].unsqueeze(-1).expand(h.size()).float()
                emb = F.normalize((h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9), p=2, dim=-1).cpu().tolist()
                for c, vec in zip(ch, emb):
                    out[c] = [float(x) for x in vec]
                del inp, h, m, emb
        return out

    q_short = _enc_q("first_sentence", 512)
    q_128 = _enc_q("full", 128)
    q_512 = _enc_q("full", 512)
    del model
    if dev == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()

    eval_out: dict[str, Any] = {}
    for view_label in ("global", "multi_view_fusion"):
        img_raw = allviews["views"][view_label]
        img_cid = {c: [float(x) for x in img_raw[rep_sid_by_cid[c]]] for c in all_cids}
        view_eval: dict[str, Any] = {}
        for pool_name, pool_list in (("unseen_pool", test_cids), ("full_182_pool", all_cids)):
            view_eval[pool_name] = {
                l_key: evaluate_cross_modal_comprehensive(
                    test_cids,
                    pool_list,
                    q_map,
                    img_cid,
                    cards=cards,
                    rep_sid_by_cid=rep_sid_by_cid,
                    profiles_by_cid=profiles_by_cid,
                    dim=768,
                )
                for l_key, q_map in (("first_sentence", q_short), ("128_tokens", q_128), ("512_tokens", q_512))
            }
        eval_out[view_label] = view_eval
    return eval_out


def _summarize_sig(base_res: Mapping[str, Any], cmp_res: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if "per_query_rr" in base_res and "per_query_rr" in cmp_res:
        out["mrr"] = paired_bootstrap_significance(base_res["per_query_rr"], cmp_res["per_query_rr"], n_resamples=5000)
        out["recall5"] = paired_bootstrap_significance(base_res["per_query_r5"], cmp_res["per_query_r5"], n_resamples=5000)
    if "per_query_compat_ndcg5" in base_res and "per_query_compat_ndcg5" in cmp_res:
        out["compat_ndcg5"] = paired_bootstrap_significance(
            base_res["per_query_compat_ndcg5"], cmp_res["per_query_compat_ndcg5"], n_resamples=5000
        )
    return out


def _strip_arrays(res: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in res.items() if not str(k).startswith("per_query_")}


def _encode_full_catalog_with_lora(
    *,
    catalog_dir: Path,
    workbook_path: Path,
    lora_ckpt: Path,
    out_cache_dir: Path,
    device: str = "auto",
) -> dict[str, str]:
    """Encode all 190 specimens with winning Joint LoRA v2 into text, image, and multimodal caches."""
    import torch  # type: ignore[import-not-found]
    import transformers  # type: ignore[import-not-found]
    from PIL import Image  # type: ignore[import-not-found]

    cards = load_evidence_cards(catalog_dir, workbook_path=workbook_path)
    sids = sorted(cards)
    dev = _select_device(torch, device)
    dtype = torch.bfloat16 if dev in ("mps", "cuda") else torch.float32
    cfg = transformers.AutoConfig.from_pretrained("google/embeddinggemma-2", audio_config=None, local_files_only=True)
    proc = transformers.AutoProcessor.from_pretrained("google/embeddinggemma-2", local_files_only=True)
    try:
        model = transformers.AutoModel.from_pretrained("google/embeddinggemma-2", config=cfg, dtype=dtype, local_files_only=True)
    except TypeError:
        model = transformers.AutoModel.from_pretrained("google/embeddinggemma-2", config=cfg, torch_dtype=dtype, local_files_only=True)
    model.to(dev)
    load_lora_checkpoint(model, torch, lora_ckpt, dropout=0.0, trainable=False)
    model.to(dev)
    model.eval()
    img_tok = getattr(proc, "image_token", "<|image|>")
    F = torch.nn.functional

    txt_vecs: dict[str, list[float]] = {}
    img_vecs: dict[str, list[float]] = {}
    mm_vecs: dict[str, list[float]] = {}

    with torch.no_grad():
        for start in range(0, len(sids), 8):
            ch = sids[start : start + 8]
            t_inp = proc(
                text=[f"title: CMF Specimen | text: {cards[s].affective_text}" for s in ch],
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(dev)
            th = model(**t_inp).last_hidden_state.float()
            tm = t_inp["attention_mask"].unsqueeze(-1).expand(th.size()).float()
            te = F.normalize((th * tm).sum(dim=1) / tm.sum(dim=1).clamp(min=1e-9), p=2, dim=-1).cpu().tolist()
            for s, v in zip(ch, te):
                txt_vecs[s] = [float(x) for x in v]
            del t_inp, th, tm, te

        for start in range(0, len(sids), 4):
            ch = sids[start : start + 4]
            imgs = [
                Image.open(io.BytesIO(read_image_bytes(workbook_path, cards[s].image_ref.target))).convert("RGB")  # type: ignore[union-attr]
                for s in ch
            ]
            i_inp = proc(text=[img_tok for _ in ch], images=[[im] for im in imgs], padding=True, return_tensors="pt").to(dev)
            ih = model(**i_inp).last_hidden_state.float()
            im = i_inp["attention_mask"].unsqueeze(-1).expand(ih.size()).float()
            ie = F.normalize((ih * im).sum(dim=1) / im.sum(dim=1).clamp(min=1e-9), p=2, dim=-1).cpu().tolist()
            for s, v in zip(ch, ie):
                img_vecs[s] = [float(x) for x in v]
            del i_inp, ih, im, ie
            if dev == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()

    for s in sids:
        mm_vecs[s] = l2_normalize([0.5 * a + 0.5 * b for a, b in zip(txt_vecs[s], img_vecs[s])])

    out_paths = {
        "text": out_cache_dir / "catalog-eg2-lora-v2-text.json",
        "image": out_cache_dir / "catalog-eg2-lora-v2-image.json",
        "multimodal": out_cache_dir / "catalog-eg2-lora-v2-multimodal.json",
    }
    CachedEmbeddingIndex("google/embeddinggemma-2+lora_v2", "text", 768, txt_vecs, backend="embeddinggemma2").save(out_paths["text"])
    CachedEmbeddingIndex("google/embeddinggemma-2+lora_v2", "image", 768, img_vecs, backend="embeddinggemma2").save(out_paths["image"])
    CachedEmbeddingIndex("google/embeddinggemma-2+lora_v2", "multimodal", 768, mm_vecs, backend="embeddinggemma2").save(out_paths["multimodal"])
    return {k: str(v) for k, v in out_paths.items()}


def _parts_dir(out_path: Path | None) -> Path:
    base = out_path.expanduser().resolve().parent if out_path is not None else DEFAULT_RESULTS_V2
    p = base / "parts"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _load_part(part_path: Path) -> dict[str, Any] | None:
    resolved = part_path.expanduser().resolve()
    if resolved.is_file():
        return json.loads(resolved.read_text(encoding="utf-8"))
    return None


def run_modality_loss_ablation(
    *,
    catalog_dir: Path = DEFAULT_CATALOG,
    workbook_path: Path | None = None,
    allviews_cache: Path = DEFAULT_ALLVIEWS_CACHE,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    device: str = "auto",
    only: Sequence[str] | None = None,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Run Stage 4A: Frozen vs Text-only vs Vision-only vs Joint (InfoNCE vs Soft vs Multi-View)."""
    t0 = time.perf_counter()
    resolved_cat = catalog_dir.expanduser()
    resolved_wb = workbook_path.expanduser() if workbook_path else discover_default_workbook(resolved_cat)
    if resolved_wb is None:
        raise ValueError("Stage 4 requires verified 2025 workbook.")
    cards, spec_map, all_cids, rep_sid_by_cid, profiles_by_cid = _load_cluster_context(resolved_cat, resolved_wb)
    allviews = _load_allviews_vecs(allviews_cache)
    parts_dir = _parts_dir(out_path)

    tr = [c for c in all_cids if spec_map.get(rep_sid_by_cid[c], "train") == "train"]
    va = [c for c in all_cids if spec_map.get(rep_sid_by_cid[c], "train") == "val"]
    te = [c for c in all_cids if spec_map.get(rep_sid_by_cid[c], "train") == "test"]

    frozen_part = parts_dir / "4a_frozen_baselines.json"
    frozen_eval = _load_part(frozen_part)
    if frozen_eval is None:
        print("[stage4-4a] evaluating Frozen EG2 baselines across 36/182 pools & 3 lengths...", file=sys.stderr, flush=True)
        frozen_eval = _encode_frozen_eval(
            cards=cards,
            rep_sid_by_cid=rep_sid_by_cid,
            profiles_by_cid=profiles_by_cid,
            all_cids=all_cids,
            test_cids=te,
            allviews=allviews,
            model_id="google/embeddinggemma-2",
            device=device,
        )
        _save_outside_json(frozen_part, frozen_eval)
    frozen_ref_global = frozen_eval["global"]

    ckpt_text = cache_dir / "eg2-cmf-lora-v2-text.pt"
    ckpt_vis = cache_dir / "eg2-cmf-lora-v2-vision.pt"
    ckpt_j_info = cache_dir / "eg2-cmf-lora-v2-joint-infonce.pt"
    ckpt_j_soft = cache_dir / "eg2-cmf-lora-v2-joint-global.pt"
    ckpt_j_mv = cache_dir / "eg2-cmf-lora-v2-joint-multiview.pt"
    ckpt_winner = cache_dir / "eg2-cmf-lora-v2-joint.pt"

    configs = [
        ("text_only_soft", "text_only", "soft_multi_positive", "global", ckpt_text),
        ("vision_only_soft", "vision_only", "soft_multi_positive", "global", ckpt_vis),
        ("joint_infonce", "joint", "infonce", "global", ckpt_j_info),
        ("joint_soft_global", "joint", "soft_multi_positive", "global", ckpt_j_soft),
        ("joint_soft_multiview", "joint", "soft_multi_positive", "multi_view", ckpt_j_mv),
    ]
    only_set = set(only) if only else None

    runs_summary: dict[str, Any] = {}
    for name, tmode, ltype, iview, save_pt in configs:
        part_file = parts_dir / f"4a_{name}.json"
        cached_res = _load_part(part_file)
        if cached_res is not None and (only_set is None or name not in only_set):
            runs_summary[name] = cached_res
            continue
        if only_set is not None and name not in only_set:
            continue
        if cached_res is not None:
            runs_summary[name] = cached_res
            print(f"[stage4-4a] reused cached part {name}", file=sys.stderr, flush=True)
            continue

        print(f"[stage4-4a] running {name}...", file=sys.stderr, flush=True)
        res = run_embeddinggemma2_lora_v2(
            catalog_dir=resolved_cat,
            workbook_path=resolved_wb,
            train_cids=tr,
            val_cids=va,
            test_cids=te,
            train_mode=tmode,
            loss_type=ltype,
            multi_length_train=(tmode != "vision_only"),
            image_view=iview,
            cached_image_vecs_by_view=allviews["views"],
            cached_text_vecs_by_cid=allviews["query_512tok_by_cluster"],
            epochs=3,
            seed=2025,
            device=device,
            save_lora_path=save_pt,
            include_per_query_arrays=True,
        )
        sigs: dict[str, Any] = {}
        cleaned_evals: dict[str, Any] = {}
        for pool_name, pdata in res["evaluations"].items():
            cleaned_evals[pool_name] = {}
            sigs[pool_name] = {}
            for l_key, metrics in pdata.items():
                sigs[pool_name][l_key] = _summarize_sig(frozen_ref_global[pool_name][l_key], metrics)
                cleaned_evals[pool_name][l_key] = _strip_arrays(metrics)
                if name == "joint_soft_global" and pool_name in ("unseen_pool", "full_182_pool") and l_key == "512_tokens":
                    # Preserve per_query_rr for seed 2025 in joint_3seed reuse
                    res.setdefault("_joint_3seed_cache", {})[pool_name] = metrics
        res["evaluations"] = cleaned_evals
        res["significance_vs_frozen_global"] = sigs
        raw_cache_bundle = res.pop("_joint_3seed_cache", None)
        _save_outside_json(part_file, res)
        if name == "joint_soft_global" and raw_cache_bundle is not None:
            m182 = raw_cache_bundle["full_182_pool"]
            m36 = raw_cache_bundle["unseen_pool"]
            _save_outside_json(
                parts_dir / "4b_joint_seed_2025.json",
                {
                    "seed": 2025,
                    "full_182_512": _strip_arrays(m182),
                    "unseen_36_512": _strip_arrays(m36),
                    "sig_182_mrr": sigs["full_182_pool"]["512_tokens"]["mrr"],
                },
            )
        runs_summary[name] = res

    # Load all completed parts to check if full assembly is ready
    for name, _, _, _, _ in configs:
        if name not in runs_summary:
            loaded = _load_part(parts_dir / f"4a_{name}.json")
            if loaded is not None:
                runs_summary[name] = loaded

    if len(runs_summary) < len(configs):
        return {
            "mode": "stage4_modality_loss_ablation_partial",
            "completed": sorted(runs_summary),
            "pending": [name for name, *_ in configs if name not in runs_summary],
            "wall_clock_seconds": round(time.perf_counter() - t0, 2),
        }

    frozen_clean: dict[str, Any] = {}
    for v_k, pools in frozen_eval.items():
        frozen_clean[v_k] = {
            pn: {lk: _strip_arrays(met) for lk, met in pdata.items()} for pn, pdata in pools.items()
        }

    # Select the deployed checkpoint on the validation split only (never on test-query metrics).
    g_mrr = float(runs_summary["joint_soft_global"].get("best_val_mrr", -1.0))
    mv_mrr = float(runs_summary["joint_soft_multiview"].get("best_val_mrr", -1.0))
    winner_name, winner_src = (
        ("joint_soft_multiview", ckpt_j_mv) if mv_mrr >= g_mrr else ("joint_soft_global", ckpt_j_soft)
    )
    winner_bytes = winner_src.read_bytes()
    _save_path_bytes(ckpt_winner, winner_bytes)
    catalog_caches = _encode_full_catalog_with_lora(
        catalog_dir=resolved_cat,
        workbook_path=resolved_wb,
        lora_ckpt=ckpt_winner,
        out_cache_dir=cache_dir,
        device=device,
    )

    report = {
        "mode": "stage4_modality_loss_ablation",
        "wall_clock_seconds": round(time.perf_counter() - t0, 2),
        "splits": {"train": len(tr), "val": len(va), "test": len(te), "full_pool": len(all_cids)},
        "frozen_baselines": frozen_clean,
        "runs": runs_summary,
        "selected_joint_winner": {
            "name": winner_name,
            "checkpoint": str(ckpt_winner),
            "full_182_512tok_mrr": max(g_mrr, mv_mrr),
            "catalog_caches": catalog_caches,
        },
    }
    if out_path is not None:
        _save_outside_json(out_path, report)
    return report


def _save_path_bytes(dest: Path, raw: bytes) -> None:
    import os

    resolved = dest.expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    tmp = resolved.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(raw)
    os.replace(tmp, resolved)


def run_kfold_seed_loco(
    *,
    catalog_dir: Path = DEFAULT_CATALOG,
    workbook_path: Path | None = None,
    allviews_cache: Path = DEFAULT_ALLVIEWS_CACHE,
    device: str = "auto",
    only: Sequence[str] | None = None,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Run Stage 4B: Group 5-fold CV, 5-seed Text LoRA, Leave-One-Category-Out, and 3-seed Joint LoRA."""
    t0 = time.perf_counter()
    resolved_cat = catalog_dir.expanduser()
    resolved_wb = workbook_path.expanduser() if workbook_path else discover_default_workbook(resolved_cat)
    if resolved_wb is None:
        raise ValueError("Stage 4B requires verified 2025 workbook.")
    cards, spec_map, all_cids, rep_sid_by_cid, profiles_by_cid = _load_cluster_context(resolved_cat, resolved_wb)
    allviews = _load_allviews_vecs(allviews_cache)
    parts_dir = _parts_dir(out_path)
    img_global = allviews["views"]["global"]
    img_cid_global = {c: [float(x) for x in img_global[rep_sid_by_cid[c]]] for c in all_cids}
    q_frozen_512 = {c: [float(x) for x in allviews["query_512tok_by_cluster"][c]] for c in all_cids}
    only_set = set(only) if only else None

    def _mean_sd(vals: Sequence[float]) -> dict[str, float]:
        mu = sum(vals) / max(1, len(vals))
        sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / max(1, len(vals) - 1)) if len(vals) > 1 else 0.0
        return {"mean": round(mu, 4), "std": round(sd, 4)}

    by_cat: dict[str, list[str]] = defaultdict(list)
    for c in all_cids:
        by_cat[cards[rep_sid_by_cid[c]].category].append(c)

    # 1. Stratified Group 5-Fold over all 182 physical clusters
    kfold_part = parts_dir / "4b_kfold.json"
    kfold_summary = _load_part(kfold_part)
    if kfold_summary is None and (only_set is None or "kfold" in only_set):
        folds: list[list[str]] = [[] for _ in range(5)]
        for cat in sorted(by_cat):
            cat_list = list(by_cat[cat])
            Random(2025).shuffle(cat_list)
            for idx, cid in enumerate(cat_list):
                folds[idx % 5].append(cid)

        fold_rows: list[dict[str, Any]] = []
        pooled_frozen_rr: list[float] = []
        pooled_lora_rr: list[float] = []
        pooled_frozen_r5: list[float] = []
        pooled_lora_r5: list[float] = []

        for f_i in range(5):
            te_f = sorted(folds[f_i])
            va_f = sorted(folds[(f_i + 1) % 5])
            tr_f = sorted(c for j in range(5) if j not in (f_i, (f_i + 1) % 5) for c in folds[j])
            f_frozen = evaluate_cross_modal_comprehensive(te_f, all_cids, q_frozen_512, img_cid_global, dim=768)
            res = run_embeddinggemma2_lora_v2(
                catalog_dir=resolved_cat,
                workbook_path=resolved_wb,
                train_cids=tr_f,
                val_cids=va_f,
                test_cids=te_f,
                train_mode="text_only",
                loss_type="soft_multi_positive",
                multi_length_train=True,
                cached_image_vecs_by_view=allviews["views"],
                cached_text_vecs_by_cid=allviews["query_512tok_by_cluster"],
                epochs=3,
                seed=2025 + f_i,
                device=device,
                include_per_query_arrays=True,
            )
            l_full = res["evaluations"]["full_182_pool"]["512_tokens"]
            pooled_frozen_rr.extend(f_frozen["per_query_rr"])
            pooled_lora_rr.extend(l_full["per_query_rr"])
            pooled_frozen_r5.extend(f_frozen["per_query_r5"])
            pooled_lora_r5.extend(l_full["per_query_r5"])
            fold_rows.append(
                {
                    "fold": f_i,
                    "train": len(tr_f),
                    "val": len(va_f),
                    "test": len(te_f),
                    "frozen_full182_512": _strip_arrays(f_frozen),
                    "lora_full182_512": _strip_arrays(l_full),
                    "lora_unseen_pool_512": _strip_arrays(res["evaluations"]["unseen_pool"]["512_tokens"]),
                }
            )
            print(
                f"[stage4-4b] 5-fold {f_i+1}/5: frozen MRR={f_frozen['mrr']:.4f} -> lora MRR={l_full['mrr']:.4f}",
                file=sys.stderr,
                flush=True,
            )

        kfold_summary = {
            "folds": fold_rows,
            "frozen_mean_sd": {
                m: _mean_sd([r["frozen_full182_512"][m] for r in fold_rows])
                for m in ("recall1", "recall5", "recall10", "mrr")
            },
            "lora_mean_sd": {
                m: _mean_sd([r["lora_full182_512"][m] for r in fold_rows])
                for m in ("recall1", "recall5", "recall10", "mrr", "compat_ndcg5")
            },
            "pooled_182_significance": {
                "mrr": paired_bootstrap_significance(pooled_frozen_rr, pooled_lora_rr, n_resamples=5000),
                "recall5": paired_bootstrap_significance(pooled_frozen_r5, pooled_lora_r5, n_resamples=5000),
            },
        }
        _save_outside_json(kfold_part, kfold_summary)

    # 2. 5-Seed reproducibility on main 110/36/36 split
    tr_main = [c for c in all_cids if spec_map.get(rep_sid_by_cid[c], "train") == "train"]
    va_main = [c for c in all_cids if spec_map.get(rep_sid_by_cid[c], "train") == "val"]
    te_main = [c for c in all_cids if spec_map.get(rep_sid_by_cid[c], "train") == "test"]
    f_main_frozen_182 = evaluate_cross_modal_comprehensive(te_main, all_cids, q_frozen_512, img_cid_global, dim=768)
    f_main_frozen_36 = evaluate_cross_modal_comprehensive(te_main, te_main, q_frozen_512, img_cid_global, dim=768)

    seeds_part = parts_dir / "4b_seeds_text.json"
    seeds_text_summary = _load_part(seeds_part)
    if seeds_text_summary is None and (only_set is None or "seeds_text" in only_set):
        seed_runs: list[dict[str, Any]] = []
        for s in (2025, 2026, 2027, 2028, 2029):
            res = run_embeddinggemma2_lora_v2(
                catalog_dir=resolved_cat,
                workbook_path=resolved_wb,
                train_cids=tr_main,
                val_cids=va_main,
                test_cids=te_main,
                train_mode="text_only",
                loss_type="soft_multi_positive",
                multi_length_train=True,
                cached_image_vecs_by_view=allviews["views"],
                cached_text_vecs_by_cid=allviews["query_512tok_by_cluster"],
                epochs=3,
                seed=s,
                device=device,
                include_per_query_arrays=True,
            )
            m182 = res["evaluations"]["full_182_pool"]["512_tokens"]
            m36 = res["evaluations"]["unseen_pool"]["512_tokens"]
            seed_runs.append(
                {
                    "seed": s,
                    "full_182_512": _strip_arrays(m182),
                    "unseen_36_512": _strip_arrays(m36),
                    "sig_182_mrr": paired_bootstrap_significance(
                        f_main_frozen_182["per_query_rr"], m182["per_query_rr"], n_resamples=5000
                    ),
                }
            )
        seeds_text_summary = {
            "frozen_full_182": _strip_arrays(f_main_frozen_182),
            "frozen_unseen_36": _strip_arrays(f_main_frozen_36),
            "runs": seed_runs,
            "full_182_mean_sd": {
                m: _mean_sd([r["full_182_512"][m] for r in seed_runs])
                for m in ("recall1", "recall5", "recall10", "mrr", "compat_ndcg5")
            },
            "unseen_36_mean_sd": {
                m: _mean_sd([r["unseen_36_512"][m] for r in seed_runs])
                for m in ("recall1", "recall5", "recall10", "mrr")
            },
        }
        _save_outside_json(seeds_part, seeds_text_summary)

    # 3. Leave-One-Category-Out (가전 / 뷰티 / 생활)
    loco_part = parts_dir / "4b_loco.json"
    loco_wrapper = _load_part(loco_part)
    loco_rows: list[dict[str, Any]] | None = loco_wrapper.get("rows") if loco_wrapper else None
    if loco_rows is None and (only_set is None or "loco" in only_set):
        loco_rows = []
        for held_cat in ("가전", "뷰티", "생활"):
            te_cat = sorted(by_cat[held_cat])
            other = sorted(c for cat, lst in by_cat.items() if cat != held_cat for c in lst)
            rng_c = Random(2025)
            rng_c.shuffle(other)
            n_val = max(12, len(other) // 6)
            va_cat = sorted(other[:n_val])
            tr_cat = sorted(other[n_val:])
            f_cat = evaluate_cross_modal_comprehensive(te_cat, all_cids, q_frozen_512, img_cid_global, dim=768)
            res = run_embeddinggemma2_lora_v2(
                catalog_dir=resolved_cat,
                workbook_path=resolved_wb,
                train_cids=tr_cat,
                val_cids=va_cat,
                test_cids=te_cat,
                train_mode="text_only",
                loss_type="soft_multi_positive",
                multi_length_train=True,
                cached_image_vecs_by_view=allviews["views"],
                cached_text_vecs_by_cid=allviews["query_512tok_by_cluster"],
                epochs=3,
                seed=2025,
                device=device,
                include_per_query_arrays=True,
            )
            l_cat = res["evaluations"]["full_182_pool"]["512_tokens"]
            loco_rows.append(
                {
                    "heldout_category": held_cat,
                    "clusters": len(te_cat),
                    "frozen_full182": _strip_arrays(f_cat),
                    "lora_full182": _strip_arrays(l_cat),
                    "sig_mrr": paired_bootstrap_significance(f_cat["per_query_rr"], l_cat["per_query_rr"], n_resamples=5000),
                }
            )
        _save_outside_json(loco_part, {"rows": loco_rows})

    # 4. 3-Seed Joint Multimodal LoRA stability check (2025, 2026, 2027)
    joint_part = parts_dir / "4b_joint_3seed.json"
    joint_summary = _load_part(joint_part)
    if joint_summary is None and (only_set is None or "joint_3seed" in only_set):
        joint_runs: list[dict[str, Any]] = []
        for s in (2025, 2026, 2027):
            seed_cache = parts_dir / f"4b_joint_seed_{s}.json"
            cached_s = _load_part(seed_cache)
            if cached_s is not None:
                joint_runs.append(cached_s)
                print(f"[stage4-4b] reused joint seed {s} from {seed_cache.name}", file=sys.stderr, flush=True)
                continue
            res = run_embeddinggemma2_lora_v2(
                catalog_dir=resolved_cat,
                workbook_path=resolved_wb,
                train_cids=tr_main,
                val_cids=va_main,
                test_cids=te_main,
                train_mode="joint",
                loss_type="soft_multi_positive",
                multi_length_train=True,
                image_view="global",
                cached_image_vecs_by_view=allviews["views"],
                cached_text_vecs_by_cid=allviews["query_512tok_by_cluster"],
                epochs=3,
                seed=s,
                device=device,
                include_per_query_arrays=True,
            )
            m182 = res["evaluations"]["full_182_pool"]["512_tokens"]
            m36 = res["evaluations"]["unseen_pool"]["512_tokens"]
            row = {
                "seed": s,
                "full_182_512": _strip_arrays(m182),
                "unseen_36_512": _strip_arrays(m36),
                "sig_182_mrr": paired_bootstrap_significance(
                    f_main_frozen_182["per_query_rr"], m182["per_query_rr"], n_resamples=5000
                ),
            }
            _save_outside_json(seed_cache, row)
            joint_runs.append(row)
        joint_summary = {
            "runs": joint_runs,
            "full_182_mean_sd": {
                m: _mean_sd([r["full_182_512"][m] for r in joint_runs])
                for m in ("recall1", "recall5", "recall10", "mrr", "compat_ndcg5")
            },
            "unseen_36_mean_sd": {
                m: _mean_sd([r["unseen_36_512"][m] for r in joint_runs])
                for m in ("recall1", "recall5", "recall10", "mrr")
            },
        }
        _save_outside_json(joint_part, joint_summary)

    if any(x is None for x in (kfold_summary, seeds_text_summary, loco_rows, joint_summary)):
        return {
            "mode": "stage4_kfold_seed_loco_partial",
            "wall_clock_seconds": round(time.perf_counter() - t0, 2),
            "completed": [
                name
                for name, val in (
                    ("kfold", kfold_summary),
                    ("seeds_text", seeds_text_summary),
                    ("loco", loco_rows),
                    ("joint_3seed", joint_summary),
                )
                if val is not None
            ],
        }

    report = {
        "mode": "stage4_kfold_seed_loco",
        "wall_clock_seconds": round(time.perf_counter() - t0, 2),
        "group_5fold_cv": kfold_summary,
        "five_seed_text_lora": seeds_text_summary,
        "leave_one_category_out": loco_rows,
        "three_seed_joint_lora": joint_summary,
    }
    if out_path is not None:
        _save_outside_json(out_path, report)
    return report


def _score_list_to_metrics(
    query_cids: Sequence[str],
    pool_cids: Sequence[str],
    rankings_by_q: Mapping[str, list[str]],
    *,
    cards: Mapping[str, EvidenceCard],
    rep_sid_by_cid: Mapping[str, str],
    profiles_by_cid: Mapping[str, SpecimenPropertyProfile],
) -> dict[str, Any]:
    ranks: list[int] = []
    rr: list[float] = []
    r5: list[float] = []
    ndcg5_list: list[float] = []
    p5_list: list[float] = []
    sat5_list: list[float] = []
    div5_list: list[float] = []
    parsed_queries = {c: parse_property_query(cards[rep_sid_by_cid[c]].affective_text) for c in query_cids}

    for q_cid in query_cids:
        ranked_cids = rankings_by_q[q_cid]
        pos = next((idx for idx, o in enumerate(ranked_cids, 1) if o == q_cid), len(pool_cids))
        ranks.append(pos)
        rr.append(1.0 / pos)
        r5.append(1.0 if pos <= 5 else 0.0)

        q_prof = profiles_by_cid[q_cid]
        all_rels = []
        rel_by_cid: dict[str, int] = {}
        for o_cid in pool_cids:
            if o_cid == q_cid:
                rel = 3
            else:
                sim = compute_property_similarity(q_prof, profiles_by_cid[o_cid])
                rel = 2 if sim >= 0.70 else (1 if sim >= 0.45 else 0)
            all_rels.append(rel)
            rel_by_cid[o_cid] = rel

        top5 = ranked_cids[:5]
        top5_rels = [rel_by_cid.get(o, 0) for o in top5]
        dcg5 = sum(((2 ** r - 1) / math.log2(i + 1)) for i, r in enumerate(top5_rels, 1))
        idcg5 = sum(((2 ** r - 1) / math.log2(i + 1)) for i, r in enumerate(sorted(all_rels, reverse=True)[:5], 1))
        ndcg5_list.append(dcg5 / idcg5 if idcg5 > 0.0 else 0.0)
        p5_list.append(sum(1 for r in top5_rels if r >= 1) / max(1, len(top5)))
        sat_hits = sum(
            1
            for o in top5
            if score_property_compatibility(parsed_queries[q_cid], profiles_by_cid[o])["status"] != "violated"
        )
        sat5_list.append(sat_hits / max(1, len(top5)))
        pair_divs = [
            1.0 - compute_property_similarity(profiles_by_cid[top5[i]], profiles_by_cid[top5[j]])
            for i in range(len(top5))
            for j in range(i + 1, len(top5))
        ]
        div5_list.append(sum(pair_divs) / len(pair_divs) if pair_divs else 0.0)

    n = max(1, len(query_cids))
    return {
        "queries": len(query_cids),
        "pool_size": len(pool_cids),
        "recall1": round(sum(r <= 1 for r in ranks) / n, 4),
        "recall5": round(sum(r <= 5 for r in ranks) / n, 4),
        "recall10": round(sum(r <= 10 for r in ranks) / n, 4),
        "mrr": round(sum(rr) / n, 4),
        "median_rank": float(median(ranks)),
        "compat_ndcg5": round(sum(ndcg5_list) / n, 4),
        "compat_p5": round(sum(p5_list) / n, 4),
        "constraint_sat5": round(sum(sat5_list) / n, 4),
        "diversity5": round(sum(div5_list) / n, 4),
        "per_query_rr": rr,
        "per_query_r5": r5,
        "per_query_compat_ndcg5": ndcg5_list,
    }


def _encode_queries_with_ckpt(
    *,
    cids: Sequence[str],
    texts_by_cid: Mapping[str, str],
    ckpt_path: Path | None,
    device: str = "auto",
    load_vision: bool = False,
) -> dict[str, list[float]]:
    import torch  # type: ignore[import-not-found]
    import transformers  # type: ignore[import-not-found]

    dev = _select_device(torch, device)
    dtype = torch.bfloat16 if dev in ("mps", "cuda") else torch.float32
    cfg_kwargs: dict[str, Any] = {"audio_config": None, "local_files_only": True}
    if not load_vision:
        cfg_kwargs["vision_config"] = None
    cfg = transformers.AutoConfig.from_pretrained("google/embeddinggemma-2", **cfg_kwargs)
    proc = transformers.AutoProcessor.from_pretrained("google/embeddinggemma-2", local_files_only=True)
    try:
        model = transformers.AutoModel.from_pretrained("google/embeddinggemma-2", config=cfg, dtype=dtype, local_files_only=True)
    except TypeError:
        model = transformers.AutoModel.from_pretrained("google/embeddinggemma-2", config=cfg, torch_dtype=dtype, local_files_only=True)
    model.to(dev)
    if ckpt_path is not None:
        load_lora_checkpoint(model, torch, ckpt_path, dropout=0.0, trainable=False)
        model.to(dev)
    model.eval()
    F = torch.nn.functional
    out: dict[str, list[float]] = {}
    with torch.no_grad():
        for start in range(0, len(cids), 8):
            ch = cids[start : start + 8]
            inp = proc(
                text=[f"task: search result | query: {texts_by_cid[c]}" for c in ch],
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(dev)
            h = model(**inp).last_hidden_state.float()
            m = inp["attention_mask"].unsqueeze(-1).expand(h.size()).float()
            emb = F.normalize((h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9), p=2, dim=-1).cpu().tolist()
            for c, v in zip(ch, emb):
                out[c] = [float(x) for x in v]
            del inp, h, m, emb
    del model
    if dev == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()
    return out


def run_m0_m7_and_composed_cir(
    *,
    catalog_dir: Path = DEFAULT_CATALOG,
    workbook_path: Path | None = None,
    allviews_cache: Path = DEFAULT_ALLVIEWS_CACHE,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    device: str = "auto",
    out_m0_m7: Path | None = None,
    out_cir: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run Stage 4C (M0-M7 full ablation across 36/182 pools) and Composed Multimodal CIR benchmark."""
    import torch  # type: ignore[import-not-found]
    import transformers  # type: ignore[import-not-found]
    from PIL import Image  # type: ignore[import-not-found]

    t0 = time.perf_counter()
    resolved_cat = catalog_dir.expanduser()
    resolved_wb = workbook_path.expanduser() if workbook_path else discover_default_workbook(resolved_cat)
    if resolved_wb is None:
        raise ValueError("Stage 4C requires verified 2025 workbook.")
    cards, spec_map, all_cids, rep_sid_by_cid, profiles_by_cid = _load_cluster_context(resolved_cat, resolved_wb)
    allviews = _load_allviews_vecs(allviews_cache)
    te = [c for c in all_cids if spec_map.get(rep_sid_by_cid[c], "train") == "test"]
    aff_by_cid = {c: cards[rep_sid_by_cid[c]].affective_text for c in all_cids}

    # Load cached indices from Stage 3 and Stage 4A
    frozen_img_g = {c: [float(x) for x in allviews["views"]["global"][rep_sid_by_cid[c]]] for c in all_cids}
    frozen_img_mv = {c: [float(x) for x in allviews["views"]["multi_view_fusion"][rep_sid_by_cid[c]]] for c in all_cids}
    frozen_q_512 = {c: [float(x) for x in allviews["query_512tok_by_cluster"][c]] for c in all_cids}

    ckpt_text = cache_dir / "eg2-cmf-lora-v2-text.pt"
    ckpt_joint = cache_dir / "eg2-cmf-lora-v2-joint.pt"
    text_lora_q = _encode_queries_with_ckpt(cids=te, texts_by_cid=aff_by_cid, ckpt_path=ckpt_text, device=device, load_vision=False)
    joint_lora_q = _encode_queries_with_ckpt(cids=te, texts_by_cid=aff_by_cid, ckpt_path=ckpt_joint, device=device, load_vision=True)

    # Export full 190-specimen document-side text vectors using empirically best text_only_soft checkpoint
    # so Stage 5 Web Studio can pair live text-LoRA queries with matching document cache + Stage 3 multiview images.
    dev = _select_device(torch, device)
    dtype = torch.bfloat16 if dev in ("mps", "cuda") else torch.float32
    cfg_t = transformers.AutoConfig.from_pretrained("google/embeddinggemma-2", vision_config=None, audio_config=None, local_files_only=True)
    proc_t = transformers.AutoProcessor.from_pretrained("google/embeddinggemma-2", local_files_only=True)
    try:
        model_t = transformers.AutoModel.from_pretrained("google/embeddinggemma-2", config=cfg_t, dtype=dtype, local_files_only=True)
    except TypeError:
        model_t = transformers.AutoModel.from_pretrained("google/embeddinggemma-2", config=cfg_t, torch_dtype=dtype, local_files_only=True)
    model_t.to(dev)
    load_lora_checkpoint(model_t, torch, ckpt_text, dropout=0.0, trainable=False)
    model_t.to(dev)
    model_t.eval()
    F_t = torch.nn.functional
    doc_txt_vecs: dict[str, list[float]] = {}
    sids_all = sorted(cards)
    with torch.no_grad():
        for start in range(0, len(sids_all), 8):
            ch = sids_all[start : start + 8]
            t_inp = proc_t(
                text=[f"title: CMF Specimen | text: {cards[s].affective_text}" for s in ch],
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(dev)
            th = model_t(**t_inp).last_hidden_state.float()
            tm = t_inp["attention_mask"].unsqueeze(-1).expand(th.size()).float()
            te_emb = F_t.normalize((th * tm).sum(dim=1) / tm.sum(dim=1).clamp(min=1e-9), p=2, dim=-1).cpu().tolist()
            for s, v in zip(ch, te_emb):
                doc_txt_vecs[s] = [float(x) for x in v]
            del t_inp, th, tm, te_emb
    del model_t
    if dev == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()
    text_best_cache_path = cache_dir / "catalog-eg2-lora-v2-text-best-text.json"
    CachedEmbeddingIndex(
        "google/embeddinggemma-2+lora_v2_text",
        "text",
        768,
        doc_txt_vecs,
        backend="embeddinggemma2",
    ).save(text_best_cache_path)

    lora_img_idx = CachedEmbeddingIndex.load(cache_dir / "catalog-eg2-lora-v2-image.json")
    lora_img_cid = {c: [float(x) for x in lora_img_idx.vectors[rep_sid_by_cid[c]]] for c in all_cids}
    lora_mv_cid = {
        c: _l2_py([0.55 * a + 0.45 * b for a, b in zip(lora_img_cid[c], frozen_img_mv[c])]) for c in all_cids
    }
    frozen_hybrid_mv = {
        c: _l2_py([0.55 * a + 0.45 * b for a, b in zip(frozen_img_g[c], frozen_img_mv[c])]) for c in all_cids
    }

    # Build strictly non-leaking structured facet BM25 index (ZERO affective_text in any M0-M7 index).
    def _run_m0_m7_for_pool(pool_cids: Sequence[str]) -> dict[str, Any]:
        bm25_meta = RetrievalIndex({c: cards[rep_sid_by_cid[c]].metadata_text() for c in pool_cids})

        def _cos_rank(qv: Sequence[float], doc_map: Mapping[str, Sequence[float]]) -> list[tuple[str, float]]:
            return sorted(
                ((o, sum(a * b for a, b in zip(qv, doc_map[o]))) for o in pool_cids),
                key=lambda item: (-item[1], item[0]),
            )

        ranks_by_model: dict[str, dict[str, list[str]]] = {
            m: {}
            for m in (
                "M0_bm25_metadata",
                "M1_frozen_eg2_global",
                "M2_text_lora_v2_global",
                "M3_joint_lora_v2_multiview",
                "M3b_text_lora_multiview",
                "M4_material_aware",
                "M5_multimodal_material_aware",
                "M6_physical_tier_c_aware",
                "M7_interactive_1click_oracle_sim",
            )
        }
        m6_non_top1_total = 0
        m7_recovered_up = 0
        m7_rank_deltas: list[int] = []
        for q_c in te:
            q_txt = aff_by_cid[q_c]
            q_spec = parse_property_query(q_txt)
            q_prof = profiles_by_cid[q_c]

            r_m0 = bm25_meta.rank(q_txt, expand=False)
            r_m1 = _cos_rank(frozen_q_512[q_c], frozen_img_g)
            r_m2 = _cos_rank(text_lora_q[q_c], frozen_img_g)
            r_m3 = _cos_rank(joint_lora_q[q_c], lora_mv_cid)
            r_m3b = _cos_rank(text_lora_q[q_c], frozen_hybrid_mv)
            r_f_mv = _cos_rank(frozen_q_512[q_c], frozen_img_mv)

            r_m4 = _weighted_rrf([(1.0, r_m2), (0.05, r_m0)], k=60)
            r_m5 = _weighted_rrf(
                [
                    (1.0, r_m2),
                    (0.6, r_m3b),
                    (0.15, r_m3),
                    (0.05, r_m0),
                ],
                k=60,
            )

            # M6 (unconstrained natural text): soft Tier-C tie-breaker without blind perceptual substrate veto
            m5_score_map = dict(r_m5)
            m6_scored: list[tuple[str, float]] = []
            for o in pool_cids:
                comp = score_property_compatibility(q_spec, profiles_by_cid[o])
                prop_bonus = 0.0005 * (float(comp["score"]) - 0.5)
                m6_scored.append((o, m5_score_map.get(o, 0.0) + prop_bonus))
            m6_scored.sort(key=lambda item: (-item[1], item[0]))

            # M7: simulated 1-click user choice between top-2 M6 candidates in property+visual space
            m6_order = [cid for cid, _ in m6_scored]
            c1, c2 = m6_order[0], (m6_order[1] if len(m6_order) > 1 else m6_order[0])
            s1 = 0.5 * compute_property_similarity(q_prof, profiles_by_cid[c1]) + 0.5 * sum(
                a * b for a, b in zip(frozen_img_g[q_c], frozen_img_g[c1])
            )
            s2 = 0.5 * compute_property_similarity(q_prof, profiles_by_cid[c2]) + 0.5 * sum(
                a * b for a, b in zip(frozen_img_g[q_c], frozen_img_g[c2])
            )
            chosen, rejected = (c1, c2) if s1 >= s2 else (c2, c1)
            m7_scored: list[tuple[str, float]] = []
            for cid, base_sc in m6_scored:
                pos_prop = compute_property_similarity(profiles_by_cid[chosen], profiles_by_cid[cid])
                rej_prop = compute_property_similarity(profiles_by_cid[rejected], profiles_by_cid[cid])
                pos_vis = sum(a * b for a, b in zip(frozen_img_g[chosen], frozen_img_g[cid]))
                rej_vis = sum(a * b for a, b in zip(frozen_img_g[rejected], frozen_img_g[cid]))
                pos_sim = 0.5 * pos_prop + 0.5 * pos_vis
                rej_sim = 0.5 * rej_prop + 0.5 * rej_vis
                adj = base_sc + 0.0018 * (pos_sim - 0.35 * rej_sim)
                m7_scored.append((cid, adj))
            m7_scored.sort(key=lambda item: (-item[1], item[0]))

            m6_rank = next((idx for idx, (o, _) in enumerate(m6_scored, 1) if o == q_c), len(pool_cids))
            m7_rank = next((idx for idx, (o, _) in enumerate(m7_scored, 1) if o == q_c), len(pool_cids))
            if m6_rank > 1:
                m6_non_top1_total += 1
                if m7_rank < m6_rank:
                    m7_recovered_up += 1
                m7_rank_deltas.append(m6_rank - m7_rank)

            ranks_by_model["M0_bm25_metadata"][q_c] = [c for c, _ in r_m0]
            ranks_by_model["M1_frozen_eg2_global"][q_c] = [c for c, _ in r_m1]
            ranks_by_model["M2_text_lora_v2_global"][q_c] = [c for c, _ in r_m2]
            ranks_by_model["M3_joint_lora_v2_multiview"][q_c] = [c for c, _ in r_m3]
            ranks_by_model["M3b_text_lora_multiview"][q_c] = [c for c, _ in r_m3b]
            ranks_by_model["M4_material_aware"][q_c] = [c for c, _ in r_m4]
            ranks_by_model["M5_multimodal_material_aware"][q_c] = [c for c, _ in r_m5]
            ranks_by_model["M6_physical_tier_c_aware"][q_c] = [c for c, _ in m6_scored]
            ranks_by_model["M7_interactive_1click_oracle_sim"][q_c] = [c for c, _ in m7_scored]

        metrics_by_model = {
            m: _score_list_to_metrics(
                te,
                pool_cids,
                q_map,
                cards=cards,
                rep_sid_by_cid=rep_sid_by_cid,
                profiles_by_cid=profiles_by_cid,
            )
            for m, q_map in ranks_by_model.items()
        }
        m0_r = metrics_by_model["M0_bm25_metadata"]
        m1_r = metrics_by_model["M1_frozen_eg2_global"]
        m3_r = metrics_by_model["M3_joint_lora_v2_multiview"]
        cleaned: dict[str, Any] = {}
        for m, mr in metrics_by_model.items():
            row = _strip_arrays(mr)
            if m != "M0_bm25_metadata":
                row["vs_m0_mrr"] = paired_bootstrap_significance(m0_r["per_query_rr"], mr["per_query_rr"], n_resamples=5000)
            if m != "M1_frozen_eg2_global":
                row["vs_m1_mrr"] = paired_bootstrap_significance(m1_r["per_query_rr"], mr["per_query_rr"], n_resamples=5000)
            if m in ("M5_multimodal_material_aware", "M6_physical_tier_c_aware", "M7_interactive_1click_oracle_sim"):
                row["vs_m3_compat_ndcg5"] = paired_bootstrap_significance(
                    m3_r["per_query_compat_ndcg5"], mr["per_query_compat_ndcg5"], n_resamples=5000
                )
            if m == "M7_interactive_1click_oracle_sim":
                row["non_top1_m6_count"] = m6_non_top1_total
                row["non_top1_recovery_count"] = m7_recovered_up
                row["non_top1_recovery_rate"] = round(m7_recovered_up / max(1, m6_non_top1_total), 4)
                row["non_top1_mean_rank_gain"] = (
                    round(sum(m7_rank_deltas) / len(m7_rank_deltas), 4) if m7_rank_deltas else 0.0
                )
            cleaned[m] = row
        return cleaned

    def _run_explicit_constraint_benchmark() -> dict[str, Any]:
        """Compare M2, M5, and M6 when explicit Tier-C UI constraints (material + gloss + avoid) are supplied."""
        bm25_meta_full = RetrievalIndex({c: cards[rep_sid_by_cid[c]].metadata_text() for c in all_cids})
        constrained_cids = [c for c in te if profiles_by_cid[c].material_family]

        def _cos_all(qv: Sequence[float], doc_map: Mapping[str, Sequence[float]]) -> list[tuple[str, float]]:
            return sorted(
                ((o, sum(a * b for a, b in zip(qv, doc_map[o]))) for o in all_cids),
                key=lambda item: (-item[1], item[0]),
            )

        ranks_exp: dict[str, dict[str, list[str]]] = {
            "M2_text_lora_v2_global": {},
            "M5_multimodal_material_aware": {},
            "M6_explicit_constraints": {},
        }
        sat5_map: dict[str, list[float]] = {k: [] for k in ranks_exp}
        viol5_map: dict[str, list[float]] = {k: [] for k in ranks_exp}
        for q_c in constrained_cids:
            q_txt = aff_by_cid[q_c]
            pq = profiles_by_cid[q_c]
            avoid_mf = "금속(Metals)" if pq.material_family != "금속(Metals)" else "플라스틱(Plastics)"
            exp_filters: dict[str, str] = {
                "material_family": pq.material_family,
                "avoid_material_family": avoid_mf,
            }
            if "gloss_gu" in pq.measurements:
                exp_filters["gloss_level"] = pq.measurements["gloss_gu"].band
            elif any(k in pq.appearance.casefold() for k in ("glossy", "metallic")):
                exp_filters["gloss_level"] = "glossy"
            elif any(k in pq.appearance.casefold() for k in ("rubber", "rough", "wood", "stone", "fabric")):
                exp_filters["gloss_level"] = "matte"
            q_spec_exp = parse_property_query(q_txt, explicit_filters=exp_filters)

            r_m0 = bm25_meta_full.rank(q_txt, expand=False)
            r_m2 = _cos_all(text_lora_q[q_c], frozen_img_g)
            r_m3 = _cos_all(joint_lora_q[q_c], lora_mv_cid)
            r_m3b = _cos_all(text_lora_q[q_c], frozen_hybrid_mv)
            r_f_mv = _cos_all(frozen_q_512[q_c], frozen_img_mv)
            r_m5 = _weighted_rrf(
                [(1.0, r_m2), (0.6, r_m3b), (0.15, r_m3), (0.05, r_m0)],
                k=60,
            )
            m5_scores = dict(r_m5)
            m6_scored: list[tuple[str, float]] = []
            for o in all_cids:
                comp = score_property_compatibility(q_spec_exp, profiles_by_cid[o])
                adj = 0.015 * (float(comp["score"]) - 0.5)
                if comp["status"] == "violated":
                    adj -= 0.035
                m6_scored.append((o, m5_scores.get(o, 0.0) + adj))
            m6_scored.sort(key=lambda item: (-item[1], item[0]))

            for m_key, r_list in (
                ("M2_text_lora_v2_global", r_m2),
                ("M5_multimodal_material_aware", r_m5),
                ("M6_explicit_constraints", m6_scored),
            ):
                order = [c for c, _ in r_list]
                ranks_exp[m_key][q_c] = order
                top5 = order[:5]
                viol_cnt = sum(
                    1
                    for o in top5
                    if score_property_compatibility(q_spec_exp, profiles_by_cid[o])["status"] == "violated"
                )
                viol5_map[m_key].append(viol_cnt / 5.0)
                sat5_map[m_key].append(1.0 - (viol_cnt / 5.0))

        summary_exp: dict[str, Any] = {}
        base_m5 = _score_list_to_metrics(
            constrained_cids,
            all_cids,
            ranks_exp["M5_multimodal_material_aware"],
            cards=cards,
            rep_sid_by_cid=rep_sid_by_cid,
            profiles_by_cid=profiles_by_cid,
        )
        for m_key, q_map in ranks_exp.items():
            met = _score_list_to_metrics(
                constrained_cids,
                all_cids,
                q_map,
                cards=cards,
                rep_sid_by_cid=rep_sid_by_cid,
                profiles_by_cid=profiles_by_cid,
            )
            row = _strip_arrays(met)
            row["explicit_constraint_sat5"] = round(sum(sat5_map[m_key]) / max(1, len(sat5_map[m_key])), 4)
            row["explicit_violation_at_5"] = round(sum(viol5_map[m_key]) / max(1, len(viol5_map[m_key])), 4)
            if m_key != "M5_multimodal_material_aware":
                row["vs_m5_explicit_sat5"] = paired_bootstrap_significance(
                    sat5_map["M5_multimodal_material_aware"], sat5_map[m_key], n_resamples=5000
                )
                row["vs_m5_compat_ndcg5"] = paired_bootstrap_significance(
                    base_m5["per_query_compat_ndcg5"], met["per_query_compat_ndcg5"], n_resamples=5000
                )
            summary_exp[m_key] = row
        return summary_exp

    m0_m7_report = {
        "mode": "stage4_m0_m7_comprehensive_ablation_leak_free",
        "leakage_audit": "Zero affective_text indexed in M0-M7; M0 uses strictly structured metadata_text().",
        "text_best_document_cache": str(text_best_cache_path),
        "test_queries": len(te),
        "unseen_36_pool": _run_m0_m7_for_pool(te),
        "full_182_pool": _run_m0_m7_for_pool(all_cids),
        "explicit_constraint_benchmark": _run_explicit_constraint_benchmark(),
    }
    if out_m0_m7 is not None:
        _save_outside_json(out_m0_m7, m0_m7_report)

    # ---- Composed Multimodal Retrieval (CIR): 1-to-1 unique targets across 182 clusters ----
    print("[stage4-4c] building Composed Multimodal Retrieval (CIR) benchmark across 182 clusters...", file=sys.stderr, flush=True)
    va_set = {c for c in all_cids if spec_map.get(rep_sid_by_cid[c], "train") == "val"}
    te_set = set(te)
    all_cir_cands: list[tuple[float, str, str, str]] = []
    for src_c in all_cids:
        p_src = profiles_by_cid[src_c]
        if not p_src.material_family:
            continue
        shared_lbl = p_src.material_family.split("(", 1)[0].strip()
        for tgt_c in all_cids:
            if tgt_c == src_c:
                continue
            p_tgt = profiles_by_cid[tgt_c]
            if p_tgt.material_family != p_src.material_family:
                continue
            diff_raw: list[str] = []
            if p_tgt.appearance and p_tgt.appearance != p_src.appearance:
                diff_raw.append(p_tgt.appearance)
            if p_tgt.color_type and p_tgt.color_type != p_src.color_type:
                diff_raw.append(p_tgt.color_type)
            diff_ko = _translate_tags_ko(diff_raw)
            if not diff_ko:
                continue
            cand_score = (
                (1.0 if p_tgt.appearance and p_tgt.appearance != p_src.appearance else 0.5)
                + (0.4 if tgt_c in te_set else (0.2 if tgt_c in va_set else 0.0))
                + (0.2 if src_c in te_set else 0.0)
            )
            mod_text = f"이 사진의 {shared_lbl} 바탕 느낌은 유지하되 {', '.join(diff_ko)} 방향으로 바꿔줘"
            all_cir_cands.append((cand_score, src_c, tgt_c, mod_text))

    all_cir_cands.sort(key=lambda item: (-item[0], item[1], item[2]))
    cir_pairs: list[dict[str, str]] = []
    used_srcs: set[str] = set()
    used_tgts: set[str] = set()
    for _, src_c, tgt_c, mod_text in all_cir_cands:
        if src_c in used_srcs or tgt_c in used_tgts:
            continue
        used_srcs.add(src_c)
        used_tgts.add(tgt_c)
        cir_pairs.append({"src_cid": src_c, "tgt_cid": tgt_c, "mod_text": mod_text})
        if len(cir_pairs) >= 60:
            break

    def _run_cir_model(ckpt: Path | None, gallery_vecs: Mapping[str, list[float]]) -> dict[str, Any]:
        dev = _select_device(torch, device)
        dtype = torch.bfloat16 if dev in ("mps", "cuda") else torch.float32
        cfg = transformers.AutoConfig.from_pretrained("google/embeddinggemma-2", audio_config=None, local_files_only=True)
        proc = transformers.AutoProcessor.from_pretrained("google/embeddinggemma-2", local_files_only=True)
        try:
            model = transformers.AutoModel.from_pretrained("google/embeddinggemma-2", config=cfg, dtype=dtype, local_files_only=True)
        except TypeError:
            model = transformers.AutoModel.from_pretrained("google/embeddinggemma-2", config=cfg, torch_dtype=dtype, local_files_only=True)
        model.to(dev)
        if ckpt is not None:
            load_lora_checkpoint(model, torch, ckpt, dropout=0.0, trainable=False)
            model.to(dev)
        model.eval()
        img_tok = getattr(proc, "image_token", "<|image|>")
        F = torch.nn.functional

        text_only_q: list[list[float]] = []
        img_only_q: list[list[float]] = []
        composed_q: list[list[float]] = []

        pil_cache = {
            p["src_cid"]: Image.open(
                io.BytesIO(read_image_bytes(resolved_wb, cards[rep_sid_by_cid[p["src_cid"]]].image_ref.target))  # type: ignore[union-attr]
            ).convert("RGB")
            for p in cir_pairs
        }

        with torch.no_grad():
            for start in range(0, len(cir_pairs), 4):
                ch = cir_pairs[start : start + 4]
                # 1) Modification text only
                ti = proc(
                    text=[f"task: search result | query: {p['mod_text']}" for p in ch],
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                ).to(dev)
                th = model(**ti).last_hidden_state.float()
                tm = ti["attention_mask"].unsqueeze(-1).expand(th.size()).float()
                te_v = F.normalize((th * tm).sum(dim=1) / tm.sum(dim=1).clamp(min=1e-9), p=2, dim=-1).cpu().tolist()
                text_only_q.extend([float(x) for x in v] for v in te_v)
                del ti, th, tm, te_v

                # 2) Source image only
                for p in ch:
                    img_only_q.append(list(gallery_vecs[p["src_cid"]]))

                # 3) Native Interleaved Composed (<|image|> + mod_text; allow 768 tokens for image + full text)
                ci = proc(
                    text=[f"task: search result | query: {img_tok} {p['mod_text']}" for p in ch],
                    images=[[pil_cache[p["src_cid"]]] for p in ch],
                    padding=True,
                    truncation=True,
                    max_length=768,
                    return_tensors="pt",
                ).to(dev)
                ch_h = model(**ci).last_hidden_state.float()
                ch_m = ci["attention_mask"].unsqueeze(-1).expand(ch_h.size()).float()
                ce_v = F.normalize((ch_h * ch_m).sum(dim=1) / ch_m.sum(dim=1).clamp(min=1e-9), p=2, dim=-1).cpu().tolist()
                composed_q.extend([float(x) for x in v] for v in ce_v)
                del ci, ch_h, ch_m, ce_v
                if dev == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                    torch.mps.empty_cache()

        del model
        if dev == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()

        methods: dict[str, dict[str, Any]] = {}
        raw_ranks: dict[str, list[int]] = {"text_only": [], "image_only": [], "late_rrf": [], "composed_native": []}
        for idx, pair in enumerate(cir_pairs):
            src_c = pair["src_cid"]
            tgt_c = pair["tgt_cid"]
            pool_ex_src = [c for c in all_cids if c != src_c]
            rt = sorted(((o, sum(a * b for a, b in zip(text_only_q[idx], gallery_vecs[o]))) for o in pool_ex_src), key=lambda x: (-x[1], x[0]))
            ri = sorted(((o, sum(a * b for a, b in zip(img_only_q[idx], gallery_vecs[o]))) for o in pool_ex_src), key=lambda x: (-x[1], x[0]))
            rf = reciprocal_rank_fusion({"text": rt, "image": ri}, k=60)
            rc = sorted(((o, sum(a * b for a, b in zip(composed_q[idx], gallery_vecs[o]))) for o in pool_ex_src), key=lambda x: (-x[1], x[0]))

            for m_key, r_list in (("text_only", rt), ("image_only", ri), ("late_rrf", rf), ("composed_native", rc)):
                pos = next(pos_i for pos_i, (o, _) in enumerate(r_list, 1) if o == tgt_c)
                raw_ranks[m_key].append(pos)

        n_p = max(1, len(cir_pairs))
        for m_key, pos_list in raw_ranks.items():
            methods[m_key] = {
                "pairs": n_p,
                "recall1": round(sum(r <= 1 for r in pos_list) / n_p, 4),
                "recall5": round(sum(r <= 5 for r in pos_list) / n_p, 4),
                "recall10": round(sum(r <= 10 for r in pos_list) / n_p, 4),
                "recall20": round(sum(r <= 20 for r in pos_list) / n_p, 4),
                "mrr": round(sum(1.0 / r for r in pos_list) / n_p, 4),
                "median_rank": float(median(pos_list)),
                "per_query_rr": [1.0 / r for r in pos_list],
            }
        methods["composed_vs_late_rrf_sig"] = paired_bootstrap_significance(
            methods["late_rrf"]["per_query_rr"], methods["composed_native"]["per_query_rr"], n_resamples=5000
        )
        methods["composed_vs_image_sig"] = paired_bootstrap_significance(
            methods["image_only"]["per_query_rr"], methods["composed_native"]["per_query_rr"], n_resamples=5000
        )
        for k in ("text_only", "image_only", "late_rrf", "composed_native"):
            methods[k].pop("per_query_rr", None)
        return methods

    cir_frozen = _run_cir_model(None, frozen_img_g)
    cir_text_lora_v2 = _run_cir_model(ckpt_text, frozen_img_g)
    cir_joint_lora_v2 = _run_cir_model(ckpt_joint, lora_img_cid)
    cir_report = {
        "mode": "stage4_composed_multimodal_retrieval",
        "pairs_evaluated": len(cir_pairs),
        "unique_sources": len({p["src_cid"] for p in cir_pairs}),
        "unique_targets": len({p["tgt_cid"] for p in cir_pairs}),
        "gallery_pool_size": len(all_cids) - 1,
        "frozen_eg2": cir_frozen,
        "text_lora_v2_eg2": cir_text_lora_v2,
        "joint_lora_v2_eg2": cir_joint_lora_v2,
    }
    if out_cir is not None:
        _save_outside_json(out_cir, cir_report)
    return m0_m7_report, cir_report


def run_webapp_e2e_eval(
    *,
    catalog_dir: Path = DEFAULT_CATALOG,
    workbook_path: Path | None = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    device: str = "auto",
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Run Stage 5 live HTTP E2E benchmark of Web Studio with real EG2 LoRA weights."""
    import base64
    import tempfile
    import threading
    import urllib.request

    from PIL import Image  # type: ignore[import-not-found]

    from cmf.webapp import create_server

    def _to_ref_b64(raw_bytes: bytes) -> str:
        im = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        im.thumbnail((384, 384))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=85)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    t0 = time.perf_counter()
    resolved_cat = catalog_dir.expanduser()
    resolved_wb = workbook_path.expanduser() if workbook_path else discover_default_workbook(resolved_cat)
    if resolved_wb is None:
        raise ValueError("Stage 5 webapp-e2e requires verified 2025 workbook.")

    cards, spec_map, all_cids, rep_sid_by_cid, profiles_by_cid = _load_cluster_context(resolved_cat, resolved_wb)
    te = [c for c in all_cids if spec_map.get(rep_sid_by_cid[c], "train") == "test"]
    ckpt_text = cache_dir / "eg2-cmf-lora-v2-text.pt"
    mv_vis_cache = cache_dir / "catalog-eg2-multiview-image.json"

    direct_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _http_json(method: str, url: str, payload: Mapping[str, Any] | None = None) -> tuple[dict[str, Any], float]:
        t_req = time.perf_counter()
        raw_data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json; charset=utf-8"} if payload is not None else {}
        req = urllib.request.Request(url, data=raw_data, headers=headers, method=method)
        with direct_opener.open(req, timeout=120) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return body, (time.perf_counter() - t_req) * 1000.0

    def _pctl(vals: Sequence[float], q: float) -> float:
        if not vals:
            return 0.0
        s = sorted(vals)
        idx = min(len(s) - 1, max(0, int(round((len(s) - 1) * q))))
        return round(float(s[idx]), 2)

    with tempfile.TemporaryDirectory() as tmpdir:
        server, _ = create_server(
            host="127.0.0.1",
            port=0,
            catalog_dir=resolved_cat,
            workbook_path=resolved_wb,
            use_workbook=True,
            sessions_dir=Path(tmpdir) / "sessions",
            embedding_caches=(f"eg2_lora_xmodal={mv_vis_cache}",),
            visual_cache=mv_vis_cache,
            device=device,
            lora_weights=ckpt_text,
        )
        host, port = server.server_address[:2]
        base_url = f"http://{host}:{port}"
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            meta_json, _ = _http_json("GET", f"{base_url}/api/meta")
            sess_res, _ = _http_json(
                "POST",
                f"{base_url}/api/ind/sessions",
                {
                    "condition": "diagnostic_pair",
                    "retrieval_mode": "eg2_lora_xmodal",
                    "use_feedback_rerank": False,
                },
            )
            sid = sess_res["session"]["session_id"]

            # Warmup single query (loads LoRA model once into MPS memory cleanly before measuring steady latencies)
            _ = _http_json(
                "POST",
                f"{base_url}/api/ind/sessions/{sid}/search",
                {"raw_brief": cards[rep_sid_by_cid[te[0]]].affective_text, "top": 20, "use_feedback_rerank": False},
            )

            # A. Zero-leak Live HTTP Cross-Modal Evaluation across 36 unseen test clusters (full 182 pool)
            def _eval_http_queries(short_only: bool) -> dict[str, Any]:
                hits_1 = 0
                hits_5 = 0
                hits_10 = 0
                hits_20 = 0
                rr20_list: list[float] = []
                lat_list: list[float] = []
                for q_c in te:
                    txt = cards[rep_sid_by_cid[q_c]].affective_text
                    if short_only:
                        txt = txt.split(".", 1)[0].strip() or txt
                    res, lat_ms = _http_json(
                        "POST",
                        f"{base_url}/api/ind/sessions/{sid}/search",
                        {"raw_brief": txt, "top": 20, "use_feedback_rerank": False, "clear_reference_image": True},
                    )
                    lat_list.append(lat_ms)
                    cands = res["search"]["candidates"]
                    ranked_cids = [
                        (cards[str(c["specimen_id"])].physical_cluster_id or str(c["specimen_id"]))
                        for c in cands
                    ]
                    pos = next((i for i, cid in enumerate(ranked_cids, 1) if cid == q_c), None)
                    if pos is not None:
                        if pos <= 1:
                            hits_1 += 1
                        if pos <= 5:
                            hits_5 += 1
                        if pos <= 10:
                            hits_10 += 1
                        if pos <= 20:
                            hits_20 += 1
                        rr20_list.append(1.0 / pos)
                    else:
                        rr20_list.append(0.0)
                n_q = max(1, len(te))
                return {
                    "queries": len(te),
                    "pool_size": len(all_cids),
                    "recall1": round(hits_1 / n_q, 4),
                    "recall5": round(hits_5 / n_q, 4),
                    "recall10": round(hits_10 / n_q, 4),
                    "recall20": round(hits_20 / n_q, 4),
                    "mrr20": round(sum(rr20_list) / n_q, 4),
                    "latency_ms_p50": _pctl(lat_list, 0.50),
                    "latency_ms_p95": _pctl(lat_list, 0.95),
                }

            xmodal_full_http = _eval_http_queries(short_only=False)
            xmodal_short_http = _eval_http_queries(short_only=True)

            # B. Live HTTP Composed Photo + Modification (20 unique-target pairs)
            va_set = {c for c in all_cids if spec_map.get(rep_sid_by_cid[c], "train") == "val"}
            te_set = set(te)
            cir_cands: list[tuple[float, str, str, str]] = []
            for src_c in all_cids:
                p_src = profiles_by_cid[src_c]
                if not p_src.material_family:
                    continue
                shared_lbl = p_src.material_family.split("(", 1)[0].strip()
                for tgt_c in all_cids:
                    if tgt_c == src_c or profiles_by_cid[tgt_c].material_family != p_src.material_family:
                        continue
                    p_tgt = profiles_by_cid[tgt_c]
                    diff_raw = []
                    if p_tgt.appearance and p_tgt.appearance != p_src.appearance:
                        diff_raw.append(p_tgt.appearance)
                    if p_tgt.color_type and p_tgt.color_type != p_src.color_type:
                        diff_raw.append(p_tgt.color_type)
                    diff_ko = _translate_tags_ko(diff_raw)
                    if not diff_ko:
                        continue
                    sc = (1.0 if p_tgt.appearance and p_tgt.appearance != p_src.appearance else 0.5) + (
                        0.4 if tgt_c in te_set else (0.2 if tgt_c in va_set else 0.0)
                    )
                    cir_cands.append((sc, src_c, tgt_c, f"이 사진의 {shared_lbl} 느낌을 {', '.join(diff_ko)} 방향으로 바꿔줘"))
            cir_cands.sort(key=lambda item: (-item[0], item[1], item[2]))
            cir20: list[tuple[str, str, str]] = []
            us, ut = set(), set()
            for _, s_c, t_c, m_txt in cir_cands:
                if s_c in us or t_c in ut:
                    continue
                us.add(s_c); ut.add(t_c)
                cir20.append((s_c, t_c, m_txt))
                if len(cir20) >= 20:
                    break

            c_r10 = 0
            c_r20 = 0
            c_rr20: list[float] = []
            c_lat: list[float] = []
            c_active_cnt = 0
            c_vis_added: list[int] = []
            for s_c, t_c, m_txt in cir20:
                ref_bytes = read_image_bytes(resolved_wb, cards[rep_sid_by_cid[s_c]].image_ref.target)  # type: ignore[union-attr]
                b64 = _to_ref_b64(ref_bytes)
                res, lat_ms = _http_json(
                    "POST",
                    f"{base_url}/api/ind/sessions/{sid}/search",
                    {"raw_brief": m_txt, "top": 20, "use_feedback_rerank": False, "reference_image_b64": b64},
                )
                c_lat.append(lat_ms)
                sr = res["search"]
                if sr.get("composed_active"):
                    c_active_cnt += 1
                c_vis_added.append(int((sr.get("union_sources") or {}).get("visual_only_added", 0)))
                ranked_cids = [
                    (cards[str(c["specimen_id"])].physical_cluster_id or str(c["specimen_id"]))
                    for c in sr["candidates"]
                ]
                pos = next((i for i, cid in enumerate(ranked_cids, 1) if cid == t_c), None)
                if pos is not None:
                    if pos <= 10:
                        c_r10 += 1
                    if pos <= 20:
                        c_r20 += 1
                    c_rr20.append(1.0 / pos)
                else:
                    c_rr20.append(0.0)

            # C. Multi-turn Reference-Photo Persistence + Clear + Explicit Property Filter Check
            s_pers, _ = _http_json(
                "POST",
                f"{base_url}/api/ind/sessions",
                {"condition": "diagnostic_pair", "retrieval_mode": "eg2_lora_xmodal", "use_feedback_rerank": False},
            )
            psid = s_pers["session"]["session_id"]
            sample_img = read_image_bytes(resolved_wb, cards[rep_sid_by_cid[te[0]]].image_ref.target)  # type: ignore[union-attr]
            sample_b64 = _to_ref_b64(sample_img)
            step1, _ = _http_json(
                "POST",
                f"{base_url}/api/ind/sessions/{psid}/search",
                {
                    "raw_brief": "차분한 무광 플라스틱",
                    "property_filters": {"material_family": "플라스틱(Plastics)", "gloss_level": "matte"},
                    "reference_image_b64": sample_b64,
                    "top": 10,
                },
            )
            step2, _ = _http_json(
                "POST",
                f"{base_url}/api/ind/sessions/{psid}/action",
                {"action": "set_keep_facet", "facet": "색상유형", "value": "Solid"},
            )
            step3, _ = _http_json(
                "POST",
                f"{base_url}/api/ind/sessions/{psid}/search",
                {"raw_brief": "차분한 무광 플라스틱", "clear_reference_image": True, "top": 10},
            )
            prop_clean_ok = all(
                ((c.get("property_compatibility") or {}).get("status") != "violated")
                for c in step1["search"]["candidates"][:5]
            )
            persistence_check = {
                "step1_ref_persisted": bool(step1["search"].get("has_persisted_reference_image")),
                "step2_facet_action_kept_ref": bool((step2.get("search") or {}).get("has_persisted_reference_image")),
                "step3_clear_ref_worked": not bool(step3["search"].get("has_persisted_reference_image")),
                "explicit_property_filter_top5_zero_violations": bool(prop_clean_ok),
            }

            report = {
                "mode": "stage5_webapp_live_http_e2e_eval",
                "wall_clock_seconds": round(time.perf_counter() - t0, 2),
                "server_meta": {
                    "lora_weights_active": meta_json.get("lora_weights_active"),
                    "active_lora_label": meta_json.get("active_lora_label"),
                    "active_visual_label": meta_json.get("active_visual_label"),
                    "composed_search_ready": meta_json.get("composed_search_ready"),
                    "retrieval_modes": meta_json.get("retrieval_modes"),
                },
                "live_http_cross_modal_full_query": xmodal_full_http,
                "live_http_cross_modal_short_query": xmodal_short_http,
                "live_http_composed_photo_edit": {
                    "pairs": len(cir20),
                    "composed_active_rate": round(c_active_cnt / max(1, len(cir20)), 4),
                    "mean_visual_only_union_added": round(sum(c_vis_added) / max(1, len(cir20)), 2),
                    "recall10": round(c_r10 / max(1, len(cir20)), 4),
                    "recall20": round(c_r20 / max(1, len(cir20)), 4),
                    "mrr20": round(sum(c_rr20) / max(1, len(cir20)), 4),
                    "latency_ms_p50": _pctl(c_lat, 0.50),
                    "latency_ms_p95": _pctl(c_lat, 0.95),
                },
                "multi_turn_persistence_and_filter_check": persistence_check,
            }
            if out_path is not None:
                _save_outside_json(out_path, report)
            return report
        finally:
            server.shutdown()
            server.server_close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p1 = sub.add_parser("modality-loss", help="Stage 4A: modality & soft-loss LoRA ablations")
    p1.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    p1.add_argument("--workbook", type=Path)
    p1.add_argument("--allviews-cache", type=Path, default=DEFAULT_ALLVIEWS_CACHE)
    p1.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p1.add_argument("--device", default="auto")
    p1.add_argument("--only", default="", help="Comma-separated run names")
    p1.add_argument("--out", type=Path, default=DEFAULT_RESULTS_V2 / "stage4-modality-loss-ablation.json")

    p2 = sub.add_parser("kfold-loco", help="Stage 4B: Group 5-fold, 5-seed, LOCO, and 3-seed Joint")
    p2.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    p2.add_argument("--workbook", type=Path)
    p2.add_argument("--allviews-cache", type=Path, default=DEFAULT_ALLVIEWS_CACHE)
    p2.add_argument("--device", default="auto")
    p2.add_argument("--only", default="", help="Comma-separated blocks: kfold,seeds_text,loco,joint_3seed")
    p2.add_argument("--out", type=Path, default=DEFAULT_RESULTS_V2 / "stage4-kfold-seed-loco.json")

    p3 = sub.add_parser("m0-m7-cir", help="Stage 4C: M0-M7 matrix and Composed Multimodal CIR benchmark")
    p3.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    p3.add_argument("--workbook", type=Path)
    p3.add_argument("--allviews-cache", type=Path, default=DEFAULT_ALLVIEWS_CACHE)
    p3.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p3.add_argument("--device", default="auto")
    p3.add_argument("--out-m0-m7", type=Path, default=DEFAULT_RESULTS_V2 / "stage4-m0-m7-ablation.json")
    p3.add_argument("--out-cir", type=Path, default=DEFAULT_RESULTS_V2 / "stage4-composed-cir.json")

    p4 = sub.add_parser("webapp-e2e", help="Stage 5: Live HTTP Web Studio E2E evaluation with LoRA weights")
    p4.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    p4.add_argument("--workbook", type=Path)
    p4.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p4.add_argument("--device", default="auto")
    p4.add_argument("--out", type=Path, default=DEFAULT_RESULTS_V2 / "stage5-webapp-e2e-eval.json")

    args = parser.parse_args(argv)
    if args.command == "modality-loss":
        only_list = [x.strip() for x in args.only.split(",") if x.strip()] or None
        rep = run_modality_loss_ablation(
            catalog_dir=args.catalog,
            workbook_path=args.workbook,
            allviews_cache=args.allviews_cache,
            cache_dir=args.cache_dir,
            device=args.device,
            only=only_list,
            out_path=args.out,
        )
        print(json.dumps(rep.get("selected_joint_winner", rep), ensure_ascii=False, indent=2))
        return 0
    if args.command == "kfold-loco":
        only_list = [x.strip() for x in args.only.split(",") if x.strip()] or None
        rep = run_kfold_seed_loco(
            catalog_dir=args.catalog,
            workbook_path=args.workbook,
            allviews_cache=args.allviews_cache,
            device=args.device,
            only=only_list,
            out_path=args.out,
        )
        print(json.dumps({"wall_clock_seconds": rep["wall_clock_seconds"], "mode": rep["mode"]}, ensure_ascii=False, indent=2))
        return 0
    if args.command == "m0-m7-cir":
        m_rep, c_rep = run_m0_m7_and_composed_cir(
            catalog_dir=args.catalog,
            workbook_path=args.workbook,
            allviews_cache=args.allviews_cache,
            cache_dir=args.cache_dir,
            device=args.device,
            out_m0_m7=args.out_m0_m7,
            out_cir=args.out_cir,
        )
        print(
            json.dumps(
                {
                    "m0_m7_182": m_rep["full_182_pool"],
                    "cir_text_lora_v2": c_rep["text_lora_v2_eg2"],
                    "cir_joint_lora_v2": c_rep["joint_lora_v2_eg2"],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    if args.command == "webapp-e2e":
        rep = run_webapp_e2e_eval(
            catalog_dir=args.catalog,
            workbook_path=args.workbook,
            cache_dir=args.cache_dir,
            device=args.device,
            out_path=args.out,
        )
        print(json.dumps(rep, ensure_ascii=False, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
