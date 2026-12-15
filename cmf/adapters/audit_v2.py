"""Stage 1 audit reproduction: universal LoRA verification, pool/length sensitivity, and honest vision baselines."""

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
import io
import json
from pathlib import Path
import re
from statistics import mean, median
import sys
import time
from typing import Any

from cmf.adapters.finetune import (
    _eval_cross_modal_clusters,
    _l2_py,
    _save_outside_json,
    _select_device,
    load_lora_checkpoint,
    paired_bootstrap_significance,
)
from cmf.adapters.multimodal import CachedEmbeddingIndex, truncate_matryoshka
from cmf.evidence import EvidenceCard, discover_default_workbook, load_evidence_cards
from cmf.splits import DEFAULT_CATALOG, build_catalog_splits
from cmf.workbook import read_image_bytes


DEFAULT_RESULTS_V2 = Path.home() / "Desktop" / "CMF-private" / "results" / "261213-v2"
# LEGACY: the v1 cross-modal checkpoint was trained/evaluated with queries truncated at 128 tokens.
# Numbers from it are superseded by the 512-token v2 / model_zoo runs; pass --ckpt explicitly to use another.
DEFAULT_LORA_CKPT = Path.home() / "Desktop" / "CMF-private" / "cache" / "embeddings" / "eg2-cmf-crossmodal-lora.pt"
DEFAULT_VIS64_CACHE = Path.home() / "Desktop" / "CMF-private" / "cache" / "embeddings" / "catalog-visual-cmf-image.json"

_FIRST_SENT_SPLIT_RE = re.compile(r"[.?!\n]+")


def extract_first_sentence(text: str) -> str:
    """Return text before the first sentence boundary (period, question, exclamation, newline)."""
    cleaned = str(text or "").strip()
    if not cleaned:
        return ""
    parts = [seg.strip() for seg in _FIRST_SENT_SPLIT_RE.split(cleaned) if seg.strip()]
    return parts[0] if parts else cleaned


def extract_material_family(raw_material: str) -> str:
    """Extract broad top-level material family before taxonomy '>' separator."""
    cleaned = str(raw_material or "").strip()
    if not cleaned or cleaned in ("-", "N/A", "none", "None"):
        return ""
    return cleaned.split(">", 1)[0].strip()


def _facet_label_for_audit(card: EvidenceCard, facet: str) -> str:
    if facet == "소재1_대분류":
        return extract_material_family(card.observed_facets().get("소재1", ""))
    raw = str(card.observed_facets().get(facet, "") or "").strip()
    if not raw or raw in ("-", "N/A", "none", "None"):
        return ""
    return raw.split("/", 1)[0].split(",", 1)[0].strip()


def summarize_facet_majority_vs_knn(
    cards: Mapping[str, EvidenceCard],
    rep_sids: Sequence[str],
    vectors: Mapping[str, Sequence[float]],
    *,
    facets: Sequence[str] = ("소재1_대분류", "외관느낌", "색상유형", "카테고리", "소재유형"),
) -> dict[str, Any]:
    """Compute k-NN purity alongside exact majority-class baseline and lift over majority."""
    norm_vecs = {sid: _l2_py(vectors[sid]) for sid in rep_sids if sid in vectors}
    active_sids = [sid for sid in rep_sids if sid in norm_vecs]
    facet_rows: dict[str, Any] = {}
    macro_t1: list[float] = []
    macro_maj: list[float] = []
    macro_lift: list[float] = []
    macro_p5: list[float] = []
    macro_mrr: list[float] = []

    for facet in facets:
        labeled: list[tuple[str, str]] = []
        counts: Counter[str] = Counter()
        for sid in active_sids:
            lbl = _facet_label_for_audit(cards[sid], facet)
            if lbl:
                labeled.append((sid, lbl))
                counts[lbl] += 1
        if len(labeled) < 5:
            continue

        n_lbl = len(labeled)
        maj_class, maj_count = counts.most_common(1)[0]
        maj_baseline = maj_count / n_lbl
        top1_hits = 0
        p5_sum = 0.0
        mrr_sum = 0.0
        for q_idx, (q_sid, q_lbl) in enumerate(labeled):
            qv = norm_vecs[q_sid]
            sims = []
            for o_idx, (o_sid, o_lbl) in enumerate(labeled):
                if o_idx == q_idx:
                    continue
                ov = norm_vecs[o_sid]
                sims.append((sum(a * b for a, b in zip(qv, ov)), o_lbl, o_sid))
            sims.sort(key=lambda item: (-item[0], item[2]))
            if sims and sims[0][1] == q_lbl:
                top1_hits += 1
            top5 = sims[:5]
            if top5:
                p5_sum += sum(1 for _, lbl, _ in top5 if lbl == q_lbl) / len(top5)
            for rank_i, (_, lbl, _) in enumerate(sims, 1):
                if lbl == q_lbl:
                    mrr_sum += 1.0 / rank_i
                    break

        t1 = top1_hits / n_lbl
        lift = t1 - maj_baseline
        p5 = p5_sum / n_lbl
        mrr = mrr_sum / n_lbl
        facet_rows[facet] = {
            "clusters": n_lbl,
            "classes": len(counts),
            "majority_class": maj_class,
            "majority_baseline": round(maj_baseline, 4),
            "top1": round(t1, 4),
            "lift_over_majority": round(lift, 4),
            "beats_majority": bool(t1 > maj_baseline),
            "p_at_5": round(p5, 4),
            "mrr": round(mrr, 4),
        }
        macro_t1.append(t1)
        macro_maj.append(maj_baseline)
        macro_lift.append(lift)
        macro_p5.append(p5)
        macro_mrr.append(mrr)

    n_f = max(1, len(macro_t1))
    return {
        "facets": facet_rows,
        "macro": {
            "majority_baseline": round(sum(macro_maj) / n_f, 4),
            "top1": round(sum(macro_t1) / n_f, 4),
            "lift_over_majority": round(sum(macro_lift) / n_f, 4),
            "p_at_5": round(sum(macro_p5) / n_f, 4),
            "mrr": round(sum(macro_mrr) / n_f, 4),
        },
    }


def split_twin_recovery(
    cards: Mapping[str, EvidenceCard],
    vectors: Mapping[str, Sequence[float]],
) -> dict[str, Any]:
    """Audit duplicate-specimen retrieval separately for identical-photo vs different-photo twins."""
    all_sids = sorted(sid for sid in cards if sid in vectors)
    norm_all = {sid: _l2_py(vectors[sid]) for sid in all_sids}
    by_cluster: dict[str, list[str]] = {}
    for sid in all_sids:
        cid = cards[sid].physical_cluster_id or sid
        by_cluster.setdefault(cid, []).append(sid)

    identical_groups: list[list[str]] = []
    different_groups: list[list[str]] = []
    for members in sorted(by_cluster.values()):
        if len(members) < 2:
            continue
        shas = {cards[s].image_ref.sha256 for s in members if cards[s].image_ref is not None}
        if len(shas) == 1:
            identical_groups.append(members)
        else:
            different_groups.append(members)

    def _eval_groups(groups: list[list[str]]) -> dict[str, Any]:
        queries = [sid for grp in groups for sid in grp]
        if not queries:
            return {"pairs": 0, "queries": 0, "top1": 0.0, "top5": 0.0, "mrr": 0.0, "details": []}
        ranks: list[int] = []
        details: list[dict[str, Any]] = []
        for grp in groups:
            grp_set = set(grp)
            for q_sid in grp:
                qv = norm_all[q_sid]
                ranked = sorted(
                    ((o_sid, sum(a * b for a, b in zip(qv, norm_all[o_sid]))) for o_sid in all_sids if o_sid != q_sid),
                    key=lambda item: (-item[1], item[0]),
                )
                pos = next(r_i for r_i, (o_sid, _) in enumerate(ranked, 1) if o_sid in grp_set)
                ranks.append(pos)
                details.append(
                    {
                        "query_id": q_sid,
                        "partner_ids": [p for p in grp if p != q_sid],
                        "partner_rank": pos,
                        "top_match_id": ranked[0][0] if ranked else "",
                    }
                )
        n_q = len(ranks)
        return {
            "pairs": len(groups),
            "queries": n_q,
            "top1": round(sum(r <= 1 for r in ranks) / n_q, 4),
            "top5": round(sum(r <= 5 for r in ranks) / n_q, 4),
            "mrr": round(sum(1.0 / r for r in ranks) / n_q, 4),
            "details": details,
        }

    return {
        "combined": _eval_groups(identical_groups + different_groups),
        "identical_photo_pairs": _eval_groups(identical_groups),
        "different_photo_pairs": _eval_groups(different_groups),
    }


def run_stage1_audit(
    *,
    catalog_dir: Path = DEFAULT_CATALOG,
    workbook_path: Path | None = None,
    ckpt_path: Path = DEFAULT_LORA_CKPT,
    vis64_cache: Path = DEFAULT_VIS64_CACHE,
    model_id: str = "google/embeddinggemma-2",
    device: str = "auto",
    local_files_only: bool = True,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Execute full Stage 1 independent audit and reproduction on cached EG2 LoRA checkpoint."""
    import torch  # type: ignore[import-not-found]
    import transformers  # type: ignore[import-not-found]
    from PIL import Image  # type: ignore[import-not-found]

    t0 = time.perf_counter()
    resolved_cat = catalog_dir.expanduser()
    resolved_wb = workbook_path.expanduser() if workbook_path else discover_default_workbook(resolved_cat)
    if resolved_wb is None:
        raise ValueError("Stage 1 audit requires verified 2025 workbook (.xlsx) for cluster photos.")
    cards = load_evidence_cards(resolved_cat, workbook_path=resolved_wb)
    splits = build_catalog_splits(resolved_cat, workbook_path=resolved_wb)
    spec_map: Mapping[str, str] = splits["specimen_splits"]  # type: ignore[assignment]

    cluster_members: dict[str, list[str]] = {}
    for sid in sorted(cards):
        cid = cards[sid].physical_cluster_id or sid
        cluster_members.setdefault(cid, []).append(sid)

    cluster_reps: dict[str, tuple[str, str]] = {}
    for cid, members in sorted(cluster_members.items()):
        rep_sid = members[0]
        cluster_reps[cid] = (rep_sid, spec_map.get(rep_sid, "train"))

    all_cids = sorted(cluster_reps)
    test_cids = [cid for cid in all_cids if cluster_reps[cid][1] == "test"]

    pil_by_sid: dict[str, Any] = {}
    for sid in sorted(cards):
        card = cards[sid]
        if card.image_ref is not None:
            raw_bytes = read_image_bytes(resolved_wb, card.image_ref.target)
            pil_by_sid[sid] = Image.open(io.BytesIO(raw_bytes)).convert("RGB")

    dev = _select_device(torch, device)
    dtype = torch.bfloat16 if dev in ("mps", "cuda") else torch.float32
    cfg = transformers.AutoConfig.from_pretrained(model_id, audio_config=None, local_files_only=local_files_only)
    proc = transformers.AutoProcessor.from_pretrained(model_id, local_files_only=local_files_only)
    try:
        model = transformers.AutoModel.from_pretrained(model_id, config=cfg, dtype=dtype, local_files_only=local_files_only)
    except TypeError:
        model = transformers.AutoModel.from_pretrained(model_id, config=cfg, torch_dtype=dtype, local_files_only=local_files_only)
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    model.to(dev)
    model.eval()
    img_tok = getattr(proc, "image_token", "<|image|>")

    # 1. Exact token length distribution across all 182 cluster texts
    tok_lens: list[int] = []
    for cid in all_cids:
        rep_sid = cluster_reps[cid][0]
        formatted = f"task: search result | query: {cards[rep_sid].affective_text}"
        tok = proc(text=[formatted], truncation=False, return_tensors="pt")
        tok_lens.append(int(tok["input_ids"].shape[1]))
    token_audit = {
        "clusters": len(tok_lens),
        "min_tokens": min(tok_lens),
        "median_tokens": float(median(tok_lens)),
        "mean_tokens": round(mean(tok_lens), 2),
        "max_tokens": max(tok_lens),
        "over_128_tokens": sum(1 for x in tok_lens if x > 128),
        "over_256_tokens": sum(1 for x in tok_lens if x > 256),
        "over_512_tokens": sum(1 for x in tok_lens if x > 512),
    }

    F = torch.nn.functional

    def _encode_all_images() -> dict[str, list[float]]:
        out: dict[str, list[float]] = {}
        sids = sorted(pil_by_sid)
        with torch.no_grad():
            for start in range(0, len(sids), 4):
                ch = sids[start : start + 4]
                inp = proc(
                    text=[img_tok for _ in ch],
                    images=[[pil_by_sid[s]] for s in ch],
                    padding=True,
                    return_tensors="pt",
                ).to(dev)
                h = model(**inp).last_hidden_state.float()
                m = inp["attention_mask"].unsqueeze(-1).expand(h.size()).float()
                emb = F.normalize((h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9), p=2, dim=-1).cpu().tolist()
                for s, vec in zip(ch, emb):
                    out[s] = vec
                del inp, h, m, emb
                if dev == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                    torch.mps.empty_cache()
        return out

    def _encode_queries(mode: str, max_len: int) -> dict[str, list[float]]:
        out: dict[str, list[float]] = {}
        with torch.no_grad():
            for start in range(0, len(all_cids), 4):
                ch = all_cids[start : start + 4]
                txts = []
                for cid in ch:
                    raw = cards[cluster_reps[cid][0]].affective_text
                    q_txt = extract_first_sentence(raw) if mode == "first_sentence" else raw
                    txts.append(f"task: search result | query: {q_txt}")
                inp = proc(
                    text=txts,
                    padding=True,
                    truncation=True,
                    max_length=max_len,
                    return_tensors="pt",
                ).to(dev)
                h = model(**inp).last_hidden_state.float()
                m = inp["attention_mask"].unsqueeze(-1).expand(h.size()).float()
                emb = F.normalize((h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9), p=2, dim=-1).cpu().tolist()
                for cid, vec in zip(ch, emb):
                    out[cid] = vec
                del inp, h, m, emb
                if dev == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                    torch.mps.empty_cache()
        return out

    length_specs = [
        ("first_sentence", "first_sentence", 512),
        ("128_tokens", "full", 128),
        ("256_tokens", "full", 256),
        ("512_tokens", "full", 512),
    ]

    print("[stage1-audit] encoding Frozen EG2 across 190 photos and 4 query length modes...", file=sys.stderr, flush=True)
    frozen_img_all = _encode_all_images()
    frozen_img_cid = {cid: frozen_img_all[cluster_reps[cid][0]] for cid in all_cids}
    frozen_queries = {label: _encode_queries(mode, mlen) for label, mode, mlen in length_specs}

    print("[stage1-audit] loading existing LoRA checkpoint & verifying weights...", file=sys.stderr, flush=True)
    ckpt_summary = load_lora_checkpoint(model, torch, ckpt_path, dropout=0.0, trainable=False)
    model.to(dev)
    model.eval()

    lora_img_all = _encode_all_images()
    lora_img_cid = {cid: lora_img_all[cluster_reps[cid][0]] for cid in all_cids}
    lora_queries = {label: _encode_queries(mode, mlen) for label, mode, mlen in length_specs}

    def _eval_cross_modal_in_pool(
        query_cids: Sequence[str],
        pool_cids: Sequence[str],
        q_vecs: Mapping[str, list[float]],
        img_vecs: Mapping[str, list[float]],
        *,
        dim: int = 768,
    ) -> tuple[dict[str, float], list[float], list[float]]:
        qn = {cid: _l2_py(q_vecs[cid][:dim]) for cid in query_cids}
        imn = {cid: _l2_py(img_vecs[cid][:dim]) for cid in pool_cids}
        ranks: list[int] = []
        rr: list[float] = []
        r5: list[float] = []
        for cid in query_cids:
            qv = qn[cid]
            ranked = sorted(
                ((o, sum(a * b for a, b in zip(qv, imn[o]))) for o in pool_cids),
                key=lambda item: (-item[1], item[0]),
            )
            pos = next(idx for idx, (o, _) in enumerate(ranked, 1) if o == cid)
            ranks.append(pos)
            rr.append(1.0 / pos)
            r5.append(1.0 if pos <= 5 else 0.0)
        n = len(query_cids)
        return (
            {
                "queries": n,
                "pool_size": len(pool_cids),
                "recall1": round(sum(r <= 1 for r in ranks) / n, 4),
                "recall5": round(sum(r <= 5 for r in ranks) / n, 4),
                "recall10": round(sum(r <= 10 for r in ranks) / n, 4),
                "mrr": round(sum(rr) / n, 4),
                "median_rank": float(median(ranks)),
            },
            rr,
            r5,
        )

    pool_length_matrix: dict[str, Any] = {}
    for pool_name, pool_cids in (("unseen_36_pool", test_cids), ("full_182_pool", all_cids)):
        per_len: dict[str, Any] = {}
        for label, _, _ in length_specs:
            f_met, f_rr, f_r5 = _eval_cross_modal_in_pool(test_cids, pool_cids, frozen_queries[label], frozen_img_cid)
            l_met, l_rr, l_r5 = _eval_cross_modal_in_pool(test_cids, pool_cids, lora_queries[label], lora_img_cid)
            per_len[label] = {
                "frozen": f_met,
                "lora": l_met,
                "delta_recall1": round(l_met["recall1"] - f_met["recall1"], 4),
                "delta_recall5": round(l_met["recall5"] - f_met["recall5"], 4),
                "delta_mrr": round(l_met["mrr"] - f_met["mrr"], 4),
                "bootstrap_mrr": paired_bootstrap_significance(f_rr, l_rr, n_resamples=5000),
                "bootstrap_r5": paired_bootstrap_significance(f_r5, l_r5, n_resamples=5000),
            }
        pool_length_matrix[pool_name] = per_len

    # Honest Vision k-NN audit with explicit majority baselines + split twin recovery
    rep_sids = [cluster_reps[cid][0] for cid in all_cids]
    vision_honest: dict[str, Any] = {
        "frozen_eg2_768d": {
            "knn_purity": summarize_facet_majority_vs_knn(cards, rep_sids, frozen_img_all),
            "twin_recovery": split_twin_recovery(cards, frozen_img_all),
        },
        "lora_eg2_768d": {
            "knn_purity": summarize_facet_majority_vs_knn(cards, rep_sids, lora_img_all),
            "twin_recovery": split_twin_recovery(cards, lora_img_all),
        },
    }
    if vis64_cache.expanduser().is_file():
        vis64_idx = CachedEmbeddingIndex.load(vis64_cache)
        vision_honest["visual_64d"] = {
            "knn_purity": summarize_facet_majority_vs_knn(cards, rep_sids, vis64_idx.vectors),
            "twin_recovery": split_twin_recovery(cards, vis64_idx.vectors),
        }

    report = {
        "mode": "stage1_independent_audit_and_reproduction",
        "model_id": model_id,
        "device": dev,
        "wall_clock_seconds": round(time.perf_counter() - t0, 2),
        "checkpoint_audit": ckpt_summary,
        "token_length_audit": token_audit,
        "pool_and_length_sensitivity": pool_length_matrix,
        "honest_vision_audit": vision_honest,
    }
    if out_path is not None:
        _save_outside_json(out_path, report)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--workbook", type=Path)
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_LORA_CKPT)
    parser.add_argument("--vis64-cache", type=Path, default=DEFAULT_VIS64_CACHE)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    parser.add_argument("--out", type=Path, default=DEFAULT_RESULTS_V2 / "stage1-audit-repro.json")
    args = parser.parse_args(argv)
    report = run_stage1_audit(
        catalog_dir=args.catalog,
        workbook_path=args.workbook,
        ckpt_path=args.ckpt,
        vis64_cache=args.vis64_cache,
        device=args.device,
        local_files_only=True,
        out_path=args.out,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
