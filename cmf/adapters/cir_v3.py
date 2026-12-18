"""EG2-CMF-v3: Modality-balanced composed pooling + Anchor-negative CIR + Verified-facet Soft-Positive LoRA.

Strictly adheres to repository claim-hygiene and settled decisions:
- Zero Tier-C extracted numerical estimates enter training or soft-positive similarity weights.
- ``외관느낌`` is treated strictly as multi-tag appearance descriptors, never as gloss ground truth.
- All CIR training, validation, and test triplets are constructed strictly within their respective
  physical-cluster splits (zero cross-split cluster or text leakage).
- Heavy ML imports (torch, transformers, PIL) are lazy; core imports stay Python 3.10+ stdlib-only.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Mapping, Sequence
import io
import json
import math
import os
from pathlib import Path
from random import Random
import re
import sys
import time
from typing import Any

from cmf.adapters.ablation_v2 import DEFAULT_ALLVIEWS_CACHE, _TAG_KO_MAP
from cmf.adapters.audit_v2 import extract_material_family
from cmf.adapters.finetune import (
    _SENT_SPLIT_V2_RE,
    _import_torch,
    _l2_py,
    _save_outside_json,
    _select_device,
    _validate_external_out,
    build_multi_view_queries,
    evaluate_cross_modal_comprehensive,
    inject_lora_layers,
    paired_bootstrap_significance,
    soft_multi_positive_matryoshka_loss,
)
from cmf.adapters.model_zoo import build_group_folds, fold_split
from cmf.evidence import EvidenceCard, discover_default_workbook, load_evidence_cards
from cmf.splits import DEFAULT_CATALOG, build_catalog_splits
from cmf.workbook import read_image_bytes


DEFAULT_CACHE_DIR = Path.home() / "Desktop" / "CMF-private" / "cache" / "embeddings"
DEFAULT_OUT_PATH = Path.home() / "Desktop" / "CMF-private" / "results" / "261218" / "cir_v3_kfold_ablation.json"
DEFAULT_PROD_CKPT = DEFAULT_CACHE_DIR / "eg2-cmf-lora-v3-cir.pt"
EG2_MODEL_ID = "google/embeddinggemma-2"
EG2_QUERY_PREFIX = "task: search result | query: "
_CLAUSE_SPLIT_RE = re.compile(r"[.!?。\n]+|,\s+|;\s+")


def _atomic_tags(raw: str) -> set[str]:
    return {tok.strip().casefold() for tok in str(raw or "").split(",") if tok.strip()}


def _translate_tag_set(tags: Sequence[str]) -> list[str]:
    out: list[str] = []
    for raw in tags:
        tok = raw.strip()
        if not tok:
            continue
        ko = _TAG_KO_MAP.get(tok.casefold(), tok)
        if ko not in out:
            out.append(ko)
    return out


def _verified_material_family(card: EvidenceCard) -> str:
    if card.input_join_status != "verified_code_match":
        return ""
    return extract_material_family(str(card.input_facets.get("소재1", "")))


def compute_verified_facet_similarity(left: EvidenceCard, right: EvidenceCard) -> float:
    """Compute code-verified categorical facet compatibility in [0.0, 1.0] with zero Tier-C numbers.

    Unverified INPUT joins return 0.0 so unverified metadata never shapes soft-positive targets.
    ``외관느낌`` is compared purely by multi-label atomic tag Jaccard (never as gloss truth).
    """
    if (
        left.input_join_status != "verified_code_match"
        or right.input_join_status != "verified_code_match"
    ):
        return 0.0

    lf = left.input_facets
    rf = right.input_facets
    weighted: list[tuple[float, float]] = []

    l_mat1 = str(lf.get("소재1", "")).strip()
    r_mat1 = str(rf.get("소재1", "")).strip()
    l_fam = _verified_material_family(left)
    r_fam = _verified_material_family(right)
    if l_mat1 and r_mat1:
        if l_mat1.casefold() == r_mat1.casefold():
            weighted.append((0.35, 1.0))
        elif l_fam and l_fam == r_fam and l_fam != "미분류":
            weighted.append((0.35, 0.5))
        else:
            weighted.append((0.35, 0.0))

    l_mtype = str(lf.get("소재유형", "")).strip()
    r_mtype = str(rf.get("소재유형", "")).strip()
    if l_mtype and r_mtype:
        weighted.append((0.12, 1.0 if l_mtype.casefold() == r_mtype.casefold() else 0.0))

    l_col = str(lf.get("색상유형", "")).strip()
    r_col = str(rf.get("색상유형", "")).strip()
    if l_col and r_col:
        weighted.append((0.15, 1.0 if l_col.casefold() == r_col.casefold() else 0.0))

    l_surf = str(lf.get("표면처리", "")).strip()
    r_surf = str(rf.get("표면처리", "")).strip()
    if l_surf and r_surf:
        l_st = _atomic_tags(l_surf)
        r_st = _atomic_tags(r_surf)
        if l_st and r_st:
            weighted.append((0.18, len(l_st & r_st) / len(l_st | r_st)))

    l_app = _atomic_tags(lf.get("외관느낌", ""))
    r_app = _atomic_tags(rf.get("외관느낌", ""))
    if l_app and r_app:
        weighted.append((0.20, len(l_app & r_app) / len(l_app | r_app)))

    if not weighted:
        return 0.0
    denom = sum(w for w, _ in weighted)
    return round(sum(w * val for w, val in weighted) / denom, 4)


def _extract_sensory_clauses(card: EvidenceCard) -> list[str]:
    """Extract clean sensory clauses stripped of specimen names/codes for within-split CIR deltas."""
    raw = str(card.affective_text or "").strip()
    if not raw:
        return []
    forbidden = {t.casefold() for t in (card.name, card.code, card.specimen_id) if t and len(t.strip()) >= 2}
    clauses: list[str] = []
    for piece in _CLAUSE_SPLIT_RE.split(raw):
        cl = piece.strip(" -·•\t\r\n\"'")
        if not (14 <= len(cl) <= 84):
            continue
        low = cl.casefold()
        if any(f in low for f in forbidden):
            continue
        clauses.append(cl)
    if not clauses:
        sents = [s.strip() for s in _SENT_SPLIT_V2_RE.split(raw) if 12 <= len(s.strip()) <= 96]
        clauses = sents[:2]
    return clauses


def build_split_cir_triplets(
    split_cids: Sequence[str],
    cards: Mapping[str, EvidenceCard],
    rep_sid_by_cid: Mapping[str, str],
    *,
    kind: str = "facet_delta",
    one_to_one: bool = True,
    max_pairs: int = 80,
    max_per_src: int = 4,
    seed: int = 2025,
) -> list[dict[str, str]]:
    """Build CIR triplets strictly inside ``split_cids`` (zero cross-split cluster leakage).

    ``kind="facet_delta"`` uses ONLY code-verified facet differences (zero target affective_text words).
    ``kind="sensory_delta"`` uses natural Korean sensory clause contrasts within ``split_cids``.
    """
    if kind not in ("facet_delta", "sensory_delta"):
        raise ValueError(f"Unsupported CIR triplet kind: {kind}")

    allowed = set(split_cids)
    ordered_cids = sorted(c for c in split_cids if c in rep_sid_by_cid)
    rng = Random(seed)
    candidates: list[tuple[float, str, str, str]] = []

    for src_c in ordered_cids:
        src_card = cards[rep_sid_by_cid[src_c]]
        src_fam = _verified_material_family(src_card)
        src_base_ko = src_fam.split("(", 1)[0].strip() if src_fam and src_fam != "미분류" else src_card.category

        for tgt_c in ordered_cids:
            if tgt_c == src_c:
                continue
            tgt_card = cards[rep_sid_by_cid[tgt_c]]
            tgt_fam = _verified_material_family(tgt_card)

            same_fam = bool(src_fam and src_fam != "미분류" and src_fam == tgt_fam)
            same_cat = src_card.category == tgt_card.category
            if not (same_fam or same_cat):
                continue

            if kind == "facet_delta":
                if (
                    src_card.input_join_status != "verified_code_match"
                    or tgt_card.input_join_status != "verified_code_match"
                ):
                    continue
                sf = src_card.input_facets
                tf = tgt_card.input_facets
                s_app = _atomic_tags(sf.get("외관느낌", ""))
                t_app = _atomic_tags(tf.get("외관느낌", ""))
                added_app = _translate_tag_set(sorted(t_app - s_app))
                removed_app = _translate_tag_set(sorted(s_app - t_app))

                add_parts: list[str] = list(added_app)
                s_surf = str(sf.get("표면처리", "")).strip()
                t_surf = str(tf.get("표면처리", "")).strip()
                if t_surf and t_surf.casefold() != s_surf.casefold():
                    add_parts.extend(_translate_tag_set(t_surf.split(",")))

                s_col = str(sf.get("색상유형", "")).strip()
                t_col = str(tf.get("색상유형", "")).strip()
                if t_col and t_col.casefold() != s_col.casefold():
                    add_parts.extend(_translate_tag_set([t_col]))

                # Require at least one visually observable appearance/surface/color delta.
                if not add_parts and not removed_app:
                    continue

                s_mat1 = str(sf.get("소재1", "")).strip()
                t_mat1 = str(tf.get("소재1", "")).strip()
                if same_fam and t_mat1 and t_mat1.casefold() != s_mat1.casefold():
                    leaf_mat = t_mat1.split(">")[-1].split("(", 1)[0].strip()
                    if leaf_mat and leaf_mat not in src_base_ko:
                        add_parts.append(f"{leaf_mat} 소재감")

                dedup_add: list[str] = []
                for p in add_parts:
                    if p and p not in dedup_add:
                        dedup_add.append(p)
                if not dedup_add:
                    continue

                # Prefer clean 1-to-2 facet edits over completely unrelated jumps.
                n_edits = len(dedup_add) + len(removed_app)
                specificity = 2.0 if 1 <= len(dedup_add) <= 2 else (1.2 if len(dedup_add) <= 3 else 0.6)
                score = (1.5 if same_fam else 0.7) + specificity - 0.08 * n_edits + rng.uniform(0.0, 0.05)

                if removed_app:
                    mod_text = (
                        f"이 사진의 {src_base_ko} 바탕은 유지하되 {', '.join(removed_app[:2])} 인상은 줄이고 "
                        f"{', '.join(dedup_add[:3])} 방향으로 바꿔줘"
                    )
                else:
                    mod_text = f"이 사진의 {src_base_ko} 바탕 느낌은 유지하되 {', '.join(dedup_add[:3])} 방향으로 바꿔줘"
                candidates.append((score, src_c, tgt_c, mod_text))

            else:
                src_clauses = _extract_sensory_clauses(src_card)
                tgt_clauses = _extract_sensory_clauses(tgt_card)
                if not tgt_clauses:
                    continue
                tgt_cl = tgt_clauses[0]
                src_cl = src_clauses[0] if src_clauses else ""
                if src_cl and src_cl == tgt_cl:
                    continue
                sim = compute_verified_facet_similarity(src_card, tgt_card)
                # Pair specimens that share a base anchor (0.20 <= sim <= 0.85) so relative edits are meaningful.
                band_bonus = 1.2 if 0.15 <= sim <= 0.80 else 0.4
                score = (1.3 if same_fam else 0.7) + band_bonus + rng.uniform(0.0, 0.05)
                if src_cl:
                    mod_text = (
                        f"이 시편 사진의 {src_base_ko} 기본 바탕에서 '{src_cl[:34]}' 느낌은 덜어내고, "
                        f"'{tgt_cl}' 인상으로 바꿔줘"
                    )
                else:
                    mod_text = f"이 시편 사진의 {src_base_ko} 바탕을 유지하면서 '{tgt_cl}' 인상으로 바꿔줘"
                candidates.append((score, src_c, tgt_c, mod_text))

    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
    triplets: list[dict[str, str]] = []
    used_srcs: set[str] = set()
    used_tgts: set[str] = set()
    per_src_counts: dict[str, int] = defaultdict(int)

    for _, src_c, tgt_c, mod_text in candidates:
        if src_c not in allowed or tgt_c not in allowed:
            raise AssertionError("Cross-split cluster leakage in CIR triplet builder.")
        if one_to_one:
            if src_c in used_srcs or tgt_c in used_tgts:
                continue
            used_srcs.add(src_c)
            used_tgts.add(tgt_c)
        else:
            if per_src_counts[src_c] >= max_per_src:
                continue
            per_src_counts[src_c] += 1

        triplets.append(
            {
                "src_cid": src_c,
                "tgt_cid": tgt_c,
                "mod_text": mod_text,
                "kind": kind,
            }
        )
        if len(triplets) >= max_pairs:
            break
    return triplets


def modality_balanced_pool_tensor(
    torch: Any,
    hidden: Any,
    attention_mask: Any,
    input_ids: Any | None,
    image_token_id: int | None,
    *,
    text_weight: float = 0.75,
) -> Any:
    """Differentiable modality-balanced pooling over <|image|> span and post-image instruction span.

    When no image tokens are present, reduces identically to standard masked mean pooling.
    When both image tokens (256 positions) and post-image text instruction tokens (~15-35 positions)
    are present, prevents the 256 image tokens from drowning the cross-attended instruction representation.
    """
    F = torch.nn.functional
    valid = attention_mask.float()
    if input_ids is None or image_token_id is None:
        exp = valid.unsqueeze(-1).expand(hidden.size())
        return F.normalize((hidden * exp).sum(dim=1) / exp.sum(dim=1).clamp(min=1e-9), p=2, dim=-1)

    w = min(1.0, max(0.0, float(text_weight)))
    bsz, seq_len, _ = hidden.shape
    pos_idx = torch.arange(seq_len, device=hidden.device).unsqueeze(0).expand(bsz, seq_len)
    is_img = (input_ids == int(image_token_id)) & (valid > 0.0)
    has_img = is_img.any(dim=1)

    last_img_pos = torch.where(
        is_img,
        pos_idx,
        torch.full_like(pos_idx, -1),
    ).max(dim=1, keepdim=True).values
    is_post_txt = (pos_idx > last_img_pos) & (valid > 0.0) & (~is_img)

    img_m = is_img.float().unsqueeze(-1)
    txt_m = is_post_txt.float().unsqueeze(-1)
    img_cnt = img_m.sum(dim=1)
    txt_cnt = txt_m.sum(dim=1)

    v_img = F.normalize((hidden * img_m).sum(dim=1) / img_cnt.clamp(min=1.0), p=2, dim=-1)
    v_txt = F.normalize((hidden * txt_m).sum(dim=1) / txt_cnt.clamp(min=1.0), p=2, dim=-1)

    all_m = valid.unsqueeze(-1)
    v_all = F.normalize((hidden * all_m).sum(dim=1) / all_m.sum(dim=1).clamp(min=1e-9), p=2, dim=-1)

    both = has_img.unsqueeze(-1) & (txt_cnt > 0.0)
    only_img = has_img.unsqueeze(-1) & (txt_cnt <= 0.0)
    fused = torch.where(
        both,
        (1.0 - w) * v_img + w * v_txt,
        torch.where(only_img, v_img, v_all),
    )
    return F.normalize(fused, p=2, dim=-1)


def score_cir_triplets(
    triplets: Sequence[Mapping[str, str]],
    query_vecs: Sequence[Sequence[float]],
    gallery_vecs: Mapping[str, Sequence[float]],
    *,
    pool_cids: Sequence[str],
    dim: int = 768,
) -> dict[str, Any]:
    """Score CIR queries against ``pool_cids`` (excluding ``src_cid`` per standard CIR protocol, plus anchor stickiness)."""
    if len(triplets) != len(query_vecs):
        raise ValueError("triplets and query_vecs length mismatch.")
    if not triplets:
        return {
            "queries": 0,
            "recall1": 0.0,
            "recall5": 0.0,
            "recall10": 0.0,
            "mrr": 0.0,
            "anchor_top1_stickiness": 0.0,
            "per_query_rr": [],
        }

    imn = {c: _l2_py(gallery_vecs[c][:dim]) for c in pool_cids}
    ranks: list[int] = []
    rr: list[float] = []
    r5: list[float] = []
    anchor_stuck = 0

    for item, q_raw in zip(triplets, query_vecs):
        src_c = item["src_cid"]
        tgt_c = item["tgt_cid"]
        qv = _l2_py(q_raw[:dim])
        full_ranked = sorted(
            ((o_cid, sum(a * b for a, b in zip(qv, imn[o_cid]))) for o_cid in pool_cids),
            key=lambda pair: (-pair[1], pair[0]),
        )
        if full_ranked and full_ranked[0][0] == src_c:
            anchor_stuck += 1
        non_src = [o_cid for o_cid, _ in full_ranked if o_cid != src_c]
        pos = next(idx for idx, o_cid in enumerate(non_src, 1) if o_cid == tgt_c)
        ranks.append(pos)
        rr.append(1.0 / pos)
        r5.append(1.0 if pos <= 5 else 0.0)

    n = len(triplets)
    return {
        "queries": n,
        "pool_size_excl_anchor": len(pool_cids) - 1,
        "dim": dim,
        "recall1": round(sum(r <= 1 for r in ranks) / n, 4),
        "recall5": round(sum(r <= 5 for r in ranks) / n, 4),
        "recall10": round(sum(r <= 10 for r in ranks) / n, 4),
        "mrr": round(sum(rr) / n, 4),
        "anchor_top1_stickiness": round(anchor_stuck / n, 4),
        "per_query_rr": rr,
        "per_query_r5": r5,
    }


def _strip_per_query(metrics: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in metrics.items() if not k.startswith("per_query_")}


def _encode_text_queries(
    model: Any,
    proc: Any,
    torch: Any,
    texts: Sequence[str],
    *,
    dev: str,
    max_length: int = 512,
    batch_size: int = 16,
) -> list[list[float]]:
    model.eval()
    F = torch.nn.functional
    out: list[list[float]] = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            ch = [EG2_QUERY_PREFIX + t for t in texts[start : start + batch_size]]
            inp = proc(
                text=ch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(dev)
            h = model(**inp).last_hidden_state.float()
            m = inp["attention_mask"].unsqueeze(-1).expand(h.size()).float()
            emb = F.normalize((h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9), p=2, dim=-1).cpu().tolist()
            out.extend([float(x) for x in row] for row in emb)
            del inp, h, m, emb
    return out


def _encode_composed_triplets(
    model: Any,
    proc: Any,
    torch: Any,
    triplets: Sequence[Mapping[str, str]],
    pil_by_cid: Mapping[str, Any],
    *,
    dev: str,
    pooling: str = "balanced",
    text_weight: float = 0.75,
    batch_size: int = 8,
) -> list[list[float]]:
    model.eval()
    F = torch.nn.functional
    img_tok = getattr(proc, "image_token", "<|image|>")
    img_tok_id = getattr(proc, "image_token_id", None)
    out: list[list[float]] = []
    with torch.no_grad():
        for start in range(0, len(triplets), batch_size):
            ch = triplets[start : start + batch_size]
            inp = proc(
                text=[f"{EG2_QUERY_PREFIX}{img_tok} {p['mod_text']}" for p in ch],
                images=[[pil_by_cid[p["src_cid"]]] for p in ch],
                padding=True,
                truncation=True,
                max_length=768,
                return_tensors="pt",
            ).to(dev)
            h = model(**inp).last_hidden_state.float()
            if pooling == "naive":
                m = inp["attention_mask"].unsqueeze(-1).expand(h.size()).float()
                emb = F.normalize((h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9), p=2, dim=-1)
            else:
                emb = modality_balanced_pool_tensor(
                    torch,
                    h,
                    inp["attention_mask"],
                    inp.get("input_ids"),
                    img_tok_id,
                    text_weight=text_weight,
                )
            out.extend([float(x) for x in row] for row in emb.cpu().tolist())
            del inp, h, emb
    return out


def train_and_eval_fold_condition(
    *,
    condition: str,
    base_model_factory: Any,
    proc: Any,
    torch: Any,
    dev: str,
    cards: Mapping[str, EvidenceCard],
    rep_sid_by_cid: Mapping[str, str],
    all_cids: Sequence[str],
    train_cids: Sequence[str],
    val_cids: Sequence[str],
    test_cids: Sequence[str],
    target_img_vecs: Mapping[str, Sequence[float]],
    global_img_vecs: Mapping[str, Sequence[float]],
    pil_views_by_cid: Mapping[str, Mapping[str, Any]],
    facet_sim_matrix: Mapping[tuple[str, str], float],
    rank: int = 8,
    alpha: float = 16.0,
    last_n_text_layers: int = 8,
    lr: float = 1.5e-4,
    epochs: int = 8,
    patience: int = 3,
    batch_size: int = 8,
    cir_batch_size: int = 4,
    soft_alpha: float = 0.22,
    composed_text_weight: float = 0.80,
    seed: int = 2025,
    save_lora_path: Path | None = None,
) -> dict[str, Any]:
    """Train (or evaluate frozen) one condition on a strict physical-cluster split."""
    if (set(train_cids) & set(val_cids)) or (set(train_cids) & set(test_cids)) or (set(val_cids) & set(test_cids)):
        raise RuntimeError("Physical cluster leakage detected across train/val/test.")

    torch.manual_seed(seed)
    rng = Random(seed)
    model, cfg = base_model_factory()
    img_tok = getattr(proc, "image_token", "<|image|>")
    img_tok_id = getattr(proc, "image_token_id", None)
    F = torch.nn.functional

    pil_global = {c: pil_views_by_cid[c]["global"] for c in all_cids}
    val_cir = (
        build_split_cir_triplets(val_cids, cards, rep_sid_by_cid, kind="facet_delta", one_to_one=True, max_pairs=24, seed=seed)
        + build_split_cir_triplets(val_cids, cards, rep_sid_by_cid, kind="sensory_delta", one_to_one=True, max_pairs=24, seed=seed + 1)
    )
    test_cir_facet = build_split_cir_triplets(
        test_cids, cards, rep_sid_by_cid, kind="facet_delta", one_to_one=True, max_pairs=40, seed=seed
    )
    test_cir_sensory = build_split_cir_triplets(
        test_cids, cards, rep_sid_by_cid, kind="sensory_delta", one_to_one=True, max_pairs=40, seed=seed + 1
    )

    is_frozen = condition in ("C0_frozen_naive", "C1_frozen_balanced")
    pooling_mode = "naive" if condition == "C0_frozen_naive" else "balanced"
    use_soft = condition in ("C3_lora_text_soft", "C4_lora_multitask_cir_v3")
    use_cir_train = condition == "C4_lora_multitask_cir_v3"

    best_epoch = 0
    best_val_score = -1.0
    trainable_params = 0
    selected_w = composed_text_weight

    if not is_frozen:
        n_text_layers = int(getattr(getattr(cfg, "text_config", None), "num_hidden_layers", 24))
        n_vision_layers = int(getattr(getattr(cfg, "vision_config", None), "num_hidden_layers", 16))
        target_subs = ("q_proj", "k_proj", "v_proj", "o_proj", "embedding_projection")
        min_layers: dict[str, int] = {
            "language_model.layers.": max(0, n_text_layers - int(last_n_text_layers)),
            # Keep vision tower frozen for text-only LoRA (C2/C3); adapt only top-2 vision layers in C4 CIR!
            "vision_tower.encoder.layers.": (
                max(0, n_vision_layers - 2) if use_cir_train else n_vision_layers + 100
            ),
        }
        inject_lora_layers(
            model,
            torch,
            target_substrings=target_subs,
            min_layer_by_prefix=min_layers,
            rank=rank,
            alpha=alpha,
            dropout=0.05,
        )
        model.to(dev)
        trainable = [p for p in model.parameters() if p.requires_grad]
        trainable_params = sum(p.numel() for p in trainable)
        optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-2)

        tr_qviews: dict[str, list[str]] = {}
        for cid in train_cids:
            qv = [txt for _, txt in build_multi_view_queries(cards[rep_sid_by_cid[cid]])]
            tr_qviews[cid] = qv if qv else [cards[rep_sid_by_cid[cid]].affective_text]

        tr_cir_pool: list[dict[str, str]] = []
        if use_cir_train:
            tr_cir_pool = (
                build_split_cir_triplets(
                    train_cids,
                    cards,
                    rep_sid_by_cid,
                    kind="facet_delta",
                    one_to_one=False,
                    max_pairs=260,
                    max_per_src=3,
                    seed=seed,
                )
                + build_split_cir_triplets(
                    train_cids,
                    cards,
                    rep_sid_by_cid,
                    kind="sensory_delta",
                    one_to_one=False,
                    max_pairs=260,
                    max_per_src=3,
                    seed=seed + 7,
                )
            )

        target_t = {c: torch.tensor(target_img_vecs[c], dtype=torch.float32, device=dev) for c in train_cids}

        def _val_eval(cur_w: float) -> tuple[float, float, float]:
            vq_list = _encode_text_queries(
                model,
                proc,
                torch,
                [cards[rep_sid_by_cid[c]].affective_text for c in val_cids],
                dev=dev,
            )
            vq_map = dict(zip(val_cids, vq_list))
            v_txt_mrr = float(evaluate_cross_modal_comprehensive(val_cids, val_cids, vq_map, target_img_vecs)["mrr"])
            if use_cir_train and val_cir:
                vc_vecs = _encode_composed_triplets(
                    model, proc, torch, val_cir, pil_global, dev=dev, pooling="balanced", text_weight=cur_w
                )
                v_cir_mrr = float(score_cir_triplets(val_cir, vc_vecs, target_img_vecs, pool_cids=val_cids)["mrr"])
                return 0.5 * v_txt_mrr + 0.5 * v_cir_mrr, v_txt_mrr, v_cir_mrr
            return v_txt_mrr, v_txt_mrr, 0.0

        best_val_score, _, _ = _val_eval(selected_w)
        best_lora = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}
        stale = 0

        text_steps_per_ep = max(1, len(train_cids) // batch_size) * 2
        cir_steps_per_ep = (max(1, min(len(tr_cir_pool), len(train_cids) * 2) // cir_batch_size) if use_cir_train else 0)
        total_steps = max(1, epochs * (text_steps_per_ep + cir_steps_per_ep))
        warmup = max(1, total_steps // 10)
        step_i = 0

        def _step_lr() -> None:
            nonlocal step_i
            if step_i < warmup:
                sc = float(step_i + 1) / float(warmup)
            else:
                prog = min(1.0, float(step_i - warmup) / float(max(1, total_steps - warmup)))
                sc = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in optimizer.param_groups:
                pg["lr"] = lr * sc
            step_i += 1

        # Pre-rank live text vectors once for hard negative mining within train_cids
        live_q = dict(
            zip(
                train_cids,
                _encode_text_queries(
                    model, proc, torch, [cards[rep_sid_by_cid[c]].affective_text for c in train_cids], dev=dev
                ),
            )
        )

        for ep in range(1, epochs + 1):
            hard_negs: dict[str, list[str]] = {}
            for c in train_cids:
                qv = live_q[c]
                cands = []
                for o in train_cids:
                    if o == c:
                        continue
                    if use_soft and facet_sim_matrix.get((c, o), 0.0) >= 0.65:
                        continue
                    cands.append((o, sum(a * b for a, b in zip(qv, target_img_vecs[o]))))
                cands.sort(key=lambda item: (-item[1], item[0]))
                hard_negs[c] = [o for o, _ in cands[:4]] or [o for o in train_cids if o != c][:4]

            model.train()
            # 1) Text -> Photo passes (2 passes: full + random multi-view clause)
            for pass_i in range(2):
                order = list(train_cids)
                rng.shuffle(order)
                for start in range(0, len(order), batch_size):
                    ch = order[start : start + batch_size]
                    if len(ch) < 2:
                        continue
                    _step_lr()
                    q_txts: list[str] = []
                    full_flags: list[bool] = []
                    for c in ch:
                        views = tr_qviews[c]
                        raw_q = views[0] if pass_i == 0 else views[rng.randrange(len(views))]
                        q_txts.append(EG2_QUERY_PREFIX + raw_q)
                        full_flags.append(raw_q == views[0])

                    inp = proc(
                        text=q_txts,
                        padding=True,
                        truncation=True,
                        max_length=512,
                        return_tensors="pt",
                    ).to(dev)
                    qh = model(**inp).last_hidden_state.float()
                    qm = inp["attention_mask"].unsqueeze(-1).expand(qh.size()).float()
                    aq = F.normalize((qh * qm).sum(dim=1) / qm.sum(dim=1).clamp(min=1e-9), p=2, dim=-1)
                    ap = torch.stack([target_t[c] for c in ch], dim=0)
                    an = torch.stack(
                        [torch.stack([target_t[rng.choice(hard_negs[c])] for _ in range(2)], dim=0) for c in ch],
                        dim=0,
                    )

                    aq_cpu = aq.detach().cpu().tolist()
                    for idx_c, (c, is_full) in enumerate(zip(ch, full_flags)):
                        if is_full:
                            live_q[c] = [float(x) for x in aq_cpu[idx_c]]

                    soft_mat = None
                    if use_soft:
                        rows = [
                            [
                                0.0
                                if c1 == c2
                                else (
                                    facet_sim_matrix.get((c1, c2), 0.0)
                                    if facet_sim_matrix.get((c1, c2), 0.0) >= 0.45
                                    else 0.0
                                )
                                for c2 in ch
                            ]
                            for c1 in ch
                        ]
                        soft_mat = torch.tensor(rows, dtype=torch.float32, device=dev)

                    optimizer.zero_grad()
                    loss = soft_multi_positive_matryoshka_loss(
                        torch,
                        aq,
                        ap,
                        an,
                        soft_mat,
                        dims=(128, 256, 512, 768),
                        temperature=0.05,
                        soft_alpha=soft_alpha if use_soft else 0.0,
                        specimen_ids=ch,
                    )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    optimizer.step()

            # 2) Interleaved Composed CIR passes (Anchor image explicitly injected as hard negative!)
            if use_cir_train and tr_cir_pool:
                cir_sample = list(tr_cir_pool)
                rng.shuffle(cir_sample)
                cir_cap = min(len(cir_sample), len(train_cids) * 2)
                view_names = ("global", "foreground")
                for start in range(0, cir_cap, cir_batch_size):
                    batch_tr = cir_sample[start : start + cir_batch_size]
                    if len(batch_tr) < 2:
                        continue
                    _step_lr()
                    chosen_v = view_names[(ep + start) % len(view_names)]
                    c_inp = proc(
                        text=[f"{EG2_QUERY_PREFIX}{img_tok} {p['mod_text']}" for p in batch_tr],
                        images=[[pil_views_by_cid[p["src_cid"]][chosen_v]] for p in batch_tr],
                        padding=True,
                        truncation=True,
                        max_length=768,
                        return_tensors="pt",
                    ).to(dev)
                    ch_h = model(**c_inp).last_hidden_state.float()
                    cq = modality_balanced_pool_tensor(
                        torch,
                        ch_h,
                        c_inp["attention_mask"],
                        c_inp.get("input_ids"),
                        img_tok_id,
                        text_weight=selected_w,
                    )
                    tgt_ids = [p["tgt_cid"] for p in batch_tr]
                    cp = torch.stack([target_t[t_id] for t_id in tgt_ids], dim=0)
                    # Hard negative slot 0 = anchor image src_cid itself (prevents anchor copy collapse!);
                    # Hard negative slot 1 = hard mined non-target image from train_cids.
                    cn = torch.stack(
                        [
                            torch.stack(
                                [
                                    target_t[p["src_cid"]],
                                    target_t[rng.choice(hard_negs[p["tgt_cid"]])],
                                ],
                                dim=0,
                            )
                            for p in batch_tr
                        ],
                        dim=0,
                    )
                    cir_soft = torch.tensor(
                        [
                            [
                                0.0
                                if t1 == t2
                                else (
                                    facet_sim_matrix.get((t1, t2), 0.0)
                                    if facet_sim_matrix.get((t1, t2), 0.0) >= 0.50
                                    else 0.0
                                )
                                for t2 in tgt_ids
                            ]
                            for t1 in tgt_ids
                        ],
                        dtype=torch.float32,
                        device=dev,
                    )
                    optimizer.zero_grad()
                    c_loss = soft_multi_positive_matryoshka_loss(
                        torch,
                        cq,
                        cp,
                        cn,
                        cir_soft,
                        dims=(128, 256, 512, 768),
                        temperature=0.05,
                        soft_alpha=soft_alpha * 0.5,
                        specimen_ids=tgt_ids,
                    )
                    c_loss.backward()
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    optimizer.step()

            v_score, _, _ = _val_eval(selected_w)
            if v_score > best_val_score + 1e-6:
                best_val_score = v_score
                best_epoch = ep
                best_lora = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}
                stale = 0
            else:
                stale += 1
                if stale >= patience:
                    break

        with torch.no_grad():
            cur_sd = model.state_dict()
            for k_l, v_l in best_lora.items():
                cur_sd[k_l].copy_(v_l.to(dev))

    # Validation-only calibration of composed_text_weight (never touches test_cids)
    if pooling_mode == "balanced" and val_cir:
        best_w_mrr = -1.0
        for cand_w in (0.65, 0.75, 0.85, 0.92):
            vc_vecs = _encode_composed_triplets(
                model, proc, torch, val_cir, pil_global, dev=dev, pooling="balanced", text_weight=cand_w
            )
            m_w = float(score_cir_triplets(val_cir, vc_vecs, target_img_vecs, pool_cids=val_cids)["mrr"])
            if m_w > best_w_mrr:
                best_w_mrr = m_w
                selected_w = cand_w

    if save_lora_path is not None and not is_frozen:
        dest = _validate_external_out(save_lora_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        lora_sd = {k: v.detach().cpu() for k, v in model.state_dict().items() if "lora_" in k}
        tmp_pt = dest.with_suffix(".pt.tmp")
        fd = os.open(tmp_pt, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        os.close(fd)
        torch.save(
            {
                "model_id": EG2_MODEL_ID,
                "architecture": "eg2_cmf_v3_multitask_cir_soft",
                "condition": condition,
                "rank": rank,
                "alpha": alpha,
                "best_epoch": best_epoch,
                "best_val_score": round(best_val_score, 4),
                "composed_text_weight": selected_w,
                "state_dict": lora_sd,
            },
            tmp_pt,
        )
        try:
            os.chmod(tmp_pt, 0o600)
        except OSError:
            pass
        os.replace(tmp_pt, dest)

    # ---- Out-of-fold Test Evaluation (182 full pool) ----
    full_texts = [cards[rep_sid_by_cid[c]].affective_text for c in test_cids]
    short_texts = []
    for raw in full_texts:
        sents = [s.strip() for s in _SENT_SPLIT_V2_RE.split(raw) if len(s.strip()) >= 8]
        short_texts.append(sents[0] if sents else raw)

    te_q_full = dict(zip(test_cids, _encode_text_queries(model, proc, torch, full_texts, dev=dev)))
    te_q_short = dict(zip(test_cids, _encode_text_queries(model, proc, torch, short_texts, dev=dev)))

    txt_mv_182 = evaluate_cross_modal_comprehensive(test_cids, all_cids, te_q_full, target_img_vecs, dim=768)
    txt_gl_182 = evaluate_cross_modal_comprehensive(test_cids, all_cids, te_q_full, global_img_vecs, dim=768)
    txt_short_182 = evaluate_cross_modal_comprehensive(test_cids, all_cids, te_q_short, target_img_vecs, dim=768)

    # Verified-facet recommendation compatibility@5 (strictly code-verified facets, zero Tier-C)
    compat_p5_list: list[float] = []
    for qc in test_cids:
        qv = _l2_py(te_q_full[qc])
        ranked = sorted(
            ((oc, sum(a * b for a, b in zip(qv, target_img_vecs[oc]))) for oc in all_cids if oc != qc),
            key=lambda pair: (-pair[1], pair[0]),
        )[:5]
        compat_p5_list.append(sum(facet_sim_matrix.get((qc, oc), 0.0) for oc, _ in ranked) / max(1, len(ranked)))

    cir_facet_vecs = _encode_composed_triplets(
        model,
        proc,
        torch,
        test_cir_facet,
        pil_global,
        dev=dev,
        pooling=pooling_mode,
        text_weight=selected_w,
    )
    cir_sensory_vecs = _encode_composed_triplets(
        model,
        proc,
        torch,
        test_cir_sensory,
        pil_global,
        dev=dev,
        pooling=pooling_mode,
        text_weight=selected_w,
    )
    cir_facet_182 = score_cir_triplets(test_cir_facet, cir_facet_vecs, target_img_vecs, pool_cids=all_cids)
    cir_sensory_182 = score_cir_triplets(test_cir_sensory, cir_sensory_vecs, target_img_vecs, pool_cids=all_cids)

    # Also compute text_only & late_rrf baselines on the exact same test CIR triplets for reference
    cir_facet_txtonly_vecs = _encode_text_queries(
        model, proc, torch, [p["mod_text"] for p in test_cir_facet], dev=dev
    )
    cir_sensory_txtonly_vecs = _encode_text_queries(
        model, proc, torch, [p["mod_text"] for p in test_cir_sensory], dev=dev
    )
    cir_facet_txtonly = score_cir_triplets(
        test_cir_facet, cir_facet_txtonly_vecs, target_img_vecs, pool_cids=all_cids
    )
    cir_sensory_txtonly = score_cir_triplets(
        test_cir_sensory, cir_sensory_txtonly_vecs, target_img_vecs, pool_cids=all_cids
    )

    del model
    if dev == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "condition": condition,
        "best_epoch": best_epoch,
        "best_val_score": round(best_val_score, 4),
        "selected_composed_text_weight": selected_w,
        "trainable_params": trainable_params,
        "text_to_multiview_182": txt_mv_182,
        "text_to_global_182": txt_gl_182,
        "short_text_to_multiview_182": txt_short_182,
        "verified_neighbor_sim_at_5": compat_p5_list,
        "cir_facet_delta_182": cir_facet_182,
        "cir_sensory_delta_182": cir_sensory_182,
        "cir_facet_text_only_182": cir_facet_txtonly,
        "cir_sensory_text_only_182": cir_sensory_txtonly,
    }


def run_cir_v3_ablation(
    *,
    catalog_dir: Path = DEFAULT_CATALOG,
    workbook_path: Path | None = None,
    allviews_cache: Path = DEFAULT_ALLVIEWS_CACHE,
    out_path: Path = DEFAULT_OUT_PATH,
    prod_ckpt_path: Path | None = DEFAULT_PROD_CKPT,
    conditions: Sequence[str] = (
        "C0_frozen_naive",
        "C1_frozen_balanced",
        "C2_lora_text_infonce",
        "C3_lora_text_soft",
        "C4_lora_multitask_cir_v3",
    ),
    k_folds: int = 5,
    epochs: int = 8,
    seed: int = 2025,
    device: str = "auto",
) -> dict[str, Any]:
    """Run Group 5-Fold CV across C0..C4 and export the canonical deployed EG2-CMF-v3 checkpoint."""
    t0 = time.perf_counter()
    torch = _import_torch()
    import transformers  # type: ignore[import-not-found]
    from cmf.adapters.vision_repr import extract_cmf_image_views

    dev = _select_device(torch, device)
    dtype = torch.bfloat16 if dev in ("mps", "cuda") else torch.float32

    resolved_cat = catalog_dir.expanduser()
    resolved_wb = workbook_path.expanduser() if workbook_path else discover_default_workbook(resolved_cat)
    if resolved_wb is None:
        raise FileNotFoundError(f"2025 workbook (.xlsx) not found in {resolved_cat}")

    cards = load_evidence_cards(resolved_cat, workbook_path=resolved_wb)
    splits = build_catalog_splits(resolved_cat, workbook_path=resolved_wb)
    spec_map: Mapping[str, str] = splits["specimen_splits"]  # type: ignore[assignment]

    cluster_members: dict[str, list[str]] = defaultdict(list)
    for sid in sorted(cards):
        cid = cards[sid].physical_cluster_id or sid
        cluster_members[cid].append(sid)
    all_cids = sorted(cid for cid, members in cluster_members.items() if cards[members[0]].image_ref is not None)
    rep_sid_by_cid = {cid: cluster_members[cid][0] for cid in all_cids}
    cat_by_cid = {cid: cards[rep_sid_by_cid[cid]].category for cid in all_cids}

    allviews = json.loads(allviews_cache.expanduser().read_text("utf-8"))
    mv_raw = allviews["views"]["multi_view_fusion"]
    gl_raw = allviews["views"]["global"]
    target_img_vecs = {c: _l2_py([float(x) for x in mv_raw[rep_sid_by_cid[c]]]) for c in all_cids}
    global_img_vecs = {c: _l2_py([float(x) for x in gl_raw[rep_sid_by_cid[c]]]) for c in all_cids}

    print(f"[cir-v3] extracting global+foreground PIL views for {len(all_cids)} physical clusters...", file=sys.stderr, flush=True)
    pil_views_by_cid: dict[str, dict[str, Any]] = {}
    for cid in all_cids:
        sid = rep_sid_by_cid[cid]
        raw_bytes = read_image_bytes(resolved_wb, cards[sid].image_ref.target)  # type: ignore[union-attr]
        v = extract_cmf_image_views(raw_bytes)
        pil_views_by_cid[cid] = {"global": v["global"], "foreground": v["foreground"]}

    facet_sim_matrix: dict[tuple[str, str], float] = {}
    for i, c1 in enumerate(all_cids):
        for c2 in all_cids[i + 1 :]:
            s = compute_verified_facet_similarity(cards[rep_sid_by_cid[c1]], cards[rep_sid_by_cid[c2]])
            if s > 0.0:
                facet_sim_matrix[(c1, c2)] = s
                facet_sim_matrix[(c2, c1)] = s

    proc = transformers.AutoProcessor.from_pretrained(EG2_MODEL_ID, local_files_only=True)

    def _base_factory() -> tuple[Any, Any]:
        cfg = transformers.AutoConfig.from_pretrained(EG2_MODEL_ID, audio_config=None, local_files_only=True)
        try:
            m = transformers.AutoModel.from_pretrained(EG2_MODEL_ID, config=cfg, dtype=dtype, local_files_only=True)
        except TypeError:
            m = transformers.AutoModel.from_pretrained(EG2_MODEL_ID, config=cfg, torch_dtype=dtype, local_files_only=True)
        if hasattr(m.config, "use_cache"):
            m.config.use_cache = False
        m.to(dev)
        return m, cfg

    folds = build_group_folds(all_cids, cat_by_cid, k=k_folds, seed=2025) if "seed" in build_group_folds.__code__.co_varnames else build_group_folds(all_cids, cat_by_cid, k=k_folds)

    # Resumable state check
    resolved_out = _validate_external_out(out_path)
    cached_cells: dict[str, dict[str, Any]] = {}
    if resolved_out.is_file():
        try:
            prev = json.loads(resolved_out.read_text("utf-8"))
            cached_cells = dict(prev.get("fold_cells", {}))
        except Exception:
            cached_cells = {}

    for cond in conditions:
        for f_idx in range(k_folds):
            cell_key = f"{cond}::fold_{f_idx}"
            if cell_key in cached_cells:
                print(f"[cir-v3] reusing cached {cell_key}", file=sys.stderr, flush=True)
                continue
            sp = fold_split(folds, f_idx)
            print(
                f"[cir-v3] running {cell_key} (train={len(sp['train'])}, val={len(sp['val'])}, test={len(sp['test'])})...",
                file=sys.stderr,
                flush=True,
            )
            res = train_and_eval_fold_condition(
                condition=cond,
                base_model_factory=_base_factory,
                proc=proc,
                torch=torch,
                dev=dev,
                cards=cards,
                rep_sid_by_cid=rep_sid_by_cid,
                all_cids=all_cids,
                train_cids=sp["train"],
                val_cids=sp["val"],
                test_cids=sp["test"],
                target_img_vecs=target_img_vecs,
                global_img_vecs=global_img_vecs,
                pil_views_by_cid=pil_views_by_cid,
                facet_sim_matrix=facet_sim_matrix,
                epochs=epochs,
                seed=seed + f_idx,
            )
            cached_cells[cell_key] = res
            _save_outside_json(resolved_out, {"status": "in_progress", "fold_cells": cached_cells})

    # Pool out-of-fold per-query vectors across all 5 folds for paired bootstrap tests
    pooled_summary: dict[str, Any] = {}
    pooled_arrays: dict[str, dict[str, list[float]]] = {}

    for cond in conditions:
        cells = [cached_cells[f"{cond}::fold_{i}"] for i in range(k_folds)]
        rr_mv = [x for c in cells for x in c["text_to_multiview_182"]["per_query_rr"]]
        r5_mv = [x for c in cells for x in c["text_to_multiview_182"]["per_query_r5"]]
        rr_gl = [x for c in cells for x in c["text_to_global_182"]["per_query_rr"]]
        r5_gl = [x for c in cells for x in c["text_to_global_182"]["per_query_r5"]]
        rr_sh = [x for c in cells for x in c["short_text_to_multiview_182"]["per_query_rr"]]
        nb_sim5 = [x for c in cells for x in c["verified_neighbor_sim_at_5"]]

        rr_cf = [x for c in cells for x in c["cir_facet_delta_182"]["per_query_rr"]]
        r5_cf = [x for c in cells for x in c["cir_facet_delta_182"]["per_query_r5"]]
        rr_cs = [x for c in cells for x in c["cir_sensory_delta_182"]["per_query_rr"]]
        r5_cs = [x for c in cells for x in c["cir_sensory_delta_182"]["per_query_r5"]]

        rr_cf_txt = [x for c in cells for x in c["cir_facet_text_only_182"]["per_query_rr"]]
        rr_cs_txt = [x for c in cells for x in c["cir_sensory_text_only_182"]["per_query_rr"]]

        pooled_arrays[cond] = {
            "text_mv_rr": rr_mv,
            "text_gl_rr": rr_gl,
            "short_mv_rr": rr_sh,
            "neighbor_sim5": nb_sim5,
            "cir_facet_rr": rr_cf,
            "cir_sensory_rr": rr_cs,
        }

        def _agg(rr_list: Sequence[float], r5_list: Sequence[float] | None = None) -> dict[str, Any]:
            n = max(1, len(rr_list))
            d: dict[str, Any] = {
                "queries": len(rr_list),
                "recall1": round(sum(1 for v in rr_list if v >= 0.999) / n, 4),
                "mrr": round(sum(rr_list) / n, 4),
            }
            if r5_list is not None:
                d["recall5"] = round(sum(r5_list) / max(1, len(r5_list)), 4)
            return d

        stick_cf = sum(c["cir_facet_delta_182"]["anchor_top1_stickiness"] * c["cir_facet_delta_182"]["queries"] for c in cells) / max(1, len(rr_cf))
        stick_cs = sum(c["cir_sensory_delta_182"]["anchor_top1_stickiness"] * c["cir_sensory_delta_182"]["queries"] for c in cells) / max(1, len(rr_cs))

        pooled_summary[cond] = {
            "trainable_params": cells[0]["trainable_params"],
            "mean_best_epoch": round(sum(c["best_epoch"] for c in cells) / k_folds, 2),
            "selected_weights_by_fold": [c["selected_composed_text_weight"] for c in cells],
            "text_to_multiview_182": _agg(rr_mv, r5_mv),
            "text_to_global_182": _agg(rr_gl, r5_gl),
            "short_text_to_multiview_182": _agg(rr_sh),
            "verified_neighbor_sim_at_5": round(sum(nb_sim5) / max(1, len(nb_sim5)), 4),
            "cir_facet_delta_182": {
                **_agg(rr_cf, r5_cf),
                "anchor_top1_stickiness": round(stick_cf, 4),
                "text_only_mrr": round(sum(rr_cf_txt) / max(1, len(rr_cf_txt)), 4),
            },
            "cir_sensory_delta_182": {
                **_agg(rr_cs, r5_cs),
                "anchor_top1_stickiness": round(stick_cs, 4),
                "text_only_mrr": round(sum(rr_cs_txt) / max(1, len(rr_cs_txt)), 4),
            },
        }

    comparisons: dict[str, Any] = {}
    if "C0_frozen_naive" in pooled_arrays and "C1_frozen_balanced" in pooled_arrays:
        comparisons["C1_balanced_vs_C0_naive_cir_facet_mrr"] = paired_bootstrap_significance(
            pooled_arrays["C0_frozen_naive"]["cir_facet_rr"],
            pooled_arrays["C1_frozen_balanced"]["cir_facet_rr"],
            n_resamples=5000,
        )
        comparisons["C1_balanced_vs_C0_naive_cir_sensory_mrr"] = paired_bootstrap_significance(
            pooled_arrays["C0_frozen_naive"]["cir_sensory_rr"],
            pooled_arrays["C1_frozen_balanced"]["cir_sensory_rr"],
            n_resamples=5000,
        )
    if "C2_lora_text_infonce" in pooled_arrays and "C3_lora_text_soft" in pooled_arrays:
        comparisons["C3_soft_vs_C2_infonce_text_mv_mrr"] = paired_bootstrap_significance(
            pooled_arrays["C2_lora_text_infonce"]["text_mv_rr"],
            pooled_arrays["C3_lora_text_soft"]["text_mv_rr"],
            n_resamples=5000,
        )
        comparisons["C3_soft_vs_C2_infonce_neighbor_sim5"] = paired_bootstrap_significance(
            pooled_arrays["C2_lora_text_infonce"]["neighbor_sim5"],
            pooled_arrays["C3_lora_text_soft"]["neighbor_sim5"],
            n_resamples=5000,
        )
    if "C4_lora_multitask_cir_v3" in pooled_arrays:
        for base_k in ("C0_frozen_naive", "C1_frozen_balanced", "C3_lora_text_soft"):
            if base_k in pooled_arrays:
                comparisons[f"C4_v3_vs_{base_k}_cir_facet_mrr"] = paired_bootstrap_significance(
                    pooled_arrays[base_k]["cir_facet_rr"],
                    pooled_arrays["C4_lora_multitask_cir_v3"]["cir_facet_rr"],
                    n_resamples=5000,
                )
                comparisons[f"C4_v3_vs_{base_k}_cir_sensory_mrr"] = paired_bootstrap_significance(
                    pooled_arrays[base_k]["cir_sensory_rr"],
                    pooled_arrays["C4_lora_multitask_cir_v3"]["cir_sensory_rr"],
                    n_resamples=5000,
                )
                comparisons[f"C4_v3_vs_{base_k}_text_mv_mrr"] = paired_bootstrap_significance(
                    pooled_arrays[base_k]["text_mv_rr"],
                    pooled_arrays["C4_lora_multitask_cir_v3"]["text_mv_rr"],
                    n_resamples=5000,
                )

    prod_summary: dict[str, Any] | None = None
    if prod_ckpt_path is not None and "C4_lora_multitask_cir_v3" in conditions:
        tr_can = [c for c in all_cids if spec_map.get(rep_sid_by_cid[c], "train") == "train"]
        va_can = [c for c in all_cids if spec_map.get(rep_sid_by_cid[c], "train") == "val"]
        te_can = [c for c in all_cids if spec_map.get(rep_sid_by_cid[c], "train") == "test"]
        print(f"[cir-v3] training canonical deployed checkpoint -> {prod_ckpt_path}...", file=sys.stderr, flush=True)
        can_res = train_and_eval_fold_condition(
            condition="C4_lora_multitask_cir_v3",
            base_model_factory=_base_factory,
            proc=proc,
            torch=torch,
            dev=dev,
            cards=cards,
            rep_sid_by_cid=rep_sid_by_cid,
            all_cids=all_cids,
            train_cids=tr_can,
            val_cids=va_can,
            test_cids=te_can,
            target_img_vecs=target_img_vecs,
            global_img_vecs=global_img_vecs,
            pil_views_by_cid=pil_views_by_cid,
            facet_sim_matrix=facet_sim_matrix,
            epochs=epochs,
            seed=seed,
            save_lora_path=prod_ckpt_path,
        )
        prod_summary = {
            "checkpoint": str(prod_ckpt_path.expanduser()),
            "best_epoch": can_res["best_epoch"],
            "selected_composed_text_weight": can_res["selected_composed_text_weight"],
            "test36_text_to_multiview_182": _strip_per_query(can_res["text_to_multiview_182"]),
            "test36_cir_facet_delta_182": _strip_per_query(can_res["cir_facet_delta_182"]),
            "test36_cir_sensory_delta_182": _strip_per_query(can_res["cir_sensory_delta_182"]),
        }

    # Strip verbose per-query arrays from fold_cells summary section while keeping aggregate reproducibility
    compact_cells = {
        k: {
            ck: (_strip_per_query(cv) if isinstance(cv, Mapping) else cv)
            for ck, cv in v.items()
            if ck != "verified_neighbor_sim_at_5"
        }
        for k, v in cached_cells.items()
    }

    final_report = {
        "experiment": "eg2_cmf_v3_composed_cir_and_soft_positive_kfold",
        "protocol": (
            "Category-stratified Group 5-Fold over 182 physical clusters (fold i=test, fold i+1=val early-stop/weight-calibration only, "
            "remaining 3 folds=train). Zero Tier-C numbers in training; CIR triplets constructed strictly inside each split; "
            "test CIR ranks against full 181 non-anchor clusters in 182-cluster gallery."
        ),
        "device": dev,
        "k_folds": k_folds,
        "epochs_max": epochs,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "pooled_5fold_summary": pooled_summary,
        "paired_bootstrap_comparisons": comparisons,
        "canonical_production_checkpoint": prod_summary,
        "fold_cells_compact": compact_cells,
    }
    _save_outside_json(resolved_out, final_report)
    return final_report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--workbook", type=Path)
    parser.add_argument("--allviews-cache", type=Path, default=DEFAULT_ALLVIEWS_CACHE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    parser.add_argument("--prod-ckpt", type=Path, default=DEFAULT_PROD_CKPT)
    parser.add_argument("--no-prod-ckpt", action="store_true")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--k-folds", type=int, default=5)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    args = parser.parse_args(argv)

    rep = run_cir_v3_ablation(
        catalog_dir=args.catalog,
        workbook_path=args.workbook,
        allviews_cache=args.allviews_cache,
        out_path=args.out,
        prod_ckpt_path=None if args.no_prod_ckpt else args.prod_ckpt,
        k_folds=args.k_folds,
        epochs=args.epochs,
        device=args.device,
    )
    print(json.dumps(rep["pooled_5fold_summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
