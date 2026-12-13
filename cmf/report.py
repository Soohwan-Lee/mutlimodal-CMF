"""Generate reproducible SVG diagrams/charts and private offline visual HTML reports."""

import argparse
from collections.abc import Mapping, Sequence
from html import escape
import json
import os
from pathlib import Path
from typing import Any


DEFAULT_REPORT_STATS: dict[str, Any] = {
    "prior_confirmed": {
        "model": "openai-3-large (final/INDEX.md)",
        "auc": 97.0,
        "top5": 96.0,
        "top1": 68.6,
        "random_auc": 50.0,
        "random_top5": 13.89,
        "random_top1": 2.78,
        "shuffle_top1": 2.8,
        "shuffle_top5": 13.8,
        "shuffle_auc": 49.9,
        "by_set": {
            "A": {"top1": 73.6, "top5": 96.6, "auc": 97.5},
            "B": {"top1": 74.8, "top5": 97.7, "auc": 98.1},
            "C": {"top1": 57.9, "top5": 95.4, "auc": 96.4},
            "D": {"top1": 60.3, "top5": 91.9, "auc": 94.9},
            "E": {"top1": 76.2, "top5": 98.4, "auc": 98.1},
        },
    },
    "m0_bm25": {
        "participants": 112,
        "queries": 4032,
        "set_macro_raw": {"top1": 23.90, "top5": 53.12, "top10": 70.51, "mrr": 0.3817, "ndcg10": 0.4448},
        "set_macro_expanded": {"top1": 23.32, "top5": 51.91, "top10": 69.09, "mrr": 0.3760},
        "by_set_top5": {
            "A": {"raw": 56.61, "expanded": 56.08},
            "B": {"raw": 56.04, "expanded": 54.71},
            "C": {"raw": 52.17, "expanded": 50.24},
            "D": {"raw": 43.84, "expanded": 40.94},
            "E": {"raw": 56.94, "expanded": 57.58},
        },
        "errors": {
            "dropped_top5": 221,
            "gained_top5": 171,
            "net_change": -50,
            "dropped_comparison_pct": 43.4,
            "dropped_material_color_pct": 36.2,
            "dropped_negation_pct": 13.1,
        },
    },
    "dense_lopo": {
        "hardware": "Apple M3 Pro (MPS · frozen zero-shot)",
        "k_rrf": 60,
        "kosimcse_dense": {"dim": 768, "top1": 22.30, "top5": 54.69, "top10": 73.27, "mrr": 0.3780, "ndcg10": 0.4496},
        "kosimcse_rrf": {"dim": 768, "top1": 27.67, "top5": 61.66, "top10": 77.97, "mrr": 0.4317, "ndcg10": 0.5041},
        "bge_m3_dense": {"dim": 1024, "top1": 27.64, "top5": 61.17, "top10": 77.41, "mrr": 0.4326, "ndcg10": 0.5033},
        "bge_m3_rrf": {"dim": 1024, "top1": 29.66, "top5": 63.60, "top10": 79.41, "mrr": 0.4515, "ndcg10": 0.5234},
        "eg2_dense_128": {"dim": 128, "top1": 28.72, "top5": 63.25, "top10": 78.71, "mrr": 0.4462, "ndcg10": 0.5177},
        "eg2_dense_256": {"dim": 256, "top1": 32.90, "top5": 67.02, "top10": 82.22, "mrr": 0.4844, "ndcg10": 0.5567},
        "eg2_dense_512": {"dim": 512, "top1": 34.25, "top5": 68.27, "top10": 82.78, "mrr": 0.4974, "ndcg10": 0.5683},
        "eg2_dense_768": {"dim": 768, "top1": 33.96, "top5": 68.76, "top10": 82.90, "mrr": 0.4974, "ndcg10": 0.5688},
        "eg2_rrf": {"dim": 768, "top1": 32.78, "top5": 66.44, "top10": 81.67, "mrr": 0.4824, "ndcg10": 0.5535},
    },
    "catalog_2025": {
        "total": 190,
        "categories": {"가전": 62, "뷰티": 62, "생활": 66},
        "verified_photos": 190,
        "input_verified": 172,
        "input_conflict": 14,
        "input_missing": 3,
        "input_unmatched": 1,
        "clusters": 182,
        "duplicate_clusters": 8,
        "split": {"train": 116, "val": 38, "test": 36},
    },
    "negation_audit": {
        "query": "차분하고 고급스럽게, 병원 기구처럼 차갑지 않게",
        "before_cold_in_top5": 4,
        "after_cold_in_top5": 0,
        "after_counterexamples": 4,
        "contrast_before_single_focus": 0,
        "contrast_after_single_focus": 3,
        "dedup_clusters_removed": 8,
        "search_latency_ms": 46.0,
        "semantic_synonym_sim": 0.6506,
        "semantic_opposite_range": "0.48–0.50",
    },
    "mrl_adapter": {
        "base_model_id": "BAAI/bge-m3",
        "device": "Apple MPS (5-seed v2 + Backbone LoRA)",
        "train_participants": 66,
        "val_participants": 23,
        "test_participants": 23,
        "train_pairs": 2376,
        "test_queries": 828,
        "best_val_epoch": 2,
        "best_val_top5": 61.92,
        "v1_history": [
            {"epoch": 1, "loss": 4.0630, "val_top5": 61.50},
            {"epoch": 2, "loss": 3.2148, "val_top5": 61.92},
            {"epoch": 3, "loss": 3.1008, "val_top5": 60.44},
            {"epoch": 4, "loss": 2.6656, "val_top5": 60.42},
            {"epoch": 5, "loss": 2.3006, "val_top5": 61.22},
            {"epoch": 6, "loss": 2.0021, "val_top5": 61.11},
            {"epoch": 7, "loss": 1.8367, "val_top5": 61.44},
            {"epoch": 8, "loss": 1.6554, "val_top5": 59.64},
            {"epoch": 9, "loss": 1.4556, "val_top5": 58.75},
            {"epoch": 10, "loss": 1.3002, "val_top5": 59.19},
            {"epoch": 11, "loss": 1.1947, "val_top5": 58.78},
            {"epoch": 12, "loss": 1.0669, "val_top5": 57.69},
            {"epoch": 13, "loss": 0.9785, "val_top5": 57.31},
            {"epoch": 14, "loss": 0.9408, "val_top5": 56.83},
            {"epoch": 15, "loss": 0.8590, "val_top5": 55.81},
            {"epoch": 16, "loss": 0.8019, "val_top5": 54.11},
        ],
        "v2_history": [
            {"epoch": 1, "loss": 4.0890, "val_top5": 54.23, "val_ndcg10": 0.4426},
            {"epoch": 2, "loss": 3.7437, "val_top5": 57.61, "val_ndcg10": 0.4652},
            {"epoch": 3, "loss": 3.5713, "val_top5": 58.70, "val_ndcg10": 0.4832},
            {"epoch": 4, "loss": 3.4756, "val_top5": 58.09, "val_ndcg10": 0.4697},
            {"epoch": 5, "loss": 3.2809, "val_top5": 59.54, "val_ndcg10": 0.4859},
            {"epoch": 6, "loss": 3.1266, "val_top5": 58.45, "val_ndcg10": 0.4808},
            {"epoch": 7, "loss": 2.9439, "val_top5": 60.02, "val_ndcg10": 0.4840},
            {"epoch": 8, "loss": 2.8001, "val_top5": 59.42, "val_ndcg10": 0.4838},
            {"epoch": 9, "loss": 2.6519, "val_top5": 57.73, "val_ndcg10": 0.4854},
            {"epoch": 10, "loss": 2.5649, "val_top5": 58.09, "val_ndcg10": 0.4866},
            {"epoch": 11, "loss": 2.4426, "val_top5": 58.57, "val_ndcg10": 0.4871},
            {"epoch": 12, "loss": 2.4226, "val_top5": 58.21, "val_ndcg10": 0.4838},
            {"epoch": 13, "loss": 2.4278, "val_top5": 58.57, "val_ndcg10": 0.4849},
            {"epoch": 14, "loss": 2.3730, "val_top5": 58.09, "val_ndcg10": 0.4847},
            {"epoch": 15, "loss": 2.3492, "val_top5": 58.09, "val_ndcg10": 0.4842},
            {"epoch": 16, "loss": 2.3343, "val_top5": 57.85, "val_ndcg10": 0.4841},
        ],
        "set_macro": {
            "bm25_raw": {"top1": 25.14, "top5": 55.67, "top10": 72.15, "mrr": 0.3996, "ndcg10": 0.4629},
            "frozen_bge_m3": {"top1": 30.42, "top5": 63.06, "top10": 80.78, "mrr": 0.4572, "ndcg10": 0.5313},
            "bge_v2_128d": {"top1": 25.75, "top5": 64.92, "top10": 82.17, "mrr": 0.4404, "ndcg10": 0.5194, "top5_std": 0.89},
            "bge_v2_256d": {"top1": 27.13, "top5": 65.33, "top10": 82.74, "mrr": 0.4508, "ndcg10": 0.5286, "top5_std": 0.93},
            "bge_v2_512d": {"top1": 27.57, "top5": 65.08, "top10": 83.09, "mrr": 0.4494, "ndcg10": 0.5323, "top5_std": 0.70},
            "bge_v2_1024d": {"top1": 28.36, "top5": 65.62, "top10": 83.21, "mrr": 0.4600, "ndcg10": 0.5372, "top5_std": 0.46},
            "bge_v2_rrf": {"top1": 31.61, "top5": 68.67, "top10": 85.15, "mrr": 0.4813, "ndcg10": 0.5624, "top5_std": 1.06, "p_vs_frozen_rrf": 0.0002},
            "bge_lora_rrf": {"top1": 31.78, "top5": 67.47, "top10": 82.69, "mrr": 0.4790, "ndcg10": 0.5535, "p_vs_bm25": 0.0002},
            "frozen_eg2": {"top1": 34.56, "top5": 72.44, "top10": 86.11, "mrr": 0.5100, "ndcg10": 0.5874},
            "eg2_lora_128d": {"top1": 33.72, "top5": 72.22, "top10": 86.89, "mrr": 0.5051, "ndcg10": 0.5860},
            "eg2_lora_256d": {"top1": 37.83, "top5": 73.44, "top10": 87.56, "mrr": 0.5366, "ndcg10": 0.6121},
            "eg2_lora_512d": {"top1": 38.03, "top5": 73.08, "top10": 87.36, "mrr": 0.5374, "ndcg10": 0.6120},
            "eg2_lora_768d": {"top1": 39.22, "top5": 72.81, "top10": 87.44, "mrr": 0.5453, "ndcg10": 0.6181, "p_vs_frozen_top1": 0.0002},
        },
        "three_splits": {
            "unseen_participant": {
                "queries": 828,
                "bm25": 55.67,
                "bge_frozen": 63.06,
                "bge_v2_rrf": 68.67,
                "bge_v2_rrf_std": 1.06,
                "bge_lora_rrf": 67.47,
                "eg2_frozen": 72.44,
                "eg2_lora_256d": 73.44,
                "eg2_lora_768d": 72.81,
                "note_en": "EG2 LoRA Top-1 (p=.0002)",
                "note_ko": "EG2 LoRA Top-1 +4.7%p",
            },
            "unseen_specimen": {
                "queries": 784,
                "bm25": 56.47,
                "bge_frozen": 63.10,
                "bge_v2_rrf": 70.06,
                "bge_v2_rrf_std": 0.51,
                "bge_v2_dense": 68.90,
                "eg2_frozen": 70.78,
                "eg2_v2": 71.51,
                "note_en": "BGE v2+RRF (p=.0004)",
                "note_ko": "BGE v2+RRF p=.0004",
            },
            "double_unseen": {
                "queries": 161,
                "bm25": 59.43,
                "bge_frozen": 66.57,
                "bge_v2_rrf": 74.04,
                "bge_v2_dense": 76.20,
                "bge_lora_1024d": 75.14,
                "eg2_frozen": 75.43,
                "eg2_v2": 75.60,
                "note_en": "BGE LoRA Top-5 p=.0008",
                "note_ko": "BGE LoRA Top-5 p=.0008",
            },
        },
        "backbone_lora": {
            "bge_double_unseen_by_dim": {"128": 69.43, "256": 72.00, "512": 73.43, "1024": 75.14},
            "bge_double_unseen": {
                "params": 393216,
                "pct": 0.0692,
                "wall_s": 93.15,
                "frozen_top1": 34.86,
                "frozen_top5": 66.57,
                "frozen_ndcg10": 0.5618,
                "lora_top1": 39.71,
                "lora_top5": 75.14,
                "lora_rrf_top1": 39.93,
                "lora_rrf_top10": 89.00,
                "lora_rrf_ndcg10": 0.6250,
                "p_top5": 0.0008,
                "p_ndcg10": 0.0002,
            },
            "eg2_unseen_participant": {
                "params": 370688,
                "pct": 0.1366,
                "wall_s": 171.96,
                "frozen_top1": 34.56,
                "frozen_top5": 72.44,
                "frozen_ndcg10": 0.5874,
                "lora_top1": 39.22,
                "lora_top5": 72.81,
                "lora_top10": 87.44,
                "lora_mrr": 0.5453,
                "lora_ndcg10": 0.6181,
                "p_top1": 0.0002,
                "p_ndcg10": 0.0002,
            },
        },
        "vision_audit_182": {
            "clusters": 182,
            "twins_recovered": 14,
            "twins_total": 16,
            "twin_rate": 87.5,
            "facets": [
                {"ko": "소재유형", "en": "Material", "vis64": 76.97, "eg2_768": 82.42},
                {"ko": "색상유형", "en": "Color", "vis64": 70.37, "eg2_768": 82.96},
                {"ko": "외관느낌", "en": "Finish Feel", "vis64": 35.81, "eg2_768": 56.08},
                {"ko": "카테고리", "en": "Category", "vis64": 45.05, "eg2_768": 50.55},
                {"ko": "4축 평균(Macro)", "en": "Macro Avg", "vis64": 57.05, "eg2_768": 68.00},
            ],
            "by_dim_macro": {"128": 65.03, "256": 66.58, "512": 67.36, "768": 68.00},
            "footprint_kb": {"vis64": 45.5, "128": 91.0, "256": 182.0, "768": 546.0},
            "cross_modal_182_zero_shot": {
                "random": {"r1": 0.55, "r5": 2.75, "r10": 5.49, "r20": 10.99, "med": 91.5},
                "768": {"r1": 45.60, "r5": 73.63, "r10": 80.22, "r20": 84.07, "mrr": 0.5795, "med": 2.0},
                "512": {"r1": 43.96, "r5": 73.08, "r10": 80.77, "mrr": 0.5747},
                "256": {"r1": 41.76, "r5": 70.33, "r10": 79.12, "mrr": 0.5516},
                "128": {"r1": 30.22, "r5": 54.95, "r10": 69.23, "mrr": 0.4280},
            },
            "cross_modal_lora_36": {
                "clusters": 36,
                "train_clusters": 110,
                "val_clusters": 36,
                "params": 299008,
                "pct": 0.0681,
                "wall_s": 341.49,
                "before_768": {"r1": 55.56, "r5": 86.11, "r10": 94.44, "mrr": 0.6719},
                "after_768": {"r1": 75.00, "r5": 94.44, "r10": 100.00, "mrr": 0.8454},
                "after_256": {"r1": 75.00, "r5": 97.22, "r10": 97.22, "mrr": 0.8458},
                "after_512": {"r1": 77.78, "r5": 94.44, "r10": 100.00, "mrr": 0.8630},
                "p_mrr": 0.0004,
            },
        },
    },
    "ambiguity_audit": {
        "responses_total": 4032,
        "candidate_terms_count": 342,
        "model_id": "BAAI/bge-m3",
        "ambiguous": [
            {"term": "질감", "en": "texture", "specimens": 167, "entropy": 0.9606, "dispersion": 0.3751},
            {"term": "촉감", "en": "tactile", "specimens": 135, "entropy": 0.9155, "dispersion": 0.3464},
            {"term": "부드러운", "en": "soft", "specimens": 123, "entropy": 0.8932, "dispersion": 0.3741},
            {"term": "고급", "en": "refined", "specimens": 119, "entropy": 0.8840, "dispersion": 0.3711},
            {"term": "차가운", "en": "cold", "specimens": 118, "entropy": 0.8794, "dispersion": 0.3710},
        ],
        "grounded": [
            {"term": "나뭇결", "en": "woodgrain", "specimens": 11, "entropy": 0.4405, "dispersion": 0.3117},
            {"term": "우드", "en": "wood", "specimens": 11, "entropy": 0.4277, "dispersion": 0.2902},
            {"term": "헤어라인", "en": "hairline", "specimens": 11, "entropy": 0.4254, "dispersion": 0.3373},
            {"term": "물결", "en": "wave", "specimens": 10, "entropy": 0.4018, "dispersion": 0.3463},
            {"term": "오렌지", "en": "orange", "specimens": 7, "entropy": 0.3482, "dispersion": 0.3777},
        ],
    },
    "committee_sim": {
        "cluster_count": 182,
        "train_pool": 127,
        "test_pool": 55,
        "personas": 5,
        "clicks": [1, 2, 3, 4, 5],
        "hypothesis_committee": {"values": [0.7329, 0.8124, 0.9427, 0.9844, 0.9998], "mean": 0.8944},
        "random_pair": {"values": [0.7440, 0.7672, 0.8432, 0.8763, 0.9115], "mean": 0.8284},
        "single_facet": {"values": [0.7350, 0.7509, 0.7688, 0.8202, 0.8427], "mean": 0.7835},
    },
}


# Design tokens mirrored from cmf/static/styles.css (architectural material archive palette).
_C: dict[str, str] = {
    "canvas": "#f8f7f3",
    "card": "#ffffff",
    "paper": "#efece4",
    "paper_deep": "#e7e3d8",
    "line": "#e2ddd3",
    "grid": "#d8d2c6",
    "axis": "#cdc6b8",
    "ink": "#15171a",
    "ink_2": "#2b2f35",
    "stone": "#5e646e",
    "stone_2": "#868b93",
    "shuffle": "#c9c2b5",
    "slate": "#1b4965",
    "slate_tint": "#e7eef3",
    "sage": "#235c44",
    "sage_tint": "#e5efe8",
    "clay": "#a63d24",
    "clay_tint": "#f7e8e3",
    "ochre": "#8f5d14",
    "ochre_tint": "#f6eddc",
}
_FONT_SANS = (
    "'Pretendard Variable', Pretendard, 'Apple SD Gothic Neo', -apple-system, "
    "BlinkMacSystemFont, 'Segoe UI', 'Noto Sans KR', 'Malgun Gothic', sans-serif"
)
# Paper-style numerals: proportional sans with tabular figures instead of a code monospace.
_FONT_MONO = (
    "'Pretendard Variable', Pretendard, 'Inter', -apple-system, BlinkMacSystemFont, "
    "'Segoe UI', 'Apple SD Gothic Neo', 'Noto Sans KR', 'Malgun Gothic', sans-serif"
)


def _validate_lang(lang: str) -> str:
    if lang not in ("ko", "en"):
        raise ValueError(f"Unsupported report language: {lang}")
    return lang


def _text_width(text: str, size: float) -> float:
    """Conservative width estimate used to lay out legends and in-bar labels without clipping."""
    width = 0.0
    for ch in text:
        code = ord(ch)
        if 0x1100 <= code <= 0x11FF or 0x3000 <= code <= 0x9FFF or 0xAC00 <= code <= 0xD7AF:
            width += size
        elif ch == " ":
            width += size * 0.3
        else:
            width += size * 0.6
    return width


def render_pipeline_flow_svg(*, lang: str = "ko") -> str:
    """Render an intuitive end-to-end pipeline flowchart covering shared retrieval and Tracks A & B."""
    _validate_lang(lang)
    width = 1120
    height = 492
    sans, mono = _FONT_SANS, _FONT_MONO

    if lang == "en":
        copy: dict[str, Any] = {
            "aria": "Multimodal CMF End-to-End Pipeline Flowchart",
            "eyebrow": "END-TO-END PIPELINE · FROM AFFECTIVE BRIEF TO TRANSFERABLE CMF CRITERIA",
            "shared_tag": "SHARED CORE ENGINE",
            "s1_k": "STEP 01 · INPUT",
            "s1_h": "Affective Brief + Local Photo",
            "s1_l1": '"Calm & refined, not cold like a hospital"',
            "s1_l2": "Optional reference photo (kept local, never uploaded)",
            "s2_k": "STEP 02 · CLEANSE & DEDUP",
            "s2_h": "Negation Split & Cluster Dedup",
            "s2_l1": "Split Korean negation clauses (top-5 cold errors 4/5 → 0/5)",
            "s2_l2": "Collapse duplicate physical clusters (190 rows → 182 unique)",
            "s3_k": "STEP 03 · HYBRID RANKING",
            "s3_h": "BM25 + Verified Facets + Dense RRF",
            "s3_l1": "172/190 code-verified facets · missing ≠ mismatch",
            "s3_l2": "Optional local BGE-M3 / EG2 RRF (+10.5–15.6pp LOPO Top-5)",
            "ta_label": "TRACK A · INDIVIDUAL INTENT STUDIO (Ind)",
            "ta_sub": "Turns vague taste into a peer-transferable brief",
            "ta_steps": [
                ("A1", "1-Facet Contrast", "Pair differs on 1 facet", "e.g., Leather vs Rubber"),
                ("A2", "Pick First (Blind)", "AI hypothesis stays hidden", "Photo focus pin (x, y)"),
                ("A3", "Reveal → 1-Click Filter", "Approve / edit / reject", "Apply keep/avoid + Undo"),
                ("A4", "Blind Transfer & Brief", "Unseen boundary check", "Export .md / .json brief"),
            ],
            "tb_label": "TRACK B · TEAM SHARED CRITERIA STUDIO (Grp)",
            "tb_sub": "Surfaces hidden misalignments & verifies rule transfer",
            "tb_steps": [
                ("B1", "Multi-Device Blind", "Per-member invite token", "403 isolation · 4s poll"),
                ("B2", "Reveal & 2×2 Diagnosis", "Same words / diff picks", "Lexical + BGE-M3 sim"),
                ("B3", "Rules & Rule-Breakers", "AI draft → team v1→v2", "Scope-weighted checks"),
                ("B4", "Independent Review", "Score-hidden unseen test", "Auto constraint audit"),
            ],
            "syn_text": "Track A ↔ Track B Loop · Individual briefs prime team sessions; team edge cases refine personal contrasts",
            "foot_pills": [
                "127.0.0.1 LOCALHOST ONLY",
                "PYTHON 3.10+ STDLIB CORE",
                "OUTSIDE-REPO 0o600 LOGS",
                "STUDY-LOCK PILOT READY",
            ],
        }
    else:
        copy = {
            "aria": "Multimodal CMF 전체 파이프라인 흐름도",
            "eyebrow": "END-TO-END PIPELINE · 감성 언어 입력부터 검증 가능한 CMF 판단 기준까지",
            "shared_tag": "공통 검색 · 정제 코어",
            "s1_k": "STEP 01 · 입력",
            "s1_h": "감성 브리프 + 로컬 참고사진",
            "s1_l1": '"차분하고 고급스럽게, 병원 기구처럼 차갑지 않게"',
            "s1_l2": "참고 사진은 브라우저 로컬 미리보기 전용 (외부 전송 없음)",
            "s2_k": "STEP 02 · 정제 & 중복 제거",
            "s2_h": "부정어 분리 · 물리 클러스터 통합",
            "s2_l1": "한국어 부정 절 분리·감점 (Top-5 냉감 오답 4/5 → 0/5)",
            "s2_l2": "동일 코드·사진 SHA-256 중복 제거 (190행 → 182 실물)",
            "s3_k": "STEP 03 · 하이브리드 랭킹",
            "s3_h": "BM25 + 검증속성 + Dense RRF",
            "s3_l1": "INPUT 코드 일치 172/190 반영 · 결측과 불일치 분리",
            "s3_l2": "로컬 BGE-M3 / EG2 확장 (LOPO Top-5 +10.5~15.6%p)",
            "ta_label": "TRACK A · 개인 의도 스튜디오 (Ind)",
            "ta_sub": "막연한 취향을 타인이 이해할 명시적 브리프로 구체화",
            "ta_steps": [
                ("A1", "단일 속성 대비쌍", "구조속성 1개만 다른 쌍", "예: Leather vs Rubber"),
                ("A2", "먼저 선택 (잠금)", "첫 선택 전 AI 가설 숨김", "사진 포커스 핀 (x, y)"),
                ("A3", "공개 → 원클릭 필터", "가설 승인 · 수정 · 거절", "유지/회피 반영 + Undo"),
                ("A4", "전이 검증 · 브리프", "미공개 경계 쌍 재확인", ".md / .json 브리프 출력"),
            ],
            "tb_label": "TRACK B · 팀 공동 기준 스튜디오 (Grp)",
            "tb_sub": "숨은 불일치를 드러내고 새 시편에도 적용할 공동 규칙 합의",
            "tb_steps": [
                ("B1", "멀티 기기 블라인드", "구성원 전용 토큰 초대", "403 격리 · 4초 동기화"),
                ("B2", "동시 공개 · 2×2 진단", "가짜 합의 · 가짜 이견", "어휘 + BGE-M3 유사도"),
                ("B3", "규칙 · 반례(Breaker)", "AI 초안→팀 승인 v1→v2", "적용 범위(scope) 가중"),
                ("B4", "블라인드 독립 심사", "점수 숨긴 새 시편 검증", "자동 제약 감사 · 결정록"),
            ],
            "syn_text": "Track A ↔ Track B 순환 · 개인 브리프가 팀 논의의 사전 구체화를 돕고, 팀 경계 반례가 개인 기준을 정교화",
            "foot_pills": [
                "127.0.0.1 로컬 전용",
                "PYTHON 3.10+ STDLIB 코어",
                "저장소 밖 0o600 격리 로그",
                "--study-lock 파일럿 지원",
            ],
        }

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{escape(copy["aria"])}">',
        f"<title>{escape(copy['aria'])}</title>",
        "<style>",
        f"  .pf-bg {{ fill: {_C['canvas']}; }}",
        f"  .pf-card {{ fill: {_C['card']}; stroke: {_C['line']}; stroke-width: 1; }}",
        f"  .pf-lane-a {{ fill: {_C['slate_tint']}; fill-opacity: 0.45; stroke: {_C['slate']}; stroke-opacity: 0.25; stroke-width: 1; }}",
        f"  .pf-lane-b {{ fill: {_C['sage_tint']}; fill-opacity: 0.45; stroke: {_C['sage']}; stroke-opacity: 0.25; stroke-width: 1; }}",
        f"  .pf-eyebrow {{ font: 700 10px {mono}; fill: {_C['stone']}; letter-spacing: 0.14em; }}",
        f"  .pf-k-slate {{ font: 700 9px {mono}; fill: {_C['slate']}; letter-spacing: 0.1em; }}",
        f"  .pf-k-sage {{ font: 700 9px {mono}; fill: {_C['sage']}; letter-spacing: 0.1em; }}",
        f"  .pf-k-ochre {{ font: 700 9px {mono}; fill: {_C['ochre']}; letter-spacing: 0.1em; }}",
        f"  .pf-h {{ font: 700 13px {sans}; fill: {_C['ink']}; letter-spacing: -0.01em; }}",
        f"  .pf-hs {{ font: 700 12px {sans}; fill: {_C['ink']}; letter-spacing: -0.01em; }}",
        f"  .pf-b {{ font: 500 10.5px {sans}; fill: {_C['ink_2']}; }}",
        f"  .pf-m {{ font: 500 10px {sans}; fill: {_C['stone']}; }}",
        f"  .pf-badge-a {{ fill: {_C['slate']}; }}",
        f"  .pf-badge-b {{ fill: {_C['sage']}; }}",
        f"  .pf-badge-t {{ font: 700 9.5px {mono}; fill: {_C['card']}; }}",
        f"  .pf-lane-h-a {{ font: 700 11px {mono}; fill: {_C['slate']}; letter-spacing: 0.08em; }}",
        f"  .pf-lane-h-b {{ font: 700 11px {mono}; fill: {_C['sage']}; letter-spacing: 0.08em; }}",
        f"  .pf-arrow {{ stroke: {_C['slate']}; stroke-width: 1.5; fill: none; marker-end: url(#pf-arr-s); }}",
        f"  .pf-arrow-b {{ stroke: {_C['sage']}; stroke-width: 1.5; fill: none; marker-end: url(#pf-arr-g); }}",
        f"  .pf-syn-box {{ fill: {_C['paper']}; stroke: {_C['line']}; stroke-width: 1; }}",
        f"  .pf-syn-t {{ font: 600 10.5px {sans}; fill: {_C['ink_2']}; }}",
        f"  .pf-pill {{ fill: {_C['card']}; stroke: {_C['line']}; stroke-width: 1; }}",
        f"  .pf-pill-t {{ font: 700 9px {mono}; fill: {_C['stone']}; letter-spacing: 0.08em; }}",
        "</style>",
        "<defs>",
        f'<marker id="pf-arr-s" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto"><path d="M 1.5 1.5 L 8.5 5 L 1.5 8.5" fill="none" stroke="{_C["slate"]}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></marker>',
        f'<marker id="pf-arr-g" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto"><path d="M 1.5 1.5 L 8.5 5 L 1.5 8.5" fill="none" stroke="{_C["sage"]}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></marker>',
        "</defs>",
        f'<rect class="pf-bg" x="0" y="0" width="{width}" height="{height}" rx="12"/>',
        f'<text class="pf-eyebrow" x="24" y="28">{escape(copy["eyebrow"])}</text>',
    ]

    # Top shared pipeline: 3 cards across
    shared_cards = [
        (24, 42, 336, 94, "pf-k-ochre", _C["ochre"], copy["s1_k"], copy["s1_h"], copy["s1_l1"], copy["s1_l2"]),
        (392, 42, 336, 94, "pf-k-slate", _C["slate"], copy["s2_k"], copy["s2_h"], copy["s2_l1"], copy["s2_l2"]),
        (760, 42, 336, 94, "pf-k-sage", _C["sage"], copy["s3_k"], copy["s3_h"], copy["s3_l1"], copy["s3_l2"]),
    ]
    for x, y, w, h, k_cls, bar_col, k, title, l1, l2 in shared_cards:
        parts.append(f'<rect class="pf-card" x="{x}" y="{y}" width="{w}" height="{h}" rx="9"/>')
        parts.append(f'<rect fill="{bar_col}" x="{x}" y="{y}" width="4" height="{h}" rx="2"/>')
        parts.append(f'<text class="{k_cls}" x="{x + 16}" y="{y + 21}">{escape(k)}</text>')
        parts.append(f'<text class="pf-h" x="{x + 16}" y="{y + 42}">{escape(title)}</text>')
        parts.append(f'<text class="pf-b" x="{x + 16}" y="{y + 62}">{escape(l1)}</text>')
        parts.append(f'<text class="pf-m" x="{x + 16}" y="{y + 79}">{escape(l2)}</text>')

    # Horizontal arrows between shared steps
    parts.append('<path class="pf-arrow" d="M 360 89 L 389 89"/>')
    parts.append('<path class="pf-arrow" d="M 728 89 L 757 89"/>')

    # Downward fork from Step 3 into Lane A & Lane B
    parts.append(f'<path stroke="{_C["slate"]}" stroke-width="1.4" fill="none" d="M 928 136 L 928 150 L 560 150"/>')
    parts.append('<path class="pf-arrow" d="M 560 150 L 560 162"/>')

    # Lane A (Track A)
    la_y = 165
    parts.append(f'<rect class="pf-lane-a" x="24" y="{la_y}" width="1072" height="114" rx="10"/>')
    parts.append(f'<text class="pf-lane-h-a" x="40" y="{la_y + 21}">{escape(copy["ta_label"])}</text>')
    parts.append(f'<text class="pf-m" x="1080" y="{la_y + 21}" text-anchor="end">{escape(copy["ta_sub"])}</text>')
    step_w = 240
    step_gap = 24
    for idx, (code, title, l1, l2) in enumerate(copy["ta_steps"]):
        sx = 40 + idx * (step_w + step_gap)
        sy = la_y + 31
        parts.append(f'<rect class="pf-card" x="{sx}" y="{sy}" width="{step_w}" height="71" rx="8"/>')
        parts.append(f'<rect class="pf-badge-a" x="{sx + 10}" y="{sy + 10}" width="26" height="18" rx="4"/>')
        parts.append(f'<text class="pf-badge-t" x="{sx + 23}" y="{sy + 22.5}" text-anchor="middle">{code}</text>')
        parts.append(f'<text class="pf-hs" x="{sx + 44}" y="{sy + 23}">{escape(title)}</text>')
        parts.append(f'<text class="pf-b" x="{sx + 12}" y="{sy + 44}">{escape(l1)}</text>')
        parts.append(f'<text class="pf-m" x="{sx + 12}" y="{sy + 60}">{escape(l2)}</text>')
        if idx < 3:
            ax1 = sx + step_w
            ax2 = sx + step_w + step_gap - 3
            ay = sy + 35.5
            parts.append(f'<path class="pf-arrow" d="M {ax1} {ay} L {ax2} {ay}"/>')

    # Lane B (Track B)
    lb_y = 292
    parts.append(f'<rect class="pf-lane-b" x="24" y="{lb_y}" width="1072" height="114" rx="10"/>')
    parts.append(f'<text class="pf-lane-h-b" x="40" y="{lb_y + 21}">{escape(copy["tb_label"])}</text>')
    parts.append(f'<text class="pf-m" x="1080" y="{lb_y + 21}" text-anchor="end">{escape(copy["tb_sub"])}</text>')
    for idx, (code, title, l1, l2) in enumerate(copy["tb_steps"]):
        sx = 40 + idx * (step_w + step_gap)
        sy = lb_y + 31
        parts.append(f'<rect class="pf-card" x="{sx}" y="{sy}" width="{step_w}" height="71" rx="8"/>')
        parts.append(f'<rect class="pf-badge-b" x="{sx + 10}" y="{sy + 10}" width="26" height="18" rx="4"/>')
        parts.append(f'<text class="pf-badge-t" x="{sx + 23}" y="{sy + 22.5}" text-anchor="middle">{code}</text>')
        parts.append(f'<text class="pf-hs" x="{sx + 44}" y="{sy + 23}">{escape(title)}</text>')
        parts.append(f'<text class="pf-b" x="{sx + 12}" y="{sy + 44}">{escape(l1)}</text>')
        parts.append(f'<text class="pf-m" x="{sx + 12}" y="{sy + 60}">{escape(l2)}</text>')
        if idx < 3:
            ax1 = sx + step_w
            ax2 = sx + step_w + step_gap - 3
            ay = sy + 35.5
            parts.append(f'<path class="pf-arrow-b" d="M {ax1} {ay} L {ax2} {ay}"/>')

    # Synergy bar between lanes and footer
    parts.append('<rect class="pf-syn-box" x="24" y="418" width="1072" height="28" rx="6"/>')
    parts.append(f'<text class="pf-syn-t" x="560" y="436" text-anchor="middle">{escape(copy["syn_text"])}</text>')

    # Footer pills
    pill_count = len(copy["foot_pills"])
    pill_gap = 14
    pill_w = (1072 - pill_gap * (pill_count - 1)) / pill_count
    for idx, label in enumerate(copy["foot_pills"]):
        px = 24 + idx * (pill_w + pill_gap)
        parts.append(f'<rect class="pf-pill" x="{px:.1f}" y="456" width="{pill_w:.1f}" height="24" rx="12"/>')
        parts.append(f'<text class="pf-pill-t" x="{px + pill_w / 2:.1f}" y="471.5" text-anchor="middle">{escape(label)}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def render_benchmark_charts_svg(
    stats: Mapping[str, Any] = DEFAULT_REPORT_STATS, *, lang: str = "ko"
) -> str:
    """Render a publication-grade 3-panel SVG of empirical baselines, dense RRF gains, and catalog audit."""
    _validate_lang(lang)
    prior = stats["prior_confirmed"]
    m0 = stats["m0_bm25"]
    dense = stats.get("dense_lopo", DEFAULT_REPORT_STATS["dense_lopo"])
    cat = stats["catalog_2025"]
    err = m0["errors"]

    panel_w = 340
    gap = 20
    pad = 20
    width = panel_w * 3 + gap * 4
    height = 448
    panel_top = 18
    panel_h = height - 36
    inner_w = panel_w - pad * 2

    raw_top5 = m0["set_macro_raw"]["top5"]
    exp_top5 = m0["set_macro_expanded"]["top5"]
    bge_rrf_top5 = dense["bge_m3_rrf"]["top5"]
    eg2_768 = dense.get("eg2_dense_768", {"dim": 768, "top1": 33.96, "top5": 68.76, "top10": 82.90, "mrr": 0.4974, "ndcg10": 0.5688})
    gain_eg2 = eg2_768["top5"] - raw_top5
    unlinked = cat["input_missing"] + cat["input_unmatched"]
    isolated = cat["total"] - cat["input_verified"]
    total = cat["total"]

    if lang == "en":
        copy = {
            "aria": "Multimodal CMF empirical baselines, dense RRF LOPO gains, and 2025 catalog audit",
            "p1_title": "Confirmed Prior Signal",
            "p1_sub": "openai-3-large · 36-item set mean",
            "p1_rows": ("Discrimination AUC", "Top-5 hit", "Top-1 hit"),
            "leg_model": "openai-3-large",
            "leg_shuffle": "Label shuffle",
            "p1_foot1": "Top-1 by n responses: 1 → 10.8% · 10 → 64.5%",
            "p1_foot2": "Keyword-reduced set gap: .041 → .023",
            "p2_title": f"Within-Set LOPO ({m0['participants']} · {m0['queries']:,} queries)",
            "p2_sub": f"Frozen EG2 768d lifts Top-5 {gain_eg2:+.2f}pp (BGE RRF {bge_rrf_top5:.2f}%)",
            "p2_leg1": "Top-5 (primary)",
            "p2_leg2": "Top-1",
            "p2_rows": (
                ("Auto-Expanded BM25", exp_top5, m0["set_macro_expanded"]["top1"], "cb-clay"),
                ("Raw BM25 (M0)", raw_top5, m0["set_macro_raw"]["top1"], "cb-stone"),
                ("BGE-M3 Dense (1024d)", dense["bge_m3_dense"]["top5"], dense["bge_m3_dense"]["top1"], "cb-ochre"),
                ("KoSimCSE + BM25 RRF", dense["kosimcse_rrf"]["top5"], dense["kosimcse_rrf"]["top1"], "cb-slate"),
                ("BGE-M3 + BM25 RRF", bge_rrf_top5, dense["bge_m3_rrf"]["top1"], "cb-slate"),
                ("EmbeddingGemma 2 (768d)", eg2_768["top5"], eg2_768["top1"], "cb-sage"),
            ),
            "p2_foot1": f"Auto-expand drops ({err['dropped_top5']}): cmp {err['dropped_comparison_pct']:.0f}% · mat {err['dropped_material_color_pct']:.0f}% · neg {err['dropped_negation_pct']:.0f}%",
            "p2_foot2": "Frozen zero-shot MPS · set_macro (prior corpus LOPO)",
            "p3_title": f"2025 Catalog Audit ({total} specimens)",
            "p3_sub": "Kept separate from the prior 180-item corpus",
            "p3_cats": ("Appliance", "Beauty", "Living"),
            "p3_b1": "Affective Text & Verified Photos",
            "p3_b1_cap": f"{total} affective texts · {cat['verified_photos']}/{total} verified photos",
            "p3_b2": "INPUT Code Join",
            "p3_b2_segs": ("Verified", "Conflict", "Unlinked"),
            "p3_b3": "Physical-Cluster Split",
            "p3_b3_val": f"{cat['clusters']} clusters",
            "p3_b3_cap": f"{cat['duplicate_clusters']} duplicate pairs collapsed in search & splits",
            "p3_foot1": "Negation audit: Top-5 cold/hospital errors 4/5 → 0/5",
            "p3_foot2": f"{isolated} unverified rows isolated from INPUT join",
        }
    else:
        copy = {
            "aria": "CMF 정량 평가, Dense RRF LOPO 비교 및 2025 카탈로그 검수 차트",
            "p1_title": "확정 선행 신호",
            "p1_sub": "openai-3-large · 36개 세트 평균",
            "p1_rows": ("판별 AUC", "Top-5 적중", "Top-1 적중"),
            "leg_model": "openai-3-large",
            "leg_shuffle": "라벨 셔플 대조",
            "p1_foot1": "응답 수별 Top-1: 1명 10.8% → 10명 64.5%",
            "p1_foot2": "키워드 축약 시 세트 Gap: .041 → .023",
            "p2_title": f"Within-Set LOPO ({m0['participants']}명 · {m0['queries']:,}질의)",
            "p2_sub": f"동결 EG2 768d Top-5 {gain_eg2:+.2f}%p 상승 (BGE RRF {bge_rrf_top5:.2f}%)",
            "p2_leg1": "Top-5 (주 지표)",
            "p2_leg2": "Top-1",
            "p2_rows": (
                ("자동 확장 BM25", exp_top5, m0["set_macro_expanded"]["top1"], "cb-clay"),
                ("원문 BM25 (M0 기준)", raw_top5, m0["set_macro_raw"]["top1"], "cb-stone"),
                ("BGE-M3 Dense (1024d)", dense["bge_m3_dense"]["top5"], dense["bge_m3_dense"]["top1"], "cb-ochre"),
                ("KoSimCSE + BM25 RRF", dense["kosimcse_rrf"]["top5"], dense["kosimcse_rrf"]["top1"], "cb-slate"),
                ("BGE-M3 + BM25 RRF", bge_rrf_top5, dense["bge_m3_rrf"]["top1"], "cb-slate"),
                ("EmbeddingGemma 2 (768d)", eg2_768["top5"], eg2_768["top1"], "cb-sage"),
            ),
            "p2_foot1": f"자동확장 이탈({err['dropped_top5']}건): 비교 {err['dropped_comparison_pct']:.0f}% · 소재 {err['dropped_material_color_pct']:.0f}% · 부정 {err['dropped_negation_pct']:.0f}%",
            "p2_foot2": "동결 영샷 MPS · set_macro (선행 코퍼스 홀드아웃)",
            "p3_title": f"2025 신규 카탈로그 검수 ({total}종)",
            "p3_sub": "기존 180종 응답 코퍼스와 분리된 신규 세트",
            "p3_cats": ("가전", "뷰티", "생활"),
            "p3_b1": "감성 원문 & 검증 사진",
            "p3_b1_cap": f"감성 원문 {total}건 · 검증 사진 {cat['verified_photos']}/{total}",
            "p3_b2": "INPUT 코드 조인",
            "p3_b2_segs": ("일치", "상충", "미연결"),
            "p3_b3": "물리 클러스터 분할",
            "p3_b3_val": f"{cat['clusters']} 클러스터",
            "p3_b3_cap": f"중복 시편 {cat['duplicate_clusters']}쌍(코드/SHA-256) 검색·분할 통합",
            "p3_foot1": "부정어 감사: Top-5 냉감·병원 오답 4/5 → 0/5",
            "p3_foot2": f"코드 미검증 {isolated}건은 INPUT 속성 조인 격리",
        }

    sans, mono = _FONT_SANS, _FONT_MONO
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{escape(copy["aria"])}">',
        f"<title>{escape(copy['aria'])}</title>",
        "<style>",
        f"  .cb-bg {{ fill: {_C['canvas']}; }}",
        f"  .cb-shadow {{ fill: {_C['ink']}; fill-opacity: 0.035; }}",
        f"  .cb-card {{ fill: {_C['card']}; stroke: {_C['line']}; stroke-width: 1; }}",
        f"  .cb-rule {{ stroke: {_C['line']}; stroke-width: 1; }}",
        f"  .cb-num {{ font: 700 10px {mono}; fill: {_C['slate']}; letter-spacing: 0.04em; }}",
        f"  .cb-kicker {{ font: 600 9px {mono}; fill: {_C['stone']}; letter-spacing: 0.14em; }}",
        f"  .cb-title {{ font: 700 13.5px {sans}; fill: {_C['ink']}; letter-spacing: -0.01em; }}",
        f"  .cb-sub {{ font: 500 10.5px {sans}; fill: {_C['stone']}; }}",
        f"  .cb-label {{ font: 600 10.5px {sans}; fill: {_C['ink_2']}; }}",
        f"  .cb-label-b {{ font: 700 10.5px {sans}; fill: {_C['sage']}; }}",
        f"  .cb-legend {{ font: 500 10px {sans}; fill: {_C['stone']}; }}",
        f"  .cb-val {{ font: 700 10.5px {mono}; fill: {_C['ink']}; font-variant-numeric: tabular-nums; }}",
        f"  .cb-val-sage {{ font: 700 10.5px {mono}; fill: {_C['sage']}; font-variant-numeric: tabular-nums; }}",
        f"  .cb-val-mute {{ font: 600 9px {mono}; fill: {_C['stone_2']}; font-variant-numeric: tabular-nums; }}",
        f"  .cb-axis {{ font: 500 9px {mono}; fill: {_C['stone_2']}; font-variant-numeric: tabular-nums; }}",
        f"  .cb-seg {{ font: 700 9px {mono}; fill: {_C['card']}; }}",
        f"  .cb-grid {{ stroke: {_C['grid']}; stroke-width: 1; stroke-dasharray: 2 3; }}",
        f"  .cb-axisline {{ stroke: {_C['axis']}; stroke-width: 1; }}",
        f"  .cb-track {{ fill: {_C['paper']}; }}",
        f"  .cb-note {{ fill: {_C['paper']}; }}",
        f"  .cb-note-bar {{ fill: {_C['stone_2']}; }}",
        f"  .cb-foot {{ font: 500 9.5px {sans}; fill: {_C['ink_2']}; }}",
        f"  .cb-slate {{ fill: {_C['slate']}; }}",
        f"  .cb-sage {{ fill: {_C['sage']}; }}",
        f"  .cb-clay {{ fill: {_C['clay']}; }}",
        f"  .cb-ochre {{ fill: {_C['ochre']}; }}",
        f"  .cb-stone {{ fill: {_C['stone']}; }}",
        f"  .cb-shuffle {{ fill: {_C['shuffle']}; }}",
        "</style>",
        f'<rect class="cb-bg" x="0" y="0" width="{width}" height="{height}" rx="12"/>',
    ]

    def panel(index: int, x: int, kicker: str, title: str, sub: str) -> None:
        parts.append(f'<rect class="cb-shadow" x="{x}" y="{panel_top + 2}" width="{panel_w}" height="{panel_h}" rx="10"/>')
        parts.append(f'<rect class="cb-card" x="{x}" y="{panel_top}" width="{panel_w}" height="{panel_h}" rx="10"/>')
        parts.append(f'<text class="cb-num" x="{x + pad}" y="42">{index:02d}</text>')
        parts.append(f'<text class="cb-kicker" x="{x + pad + 22}" y="42">{escape(kicker)}</text>')
        parts.append(f'<text class="cb-title" x="{x + pad}" y="63">{escape(title)}</text>')
        parts.append(f'<text class="cb-sub" x="{x + pad}" y="81">{escape(sub)}</text>')
        parts.append(f'<line class="cb-rule" x1="{x + pad}" y1="95" x2="{x + panel_w - pad}" y2="95"/>')

    def legend(x: float, baseline: float, items: Sequence[tuple[str, str]]) -> None:
        cursor = float(x)
        for cls, text in items:
            parts.append(f'<rect class="{cls}" x="{cursor:.1f}" y="{baseline - 8:.1f}" width="9" height="9" rx="2"/>')
            parts.append(f'<text class="cb-legend" x="{cursor + 14:.1f}" y="{baseline:.1f}">{escape(text)}</text>')
            cursor += 14 + _text_width(text, 10.0) + 14

    def note(x: int, lines: Sequence[str]) -> None:
        parts.append(f'<rect class="cb-note" x="{x + pad}" y="356" width="{inner_w}" height="56" rx="6"/>')
        parts.append(f'<rect class="cb-note-bar" x="{x + pad + 10}" y="366" width="2" height="36" rx="1"/>')
        for i, line in enumerate(lines):
            parts.append(f'<text class="cb-foot" x="{x + pad + 20}" y="{379 + i * 19}">{escape(line)}</text>')

    # Panel 01 — prior confirmed signal vs. label-shuffle control
    x1 = gap
    panel(1, x1, "PRIOR · CONFIRMED", copy["p1_title"], copy["p1_sub"])
    legend(x1 + pad, 115, [("cb-sage", copy["leg_model"]), ("cb-shuffle", copy["leg_shuffle"])])
    track_x = x1 + pad
    track_w = 212
    value_x = track_x + track_w + 12
    bar_rows = [
        (copy["p1_rows"][0], prior["auc"], prior["shuffle_auc"]),
        (copy["p1_rows"][1], prior["top5"], prior["shuffle_top5"]),
        (copy["p1_rows"][2], prior["top1"], prior["shuffle_top1"]),
    ]
    for idx, (label, actual, shuffle) in enumerate(bar_rows):
        rt = 134 + idx * 62
        parts.append(f'<text class="cb-label" x="{track_x}" y="{rt + 12}">{escape(label)}</text>')
        for pct in (25, 50, 75, 100):
            gx = track_x + track_w * pct / 100.0
            parts.append(f'<line class="cb-grid" x1="{gx:.1f}" y1="{rt + 18}" x2="{gx:.1f}" y2="{rt + 48}"/>')
        parts.append(f'<line class="cb-axisline" x1="{track_x}" y1="{rt + 18}" x2="{track_x}" y2="{rt + 48}"/>')
        w_act = track_w * (actual / 100.0)
        w_shuf = max(3.0, track_w * (shuffle / 100.0))
        parts.append(f'<rect class="cb-track" x="{track_x}" y="{rt + 20}" width="{track_w}" height="14" rx="2"/>')
        parts.append(f'<rect class="cb-sage" x="{track_x}" y="{rt + 20}" width="{w_act:.1f}" height="14" rx="2"/>')
        parts.append(f'<text class="cb-val" x="{value_x}" y="{rt + 31}">{actual:.1f}%</text>')
        parts.append(f'<rect class="cb-shuffle" x="{track_x}" y="{rt + 38}" width="{w_shuf:.1f}" height="6" rx="1.5"/>')
        parts.append(f'<text class="cb-val-mute" x="{value_x}" y="{rt + 45}">{shuffle:.1f}%</text>')
    for pct in (0, 25, 50, 75, 100):
        gx = track_x + track_w * pct / 100.0
        tick = f"{pct}%" if pct == 100 else str(pct)
        parts.append(f'<text class="cb-axis" x="{gx:.1f}" y="330" text-anchor="middle">{tick}</text>')
    note(x1, (copy["p1_foot1"], copy["p1_foot2"]))

    # Panel 02 — Within-Set LOPO progression: Auto-Expanded → Raw BM25 → Dense → Hybrid RRF
    x2 = x1 + panel_w + gap
    panel(2, x2, "M0 → DENSE RRF · LOPO", copy["p2_title"], copy["p2_sub"])
    legend(x2 + pad, 115, [("cb-sage", copy["p2_leg1"]), ("cb-shuffle", copy["p2_leg2"])])
    p2_tx = x2 + pad
    p2_tw = 212
    p2_vx = p2_tx + p2_tw + 12
    scale_max = 80.0
    for idx, (label, top5_v, top1_v, cls) in enumerate(copy["p2_rows"]):
        ry = 124 + idx * 34
        is_best = cls == "cb-sage"
        lbl_cls = "cb-label-b" if is_best else "cb-label"
        val_cls = "cb-val-sage" if is_best else "cb-val"
        parts.append(f'<text class="{lbl_cls}" x="{p2_tx}" y="{ry + 10}">{escape(label)}</text>')
        for pct in (25, 50, 75):
            gx = p2_tx + p2_tw * (pct / scale_max)
            parts.append(f'<line class="cb-grid" x1="{gx:.1f}" y1="{ry + 14}" x2="{gx:.1f}" y2="{ry + 31}"/>')
        w5 = p2_tw * min(1.0, top5_v / scale_max)
        w1 = p2_tw * min(1.0, top1_v / scale_max)
        parts.append(f'<rect class="cb-track" x="{p2_tx}" y="{ry + 14}" width="{p2_tw}" height="10" rx="2"/>')
        parts.append(f'<rect class="{cls}" x="{p2_tx}" y="{ry + 14}" width="{w5:.1f}" height="10" rx="2"/>')
        parts.append(f'<text class="{val_cls}" x="{p2_vx}" y="{ry + 22}">{top5_v:.2f}%</text>')
        parts.append(f'<rect class="cb-shuffle" x="{p2_tx}" y="{ry + 26}" width="{w1:.1f}" height="4" rx="1.5"/>')
        parts.append(f'<text class="cb-val-mute" x="{p2_vx}" y="{ry + 31}">{top1_v:.1f}%</text>')
    for pct in (0, 25, 50, 75):
        gx = p2_tx + p2_tw * (pct / scale_max)
        tick = f"{pct}%" if pct == 75 else str(pct)
        parts.append(f'<text class="cb-axis" x="{gx:.1f}" y="342" text-anchor="middle">{tick}</text>')
    note(x2, (copy["p2_foot1"], copy["p2_foot2"]))

    # Panel 03 — 2025 catalog audit, INPUT join, and physical-cluster split
    x3 = x2 + panel_w + gap
    panel(3, x3, "2025 · CATALOG AUDIT", copy["p3_title"], copy["p3_sub"])

    def stacked(y: int, segments: Sequence[tuple[int, str, str | None]]) -> None:
        bar_x = x3 + pad
        parts.append(f'<rect class="cb-track" x="{bar_x}" y="{y}" width="{inner_w}" height="22" rx="3"/>')
        cursor = float(bar_x)
        for i, (count, cls, inside) in enumerate(segments):
            seg_w = inner_w * (count / float(total))
            draw_w = max(3.0, seg_w - (2.0 if i < len(segments) - 1 else 0.0))
            parts.append(f'<rect class="{cls}" x="{cursor:.1f}" y="{y}" width="{draw_w:.1f}" height="22" rx="3"/>')
            if inside and _text_width(inside, 9) + 14 <= draw_w:
                parts.append(f'<text class="cb-seg" x="{cursor + 8:.1f}" y="{y + 15}">{escape(inside)}</text>')
            cursor += seg_w

    def block_head(hb: int, heading: str, value: str) -> None:
        parts.append(f'<text class="cb-label" x="{x3 + pad}" y="{hb}">{escape(heading)}</text>')
        parts.append(f'<text class="cb-val" x="{x3 + panel_w - pad}" y="{hb}" text-anchor="end">{escape(value)}</text>')

    cat_names = copy["p3_cats"]
    cat_counts = (cat["categories"]["가전"], cat["categories"]["뷰티"], cat["categories"]["생활"])

    hb = 122
    block_head(hb, copy["p3_b1"], f"{cat['verified_photos']}/{total}")
    stacked(hb + 9, [(n, "cb-sage", f"{name} {n}") for name, n in zip(cat_names, cat_counts)])
    parts.append(f'<text class="cb-legend" x="{x3 + pad}" y="{hb + 46}">{escape(copy["p3_b1_cap"])}</text>')

    hb = 200
    seg_names = copy["p3_b2_segs"]
    block_head(hb, copy["p3_b2"], f"{cat['input_verified']}/{total}")
    stacked(
        hb + 9,
        [
            (cat["input_verified"], "cb-sage", f"{seg_names[0]} {cat['input_verified']}"),
            (cat["input_conflict"], "cb-clay", None),
            (unlinked, "cb-ochre", None),
        ],
    )
    legend(
        x3 + pad,
        hb + 46,
        [
            ("cb-sage", f"{seg_names[0]} {cat['input_verified']}"),
            ("cb-clay", f"{seg_names[1]} {cat['input_conflict']}"),
            ("cb-ochre", f"{seg_names[2]} {unlinked}"),
        ],
    )

    hb = 278
    split = cat["split"]
    block_head(hb, copy["p3_b3"], copy["p3_b3_val"])
    stacked(
        hb + 9,
        [
            (split["train"], "cb-slate", f"train {split['train']}"),
            (split["val"], "cb-ochre", f"val {split['val']}"),
            (split["test"], "cb-sage", f"test {split['test']}"),
        ],
    )
    parts.append(f'<text class="cb-legend" x="{x3 + pad}" y="{hb + 46}">{escape(copy["p3_b3_cap"])}</text>')
    note(x3, (copy["p3_foot1"], copy["p3_foot2"]))

    parts.append("</svg>")
    return "\n".join(parts)


def render_architecture_svg(*, lang: str = "ko") -> str:
    """Render a layered vector system architecture diagram for README and visual report."""
    _validate_lang(lang)
    width = 1120
    height = 372
    aria = (
        "Multimodal CMF System Architecture"
        if lang == "en"
        else "Multimodal CMF 시스템 아키텍처"
    )
    sans, mono = _FONT_SANS, _FONT_MONO
    tones = {
        "neutral": (_C["stone"], _C["paper"]),
        "slate": (_C["slate"], _C["slate_tint"]),
        "ochre": (_C["ochre"], _C["ochre_tint"]),
        "sage": (_C["sage"], _C["sage_tint"]),
    }
    style = [
        f"  .ca-bg {{ fill: {_C['canvas']}; }}",
        f"  .ca-shadow {{ fill: {_C['ink']}; fill-opacity: 0.035; }}",
        f"  .ca-card {{ fill: {_C['card']}; }}",
        f"  .ca-outline {{ fill: none; stroke: {_C['line']}; stroke-width: 1; }}",
        f"  .ca-back {{ fill: {_C['paper']}; stroke: {_C['line']}; stroke-width: 1; }}",
        f"  .ca-rule {{ stroke: {_C['line']}; stroke-width: 1; }}",
        f"  .ca-col-num {{ font: 700 9.5px {mono}; fill: {_C['slate']}; letter-spacing: 0.06em; }}",
        f"  .ca-col {{ font: 600 9px {mono}; fill: {_C['stone']}; letter-spacing: 0.14em; }}",
        f"  .ca-k {{ font: 700 9px {mono}; letter-spacing: 0.12em; }}",
        f"  .ca-h {{ font: 700 13px {sans}; fill: {_C['ink']}; letter-spacing: -0.01em; }}",
        f"  .ca-b {{ font: 500 10.5px {sans}; fill: {_C['ink_2']}; }}",
        f"  .ca-pill {{ fill: {_C['paper']}; stroke: {_C['line']}; stroke-width: 1; }}",
        f"  .ca-pill-t {{ font: 700 8.5px {mono}; fill: {_C['stone']}; letter-spacing: 0.08em; }}",
        f"  .ca-legend {{ font: 500 9.5px {sans}; fill: {_C['stone']}; }}",
        f"  .ca-flow {{ stroke: {_C['slate']}; stroke-width: 1.4; fill: none; marker-end: url(#ca-arr); }}",
        f"  .ca-hook {{ stroke: {_C['ochre']}; stroke-width: 1.3; stroke-dasharray: 4 3; fill: none; marker-end: url(#ca-arr-hook); }}",
        f"  .ca-flow-key {{ stroke: {_C['slate']}; stroke-width: 1.4; }}",
        f"  .ca-hook-key {{ stroke: {_C['ochre']}; stroke-width: 1.3; stroke-dasharray: 4 3; }}",
        f"  .ca-dot-flow {{ fill: {_C['slate']}; }}",
        f"  .ca-dot-hook {{ fill: {_C['ochre']}; }}",
    ]
    for tone, (accent, tint) in tones.items():
        style.append(f"  .ca-accent-{tone} {{ fill: {accent}; }}")
        style.append(f"  .ca-band-{tone} {{ fill: {tint}; }}")

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{escape(aria)}">',
        f"<title>{escape(aria)}</title>",
        "<style>",
        *style,
        "</style>",
        "<defs>",
        f'<marker id="ca-arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M 1 1.5 L 9 5 L 1 8.5" fill="none" stroke="{_C["slate"]}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></marker>',
        f'<marker id="ca-arr-hook" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M 1 1.5 L 9 5 L 1 8.5" fill="none" stroke="{_C["ochre"]}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></marker>',
        "</defs>",
        f'<rect class="ca-bg" x="0" y="0" width="{width}" height="{height}" rx="12"/>',
    ]

    columns = [
        (24, "01", "DATA ASSETS"),
        (295, "02", "RETRIEVAL & ADAPTERS"),
        (590, "03", "STATE & TELEMETRY"),
        (860, "04", "STUDIOS"),
    ]
    for cx, num, label in columns:
        parts.append(f'<text class="ca-col-num" x="{cx}" y="22">{num}</text>')
        parts.append(f'<text class="ca-col" x="{cx + 20}" y="22">{escape(label)}</text>')

    if lang == "en":
        nodes = [
            ("neutral", 24, 34, 225, 132, "DATA ASSET A (PRIVATE)", "2025 Catalog & Workbook", ["190 texts + 190 verified photos", "182 physical clusters (8 dedup)", "INPUT verified 172 / isolated 18", "cmf.evidence · cmf.workbook"], False),
            ("neutral", 24, 198, 225, 134, "DATA ASSET B (SEPARATE)", "Prior Response Corpus", ["180 items (A–E) × 112 = 4,032", "Equal set weight set_macro", "BM25 + BGE-M3 RRF LOPO", "cmf.splits · cmf.evaluation"], False),
            ("slate", 295, 34, 250, 148, "SEARCH & DIAGNOSTIC CORE", "Negation · Dedup · RRF", ["Korean negation clause demotion", "190 → 182 cluster deduplication", "1-facet diagnostic contrast pairs", "cmf.retrieval · register_ranker"], False),
            ("ochre", 295, 204, 250, 128, "ADAPTERS & BENCHMARK", "Dense · Multimodal · Eval", ["BGE-M3 / KoSimCSE / Ollama", "EmbeddingGemma 2 (Text+Vision)", "cmf.benchmark (Recall/nDCG)", "cmf.adapters.multimodal"], False),
            ("neutral", 590, 34, 225, 298, "STATE & M2 TELEMETRY", "Sessions · Privacy · Pilot", ["Outside-repo 0o600 storage", "*.state.json + *.events.jsonl", "--study-lock condition guard", "Token auth (403) & 4s sync", "BGE-M3 semantic alignment sim", "Jaccard/Brier · auto audit", "cmf.analyze_sessions (M3)"], False),
            ("sage", 860, 34, 236, 140, "TRACK A · WEB STUDIO", "Ind · Intent Studio", ["Hypothesis blind until 1st pick", "1-click hypothesis → filter", "Photo pin (x,y) · boundary check", "Undo stack · .md/.json brief"], True),
            ("sage", 860, 192, 236, 140, "TRACK B · WEB STUDIO", "Grp · Shared Criteria", ["Multi-device blind invite links", "2×2 mismatch · semantic sim", "Scope rules v1→v2 · breakers", "Blind review & auto audit"], True),
        ]
        legend_items = ("Core data & event flow", "Optional dense/multimodal adapter & benchmark hook")
    else:
        nodes = [
            ("neutral", 24, 34, 225, 132, "DATA ASSET A (PRIVATE)", "2025 카탈로그 · 워크북", ["190 감성원문 + 190 검증사진", "182 물리 클러스터 (중복 8쌍 통합)", "INPUT 코드검증 172 / 격리 18", "cmf.evidence · cmf.workbook"], False),
            ("neutral", 24, 198, 225, 134, "DATA ASSET B (SEPARATE)", "선행 응답 코퍼스", ["180종(A–E) × 112명 = 4,032건", "5세트 동일가중 set_macro", "BM25 + BGE-M3 RRF LOPO", "cmf.splits · cmf.evaluation"], False),
            ("slate", 295, 34, 250, 148, "SEARCH & DIAGNOSTIC CORE", "부정어 · 중복제거 · RRF", ["한국어 부정어 절 분리·감점", "물리 클러스터 190→182 중복 제거", "단일 구조속성 진단 대비쌍", "cmf.retrieval · register_ranker"], False),
            ("ochre", 295, 204, 250, 128, "ADAPTERS & BENCHMARK", "밀집 · 멀티모달 · 평가", ["BGE-M3 / KoSimCSE / Ollama", "EmbeddingGemma 2 (Text+Vision)", "cmf.benchmark (Recall/nDCG)", "cmf.adapters.multimodal"], False),
            ("neutral", 590, 34, 225, 298, "STATE & M2 TELEMETRY", "세션 · 프라이버시 · 파일럿", ["저장소 밖 0o600 강제 격리", "*.state.json + *.events.jsonl", "--study-lock 실험 조건 잠금", "토큰 403 격리 · 4초 자동 동기화", "BGE-M3 의미 유사도 자동 연동", "Jaccard/Brier · 자동 제약 감사", "cmf.analyze_sessions (M3)"], False),
            ("sage", 860, 34, 236, 140, "TRACK A · WEB STUDIO", "Ind · 개인 의도 스튜디오", ["첫 선택 후 AI 가설 공개(잠금)", "가설 → 검색 필터 원클릭 반영", "사진 핀 (x,y) · 경계 전이 검증", "Undo 스택 · .md/.json 브리프"], True),
            ("sage", 860, 192, 236, 140, "TRACK B · WEB STUDIO", "Grp · 팀 공동 기준 스튜디오", ["멀티 기기 블라인드 초대 링크", "2×2 불일치 · 임베딩 의미 진단", "scope 규칙 v1→v2 · 경계 반례", "블라인드 독립심사 · 자동 감사"], True),
        ]
        legend_items = ("핵심 데이터 · 이벤트 흐름", "선택적 밀집/멀티모달 어댑터 · 벤치마크 훅")

    band_h = 48
    for tone, x, y, w, h, kicker, title, bullets, layered in nodes:
        if layered:
            parts.append(f'<rect class="ca-back" x="{x + 6}" y="{y + 6}" width="{w}" height="{h}" rx="9"/>')
        parts.append(f'<rect class="ca-shadow" x="{x}" y="{y + 2}" width="{w}" height="{h}" rx="9"/>')
        parts.append(f'<rect class="ca-card" x="{x}" y="{y}" width="{w}" height="{h}" rx="9"/>')
        parts.append(
            f'<path class="ca-band-{tone}" d="M {x} {y + band_h} V {y + 9} Q {x} {y} {x + 9} {y} '
            f'H {x + w - 9} Q {x + w} {y} {x + w} {y + 9} V {y + band_h} Z"/>'
        )
        parts.append(f'<line class="ca-rule" x1="{x}" y1="{y + band_h}" x2="{x + w}" y2="{y + band_h}"/>')
        parts.append(f'<rect class="ca-outline" x="{x}" y="{y}" width="{w}" height="{h}" rx="9"/>')
        parts.append(f'<rect class="ca-accent-{tone}" x="{x + 14}" y="{y + 15}" width="10" height="3" rx="1"/>')
        parts.append(f'<text class="ca-k ca-accent-{tone}" x="{x + 30}" y="{y + 20}">{escape(kicker)}</text>')
        parts.append(f'<text class="ca-h" x="{x + 14}" y="{y + 39}">{escape(title)}</text>')
        for i, line in enumerate(bullets):
            by = y + 68 + i * 18
            parts.append(f'<circle class="ca-accent-{tone}" cx="{x + 17}" cy="{by - 3.5}" r="1.8"/>')
            parts.append(f'<text class="ca-b" x="{x + 25}" y="{by}">{escape(line)}</text>')

    pill_text = "0o600 · OUTSIDE REPO"
    pill_w = 144
    parts.append(f'<rect class="ca-pill" x="604" y="302" width="{pill_w}" height="20" rx="10"/>')
    parts.append(f'<text class="ca-pill-t" x="{604 + pill_w / 2:.1f}" y="315" text-anchor="middle">{escape(pill_text)}</text>')

    arrows = [
        ("flow", 249, 100, 292, 100),
        ("flow", 249, 265, 292, 265),
        ("flow", 545, 108, 587, 108),
        ("hook", 545, 268, 587, 268),
        ("flow", 815, 104, 857, 104),
        ("flow", 815, 262, 857, 262),
        ("hook", 420, 204, 420, 185),
    ]
    for kind, ax1, ay1, ax2, ay2 in arrows:
        parts.append(f'<circle class="ca-dot-{kind}" cx="{ax1}" cy="{ay1}" r="2.4"/>')
        parts.append(f'<path class="ca-{kind}" d="M {ax1} {ay1} L {ax2} {ay2}"/>')

    lx = 24.0
    ly = 358
    for kind, label in zip(("flow", "hook"), legend_items):
        parts.append(f'<line class="ca-{kind}-key" x1="{lx:.1f}" y1="{ly - 3.5}" x2="{lx + 22:.1f}" y2="{ly - 3.5}"/>')
        parts.append(f'<text class="ca-legend" x="{lx + 30:.1f}" y="{ly}">{escape(label)}</text>')
        lx += 30 + _text_width(label, 9.5) + 28

    parts.append("</svg>")
    return "\n".join(parts)


def render_experiments_charts_svg(
    stats: Mapping[str, Any] = DEFAULT_REPORT_STATS, *, lang: str = "ko"
) -> str:
    """Render a 4-panel chart suite for 3-split LoRA/MRL eval, training dynamics, ambiguity audit, and QBC sim."""
    _validate_lang(lang)
    width = 1120
    height = 788
    sans, mono = _FONT_SANS, _FONT_MONO
    mrl = stats.get("mrl_adapter", DEFAULT_REPORT_STATS["mrl_adapter"])
    splits = mrl.get("three_splits", DEFAULT_REPORT_STATS["mrl_adapter"]["three_splits"])
    v1_hist = mrl.get("v1_history", DEFAULT_REPORT_STATS["mrl_adapter"]["v1_history"])
    v2_hist = mrl.get("v2_history", DEFAULT_REPORT_STATS["mrl_adapter"]["v2_history"])
    amb = stats.get("ambiguity_audit", DEFAULT_REPORT_STATS["ambiguity_audit"])
    sim = stats.get("committee_sim", DEFAULT_REPORT_STATS["committee_sim"])

    is_en = lang == "en"
    aria = (
        "Multimodal CMF 3-Split Retrieval Evaluation, Training Audit, Ambiguity Entropy, and QBC Simulation"
        if is_en
        else "Multimodal CMF 3분할 일반화 검증 · 학습 동역학 감사 · 어휘 모호성 · QBC 위원회 시각화"
    )
    copy = {
        "p1_k": "01 · 3-SPLIT DISJOINT EVAL (TOP-5)",
        "p1_t": "Strict Unseen Generalization (5-Seed + Backbone LoRA)" if is_en else "3종 엄격 미지 분할 일반화 검증 (5시드 + 백본 LoRA)",
        "p1_sub": "Bootstrap 5,000 resamples across unseen user, specimen & double-unseen splits" if is_en else "미지 참가자(828) · 미지 시편(784) · 완전 미지(161) Top-5 성능 및 p값 검증",
        "p1_leg": [
            ("stone", "BM25"),
            ("shuffle", "Frozen BGE" if is_en else "동결 BGE"),
            ("slate", "BGE v2+RRF (5s)" if is_en else "BGE v2+RRF(5시드)"),
            ("ochre", "Frozen EG2" if is_en else "동결 EG2"),
            ("sage", "Backbone LoRA" if is_en else "백본 LoRA / EG2 v2"),
        ],
        "p1_splits": [
            (
                "unseen_participant",
                "Unseen Users (828q · 23)" if is_en else "미지 참가자 (828질의 · 23명)",
                splits["unseen_participant"]["note_en"] if is_en else splits["unseen_participant"]["note_ko"],
                "EG2 LoRA (256d)" if is_en else "EG2 LoRA (256d)",
                splits["unseen_participant"]["eg2_lora_256d"],
            ),
            (
                "unseen_specimen",
                "Unseen Specs (784q · 35)" if is_en else "미지 시편 (784질의 · 35종)",
                splits["unseen_specimen"]["note_en"] if is_en else splits["unseen_specimen"]["note_ko"],
                "EG2 Adapter v2" if is_en else "EG2 어댑터 v2",
                splits["unseen_specimen"]["eg2_v2"],
            ),
            (
                "double_unseen",
                "Double Unseen (161q)" if is_en else "완전 미지 (161질의 · 23×35)",
                splits["double_unseen"]["note_en"] if is_en else splits["double_unseen"]["note_ko"],
                "BGE LoRA (1024d)" if is_en else "BGE LoRA (1024d)",
                splits["double_unseen"]["bge_lora_1024d"],
            ),
        ],
        "p1_foot": "BGE v2+RRF beats frozen RRF across splits; BGE LoRA reaches 75.1% on double-unseen (p=.0008)." if is_en else "5시드 BGE v2+RRF 전 분할 유의 개선 · 완전 미지 분할서 BGE 백본 LoRA 75.1% (p=.0008)",
        "p2_k": "02 · TRAINING DYNAMICS AUDIT",
        "p2_t": "Buggy v1 MLP Collapse vs. Fixed v2 Val Top@5" if is_en else "초기 v1 과적합 붕괴 vs. 결함 수정 v2 검증(Val) Top@5",
        "p2_sub": "Fixing InfoNCE logit scaling, pair sampling & float32 precision stabilized learning" if is_en else "InfoNCE 스케일 · (유저,시편) 개별 쌍 샘플링 · float32 정밀도 수정 후 붕괴 해소",
        "p2_leg1": "v1 Buggy MLP (35s)" if is_en else "v1 결함 MLP (35초)",
        "p2_leg2": "v2 Fixed Adapter (Seed 0)" if is_en else "v2 수정 어댑터 (Seed 0)",
        "p2_badge_v1": "v1 Peak E2 61.9% → E16 54.1%" if is_en else "v1 E2 정점 61.9% → E16 54.1%",
        "p2_badge_v2": "v2 Peak E7 60.0% · holds ~58.5%" if is_en else "v2 E7 60.0% · E16까지 58%대 유지",
        "p2_foot": "v2 stays generalized through E16 (val nDCG@10 .4871 at E11), eliminating E2 collapse." if is_en else "v2는 E7 최고점 후 E16까지 안정 유지(val nDCG .4871), E2 이후 급락 결함 완전 제거",
        "p3_k": "03 · LEXICAL AMBIGUITY AUDIT",
        "p3_t": "Normalized Specimen Entropy Across 4,032 Responses" if is_en else "4,032건 응답 어휘 모호성 감사 (표준화 엔트로피 H)",
        "p3_sub": "Abstract sensory words scatter widely; concrete referents stay tightly grounded" if is_en else "추상 감성어는 시편 전반에 분산(오해 위험↑) · 물리 지시어는 소수 시편 집중",
        "p3_leg1": "Most Ambiguous" if is_en else "모호·분산 상위",
        "p3_leg2": "Most Grounded" if is_en else "물리 접지 상위",
        "p3_foot": "Motivates Track B Lexicon-Referent Bridge linking vague terms to anchors." if is_en else "Track B '어휘-지시대상 브리지'가 추상어를 우드·헤어라인 등 구체 시편과 연결하는 근거",
        "p4_k": "04 · OFFLINE SIMULATION (NOT HUMAN PILOT)",
        "p4_t": "QBC Hypothesis Committee Active Alignment (Clicks 1–5)" if is_en else "QBC 가설 위원회 능동 질문 일치율 (클릭 1–5)",
        "p4_sub": "182 physical clusters (127 train / 55 test) · 5 latent CMF personas" if is_en else "182 실물 클러스터(127/55) · 5개 가상 CMF 페르소나 구조속성 효용 기준",
        "p4_c1": "QBC (.8944)" if is_en else "QBC 위원회 (.8944)",
        "p4_c2": "Random (.8284)" if is_en else "무작위 쌍 (.8284)",
        "p4_c3": "1-Facet (.7835)" if is_en else "단일 속성 (.7835)",
        "p4_foot": "Offline facet-utility simulation; human user pilot required before final claim." if is_en else "오프라인 시뮬레이션 수치로, 실제 디자이너 대상 인간 파일럿 검증이 후속 과제임",
    }

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{escape(aria)}">',
        f"<title>{escape(aria)}</title>",
        "<style>",
        f"  .ec-bg {{ fill: {_C['canvas']}; }}",
        f"  .ec-card {{ fill: {_C['card']}; stroke: {_C['line']}; stroke-width: 1; }}",
        f"  .ec-grid {{ stroke: {_C['paper']}; stroke-width: 1; }}",
        f"  .ec-axis {{ stroke: {_C['axis']}; stroke-width: 1; }}",
        f"  .ec-k {{ font: 700 9.5px {mono}; letter-spacing: 0.08em; fill: {_C['slate']}; }}",
        f"  .ec-k-warn {{ fill: {_C['ochre']}; }}",
        f"  .ec-h {{ font: 700 13.5px {sans}; fill: {_C['ink']}; letter-spacing: -0.02em; }}",
        f"  .ec-sub {{ font: 500 10.2px {sans}; fill: {_C['stone']}; }}",
        f"  .ec-lbl {{ font: 600 10.2px {sans}; fill: {_C['ink_2']}; }}",
        f"  .ec-lbl-sm {{ font: 600 9.4px {sans}; fill: {_C['ink_2']}; }}",
        f"  .ec-val {{ font: 700 9.8px {mono}; fill: {_C['ink']}; font-variant-numeric: tabular-nums; }}",
        f"  .ec-muted {{ font: 500 9.2px {mono}; fill: {_C['stone']}; }}",
        f"  .ec-note {{ font: 600 9.2px {mono}; fill: {_C['sage']}; }}",
        f"  .ec-foot {{ font: 500 9.8px {sans}; fill: {_C['stone']}; }}",
        f"  .ec-stone {{ fill: {_C['stone']}; }}",
        f"  .ec-shuffle {{ fill: {_C['shuffle']}; }}",
        f"  .ec-slate {{ fill: {_C['slate']}; }}",
        f"  .ec-ochre {{ fill: {_C['ochre']}; }}",
        f"  .ec-sage {{ fill: {_C['sage']}; }}",
        f"  .ec-clay {{ fill: {_C['clay']}; }}",
        "</style>",
        f'<rect class="ec-bg" x="0" y="0" width="{width}" height="{height}" rx="14"/>',
    ]

    def _card(x: float, y: float, w: float, h: float, k: str, title: str, sub: str, warn: bool = False) -> None:
        parts.append(f'<rect class="ec-card" x="{x}" y="{y}" width="{w}" height="{h}" rx="12"/>')
        k_cls = "ec-k ec-k-warn" if warn else "ec-k"
        parts.append(f'<text class="{k_cls}" x="{x + 22}" y="{y + 25}">{escape(k)}</text>')
        parts.append(f'<text class="ec-h" x="{x + 22}" y="{y + 45}">{escape(title)}</text>')
        parts.append(f'<text class="ec-sub" x="{x + 22}" y="{y + 62}">{escape(sub)}</text>')
        parts.append(f'<line class="ec-axis" x1="{x + 22}" y1="{y + 72}" x2="{x + w - 22}" y2="{y + 72}"/>')

    # ---- Panel A: 3-Split Disjoint Generalization ----
    x1, y1, cw, ch = 24, 22, 526, 362
    _card(x1, y1, cw, ch, copy["p1_k"], copy["p1_t"], copy["p1_sub"])
    lx = x1 + 22.0
    for tone, lbl in copy["p1_leg"]:
        parts.append(f'<rect class="ec-{tone}" x="{lx:.1f}" y="{y1 + 81}" width="9" height="8" rx="2"/>')
        parts.append(f'<text class="ec-muted" x="{lx + 13:.1f}" y="{y1 + 88}">{escape(lbl)}</text>')
        lx += 13 + _text_width(lbl, 9.2) + 12

    bar_x = x1 + 206
    bar_w_max = 252.0
    for pct in (25, 50, 75):
        gx = bar_x + bar_w_max * (pct / 85.0)
        parts.append(f'<line class="ec-grid" x1="{gx:.1f}" y1="{y1 + 100}" x2="{gx:.1f}" y2="{y1 + 320}"/>')

    for s_idx, (s_key, s_title, s_note, fifth_lbl, fifth_val) in enumerate(copy["p1_splits"]):
        sp = splits[s_key]
        sy0 = y1 + 102 + s_idx * 74
        if s_idx > 0:
            parts.append(f'<line class="ec-grid" x1="{x1 + 22}" y1="{sy0 - 5}" x2="{x1 + cw - 22}" y2="{sy0 - 5}"/>')
        parts.append(f'<text class="ec-lbl" x="{x1 + 22}" y="{sy0 + 18}">{escape(s_title)}</text>')
        parts.append(f'<text class="ec-note" x="{x1 + 22}" y="{sy0 + 34}">{escape(s_note)}</text>')
        bge_label = f"BGE v2+RRF" + (f" (±{sp['bge_v2_rrf_std']:.1f})" if "bge_v2_rrf_std" in sp else "")
        parts.append(f'<text class="ec-muted" x="{x1 + 22}" y="{sy0 + 49}">{escape(bge_label)}</text>')
        bars = [
            ("stone", sp["bm25"]),
            ("shuffle", sp["bge_frozen"]),
            ("slate", sp["bge_v2_rrf"]),
            ("ochre", sp["eg2_frozen"]),
            ("sage", fifth_val),
        ]
        for b_idx, (tone, val) in enumerate(bars):
            by = sy0 + 4 + b_idx * 12
            bw = bar_w_max * min(1.0, val / 85.0)
            parts.append(f'<rect class="ec-{tone}" x="{bar_x}" y="{by}" width="{bw:.1f}" height="8.5" rx="2"/>')
            val_style = f' style="fill:{_C["sage"]}"' if tone == "sage" else ""
            parts.append(f'<text class="ec-val" x="{bar_x + bw + 6:.1f}" y="{by + 7.5}"{val_style}>{val:.1f}%</text>')
    parts.append(f'<text class="ec-muted" x="{bar_x}" y="{y1 + 331}">0%</text>')
    parts.append(f'<text class="ec-muted" x="{bar_x + bar_w_max * (50 / 85):.1f}" y="{y1 + 331}" text-anchor="middle">50%</text>')
    parts.append(f'<text class="ec-muted" x="{bar_x + bar_w_max * (75 / 85):.1f}" y="{y1 + 331}" text-anchor="middle">75% Top-5</text>')
    parts.append(f'<text class="ec-foot" x="{x1 + 22}" y="{y1 + ch - 13}">{escape(copy["p1_foot"])}</text>')

    # ---- Panel B: Training Dynamics Audit (v1 Buggy MLP vs v2 Fixed Adapter) ----
    x2 = 570
    _card(x2, y1, cw, ch, copy["p2_k"], copy["p2_t"], copy["p2_sub"])
    gx, gy, gw, gh = x2 + 48, y1 + 106, 444.0, 200.0
    for pct in (52, 55, 58, 61, 64):
        py = gy + gh * (1.0 - (pct - 52.0) / 13.0)
        parts.append(f'<line class="ec-grid" x1="{gx}" y1="{py:.1f}" x2="{gx + gw}" y2="{py:.1f}"/>')
        parts.append(f'<text class="ec-muted" x="{gx - 8}" y="{py + 3:.1f}" text-anchor="end">{pct}%</text>')
    parts.append(f'<line class="ec-axis" x1="{gx}" y1="{gy + gh}" x2="{gx + gw}" y2="{gy + gh}"/>')

    v1_pts = []
    v2_pts = []
    for row in v1_hist:
        ep = row["epoch"]
        px = gx + gw * ((ep - 1) / 15.0)
        py = gy + gh * (1.0 - (row["val_top5"] - 52.0) / 13.0)
        v1_pts.append((ep, px, py, row["val_top5"]))
    for row in v2_hist:
        ep = row["epoch"]
        px = gx + gw * ((ep - 1) / 15.0)
        py = gy + gh * (1.0 - (row["val_top5"] - 52.0) / 13.0)
        v2_pts.append((ep, px, py, row["val_top5"]))
        if ep in (1, 2, 4, 7, 10, 13, 16):
            parts.append(f'<text class="ec-muted" x="{px:.1f}" y="{gy + gh + 15}" text-anchor="middle">E{ep}</text>')

    v1_d = " ".join(("M" if i == 0 else "L") + f" {px:.1f} {py:.1f}" for i, (_, px, py, _) in enumerate(v1_pts))
    v2_d = " ".join(("M" if i == 0 else "L") + f" {px:.1f} {py:.1f}" for i, (_, px, py, _) in enumerate(v2_pts))
    e7_x = gx + gw * (6.0 / 15.0)
    parts.append(f'<line x1="{e7_x:.1f}" y1="{gy}" x2="{e7_x:.1f}" y2="{gy + gh}" stroke="{_C["sage"]}" stroke-width="1.2" stroke-dasharray="4 3"/>')
    parts.append(f'<path d="{v1_d}" fill="none" stroke="{_C["clay"]}" stroke-width="2.0" stroke-dasharray="5 3"/>')
    parts.append(f'<path d="{v2_d}" fill="none" stroke="{_C["slate"]}" stroke-width="2.6"/>')
    for ep, px, py, _ in v1_pts:
        r = "3.8" if ep in (2, 16) else "2.2"
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r}" fill="{_C["clay"]}"/>')
    for ep, px, py, _ in v2_pts:
        fill = _C["sage"] if ep == 7 else _C["slate"]
        r = "4.2" if ep == 7 else "2.8"
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r}" fill="{fill}"/>')

    parts.append(f'<line x1="{x2 + 24}" y1="{y1 + 88}" x2="{x2 + 44}" y2="{y1 + 88}" stroke="{_C["clay"]}" stroke-width="2.0" stroke-dasharray="4 2"/>')
    parts.append(f'<text class="ec-muted" x="{x2 + 49}" y="{y1 + 91}">{escape(copy["p2_leg1"])}</text>')
    leg2_x = x2 + 49 + _text_width(copy["p2_leg1"], 9.2) + 18
    parts.append(f'<line x1="{leg2_x:.1f}" y1="{y1 + 88}" x2="{leg2_x + 20:.1f}" y2="{y1 + 88}" stroke="{_C["slate"]}" stroke-width="2.6"/>')
    parts.append(f'<text class="ec-muted" x="{leg2_x + 25:.1f}" y="{y1 + 91}">{escape(copy["p2_leg2"])}</text>')

    parts.append(f'<rect x="{gx + 190:.1f}" y="{gy + 6}" width="246" height="20" rx="10" fill="{_C["clay_tint"]}" stroke="{_C["clay"]}" stroke-width="0.8"/>')
    parts.append(f'<text class="ec-val" x="{gx + 313:.1f}" y="{gy + 19}" text-anchor="middle" style="fill:{_C["clay"]}">{escape(copy["p2_badge_v1"])}</text>')
    parts.append(f'<rect x="{gx + 190:.1f}" y="{gy + gh - 34:.1f}" width="246" height="20" rx="10" fill="{_C["sage_tint"]}" stroke="{_C["sage"]}" stroke-width="0.8"/>')
    parts.append(f'<text class="ec-val" x="{gx + 313:.1f}" y="{gy + gh - 21:.1f}" text-anchor="middle" style="fill:{_C["sage"]}">{escape(copy["p2_badge_v2"])}</text>')
    parts.append(f'<text class="ec-foot" x="{x2 + 22}" y="{y1 + ch - 13}">{escape(copy["p2_foot"])}</text>')

    # ---- Panel C: Lexical Ambiguity Spectrum ----
    y3 = 404
    _card(x1, y3, cw, ch, copy["p3_k"], copy["p3_t"], copy["p3_sub"])
    amb_rows = [(r, True) for r in amb["ambiguous"]] + [(r, False) for r in amb["grounded"]]
    lx_c = x1 + 174
    cw_max = 224.0
    for idx, (r, is_amb) in enumerate(amb_rows):
        offset = 10 if idx >= len(amb["ambiguous"]) else 0
        ry = y3 + 98 + idx * 22 + offset
        if idx == len(amb["ambiguous"]):
            parts.append(f'<line class="ec-axis" x1="{x1 + 22}" y1="{ry - 6}" x2="{x1 + cw - 22}" y2="{ry - 6}" stroke-dasharray="3 3"/>')
        lbl = f'{r["term"]} ({r["en"]})' if is_en else r["term"]
        bw = cw_max * float(r["entropy"])
        cls = "ec-clay" if is_amb else "ec-sage"
        parts.append(f'<text class="ec-lbl" x="{x1 + 22}" y="{ry + 10}">{escape(lbl)}</text>')
        parts.append(f'<rect class="{cls}" x="{lx_c}" y="{ry + 1}" width="{bw:.1f}" height="12" rx="3"/>')
        spec_unit = " items" if is_en else "종"
        parts.append(f'<text class="ec-val" x="{lx_c + bw + 7:.1f}" y="{ry + 10}">H {r["entropy"]:.3f} · {r["specimens"]}{spec_unit}</text>')
    parts.append(f'<rect class="ec-clay" x="{lx_c}" y="{y3 + 79}" width="10" height="8" rx="2"/>')
    parts.append(f'<text class="ec-muted" x="{lx_c + 15}" y="{y3 + 87}">{escape(copy["p3_leg1"])}</text>')
    parts.append(f'<rect class="ec-sage" x="{lx_c + 114}" y="{y3 + 79}" width="10" height="8" rx="2"/>')
    parts.append(f'<text class="ec-muted" x="{lx_c + 129}" y="{y3 + 87}">{escape(copy["p3_leg2"])}</text>')
    parts.append(f'<text class="ec-foot" x="{x1 + 22}" y="{y3 + ch - 13}">{escape(copy["p3_foot"])}</text>')

    # ---- Panel D: QBC Committee Simulation ----
    _card(x2, y3, cw, ch, copy["p4_k"], copy["p4_t"], copy["p4_sub"], warn=True)
    sx, sy, sw, sh = x2 + 52, y3 + 106, 434.0, 200.0
    for tv in (0.75, 0.80, 0.85, 0.90, 0.95, 1.00):
        py = sy + sh * (1.0 - (tv - 0.72) / 0.29)
        parts.append(f'<line class="ec-grid" x1="{sx}" y1="{py:.1f}" x2="{sx + sw}" y2="{py:.1f}"/>')
        parts.append(f'<text class="ec-muted" x="{sx - 8}" y="{py + 3:.1f}" text-anchor="end">{tv:.2f}</text>')
    parts.append(f'<line class="ec-axis" x1="{sx}" y1="{sy + sh}" x2="{sx + sw}" y2="{sy + sh}"/>')
    for ci, cnum in enumerate(sim["clicks"]):
        px = sx + sw * (ci / 4.0)
        parts.append(f'<text class="ec-muted" x="{px:.1f}" y="{sy + sh + 15}" text-anchor="middle">Click {cnum}</text>')

    series_d = [
        (sim["single_facet"]["values"], _C["ochre"], "2.0", "5 3", copy["p4_c3"], 18),
        (sim["random_pair"]["values"], _C["stone"], "2.0", "", copy["p4_c2"], -4),
        (sim["hypothesis_committee"]["values"], _C["slate"], "2.8", "", copy["p4_c1"], -8),
    ]
    for vals, color, sw_px, dash, leg_lbl, y_adj in series_d:
        pts = [(sx + sw * (i / 4.0), sy + sh * (1.0 - (v - 0.72) / 0.29), v) for i, v in enumerate(vals)]
        d_str = " ".join(("M" if i == 0 else "L") + f" {px:.1f} {py:.1f}" for i, (px, py, _) in enumerate(pts))
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<path d="{d_str}" fill="none" stroke="{color}" stroke-width="{sw_px}"{dash_attr}/>')
        for px, py, _ in pts:
            parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.4" fill="{color}"/>')
        last_x, last_y, last_v = pts[-1]
        parts.append(f'<text class="ec-val" x="{last_x - 42:.1f}" y="{last_y + y_adj:.1f}" style="fill:{color}">{last_v:.4f}</text>')

    lx_d = x2 + 22.0
    for color, dash, leg_lbl in (
        (_C["slate"], "", copy["p4_c1"]),
        (_C["stone"], "", copy["p4_c2"]),
        (_C["ochre"], "4 2", copy["p4_c3"]),
    ):
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<line x1="{lx_d:.1f}" y1="{y3 + 87}" x2="{lx_d + 16:.1f}" y2="{y3 + 87}" stroke="{color}" stroke-width="2.4"{dash_attr}/>')
        parts.append(f'<text class="ec-muted" x="{lx_d + 21:.1f}" y="{y3 + 90}">{escape(leg_lbl)}</text>')
        lx_d += 24 + _text_width(leg_lbl, 9.2) + 18

    parts.append(f'<text class="ec-foot" x="{x2 + 22}" y="{y3 + ch - 13}">{escape(copy["p4_foot"])}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def render_multimodal_deepdive_svg(
    stats: Mapping[str, Any] = DEFAULT_REPORT_STATS, *, lang: str = "ko"
) -> str:
    """Render a 4-panel SVG covering 2025 Pure Vision, Cross-Modal MRL, and Real Transformer Backbone LoRA."""
    _validate_lang(lang)
    width = 1120
    height = 768
    sans, mono = _FONT_SANS, _FONT_MONO
    mrl = stats.get("mrl_adapter", DEFAULT_REPORT_STATS["mrl_adapter"])
    vis = mrl.get("vision_audit_182", DEFAULT_REPORT_STATS["mrl_adapter"]["vision_audit_182"])
    lora = mrl.get("backbone_lora", DEFAULT_REPORT_STATS["mrl_adapter"]["backbone_lora"])
    xm_zero = vis["cross_modal_182_zero_shot"]
    xm_lora = vis["cross_modal_lora_36"]

    is_en = lang == "en"
    aria = (
        "Multimodal CMF Pure Vision Purity, Cross-Modal Zero-Shot Retrieval, and Transformer Backbone LoRA Results"
        if is_en
        else "Multimodal CMF 순수 시각 k-NN · 영샷 크로스모달 · 실제 백본 LoRA 파인튜닝 결과"
    )
    copy = {
        "p1_k": "01 · PURE VISION K-NN PURITY (182 CLUSTERS)",
        "p1_t": "Photo-Only Physical Classification (Zero Text)" if is_en else "텍스트 0% 순수 이미지 k-NN 분류 정확도 (182 실물 클러스터)",
        "p1_sub": "EG2 Vision (768d) lifts Finish Feel +20.3pp and Macro +10.95pp over 64d visual features" if is_en else "동결 EG2 Vision(768d)이 64d 통계 특성 대비 외관느낌 +20.3%p · 평균 +11.0%p 향상",
        "p1_leg1": "64d Visual Features (57.1%)" if is_en else "64d 수작업 시각특성 (57.1%)",
        "p1_leg2": "EG2 Vision 768d (68.0%)" if is_en else "EG2 Vision 768d (68.0%)",
        "p1_foot": "Twin recovery across 8 physical duplicate pairs: 87.5% (14/16) on pure photos." if is_en else "8쌍 동일 실물 복제 탐지율 87.5% (14/16) · 256d 압축(182 KB)도 66.6% 유지",
        "p2_k": "02 · ZERO-SHOT CROSS-MODAL (TEXT → PHOTO)",
        "p2_t": "Korean Affective Text to Pure Photo (182 Clusters)" if is_en else "한국어 감성 문장 → 순수 사진 영샷(Zero-Shot) 검색 (182종)",
        "p2_sub": "EG2 768d achieves 83× random Recall@1 (Med Rank 2.0 vs 91.5 random)" if is_en else "EG2 768d가 무작위 대비 R@1 83배(45.6%) 달성 · 중앙 순위 2.0위 (무작위 91.5위)",
        "p2_leg1": "Recall@1",
        "p2_leg2": "Recall@5",
        "p2_badge": "83× Random · Med Rank 2.0" if is_en else "무작위 83배 · 중앙순위 2.0위",
        "p2_foot": "Matryoshka 256d (182 KB) holds 41.8% R@1 / 70.3% R@5 without task tuning." if is_en else "별도 학습 없이도 Matryoshka 256d(182 KB)에서 R@1 41.8% / R@5 70.3% 유지",
        "p3_k": "03 · CROSS-MODAL BACKBONE LORA (2025 110/36/36)",
        "p3_t": "Unseen 36-Cluster Text↔Photo Fine-Tuning" if is_en else "완전 미지 36종 사진↔감성 트랜스포머 백본 LoRA 파인튜닝",
        "p3_sub": f"Last-4 text & Last-2 vision layers · {xm_lora['params']:,} params ({xm_lora['pct']:.3f}%) · {xm_lora['wall_s']:.0f}s MPS" if is_en else f"상위 텍스트 4층+비전 2층 LoRA · {xm_lora['params']:,}개({xm_lora['pct']:.3f}%) · {xm_lora['wall_s']:.0f}초 MPS",
        "p3_leg1": "Frozen EG2 768d" if is_en else "학습 전 동결 EG2",
        "p3_leg2": "After Backbone LoRA" if is_en else "백본 LoRA 학습 후",
        "p3_badge": "MRR .672 → .845 (p=.0004)" if is_en else "MRR .672 → .845 (p=.0004)",
        "p3_foot": "512d MRL LoRA reaches R@1 77.8% / MRR 0.863; 256d reaches R@5 97.2% (Wilcoxon p=.009)." if is_en else "512d 압축 LoRA는 R@1 77.8% · MRR 0.863 달성, 256d도 R@5 97.2% (Wilcoxon p=.009)",
        "p4_k": "04 · TEXT BACKBONE LORA (UNSEEN GENERALIZATION)",
        "p4_t": "Upper-Layer Transformer LoRA Across Both Backbones" if is_en else "두 트랜스포머 백본(EG2 · BGE-M3) 실제 LoRA 미지 일반화",
        "p4_sub": "Last-8 encoder layers in float32 over bfloat16 · <0.14% params · 93–172s/run" if is_en else "상위 8개 인코더 층만 정밀 학습(0.07–0.14% 파라미터) · 실행당 93–172초 · NaN 0회",
        "p4_c1_t": "EG2 Text · Unseen Users (828q)",
        "p4_c1_sub": "370.7K params (0.14%) · 172s",
        "p4_c2_t": "BGE-M3 · Double Unseen (161q)",
        "p4_c2_sub": "393.2K params (0.07%) · 93s",
        "p4_foot": "Backbone LoRA improves EG2 Top-1 (39.2%, p=.0002) & BGE double-unseen Top-5 (75.1%, p=.0008)." if is_en else "정적 MLP가 못 올린 EG2 Top-1을 LoRA가 +4.7%p(39.2%, p=.0002), BGE 완전미지 Top-5를 75.1%로 개선",
    }

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{escape(aria)}">',
        f"<title>{escape(aria)}</title>",
        "<style>",
        f"  .md-bg {{ fill: {_C['canvas']}; }}",
        f"  .md-card {{ fill: {_C['card']}; stroke: {_C['line']}; stroke-width: 1; }}",
        f"  .md-subcard {{ fill: {_C['paper']}; stroke: {_C['line']}; stroke-width: 1; }}",
        f"  .md-grid {{ stroke: {_C['paper']}; stroke-width: 1; }}",
        f"  .md-axis {{ stroke: {_C['axis']}; stroke-width: 1; }}",
        f"  .md-k {{ font: 700 9.5px {mono}; letter-spacing: 0.08em; fill: {_C['slate']}; }}",
        f"  .md-k-sage {{ fill: {_C['sage']}; }}",
        f"  .md-h {{ font: 700 13.5px {sans}; fill: {_C['ink']}; letter-spacing: -0.02em; }}",
        f"  .md-sub {{ font: 500 10.2px {sans}; fill: {_C['stone']}; }}",
        f"  .md-lbl {{ font: 600 10.5px {sans}; fill: {_C['ink_2']}; }}",
        f"  .md-lbl-b {{ font: 700 10.5px {sans}; fill: {_C['sage']}; }}",
        f"  .md-val {{ font: 700 10px {mono}; fill: {_C['ink']}; font-variant-numeric: tabular-nums; }}",
        f"  .md-val-sage {{ font: 700 10px {mono}; fill: {_C['sage']}; font-variant-numeric: tabular-nums; }}",
        f"  .md-muted {{ font: 500 9.2px {mono}; fill: {_C['stone']}; }}",
        f"  .md-foot {{ font: 500 9.8px {sans}; fill: {_C['stone']}; }}",
        f"  .md-stone {{ fill: {_C['stone']}; }}",
        f"  .md-shuffle {{ fill: {_C['shuffle']}; }}",
        f"  .md-slate {{ fill: {_C['slate']}; }}",
        f"  .md-ochre {{ fill: {_C['ochre']}; }}",
        f"  .md-sage {{ fill: {_C['sage']}; }}",
        f"  .md-sage-tint {{ fill: {_C['sage_tint']}; }}",
        f"  .md-slate-tint {{ fill: {_C['slate_tint']}; }}",
        "</style>",
        f'<rect class="md-bg" x="0" y="0" width="{width}" height="{height}" rx="14"/>',
    ]

    def _card(x: float, y: float, w: float, h: float, k: str, title: str, sub: str, sage: bool = False) -> None:
        parts.append(f'<rect class="md-card" x="{x}" y="{y}" width="{w}" height="{h}" rx="12"/>')
        k_cls = "md-k md-k-sage" if sage else "md-k"
        parts.append(f'<text class="{k_cls}" x="{x + 22}" y="{y + 25}">{escape(k)}</text>')
        parts.append(f'<text class="md-h" x="{x + 22}" y="{y + 45}">{escape(title)}</text>')
        parts.append(f'<text class="md-sub" x="{x + 22}" y="{y + 62}">{escape(sub)}</text>')
        parts.append(f'<line class="md-axis" x1="{x + 22}" y1="{y + 72}" x2="{x + w - 22}" y2="{y + 72}"/>')

    x1, y1, cw, ch = 24, 22, 526, 352
    x2, y3 = 570, 394

    # ---- Panel 01: Pure Vision 182 Clusters ----
    _card(x1, y1, cw, ch, copy["p1_k"], copy["p1_t"], copy["p1_sub"])
    parts.append(f'<rect class="md-shuffle" x="{x1 + 22}" y="{y1 + 81}" width="10" height="8" rx="2"/>')
    parts.append(f'<text class="md-muted" x="{x1 + 36}" y="{y1 + 88}">{escape(copy["p1_leg1"])}</text>')
    lx2 = x1 + 36 + _text_width(copy["p1_leg1"], 9.2) + 18
    parts.append(f'<rect class="md-sage" x="{lx2:.1f}" y="{y1 + 81}" width="10" height="8" rx="2"/>')
    parts.append(f'<text class="md-muted" x="{lx2 + 14:.1f}" y="{y1 + 88}">{escape(copy["p1_leg2"])}</text>')

    bx1, bw1 = x1 + 142, 232.0
    for pct in (25, 50, 75, 100):
        gx = bx1 + bw1 * (pct / 100.0)
        parts.append(f'<line class="md-grid" x1="{gx:.1f}" y1="{y1 + 100}" x2="{gx:.1f}" y2="{y1 + 306}"/>')
        parts.append(f'<text class="md-muted" x="{gx:.1f}" y="{y1 + 318}" text-anchor="middle">{pct}%</text>')
    for idx, f_row in enumerate(vis["facets"]):
        ry = y1 + 105 + idx * 41
        is_macro = idx == len(vis["facets"]) - 1
        if is_macro:
            parts.append(f'<line class="md-axis" x1="{x1 + 22}" y1="{ry - 6}" x2="{x1 + cw - 22}" y2="{ry - 6}"/>')
        lbl = f_row["en"] if is_en else f_row["ko"]
        w_base = bw1 * (f_row["vis64"] / 100.0)
        w_eg2 = bw1 * (f_row["eg2_768"] / 100.0)
        parts.append(f'<text class="{"md-lbl-b" if is_macro else "md-lbl"}" x="{x1 + 22}" y="{ry + 17}">{escape(lbl)}</text>')
        parts.append(f'<rect class="md-shuffle" x="{bx1}" y="{ry + 2}" width="{w_base:.1f}" height="9" rx="2"/>')
        parts.append(f'<rect class="md-sage" x="{bx1}" y="{ry + 14}" width="{w_eg2:.1f}" height="12" rx="2.5"/>')
        delta = f_row["eg2_768"] - f_row["vis64"]
        parts.append(
            f'<text class="md-val-sage" x="{bx1 + w_eg2 + 8:.1f}" y="{ry + 23}">'
            f'{f_row["vis64"]:.1f}% → {f_row["eg2_768"]:.1f}% ({delta:+.1f})</text>'
        )
    parts.append(f'<text class="ec-foot md-foot" x="{x1 + 22}" y="{y1 + ch - 13}">{escape(copy["p1_foot"])}</text>')

    # ---- Panel 02: Zero-Shot Cross-Modal ----
    _card(x2, y1, cw, ch, copy["p2_k"], copy["p2_t"], copy["p2_sub"])
    parts.append(f'<rect class="md-slate" x="{x2 + 22}" y="{y1 + 81}" width="10" height="8" rx="2"/>')
    parts.append(f'<text class="md-muted" x="{x2 + 36}" y="{y1 + 88}">{escape(copy["p2_leg1"])}</text>')
    parts.append(f'<rect class="md-slate-tint" x="{x2 + 104}" y="{y1 + 81}" width="10" height="8" rx="2"/>')
    parts.append(f'<text class="md-muted" x="{x2 + 118}" y="{y1 + 88}">{escape(copy["p2_leg2"])}</text>')
    parts.append(f'<rect x="{x2 + cw - 208}" y="{y1 + 76}" width="186" height="19" rx="9.5" fill="{_C["sage_tint"]}" stroke="{_C["sage"]}" stroke-width="0.7"/>')
    parts.append(f'<text class="md-val-sage" x="{x2 + cw - 115}" y="{y1 + 89}" text-anchor="middle">{escape(copy["p2_badge"])}</text>')

    bx2, bw2 = x2 + 132, 232.0
    for pct in (25, 50, 75, 100):
        gx = bx2 + bw2 * (pct / 100.0)
        parts.append(f'<line class="md-grid" x1="{gx:.1f}" y1="{y1 + 102}" x2="{gx:.1f}" y2="{y1 + 306}"/>')
        parts.append(f'<text class="md-muted" x="{gx:.1f}" y="{y1 + 318}" text-anchor="middle">{pct}%</text>')
    xm_rows = [
        ("Random" if is_en else "무작위 기준", xm_zero["random"], False),
        ("EG2 128d (91 KB)", xm_zero["128"], False),
        ("EG2 256d (182 KB)", xm_zero["256"], False),
        ("EG2 512d (364 KB)", xm_zero["512"], False),
        ("EG2 768d (546 KB)", xm_zero["768"], True),
    ]
    for idx, (label, row, is_win) in enumerate(xm_rows):
        ry = y1 + 108 + idx * 40
        w5 = max(4.0, bw2 * (row["r5"] / 100.0))
        w1 = max(2.5, bw2 * (row["r1"] / 100.0))
        parts.append(f'<text class="{"md-lbl-b" if is_win else "md-lbl"}" x="{x2 + 22}" y="{ry + 16}">{escape(label)}</text>')
        parts.append(f'<rect class="{"md-sage-tint" if is_win else "md-slate-tint"}" x="{bx2}" y="{ry + 2}" width="{w5:.1f}" height="20" rx="3"/>')
        parts.append(f'<rect class="{"md-sage" if is_win else "md-slate"}" x="{bx2}" y="{ry + 5}" width="{w1:.1f}" height="14" rx="2.5"/>')
        parts.append(
            f'<text class="{"md-val-sage" if is_win else "md-val"}" x="{bx2 + w5 + 7:.1f}" y="{ry + 16}">'
            f'{row["r1"]:.1f}% / {row["r5"]:.1f}% (R10 {row["r10"]:.1f}%)</text>'
        )
    parts.append(f'<text class="md-foot" x="{x2 + 22}" y="{y1 + ch - 13}">{escape(copy["p2_foot"])}</text>')

    # ---- Panel 03: Cross-Modal Backbone LoRA (36 Unseen Clusters) ----
    _card(x1, y3, cw, ch, copy["p3_k"], copy["p3_t"], copy["p3_sub"], sage=True)
    parts.append(f'<rect class="md-shuffle" x="{x1 + 22}" y="{y3 + 81}" width="10" height="8" rx="2"/>')
    parts.append(f'<text class="md-muted" x="{x1 + 36}" y="{y3 + 88}">{escape(copy["p3_leg1"])}</text>')
    lx3 = x1 + 36 + _text_width(copy["p3_leg1"], 9.2) + 18
    parts.append(f'<rect class="md-sage" x="{lx3:.1f}" y="{y3 + 81}" width="10" height="8" rx="2"/>')
    parts.append(f'<text class="md-muted" x="{lx3 + 14:.1f}" y="{y3 + 88}">{escape(copy["p3_leg2"])}</text>')
    parts.append(f'<rect x="{x1 + cw - 208}" y="{y3 + 76}" width="186" height="19" rx="9.5" fill="{_C["sage_tint"]}" stroke="{_C["sage"]}" stroke-width="0.7"/>')
    parts.append(f'<text class="md-val-sage" x="{x1 + cw - 115}" y="{y3 + 89}" text-anchor="middle">{escape(copy["p3_badge"])}</text>')

    bx3, bw3 = x1 + 114, 240.0
    for pct in (25, 50, 75, 100):
        gx = bx3 + bw3 * (pct / 100.0)
        parts.append(f'<line class="md-grid" x1="{gx:.1f}" y1="{y3 + 104}" x2="{gx:.1f}" y2="{y3 + 302}"/>')
        parts.append(f'<text class="md-muted" x="{gx:.1f}" y="{y3 + 314}" text-anchor="middle">{pct}%</text>')

    b7 = xm_lora["before_768"]
    a7 = xm_lora["after_768"]
    xm_lora_rows = [
        ("Recall@1", b7["r1"], a7["r1"], False),
        ("Recall@5", b7["r5"], a7["r5"], False),
        ("Recall@10", b7["r10"], a7["r10"], False),
        ("MRR (×100)", b7["mrr"] * 100.0, a7["mrr"] * 100.0, True),
    ]
    for idx, (label, bv, av, is_mrr) in enumerate(xm_lora_rows):
        ry = y3 + 110 + idx * 48
        wb = bw3 * (bv / 100.0)
        wa = bw3 * (av / 100.0)
        parts.append(f'<text class="md-lbl" x="{x1 + 22}" y="{ry + 18}">{escape(label)}</text>')
        parts.append(f'<rect class="md-shuffle" x="{bx3}" y="{ry + 2}" width="{wb:.1f}" height="11" rx="2"/>')
        parts.append(f'<rect class="md-sage" x="{bx3}" y="{ry + 15}" width="{wa:.1f}" height="14" rx="2.5"/>')
        if is_mrr:
            val_txt = f"{b7['mrr']:.3f} → {a7['mrr']:.3f} (+{a7['mrr'] - b7['mrr']:.3f})"
        else:
            val_txt = f"{bv:.1f}% → {av:.1f}% ({av - bv:+.1f}%p)"
        parts.append(f'<text class="md-val-sage" x="{bx3 + wa + 8:.1f}" y="{ry + 25}">{escape(val_txt)}</text>')
    parts.append(f'<text class="md-foot" x="{x1 + 22}" y="{y3 + ch - 13}">{escape(copy["p3_foot"])}</text>')

    # ---- Panel 04: Text Backbone LoRA Cards ----
    _card(x2, y3, cw, ch, copy["p4_k"], copy["p4_t"], copy["p4_sub"], sage=True)
    eg_l = lora["eg2_unseen_participant"]
    bg_l = lora["bge_double_unseen"]
    sub_cards = [
        (
            x2 + 22,
            copy["p4_c1_t"],
            copy["p4_c1_sub"],
            [
                ("Top-1", f"{eg_l['frozen_top1']:.1f}% → {eg_l['lora_top1']:.1f}%", "+4.7%p (p=.0002)", eg_l["lora_top1"]),
                ("Top-5 (256d)", f"{eg_l['frozen_top5']:.1f}% → 73.4%", "+1.0%p (3× smaller)", 73.44),
                ("Top-10", f"86.1% → {eg_l['lora_top10']:.1f}%", "+1.3%p", eg_l["lora_top10"]),
                ("nDCG@10", f"{eg_l['frozen_ndcg10']:.3f} → {eg_l['lora_ndcg10']:.3f}", "+.031 (p=.0002)", eg_l["lora_ndcg10"] * 100.0),
            ],
        ),
        (
            x2 + 271,
            copy["p4_c2_t"],
            copy["p4_c2_sub"],
            [
                ("Top-1", f"{bg_l['frozen_top1']:.1f}% → {bg_l['lora_top1']:.1f}%", "+4.9%p (p=.007 RRF)", bg_l["lora_top1"]),
                ("Top-5", f"{bg_l['frozen_top5']:.1f}% → {bg_l['lora_top5']:.1f}%", "+8.6%p (p=.0008)", bg_l["lora_top5"]),
                ("BM25+LoRA", f"nDCG → {bg_l['lora_rrf_ndcg10']:.3f}", "Top-10 89.0% (p=.0008)", bg_l["lora_rrf_top10"]),
                ("nDCG@10", f"{bg_l['frozen_ndcg10']:.3f} → 0.607", "+.045 (p=.0002)", 60.65),
            ],
        ),
    ]
    for sx_c, sc_title, sc_sub, rows_c in sub_cards:
        parts.append(f'<rect class="md-subcard" x="{sx_c}" y="{y3 + 84}" width="233" height="236" rx="8"/>')
        parts.append(f'<text class="md-lbl" x="{sx_c + 12}" y="{y3 + 104}">{escape(sc_title)}</text>')
        parts.append(f'<text class="md-muted" x="{sx_c + 12}" y="{y3 + 118}">{escape(sc_sub)}</text>')
        parts.append(f'<line class="md-axis" x1="{sx_c + 12}" y1="{y3 + 125}" x2="{sx_c + 221}" y2="{y3 + 125}"/>')
        for r_i, (m_name, m_val, m_note, m_pct) in enumerate(rows_c):
            ry_c = y3 + 140 + r_i * 44
            parts.append(f'<text class="md-muted" x="{sx_c + 12}" y="{ry_c + 10}">{escape(m_name)}</text>')
            parts.append(f'<text class="md-val" x="{sx_c + 221}" y="{ry_c + 10}" text-anchor="end">{escape(m_val)}</text>')
            parts.append(f'<rect x="{sx_c + 12}" y="{ry_c + 16}" width="209" height="6" rx="3" fill="{_C["card"]}" stroke="{_C["line"]}" stroke-width="0.6"/>')
            parts.append(f'<rect class="md-sage" x="{sx_c + 12}" y="{ry_c + 16}" width="{209 * min(1.0, m_pct / 100.0):.1f}" height="6" rx="3"/>')
            parts.append(f'<text class="md-val-sage" x="{sx_c + 12}" y="{ry_c + 34}" style="font-size:8.8px">{escape(m_note)}</text>')

    parts.append(f'<text class="md-foot" x="{x2 + 22}" y="{y3 + ch - 13}">{escape(copy["p4_foot"])}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def write_visual_html_report(
    path: Path, stats: Mapping[str, Any] = DEFAULT_REPORT_STATS
) -> Path:
    """Write a self-contained offline visual report outside the repository checkout."""
    expanded = path.expanduser()
    if expanded.is_symlink():
        raise ValueError("Report output path cannot be a symbolic link.")
    destination = expanded.resolve()
    repository = Path(__file__).resolve().parents[1]
    if destination.is_relative_to(repository):
        raise ValueError("Visual HTML report must be saved outside this repository.")
    destination.parent.mkdir(parents=True, exist_ok=True)

    pipeline_svg = render_pipeline_flow_svg(lang="ko")
    charts_svg = render_benchmark_charts_svg(stats, lang="ko")
    exp_charts_svg = render_experiments_charts_svg(stats, lang="ko")
    multimodal_svg = render_multimodal_deepdive_svg(stats, lang="ko")
    arch_svg = render_architecture_svg(lang="ko")
    from cmf.paper_figures import render_extra_dashboards_bundle, render_paper_figures_bundle

    extra_svgs = render_extra_dashboards_bundle(stats, lang="ko")
    paper_svgs = render_paper_figures_bundle(stats, lang="ko")
    scorecard_svg = extra_svgs["before-after-scorecard"]
    rag_flow_svg = extra_svgs["rag-rerank-flow"]
    finetune_map_svg = extra_svgs["finetune-ollama-map"]
    insights_svg = extra_svgs["research-insights-atlas"]
    paper_gallery_html = "\n".join(
        f'<figure class="paper-fig svg-wrap">{svg_txt}</figure>'
        for svg_txt in paper_svgs.values()
    )
    prior = stats["prior_confirmed"]
    m0 = stats["m0_bm25"]
    dense = stats.get("dense_lopo", DEFAULT_REPORT_STATS["dense_lopo"])
    mrl = stats.get("mrl_adapter", DEFAULT_REPORT_STATS["mrl_adapter"])
    splits = mrl["three_splits"]
    vis = mrl["vision_audit_182"]
    lora = mrl["backbone_lora"]
    eg2 = dense.get("eg2_dense_768", {"dim": 768, "top1": 33.96, "top5": 68.76, "top10": 82.90, "mrr": 0.4974, "ndcg10": 0.5688})
    cat = stats["catalog_2025"]
    neg = stats["negation_audit"]
    eg2_gain = eg2["top5"] - m0["set_macro_raw"]["top5"]
    isolated = cat["total"] - cat["input_verified"]

    html_doc = f"""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src data:;">
<title>Multimodal CMF · 종합 검증 &amp; 시스템 시각화 보고서</title>
<style>
  :root {{
    --canvas: {_C['canvas']}; --card: {_C['card']}; --paper: {_C['paper']}; --paper-deep: {_C['paper_deep']};
    --line: {_C['line']}; --ink: {_C['ink']}; --ink-2: {_C['ink_2']}; --stone: {_C['stone']}; --stone-2: {_C['stone_2']};
    --slate: {_C['slate']}; --slate-tint: {_C['slate_tint']}; --sage: {_C['sage']}; --sage-tint: {_C['sage_tint']};
    --clay: {_C['clay']}; --clay-tint: {_C['clay_tint']}; --ochre: {_C['ochre']}; --ochre-tint: {_C['ochre_tint']};
    --font-sans: {_FONT_SANS};
    --font-mono: {_FONT_MONO};
    --shadow-lift: 0 1px 0 rgba(21, 23, 26, 0.04), 0 10px 24px -14px rgba(21, 23, 26, 0.28);
  }}
  *, *::before, *::after {{ box-sizing: border-box; }}
  html {{ -webkit-text-size-adjust: 100%; text-size-adjust: 100%; }}
  body {{ margin: 0; background: var(--canvas); color: var(--ink); font-family: var(--font-sans); font-size: 15px; line-height: 1.6;
    font-feature-settings: "tnum" 1, "ss01" 1; -webkit-font-smoothing: antialiased; letter-spacing: -0.005em; }}
  main {{ max-width: 1180px; margin: 0 auto; padding: 3.25rem 1.75rem 4.5rem; }}
  h1, h2, h3, p, figure {{ margin: 0; }}
  .masthead {{ padding-bottom: 1.9rem; margin-bottom: 1.9rem; border-bottom: 1px solid var(--line); }}
  .eyebrow {{ display: flex; flex-wrap: wrap; gap: .65rem; align-items: center; font: 600 .6875rem/1 var(--font-mono); letter-spacing: .16em; text-transform: uppercase; color: var(--stone); }}
  .eyebrow b {{ color: var(--slate); font-weight: 700; }}
  .eyebrow .sep {{ width: 22px; height: 1px; background: var(--stone-2); }}
  h1 {{ margin: 1rem 0 .85rem; font-size: clamp(1.6rem, 2.8vw, 2.2rem); line-height: 1.18; font-weight: 760; letter-spacing: -0.025em; max-width: 30ch; }}
  .lede {{ max-width: 78ch; color: var(--ink-2); font-size: .975rem; }}
  .chips {{ display: flex; flex-wrap: wrap; gap: .5rem; margin-top: 1.2rem; }}
  .chip {{ font: 600 .6875rem/1 var(--font-mono); letter-spacing: .06em; padding: .45rem .7rem; border: 1px solid var(--line); border-radius: 999px; background: var(--card); color: var(--stone); }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 1px; background: var(--line); border: 1px solid var(--line); border-radius: 10px; overflow: hidden; margin: 0 0 2.4rem; box-shadow: var(--shadow-lift); }}
  .kpi {{ position: relative; background: var(--card); padding: 1.25rem 1.3rem 1.3rem; }}
  .kpi::before {{ content: ""; position: absolute; left: 1.3rem; top: 0; width: 28px; height: 3px; background: var(--tone); }}
  .kpi .idx {{ font: 700 .6875rem/1 var(--font-mono); letter-spacing: .1em; color: var(--tone); }}
  .kpi .lbl {{ display: block; margin-top: .55rem; font-size: .78rem; font-weight: 600; color: var(--stone); }}
  .kpi .val {{ display: block; margin: .4rem 0 .3rem; font-size: 1.5rem; line-height: 1.15; font-weight: 760; letter-spacing: -0.025em; color: var(--ink); font-variant-numeric: tabular-nums; }}
  .kpi .val small {{ font-size: .62em; font-weight: 650; color: var(--stone); letter-spacing: 0; }}
  .kpi .sub {{ display: block; font-size: .78rem; color: var(--stone); }}
  .tone-sage {{ --tone: var(--sage); }} .tone-slate {{ --tone: var(--slate); }} .tone-clay {{ --tone: var(--clay); }} .tone-ochre {{ --tone: var(--ochre); }}
  section.panel {{ background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 1.5rem 1.6rem 1.6rem; margin-bottom: 1.4rem; box-shadow: var(--shadow-lift); }}
  .panel-head {{ display: grid; grid-template-columns: auto 1fr; gap: .9rem; align-items: baseline; padding-bottom: .95rem; margin-bottom: 1.1rem; border-bottom: 1px solid var(--line); }}
  .panel-head .num {{ font: 700 .75rem/1 var(--font-mono); color: var(--slate); letter-spacing: .06em; }}
  h2 {{ font-size: 1.0625rem; font-weight: 720; letter-spacing: -0.012em; }}
  h3 {{ font-size: .95rem; font-weight: 700; margin: 1.4rem 0 .5rem; color: var(--ink); }}
  .caption {{ margin-top: .2rem; font-size: .8125rem; color: var(--stone); }}
  .svg-wrap {{ overflow-x: auto; }}
  .svg-wrap svg {{ width: 100%; min-width: 720px; height: auto; display: block; }}
  .paper-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 1rem; margin-top: 1rem; }}
  .paper-fig svg {{ width: 100%; min-width: 0; height: auto; display: block; }}
  table {{ width: 100%; border-collapse: collapse; font-size: .865rem; }}
  th, td {{ text-align: left; vertical-align: top; padding: .72rem .82rem; border-bottom: 1px solid var(--line); font-variant-numeric: tabular-nums; }}
  th {{ font: 600 .6875rem/1.2 var(--font-mono); letter-spacing: .1em; text-transform: uppercase; color: var(--stone); background: var(--paper); }}
  tbody tr:last-child td {{ border-bottom: 0; }}
  td strong {{ font-weight: 700; color: var(--ink); }}
  .table-wrap {{ overflow-x: auto; border: 1px solid var(--line); border-radius: 8px; margin-top: .9rem; }}
  .pill {{ display: inline-block; margin-top: .4rem; padding: .2rem .55rem; border-radius: 999px; font: 700 .6875rem/1.2 var(--font-mono); letter-spacing: .04em; }}
  .pill.sage {{ background: var(--sage-tint); color: var(--sage); }}
  .pill.clay {{ background: var(--clay-tint); color: var(--clay); }}
  .pill.slate {{ background: var(--slate-tint); color: var(--slate); }}
  .pill.ochre {{ background: var(--ochre-tint); color: var(--ochre); }}
  code {{ font-family: var(--font-mono); background: var(--paper); padding: .08rem .35rem; border-radius: 3px; font-size: .84em; color: var(--ink-2); }}
  footer {{ margin-top: 2.2rem; padding-top: 1.2rem; border-top: 1px solid var(--line); font: 500 .6875rem/1.6 var(--font-mono); letter-spacing: .06em; color: var(--stone-2); }}
</style>
</head>
<body>
<main>
  <header class="masthead">
    <div class="eyebrow"><b>CMF</b><span class="sep"></span><span>Verification &amp; System Report</span><span class="sep"></span><span>Offline · Private</span></div>
    <h1>Multimodal CMF 파이프라인 · 백본 LoRA · 멀티모달 검증 보고서</h1>
    <p class="lede">확정 선행 근거(<code>final/INDEX.md</code>), M0 BM25 → 동결 <code>BGE-M3</code> / <code>EmbeddingGemma 2</code> LOPO 실측, 3분할 5시드 부트스트랩 및 실제 트랜스포머 백본 LoRA, 2025 신규 {cat['total']}종({cat['clusters']} 물리 클러스터) 순수 비전/크로스모달 검증, Track A·B 로컬 스튜디오 고도화 결과를 한눈에 정리했습니다.</p>
    <div class="chips">
      <span class="chip">PRIOR · final/INDEX.md</span>
      <span class="chip">LOPO · EG2 768d 68.76%</span>
      <span class="chip">BACKBONE LoRA · 75.1% / 75.0%</span>
      <span class="chip">CATALOG · 190 → 182 CLUSTERS</span>
      <span class="chip">CSP · default-src 'none'</span>
    </div>
  </header>

  <div class="kpi-grid">
    <div class="kpi tone-sage">
      <span class="idx">01</span>
      <span class="lbl">확정 선행 시편 신호 (36개 세트)</span>
      <span class="val">{prior['top5']:.1f}% <small>Top-5</small></span>
      <span class="sub">Top-1 {prior['top1']:.1f}% · AUC {prior['auc']:.1f}% (셔플 {prior['shuffle_top1']:.1f}%)</span>
    </div>
    <div class="kpi tone-slate">
      <span class="idx">02</span>
      <span class="lbl">동결 LOPO (112명 · 4,032질의)</span>
      <span class="val">{eg2['top5']:.2f}% <small>EG2 768d</small></span>
      <span class="sub">BM25 대비 {eg2_gain:+.2f}%p · BGE-M3 RRF {dense['bge_m3_rrf']['top5']:.2f}%</span>
    </div>
    <div class="kpi tone-ochre">
      <span class="idx">03</span>
      <span class="lbl">텍스트 백본 LoRA (완전 미지 161q)</span>
      <span class="val">{lora['bge_double_unseen']['lora_top5']:.2f}% <small>Top-5</small></span>
      <span class="sub">BGE-M3 66.57% → 75.14% (p=.0008) · EG2 Top-1 39.22%</span>
    </div>
    <div class="kpi tone-sage">
      <span class="idx">04</span>
      <span class="lbl">2025 크로스모달 LoRA (미지 36종)</span>
      <span class="val">{vis['cross_modal_lora_36']['after_768']['r1']:.2f}% <small>R@1</small></span>
      <span class="sub">55.56% → 75.00% · R@10 100.0% · MRR .845 (p=.0004)</span>
    </div>
    <div class="kpi tone-clay">
      <span class="idx">05</span>
      <span class="lbl">카탈로그 정제 &amp; 부정어 감사</span>
      <span class="val">{cat['clusters']}<small>실물</small> · {neg['after_cold_in_top5']}/5</span>
      <span class="sub">190→182 통합 · 부정어 오답 4/5→0/5 · 대비쌍 3/3</span>
    </div>
  </div>

  <section class="panel">
    <div class="panel-head"><span class="num">00</span><div><h2>개선 전후 핵심 스코어카드 &amp; 6대 실측 인사이트</h2><p class="caption">핵심 정량 변화(Before → After)와 데이터 발견 → 시스템 설계 매핑</p></div></div>
    <figure class="svg-wrap">{scorecard_svg}</figure>
    <div style="margin-top:1.4rem"></div>
    <figure class="svg-wrap">{insights_svg}</figure>
  </section>

  <section class="panel">
    <div class="panel-head"><span class="num">01</span><div><h2>전체 파이프라인 &amp; 임베딩·3단 리랭킹·멀티모달 RAG 작동 구조</h2><p class="caption">감성 브리프 입력 → 파인튜닝 임베딩(Recall) → 3단 리랭킹(Rerank) → 인용 잠금 RAG(Ground) · Track A/B 스튜디오</p></div></div>
    <figure class="svg-wrap">{pipeline_svg}</figure>
    <div style="margin-top:1.4rem"></div>
    <figure class="svg-wrap">{rag_flow_svg}</figure>
  </section>

  <section class="panel">
    <div class="panel-head"><span class="num">02</span><div><h2>정량 베이스라인 · 3분할 5시드 및 학습 동역학 · 어휘 감사 · QBC</h2><p class="caption">선행 확정 신호 · 112명 4,032질의 LOPO · 3종 미지 분할 일반화 · v1 vs v2 학습 동역학</p></div></div>
    <figure class="svg-wrap">{charts_svg}</figure>
    <div style="margin-top:1.4rem"></div>
    <figure class="svg-wrap">{exp_charts_svg}</figure>
    <h3>2-A. Within-Set LOPO (112명 · 4,032질의 · 동결 제로샷, set_macro)</h3>
    <div class="table-wrap">
    <table>
      <thead>
        <tr><th>모델 / 방식 (within-set LOPO · set_macro)</th><th>차원</th><th>Top-1</th><th>Top-5</th><th>Top-10</th><th>MRR</th><th>nDCG@10</th></tr>
      </thead>
      <tbody>
        <tr><td>자동 확장 BM25 (M0 대조군)</td><td>—</td><td>{m0['set_macro_expanded']['top1']:.2f}%</td><td>{m0['set_macro_expanded']['top5']:.2f}%</td><td>{m0['set_macro_expanded']['top10']:.2f}%</td><td>{m0['set_macro_expanded']['mrr']:.4f}</td><td>—</td></tr>
        <tr><td>원문 BM25 (M0 기준선)</td><td>—</td><td>{m0['set_macro_raw']['top1']:.2f}%</td><td>{m0['set_macro_raw']['top5']:.2f}%</td><td>{m0['set_macro_raw']['top10']:.2f}%</td><td>{m0['set_macro_raw']['mrr']:.4f}</td><td>{m0['set_macro_raw']['ndcg10']:.4f}</td></tr>
        <tr><td><code>BM-K/KoSimCSE-roberta</code> (Dense)</td><td>{dense['kosimcse_dense']['dim']}</td><td>{dense['kosimcse_dense']['top1']:.2f}%</td><td>{dense['kosimcse_dense']['top5']:.2f}%</td><td>{dense['kosimcse_dense']['top10']:.2f}%</td><td>{dense['kosimcse_dense']['mrr']:.4f}</td><td>{dense['kosimcse_dense']['ndcg10']:.4f}</td></tr>
        <tr><td><code>BM25 + KoSimCSE-roberta</code> (RRF k=60)</td><td>{dense['kosimcse_rrf']['dim']}</td><td>{dense['kosimcse_rrf']['top1']:.2f}%</td><td>{dense['kosimcse_rrf']['top5']:.2f}%</td><td>{dense['kosimcse_rrf']['top10']:.2f}%</td><td>{dense['kosimcse_rrf']['mrr']:.4f}</td><td>{dense['kosimcse_rrf']['ndcg10']:.4f}</td></tr>
        <tr><td><code>BAAI/bge-m3</code> (Dense)</td><td>{dense['bge_m3_dense']['dim']}</td><td>{dense['bge_m3_dense']['top1']:.2f}%</td><td>{dense['bge_m3_dense']['top5']:.2f}%</td><td>{dense['bge_m3_dense']['top10']:.2f}%</td><td>{dense['bge_m3_dense']['mrr']:.4f}</td><td>{dense['bge_m3_dense']['ndcg10']:.4f}</td></tr>
        <tr><td><code>BM25 + BAAI/bge-m3</code> (RRF k=60)</td><td>{dense['bge_m3_rrf']['dim']}</td><td>{dense['bge_m3_rrf']['top1']:.2f}%</td><td>{dense['bge_m3_rrf']['top5']:.2f}%</td><td>{dense['bge_m3_rrf']['top10']:.2f}%</td><td>{dense['bge_m3_rrf']['mrr']:.4f}</td><td>{dense['bge_m3_rrf']['ndcg10']:.4f}</td></tr>
        <tr><td><code>google/embeddinggemma-2</code> (MRL 256d)</td><td>256</td><td>{dense['eg2_dense_256']['top1']:.2f}%</td><td>{dense['eg2_dense_256']['top5']:.2f}%</td><td>{dense['eg2_dense_256']['top10']:.2f}%</td><td>{dense['eg2_dense_256']['mrr']:.4f}</td><td>{dense['eg2_dense_256']['ndcg10']:.4f}</td></tr>
        <tr><td><strong><code>google/embeddinggemma-2</code> (동결 768d)</strong></td><td><strong>768</strong></td><td><strong>{eg2['top1']:.2f}%</strong></td><td><strong>{eg2['top5']:.2f}%</strong></td><td><strong>{eg2['top10']:.2f}%</strong></td><td><strong>{eg2['mrr']:.4f}</strong></td><td><strong>{eg2['ndcg10']:.4f}</strong></td></tr>
      </tbody>
    </table>
    </div>
  </section>

  <section class="panel">
    <div class="panel-head"><span class="num">03</span><div><h2>멀티모달 비전 감사 · 크로스모달 영샷 · 파인튜닝 진화 &amp; Ollama 역할</h2><p class="caption">2025 카탈로그 182 클러스터 순수 이미지 · 크로스모달 백본 LoRA · v1→v2→LoRA 비교</p></div></div>
    <figure class="svg-wrap">{multimodal_svg}</figure>
    <div style="margin-top:1.4rem"></div>
    <figure class="svg-wrap">{finetune_map_svg}</figure>
    <h3>3-A. 3종 엄격 미지 분할 5시드 &amp; 백본 LoRA Top-5 요약</h3>
    <div class="table-wrap">
    <table>
      <thead>
        <tr><th>엄격 미지 분할</th><th>질의 수</th><th>BM25</th><th>동결 BGE-M3</th><th>BGE v2+RRF (5시드)</th><th>동결 EG2 768d</th><th>실제 백본 LoRA</th></tr>
      </thead>
      <tbody>
        <tr><td><strong>미지 참가자 (Unseen Participant)</strong></td><td>{splits['unseen_participant']['queries']}</td><td>{splits['unseen_participant']['bm25']:.2f}%</td><td>{splits['unseen_participant']['bge_frozen']:.2f}%</td><td>{splits['unseen_participant']['bge_v2_rrf']:.2f}% (±{splits['unseen_participant']['bge_v2_rrf_std']:.2f})</td><td>{splits['unseen_participant']['eg2_frozen']:.2f}%</td><td><strong>EG2 LoRA Top-1 39.22% (p=.0002)</strong> · 256d Top-5 {splits['unseen_participant']['eg2_lora_256d']:.2f}%</td></tr>
        <tr><td><strong>미지 시편 (Unseen Specimen)</strong></td><td>{splits['unseen_specimen']['queries']}</td><td>{splits['unseen_specimen']['bm25']:.2f}%</td><td>{splits['unseen_specimen']['bge_frozen']:.2f}%</td><td><strong>{splits['unseen_specimen']['bge_v2_rrf']:.2f}%</strong> (±{splits['unseen_specimen']['bge_v2_rrf_std']:.2f}, p=.0004)</td><td>{splits['unseen_specimen']['eg2_frozen']:.2f}%</td><td>EG2 v2 {splits['unseen_specimen']['eg2_v2']:.2f}% · 1-of-7 Top-1 59.63%</td></tr>
        <tr><td><strong>완전 미지 (Double Unseen)</strong></td><td>{splits['double_unseen']['queries']}</td><td>{splits['double_unseen']['bm25']:.2f}%</td><td>{splits['double_unseen']['bge_frozen']:.2f}%</td><td>{splits['double_unseen']['bge_v2_rrf']:.2f}% (Dense {splits['double_unseen']['bge_v2_dense']:.2f}%)</td><td>{splits['double_unseen']['eg2_frozen']:.2f}%</td><td><strong>BGE LoRA {splits['double_unseen']['bge_lora_1024d']:.2f}% (p=.0008)</strong> · RRF nDCG .625</td></tr>
      </tbody>
    </table>
    </div>
    <h3>3-B. 2025 카탈로그 순수 비전 · 크로스모달 백본 LoRA (110/36/36 물리 클러스터)</h3>
    <div class="table-wrap">
    <table>
      <thead>
        <tr><th>멀티모달 실험</th><th>범위 / 규모</th><th>학습 전 기준선</th><th>개선 / LoRA 결과</th><th>유의성 &amp; 비고</th></tr>
      </thead>
      <tbody>
        <tr><td><strong>순수 비전 k-NN 분류</strong></td><td>182 클러스터 (텍스트 0%)</td><td>64d 시각특성 Macro {vis['facets'][-1]['vis64']:.2f}% (외관 {vis['facets'][2]['vis64']:.2f}%)</td><td><strong>EG2 Vision 768d Macro {vis['facets'][-1]['eg2_768']:.2f}%</strong> (외관 <strong>{vis['facets'][2]['eg2_768']:.2f}%</strong>)</td><td>외관느낌 +20.27%p · 복제 쌍 87.5% (14/16)</td></tr>
        <tr><td><strong>영샷 크로스모달 (감성→사진)</strong></td><td>182 클러스터 전체</td><td>무작위 R@1 {vis['cross_modal_182_zero_shot']['random']['r1']:.2f}% · R@5 {vis['cross_modal_182_zero_shot']['random']['r5']:.2f}%</td><td><strong>EG2 768d R@1 {vis['cross_modal_182_zero_shot']['768']['r1']:.2f}%</strong> · R@5 {vis['cross_modal_182_zero_shot']['768']['r5']:.2f}%</td><td>무작위 83배 · 중앙순위 2.0위 (256d R@5 70.33%)</td></tr>
        <tr><td><strong>크로스모달 백본 LoRA</strong></td><td>완전 미지 테스트 {vis['cross_modal_lora_36']['clusters']} 클러스터 ({vis['cross_modal_lora_36']['params']:,}개)</td><td>동결 768d R@1 {vis['cross_modal_lora_36']['before_768']['r1']:.2f}% · MRR {vis['cross_modal_lora_36']['before_768']['mrr']:.4f}</td><td><strong>LoRA 768d R@1 {vis['cross_modal_lora_36']['after_768']['r1']:.2f}% · R@10 100.0% · MRR {vis['cross_modal_lora_36']['after_768']['mrr']:.4f}</strong></td><td>5,000 부트스트랩 MRR p=.0004 · Wilcoxon p=.0090</td></tr>
      </tbody>
    </table>
    </div>
  </section>

  <section class="panel">
    <div class="panel-head"><span class="num">04</span><div><h2>논문용 단독 피규어 10종 (ACM CHI / UIST 형식 · Fig 01–10)</h2><p class="caption">주제당 1개 차트·표로 분리해 논문에 바로 삽입할 수 있는 고해상도 벡터 피규어</p></div></div>
    <div class="paper-grid">{paper_gallery_html}</div>
  </section>

  <section class="panel">
    <div class="panel-head"><span class="num">05</span><div><h2>시스템 아키텍처 및 프라이버시 경계</h2><p class="caption">데이터 자산 분리 → 검색·어댑터 → 상태·텔레메트리(0o600) → Track A·B 스튜디오</p></div></div>
    <figure class="svg-wrap">{arch_svg}</figure>
  </section>

  <section class="panel">
    <div class="panel-head"><span class="num">05</span><div><h2>주요 감사 수정 및 Stage 1–3 고도화 요약</h2><p class="caption">실데이터 검증과 코드 경화를 통해 해소한 핵심 결함</p></div></div>
    <div class="table-wrap">
    <table>
      <thead>
        <tr><th>영역</th><th>개선 전 한계</th><th>구현 및 검증 결과</th></tr>
      </thead>
      <tbody>
        <tr>
          <td><strong>파인튜닝 3종 결함 &amp; 백본 LoRA</strong><br><span class="pill slate">ML/IR</span></td>
          <td>v1 35초 MLP는 InfoNCE 0.35 스케일, 시편 중심점 샘플링, fp16 LoRA, 전층 메모리 스왑 4가지 문제가 있었음.</td>
          <td>상위 8층(<code>min_layer_by_prefix</code>) float32 LoRA + 실제 <code>(u_i, v_j)</code> 쌍으로 교체. EG2 Text Top-1 <strong>+4.7%p</strong>, 크로스모달 R@1 <strong>55.6→75.0%</strong> 달성.</td>
        </tr>
        <tr>
          <td><strong>한국어 부정어 &amp; 중복 클러스터</strong><br><span class="pill clay">Retrieval</span></td>
          <td>부정어 역전(Top-5 냉감 오답 {neg['before_cold_in_top5']}/5) 및 카테고리 간 중복 시편 8쌍이 검색·대비쌍에 동시 노출.</td>
          <td><code>parse_negated_clauses()</code> + 2자 이하 토큰 경계 매칭으로 오답 <strong>{neg['after_cold_in_top5']}/5</strong>, <code>physical_cluster_id</code>로 <strong>190 → {cat['clusters']} 실물</strong> 중복 제거.</td>
        </tr>
        <tr>
          <td><strong>단일속성 대비 → 원클릭 필터</strong><br><span class="pill sage">Track A</span></td>
          <td>장문 서술 차이로 단일속성 대비쌍이 {neg['contrast_before_single_focus']}/3건이었고, 가설 승인 후 필터 반영이 수동이었음.</td>
          <td>구조속성 우선 비교로 <strong>{neg['contrast_after_single_focus']}/3</strong> 달성, 공개 가설에서 <code>apply_pair_facet</code> 원클릭 반영 및 경계선 미공개 전이 쌍 자동 추출.</td>
        </tr>
        <tr>
          <td><strong>멀티 기기 블라인드 &amp; 의미 진단</strong><br><span class="pill ochre">Track B</span></td>
          <td>단일 브라우저 수동 전환 의존, 어휘 Jaccard만으로는 유의어(<code>차분한 무광</code> vs <code>정적인 매트</code>) 미탐지.</td>
          <td>구성원별 토큰 링크·<code>403</code> 격리·4초 동기화, <code>BGE-M3</code> 유사도(<code>{neg['semantic_synonym_sim']:.2f}</code> vs 반대 <code>{neg['semantic_opposite_range']}</code>) 자동 연동 및 <code>auto_constraint_audit</code>.</td>
        </tr>
      </tbody>
    </table>
    </div>
  </section>

  <section class="panel">
    <div class="panel-head"><span class="num">06</span><div><h2>실행 명령 빠른 안내</h2><p class="caption">모든 명령은 저장소 루트에서 실행</p></div></div>
    <div class="table-wrap">
    <table>
      <thead><tr><th>목적</th><th>명령 (저장소 루트)</th></tr></thead>
      <tbody>
        <tr><td>로컬 웹 스튜디오 기본 실행 (Stdlib)</td><td><code>python3 -m cmf.webapp --open</code></td></tr>
        <tr><td>BGE-M3 하이브리드 검색 + Track B 의미 진단 동시 연동</td><td><code>python -m cmf.webapp --open --embedding-cache "bge=$HOME/Desktop/CMF-private/cache/embeddings/catalog-bge-m3-text.json"</code></td></tr>
        <tr><td>EmbeddingGemma 2 텍스트+비전 + LoRA 어댑터 연동 (.venv-eg2)</td><td><code>HF_HUB_OFFLINE=1 "$HOME/Desktop/CMF-private/.venv-eg2/bin/python" -m cmf.webapp --open --embedding-cache "eg2=$HOME/Desktop/CMF-private/cache/embeddings/catalog-eg2-text-768.json"</code></td></tr>
        <tr><td>파일럿 실험 조건 잠금 &amp; 집계</td><td><code>python3 -m cmf.webapp --study-lock --open</code> · <code>python3 -m cmf.analyze_sessions</code></td></tr>
      </tbody>
    </table>
    </div>
  </section>

  <footer>Generated by cmf.report · self-contained offline document · no external fonts, scripts, or URLs</footer>
</main>
</body>
</html>
"""
    fd = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(html_doc)
    return destination


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--svg-dir", type=Path, help="Output directory for public SVG charts")
    parser.add_argument("--html", type=Path, help="Output path outside repo for offline HTML report")
    parser.add_argument("--stats-json", type=Path, help="Optional JSON overriding default verified metrics")
    parser.add_argument(
        "--lang",
        choices=("ko", "en", "both"),
        default="ko",
        help="Language variant for generated SVG assets",
    )
    args = parser.parse_args(argv)
    if args.svg_dir is None and args.html is None:
        parser.error("provide --svg-dir or --html")

    stats: dict[str, Any] = dict(DEFAULT_REPORT_STATS)
    if args.stats_json is not None:
        stats.update(json.loads(args.stats_json.expanduser().read_text(encoding="utf-8")))

    try:
        if args.svg_dir is not None:
            from cmf.paper_figures import (
                render_extra_dashboards_bundle,
                render_paper_figures_bundle,
            )

            svg_dir = args.svg_dir.expanduser()
            svg_dir.mkdir(parents=True, exist_ok=True)
            paper_dir = svg_dir / "paper"
            paper_dir.mkdir(parents=True, exist_ok=True)
            if args.lang in ("ko", "both"):
                (svg_dir / "pipeline-flow.svg").write_text(
                    render_pipeline_flow_svg(lang="ko"), encoding="utf-8"
                )
                (svg_dir / "benchmark-charts.svg").write_text(
                    render_benchmark_charts_svg(stats, lang="ko"), encoding="utf-8"
                )
                (svg_dir / "experiments-charts.svg").write_text(
                    render_experiments_charts_svg(stats, lang="ko"), encoding="utf-8"
                )
                (svg_dir / "multimodal-deepdive.svg").write_text(
                    render_multimodal_deepdive_svg(stats, lang="ko"), encoding="utf-8"
                )
                (svg_dir / "architecture-overview.svg").write_text(
                    render_architecture_svg(lang="ko"), encoding="utf-8"
                )
                for stem, svg_txt in render_extra_dashboards_bundle(stats, lang="ko").items():
                    (svg_dir / f"{stem}.svg").write_text(svg_txt, encoding="utf-8")
                for stem, svg_txt in render_paper_figures_bundle(stats, lang="ko").items():
                    (paper_dir / f"{stem}.svg").write_text(svg_txt, encoding="utf-8")
            if args.lang in ("en", "both"):
                (svg_dir / "pipeline-flow-en.svg").write_text(
                    render_pipeline_flow_svg(lang="en"), encoding="utf-8"
                )
                (svg_dir / "benchmark-charts-en.svg").write_text(
                    render_benchmark_charts_svg(stats, lang="en"), encoding="utf-8"
                )
                (svg_dir / "experiments-charts-en.svg").write_text(
                    render_experiments_charts_svg(stats, lang="en"), encoding="utf-8"
                )
                (svg_dir / "multimodal-deepdive-en.svg").write_text(
                    render_multimodal_deepdive_svg(stats, lang="en"), encoding="utf-8"
                )
                (svg_dir / "architecture-overview-en.svg").write_text(
                    render_architecture_svg(lang="en"), encoding="utf-8"
                )
                for stem, svg_txt in render_extra_dashboards_bundle(stats, lang="en").items():
                    (svg_dir / f"{stem}-en.svg").write_text(svg_txt, encoding="utf-8")
                for stem, svg_txt in render_paper_figures_bundle(stats, lang="en").items():
                    (paper_dir / f"{stem}-en.svg").write_text(svg_txt, encoding="utf-8")
        if args.html is not None:
            written = write_visual_html_report(args.html, stats)
            print(f"Visual report written to {written}")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
