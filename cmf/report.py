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
        "device": "Apple MPS (35s)",
        "train_participants": 66,
        "val_participants": 23,
        "test_participants": 23,
        "train_pairs": 2376,
        "test_queries": 828,
        "best_val_epoch": 2,
        "best_val_top5": 61.92,
        "history": [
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
        "set_macro": {
            "bm25_raw": {"top1": 25.14, "top5": 55.67, "top10": 72.15, "mrr": 0.3996, "ndcg10": 0.4629},
            "frozen_bge_m3": {"top1": 30.42, "top5": 63.06, "top10": 80.78, "mrr": 0.4572, "ndcg10": 0.5313},
            "adapted_128d": {"top1": 28.97, "top5": 67.14, "top10": 82.86, "mrr": 0.4571, "ndcg10": 0.5376},
            "adapted_256d": {"top1": 30.03, "top5": 67.33, "top10": 82.86, "mrr": 0.4663, "ndcg10": 0.5447},
            "adapted_512d": {"top1": 30.36, "top5": 67.83, "top10": 82.94, "mrr": 0.4649, "ndcg10": 0.5437},
            "adapted_1024d": {"top1": 29.83, "top5": 68.00, "top10": 82.58, "mrr": 0.4629, "ndcg10": 0.5412},
            "bm25_plus_adapted_rrf": {"top1": 31.49, "top5": 67.31, "top10": 85.65, "mrr": 0.4780, "ndcg10": 0.5608},
        },
        "gemma2_dry_run": {
            "model_id": "google/embeddinggemma-2",
            "train_clusters": 110,
            "val_clusters": 36,
            "test_clusters": 36,
            "triplets_constructed": 116,
            "trainable_params": 2048,
            "frozen_params": 8320,
            "grad_verified": True,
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
    "canvas": "#f6f4ef",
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
_FONT_MONO = "ui-monospace, 'SF Mono', 'JetBrains Mono', Menlo, Consolas, 'Liberation Mono', monospace"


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
            "s3_l2": "Optional local BGE-M3 / Ollama RRF (+10.5pp LOPO Top-5)",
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
            "s3_l2": "로컬 BGE-M3 / Ollama RRF 확장 (LOPO Top-5 +10.5%p)",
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
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="780" height="343" role="img" aria-label="{escape(copy["aria"])}">',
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


def render_experiments_charts_svg(
    stats: Mapping[str, Any] = DEFAULT_REPORT_STATS, *, lang: str = "ko"
) -> str:
    """Render a 4-panel chart suite for Stage 1-3 ML/NLP & simulation experiments."""
    _validate_lang(lang)
    width = 1120
    height = 780
    sans, mono = _FONT_SANS, _FONT_MONO
    mrl = stats.get("mrl_adapter", DEFAULT_REPORT_STATS["mrl_adapter"])
    amb = stats.get("ambiguity_audit", DEFAULT_REPORT_STATS["ambiguity_audit"])
    sim = stats.get("committee_sim", DEFAULT_REPORT_STATS["committee_sim"])

    is_en = lang == "en"
    aria = (
        "Multimodal CMF Finetuning, Ambiguity Audit, and Hypothesis Committee Visual Charts"
        if is_en
        else "Multimodal CMF 파인튜닝 · 어휘 모호성 감사 · 가설 위원회 실험 시각화"
    )
    copy = {
        "p1_k": "01 · MATRYOSHKA ADAPTER",
        "p1_t": "Held-Out Participant Retrieval (23 Users · 828 Queries)" if is_en else "미지 참가자 홀드아웃 검색 (23명 · 828질의)",
        "p1_sub": "Trained on 66 users (2,376 pairs) · Val 23 · Tested on unseen 23 users" if is_en else "66명(2,376쌍) 학습 · 23명 검증 · 테스트 23명 set_macro 결과",
        "p1_leg1": "Top@5",
        "p1_leg2": "Top@10",
        "p1_foot": "Adapted 128d (8x smaller) beats frozen 1024d; BM25+Adapted RRF hits Top@10 85.65% (+4.87pp)" if is_en else "8배 압축한 128차원(67.1%)도 동결 1024d(63.1%) 추월 · BM25 결합 Top-10 85.65%",
        "p2_k": "02 · TRAINING DYNAMICS",
        "p2_t": "InfoNCE Loss vs. Held-Out Validation Top@5" if is_en else "대조 학습 손실(Loss) vs. 검증(Val) Top@5 변화",
        "p2_sub": "Small-N overfitting risk controlled via strict val early stopping at Epoch 2" if is_en else "소규모 데이터 과적합 방지를 위해 검증 최고점(Epoch 2) 가중치 선택",
        "p2_leg1": "Train Loss (Left)",
        "p2_leg2": "Val Top@5 (Right)",
        "p2_best": "Best Val Epoch 2: 61.92%" if is_en else "최적 Epoch 2 · 검증 61.92%",
        "p2_foot": "Train loss drops 4.06 -> 0.80, while Epoch 2 generalizes best on unseen users." if is_en else "Epoch 8 이후 학습 손실은 줄지만 검증 정확도는 하락 → 조기 종료 효과 실증",
        "p3_k": "03 · LEXICAL AMBIGUITY AUDIT",
        "p3_t": "Normalized Specimen Entropy Across 4,032 Responses" if is_en else "4,032건 응답 어휘 모호성 감사 (표준화 엔트로피 H)",
        "p3_sub": "Abstract sensory words scatter widely; concrete referents stay tightly grounded" if is_en else "추상 감성어는 시편 전반에 분산(오해 위험↑) · 물리 지시어는 소수 시편 집중",
        "p3_leg1": "Most Ambiguous" if is_en else "모호·분산 상위",
        "p3_leg2": "Most Grounded" if is_en else "물리 접지 상위",
        "p3_foot": "Motivates Track B Lexicon-Referent Bridge linking vague terms to anchors." if is_en else "Track B '어휘-지시대상 브리지'가 추상어를 우드·헤어라인 등 구체 시편과 연결하는 근거",
        "p4_k": "04 · OFFLINE SIMULATION (NOT HUMAN PILOT)",
        "p4_t": "QBC Hypothesis Committee Active Alignment (Clicks 1–5)" if is_en else "QBC 가설 위원회 능동 질문 일치율 (클릭 1–5)",
        "p4_sub": "182 physical clusters (127 train / 55 test) · 5 latent CMF personas" if is_en else "182 실물 클러스터(127/55) · 5개 가상 CMF 페르소나 구조속성 효용 기준",
        "p4_c1": "QBC Committee (0.8944)" if is_en else "가설 위원회 QBC (평균 .8944)",
        "p4_c2": "Random Pair (0.8284)" if is_en else "무작위 대비 (평균 .8284)",
        "p4_c3": "Single-Facet (0.7835)" if is_en else "단일 속성 휴리스틱 (평균 .7835)",
        "p4_foot": "Offline facet-utility simulation; human user pilot required before final claim." if is_en else "오프라인 시뮬레이션 수치로, 실제 디자이너 대상 인간 파일럿 검증이 후속 과제임",
    }

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{escape(aria)}">',
        f"<title>{escape(aria)}</title>",
        "<style>",
        "  .ec-bg { fill: #fafafa; }",
        "  .ec-card { fill: #ffffff; stroke: #e5e7eb; stroke-width: 1; }",
        "  .ec-grid { stroke: #f1f5f9; stroke-width: 1; }",
        "  .ec-axis { stroke: #cbd5e1; stroke-width: 1; }",
        f"  .ec-k {{ font: 700 9.5px {mono}; letter-spacing: 0.08em; fill: #2563eb; }}",
        f"  .ec-k-warn {{ fill: #b45309; }}",
        f"  .ec-h {{ font: 700 14px {sans}; fill: #0a0b0d; letter-spacing: -0.02em; }}",
        f"  .ec-sub {{ font: 500 10.5px {sans}; fill: #525866; }}",
        f"  .ec-lbl {{ font: 600 10.5px {sans}; fill: #1f242d; }}",
        f"  .ec-val {{ font: 700 10px {mono}; fill: #0a0b0d; }}",
        f"  .ec-muted {{ font: 500 9.5px {mono}; fill: #64748b; }}",
        f"  .ec-foot {{ font: 500 10px {sans}; fill: #525866; }}",
        "  .ec-b-top10 { fill: #dbeafe; }",
        "  .ec-b-top5 { fill: #2563eb; }",
        "  .ec-b-base10 { fill: #e2e8f0; }",
        "  .ec-b-base5 { fill: #64748b; }",
        "  .ec-b-win5 { fill: #0a0b0d; }",
        "  .ec-b-amb { fill: #dc2626; }",
        "  .ec-b-grd { fill: #15803d; }",
        "</style>",
        f'<rect class="ec-bg" x="0" y="0" width="{width}" height="{height}" rx="14"/>',
    ]

    def _card(x: float, y: float, w: float, h: float, k: str, title: str, sub: str, warn: bool = False) -> None:
        parts.append(f'<rect class="ec-card" x="{x}" y="{y}" width="{w}" height="{h}" rx="12"/>')
        k_cls = "ec-k ec-k-warn" if warn else "ec-k"
        parts.append(f'<text class="{k_cls}" x="{x + 22}" y="{y + 26}">{escape(k)}</text>')
        parts.append(f'<text class="ec-h" x="{x + 22}" y="{y + 46}">{escape(title)}</text>')
        parts.append(f'<text class="ec-sub" x="{x + 22}" y="{y + 63}">{escape(sub)}</text>')

    # ---- Panel A: Matryoshka Adapter Bars ----
    x1, y1, cw, ch = 24, 22, 526, 356
    _card(x1, y1, cw, ch, copy["p1_k"], copy["p1_t"], copy["p1_sub"])
    rows_a = [
        ("BM25 Raw", mrl["set_macro"]["bm25_raw"], False, False),
        ("Frozen BGE-M3 (1024d)", mrl["set_macro"]["frozen_bge_m3"], False, False),
        ("Adapted MRL 128d (8x)", mrl["set_macro"]["adapted_128d"], True, False),
        ("Adapted MRL 512d", mrl["set_macro"]["adapted_512d"], True, False),
        ("Adapted MRL 1024d", mrl["set_macro"]["adapted_1024d"], True, False),
        ("BM25 + Adapted RRF", mrl["set_macro"]["bm25_plus_adapted_rrf"], True, True),
    ]
    lx_bar = x1 + 168
    bw_max = 248.0
    for idx, (label, row, is_adapted, is_winner) in enumerate(rows_a):
        ry = y1 + 102 + idx * 36
        parts.append(f'<text class="ec-lbl" x="{x1 + 22}" y="{ry + 12}">{escape(label)}</text>')
        w10 = bw_max * (row["top10"] / 100.0)
        w5 = bw_max * (row["top5"] / 100.0)
        c10 = "ec-b-top10" if is_adapted else "ec-b-base10"
        c5 = "ec-b-win5" if is_winner else ("ec-b-top5" if is_adapted else "ec-b-base5")
        parts.append(f'<rect class="{c10}" x="{lx_bar}" y="{ry}" width="{w10:.1f}" height="15" rx="4"/>')
        parts.append(f'<rect class="{c5}" x="{lx_bar}" y="{ry + 2}" width="{w5:.1f}" height="11" rx="3"/>')
        parts.append(
            f'<text class="ec-val" x="{lx_bar + w10 + 8:.1f}" y="{ry + 12}">'
            f'{row["top5"]:.1f}% / {row["top10"]:.1f}%</text>'
        )
    parts.append(f'<rect class="ec-b-top5" x="{lx_bar}" y="{y1 + 78}" width="12" height="8" rx="2"/>')
    parts.append(f'<text class="ec-muted" x="{lx_bar + 17}" y="{y1 + 86}">{escape(copy["p1_leg1"])}</text>')
    parts.append(f'<rect class="ec-b-top10" x="{lx_bar + 74}" y="{y1 + 78}" width="12" height="8" rx="2"/>')
    parts.append(f'<text class="ec-muted" x="{lx_bar + 91}" y="{y1 + 86}">{escape(copy["p1_leg2"])}</text>')
    parts.append(f'<text class="ec-foot" x="{x1 + 22}" y="{y1 + ch - 18}">{escape(copy["p1_foot"])}</text>')

    # ---- Panel B: Learning Curve ----
    x2 = 570
    _card(x2, y1, cw, ch, copy["p2_k"], copy["p2_t"], copy["p2_sub"])
    gx, gy, gw, gh = x2 + 54, y1 + 98, 420.0, 200.0
    for pct in (52, 56, 60, 64):
        py = gy + gh * (1.0 - (pct - 52.0) / 13.0)
        parts.append(f'<line class="ec-grid" x1="{gx}" y1="{py:.1f}" x2="{gx + gw}" y2="{py:.1f}"/>')
        parts.append(f'<text class="ec-muted" x="{gx + gw + 6}" y="{py + 3:.1f}">{pct}%</text>')
    for lv in (1, 2, 3, 4):
        py = gy + gh * (1.0 - lv / 4.5)
        parts.append(f'<text class="ec-muted" x="{gx - 8}" y="{py + 3:.1f}" text-anchor="end">{lv}.0</text>')
    parts.append(f'<line class="ec-axis" x1="{gx}" y1="{gy + gh}" x2="{gx + gw}" y2="{gy + gh}"/>')

    hist = mrl["history"]
    loss_pts = []
    val_pts = []
    for h_row in hist:
        ep = h_row["epoch"]
        px = gx + gw * ((ep - 1) / 15.0)
        ly = gy + gh * (1.0 - h_row["loss"] / 4.5)
        vy = gy + gh * (1.0 - (h_row["val_top5"] - 52.0) / 13.0)
        loss_pts.append((ep, px, ly))
        val_pts.append((ep, px, vy, h_row["val_top5"]))
        if ep in (1, 2, 4, 8, 12, 16):
            parts.append(f'<text class="ec-muted" x="{px:.1f}" y="{gy + gh + 14}" text-anchor="middle">E{ep}</text>')

    loss_d = " ".join(("M" if i == 0 else "L") + f" {px:.1f} {py:.1f}" for i, (_, px, py) in enumerate(loss_pts))
    val_d = " ".join(("M" if i == 0 else "L") + f" {px:.1f} {py:.1f}" for i, (_, px, py, _) in enumerate(val_pts))
    best_x = gx + gw * (1.0 / 15.0)
    parts.append(f'<line x1="{best_x:.1f}" y1="{gy}" x2="{best_x:.1f}" y2="{gy + gh}" stroke="#15803d" stroke-width="1.4" stroke-dasharray="4 3"/>')
    parts.append(f'<path d="{loss_d}" fill="none" stroke="#94a3b8" stroke-width="1.8" stroke-dasharray="5 3"/>')
    parts.append(f'<path d="{val_d}" fill="none" stroke="#2563eb" stroke-width="2.5"/>')
    for ep, px, py, vpct in val_pts:
        fill = "#15803d" if ep == 2 else "#2563eb"
        r = "4.2" if ep == 2 else "2.8"
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r}" fill="{fill}"/>')
    parts.append(f'<rect x="{best_x + 8:.1f}" y="{gy + 4}" width="168" height="20" rx="10" fill="#ecfdf5" stroke="#15803d" stroke-width="0.8"/>')
    parts.append(f'<text class="ec-val" x="{best_x + 18:.1f}" y="{gy + 17.5}" style="fill:#15803d">{escape(copy["p2_best"])}</text>')
    parts.append(f'<line x1="{gx + gw - 246}" y1="{y1 + 83}" x2="{gx + gw - 228}" y2="{y1 + 83}" stroke="#94a3b8" stroke-width="1.8" stroke-dasharray="4 2"/>')
    parts.append(f'<text class="ec-muted" x="{gx + gw - 222}" y="{y1 + 86}">{escape(copy["p2_leg1"])}</text>')
    parts.append(f'<line x1="{gx + gw - 108}" y1="{y1 + 83}" x2="{gx + gw - 90}" y2="{y1 + 83}" stroke="#2563eb" stroke-width="2.5"/>')
    parts.append(f'<text class="ec-muted" x="{gx + gw - 84}" y="{y1 + 86}">{escape(copy["p2_leg2"])}</text>')
    parts.append(f'<text class="ec-foot" x="{x2 + 22}" y="{y1 + ch - 18}">{escape(copy["p2_foot"])}</text>')

    # ---- Panel C: Ambiguity Spectrum ----
    y3 = 398
    _card(x1, y3, cw, ch, copy["p3_k"], copy["p3_t"], copy["p3_sub"])
    amb_rows = [(r, True) for r in amb["ambiguous"]] + [(r, False) for r in amb["grounded"]]
    lx_c = x1 + 168
    cw_max = 232.0
    for idx, (r, is_amb) in enumerate(amb_rows):
        offset = 10 if idx >= len(amb["ambiguous"]) else 0
        ry = y3 + 96 + idx * 21 + offset
        if idx == len(amb["ambiguous"]):
            parts.append(f'<line class="ec-axis" x1="{x1 + 22}" y1="{ry - 6}" x2="{x1 + cw - 22}" y2="{ry - 6}" stroke-dasharray="3 3"/>')
        lbl = f'{r["term"]} ({r["en"]})' if is_en else r["term"]
        bw = cw_max * float(r["entropy"])
        cls = "ec-b-amb" if is_amb else "ec-b-grd"
        parts.append(f'<text class="ec-lbl" x="{x1 + 22}" y="{ry + 10}">{escape(lbl)}</text>')
        parts.append(f'<rect class="{cls}" x="{lx_c}" y="{ry + 1}" width="{bw:.1f}" height="12" rx="3"/>')
        spec_unit = " items" if is_en else "종"
        parts.append(f'<text class="ec-val" x="{lx_c + bw + 7:.1f}" y="{ry + 10}">H {r["entropy"]:.3f} · {r["specimens"]}{spec_unit}</text>')
    parts.append(f'<rect class="ec-b-amb" x="{lx_c}" y="{y3 + 74}" width="10" height="8" rx="2"/>')
    parts.append(f'<text class="ec-muted" x="{lx_c + 15}" y="{y3 + 82}">{escape(copy["p3_leg1"])}</text>')
    parts.append(f'<rect class="ec-b-grd" x="{lx_c + 114}" y="{y3 + 74}" width="10" height="8" rx="2"/>')
    parts.append(f'<text class="ec-muted" x="{lx_c + 129}" y="{y3 + 82}">{escape(copy["p3_leg2"])}</text>')
    parts.append(f'<text class="ec-foot" x="{x1 + 22}" y="{y3 + ch - 18}">{escape(copy["p3_foot"])}</text>')

    # ---- Panel D: QBC Committee Simulation ----
    _card(x2, y3, cw, ch, copy["p4_k"], copy["p4_t"], copy["p4_sub"], warn=True)
    sx, sy, sw, sh = x2 + 54, y3 + 98, 434.0, 198.0
    for tv in (0.75, 0.80, 0.85, 0.90, 0.95, 1.00):
        py = sy + sh * (1.0 - (tv - 0.72) / 0.29)
        parts.append(f'<line class="ec-grid" x1="{sx}" y1="{py:.1f}" x2="{sx + sw}" y2="{py:.1f}"/>')
        parts.append(f'<text class="ec-muted" x="{sx - 8}" y="{py + 3:.1f}" text-anchor="end">{tv:.2f}</text>')
    parts.append(f'<line class="ec-axis" x1="{sx}" y1="{sy + sh}" x2="{sx + sw}" y2="{sy + sh}"/>')
    for ci, cnum in enumerate(sim["clicks"]):
        px = sx + sw * (ci / 4.0)
        parts.append(f'<text class="ec-muted" x="{px:.1f}" y="{sy + sh + 15}" text-anchor="middle">Click {cnum}</text>')

    series_d = [
        (sim["single_facet"]["values"], "#b45309", "2.0", "5 3", copy["p4_c3"], 18),
        (sim["random_pair"]["values"], "#64748b", "2.0", "", copy["p4_c2"], -4),
        (sim["hypothesis_committee"]["values"], "#2563eb", "2.8", "", copy["p4_c1"], -8),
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

    lx_d = x2 + 22
    for color, dash, leg_lbl in (
        ("#2563eb", "", copy["p4_c1"]),
        ("#64748b", "", copy["p4_c2"]),
        ("#b45309", "4 2", copy["p4_c3"]),
    ):
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<line x1="{lx_d}" y1="{y3 + 80}" x2="{lx_d + 14}" y2="{y3 + 80}" stroke="{color}" stroke-width="2.4"{dash_attr}/>')
        parts.append(f'<text class="ec-muted" x="{lx_d + 19}" y="{y3 + 83}">{escape(leg_lbl)}</text>')
        lx_d += 24 + _text_width(leg_lbl, 9.5) + 12

    parts.append(f'<text class="ec-foot" x="{x2 + 22}" y="{y3 + ch - 18}">{escape(copy["p4_foot"])}</text>')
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
    gain_rrf = bge_rrf_top5 - raw_top5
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
            "p2_sub": f"BGE-M3 + BM25 RRF lifts Top-5 by {gain_rrf:+.2f}pp",
            "p2_leg1": "Top-5 (primary)",
            "p2_leg2": "Top-1",
            "p2_rows": (
                ("Auto-Expanded BM25", exp_top5, m0["set_macro_expanded"]["top1"], "cb-clay"),
                ("Raw BM25 (M0)", raw_top5, m0["set_macro_raw"]["top1"], "cb-stone"),
                ("BGE-M3 Dense (1024d)", dense["bge_m3_dense"]["top5"], dense["bge_m3_dense"]["top1"], "cb-ochre"),
                ("KoSimCSE + BM25 RRF", dense["kosimcse_rrf"]["top5"], dense["kosimcse_rrf"]["top1"], "cb-slate"),
                ("BGE-M3 + BM25 RRF", bge_rrf_top5, dense["bge_m3_rrf"]["top1"], "cb-sage"),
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
            "p2_sub": f"BGE-M3 + BM25 RRF 결합 시 Top-5 {gain_rrf:+.2f}%p 상승",
            "p2_leg1": "Top-5 (주 지표)",
            "p2_leg2": "Top-1",
            "p2_rows": (
                ("자동 확장 BM25", exp_top5, m0["set_macro_expanded"]["top1"], "cb-clay"),
                ("원문 BM25 (M0 기준)", raw_top5, m0["set_macro_raw"]["top1"], "cb-stone"),
                ("BGE-M3 Dense (1024d)", dense["bge_m3_dense"]["top5"], dense["bge_m3_dense"]["top1"], "cb-ochre"),
                ("KoSimCSE + BM25 RRF", dense["kosimcse_rrf"]["top5"], dense["kosimcse_rrf"]["top1"], "cb-slate"),
                ("BGE-M3 + BM25 RRF", bge_rrf_top5, dense["bge_m3_rrf"]["top1"], "cb-sage"),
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
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="780" height="312" role="img" aria-label="{escape(copy["aria"])}">',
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
    scale_max = 75.0
    for idx, (label, top5_v, top1_v, cls) in enumerate(copy["p2_rows"]):
        ry = 128 + idx * 40
        is_best = cls == "cb-sage"
        lbl_cls = "cb-label-b" if is_best else "cb-label"
        val_cls = "cb-val-sage" if is_best else "cb-val"
        parts.append(f'<text class="{lbl_cls}" x="{p2_tx}" y="{ry + 11}">{escape(label)}</text>')
        for pct in (25, 50, 75):
            gx = p2_tx + p2_tw * (pct / scale_max)
            parts.append(f'<line class="cb-grid" x1="{gx:.1f}" y1="{ry + 15}" x2="{gx:.1f}" y2="{ry + 35}"/>')
        w5 = p2_tw * min(1.0, top5_v / scale_max)
        w1 = p2_tw * min(1.0, top1_v / scale_max)
        parts.append(f'<rect class="cb-track" x="{p2_tx}" y="{ry + 16}" width="{p2_tw}" height="11" rx="2"/>')
        parts.append(f'<rect class="{cls}" x="{p2_tx}" y="{ry + 16}" width="{w5:.1f}" height="11" rx="2"/>')
        parts.append(f'<text class="{val_cls}" x="{p2_vx}" y="{ry + 25}">{top5_v:.2f}%</text>')
        parts.append(f'<rect class="cb-shuffle" x="{p2_tx}" y="{ry + 29}" width="{w1:.1f}" height="5" rx="1.5"/>')
        parts.append(f'<text class="cb-val-mute" x="{p2_vx}" y="{ry + 35}">{top1_v:.1f}%</text>')
    for pct in (0, 25, 50, 75):
        gx = p2_tx + p2_tw * (pct / scale_max)
        tick = f"{pct}%" if pct == 75 else str(pct)
        parts.append(f'<text class="cb-axis" x="{gx:.1f}" y="340" text-anchor="middle">{tick}</text>')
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


def render_experiments_charts_svg(
    stats: Mapping[str, Any] = DEFAULT_REPORT_STATS, *, lang: str = "ko"
) -> str:
    """Render a 4-panel chart suite for Stage 1-3 ML/NLP & simulation experiments."""
    _validate_lang(lang)
    width = 1120
    height = 780
    sans, mono = _FONT_SANS, _FONT_MONO
    mrl = stats.get("mrl_adapter", DEFAULT_REPORT_STATS["mrl_adapter"])
    amb = stats.get("ambiguity_audit", DEFAULT_REPORT_STATS["ambiguity_audit"])
    sim = stats.get("committee_sim", DEFAULT_REPORT_STATS["committee_sim"])

    is_en = lang == "en"
    aria = (
        "Multimodal CMF Finetuning, Ambiguity Audit, and Hypothesis Committee Visual Charts"
        if is_en
        else "Multimodal CMF 파인튜닝 · 어휘 모호성 감사 · 가설 위원회 실험 시각화"
    )
    copy = {
        "p1_k": "01 · MATRYOSHKA ADAPTER",
        "p1_t": "Held-Out Participant Retrieval (23 Users · 828 Queries)" if is_en else "미지 참가자 홀드아웃 검색 (23명 · 828질의)",
        "p1_sub": "Trained on 66 users (2,376 pairs) · Val 23 · Tested on unseen 23 users" if is_en else "66명(2,376쌍) 학습 · 23명 검증 · 테스트 23명 set_macro 결과",
        "p1_leg1": "Top@5",
        "p1_leg2": "Top@10",
        "p1_foot": "Adapted 128d (8x smaller) beats frozen 1024d; BM25+Adapted RRF hits Top@10 85.65% (+4.87pp)" if is_en else "8배 압축한 128차원(67.1%)도 동결 1024d(63.1%) 추월 · BM25 결합 Top-10 85.65%",
        "p2_k": "02 · TRAINING DYNAMICS",
        "p2_t": "InfoNCE Loss vs. Held-Out Validation Top@5" if is_en else "대조 학습 손실(Loss) vs. 검증(Val) Top@5 변화",
        "p2_sub": "Small-N overfitting risk controlled via strict val early stopping at Epoch 2" if is_en else "소규모 데이터 과적합 방지를 위해 검증 최고점(Epoch 2) 가중치 선택",
        "p2_leg1": "Train Loss (Left)",
        "p2_leg2": "Val Top@5 (Right)",
        "p2_best": "Best Val Epoch 2: 61.92%" if is_en else "최적 Epoch 2 · 검증 61.92%",
        "p2_foot": "Train loss drops 4.06 -> 0.80, while Epoch 2 generalizes best on unseen users." if is_en else "Epoch 8 이후 학습 손실은 줄지만 검증 정확도는 하락 → 조기 종료 효과 실증",
        "p3_k": "03 · LEXICAL AMBIGUITY AUDIT",
        "p3_t": "Normalized Specimen Entropy Across 4,032 Responses" if is_en else "4,032건 응답 어휘 모호성 감사 (표준화 엔트로피 H)",
        "p3_sub": "Abstract sensory words scatter widely; concrete referents stay tightly grounded" if is_en else "추상 감성어는 시편 전반에 분산(오해 위험↑) · 물리 지시어는 소수 시편 집중",
        "p3_leg1": "Most Ambiguous" if is_en else "모호·분산 상위",
        "p3_leg2": "Most Grounded" if is_en else "물리 접지 상위",
        "p3_foot": "Motivates Track B Lexicon-Referent Bridge linking vague terms to anchors." if is_en else "Track B '어휘-지시대상 브리지'가 추상어를 우드·헤어라인 등 구체 시편과 연결하는 근거",
        "p4_k": "04 · OFFLINE SIMULATION (NOT HUMAN PILOT)",
        "p4_t": "QBC Hypothesis Committee Active Alignment (Clicks 1–5)" if is_en else "QBC 가설 위원회 능동 질문 일치율 (클릭 1–5)",
        "p4_sub": "182 physical clusters (127 train / 55 test) · 5 latent CMF personas" if is_en else "182 실물 클러스터(127/55) · 5개 가상 CMF 페르소나 구조속성 효용 기준",
        "p4_c1": "QBC Committee (0.8944)" if is_en else "가설 위원회 QBC (평균 .8944)",
        "p4_c2": "Random Pair (0.8284)" if is_en else "무작위 대비 (평균 .8284)",
        "p4_c3": "Single-Facet (0.7835)" if is_en else "단일 속성 휴리스틱 (평균 .7835)",
        "p4_foot": "Offline facet-utility simulation; human user pilot required before final claim." if is_en else "오프라인 시뮬레이션 수치로, 실제 디자이너 대상 인간 파일럿 검증이 후속 과제임",
    }

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{escape(aria)}">',
        f"<title>{escape(aria)}</title>",
        "<style>",
        "  .ec-bg { fill: #fafafa; }",
        "  .ec-card { fill: #ffffff; stroke: #e5e7eb; stroke-width: 1; }",
        "  .ec-grid { stroke: #f1f5f9; stroke-width: 1; }",
        "  .ec-axis { stroke: #cbd5e1; stroke-width: 1; }",
        f"  .ec-k {{ font: 700 9.5px {mono}; letter-spacing: 0.08em; fill: #2563eb; }}",
        f"  .ec-k-warn {{ fill: #b45309; }}",
        f"  .ec-h {{ font: 700 14px {sans}; fill: #0a0b0d; letter-spacing: -0.02em; }}",
        f"  .ec-sub {{ font: 500 10.5px {sans}; fill: #525866; }}",
        f"  .ec-lbl {{ font: 600 10.5px {sans}; fill: #1f242d; }}",
        f"  .ec-val {{ font: 700 10px {mono}; fill: #0a0b0d; }}",
        f"  .ec-muted {{ font: 500 9.5px {mono}; fill: #64748b; }}",
        f"  .ec-foot {{ font: 500 10px {sans}; fill: #525866; }}",
        "  .ec-b-top10 { fill: #dbeafe; }",
        "  .ec-b-top5 { fill: #2563eb; }",
        "  .ec-b-base10 { fill: #e2e8f0; }",
        "  .ec-b-base5 { fill: #64748b; }",
        "  .ec-b-win5 { fill: #0a0b0d; }",
        "  .ec-b-amb { fill: #dc2626; }",
        "  .ec-b-grd { fill: #15803d; }",
        "</style>",
        f'<rect class="ec-bg" x="0" y="0" width="{width}" height="{height}" rx="14"/>',
    ]

    def _card(x: float, y: float, w: float, h: float, k: str, title: str, sub: str, warn: bool = False) -> None:
        parts.append(f'<rect class="ec-card" x="{x}" y="{y}" width="{w}" height="{h}" rx="12"/>')
        k_cls = "ec-k ec-k-warn" if warn else "ec-k"
        parts.append(f'<text class="{k_cls}" x="{x + 22}" y="{y + 26}">{escape(k)}</text>')
        parts.append(f'<text class="ec-h" x="{x + 22}" y="{y + 46}">{escape(title)}</text>')
        parts.append(f'<text class="ec-sub" x="{x + 22}" y="{y + 63}">{escape(sub)}</text>')

    # ---- Panel A: Matryoshka Adapter Bars ----
    x1, y1, cw, ch = 24, 22, 526, 356
    _card(x1, y1, cw, ch, copy["p1_k"], copy["p1_t"], copy["p1_sub"])
    rows_a = [
        ("BM25 Raw", mrl["set_macro"]["bm25_raw"], False, False),
        ("Frozen BGE-M3 (1024d)", mrl["set_macro"]["frozen_bge_m3"], False, False),
        ("Adapted MRL 128d (8x)", mrl["set_macro"]["adapted_128d"], True, False),
        ("Adapted MRL 512d", mrl["set_macro"]["adapted_512d"], True, False),
        ("Adapted MRL 1024d", mrl["set_macro"]["adapted_1024d"], True, False),
        ("BM25 + Adapted RRF", mrl["set_macro"]["bm25_plus_adapted_rrf"], True, True),
    ]
    lx_bar = x1 + 168
    bw_max = 248.0
    for idx, (label, row, is_adapted, is_winner) in enumerate(rows_a):
        ry = y1 + 102 + idx * 36
        parts.append(f'<text class="ec-lbl" x="{x1 + 22}" y="{ry + 12}">{escape(label)}</text>')
        w10 = bw_max * (row["top10"] / 100.0)
        w5 = bw_max * (row["top5"] / 100.0)
        c10 = "ec-b-top10" if is_adapted else "ec-b-base10"
        c5 = "ec-b-win5" if is_winner else ("ec-b-top5" if is_adapted else "ec-b-base5")
        parts.append(f'<rect class="{c10}" x="{lx_bar}" y="{ry}" width="{w10:.1f}" height="15" rx="4"/>')
        parts.append(f'<rect class="{c5}" x="{lx_bar}" y="{ry + 2}" width="{w5:.1f}" height="11" rx="3"/>')
        parts.append(
            f'<text class="ec-val" x="{lx_bar + w10 + 8:.1f}" y="{ry + 12}">'
            f'{row["top5"]:.1f}% / {row["top10"]:.1f}%</text>'
        )
    parts.append(f'<rect class="ec-b-top5" x="{lx_bar}" y="{y1 + 78}" width="12" height="8" rx="2"/>')
    parts.append(f'<text class="ec-muted" x="{lx_bar + 17}" y="{y1 + 86}">{escape(copy["p1_leg1"])}</text>')
    parts.append(f'<rect class="ec-b-top10" x="{lx_bar + 74}" y="{y1 + 78}" width="12" height="8" rx="2"/>')
    parts.append(f'<text class="ec-muted" x="{lx_bar + 91}" y="{y1 + 86}">{escape(copy["p1_leg2"])}</text>')
    parts.append(f'<text class="ec-foot" x="{x1 + 22}" y="{y1 + ch - 18}">{escape(copy["p1_foot"])}</text>')

    # ---- Panel B: Learning Curve ----
    x2 = 570
    _card(x2, y1, cw, ch, copy["p2_k"], copy["p2_t"], copy["p2_sub"])
    gx, gy, gw, gh = x2 + 54, y1 + 98, 420.0, 200.0
    for pct in (52, 56, 60, 64):
        py = gy + gh * (1.0 - (pct - 52.0) / 13.0)
        parts.append(f'<line class="ec-grid" x1="{gx}" y1="{py:.1f}" x2="{gx + gw}" y2="{py:.1f}"/>')
        parts.append(f'<text class="ec-muted" x="{gx + gw + 6}" y="{py + 3:.1f}">{pct}%</text>')
    for lv in (1, 2, 3, 4):
        py = gy + gh * (1.0 - lv / 4.5)
        parts.append(f'<text class="ec-muted" x="{gx - 8}" y="{py + 3:.1f}" text-anchor="end">{lv}.0</text>')
    parts.append(f'<line class="ec-axis" x1="{gx}" y1="{gy + gh}" x2="{gx + gw}" y2="{gy + gh}"/>')

    hist = mrl["history"]
    loss_pts = []
    val_pts = []
    for h_row in hist:
        ep = h_row["epoch"]
        px = gx + gw * ((ep - 1) / 15.0)
        ly = gy + gh * (1.0 - h_row["loss"] / 4.5)
        vy = gy + gh * (1.0 - (h_row["val_top5"] - 52.0) / 13.0)
        loss_pts.append((ep, px, ly))
        val_pts.append((ep, px, vy, h_row["val_top5"]))
        if ep in (1, 2, 4, 8, 12, 16):
            parts.append(f'<text class="ec-muted" x="{px:.1f}" y="{gy + gh + 14}" text-anchor="middle">E{ep}</text>')

    loss_d = " ".join(("M" if i == 0 else "L") + f" {px:.1f} {py:.1f}" for i, (_, px, py) in enumerate(loss_pts))
    val_d = " ".join(("M" if i == 0 else "L") + f" {px:.1f} {py:.1f}" for i, (_, px, py, _) in enumerate(val_pts))
    best_x = gx + gw * (1.0 / 15.0)
    parts.append(f'<line x1="{best_x:.1f}" y1="{gy}" x2="{best_x:.1f}" y2="{gy + gh}" stroke="#15803d" stroke-width="1.4" stroke-dasharray="4 3"/>')
    parts.append(f'<path d="{loss_d}" fill="none" stroke="#94a3b8" stroke-width="1.8" stroke-dasharray="5 3"/>')
    parts.append(f'<path d="{val_d}" fill="none" stroke="#2563eb" stroke-width="2.5"/>')
    for ep, px, py, vpct in val_pts:
        fill = "#15803d" if ep == 2 else "#2563eb"
        r = "4.2" if ep == 2 else "2.8"
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r}" fill="{fill}"/>')
    parts.append(f'<rect x="{best_x + 8:.1f}" y="{gy + 4}" width="168" height="20" rx="10" fill="#ecfdf5" stroke="#15803d" stroke-width="0.8"/>')
    parts.append(f'<text class="ec-val" x="{best_x + 18:.1f}" y="{gy + 17.5}" style="fill:#15803d">{escape(copy["p2_best"])}</text>')
    parts.append(f'<line x1="{gx + gw - 246}" y1="{y1 + 83}" x2="{gx + gw - 228}" y2="{y1 + 83}" stroke="#94a3b8" stroke-width="1.8" stroke-dasharray="4 2"/>')
    parts.append(f'<text class="ec-muted" x="{gx + gw - 222}" y="{y1 + 86}">{escape(copy["p2_leg1"])}</text>')
    parts.append(f'<line x1="{gx + gw - 108}" y1="{y1 + 83}" x2="{gx + gw - 90}" y2="{y1 + 83}" stroke="#2563eb" stroke-width="2.5"/>')
    parts.append(f'<text class="ec-muted" x="{gx + gw - 84}" y="{y1 + 86}">{escape(copy["p2_leg2"])}</text>')
    parts.append(f'<text class="ec-foot" x="{x2 + 22}" y="{y1 + ch - 18}">{escape(copy["p2_foot"])}</text>')

    # ---- Panel C: Ambiguity Spectrum ----
    y3 = 398
    _card(x1, y3, cw, ch, copy["p3_k"], copy["p3_t"], copy["p3_sub"])
    amb_rows = [(r, True) for r in amb["ambiguous"]] + [(r, False) for r in amb["grounded"]]
    lx_c = x1 + 168
    cw_max = 232.0
    for idx, (r, is_amb) in enumerate(amb_rows):
        offset = 10 if idx >= len(amb["ambiguous"]) else 0
        ry = y3 + 96 + idx * 21 + offset
        if idx == len(amb["ambiguous"]):
            parts.append(f'<line class="ec-axis" x1="{x1 + 22}" y1="{ry - 6}" x2="{x1 + cw - 22}" y2="{ry - 6}" stroke-dasharray="3 3"/>')
        lbl = f'{r["term"]} ({r["en"]})' if is_en else r["term"]
        bw = cw_max * float(r["entropy"])
        cls = "ec-b-amb" if is_amb else "ec-b-grd"
        parts.append(f'<text class="ec-lbl" x="{x1 + 22}" y="{ry + 10}">{escape(lbl)}</text>')
        parts.append(f'<rect class="{cls}" x="{lx_c}" y="{ry + 1}" width="{bw:.1f}" height="12" rx="3"/>')
        spec_unit = " items" if is_en else "종"
        parts.append(f'<text class="ec-val" x="{lx_c + bw + 7:.1f}" y="{ry + 10}">H {r["entropy"]:.3f} · {r["specimens"]}{spec_unit}</text>')
    parts.append(f'<rect class="ec-b-amb" x="{lx_c}" y="{y3 + 74}" width="10" height="8" rx="2"/>')
    parts.append(f'<text class="ec-muted" x="{lx_c + 15}" y="{y3 + 82}">{escape(copy["p3_leg1"])}</text>')
    parts.append(f'<rect class="ec-b-grd" x="{lx_c + 114}" y="{y3 + 74}" width="10" height="8" rx="2"/>')
    parts.append(f'<text class="ec-muted" x="{lx_c + 129}" y="{y3 + 82}">{escape(copy["p3_leg2"])}</text>')
    parts.append(f'<text class="ec-foot" x="{x1 + 22}" y="{y3 + ch - 18}">{escape(copy["p3_foot"])}</text>')

    # ---- Panel D: QBC Committee Simulation ----
    _card(x2, y3, cw, ch, copy["p4_k"], copy["p4_t"], copy["p4_sub"], warn=True)
    sx, sy, sw, sh = x2 + 54, y3 + 98, 434.0, 198.0
    for tv in (0.75, 0.80, 0.85, 0.90, 0.95, 1.00):
        py = sy + sh * (1.0 - (tv - 0.72) / 0.29)
        parts.append(f'<line class="ec-grid" x1="{sx}" y1="{py:.1f}" x2="{sx + sw}" y2="{py:.1f}"/>')
        parts.append(f'<text class="ec-muted" x="{sx - 8}" y="{py + 3:.1f}" text-anchor="end">{tv:.2f}</text>')
    parts.append(f'<line class="ec-axis" x1="{sx}" y1="{sy + sh}" x2="{sx + sw}" y2="{sy + sh}"/>')
    for ci, cnum in enumerate(sim["clicks"]):
        px = sx + sw * (ci / 4.0)
        parts.append(f'<text class="ec-muted" x="{px:.1f}" y="{sy + sh + 15}" text-anchor="middle">Click {cnum}</text>')

    series_d = [
        (sim["single_facet"]["values"], "#b45309", "2.0", "5 3", copy["p4_c3"], 18),
        (sim["random_pair"]["values"], "#64748b", "2.0", "", copy["p4_c2"], -4),
        (sim["hypothesis_committee"]["values"], "#2563eb", "2.8", "", copy["p4_c1"], -8),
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

    lx_d = x2 + 22
    for color, dash, leg_lbl in (
        ("#2563eb", "", copy["p4_c1"]),
        ("#64748b", "", copy["p4_c2"]),
        ("#b45309", "4 2", copy["p4_c3"]),
    ):
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<line x1="{lx_d}" y1="{y3 + 80}" x2="{lx_d + 14}" y2="{y3 + 80}" stroke="{color}" stroke-width="2.4"{dash_attr}/>')
        parts.append(f'<text class="ec-muted" x="{lx_d + 19}" y="{y3 + 83}">{escape(leg_lbl)}</text>')
        lx_d += 24 + _text_width(leg_lbl, 9.5) + 12

    parts.append(f'<text class="ec-foot" x="{x2 + 22}" y="{y3 + ch - 18}">{escape(copy["p4_foot"])}</text>')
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
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="780" height="259" role="img" aria-label="{escape(aria)}">',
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
    """Render a 4-panel chart suite for Stage 1-3 ML/NLP & simulation experiments."""
    _validate_lang(lang)
    width = 1120
    height = 780
    sans, mono = _FONT_SANS, _FONT_MONO
    mrl = stats.get("mrl_adapter", DEFAULT_REPORT_STATS["mrl_adapter"])
    amb = stats.get("ambiguity_audit", DEFAULT_REPORT_STATS["ambiguity_audit"])
    sim = stats.get("committee_sim", DEFAULT_REPORT_STATS["committee_sim"])

    is_en = lang == "en"
    aria = (
        "Multimodal CMF Finetuning, Ambiguity Audit, and Hypothesis Committee Visual Charts"
        if is_en
        else "Multimodal CMF 파인튜닝 · 어휘 모호성 감사 · 가설 위원회 실험 시각화"
    )
    copy = {
        "p1_k": "01 · MATRYOSHKA ADAPTER",
        "p1_t": "Held-Out Participant Retrieval (23 Users · 828 Queries)" if is_en else "미지 참가자 홀드아웃 검색 (23명 · 828질의)",
        "p1_sub": "Trained on 66 users (2,376 pairs) · Val 23 · Tested on unseen 23 users" if is_en else "66명(2,376쌍) 학습 · 23명 검증 · 테스트 23명 set_macro 결과",
        "p1_leg1": "Top@5",
        "p1_leg2": "Top@10",
        "p1_foot": "Adapted 128d (8x smaller) beats frozen 1024d; BM25+Adapted RRF hits Top@10 85.65% (+4.87pp)" if is_en else "8배 압축한 128차원(67.1%)도 동결 1024d(63.1%) 추월 · BM25 결합 Top-10 85.65%",
        "p2_k": "02 · TRAINING DYNAMICS",
        "p2_t": "InfoNCE Loss vs. Held-Out Validation Top@5" if is_en else "대조 학습 손실(Loss) vs. 검증(Val) Top@5 변화",
        "p2_sub": "Small-N overfitting risk controlled via strict val early stopping at Epoch 2" if is_en else "소규모 데이터 과적합 방지를 위해 검증 최고점(Epoch 2) 가중치 선택",
        "p2_leg1": "Train Loss (Left)",
        "p2_leg2": "Val Top@5 (Right)",
        "p2_best": "Best Val Epoch 2: 61.92%" if is_en else "최적 Epoch 2 · 검증 61.92%",
        "p2_foot": "Train loss drops 4.06 -> 0.80, while Epoch 2 generalizes best on unseen users." if is_en else "Epoch 8 이후 학습 손실은 줄지만 검증 정확도는 하락 → 조기 종료 효과 실증",
        "p3_k": "03 · LEXICAL AMBIGUITY AUDIT",
        "p3_t": "Normalized Specimen Entropy Across 4,032 Responses" if is_en else "4,032건 응답 어휘 모호성 감사 (표준화 엔트로피 H)",
        "p3_sub": "Abstract sensory words scatter widely; concrete referents stay tightly grounded" if is_en else "추상 감성어는 시편 전반에 분산(오해 위험↑) · 물리 지시어는 소수 시편 집중",
        "p3_leg1": "Most Ambiguous" if is_en else "모호·분산 상위",
        "p3_leg2": "Most Grounded" if is_en else "물리 접지 상위",
        "p3_foot": "Motivates Track B Lexicon-Referent Bridge linking vague terms to anchors." if is_en else "Track B '어휘-지시대상 브리지'가 추상어를 우드·헤어라인 등 구체 시편과 연결하는 근거",
        "p4_k": "04 · OFFLINE SIMULATION (NOT HUMAN PILOT)",
        "p4_t": "QBC Hypothesis Committee Active Alignment (Clicks 1–5)" if is_en else "QBC 가설 위원회 능동 질문 일치율 (클릭 1–5)",
        "p4_sub": "182 physical clusters (127 train / 55 test) · 5 latent CMF personas" if is_en else "182 실물 클러스터(127/55) · 5개 가상 CMF 페르소나 구조속성 효용 기준",
        "p4_c1": "QBC Committee (0.8944)" if is_en else "가설 위원회 QBC (평균 .8944)",
        "p4_c2": "Random Pair (0.8284)" if is_en else "무작위 대비 (평균 .8284)",
        "p4_c3": "Single-Facet (0.7835)" if is_en else "단일 속성 휴리스틱 (평균 .7835)",
        "p4_foot": "Offline facet-utility simulation; human user pilot required before final claim." if is_en else "오프라인 시뮬레이션 수치로, 실제 디자이너 대상 인간 파일럿 검증이 후속 과제임",
    }

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{escape(aria)}">',
        f"<title>{escape(aria)}</title>",
        "<style>",
        "  .ec-bg { fill: #fafafa; }",
        "  .ec-card { fill: #ffffff; stroke: #e5e7eb; stroke-width: 1; }",
        "  .ec-grid { stroke: #f1f5f9; stroke-width: 1; }",
        "  .ec-axis { stroke: #cbd5e1; stroke-width: 1; }",
        f"  .ec-k {{ font: 700 9.5px {mono}; letter-spacing: 0.08em; fill: #2563eb; }}",
        f"  .ec-k-warn {{ fill: #b45309; }}",
        f"  .ec-h {{ font: 700 14px {sans}; fill: #0a0b0d; letter-spacing: -0.02em; }}",
        f"  .ec-sub {{ font: 500 10.5px {sans}; fill: #525866; }}",
        f"  .ec-lbl {{ font: 600 10.5px {sans}; fill: #1f242d; }}",
        f"  .ec-val {{ font: 700 10px {mono}; fill: #0a0b0d; }}",
        f"  .ec-muted {{ font: 500 9.5px {mono}; fill: #64748b; }}",
        f"  .ec-foot {{ font: 500 10px {sans}; fill: #525866; }}",
        "  .ec-b-top10 { fill: #dbeafe; }",
        "  .ec-b-top5 { fill: #2563eb; }",
        "  .ec-b-base10 { fill: #e2e8f0; }",
        "  .ec-b-base5 { fill: #64748b; }",
        "  .ec-b-win5 { fill: #0a0b0d; }",
        "  .ec-b-amb { fill: #dc2626; }",
        "  .ec-b-grd { fill: #15803d; }",
        "</style>",
        f'<rect class="ec-bg" x="0" y="0" width="{width}" height="{height}" rx="14"/>',
    ]

    def _card(x: float, y: float, w: float, h: float, k: str, title: str, sub: str, warn: bool = False) -> None:
        parts.append(f'<rect class="ec-card" x="{x}" y="{y}" width="{w}" height="{h}" rx="12"/>')
        k_cls = "ec-k ec-k-warn" if warn else "ec-k"
        parts.append(f'<text class="{k_cls}" x="{x + 22}" y="{y + 26}">{escape(k)}</text>')
        parts.append(f'<text class="ec-h" x="{x + 22}" y="{y + 46}">{escape(title)}</text>')
        parts.append(f'<text class="ec-sub" x="{x + 22}" y="{y + 63}">{escape(sub)}</text>')

    # ---- Panel A: Matryoshka Adapter Bars ----
    x1, y1, cw, ch = 24, 22, 526, 356
    _card(x1, y1, cw, ch, copy["p1_k"], copy["p1_t"], copy["p1_sub"])
    rows_a = [
        ("BM25 Raw", mrl["set_macro"]["bm25_raw"], False, False),
        ("Frozen BGE-M3 (1024d)", mrl["set_macro"]["frozen_bge_m3"], False, False),
        ("Adapted MRL 128d (8x)", mrl["set_macro"]["adapted_128d"], True, False),
        ("Adapted MRL 512d", mrl["set_macro"]["adapted_512d"], True, False),
        ("Adapted MRL 1024d", mrl["set_macro"]["adapted_1024d"], True, False),
        ("BM25 + Adapted RRF", mrl["set_macro"]["bm25_plus_adapted_rrf"], True, True),
    ]
    lx_bar = x1 + 168
    bw_max = 248.0
    for idx, (label, row, is_adapted, is_winner) in enumerate(rows_a):
        ry = y1 + 102 + idx * 36
        parts.append(f'<text class="ec-lbl" x="{x1 + 22}" y="{ry + 12}">{escape(label)}</text>')
        w10 = bw_max * (row["top10"] / 100.0)
        w5 = bw_max * (row["top5"] / 100.0)
        c10 = "ec-b-top10" if is_adapted else "ec-b-base10"
        c5 = "ec-b-win5" if is_winner else ("ec-b-top5" if is_adapted else "ec-b-base5")
        parts.append(f'<rect class="{c10}" x="{lx_bar}" y="{ry}" width="{w10:.1f}" height="15" rx="4"/>')
        parts.append(f'<rect class="{c5}" x="{lx_bar}" y="{ry + 2}" width="{w5:.1f}" height="11" rx="3"/>')
        parts.append(
            f'<text class="ec-val" x="{lx_bar + w10 + 8:.1f}" y="{ry + 12}">'
            f'{row["top5"]:.1f}% / {row["top10"]:.1f}%</text>'
        )
    parts.append(f'<rect class="ec-b-top5" x="{lx_bar}" y="{y1 + 78}" width="12" height="8" rx="2"/>')
    parts.append(f'<text class="ec-muted" x="{lx_bar + 17}" y="{y1 + 86}">{escape(copy["p1_leg1"])}</text>')
    parts.append(f'<rect class="ec-b-top10" x="{lx_bar + 74}" y="{y1 + 78}" width="12" height="8" rx="2"/>')
    parts.append(f'<text class="ec-muted" x="{lx_bar + 91}" y="{y1 + 86}">{escape(copy["p1_leg2"])}</text>')
    parts.append(f'<text class="ec-foot" x="{x1 + 22}" y="{y1 + ch - 18}">{escape(copy["p1_foot"])}</text>')

    # ---- Panel B: Learning Curve ----
    x2 = 570
    _card(x2, y1, cw, ch, copy["p2_k"], copy["p2_t"], copy["p2_sub"])
    gx, gy, gw, gh = x2 + 54, y1 + 98, 420.0, 200.0
    for pct in (52, 56, 60, 64):
        py = gy + gh * (1.0 - (pct - 52.0) / 13.0)
        parts.append(f'<line class="ec-grid" x1="{gx}" y1="{py:.1f}" x2="{gx + gw}" y2="{py:.1f}"/>')
        parts.append(f'<text class="ec-muted" x="{gx + gw + 6}" y="{py + 3:.1f}">{pct}%</text>')
    for lv in (1, 2, 3, 4):
        py = gy + gh * (1.0 - lv / 4.5)
        parts.append(f'<text class="ec-muted" x="{gx - 8}" y="{py + 3:.1f}" text-anchor="end">{lv}.0</text>')
    parts.append(f'<line class="ec-axis" x1="{gx}" y1="{gy + gh}" x2="{gx + gw}" y2="{gy + gh}"/>')

    hist = mrl["history"]
    loss_pts = []
    val_pts = []
    for h_row in hist:
        ep = h_row["epoch"]
        px = gx + gw * ((ep - 1) / 15.0)
        ly = gy + gh * (1.0 - h_row["loss"] / 4.5)
        vy = gy + gh * (1.0 - (h_row["val_top5"] - 52.0) / 13.0)
        loss_pts.append((ep, px, ly))
        val_pts.append((ep, px, vy, h_row["val_top5"]))
        if ep in (1, 2, 4, 8, 12, 16):
            parts.append(f'<text class="ec-muted" x="{px:.1f}" y="{gy + gh + 14}" text-anchor="middle">E{ep}</text>')

    loss_d = " ".join(("M" if i == 0 else "L") + f" {px:.1f} {py:.1f}" for i, (_, px, py) in enumerate(loss_pts))
    val_d = " ".join(("M" if i == 0 else "L") + f" {px:.1f} {py:.1f}" for i, (_, px, py, _) in enumerate(val_pts))
    best_x = gx + gw * (1.0 / 15.0)
    parts.append(f'<line x1="{best_x:.1f}" y1="{gy}" x2="{best_x:.1f}" y2="{gy + gh}" stroke="#15803d" stroke-width="1.4" stroke-dasharray="4 3"/>')
    parts.append(f'<path d="{loss_d}" fill="none" stroke="#94a3b8" stroke-width="1.8" stroke-dasharray="5 3"/>')
    parts.append(f'<path d="{val_d}" fill="none" stroke="#2563eb" stroke-width="2.5"/>')
    for ep, px, py, vpct in val_pts:
        fill = "#15803d" if ep == 2 else "#2563eb"
        r = "4.2" if ep == 2 else "2.8"
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r}" fill="{fill}"/>')
    parts.append(f'<rect x="{best_x + 8:.1f}" y="{gy + 4}" width="168" height="20" rx="10" fill="#ecfdf5" stroke="#15803d" stroke-width="0.8"/>')
    parts.append(f'<text class="ec-val" x="{best_x + 18:.1f}" y="{gy + 17.5}" style="fill:#15803d">{escape(copy["p2_best"])}</text>')
    parts.append(f'<line x1="{gx + gw - 246}" y1="{y1 + 83}" x2="{gx + gw - 228}" y2="{y1 + 83}" stroke="#94a3b8" stroke-width="1.8" stroke-dasharray="4 2"/>')
    parts.append(f'<text class="ec-muted" x="{gx + gw - 222}" y="{y1 + 86}">{escape(copy["p2_leg1"])}</text>')
    parts.append(f'<line x1="{gx + gw - 108}" y1="{y1 + 83}" x2="{gx + gw - 90}" y2="{y1 + 83}" stroke="#2563eb" stroke-width="2.5"/>')
    parts.append(f'<text class="ec-muted" x="{gx + gw - 84}" y="{y1 + 86}">{escape(copy["p2_leg2"])}</text>')
    parts.append(f'<text class="ec-foot" x="{x2 + 22}" y="{y1 + ch - 18}">{escape(copy["p2_foot"])}</text>')

    # ---- Panel C: Ambiguity Spectrum ----
    y3 = 398
    _card(x1, y3, cw, ch, copy["p3_k"], copy["p3_t"], copy["p3_sub"])
    amb_rows = [(r, True) for r in amb["ambiguous"]] + [(r, False) for r in amb["grounded"]]
    lx_c = x1 + 168
    cw_max = 232.0
    for idx, (r, is_amb) in enumerate(amb_rows):
        offset = 10 if idx >= len(amb["ambiguous"]) else 0
        ry = y3 + 96 + idx * 21 + offset
        if idx == len(amb["ambiguous"]):
            parts.append(f'<line class="ec-axis" x1="{x1 + 22}" y1="{ry - 6}" x2="{x1 + cw - 22}" y2="{ry - 6}" stroke-dasharray="3 3"/>')
        lbl = f'{r["term"]} ({r["en"]})' if is_en else r["term"]
        bw = cw_max * float(r["entropy"])
        cls = "ec-b-amb" if is_amb else "ec-b-grd"
        parts.append(f'<text class="ec-lbl" x="{x1 + 22}" y="{ry + 10}">{escape(lbl)}</text>')
        parts.append(f'<rect class="{cls}" x="{lx_c}" y="{ry + 1}" width="{bw:.1f}" height="12" rx="3"/>')
        spec_unit = " items" if is_en else "종"
        parts.append(f'<text class="ec-val" x="{lx_c + bw + 7:.1f}" y="{ry + 10}">H {r["entropy"]:.3f} · {r["specimens"]}{spec_unit}</text>')
    parts.append(f'<rect class="ec-b-amb" x="{lx_c}" y="{y3 + 74}" width="10" height="8" rx="2"/>')
    parts.append(f'<text class="ec-muted" x="{lx_c + 15}" y="{y3 + 82}">{escape(copy["p3_leg1"])}</text>')
    parts.append(f'<rect class="ec-b-grd" x="{lx_c + 114}" y="{y3 + 74}" width="10" height="8" rx="2"/>')
    parts.append(f'<text class="ec-muted" x="{lx_c + 129}" y="{y3 + 82}">{escape(copy["p3_leg2"])}</text>')
    parts.append(f'<text class="ec-foot" x="{x1 + 22}" y="{y3 + ch - 18}">{escape(copy["p3_foot"])}</text>')

    # ---- Panel D: QBC Committee Simulation ----
    _card(x2, y3, cw, ch, copy["p4_k"], copy["p4_t"], copy["p4_sub"], warn=True)
    sx, sy, sw, sh = x2 + 54, y3 + 98, 434.0, 198.0
    for tv in (0.75, 0.80, 0.85, 0.90, 0.95, 1.00):
        py = sy + sh * (1.0 - (tv - 0.72) / 0.29)
        parts.append(f'<line class="ec-grid" x1="{sx}" y1="{py:.1f}" x2="{sx + sw}" y2="{py:.1f}"/>')
        parts.append(f'<text class="ec-muted" x="{sx - 8}" y="{py + 3:.1f}" text-anchor="end">{tv:.2f}</text>')
    parts.append(f'<line class="ec-axis" x1="{sx}" y1="{sy + sh}" x2="{sx + sw}" y2="{sy + sh}"/>')
    for ci, cnum in enumerate(sim["clicks"]):
        px = sx + sw * (ci / 4.0)
        parts.append(f'<text class="ec-muted" x="{px:.1f}" y="{sy + sh + 15}" text-anchor="middle">Click {cnum}</text>')

    series_d = [
        (sim["single_facet"]["values"], "#b45309", "2.0", "5 3", copy["p4_c3"], 18),
        (sim["random_pair"]["values"], "#64748b", "2.0", "", copy["p4_c2"], -4),
        (sim["hypothesis_committee"]["values"], "#2563eb", "2.8", "", copy["p4_c1"], -8),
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

    lx_d = x2 + 22
    for color, dash, leg_lbl in (
        ("#2563eb", "", copy["p4_c1"]),
        ("#64748b", "", copy["p4_c2"]),
        ("#b45309", "4 2", copy["p4_c3"]),
    ):
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<line x1="{lx_d}" y1="{y3 + 80}" x2="{lx_d + 14}" y2="{y3 + 80}" stroke="{color}" stroke-width="2.4"{dash_attr}/>')
        parts.append(f'<text class="ec-muted" x="{lx_d + 19}" y="{y3 + 83}">{escape(leg_lbl)}</text>')
        lx_d += 24 + _text_width(leg_lbl, 9.5) + 12

    parts.append(f'<text class="ec-foot" x="{x2 + 22}" y="{y3 + ch - 18}">{escape(copy["p4_foot"])}</text>')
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
    arch_svg = render_architecture_svg(lang="ko")
    prior = stats["prior_confirmed"]
    m0 = stats["m0_bm25"]
    dense = stats.get("dense_lopo", DEFAULT_REPORT_STATS["dense_lopo"])
    cat = stats["catalog_2025"]
    neg = stats["negation_audit"]
    bge_gain = dense["bge_m3_rrf"]["top5"] - m0["set_macro_raw"]["top5"]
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
  h1, h2, p, figure {{ margin: 0; }}
  .masthead {{ padding-bottom: 1.9rem; margin-bottom: 1.9rem; border-bottom: 1px solid var(--line); }}
  .eyebrow {{ display: flex; flex-wrap: wrap; gap: .65rem; align-items: center; font: 600 .6875rem/1 var(--font-mono); letter-spacing: .16em; text-transform: uppercase; color: var(--stone); }}
  .eyebrow b {{ color: var(--slate); font-weight: 700; }}
  .eyebrow .sep {{ width: 22px; height: 1px; background: var(--stone-2); }}
  h1 {{ margin: 1rem 0 .85rem; font-size: clamp(1.6rem, 2.8vw, 2.2rem); line-height: 1.18; font-weight: 760; letter-spacing: -0.025em; max-width: 30ch; }}
  .lede {{ max-width: 74ch; color: var(--ink-2); font-size: .975rem; }}
  .chips {{ display: flex; flex-wrap: wrap; gap: .5rem; margin-top: 1.2rem; }}
  .chip {{ font: 600 .6875rem/1 var(--font-mono); letter-spacing: .06em; padding: .45rem .7rem; border: 1px solid var(--line); border-radius: 999px; background: var(--card); color: var(--stone); }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 1px; background: var(--line); border: 1px solid var(--line); border-radius: 10px; overflow: hidden; margin: 0 0 2.4rem; box-shadow: var(--shadow-lift); }}
  .kpi {{ position: relative; background: var(--card); padding: 1.25rem 1.3rem 1.3rem; }}
  .kpi::before {{ content: ""; position: absolute; left: 1.3rem; top: 0; width: 28px; height: 3px; background: var(--tone); }}
  .kpi .idx {{ font: 700 .6875rem/1 var(--font-mono); letter-spacing: .1em; color: var(--tone); }}
  .kpi .lbl {{ display: block; margin-top: .55rem; font-size: .78rem; font-weight: 600; color: var(--stone); }}
  .kpi .val {{ display: block; margin: .4rem 0 .3rem; font-size: 1.55rem; line-height: 1.15; font-weight: 760; letter-spacing: -0.025em; color: var(--ink); font-variant-numeric: tabular-nums; }}
  .kpi .val small {{ font-size: .62em; font-weight: 650; color: var(--stone); letter-spacing: 0; }}
  .kpi .sub {{ display: block; font-size: .78rem; color: var(--stone); }}
  .tone-sage {{ --tone: var(--sage); }} .tone-slate {{ --tone: var(--slate); }} .tone-clay {{ --tone: var(--clay); }} .tone-ochre {{ --tone: var(--ochre); }}
  section.panel {{ background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 1.5rem 1.6rem 1.6rem; margin-bottom: 1.4rem; box-shadow: var(--shadow-lift); }}
  .panel-head {{ display: grid; grid-template-columns: auto 1fr; gap: .9rem; align-items: baseline; padding-bottom: .95rem; margin-bottom: 1.1rem; border-bottom: 1px solid var(--line); }}
  .panel-head .num {{ font: 700 .75rem/1 var(--font-mono); color: var(--slate); letter-spacing: .06em; }}
  h2 {{ font-size: 1.0625rem; font-weight: 720; letter-spacing: -0.012em; }}
  .caption {{ margin-top: .2rem; font-size: .8125rem; color: var(--stone); }}
  .svg-wrap {{ overflow-x: auto; }}
  .svg-wrap svg {{ width: 100%; min-width: 720px; height: auto; display: block; }}
  table {{ width: 100%; border-collapse: collapse; font-size: .875rem; }}
  th, td {{ text-align: left; vertical-align: top; padding: .75rem .85rem; border-bottom: 1px solid var(--line); }}
  th {{ font: 600 .6875rem/1.2 var(--font-mono); letter-spacing: .12em; text-transform: uppercase; color: var(--stone); background: var(--paper); }}
  tbody tr:last-child td {{ border-bottom: 0; }}
  td strong {{ font-weight: 700; color: var(--ink); }}
  .table-wrap {{ overflow-x: auto; border: 1px solid var(--line); border-radius: 8px; margin-top: 1rem; }}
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
    <h1>Multimodal CMF 파이프라인 &amp; 정량 검증 종합 보고서</h1>
    <p class="lede">확정 선행 근거(<code>final/INDEX.md</code>), M0 BM25 → 동결 <code>BAAI/bge-m3</code> RRF LOPO 실측, 2025 신규 {cat['total']}종({cat['clusters']} 물리 클러스터) 감사, 그리고 Track A·B 로컬 스튜디오 고도화 결과를 한눈에 정리했습니다.</p>
    <div class="chips">
      <span class="chip">PRIOR · final/INDEX.md</span>
      <span class="chip">LOPO · BM25 + BGE-M3 RRF</span>
      <span class="chip">CATALOG · 190 → 182 CLUSTERS</span>
      <span class="chip">CSP · default-src 'none'</span>
    </div>
  </header>

  <div class="kpi-grid">
    <div class="kpi tone-sage">
      <span class="idx">01</span>
      <span class="lbl">확정 선행 시편 신호 (36개 세트 평균)</span>
      <span class="val">{prior['top5']:.1f}% <small>Top-5</small></span>
      <span class="sub">Top-1 {prior['top1']:.1f}% · AUC {prior['auc']:.1f}% (셔플 {prior['shuffle_top1']:.1f}%)</span>
    </div>
    <div class="kpi tone-slate">
      <span class="idx">02</span>
      <span class="lbl">동결 BGE-M3 + BM25 RRF (LOPO)</span>
      <span class="val">{dense['bge_m3_rrf']['top5']:.2f}% <small>Top-5</small></span>
      <span class="sub">원문 BM25 {m0['set_macro_raw']['top5']:.2f}% 대비 {bge_gain:+.2f}%p · Top-1 {dense['bge_m3_rrf']['top1']:.2f}%</span>
    </div>
    <div class="kpi tone-ochre">
      <span class="idx">03</span>
      <span class="lbl">2025 카탈로그 · 물리 클러스터</span>
      <span class="val">{cat['total']}<small>행</small> → {cat['clusters']}<small>실물</small></span>
      <span class="sub">검증사진 {cat['verified_photos']}장 · INPUT 검증 {cat['input_verified']}건 (격리 {isolated}건)</span>
    </div>
    <div class="kpi tone-clay">
      <span class="idx">04</span>
      <span class="lbl">부정어 감사 &amp; 단일속성 대비쌍</span>
      <span class="val">{neg['before_cold_in_top5']}/5 → {neg['after_cold_in_top5']}/5</span>
      <span class="sub">Top-5 냉감 오답 {neg['after_cold_in_top5']}건 · 단일속성 대비쌍 {neg['contrast_after_single_focus']}/3</span>
    </div>
  </div>

  <section class="panel">
    <div class="panel-head"><span class="num">01</span><div><h2>전체 파이프라인 한눈에 보기 (Track A · Track B)</h2><p class="caption">감성 브리프 입력 → 부정어·클러스터 정제 → 하이브리드 RRF → 개인 의도 스튜디오 / 팀 공동 기준 스튜디오</p></div></div>
    <figure class="svg-wrap">{pipeline_svg}</figure>
  </section>

  <section class="panel">
    <div class="panel-head"><span class="num">02</span><div><h2>정량 베이스라인 · Dense RRF LOPO 실측 · 2025 카탈로그 검수</h2><p class="caption">선행 확정 신호 · 112명 4,032질의 set_macro LOPO · 2025 신규 190종 감사</p></div></div>
    <figure class="svg-wrap">{charts_svg}</figure>
    <div style="margin-top:1.4rem"></div>
    <figure class="svg-wrap">{exp_charts_svg}</figure>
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
        <tr><td><strong><code>BM25 + BAAI/bge-m3</code> (RRF k=60)</strong></td><td><strong>{dense['bge_m3_rrf']['dim']}</strong></td><td><strong>{dense['bge_m3_rrf']['top1']:.2f}%</strong></td><td><strong>{dense['bge_m3_rrf']['top5']:.2f}%</strong></td><td><strong>{dense['bge_m3_rrf']['top10']:.2f}%</strong></td><td><strong>{dense['bge_m3_rrf']['mrr']:.4f}</strong></td><td><strong>{dense['bge_m3_rrf']['ndcg10']:.4f}</strong></td></tr>
      </tbody>
    </table>
    </div>
  </section>

  <section class="panel">
    <div class="panel-head"><span class="num">03</span><div><h2>시스템 아키텍처 및 프라이버시 경계</h2><p class="caption">데이터 자산 분리 → 검색·어댑터 → 상태·텔레메트리(0o600) → Track A·B 스튜디오</p></div></div>
    <figure class="svg-wrap">{arch_svg}</figure>
  </section>

  <section class="panel">
    <div class="panel-head"><span class="num">04</span><div><h2>주요 감사 수정 및 Stage 1–3 고도화 요약</h2><p class="caption">실데이터 검증과 코드 경화를 통해 해소한 핵심 결함</p></div></div>
    <div class="table-wrap">
    <table>
      <thead>
        <tr><th>영역</th><th>개선 전 한계</th><th>구현 및 검증 결과</th></tr>
      </thead>
      <tbody>
        <tr>
          <td><strong>한국어 부정어 &amp; 중복 클러스터</strong><br><span class="pill clay">Retrieval</span></td>
          <td>부정어 역전(Top-5 냉감 오답 {neg['before_cold_in_top5']}/5) 및 카테고리 간 중복 시편 8쌍이 검색·대비쌍에 동시 노출.</td>
          <td><code>parse_negated_clauses()</code> + 2자 이하 토큰 경계 매칭으로 오답 <strong>{neg['after_cold_in_top5']}/5</strong>, <code>physical_cluster_id</code>로 <strong>190 → {cat['clusters']} 실물</strong> 중복 제거.</td>
        </tr>
        <tr>
          <td><strong>단일속성 대비 → 원클릭 필터</strong><br><span class="pill slate">Track A</span></td>
          <td>장문 서술 차이로 단일속성 대비쌍이 {neg['contrast_before_single_focus']}/3건이었고, 가설 승인 후 필터 반영이 수동이었음.</td>
          <td>구조속성 우선 비교로 <strong>{neg['contrast_after_single_focus']}/3</strong> 달성, 공개 가설에서 <code>apply_pair_facet</code> 원클릭 반영 및 경계선 미공개 전이 쌍 자동 추출.</td>
        </tr>
        <tr>
          <td><strong>멀티 기기 블라인드 &amp; 의미 진단</strong><br><span class="pill sage">Track B</span></td>
          <td>단일 브라우저 수동 전환 의존, 어휘 Jaccard만으로는 유의어(<code>차분한 무광</code> vs <code>정적인 매트</code>) 미탐지.</td>
          <td>구성원별 토큰 링크·<code>403</code> 격리·4초 동기화, <code>BGE-M3</code> 유사도(<code>{neg['semantic_synonym_sim']:.2f}</code> vs 반대 <code>{neg['semantic_opposite_range']}</code>) 자동 연동 및 <code>auto_constraint_audit</code>.</td>
        </tr>
        <tr>
          <td><strong>파일럿 엄격성 &amp; 오프라인 Dense</strong><br><span class="pill ochre">Evaluation</span></td>
          <td>실험 중 조건 변경 위험 및 로컬 Dense 실측 부재.</td>
          <td><code>--study-lock</code> 서버 잠금, <code>cmf.analyze_sessions</code> 익명 집계, Apple M3 Pro MPS <code>BGE-M3 + BM25 RRF</code> LOPO <strong>Top-5 {dense['bge_m3_rrf']['top5']:.2f}%</strong> 실측.</td>
        </tr>
      </tbody>
    </table>
    </div>
  </section>

  <section class="panel">
    <div class="panel-head"><span class="num">05</span><div><h2>실행 명령 빠른 안내</h2><p class="caption">모든 명령은 저장소 루트에서 실행</p></div></div>
    <div class="table-wrap">
    <table>
      <thead><tr><th>목적</th><th>명령 (저장소 루트)</th></tr></thead>
      <tbody>
        <tr><td>로컬 웹 스튜디오 기본 실행 (Stdlib)</td><td><code>python3 -m cmf.webapp --open</code></td></tr>
        <tr><td>BGE-M3 하이브리드 검색 + Track B 의미 진단 동시 연동</td><td><code>python -m cmf.webapp --open --embedding-cache "bge=$HOME/Desktop/CMF-private/cache/embeddings/catalog-bge-m3-text.json"</code></td></tr>
        <tr><td>파일럿 실험 조건 잠금 모드</td><td><code>python3 -m cmf.webapp --study-lock --open</code></td></tr>
        <tr><td>독립 질의 벤치마크 &amp; 파일럿 집계</td><td><code>python3 -m cmf.benchmark --queries &lt;independent_queries.jsonl&gt;</code> · <code>python3 -m cmf.analyze_sessions</code></td></tr>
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
            svg_dir = args.svg_dir.expanduser()
            svg_dir.mkdir(parents=True, exist_ok=True)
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
                (svg_dir / "architecture-overview.svg").write_text(
                    render_architecture_svg(lang="ko"), encoding="utf-8"
                )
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
                (svg_dir / "architecture-overview-en.svg").write_text(
                    render_architecture_svg(lang="en"), encoding="utf-8"
                )
        if args.html is not None:
            written = write_visual_html_report(args.html, stats)
            print(f"Visual report written to {written}")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
