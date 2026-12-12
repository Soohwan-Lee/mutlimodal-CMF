"""Generate reproducible SVG charts and private offline visual HTML reports."""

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
        "set_macro_raw": {"top1": 23.90, "top5": 53.12, "top10": 70.51, "mrr": 0.382},
        "set_macro_expanded": {"top1": 23.32, "top5": 51.91, "top10": 69.09, "mrr": 0.376},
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
        "search_latency_ms": 46.0,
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


def render_benchmark_charts_svg(
    stats: Mapping[str, Any] = DEFAULT_REPORT_STATS, *, lang: str = "ko"
) -> str:
    """Render a publication-grade 3-panel SVG of empirical baselines and the 2025 catalog audit."""
    _validate_lang(lang)
    prior = stats["prior_confirmed"]
    m0 = stats["m0_bm25"]
    cat = stats["catalog_2025"]
    err = m0["errors"]

    panel_w = 340
    gap = 20
    pad = 20
    width = panel_w * 3 + gap * 4
    height = 430
    panel_top = 18
    panel_h = height - 36
    inner_w = panel_w - pad * 2

    raw_top5 = m0["set_macro_raw"]["top5"]
    exp_top5 = m0["set_macro_expanded"]["top5"]
    delta_top5 = exp_top5 - raw_top5
    unlinked = cat["input_missing"] + cat["input_unmatched"]
    isolated = cat["total"] - cat["input_verified"]
    total = cat["total"]

    if lang == "en":
        copy = {
            "aria": "Multimodal CMF empirical baselines and 2025 catalog audit",
            "p1_title": "Confirmed Prior Signal",
            "p1_sub": "openai-3-large · 36-item set mean",
            "p1_rows": ("Discrimination AUC", "Top-5 hit", "Top-1 hit"),
            "leg_model": "openai-3-large",
            "leg_shuffle": "Label shuffle",
            "p1_foot1": "Top-1 by n responses: 1 → 10.8% · 10 → 64.5%",
            "p1_foot2": "Keyword-reduced set gap: .041 → .023",
            "p2_title": f"M0 Text LOPO ({m0['participants']} · {m0['queries']:,} queries)",
            "p2_sub": f"Raw BM25 {raw_top5:.2f}% vs. expanded {exp_top5:.2f}% ({delta_top5:+.2f}pp)",
            "leg_raw": "Raw BM25",
            "leg_exp": f"Expanded (-{err['dropped_top5']} drop / +{err['gained_top5']} gain)",
            "p2_err_heading": f"Top-5 dropped query traits (n={err['dropped_top5']})",
            "p2_err_rows": ("Comparison", "Mat./Color", "Negation"),
            "p2_foot": "Δ = expanded − raw Top-5 (pp) · set_macro",
            "p3_title": f"2025 Catalog Audit ({total} specimens)",
            "p3_sub": "Kept separate from the prior 180-item corpus",
            "p3_cats": ("Appliance", "Beauty", "Living"),
            "p3_b1": "Affective Text & Verified Photos",
            "p3_b1_cap": f"{total} affective texts · {cat['verified_photos']}/{total} verified photos",
            "p3_b2": "INPUT Code Join",
            "p3_b2_segs": ("Verified", "Conflict", "Unlinked"),
            "p3_b3": "Duplicate-Cluster Split",
            "p3_b3_val": f"{cat['clusters']} clusters",
            "p3_b3_cap": "Cluster-level train / val / test assignment",
            "p3_foot1": f"{cat['duplicate_clusters']} duplicate pairs (SHA-256) in one split",
            "p3_foot2": f"{isolated} unverified rows isolated from INPUT join",
        }
    else:
        copy = {
            "aria": "CMF 정량 평가 및 데이터 검수 차트",
            "p1_title": "확정 선행 신호",
            "p1_sub": "openai-3-large · 36개 세트 평균",
            "p1_rows": ("판별 AUC", "Top-5 적중", "Top-1 적중"),
            "leg_model": "openai-3-large",
            "leg_shuffle": "라벨 셔플 대조",
            "p1_foot1": "응답 수별 Top-1: 1명 10.8% → 10명 64.5%",
            "p1_foot2": "키워드 축약 시 세트 Gap: .041 → .023",
            "p2_title": f"M0 텍스트 LOPO ({m0['participants']}명 · {m0['queries']:,}질의)",
            "p2_sub": f"원문 BM25 {raw_top5:.2f}% vs 자동 확장 {exp_top5:.2f}% ({delta_top5:+.2f}%p)",
            "leg_raw": "원문 BM25",
            "leg_exp": f"자동 확장 (-{err['dropped_top5']} 이탈 / +{err['gained_top5']} 진입)",
            "p2_err_heading": f"Top-5 이탈 질의({err['dropped_top5']}건) 언어 특성 비중",
            "p2_err_rows": ("비교 표현", "소재/색상", "부정 표현"),
            "p2_foot": "Δ = 자동 확장 − 원문 Top-5 (%p) · set_macro",
            "p3_title": f"2025 신규 카탈로그 검수 ({total}종)",
            "p3_sub": "기존 180종 응답 코퍼스와 분리된 신규 세트",
            "p3_cats": ("가전", "뷰티", "생활"),
            "p3_b1": "감성 원문 & 검증 사진",
            "p3_b1_cap": f"감성 원문 {total}건 · 검증 사진 {cat['verified_photos']}/{total}",
            "p3_b2": "INPUT 코드 조인",
            "p3_b2_segs": ("일치", "상충", "미연결"),
            "p3_b3": "중복 클러스터 분할",
            "p3_b3_val": f"{cat['clusters']} 클러스터",
            "p3_b3_cap": "클러스터 단위 train / val / test 배정",
            "p3_foot1": f"복제 시편 {cat['duplicate_clusters']}쌍(코드/사진 SHA-256) 동일 분할 배정",
            "p3_foot2": f"코드 미검증 {isolated}건은 INPUT 속성 조인 격리",
        }

    sans, mono = _FONT_SANS, _FONT_MONO
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="780" height="305" role="img" aria-label="{escape(copy["aria"])}">',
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
        f"  .cb-label {{ font: 600 11px {sans}; fill: {_C['ink_2']}; }}",
        f"  .cb-legend {{ font: 500 10.5px {sans}; fill: {_C['stone']}; }}",
        f"  .cb-val {{ font: 700 11px {mono}; fill: {_C['ink']}; font-variant-numeric: tabular-nums; }}",
        f"  .cb-val-mute {{ font: 600 9.5px {mono}; fill: {_C['stone_2']}; font-variant-numeric: tabular-nums; }}",
        f"  .cb-axis {{ font: 500 9px {mono}; fill: {_C['stone_2']}; font-variant-numeric: tabular-nums; }}",
        f"  .cb-tag {{ font: 700 8.5px {mono}; font-variant-numeric: tabular-nums; paint-order: stroke; stroke: {_C['card']}; stroke-width: 3px; stroke-linejoin: round; }}",
        f"  .cb-seg {{ font: 700 9px {mono}; fill: {_C['card']}; }}",
        f"  .cb-grid {{ stroke: {_C['grid']}; stroke-width: 1; stroke-dasharray: 2 3; }}",
        f"  .cb-axisline {{ stroke: {_C['axis']}; stroke-width: 1; }}",
        f"  .cb-track {{ fill: {_C['paper']}; }}",
        f"  .cb-note {{ fill: {_C['paper']}; }}",
        f"  .cb-note-bar {{ fill: {_C['stone_2']}; }}",
        f"  .cb-foot {{ font: 500 10px {sans}; fill: {_C['ink_2']}; }}",
        f"  .cb-slate {{ fill: {_C['slate']}; }}",
        f"  .cb-sage {{ fill: {_C['sage']}; }}",
        f"  .cb-clay {{ fill: {_C['clay']}; }}",
        f"  .cb-ochre {{ fill: {_C['ochre']}; }}",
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
            cursor += 14 + _text_width(text, 10.5) + 14

    def note(x: int, lines: Sequence[str]) -> None:
        parts.append(f'<rect class="cb-note" x="{x + pad}" y="340" width="{inner_w}" height="54" rx="6"/>')
        parts.append(f'<rect class="cb-note-bar" x="{x + pad + 10}" y="350" width="2" height="34" rx="1"/>')
        for i, line in enumerate(lines):
            parts.append(f'<text class="cb-foot" x="{x + pad + 20}" y="{363 + i * 18}">{escape(line)}</text>')

    # Panel 01 — prior confirmed signal vs. label-shuffle control
    x1 = gap
    panel(1, x1, "PRIOR · CONFIRMED", copy["p1_title"], copy["p1_sub"])
    legend(x1 + pad, 115, [("cb-sage", copy["leg_model"]), ("cb-shuffle", copy["leg_shuffle"])])
    track_x = x1 + pad
    track_w = 210
    value_x = track_x + track_w + 12
    bar_rows = [
        (copy["p1_rows"][0], prior["auc"], prior["shuffle_auc"]),
        (copy["p1_rows"][1], prior["top5"], prior["shuffle_top5"]),
        (copy["p1_rows"][2], prior["top1"], prior["shuffle_top1"]),
    ]
    for idx, (label, actual, shuffle) in enumerate(bar_rows):
        rt = 132 + idx * 60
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
        parts.append(f'<text class="cb-axis" x="{gx:.1f}" y="316" text-anchor="middle">{tick}</text>')
    note(x1, (copy["p1_foot1"], copy["p1_foot2"]))

    # Panel 02 — M0 BM25 per-set Top-5 and dropped-query traits
    x2 = x1 + panel_w + gap
    panel(2, x2, "M0 · TEXT BASELINE", copy["p2_title"], copy["p2_sub"])
    legend(x2 + pad, 115, [("cb-slate", copy["leg_raw"]), ("cb-clay", copy["leg_exp"])])
    chart_l = x2 + 52
    chart_r = x2 + panel_w - pad
    base_y = 252
    chart_h = 114
    scale_max = 75.0
    for pct in (25, 50, 75):
        gy = base_y - chart_h * pct / scale_max
        parts.append(f'<line class="cb-grid" x1="{chart_l - 4}" y1="{gy:.1f}" x2="{chart_r}" y2="{gy:.1f}"/>')
    for pct in (0, 25, 50, 75):
        gy = base_y - chart_h * pct / scale_max
        parts.append(f'<text class="cb-axis" x="{chart_l - 10}" y="{gy + 3:.1f}" text-anchor="end">{pct}%</text>')
    group_w = (chart_r - chart_l) / 5.0
    for idx, set_id in enumerate(("A", "B", "C", "D", "E")):
        cx = chart_l + group_w * (idx + 0.5)
        raw_v = m0["by_set_top5"][set_id]["raw"]
        exp_v = m0["by_set_top5"][set_id]["expanded"]
        rh = chart_h * (raw_v / scale_max)
        eh = chart_h * (exp_v / scale_max)
        parts.append(f'<rect class="cb-slate" x="{cx - 17:.1f}" y="{base_y - rh:.1f}" width="16" height="{rh:.1f}" rx="2"/>')
        parts.append(f'<rect class="cb-clay" x="{cx + 1:.1f}" y="{base_y - eh:.1f}" width="16" height="{eh:.1f}" rx="2"/>')
        top = base_y - max(rh, eh)
        parts.append(f'<text class="cb-tag cb-slate" x="{cx:.1f}" y="{top - 15:.1f}" text-anchor="middle">{raw_v:.2f}</text>')
        parts.append(f'<text class="cb-tag cb-clay" x="{cx:.1f}" y="{top - 5:.1f}" text-anchor="middle">{exp_v:.2f}</text>')
        parts.append(f'<text class="cb-label" x="{cx:.1f}" y="{base_y + 16}" text-anchor="middle">{set_id}</text>')
        delta = exp_v - raw_v
        delta_cls = "cb-sage" if delta >= 0 else "cb-clay"
        parts.append(f'<text class="cb-tag {delta_cls}" x="{cx:.1f}" y="{base_y + 29}" text-anchor="middle">{delta:+.2f}</text>')
    parts.append(f'<line class="cb-axisline" x1="{chart_l - 4}" y1="{base_y}" x2="{chart_r}" y2="{base_y}"/>')

    parts.append(f'<text class="cb-label" x="{x2 + pad}" y="306">{escape(copy["p2_err_heading"])}</text>')
    err_rows = [
        (copy["p2_err_rows"][0], err["dropped_comparison_pct"], "cb-ochre"),
        (copy["p2_err_rows"][1], err["dropped_material_color_pct"], "cb-slate"),
        (copy["p2_err_rows"][2], err["dropped_negation_pct"], "cb-clay"),
    ]
    err_track_x = x2 + 100
    err_track_w = 168
    for idx, (lbl, pct, cls) in enumerate(err_rows):
        ey = 318 + idx * 22
        ew = err_track_w * (pct / 100.0)
        parts.append(f'<text class="cb-legend" x="{x2 + pad}" y="{ey + 9.5}">{escape(lbl)}</text>')
        parts.append(f'<rect class="cb-track" x="{err_track_x}" y="{ey}" width="{err_track_w}" height="11" rx="2"/>')
        parts.append(f'<rect class="{cls}" x="{err_track_x}" y="{ey}" width="{ew:.1f}" height="11" rx="2"/>')
        parts.append(f'<text class="cb-val" x="{err_track_x + err_track_w + 10}" y="{ey + 9.5}">{pct:.1f}%</text>')
    parts.append(f'<text class="cb-sub" x="{x2 + pad}" y="396">{escape(copy["p2_foot"])}</text>')

    # Panel 03 — 2025 catalog audit, INPUT join, and duplicate-cluster split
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

    hb = 118
    block_head(hb, copy["p3_b1"], f"{cat['verified_photos']}/{total}")
    stacked(hb + 9, [(n, "cb-sage", f"{name} {n}") for name, n in zip(cat_names, cat_counts)])
    parts.append(f'<text class="cb-legend" x="{x3 + pad}" y="{hb + 46}">{escape(copy["p3_b1_cap"])}</text>')

    hb = 192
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

    hb = 266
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
    height = 360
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
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="780" height="251" role="img" aria-label="{escape(aria)}">',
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
        (295, "02", "RETRIEVAL & EVALUATION"),
        (590, "03", "STATE & TELEMETRY"),
        (860, "04", "STUDIOS"),
    ]
    for cx, num, label in columns:
        parts.append(f'<text class="ca-col-num" x="{cx}" y="22">{num}</text>')
        parts.append(f'<text class="ca-col" x="{cx + 20}" y="22">{escape(label)}</text>')

    if lang == "en":
        nodes = [
            ("neutral", 24, 34, 225, 128, "DATA ASSET A (PRIVATE)", "2025 Catalog & Workbook", ["190 texts + 190 verified photos", "INPUT verified 172 / isolated 18", "cmf.evidence · cmf.workbook"], False),
            ("neutral", 24, 194, 225, 130, "DATA ASSET B (SEPARATE)", "Prior Response Corpus", ["180 items (A–E) x 112 = 4,032", "Equal set weight set_macro", "cmf.splits · cmf.evaluation"], False),
            ("slate", 295, 34, 250, 148, "SEARCH & DIAGNOSTIC CORE", "Negation · RRF · Contrasts", ["Korean negation clause demotion", "RRF (raw BM25 + verified facets)", "Single-facet diagnostic pairs", "cmf.retrieval · register_ranker"], False),
            ("ochre", 295, 204, 250, 120, "BENCHMARK & M3 HOOKS", "Independent Query Eval", ["cmf.benchmark (Recall@20, nDCG@5)", "avoid_violation@5 · p50/p95 ms", "EmbeddingGemma 2 / Ollama hook"], False),
            ("neutral", 590, 34, 225, 290, "STATE & M2 TELEMETRY", "Sessions · Privacy · Logs", ["Outside-repo 0o600 storage", "*.state.json + *.events.jsonl", "Exposure & approval telemetry", "Ind undo stack & transfer eval", "Grp blind lock before reveal", "Peer Brier · versioned rules", "independent_queries.jsonl"], False),
            ("sage", 860, 34, 236, 136, "TRACK A · WEB STUDIO", "Ind · Intent Studio", ["Hypothesis blind until 1st pick", "Photo pin (x,y) · evidence modal", "Card order lock · .md/.json brief"], True),
            ("sage", 860, 188, 236, 136, "TRACK B · WEB STUDIO", "Grp · Shared Criteria", ["Blind submit → group reveal", "2x2 mismatch · AI draft → approve", "Rule-breakers & blind transfer"], True),
        ]
        legend_items = ("Data & event flow", "M3 evaluation hook · ranker registry")
    else:
        nodes = [
            ("neutral", 24, 34, 225, 128, "DATA ASSET A (PRIVATE)", "2025 카탈로그 · 워크북", ["190종 감성원문 + 190 검증사진", "INPUT 코드검증 172 / 격리 18", "cmf.evidence · cmf.workbook"], False),
            ("neutral", 24, 194, 225, 130, "DATA ASSET B (SEPARATE)", "선행 응답 코퍼스", ["180종(A–E) × 112명 = 4,032건", "세트 동일가중 set_macro", "cmf.splits · cmf.evaluation"], False),
            ("slate", 295, 34, 250, 148, "SEARCH & DIAGNOSTIC CORE", "부정어 분리 · RRF · 대비쌍", ["한국어 부정어 자동 분리/감점", "RRF(원문 BM25 + 검증속성)", "구조속성 1개 집중 대비쌍 선택", "cmf.retrieval · register_ranker"], False),
            ("ochre", 295, 204, 250, 120, "BENCHMARK & M3 HOOKS", "독립 질의 평가 · 멀티모달", ["cmf.benchmark (Recall@20, nDCG@5)", "avoid_violation@5 · 지연 p50/p95", "EmbeddingGemma 2 / Ollama 대비"], False),
            ("neutral", 590, 34, 225, 290, "STATE & M2 TELEMETRY", "세션 · 프라이버시 · 로그", ["cmf.sessions (저장소 밖 0o600)", "*.state.json + *.events.jsonl", "인과/노출순서/승인상태 기록", "개인 Undo 스택 & 전이 검증", "팀 동시공개 전 응답 격리", "상호예측 Brier · 규칙버전 v+1", "독립 질의 independent_queries"], False),
            ("sage", 860, 34, 236, 136, "TRACK A · WEB STUDIO", "Ind · 개인 의도 스튜디오", ["가설 공개 잠금 (첫 선택 후 공개)", "사진 포커스 핀 (x,y) · 근거 모달", "카드 순서 고정 · 브리프 .md/.json"], True),
            ("sage", 860, 188, 236, 136, "TRACK B · WEB STUDIO", "Grp · 팀 공동 기준 스튜디오", ["비공개 제출 → 동시 공개", "2×2 불일치 진단 · AI 초안→승인", "규칙 경계 반례 · 블라인드 독립심사"], True),
        ]
        legend_items = ("데이터 · 이벤트 흐름", "M3 평가 훅 · 랭커 등록 (register_ranker)")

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

    # Privacy pill anchored at the base of the State & Telemetry card.
    pill_text = "0o600 · OUTSIDE REPO"
    pill_w = 140
    parts.append(f'<rect class="ca-pill" x="604" y="290" width="{pill_w}" height="20" rx="10"/>')
    parts.append(f'<text class="ca-pill-t" x="{604 + pill_w / 2:.1f}" y="303" text-anchor="middle">{escape(pill_text)}</text>')

    arrows = [
        ("flow", 249, 98, 292, 98),
        ("flow", 249, 259, 292, 259),
        ("flow", 545, 108, 587, 108),
        ("hook", 545, 264, 587, 264),
        ("flow", 815, 102, 857, 102),
        ("flow", 815, 256, 857, 256),
        ("hook", 420, 184, 420, 201),
    ]
    for kind, ax1, ay1, ax2, ay2 in arrows:
        parts.append(f'<circle class="ca-dot-{kind}" cx="{ax1}" cy="{ay1}" r="2.4"/>')
        parts.append(f'<path class="ca-{kind}" d="M {ax1} {ay1} L {ax2} {ay2}"/>')

    lx = 24.0
    ly = 346
    for kind, label in zip(("flow", "hook"), legend_items):
        parts.append(f'<line class="ca-{kind}-key" x1="{lx:.1f}" y1="{ly - 3.5}" x2="{lx + 22:.1f}" y2="{ly - 3.5}"/>')
        parts.append(f'<text class="ca-legend" x="{lx + 30:.1f}" y="{ly}">{escape(label)}</text>')
        lx += 30 + _text_width(label, 9.5) + 28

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

    charts_svg = render_benchmark_charts_svg(stats)
    arch_svg = render_architecture_svg()
    prior = stats["prior_confirmed"]
    m0 = stats["m0_bm25"]
    cat = stats["catalog_2025"]
    neg = stats["negation_audit"]
    m0_delta = m0["set_macro_expanded"]["top5"] - m0["set_macro_raw"]["top5"]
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
  .lede {{ max-width: 72ch; color: var(--ink-2); font-size: .975rem; }}
  .chips {{ display: flex; flex-wrap: wrap; gap: .5rem; margin-top: 1.2rem; }}
  .chip {{ font: 600 .6875rem/1 var(--font-mono); letter-spacing: .06em; padding: .45rem .7rem; border: 1px solid var(--line); border-radius: 999px; background: var(--card); color: var(--stone); }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 1px; background: var(--line); border: 1px solid var(--line); border-radius: 10px; overflow: hidden; margin: 0 0 2.4rem; box-shadow: var(--shadow-lift); }}
  .kpi {{ position: relative; background: var(--card); padding: 1.25rem 1.3rem 1.3rem; }}
  .kpi::before {{ content: ""; position: absolute; left: 1.3rem; top: 0; width: 28px; height: 3px; background: var(--tone); }}
  .kpi .idx {{ font: 700 .6875rem/1 var(--font-mono); letter-spacing: .1em; color: var(--tone); }}
  .kpi .lbl {{ display: block; margin-top: .55rem; font-size: .78rem; font-weight: 600; color: var(--stone); }}
  .kpi .val {{ display: block; margin: .4rem 0 .3rem; font-size: 1.65rem; line-height: 1.15; font-weight: 760; letter-spacing: -0.025em; color: var(--ink); font-variant-numeric: tabular-nums; }}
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
  .table-wrap {{ overflow-x: auto; border: 1px solid var(--line); border-radius: 8px; }}
  .pill {{ display: inline-block; margin-top: .4rem; padding: .2rem .55rem; border-radius: 999px; font: 700 .6875rem/1.2 var(--font-mono); letter-spacing: .04em; }}
  .pill.sage {{ background: var(--sage-tint); color: var(--sage); }}
  .pill.clay {{ background: var(--clay-tint); color: var(--clay); }}
  .pill.slate {{ background: var(--slate-tint); color: var(--slate); }}
  code {{ font-family: var(--font-mono); background: var(--paper); padding: .08rem .35rem; border-radius: 3px; font-size: .84em; color: var(--ink-2); }}
  footer {{ margin-top: 2.2rem; padding-top: 1.2rem; border-top: 1px solid var(--line); font: 500 .6875rem/1.6 var(--font-mono); letter-spacing: .06em; color: var(--stone-2); }}
</style>
</head>
<body>
<main>
  <header class="masthead">
    <div class="eyebrow"><b>CMF</b><span class="sep"></span><span>Verification &amp; System Report</span><span class="sep"></span><span>Offline · Private</span></div>
    <h1>Multimodal CMF 연구 리셋 &amp; 로컬 스튜디오 종합 보고서</h1>
    <p class="lede">확정 정량 근거(<code>final/INDEX.md</code>), M0 텍스트 베이스라인, 2025 신규 {cat['total']}종 카탈로그 감사, 심층 감사 결함 수정 및 로컬 웹 스튜디오(Track A·B) 구현 결과를 한 화면에 정리했습니다.</p>
    <div class="chips">
      <span class="chip">PRIOR · final/INDEX.md</span>
      <span class="chip">M0 · LOPO set_macro</span>
      <span class="chip">CATALOG · 2025 AUDIT</span>
      <span class="chip">CSP · default-src 'none'</span>
    </div>
  </header>

  <div class="kpi-grid">
    <div class="kpi tone-sage">
      <span class="idx">01</span>
      <span class="lbl">확정 선행 시편 신호 (36개 세트 평균)</span>
      <span class="val">{prior['top5']:.1f}% <small>Top-5</small></span>
      <span class="sub">Top-1 {prior['top1']:.1f}% · AUC {prior['auc']:.1f}% (라벨 셔플 {prior['shuffle_top1']:.1f}%)</span>
    </div>
    <div class="kpi tone-slate">
      <span class="idx">02</span>
      <span class="lbl">M0 텍스트 LOPO (set_macro)</span>
      <span class="val">{m0['set_macro_raw']['top5']:.2f}% <small>Top-5</small></span>
      <span class="sub">원문 Top-1 {m0['set_macro_raw']['top1']:.2f}% · 자동확장 {m0['set_macro_expanded']['top5']:.2f}% ({m0_delta:+.2f}%p)</span>
    </div>
    <div class="kpi tone-ochre">
      <span class="idx">03</span>
      <span class="lbl">2025 신규 카탈로그 · 사진 검증</span>
      <span class="val">{cat['total']}<small>종</small> · {cat['verified_photos']}<small>사진</small></span>
      <span class="sub">INPUT 코드검증 {cat['input_verified']}건 (상충·미연결 {isolated}건 격리)</span>
    </div>
    <div class="kpi tone-clay">
      <span class="idx">04</span>
      <span class="lbl">심층 감사 수정 효과 (부정어 · 대비쌍)</span>
      <span class="val">{neg['before_cold_in_top5']}/5 → {neg['after_cold_in_top5']}/5</span>
      <span class="sub">부정 감점 후 Top-5 냉감 오답 {neg['after_cold_in_top5']}건 · 단일속성 대비쌍 {neg['contrast_after_single_focus']}/3</span>
    </div>
  </div>

  <section class="panel">
    <div class="panel-head"><span class="num">01</span><div><h2>정량 베이스라인 &amp; 2025 카탈로그 데이터 검수</h2><p class="caption">확정 선행 지표 · M0 LOPO 세트별 Top-5 · 2025 카탈로그 INPUT 조인과 중복 클러스터 분할</p></div></div>
    <figure class="svg-wrap">{charts_svg}</figure>
  </section>

  <section class="panel">
    <div class="panel-head"><span class="num">02</span><div><h2>시스템 아키텍처 및 데이터 경계</h2><p class="caption">데이터 자산 → 검색·진단 코어 → 세션·텔레메트리 → Track A·B 스튜디오</p></div></div>
    <figure class="svg-wrap">{arch_svg}</figure>
  </section>

  <section class="panel">
    <div class="panel-head"><span class="num">03</span><div><h2>심층 감사에서 발견·수정한 핵심 결함 4건</h2><p class="caption">감사 전 문제와 수정 후 검증 결과</p></div></div>
    <div class="table-wrap">
    <table>
      <thead>
        <tr><th>영역</th><th>감사 전 문제</th><th>수정 및 검증 결과</th></tr>
      </thead>
      <tbody>
        <tr>
          <td><strong>한국어 부정어 역전</strong><br><span class="pill clay">Retrieval Bug</span></td>
          <td><code>"{escape(neg['query'])}"</code> 검색 시 <code>차갑지</code> n-gram이 긍정 점수로 매칭되어 상위 5개 중 {neg['before_cold_in_top5']}개가 차가운/병원 관련 시편이었음.</td>
          <td><code>parse_negated_clauses()</code>로 부정 절과 어근(<code>병원, 차갑, 차가</code>)을 분리·감점해 <strong>대표 후보 5개 중 오답 {neg['after_cold_in_top5']}건</strong>, 반례 {neg['after_counterexamples']}건으로 분리.</td>
        </tr>
        <tr>
          <td><strong>대비쌍 장문 속성 오염</strong><br><span class="pill clay">Contrast Bug</span></td>
          <td><code>제품 특징</code>·<code>소재 기술</code> 장문 서술이 모두 달라 실데이터 상위 12개에서 <code>single_facet_focus=True</code> 쌍이 {neg['contrast_before_single_focus']}건이었음.</td>
          <td><code>STRUCTURED_DIAGNOSTIC_FACETS</code>를 우선 비교해 <strong>상위 3쌍 모두 단일 구조 속성 집중</strong>(예: <code>외관느낌 Leather-like vs Rubber-like</code>).</td>
        </tr>
        <tr>
          <td><strong>카탈로그 평가 하네스 부재</strong><br><span class="pill slate">Benchmark</span></td>
          <td>{cat['total']}종 카탈로그 대상 Recall@20·nDCG@5·회피 위반율을 재는 독립 평가 도구가 없었음.</td>
          <td><code>cmf.benchmark</code> + 앱 내 <code>독립 질의 수집</code>(<code>independent_queries.jsonl</code>) 추가로 EmbeddingGemma 2 비교 준비 완료.</td>
        </tr>
        <tr>
          <td><strong>웹 스튜디오 연구 엄격성</strong><br><span class="pill sage">HCI Rigor</span></td>
          <td>세션 이어하기, 사진 포커스 핀, 블라인드 전이 심사, 회고 기록, 지연 측정이 빠져 있었음.</td>
          <td>세션 복구, 클릭 핀 <code>(x,y)</code>, 전체 근거 모달, 블라인드 <code>reveal_transfer</code>, <code>latency_ms</code> 텔레메트리 통합 완료.</td>
        </tr>
      </tbody>
    </table>
    </div>
  </section>

  <section class="panel">
    <div class="panel-head"><span class="num">04</span><div><h2>실행 명령 빠른 안내</h2><p class="caption">모든 명령은 저장소 루트에서 실행</p></div></div>
    <div class="table-wrap">
    <table>
      <thead><tr><th>목적</th><th>명령 (저장소 루트)</th></tr></thead>
      <tbody>
        <tr><td>로컬 웹 스튜디오 실행</td><td><code>python3 -m cmf.webapp --open</code></td></tr>
        <tr><td>고정 분할 확인 ({m0['participants']}명 / {cat['total']}카탈로그)</td><td><code>python3 -m cmf.splits responses</code> · <code>python3 -m cmf.splits catalog</code></td></tr>
        <tr><td>LOPO 세트 동일 가중 평가 &amp; 오류 요약</td><td><code>python3 -m cmf.evaluation lopo --scope within-set</code> · <code>python3 -m cmf.evaluation errors</code></td></tr>
        <tr><td>독립 질의 카탈로그 벤치마크</td><td><code>python3 -m cmf.benchmark --queries &lt;independent_queries.jsonl&gt;</code></td></tr>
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
                (svg_dir / "benchmark-charts.svg").write_text(
                    render_benchmark_charts_svg(stats, lang="ko"), encoding="utf-8"
                )
                (svg_dir / "architecture-overview.svg").write_text(
                    render_architecture_svg(lang="ko"), encoding="utf-8"
                )
            if args.lang in ("en", "both"):
                (svg_dir / "benchmark-charts-en.svg").write_text(
                    render_benchmark_charts_svg(stats, lang="en"), encoding="utf-8"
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
