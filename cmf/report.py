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


def render_benchmark_charts_svg(stats: Mapping[str, Any] = DEFAULT_REPORT_STATS) -> str:
    """Render a clean 3-panel SVG chart summarizing empirical baselines and 2025 catalog audit."""
    prior = stats["prior_confirmed"]
    m0 = stats["m0_bm25"]
    cat = stats["catalog_2025"]

    panel_w = 340
    gap = 20
    width = panel_w * 3 + gap * 4
    height = 430

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="780" height="305" role="img" aria-label="CMF 정량 평가 및 데이터 검수 차트">',
        "<style>",
        "  .bg { fill: #f5f3ee; }",
        "  .card { fill: #ffffff; stroke: #dcd6ca; stroke-width: 1.2; }",
        "  .title { font: 700 14px system-ui, -apple-system, sans-serif; fill: #1a1d21; }",
        "  .sub { font: 500 11px system-ui, -apple-system, sans-serif; fill: #59606b; }",
        "  .label { font: 600 11.5px system-ui, -apple-system, sans-serif; fill: #1a1d21; }",
        "  .val { font: 700 11px ui-monospace, SFMono-Regular, monospace; fill: #1a1d21; }",
        "  .grid { stroke: #efece4; stroke-width: 1; }",
        "  .slate { fill: #1f4d6b; }",
        "  .sage { fill: #245c43; }",
        "  .terra { fill: #943b27; }",
        "  .amber { fill: #c48420; }",
        "  .muted { fill: #c8c1b4; }",
        "</style>",
        f'<rect class="bg" x="0" y="0" width="{width}" height="{height}" rx="12"/>',
    ]

    # Panel 1: Prior Confirmed KPIs
    x1 = gap
    parts.append(f'<rect class="card" x="{x1}" y="18" width="{panel_w}" height="{height - 36}" rx="10"/>')
    parts.append(f'<text class="title" x="{x1 + 18}" y="44">1. 확정 선행 신호 (36개 세트 평균)</text>')
    parts.append(f'<text class="sub" x="{x1 + 18}" y="62">openai-3-large vs 라벨 무작위화 대조</text>')

    bar_rows = [
        ("판별 AUC", prior["auc"], prior["shuffle_auc"], "sage"),
        ("Top-5 적중", prior["top5"], prior["shuffle_top5"], "sage"),
        ("Top-1 적중", prior["top1"], prior["shuffle_top1"], "slate"),
    ]
    bar_max_w = 210
    for idx, (label, actual, shuffle, cls) in enumerate(bar_rows):
        y = 95 + idx * 78
        w_act = bar_max_w * (actual / 100.0)
        w_shuf = max(4.0, bar_max_w * (shuffle / 100.0))
        parts.append(f'<text class="label" x="{x1 + 18}" y="{y}">{escape(label)}</text>')
        parts.append(f'<rect x="{x1 + 18}" y="{y + 10}" width="{bar_max_w}" height="18" rx="4" fill="#efece4"/>')
        parts.append(f'<rect class="{cls}" x="{x1 + 18}" y="{y + 10}" width="{w_act:.1f}" height="18" rx="4"/>')
        parts.append(f'<text class="val" x="{x1 + 236}" y="{y + 23}">{actual:.1f}%</text>')
        parts.append(f'<rect class="muted" x="{x1 + 18}" y="{y + 32}" width="{w_shuf:.1f}" height="12" rx="3"/>')
        parts.append(f'<text class="sub" x="{x1 + 26 + w_shuf:.1f}" y="{y + 42}">셔플 {shuffle:.1f}%</text>')

    parts.append(f'<text class="sub" x="{x1 + 18}" y="{height - 54}">응답 수 민감도(Top-1): 1명 10.8% → 10명 64.5%</text>')
    parts.append(f'<text class="sub" x="{x1 + 18}" y="{height - 36}">키워드 축약 시 세트 Gap 하락: .041 → .023</text>')

    # Panel 2: M0 BM25 Set Macro & Errors
    x2 = x1 + panel_w + gap
    parts.append(f'<rect class="card" x="{x2}" y="18" width="{panel_w}" height="{height - 36}" rx="10"/>')
    parts.append(f'<text class="title" x="{x2 + 18}" y="44">2. M0 텍스트 LOPO (112명 · 4,032질의)</text>')
    parts.append(f'<text class="sub" x="{x2 + 18}" y="62">원문 BM25 53.12% vs 자동 확장 51.91% (-1.21%p)</text>')

    chart_x = x2 + 44
    chart_y = 215
    chart_h = 120
    for pct in (0, 25, 50, 75):
        gy = chart_y - chart_h * (pct / 75.0)
        parts.append(f'<line class="grid" x1="{chart_x}" y1="{gy:.1f}" x2="{x2 + panel_w - 20}" y2="{gy:.1f}"/>')
        parts.append(f'<text class="sub" x="{x2 + 16}" y="{gy + 4:.1f}">{pct}%</text>')

    sets = ("A", "B", "C", "D", "E")
    for idx, set_id in enumerate(sets):
        sx = chart_x + 12 + idx * 52
        raw_v = m0["by_set_top5"][set_id]["raw"]
        exp_v = m0["by_set_top5"][set_id]["expanded"]
        rh = chart_h * (raw_v / 75.0)
        eh = chart_h * (exp_v / 75.0)
        parts.append(f'<rect class="slate" x="{sx}" y="{chart_y - rh:.1f}" width="16" height="{rh:.1f}" rx="3"/>')
        parts.append(f'<rect class="terra" x="{sx + 18}" y="{chart_y - eh:.1f}" width="16" height="{eh:.1f}" rx="3"/>')
        parts.append(f'<text class="label" x="{sx + 12}" y="{chart_y + 16}">{set_id}</text>')

    parts.append(f'<rect class="slate" x="{x2 + 44}" y="242" width="10" height="10" rx="2"/>')
    parts.append(f'<text class="sub" x="{x2 + 58}" y="251">원문 BM25</text>')
    parts.append(f'<rect class="terra" x="{x2 + 134}" y="242" width="10" height="10" rx="2"/>')
    parts.append(f'<text class="sub" x="{x2 + 148}" y="251">자동 확장 (-221 이탈 / +171 진입)</text>')

    err = m0["errors"]
    parts.append(f'<text class="label" x="{x2 + 18}" y="286">Top-5 이탈 질의(221건) 언어 특성 비중</text>')
    err_rows = [
        ("비교 표현", err["dropped_comparison_pct"], "amber"),
        ("소재/색상", err["dropped_material_color_pct"], "slate"),
        ("부정 표현", err["dropped_negation_pct"], "terra"),
    ]
    for idx, (lbl, pct, cls) in enumerate(err_rows):
        ey = 298 + idx * 28
        ew = 175 * (pct / 100.0)
        parts.append(f'<text class="sub" x="{x2 + 18}" y="{ey + 12}">{lbl}</text>')
        parts.append(f'<rect x="{x2 + 88}" y="{ey}" width="175" height="15" rx="3" fill="#efece4"/>')
        parts.append(f'<rect class="{cls}" x="{x2 + 88}" y="{ey}" width="{ew:.1f}" height="15" rx="3"/>')
        parts.append(f'<text class="val" x="{x2 + 272}" y="{ey + 12}">{pct:.1f}%</text>')

    # Panel 3: 2025 Catalog Audit & Splits
    x3 = x2 + panel_w + gap
    parts.append(f'<rect class="card" x="{x3}" y="18" width="{panel_w}" height="{height - 36}" rx="10"/>')
    parts.append(f'<text class="title" x="{x3 + 18}" y="44">3. 2025 신규 카탈로그 검수 (190종)</text>')
    parts.append(f'<text class="sub" x="{x3 + 18}" y="62">가전 62 · 뷰티 62 · 생활 66 (기존 180종과 분리)</text>')

    audit_bars = [
        ("감성 원문 & 검증 사진", [(190, "sage", "190/190")]),
        (
            "INPUT 코드 조인",
            [
                (cat["input_verified"], "sage", "일치 172"),
                (cat["input_conflict"], "terra", "상충 14"),
                (cat["input_missing"] + cat["input_unmatched"], "amber", "미연결 4"),
            ],
        ),
        (
            "중복 클러스터 분할",
            [
                (cat["split"]["train"], "slate", "train 116"),
                (cat["split"]["val"], "amber", "val 38"),
                (cat["split"]["test"], "sage", "test 36"),
            ],
        ),
    ]
    total_w = 290
    for idx, (heading, segs) in enumerate(audit_bars):
        ay = 95 + idx * 82
        parts.append(f'<text class="label" x="{x3 + 18}" y="{ay}">{escape(heading)}</text>')
        cursor_x = float(x3 + 18)
        legend_items = []
        for count, cls, leg in segs:
            sw = total_w * (count / 190.0)
            parts.append(f'<rect class="{cls}" x="{cursor_x:.1f}" y="{ay + 10}" width="{max(4.0, sw):.1f}" height="22" rx="3"/>')
            cursor_x += sw
            legend_items.append(leg)
        parts.append(f'<text class="sub" x="{x3 + 18}" y="{ay + 48}">{" · ".join(legend_items)}</text>')

    parts.append(f'<text class="sub" x="{x3 + 18}" y="{height - 54}">복제 시편 8쌍(코드/사진 SHA-256) 동일 분할 배정</text>')
    parts.append(f'<text class="sub" x="{x3 + 18}" y="{height - 36}">코드 미검증 18건은 INPUT 속성 조인 격리</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def render_architecture_svg() -> str:
    """Render a clean vector system architecture diagram for README and visual report."""
    width = 1120
    height = 360
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="780" height="251" role="img" aria-label="Multimodal CMF 시스템 아키텍처">',
        "<style>",
        "  .bg { fill: #f5f3ee; }",
        "  .box { fill: #ffffff; stroke: #bdb5a5; stroke-width: 1.4; }",
        "  .box-accent { fill: #e6eff5; stroke: #1f4d6b; stroke-width: 1.5; }",
        "  .box-sage { fill: #e6f2ec; stroke: #245c43; stroke-width: 1.5; }",
        "  .box-amber { fill: #fbf2de; stroke: #82520f; stroke-width: 1.5; }",
        "  .h { font: 700 13px system-ui, -apple-system, sans-serif; fill: #1a1d21; }",
        "  .b { font: 500 11px system-ui, -apple-system, sans-serif; fill: #3b424d; }",
        "  .k { font: 700 10px ui-monospace, SFMono-Regular, monospace; fill: #59606b; letter-spacing: 0.05em; }",
        "  .arrow { stroke: #1f4d6b; stroke-width: 1.8; fill: none; marker-end: url(#arr); }",
        "  .dashed { stroke: #82520f; stroke-width: 1.4; stroke-dasharray: 4 3; fill: none; marker-end: url(#arr); }",
        "</style>",
        '<defs><marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#1f4d6b"/></marker></defs>',
        f'<rect class="bg" x="0" y="0" width="{width}" height="{height}" rx="12"/>',
    ]

    nodes = [
        # Col 1: Data Separation
        ("box", 24, 34, 225, 128, "DATA ASSET A (PRIVATE)", "2025 카탈로그 · 워크북", ["• 190종 감성원문 + 190 검증사진", "• INPUT 코드검증 172 / 격리 18", "• cmf.evidence · cmf.workbook"]),
        ("box", 24, 194, 225, 130, "DATA ASSET B (SEPARATE)", "선행 응답 코퍼스", ["• 180종(A–E) × 112명 = 4,032건", "• 세트 동일가중 set_macro", "• cmf.splits · cmf.evaluation"]),
        # Col 2: Retrieval & Benchmark
        ("box-accent", 295, 34, 250, 148, "SEARCH & DIAGNOSTIC CORE", "부정어 분리 · RRF · 대비쌍", ["• 한국어 부정어 자동 분리/감점", "• RRF(원문 BM25 + 검증속성)", "• 구조속성 1개 집중 대비쌍 선택", "• cmf.retrieval · register_ranker"]),
        ("box-amber", 295, 204, 250, 120, "BENCHMARK & M3 HOOKS", "독립 질의 평가 · 멀티모달", ["• cmf.benchmark (Recall@20, nDCG@5)", "• avoid_violation@5 · 지연 p50/p95", "• EmbeddingGemma 2 / Qwen3-VL 대비"]),
        # Col 3: Sessions & M2 Logs
        ("box", 590, 34, 225, 290, "STATE & M2 TELEMETRY", "세션 · 프라이버시 · 로그", ["• cmf.sessions (저장소 밖 0o600)", "• *.state.json + *.events.jsonl", "• 인과/노출순서/승인상태 기록", "• 개인 Undo 스택 & 전이 검증", "• 팀 동시공개 전 응답 격리", "• 상호예측 Brier · 규칙버전 v+1", "• 독립 질의 independent_queries"]),
        # Col 4: Local Web Studio
        ("box-sage", 860, 34, 236, 136, "TRACK A · WEB STUDIO", "Ind · 개인 의도 스튜디오", ["• 가설 공개 잠금 (첫 선택 후 공개)", "• 사진 포커스 핀 (x,y) · 근거 모달", "• 카드 순서 고정 · 브리프 .md/.json"]),
        ("box-sage", 860, 188, 236, 136, "TRACK B · WEB STUDIO", "Grp · 팀 공동 기준 스튜디오", ["• 비공개 제출 → 동시 공개", "• 2×2 불일치 진단 · AI 초안→승인", "• 규칙 경계 반례 · 블라인드 독립심사"]),
    ]

    for cls, x, y, w, h, kicker, title, bullets in nodes:
        parts.append(f'<rect class="{cls}" x="{x}" y="{y}" width="{w}" height="{h}" rx="9"/>')
        parts.append(f'<text class="k" x="{x + 14}" y="{y + 22}">{escape(kicker)}</text>')
        parts.append(f'<text class="h" x="{x + 14}" y="{y + 42}">{escape(title)}</text>')
        for i, line in enumerate(bullets):
            parts.append(f'<text class="b" x="{x + 14}" y="{y + 64 + i * 19}">{escape(line)}</text>')

    arrows = [
        ("arrow", 249, 98, 293, 98),
        ("arrow", 249, 260, 293, 260),
        ("arrow", 545, 108, 588, 108),
        ("dashed", 545, 264, 588, 264),
        ("arrow", 815, 102, 858, 102),
        ("arrow", 815, 256, 858, 256),
    ]
    for cls, x1, y1, x2, y2 in arrows:
        parts.append(f'<line class="{cls}" x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}"/>')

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

    html_doc = f"""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src data:;">
<title>Multimodal CMF · 종합 검증 &amp; 시스템 시각화 보고서</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; background: #f5f3ee; color: #1a1d21; font: 15px/1.6 system-ui, -apple-system, sans-serif; }}
  main {{ max-width: 1180px; margin: 0 auto; padding: 2rem 1.5rem 4rem; }}
  header {{ background: #fff; border: 1px solid #dcd6ca; border-radius: 12px; padding: 1.5rem 1.8rem; margin-bottom: 1.25rem; }}
  .kicker {{ font-size: .75rem; font-weight: 700; letter-spacing: .08em; color: #59606b; }}
  h1 {{ margin: .2rem 0 .4rem; font-size: 1.75rem; }}
  h2 {{ margin: 0 0 .8rem; font-size: 1.2rem; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: .85rem; margin: 1.1rem 0 0; }}
  .kpi {{ background: #f5f3ee; border: 1px solid #dcd6ca; border-radius: 10px; padding: .85rem 1rem; }}
  .kpi .lbl {{ display: block; font-size: .78rem; color: #59606b; font-weight: 600; }}
  .kpi .val {{ font-size: 1.45rem; font-weight: 800; color: #1f4d6b; }}
  .kpi .sub {{ font-size: .78rem; color: #59606b; }}
  section.card {{ background: #fff; border: 1px solid #dcd6ca; border-radius: 12px; padding: 1.35rem 1.5rem; margin-bottom: 1.2rem; overflow-x: auto; }}
  .svg-wrap svg {{ width: 100%; height: auto; display: block; }}
  table {{ width: 100%; border-collapse: collapse; font-size: .9rem; margin-top: .5rem; }}
  th, td {{ text-align: left; padding: .55rem .7rem; border-bottom: 1px solid #efece4; }}
  th {{ background: #f5f3ee; font-weight: 700; }}
  .pill {{ display: inline-block; padding: .15rem .5rem; border-radius: 999px; font-size: .76rem; font-weight: 700; }}
  .sage {{ background: #e6f2ec; color: #245c43; }}
  .terra {{ background: #faeae6; color: #943b27; }}
  .slate {{ background: #e6eff5; color: #1f4d6b; }}
  code {{ background: #efece4; padding: .1rem .35rem; border-radius: 4px; font-size: .88em; }}
</style>
</head>
<body>
<main>
  <header>
    <div class="kicker">MULTIMODAL CMF · VERIFICATION &amp; SYSTEM REPORT</div>
    <h1>Multimodal CMF 연구 리셋 &amp; 로컬 스튜디오 종합 보고서</h1>
    <p>확정 정량 근거(<code>final/INDEX.md</code>), M0 텍스트 베이스라인, 2025 신규 190종 카탈로그 감사, 심층 감사 결함 수정 및 로컬 웹 스튜디오(Track A·B) 구현 결과를 한 화면에 정리했습니다.</p>
    <div class="kpi-grid">
      <div class="kpi">
        <span class="lbl">확정 선행 시편 신호 (36개 세트 평균)</span>
        <span class="val">Top-5 {prior['top5']:.1f}%</span>
        <span class="sub">Top-1 {prior['top1']:.1f}% · AUC {prior['auc']:.1f}% (라벨 셔플 {prior['shuffle_top1']:.1f}%)</span>
      </div>
      <div class="kpi">
        <span class="lbl">M0 텍스트 LOPO (set_macro)</span>
        <span class="val">Top-5 {m0['set_macro_raw']['top5']:.2f}%</span>
        <span class="sub">원문 Top-1 {m0['set_macro_raw']['top1']:.2f}% · 자동확장 {m0['set_macro_expanded']['top5']:.2f}%</span>
      </div>
      <div class="kpi">
        <span class="lbl">2025 신규 카탈로그 · 사진 검증</span>
        <span class="val">{cat['total']}종 · {cat['verified_photos']}사진</span>
        <span class="sub">INPUT 코드검증 {cat['input_verified']}건 (상충·미연결 {cat['total'] - cat['input_verified']}건 격리)</span>
      </div>
      <div class="kpi">
        <span class="lbl">심층 감사 수정 효과 (부정어 · 대비쌍)</span>
        <span class="val">{neg['before_cold_in_top5']}/5 → {neg['after_cold_in_top5']}/5</span>
        <span class="sub">부정 감점 후 Top-5 냉감 오답 0건 · 단일속성 대비쌍 {neg['contrast_after_single_focus']}/3</span>
      </div>
    </div>
  </header>

  <section class="card">
    <h2>정량 베이스라인 &amp; 2025 카탈로그 데이터 검수</h2>
    <div class="svg-wrap">{charts_svg}</div>
  </section>

  <section class="card">
    <h2>시스템 아키텍처 및 데이터 경계</h2>
    <div class="svg-wrap">{arch_svg}</div>
  </section>

  <section class="card">
    <h2>심층 감사에서 발견·수정한 핵심 결함 4건</h2>
    <table>
      <thead>
        <tr><th>영역</th><th>감사 전 문제</th><th>수정 및 검증 결과</th></tr>
      </thead>
      <tbody>
        <tr>
          <td><strong>한국어 부정어 역전</strong><br><span class="pill terra">Retrieval Bug</span></td>
          <td><code>"{escape(neg['query'])}"</code> 검색 시 <code>차갑지</code> n-gram이 긍정 점수로 매칭되어 상위 5개 중 4개가 차가운/병원 관련 시편이었음.</td>
          <td><code>parse_negated_clauses()</code>로 부정 절과 어근(<code>병원, 차갑, 차가</code>)을 분리·감점해 <strong>대표 후보 5개 중 오답 0건</strong>, 반례 4건으로 분리.</td>
        </tr>
        <tr>
          <td><strong>대비쌍 장문 속성 오염</strong><br><span class="pill terra">Contrast Bug</span></td>
          <td><code>제품 특징</code>·<code>소재 기술</code> 장문 서술이 모두 달라 실데이터 상위 12개에서 <code>single_facet_focus=True</code> 쌍이 0건이었음.</td>
          <td><code>STRUCTURED_DIAGNOSTIC_FACETS</code>를 우선 비교해 <strong>상위 3쌍 모두 단일 구조 속성 집중</strong>(예: <code>외관느낌 Leather-like vs Rubber-like</code>).</td>
        </tr>
        <tr>
          <td><strong>카탈로그 평가 하네스 부재</strong><br><span class="pill slate">Benchmark</span></td>
          <td>190종 카탈로그 대상 Recall@20·nDCG@5·회피 위반율을 재는 독립 평가 도구가 없었음.</td>
          <td><code>cmf.benchmark</code> + 앱 내 <code>독립 질의 수집</code>(<code>independent_queries.jsonl</code>) 추가로 EmbeddingGemma 2 비교 준비 완료.</td>
        </tr>
        <tr>
          <td><strong>웹 스튜디오 연구 엄격성</strong><br><span class="pill sage">HCI Rigor</span></td>
          <td>세션 이어하기, 사진 포커스 핀, 블라인드 전이 심사, 회고 기록, 지연 측정이 빠져 있었음.</td>
          <td>세션 복구, 클릭 핀 <code>(x,y)</code>, 전체 근거 모달, 블라인드 <code>reveal_transfer</code>, <code>latency_ms</code> 텔레메트리 통합 완료.</td>
        </tr>
      </tbody>
    </table>
  </section>

  <section class="card">
    <h2>실행 명령 빠른 안내</h2>
    <table>
      <thead><tr><th>목적</th><th>명령 (저장소 루트)</th></tr></thead>
      <tbody>
        <tr><td>로컬 웹 스튜디오 실행</td><td><code>python3 -m cmf.webapp --open</code></td></tr>
        <tr><td>고정 분할 확인 (112명 / 190카탈로그)</td><td><code>python3 -m cmf.splits responses</code> · <code>python3 -m cmf.splits catalog</code></td></tr>
        <tr><td>LOPO 세트 동일 가중 평가 &amp; 오류 요약</td><td><code>python3 -m cmf.evaluation lopo --scope within-set</code> · <code>python3 -m cmf.evaluation errors</code></td></tr>
        <tr><td>독립 질의 카탈로그 벤치마크</td><td><code>python3 -m cmf.benchmark --queries &lt;independent_queries.jsonl&gt;</code></td></tr>
      </tbody>
    </table>
  </section>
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
            (svg_dir / "benchmark-charts.svg").write_text(
                render_benchmark_charts_svg(stats), encoding="utf-8"
            )
            (svg_dir / "architecture-overview.svg").write_text(
                render_architecture_svg(), encoding="utf-8"
            )
        if args.html is not None:
            written = write_visual_html_report(args.html, stats)
            print(f"Visual report written to {written}")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
