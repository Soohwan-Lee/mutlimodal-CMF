"""Sleek editorial dashboards and standalone ACM CHI/UIST paper-ready SVG figures.

Stays 100% Python 3.10+ stdlib-only and imports visual tokens lazily/directly from
cmf.report without adding external dependencies or network requests.
"""

from collections.abc import Mapping, Sequence
from html import escape
from typing import Any

from cmf.report import (
    DEFAULT_REPORT_STATS,
    _C,
    _FONT_MONO,
    _FONT_SANS,
    _text_width,
    _validate_lang,
)


def _svg_open(width: int, height: int, aria: str, extra_css: Sequence[str] = ()) -> list[str]:
    sans, mono = _FONT_SANS, _FONT_MONO
    css = [
        f"  .pf-bg {{ fill: {_C['canvas']}; }}",
        f"  .pf-white {{ fill: {_C['card']}; stroke: {_C['line']}; stroke-width: 1; }}",
        f"  .pf-card {{ fill: {_C['card']}; stroke: {_C['line']}; stroke-width: 1; }}",
        f"  .pf-shadow {{ fill: {_C['ink']}; fill-opacity: 0.032; }}",
        f"  .pf-paper {{ fill: {_C['paper']}; stroke: {_C['line']}; stroke-width: 1; }}",
        f"  .pf-grid {{ stroke: {_C['paper']}; stroke-width: 1; }}",
        f"  .pf-grid-dot {{ stroke: {_C['grid']}; stroke-width: 1; stroke-dasharray: 2 3; }}",
        f"  .pf-axis {{ stroke: {_C['axis']}; stroke-width: 1; }}",
        f"  .pf-k {{ font: 650 9.2px {mono}; letter-spacing: 0.12em; fill: {_C['slate']}; }}",
        f"  .pf-h {{ font: 700 14.5px {sans}; fill: {_C['ink']}; letter-spacing: -0.02em; }}",
        f"  .pf-h-lg {{ font: 700 17px {sans}; fill: {_C['ink']}; letter-spacing: -0.025em; }}",
        f"  .pf-title-sm {{ font: 700 12.5px {sans}; fill: {_C['ink']}; letter-spacing: -0.015em; }}",
        f"  .pf-sub {{ font: 500 10.5px {sans}; fill: {_C['stone']}; }}",
        f"  .pf-body {{ font: 500 10.2px {sans}; fill: {_C['ink_2']}; }}",
        f"  .pf-lbl {{ font: 600 10.4px {sans}; fill: {_C['ink_2']}; }}",
        f"  .pf-lbl-b {{ font: 700 10.6px {sans}; fill: {_C['sage']}; }}",
        f"  .pf-val {{ font: 600 10.2px {mono}; fill: {_C['ink']}; font-variant-numeric: tabular-nums; }}",
        f"  .pf-val-lg {{ font: 650 21px {mono}; fill: {_C['ink']}; font-variant-numeric: tabular-nums; letter-spacing: -0.03em; }}",
        f"  .pf-mono {{ font: 500 9.5px {mono}; fill: {_C['stone']}; font-variant-numeric: tabular-nums; }}",
        f"  .pf-foot {{ font: 500 9.8px {sans}; fill: {_C['stone']}; }}",
        f"  .pf-slate {{ fill: {_C['slate']}; }}",
        f"  .pf-sage {{ fill: {_C['sage']}; }}",
        f"  .pf-ochre {{ fill: {_C['ochre']}; }}",
        f"  .pf-clay {{ fill: {_C['clay']}; }}",
        f"  .pf-stone {{ fill: {_C['stone']}; }}",
        f"  .pf-shuffle {{ fill: {_C['shuffle']}; }}",
        f"  .pf-slate-tint {{ fill: {_C['slate_tint']}; }}",
        f"  .pf-sage-tint {{ fill: {_C['sage_tint']}; }}",
        f"  .pf-ochre-tint {{ fill: {_C['ochre_tint']}; }}",
        f"  .pf-clay-tint {{ fill: {_C['clay_tint']}; }}",
        *extra_css,
    ]
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{escape(aria)}">',
        f"<title>{escape(aria)}</title>",
        "<style>",
        *css,
        "</style>",
    ]


def _pill(parts: list[str], x: float, y: float, text: str, tone: str = "sage", *, align_right: bool = False, font_size: float = 9.2) -> None:
    fg = _C[tone]
    bg = _C.get(f"{tone}_tint", _C["paper"])
    pw = max(62.0, _text_width(text, font_size) + 18.0)
    rx = x - pw if align_right else x
    parts.append(f'<rect x="{rx:.1f}" y="{y:.1f}" width="{pw:.1f}" height="20" rx="10" fill="{bg}" stroke="{fg}" stroke-width="0.7"/>')
    parts.append(f'<text class="pf-val" x="{rx + pw / 2.0:.1f}" y="{y + 13.5:.1f}" text-anchor="middle" style="fill:{fg};font-size:{font_size}px">{escape(text)}</text>')


# =============================================================================
# A. 4 Sleek Editorial Multi-Panel Dashboards (1120px wide, warm archive tone)
# =============================================================================


def render_before_after_scorecard_svg(
    stats: Mapping[str, Any] = DEFAULT_REPORT_STATS, *, lang: str = "ko"
) -> str:
    """Render a 2x3 Before -> After verified impact scorecard SVG."""
    _validate_lang(lang)
    is_en = lang == "en"
    neg = stats["negation_audit"]
    m0 = stats["m0_bm25"]
    dense = stats["dense_lopo"]
    mrl = stats["mrl_adapter"]
    vis = mrl["vision_audit_182"]
    lora = mrl["backbone_lora"]
    eg2 = dense["eg2_dense_768"]
    xm_l = vis["cross_modal_lora_36"]

    aria = (
        "Multimodal CMF Before and After Verified Impact Scorecard"
        if is_en
        else "Multimodal CMF 개선 전후(Before → After) 검증 성과 스코어카드"
    )
    parts = _svg_open(1120, 608, aria)
    parts.append(f'<rect class="pf-bg" x="0" y="0" width="1120" height="608" rx="14"/>')

    # Masthead card
    parts.append('<rect class="pf-shadow" x="24" y="22" width="1072" height="72" rx="12"/>')
    parts.append('<rect class="pf-card" x="24" y="20" width="1072" height="72" rx="12"/>')
    parts.append(f'<rect class="pf-sage" x="44" y="34" width="28" height="3" rx="1.5"/>')
    parts.append(f'<text class="pf-k" x="80" y="38">BEFORE → AFTER · VERIFIED IMPACT SCORECARD</text>')
    title = "Six Verified Shifts Across Retrieval, Pure Vision, Multimodal LoRA & Scaffolding" if is_en else "검색·부정어·순수 비전·크로스모달 백본 LoRA 6대 핵심 개선 성적표"
    sub = "Strictly scope-separated (Prior 180 LOPO vs 2025 190→182 catalog · offline MPS + bootstrap tests)" if is_en else "선행 180종 LOPO와 2025 신규 190종(182클러스터) 범위를 엄격히 분리해 실측한 Before → After 요약"
    parts.append(f'<text class="pf-h-lg" x="44" y="61">{escape(title)}</text>')
    parts.append(f'<text class="pf-sub" x="44" y="80">{escape(sub)}</text>')
    _pill(parts, 1074, 34, "ALL VERIFIED · 0o600", "slate", align_right=True)

    cards = [
        {
            "num": "01",
            "tag": "NEGATION AUDIT" if is_en else "한국어 부정어 감사",
            "title": "Cold/Hospital False Positives" if is_en else "Top-5 냉감·병원 오답",
            "before_lbl": f"BM25: {neg['before_cold_in_top5']}/5",
            "after_lbl": f"Neg-Split: {neg['after_cold_in_top5']}/5",
            "before_val": 80.0,
            "after_val": 2.0,
            "hero_a": f"{neg['before_cold_in_top5']}/5",
            "hero_b": f"{neg['after_cold_in_top5']}/5",
            "delta": "-100% errors",
            "tone": "sage",
            "note": "Negation clauses demoted (~46 ms)" if is_en else "'차갑지 않은' 부정절 분리·감점 (~46ms)",
        },
        {
            "num": "02",
            "tag": "TRACK A CONTRAST" if is_en else "단일 속성 대비쌍",
            "title": "1-Facet Clean Pairs" if is_en else "1개 속성만 다른 대비 쌍",
            "before_lbl": f"Text-only: {neg['contrast_before_single_focus']}/3",
            "after_lbl": f"Facet-first: {neg['contrast_after_single_focus']}/3",
            "before_val": 3.0,
            "after_val": 100.0,
            "hero_a": f"{neg['contrast_before_single_focus']}/3",
            "hero_b": f"{neg['contrast_after_single_focus']}/3",
            "delta": "100% clean focus",
            "tone": "slate",
            "note": "1-click keep/avoid filter transfer" if is_en else "첫 선택 후 가설 공개 → 원클릭 필터 반영",
        },
        {
            "num": "03",
            "tag": "PRIOR LOPO (4,032q)" if is_en else "텍스트 LOPO (4,032질의)",
            "title": "Within-Set Top-5 Recall" if is_en else "5세트 평균 Top-5 적중률",
            "before_lbl": f"Raw BM25: {m0['set_macro_raw']['top5']:.1f}%",
            "after_lbl": f"EG2 768d: {eg2['top5']:.1f}%",
            "before_val": m0["set_macro_raw"]["top5"],
            "after_val": eg2["top5"],
            "hero_a": f"{m0['set_macro_raw']['top5']:.1f}%",
            "hero_b": f"{eg2['top5']:.1f}%",
            "delta": f"+{eg2['top5'] - m0['set_macro_raw']['top5']:.1f}%p",
            "tone": "slate",
            "note": f"BGE-M3+RRF 63.6% · nDCG@10 .{int(eg2['ndcg10']*1000):03d}" if is_en else f"BGE-M3 RRF 63.6% · EG2 nDCG {eg2['ndcg10']:.3f}",
        },
        {
            "num": "04",
            "tag": "PURE VISION (182 CLUSTERS)" if is_en else "순수 이미지 분류 (텍스트 0%)",
            "title": "Finish-Feel k-NN Purity" if is_en else "'외관느낌' 순수 사진 분류",
            "before_lbl": "64d Optical: 35.8%",
            "after_lbl": "EG2 Vision: 56.1%",
            "before_val": 35.81,
            "after_val": 56.08,
            "hero_a": "35.8%",
            "hero_b": "56.1%",
            "delta": "+20.3%p",
            "tone": "sage",
            "note": "Macro 57.1% → 68.0% · Twins 87.5%" if is_en else "4축 평균 57.1% → 68.0% · 복제쌍 87.5%",
        },
        {
            "num": "05",
            "tag": "TEXT BACKBONE LoRA" if is_en else "텍스트 백본 LoRA",
            "title": "Held-Out Users & Double-Unseen" if is_en else "미지 사용자 Top-1 · 완전미지 Top-5",
            "before_lbl": f"EG2 Frozen: {lora['eg2_unseen_participant']['frozen_top1']:.1f}%",
            "after_lbl": f"EG2 LoRA: {lora['eg2_unseen_participant']['lora_top1']:.1f}%",
            "before_val": lora["eg2_unseen_participant"]["frozen_top1"],
            "after_val": lora["eg2_unseen_participant"]["lora_top1"],
            "hero_a": "34.6%",
            "hero_b": "39.2%",
            "delta": "p=.0002 · BGE 75.1%",
            "tone": "ochre",
            "note": "BGE Double-Unseen 66.6% → 75.1% (p=.0008)" if is_en else "BGE 완전미지 Top-5 66.6% → 75.1% (p=.0008)",
        },
        {
            "num": "06",
            "tag": "CROSS-MODAL LoRA (36 UNSEEN)" if is_en else "2025 크로스모달 백본 LoRA",
            "title": "Affective Text → Unseen Photo" if is_en else "감성 문장 → 미지 36종 사진 R@1",
            "before_lbl": f"Frozen: {xm_l['before_768']['r1']:.1f}%",
            "after_lbl": f"LoRA 768d: {xm_l['after_768']['r1']:.1f}%",
            "before_val": xm_l["before_768"]["r1"],
            "after_val": xm_l["after_768"]["r1"],
            "hero_a": "55.6%",
            "hero_b": "75.0%",
            "delta": "+19.4%p · p=.0004",
            "tone": "sage",
            "note": "R@10 100% · 512d R@1 77.8% · MRR .863" if is_en else "R@10 100.0% · 512d R@1 77.8% · MRR .863",
        },
    ]

    xs = (24, 388, 752)
    ys = (108, 354)
    cw, ch = 344, 232
    for idx, c in enumerate(cards):
        cx = xs[idx % 3]
        cy = ys[idx // 3]
        tone = c["tone"]
        parts.append(f'<rect class="pf-shadow" x="{cx}" y="{cy + 2}" width="{cw}" height="{ch}" rx="12"/>')
        parts.append(f'<rect class="pf-card" x="{cx}" y="{cy}" width="{cw}" height="{ch}" rx="12"/>')
        parts.append(f'<rect class="pf-{tone}" x="{cx + 20}" y="{cy}" width="36" height="3.5" rx="1.5"/>')
        parts.append(f'<text class="pf-k" x="{cx + 20}" y="{cy + 26}" style="fill:{_C[tone]}">{c["num"]} · {escape(c["tag"])}</text>')
        parts.append(f'<text class="pf-title-sm" x="{cx + 20}" y="{cy + 46}">{escape(c["title"])}</text>')
        parts.append(f'<text class="pf-val-lg" x="{cx + 20}" y="{cy + 84}"><tspan style="fill:{_C["stone"]};font-size:15px">{escape(c["hero_a"])} → </tspan><tspan style="fill:{_C[tone]}">{escape(c["hero_b"])}</tspan></text>')
        _pill(parts, cx + cw - 20, cy + 66, c["delta"], tone, align_right=True, font_size=9.0)

        # Dual proportional comparison tracks
        bx, bw = cx + 20, cw - 40
        parts.append(f'<text class="pf-mono" x="{bx}" y="{cy + 114}">BEFORE  {escape(c["before_lbl"])}</text>')
        parts.append(f'<rect class="pf-paper" x="{bx}" y="{cy + 120}" width="{bw}" height="9" rx="3"/>')
        parts.append(f'<rect class="pf-shuffle" x="{bx}" y="{cy + 120}" width="{max(4.0, bw * (c["before_val"] / 100.0)):.1f}" height="9" rx="3"/>')

        parts.append(f'<text class="pf-mono" x="{bx}" y="{cy + 150}" style="fill:{_C[tone]};font-weight:700">AFTER   {escape(c["after_lbl"])}</text>')
        parts.append(f'<rect class="pf-paper" x="{bx}" y="{cy + 156}" width="{bw}" height="12" rx="3.5"/>')
        parts.append(f'<rect class="pf-{tone}" x="{bx}" y="{cy + 156}" width="{max(6.0, bw * (c["after_val"] / 100.0)):.1f}" height="12" rx="3.5"/>')

        parts.append(f'<line class="pf-axis" x1="{bx}" y1="{cy + 188}" x2="{bx + bw}" y2="{cy + 188}"/>')
        parts.append(f'<text class="pf-foot" x="{bx}" y="{cy + 209}">{escape(c["note"])}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def render_rag_rerank_flow_svg(
    stats: Mapping[str, Any] = DEFAULT_REPORT_STATS, *, lang: str = "ko"
) -> str:
    """Render a 3-stage diagram showing Tuned Embeddings + 3-Layer Reranking + Citation-Locked RAG."""
    _validate_lang(lang)
    is_en = lang == "en"
    aria = (
        "How Fine-Tuned Embeddings, Three-Layer Reranking, and Citation-Locked Multimodal RAG Work Together"
        if is_en
        else "파인튜닝 임베딩 · 3단 리랭킹 · 인용 잠금 멀티모달 RAG 3단계 작동 구조"
    )
    parts = _svg_open(
        1120,
        526,
        aria,
        [f"  .rr-arr {{ stroke: {_C['slate']}; stroke-width: 1.6; fill: none; marker-end: url(#rr-arr); }}"],
    )
    parts.append(
        "<defs>"
        f'<marker id="rr-arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
        f'<path d="M 1 1.5 L 9 5 L 1 8.5" fill="none" stroke="{_C["slate"]}" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/>'
        "</marker></defs>"
    )
    parts.append('<rect class="pf-bg" x="0" y="0" width="1120" height="526" rx="14"/>')

    # Top query bar
    parts.append('<rect class="pf-shadow" x="24" y="22" width="1072" height="72" rx="12"/>')
    parts.append('<rect class="pf-card" x="24" y="20" width="1072" height="72" rx="12"/>')
    parts.append(f'<text class="pf-k" x="44" y="40">USER INPUT · BRIEF + REFERENCE PHOTO</text>')
    q_txt = (
        '"Calm and refined handle, NOT cold like a hospital instrument" + Local Reference Photo (resized ≤256px)'
        if is_en
        else '"차분하고 고급스럽지만 병원 기구처럼 차갑지 않은 손잡이" + 로컬 참고 사진 (브라우저 256px 이하)'
    )
    parts.append(f'<text class="pf-h" x="44" y="66">{escape(q_txt)}</text>')
    _pill(parts, 1074, 34, "LIVE STUDIO PIPELINE · ~46ms", "sage", align_right=True)

    # Connecting arrows between columns
    parts.append('<path class="rr-arr" d="M 350 296 L 372 296"/>')
    parts.append('<path class="rr-arr" d="M 730 296 L 752 296"/>')

    # ---- Stage 1: Recall (Embeddings + LoRA) ----
    c1x, c1y, c1w, c1h = 24, 114, 326, 390
    parts.append(f'<rect class="pf-shadow" x="{c1x}" y="{c1y + 2}" width="{c1w}" height="{c1h}" rx="12"/>')
    parts.append(f'<rect class="pf-card" x="{c1x}" y="{c1y}" width="{c1w}" height="{c1h}" rx="12"/>')
    parts.append(f'<rect class="pf-slate" x="{c1x + 20}" y="{c1y}" width="36" height="3.5" rx="1.5"/>')
    parts.append(f'<text class="pf-k" x="{c1x + 20}" y="{c1y + 26}">01 · RECALL · CANDIDATE FETCH</text>')
    parts.append(f'<text class="pf-h" x="{c1x + 20}" y="{c1y + 47}">{"Tuned Text + Photo Embeddings" if is_en else "파인튜닝 임베딩 (후보 20종 찾기)"}</text>')
    s1_sub = "Maps mood words & photos into one 768d space" if is_en else "감성 문장과 사진을 같은 768차원 좌표계에 배치"
    parts.append(f'<text class="pf-sub" x="{c1x + 20}" y="{c1y + 65}">{escape(s1_sub)}</text>')

    # Mini vector scatter box
    vx, vy, vw, vh = c1x + 20, c1y + 82, c1w - 40, 152
    parts.append(f'<rect class="pf-paper" x="{vx}" y="{vy}" width="{vw}" height="{vh}" rx="8"/>')
    parts.append(f'<line class="pf-grid-dot" x1="{vx}" y1="{vy + vh/2}" x2="{vx + vw}" y2="{vy + vh/2}"/>')
    parts.append(f'<line class="pf-grid-dot" x1="{vx + vw/2}" y1="{vy}" x2="{vx + vw/2}" y2="{vy + vh}"/>')
    # Query target & matched neighbors vs pushed-away hospital cluster
    parts.append(f'<circle cx="{vx + 86}" cy="{vy + 58}" r="36" fill="{_C["sage_tint"]}" stroke="{_C["sage"]}" stroke-dasharray="3 2"/>')
    parts.append(f'<circle cx="{vx + 86}" cy="{vy + 58}" r="6.5" fill="{_C["slate"]}"/>')
    parts.append(f'<text class="pf-val" x="{vx + 86}" y="{vy + 45}" text-anchor="middle" style="fill:{_C["slate"]};font-size:9px">{"Query + Photo" if is_en else "질의+사진"}</text>')
    for px_d, py_d, pl in [(vx + 62, vy + 74, "P1"), (vx + 108, vy + 72, "P2"), (vx + 96, vy + 88, "P3")]:
        parts.append(f'<circle cx="{px_d}" cy="{py_d}" r="4.5" fill="{_C["sage"]}"/>')
    parts.append(f'<text class="pf-mono" x="{vx + 86}" y="{vy + 114}" text-anchor="middle" style="fill:{_C["sage"]}">{"Warm Matte Specimens" if is_en else "차분·온기 시편 밀집"}</text>')
    parts.append(f'<circle cx="{vx + 226}" cy="{vy + 116}" r="5" fill="{_C["clay"]}"/>')
    parts.append(f'<circle cx="{vx + 244}" cy="{vy + 104}" r="4.5" fill="{_C["clay"]}"/>')
    parts.append(f'<text class="pf-mono" x="{vx + 232}" y="{vy + 136}" text-anchor="middle" style="fill:{_C["clay"]}">{"Cold / Hospital" if is_en else "차가운 병원감"}</text>')

    for idx, (lbl, val) in enumerate([
        ("EG2 Text LoRA (Top-1)" if is_en else "EG2 텍스트 LoRA Top-1", "34.6% → 39.2% (p=.0002)"),
        ("Cross-Modal LoRA R@1" if is_en else "크로스모달 LoRA R@1", "55.6% → 75.0% (R@10 100%)"),
        ("Pure Vision Finish Feel" if is_en else "순수 이미지 외관느낌", "35.8% → 56.1% (+20.3%p)"),
    ]):
        ry = c1y + 258 + idx * 40
        parts.append(f'<rect class="pf-paper" x="{vx}" y="{ry}" width="{vw}" height="32" rx="6"/>')
        parts.append(f'<text class="pf-lbl" x="{vx + 10}" y="{ry + 20}">{escape(lbl)}</text>')
        parts.append(f'<text class="pf-val" x="{vx + vw - 10}" y="{ry + 20}" text-anchor="end" style="fill:{_C["sage"]}">{escape(val)}</text>')

    # ---- Stage 2: 3-Layer Reranking (cmf/retrieval.py) ----
    c2x, c2y, c2w, c2h = 374, 114, 356, 390
    parts.append(f'<rect class="pf-shadow" x="{c2x}" y="{c2y + 2}" width="{c2w}" height="{c2h}" rx="12"/>')
    parts.append(f'<rect class="pf-card" x="{c2x}" y="{c2y}" width="{c2w}" height="{c2h}" rx="12"/>')
    parts.append(f'<rect class="pf-ochre" x="{c2x + 20}" y="{c2y}" width="36" height="3.5" rx="1.5"/>')
    parts.append(f'<text class="pf-k" x="{c2x + 20}" y="{c2y + 26}" style="fill:{_C["ochre"]}">02 · RERANK · cmf/retrieval.py</text>')
    parts.append(f'<text class="pf-h" x="{c2x + 20}" y="{c2y + 47}">{"Three-Layer Score Re-Ranking" if is_en else "3단 리랭킹 (순위 다시 줄 세우기)"}</text>')
    s2_sub = "Fuses modalities, demotes negations & adapts to pins" if is_en else "다중 신호 결합 + 부정어 감점 + 내 취향 핀 실시간 반영"
    parts.append(f'<text class="pf-sub" x="{c2x + 20}" y="{c2y + 65}">{escape(s2_sub)}</text>')

    layers = [
        ("LAYER 1 · HYBRID RRF (k=60)", "slate", "BM25 + Verified Facets + Dense + Visual" if is_en else "키워드 + 172/190 검증물성 + Dense + 참고사진 결합", "Balances exact texture words & semantic vibe" if is_en else "정확한 물성 단어와 감성 분위기를 동시에 정렬"),
        ("LAYER 2 · NEGATION CLAUSE SPLIT", "clay", "'not cold like hospital' Demotion" if is_en else "'병원처럼 차갑지 않은' 부정 절 자동 감점", "Top-5 cold errors dropped: 4/5 → 0/5 (~46 ms)" if is_en else "Top-5 냉감·병원 오답 4/5 → 0/5 제거 · 반례 분리"),
        ("LAYER 3 · USER FEEDBACK RERANK", "sage", "Pinned Liked (+) vs Rejected (−)" if is_en else "사용자 긍정 핀(+) 우대 · 제외 반례(−) 하향", "Re-ranks live when user clicks Pin / Reject" if is_en else "디자이너가 핀/제외를 누르면 즉시 취향 재정렬"),
    ]
    for l_idx, (lk, ltone, lt, lb) in enumerate(layers):
        ly = c2y + 84 + l_idx * 94
        parts.append(f'<rect x="{c2x + 20}" y="{ly}" width="{c2w - 40}" height="82" rx="8" fill="{_C[ltone + "_tint"]}" stroke="{_C[ltone]}" stroke-width="0.8"/>')
        parts.append(f'<text class="pf-k" x="{c2x + 32}" y="{ly + 20}" style="fill:{_C[ltone]}">{escape(lk)}</text>')
        parts.append(f'<text class="pf-title-sm" x="{c2x + 32}" y="{ly + 42}">{escape(lt)}</text>')
        parts.append(f'<text class="pf-body" x="{c2x + 32}" y="{ly + 62}">{escape(lb)}</text>')

    parts.append(f'<text class="pf-foot" x="{c2x + 20}" y="{c2y + c2h - 14}">{"8 twin physical clusters collapsed (190 → 182 unique)" if is_en else "카테고리 간 중복 촬영 8쌍을 182 실물로 통합 후 순위 산정"}</text>')

    # ---- Stage 3: Citation-Locked Multimodal RAG (cmf/rag.py) ----
    c3x, c3y, c3w, c3h = 754, 114, 342, 390
    parts.append(f'<rect class="pf-shadow" x="{c3x}" y="{c3y + 2}" width="{c3w}" height="{c3h}" rx="12"/>')
    parts.append(f'<rect class="pf-card" x="{c3x}" y="{c3y}" width="{c3w}" height="{c3h}" rx="12"/>')
    parts.append(f'<rect class="pf-sage" x="{c3x + 20}" y="{c3y}" width="36" height="3.5" rx="1.5"/>')
    parts.append(f'<text class="pf-k" x="{c3x + 20}" y="{c3y + 26}" style="fill:{_C["sage"]}">03 · GROUND · cmf/rag.py</text>')
    parts.append(f'<text class="pf-h" x="{c3x + 20}" y="{c3y + 47}">{"Citation-Locked Multimodal RAG" if is_en else "인용 잠금 멀티모달 RAG 요약"}</text>')
    parts.append(f'<text class="pf-sub" x="{c3x + 20}" y="{c3y + 65}">{"Synthesizes evidence strictly from cited cards" if is_en else "없는 물성 창작 0% — 검색된 시편 번호와 사진만 인용"}</text>')

    # Styled UI card mockup
    ux, uy, uw, uh = c3x + 20, c3y + 84, c3w - 40, 268
    parts.append(f'<rect class="pf-paper" x="{ux}" y="{uy}" width="{uw}" height="{uh}" rx="10"/>')
    parts.append(f'<text class="pf-k" x="{ux + 14}" y="{uy + 24}">STUDIO RAG EVIDENCE CARD</text>')
    _pill(parts, ux + uw - 12, uy + 10, "CITED IDs ONLY", "sage", align_right=True, font_size=8.4)
    bullets = [
        ("sage", "Grounded IDs" if is_en else "인용 시편 ID", "[뷰티:055] · [뷰티:060] · [생활:019]"),
        ("slate", "Verified Facets" if is_en else "검증 물성 근거", "Rubber-like · Soft Coating · Solid"),
        ("slate", "Photo Visual Note" if is_en else "참고사진 시각 단서", "Warm diffuse sheen matched Top-3" if is_en else "은은한 확산광·미세 입자 유사도 반영"),
        ("clay", "Rejected Negation" if is_en else "제외된 반례", "[가전:050] cold conflict isolated" if is_en else "[가전:050] 차가운 금속 반례 분리"),
        ("ochre", "Missing Data Guard" if is_en else "결측 실물 경고", "Missing tactile spec → Physical check" if is_en else "촉감 속성 미기재 → 실물 확인 권장"),
    ]
    for b_i, (btone, bh, bd) in enumerate(bullets):
        by = uy + 50 + b_i * 42
        parts.append(f'<rect x="{ux + 12}" y="{by}" width="{uw - 24}" height="34" rx="6" fill="{_C["card"]}" stroke="{_C["line"]}" stroke-width="0.8"/>')
        parts.append(f'<circle cx="{ux + 24}" cy="{by + 17}" r="4" fill="{_C[btone]}"/>')
        parts.append(f'<text class="pf-lbl" x="{ux + 34}" y="{by + 14}" style="font-size:9.6px">{escape(bh)}</text>')
        parts.append(f'<text class="pf-mono" x="{ux + 34}" y="{by + 27}" style="font-size:9px;fill:{_C["ink_2"]}">{escape(bd)}</text>')

    parts.append(f'<text class="pf-foot" x="{c3x + 20}" y="{c3y + c3h - 14}">{"Missing ≠ mismatch: prompts designer to touch sample" if is_en else "결측(빈칸)을 불일치로 오판하지 않고 실물 확인으로 안내"}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def render_finetune_ollama_map_svg(
    stats: Mapping[str, Any] = DEFAULT_REPORT_STATS, *, lang: str = "ko"
) -> str:
    """Render an explainer diagram of v1 vs v2 vs Backbone LoRA and Ollama vs Offline HF."""
    _validate_lang(lang)
    is_en = lang == "en"
    mrl = stats["mrl_adapter"]
    v1_h = mrl["v1_history"]
    v2_h = mrl["v2_history"]

    aria = (
        "Fine-Tuning Audit (v1 MLP vs v2 Adapter vs Backbone LoRA) and Ollama vs HuggingFace Runtime Map"
        if is_en
        else "파인튜닝 3단계 진화(v1·v2·실제 백본 LoRA) 및 Ollama vs 격리 환경 역할 비교도"
    )
    parts = _svg_open(1120, 588, aria)
    parts.append('<rect class="pf-bg" x="0" y="0" width="1120" height="588" rx="14"/>')

    # Upper Section: 3 Evolution Cards
    e_xs = (24, 392, 760)
    ew, eh, ey = 336, 338, 22
    evolutions = [
        {
            "tone": "clay",
            "k": "STAGE 1 · v1 STATIC MLP (35s)",
            "t": "Frozen-Cache 2-Layer Head" if is_en else "v1 35초: 껍데기 MLP만 학습",
            "sub": "Never touched Transformer layers" if is_en else "AI 몸체는 안 건드리고 출력 숫자만 보정",
            "hist": [r["val_top5"] for r in v1_h],
            "cap": "E2 61.9% → E16 54.1% collapse" if is_en else "Epoch 2 정점(61.9%) 후 E16 54.1% 붕괴",
            "items": [
                "Bug 1: 0.35 logit scale + collisions" if is_en else "결함1: InfoNCE 0.35 스케일 · 동일시편 충돌",
                "Bug 2: Centroids vs (u_i, v_j) pairs" if is_en else "결함2: 개인 문장 대신 평균 좌표만 암기",
                "Bug 3: fp16 LoRA instability / swap" if is_en else "결함3: fp16 기울기 불안정 + 메모리 스왑",
            ],
        },
        {
            "tone": "slate",
            "k": "STAGE 2A · v2 FIXED ADAPTER (8–16s)",
            "t": "Bug-Fixed 5-Seed MLP" if is_en else "v2: 3대 버그 수정 5시드 어댑터",
            "sub": "False-neg mask + true (u_i, v_j) pairs" if is_en else "동일시편 마스킹 + 진짜 (사용자,시편) 쌍 학습",
            "hist": [r["val_top5"] for r in v2_h],
            "cap": "E7 60.0% · holds ~58.5% to E16" if is_en else "E7(60.0%) 도달 후 E16까지 58%대 안정",
            "items": [
                "BGE v2+RRF: 68.7% / 70.1% (p=.0002)" if is_en else "BGE v2+RRF 전 분할 유의 개선 (p=.0002)",
                "5-seed SD reported across 3 splits" if is_en else "5시드 평균±SD · 5,000 부트스트랩 검증",
                "Limit: Drops EG2 Top-1 (38.2→32.9%)" if is_en else "한계: 이미 강한 EG2 Top-1은 오히려 하락",
            ],
        },
        {
            "tone": "sage",
            "k": "STAGE 2B · REAL BACKBONE LoRA",
            "t": "Upper Transformer Layers (93–341s)" if is_en else "실제 백본 LoRA (상위층 직접 튜닝)",
            "sub": "float32 LoRA over frozen bfloat16" if is_en else "상위 8층(비전+텍스트)에 float32 LoRA 주입",
            "hist": None,
            "cap": "0.07–0.14% trainable · Zero NaNs" if is_en else "0.07–0.14% 파라미터만 정밀 학습 · NaN 0회",
            "items": [
                "EG2 Text Top-1: 34.6% → 39.2% (p=.0002)" if is_en else "EG2 텍스트 Top-1: 34.6 → 39.2% (p=.0002)",
                "BGE Double-Unseen: 75.1% Top-5 (p=.0008)" if is_en else "BGE 완전미지 Top-5: 66.6 → 75.1% (p=.0008)",
                "2025 Cross-Modal R@1: 55.6% → 75.0%" if is_en else "2025 크로스모달 R@1: 55.6 → 75.0% (p=.0004)",
            ],
        },
    ]

    for idx, ev in enumerate(evolutions):
        ex = e_xs[idx]
        tone = ev["tone"]
        parts.append(f'<rect class="pf-shadow" x="{ex}" y="{ey + 2}" width="{ew}" height="{eh}" rx="12"/>')
        parts.append(f'<rect class="pf-card" x="{ex}" y="{ey}" width="{ew}" height="{eh}" rx="12"/>')
        parts.append(f'<rect class="pf-{tone}" x="{ex + 20}" y="{ey}" width="36" height="3.5" rx="1.5"/>')
        parts.append(f'<text class="pf-k" x="{ex + 20}" y="{ey + 26}" style="fill:{_C[tone]}">{escape(ev["k"])}</text>')
        parts.append(f'<text class="pf-h" x="{ex + 20}" y="{ey + 47}">{escape(ev["t"])}</text>')
        parts.append(f'<text class="pf-sub" x="{ex + 20}" y="{ey + 65}">{escape(ev["sub"])}</text>')

        # Visual plot box inside evolution card
        bx, by, bw, bh = ex + 20, ey + 80, ew - 40, 108
        parts.append(f'<rect class="pf-paper" x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="8"/>')
        if ev["hist"] is not None:
            pts = [(bx + 14 + (bw - 28) * (i / 15.0), by + 16 + (bh - 40) * (1.0 - (v - 52.0) / 12.0)) for i, v in enumerate(ev["hist"])]
            d_str = " ".join(("M" if i == 0 else "L") + f" {px:.1f} {py:.1f}" for i, (px, py) in enumerate(pts))
            parts.append(f'<path d="{d_str}" fill="none" stroke="{_C[tone]}" stroke-width="2.4"/>')
            for i, (px, py) in enumerate(pts):
                if i in (0, 1, 6, 15):
                    parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.4" fill="{_C[tone]}"/>')
        else:
            # Draw Frozen Lower Layers + LoRA float32 Upper Layers visual motif
            for bi, (blk_lbl, is_lora) in enumerate([
                ("Lower Layers (Frozen bfloat16)" if is_en else "하위 기본 층 (동결 bfloat16)", False),
                ("Middle Layers (Frozen bfloat16)" if is_en else "중간 기본 층 (동결 bfloat16)", False),
                ("Top-8 Text / 4T+2V (+ LoRA float32)" if is_en else "상위 8층 / 텍스트4+비전2 (+ LoRA float32)", True),
            ]):
                ly = by + 10 + bi * 24
                bg_b = _C["sage_tint"] if is_lora else _C["card"]
                bd_b = _C["sage"] if is_lora else _C["line"]
                fg_b = _C["sage"] if is_lora else _C["stone"]
                parts.append(f'<rect x="{bx + 12}" y="{ly}" width="{bw - 24}" height="19" rx="4" fill="{bg_b}" stroke="{bd_b}" stroke-width="0.9"/>')
                parts.append(f'<text class="pf-mono" x="{bx + bw/2:.1f}" y="{ly + 13}" text-anchor="middle" style="fill:{fg_b};font-size:9px;font-weight:700">{escape(blk_lbl)}</text>')
        parts.append(f'<text class="pf-mono" x="{bx + bw / 2:.1f}" y="{by + bh - 8}" text-anchor="middle" style="fill:{_C[tone]};font-size:9.2px;font-weight:700">{escape(ev["cap"])}</text>')

        for i_row, line in enumerate(ev["items"]):
            iy = ey + 206 + i_row * 40
            parts.append(f'<rect x="{bx}" y="{iy}" width="{bw}" height="32" rx="6" fill="{_C[tone + "_tint"]}"/>')
            parts.append(f'<text class="pf-lbl" x="{bx + 10}" y="{iy + 20}" style="font-size:9.8px">{escape(line)}</text>')

    # Lower Section: Runtime Comparison (Ollama vs .venv-eg2)
    rx1, rx2, ry, rw, rh = 24, 570, 380, 526, 186
    runtimes = [
        (
            rx1,
            "ochre",
            "RUNTIME A · OLLAMA (NORMAL MAC SHELL)" if is_en else "실행 환경 A · Ollama (일반 맥 터미널)",
            "Inference Only · Fast Web Studio Scoring" if is_en else "추론 전용 · 웹 스튜디오 실시간 검색용",
            [
                ("Role" if is_en else "역할", "Generates embeddings via /api/embed only" if is_en else "문장·사진 벡터 뽑기 전용 (백프로파게이션 API 없음)"),
                ("Command" if is_en else "실행법", "ollama pull embeddinggemma-2:440m-bf16-text-vision"),
                ("Sandbox Note" if is_en else "참고사항", "Blocked inside sandbox TLS proxy; works directly on Mac" if is_en else "에이전트 TLS 프록시에만 막힘 · 일반 터미널선 정상 작동"),
            ],
        ),
        (
            rx2,
            "sage",
            "RUNTIME B · ISOLATED .venv-eg2 (HF APACHE 2.0)" if is_en else "실행 환경 B · 격리 .venv-eg2 (PyTorch LoRA)",
            "Full Offline Backprop + LoRA + Evaluation" if is_en else "실제 LoRA 학습 + 오프라인 재현 연구용",
            [
                ("Role" if is_en else "역할", "Trains float32 LoRA over bfloat16 EmbeddingGemma 2" if is_en else "Apache 2.0 EG2 가중치로 직접 LoRA 역전파 학습"),
                ("Stack" if is_en else "구성", "Python 3.12 · torch 2.15 MPS · transformers 5.27 (Offline)"),
                ("Verified" if is_en else "검증완료", "HF_HUB_OFFLINE=1 · All 9 ML & LoRA unit tests passing" if is_en else "완전 오프라인(HF_HUB_OFFLINE=1) · ML 테스트 9/9 통과"),
            ],
        ),
    ]
    for rx, rtone, rk, rt, rrows in runtimes:
        parts.append(f'<rect class="pf-shadow" x="{rx}" y="{ry + 2}" width="{rw}" height="{rh}" rx="12"/>')
        parts.append(f'<rect class="pf-card" x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="12"/>')
        parts.append(f'<rect class="pf-{rtone}" x="{rx + 20}" y="{ry}" width="36" height="3.5" rx="1.5"/>')
        parts.append(f'<text class="pf-k" x="{rx + 20}" y="{ry + 25}" style="fill:{_C[rtone]}">{escape(rk)}</text>')
        parts.append(f'<text class="pf-h" x="{rx + 20}" y="{ry + 46}">{escape(rt)}</text>')
        for rr_i, (rl, rv) in enumerate(rrows):
            rry = ry + 64 + rr_i * 38
            parts.append(f'<rect class="pf-paper" x="{rx + 20}" y="{rry}" width="{rw - 40}" height="30" rx="6"/>')
            parts.append(f'<text class="pf-val" x="{rx + 32}" y="{rry + 19}" style="fill:{_C[rtone]};font-size:9.5px">{escape(rl)}</text>')
            parts.append(f'<text class="pf-body" x="{rx + 114}" y="{rry + 19}" style="font-size:9.8px">{escape(rv)}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def render_research_insights_atlas_svg(
    stats: Mapping[str, Any] = DEFAULT_REPORT_STATS, *, lang: str = "ko"
) -> str:
    """Render a 2x3 visual atlas connecting verified empirical findings to concrete design decisions."""
    _validate_lang(lang)
    is_en = lang == "en"
    aria = (
        "Multimodal CMF Empirical Insights to System Design Decisions Atlas"
        if is_en
        else "데이터 실측 인사이트 → 시스템 설계 결정 6대 매핑 아틀라스"
    )
    parts = _svg_open(1120, 562, aria)
    parts.append('<rect class="pf-bg" x="0" y="0" width="1120" height="562" rx="14"/>')

    # Header card
    parts.append('<rect class="pf-shadow" x="24" y="22" width="1072" height="66" rx="12"/>')
    parts.append('<rect class="pf-card" x="24" y="20" width="1072" height="66" rx="12"/>')
    parts.append(f'<text class="pf-k" x="44" y="40">FROM EMPIRICAL FINDING TO HCI &amp; AI DESIGN</text>')
    parts.append(f'<text class="pf-h-lg" x="44" y="66">{"Six Evidence-Backed Insights Shaping Multimodal CMF" if is_en else "데이터에서 나온 6가지 발견 → 스튜디오·AI 설계로 연결한 인사이트 지도"}</text>')

    insights = [
        ("I1", "slate", "1-RATER vs 10-RATER GAP" if is_en else "개인 의도의 암묵성", "Top-1: 10.8% (1 user) → 64.5% (10)" if is_en else "1명 응답 Top-1 10.8% vs 10명 64.5%", "One person's brief omits visual tacit cues." if is_en else "혼자 처음 적는 단어만으론 원하는 물성이 89% 누락.", "Single-facet 1:1 contrast (0/3→3/3) + blind QBC." if is_en else "1:1 단일속성 대비(3/3) + 첫 선택 잠금 QBC로 기준 도출."),
        ("I2", "clay", "SYNONYM EXPANSION BACKFIRE" if is_en else "자동 단어 확장의 역효과", "Auto-Expand BM25: -1.21%p Top-5" if is_en else "자동 확장 시 이탈 221건 vs 개선 171건", "Harms comparison (43%), color (36%), negation (13%)." if is_en else "비교(43%)·소재(36%)·부정(13%) 문장의 핵심 맥락 훼손.", "Drop auto-expand; split negations (4/5→0/5 cold fix)." if is_en else "자동 확장 폐기, 한국어 부정절만 분리 감점(오답 0/5)."),
        ("I3", "ochre", "LEXICAL ILLUSION ACROSS USERS" if is_en else "추상 감성어의 '같은 말·다른 뜻'", "'질감' H=0.961 (167) vs '우드' H=0.428 (11)" if is_en else "'질감' 167종 분산(H .961) vs '우드' 11종 집중(.428)", "Vague words let teammates think they agree prematurely." if is_en else "모호한 감성어는 팀원끼리 같은 말 쓰고도 다른 시편 선택.", "Track B 2×2 diagnosis + Lexicon-Referent Bridge." if is_en else "팀 2×2 오해 진단 + 어휘-지시대상 브리지 & BGE-M3(.65)."),
        ("I4", "slate", "STATIC ADAPTER vs STRONG BACKBONE" if is_en else "껍데기 학습 vs 진짜 백본 LoRA", "Static MLP: BGE ↑ vs EG2 Top-1 -5.3%p" if is_en else "정적 MLP가 BGE는 올려도 EG2 Top-1은 하락", "Frozen projection bottlenecks already crisp representations." if is_en else "성능 좋은 EG2 모델엔 얇은 후처리 MLP가 오히려 독이 됨.", "Upper-layer fp32 LoRA lifts EG2 +4.7%p & R@1 +19.4%p." if is_en else "상위 트랜스포머 층 직접 LoRA로 EG2·BGE 모두 유의 상승."),
        ("I5", "sage", "PURE VISUAL FINISH SIGNAL" if is_en else "텍스트 0% 순수 이미지의 힘", "EG2 Vision Finish Feel: 35.8% → 56.1%" if is_en else "EG2 비전 외관느낌 +20.3%p · 크로스모달 LoRA R@1 75%", "Photos carry micro-grain & warmth words fail to name." if is_en else "글로 설명 못 한 광택·입자·온기를 사진 임베딩이 직접 포착.", "Drag/paste ref-photo UX v2.1 + citation-locked RAG." if is_en else "참고사진 드래그/붙여넣기 UX v2.1 + 인용 잠금 RAG 탑재."),
        ("I6", "sage", "KEYWORD COMPRESSION LOSS" if is_en else "키워드 요약 시 뉘앙스 소실", "Within-set Gap drops .0408 → .0234" if is_en else "원문을 키워드로만 줄이면 세트 Gap .041 → .023 급락", "Over-summarizing sensory text erases subtle CMF differences." if is_en else "디자이너의 자유 문장을 단어로 자르면 미세 감성 변별력 손실.", "Keep full affective prose + 182 physical clusters." if is_en else "원문 통문장 + 중복 제거 182 실물 사진을 나란히 보존."),
    ]
    xs = (24, 388, 752)
    ys = (102, 330)
    cw, ch = 344, 214
    for idx, (inum, itone, ik, i_stat, i_why, i_act) in enumerate(insights):
        ix = xs[idx % 3]
        iy = ys[idx // 3]
        parts.append(f'<rect class="pf-shadow" x="{ix}" y="{iy + 2}" width="{cw}" height="{ch}" rx="12"/>')
        parts.append(f'<rect class="pf-card" x="{ix}" y="{iy}" width="{cw}" height="{ch}" rx="12"/>')
        parts.append(f'<path d="M {ix} {iy + 78} V {iy + 12} Q {ix} {iy} {ix + 12} {iy} H {ix + cw - 12} Q {ix + cw} {iy} {ix + cw} {iy + 12} V {iy + 78} Z" fill="{_C[itone + "_tint"]}"/>')
        parts.append(f'<line class="pf-axis" x1="{ix}" y1="{iy + 78}" x2="{ix + cw}" y2="{iy + 78}"/>')
        parts.append(f'<text class="pf-k" x="{ix + 18}" y="{iy + 24}" style="fill:{_C[itone]}">{inum} · {escape(ik)}</text>')
        parts.append(f'<text class="pf-h" x="{ix + 18}" y="{iy + 49}" style="font-size:13.2px">{escape(i_stat)}</text>')
        parts.append(f'<text class="pf-sub" x="{ix + 18}" y="{iy + 67}">{escape("EMPIRICAL EVIDENCE" if is_en else "데이터 실측 사실")}</text>')
        parts.append(f'<text class="pf-body" x="{ix + 18}" y="{iy + 104}">{escape(i_why)}</text>')
        parts.append(f'<rect x="{ix + 18}" y="{iy + 124}" width="{cw - 36}" height="72" rx="8" fill="{_C["paper"]}" stroke="{_C["line"]}" stroke-width="0.8"/>')
        parts.append(f'<text class="pf-k" x="{ix + 30}" y="{iy + 144}" style="fill:{_C[itone]}">{"→ DESIGN ACTION" if is_en else "→ 시스템/AI 설계 결정"}</text>')
        parts.append(f'<text class="pf-lbl" x="{ix + 30}" y="{iy + 169}">{escape(i_act)}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


# =============================================================================
# B. 10 Standalone ACM CHI/UIST Paper-Ready Figures (760 x 440, white ground)
# =============================================================================


def _paper_frame(
    fig_num: str,
    kicker: str,
    title: str,
    sub: str,
    footer: str,
    aria: str,
    *,
    width: int = 760,
    height: int = 440,
    tone: str = "slate",
) -> tuple[list[str], float, float, float, float]:
    parts = _svg_open(width, height, aria)
    parts.append(f'<rect x="0" y="0" width="{width}" height="{height}" fill="{_C["card"]}" stroke="{_C["line"]}" stroke-width="1" rx="6"/>')
    parts.append(f'<text class="pf-k" x="24" y="28" style="fill:{_C[tone]}">{escape(fig_num)} · {escape(kicker)}</text>')
    parts.append(f'<text class="pf-h-lg" x="24" y="51" style="font-size:15.5px">{escape(title)}</text>')
    parts.append(f'<text class="pf-sub" x="24" y="69">{escape(sub)}</text>')
    parts.append(f'<line class="pf-axis" x1="24" y1="80" x2="{width - 24}" y2="80"/>')
    parts.append(f'<line class="pf-grid" x1="24" y1="{height - 34}" x2="{width - 24}" y2="{height - 34}"/>')
    parts.append(f'<text class="pf-foot" x="24" y="{height - 15}">{escape(footer)}</text>')
    return parts, 24.0, 92.0, float(width - 48), float(height - 134)


def _hbars_panel(
    parts: list[str],
    px: float,
    py: float,
    pw: float,
    rows: Sequence[tuple[str, float, str, str]],
    *,
    max_val: float = 100.0,
    label_w: float = 196.0,
    row_step: float = 42.0,
    ticks: Sequence[int] = (0, 25, 50, 75, 100),
) -> None:
    bx = px + label_w
    bw = pw - label_w - 184.0
    chart_h = len(rows) * row_step
    for t in ticks:
        gx = bx + bw * (t / max_val)
        parts.append(f'<line class="pf-grid-dot" x1="{gx:.1f}" y1="{py}" x2="{gx:.1f}" y2="{py + chart_h}"/>')
        parts.append(f'<text class="pf-mono" x="{gx:.1f}" y="{py + chart_h + 15}" text-anchor="middle">{t}%</text>')
    parts.append(f'<line class="pf-axis" x1="{bx}" y1="{py}" x2="{bx}" y2="{py + chart_h}"/>')
    for i, (lbl, val, tone, note) in enumerate(rows):
        ry = py + i * row_step + 7
        is_best = i == len(rows) - 1
        txt_fill = _C["stone"] if tone == "shuffle" else _C[tone]
        parts.append(f'<text class="{"pf-lbl-b" if is_best else "pf-lbl"}" x="{px}" y="{ry + 17}">{escape(lbl)}</text>')
        parts.append(f'<rect class="pf-{tone}" x="{bx}" y="{ry + 4}" width="{max(4.0, bw * min(1.0, val / max_val)):.1f}" height="18" rx="2.5"/>')
        parts.append(f'<text class="pf-val" x="{bx + bw * min(1.0, val / max_val) + 8:.1f}" y="{ry + 17}" style="fill:{txt_fill}">{escape(note)}</text>')


def render_fig01_prior_signal_svg(stats: Mapping[str, Any] = DEFAULT_REPORT_STATS, *, lang: str = "ko") -> str:
    _validate_lang(lang)
    is_en = lang == "en"
    prior = stats["prior_confirmed"]
    parts, px, py, pw, _ = _paper_frame(
        "FIG 01",
        "PRIOR VERIFIED CORPUS (180 SPECIMENS · final/INDEX.md)",
        "Affective Text Discriminates Specimens Above Shuffle & Scales With Pooling" if is_en else "감성 언어 변별력(셔플 대조) 및 응답자 집계(1→10명) 효과",
        "Within-set openai-3-large across 5 disjoint sets (A–E, 36 each, 4,032 responses)" if is_en else "5개 비중복 세트(각 36종) 4,032건 응답 · 라벨 셔플 대조군과 1명→10명 합산 효과",
        "Confirmed baseline (smartCMF-quantitative/final/INDEX.md); keyword compression shrinks gap .0408 → .0234." if is_en else "확정 기준선(final/INDEX.md); 원문을 키워드로 압축 시 세트 내 변별 Gap .0408 → .0234 하락",
        "Figure 01 Prior Signal and Pooling Effect",
        tone="sage",
    )
    # Left chart: Pairwise AUC, Top-5, Top-1 vs Shuffle
    parts.append(f'<text class="pf-k" x="{px}" y="{py + 12}">{"MODEL vs LABEL SHUFFLE" if is_en else "세트 내 판별력 vs 라벨 셔플"}</text>')
    lx, lw = px + 116, 224.0
    for idx, (lbl, v_act, v_shf) in enumerate([
        ("Pairwise AUC", prior["auc"], prior["shuffle_auc"]),
        ("Top-5 Hit", prior["top5"], prior["shuffle_top5"]),
        ("Top-1 Hit", prior["top1"], prior["shuffle_top1"]),
    ]):
        ry = py + 34 + idx * 66
        parts.append(f'<text class="pf-lbl" x="{px}" y="{ry + 16}">{escape(lbl)}</text>')
        parts.append(f'<rect class="pf-sage" x="{lx}" y="{ry}" width="{lw * v_act / 100.0:.1f}" height="18" rx="3"/>')
        parts.append(f'<text class="pf-val" x="{lx + lw * v_act / 100.0 + 7:.1f}" y="{ry + 13}" style="fill:{_C["sage"]}">{v_act:.1f}%</text>')
        parts.append(f'<rect class="pf-shuffle" x="{lx}" y="{ry + 22}" width="{max(4.0, lw * v_shf / 100.0):.1f}" height="10" rx="2"/>')
        parts.append(f'<text class="pf-mono" x="{lx + max(4.0, lw * v_shf / 100.0) + 7:.1f}" y="{ry + 31}">{"shuffle" if is_en else "셔플"} {v_shf:.1f}%</text>')

    # Right panel: Pooling 1 -> 10 & Keyword Gap
    rx = 420.0
    parts.append(f'<line class="pf-axis" x1="{rx - 18}" y1="{py}" x2="{rx - 18}" y2="{py + 296}"/>')
    parts.append(f'<text class="pf-k" x="{rx}" y="{py + 12}">{"WHY SCAFFOLDING IS NEEDED" if is_en else "스캐폴딩이 필요한 이유 (개인 병목)"}</text>')
    for c_i, (ct, c_val1, c_val2, c_sub, tone) in enumerate([
        ("1-Rater vs 10-Rater Top-1" if is_en else "1명 vs 10명 응답 합산 Top-1", "10.8%", "64.5%", "Single designer misses physical facets" if is_en else "1명이 처음 쓴 글만으론 변별 10.8% → 대비 탐색 필수", "slate"),
        ("Raw Prose vs Keywords Gap" if is_en else "원문 보존 vs 키워드 축약 Gap", ".0408", ".0234", "Keyword-only summaries lose nuance" if is_en else "단어로 요약할수록 시편 간 차이(.041→.023) 소실", "ochre"),
    ]):
        cy = py + 32 + c_i * 124
        parts.append(f'<rect class="pf-paper" x="{rx}" y="{cy}" width="316" height="108" rx="8"/>')
        parts.append(f'<text class="pf-title-sm" x="{rx + 14}" y="{cy + 24}">{escape(ct)}</text>')
        parts.append(f'<text class="pf-val-lg" x="{rx + 14}" y="{cy + 62}"><tspan style="fill:{_C["stone"]}">{c_val1}</tspan> → <tspan style="fill:{_C[tone]}">{c_val2}</tspan></text>')
        parts.append(f'<text class="pf-foot" x="{rx + 14}" y="{cy + 88}">{escape(c_sub)}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def render_fig02_lopo_progression_svg(stats: Mapping[str, Any] = DEFAULT_REPORT_STATS, *, lang: str = "ko") -> str:
    _validate_lang(lang)
    is_en = lang == "en"
    m0 = stats["m0_bm25"]
    dense = stats["dense_lopo"]
    eg2 = dense["eg2_dense_768"]
    parts, px, py, pw, _ = _paper_frame(
        "FIG 02",
        "WITHIN-SET LOPO · 112 PARTICIPANTS · 4,032 QUERIES",
        "Retrieval Progression From Lexical BM25 to EmbeddingGemma 2 (768d)" if is_en else "참가자 홀드아웃(LOPO) 모델별 Top-5 검색 성능 비교",
        "Equal-weighted 5-set macro mean (set_macro) · Apple M3 Pro MPS · frozen zero-shot" if is_en else "5개 세트 동일 가중 평균(set_macro) · 추가 학습 없는 동결(Zero-Shot) 실측",
        f"Auto-Expand loses 221 vs gains 171 queries; naive 1:1 BM25+EG2 RRF drops to {dense['eg2_rrf']['top5']:.2f}%." if is_en else f"자동확장 BM25는 221건 이탈로 오히려 하락; 단순 BM25+EG2 RRF는 {dense['eg2_rrf']['top5']:.2f}%로 약한 BM25가 발목을 잡음",
        "Figure 02 Within-Set LOPO Retrieval Progression",
        tone="slate",
    )
    rows = [
        ("Auto-Expanded BM25" if is_en else "자동 확장 BM25 (대조군)", m0["set_macro_expanded"]["top5"], "clay", f"{m0['set_macro_expanded']['top5']:.2f}% (Top-1 {m0['set_macro_expanded']['top1']:.1f}%)"),
        ("Raw BM25 (M0 Baseline)" if is_en else "원문 BM25 (기준선)", m0["set_macro_raw"]["top5"], "stone", f"{m0['set_macro_raw']['top5']:.2f}% (nDCG .445)"),
        ("BGE-M3 Dense (1024d)", dense["bge_m3_dense"]["top5"], "shuffle", f"{dense['bge_m3_dense']['top5']:.2f}% (nDCG .503)"),
        ("KoSimCSE + BM25 RRF", dense["kosimcse_rrf"]["top5"], "ochre", f"{dense['kosimcse_rrf']['top5']:.2f}% (nDCG .504)"),
        ("BGE-M3 + BM25 RRF", dense["bge_m3_rrf"]["top5"], "slate", f"{dense['bge_m3_rrf']['top5']:.2f}% (nDCG .523)"),
        ("EmbeddingGemma 2 (768d)", eg2["top5"], "sage", f"{eg2['top5']:.2f}% (+15.64%p · nDCG .569)"),
    ]
    _hbars_panel(parts, px, py + 8, pw, rows, max_val=80.0, label_w=172.0, row_step=44.0, ticks=(0, 20, 40, 60, 80))
    parts.append("</svg>")
    return "\n".join(parts)


def render_fig03_three_splits_svg(stats: Mapping[str, Any] = DEFAULT_REPORT_STATS, *, lang: str = "ko") -> str:
    _validate_lang(lang)
    is_en = lang == "en"
    splits = stats["mrl_adapter"]["three_splits"]
    parts, px, py, pw, _ = _paper_frame(
        "FIG 03",
        "STRICT DISJOINT GENERALIZATION · 5-SEED BOOTSTRAP (n=5,000)",
        "Performance Across Unseen Users, Unseen Specimens & Double-Unseen Splits" if is_en else "3종 엄격 미지 분할 일반화 검증 (5시드 평균 ± 부트스트랩 p값)",
        "Top-5 accuracy across 3 disjoint evaluation regimes; zero user/specimen leakage" if is_en else "미지 참가자(828) · 미지 시편(784) · 둘 다 처음(161) 분할에서 일관된 성능 검증",
        "p-values from 5,000 paired bootstraps vs frozen baselines; BGE v2+RRF significant on all 3 splits." if is_en else "5,000회 짝지어진 부트스트랩 유의성 검정 · BGE LoRA 1024d는 완전 미지 분할서 75.14% 달성 (p=.0008)",
        "Figure 03 Three-Split Disjoint Generalization",
        tone="slate",
    )
    leg = [("stone", "BM25"), ("shuffle", "Frozen BGE" if is_en else "동결 BGE"), ("slate", "BGE v2+RRF (5s)"), ("ochre", "Frozen EG2" if is_en else "동결 EG2"), ("sage", "LoRA / EG2 v2")]
    lx = px
    for tone, ltxt in leg:
        parts.append(f'<rect class="pf-{tone}" x="{lx:.1f}" y="{py + 4}" width="10" height="8" rx="2"/>')
        parts.append(f'<text class="pf-mono" x="{lx + 15:.1f}" y="{py + 12}">{escape(ltxt)}</text>')
        lx += 15 + _text_width(ltxt, 9.5) + 18

    bx, bw = px + 216, 408.0
    for pct in (25, 50, 75):
        gx = bx + bw * (pct / 85.0)
        parts.append(f'<line class="pf-grid-dot" x1="{gx:.1f}" y1="{py + 28}" x2="{gx:.1f}" y2="{py + 288}"/>')
        parts.append(f'<text class="pf-mono" x="{gx:.1f}" y="{py + 303}" text-anchor="middle">{pct}%</text>')

    specs = [
        ("unseen_participant", "Unseen Users (828q)" if is_en else "미지 참가자 (828질의)", "EG2 LoRA Top-1 +4.7%p (p=.0002)", splits["unseen_participant"]["eg2_lora_256d"]),
        ("unseen_specimen", "Unseen Specimens (784q)" if is_en else "미지 시편 (784질의)", "BGE v2+RRF p=.0004 (±0.51)", splits["unseen_specimen"]["eg2_v2"]),
        ("double_unseen", "Double Unseen (161q)" if is_en else "완전 미지 (161질의)", "BGE LoRA 75.1% (p=.0008)", splits["double_unseen"]["bge_lora_1024d"]),
    ]
    for si, (sk, st, sn, fifth_v) in enumerate(specs):
        sp = splits[sk]
        sy0 = py + 32 + si * 86
        if si > 0:
            parts.append(f'<line class="pf-grid" x1="{px}" y1="{sy0 - 6}" x2="{px + pw}" y2="{sy0 - 6}"/>')
        parts.append(f'<text class="pf-title-sm" x="{px}" y="{sy0 + 22}">{escape(st)}</text>')
        parts.append(f'<text class="pf-mono" x="{px}" y="{sy0 + 42}" style="fill:{_C["sage"]};font-weight:700">{escape(sn)}</text>')
        bars = [("stone", sp["bm25"]), ("shuffle", sp["bge_frozen"]), ("slate", sp["bge_v2_rrf"]), ("ochre", sp["eg2_frozen"]), ("sage", fifth_v)]
        for bi, (btone, bv) in enumerate(bars):
            by = sy0 + 4 + bi * 14.5
            w_b = bw * (bv / 85.0)
            parts.append(f'<rect class="pf-{btone}" x="{bx}" y="{by}" width="{w_b:.1f}" height="10" rx="2"/>')
            parts.append(f'<text class="pf-val" x="{bx + w_b + 7:.1f}" y="{by + 8.5}" style="font-size:9.5px">{bv:.1f}%</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def render_fig04_training_dynamics_svg(stats: Mapping[str, Any] = DEFAULT_REPORT_STATS, *, lang: str = "ko") -> str:
    _validate_lang(lang)
    is_en = lang == "en"
    v1_h = stats["mrl_adapter"]["v1_history"]
    v2_h = stats["mrl_adapter"]["v2_history"]
    parts, px, py, pw, _ = _paper_frame(
        "FIG 04",
        "ABLATION · LOSS & PAIR SAMPLING FIX (v1 vs v2)",
        "Fixing InfoNCE Scale & Pair Sampling Eliminates Post-Epoch-2 Collapse" if is_en else "초기 v1 과적합 붕괴(35초) vs 결함 수정 v2 학습 곡선 안정화",
        "Held-out validation Top-5 (23 unseen users) across Epochs 1–16 on BGE-M3" if is_en else "검증 참가자 23명 기준 Epoch 1–16 변화 · v1의 E2 정점 후 급락 문제를 v2에서 해소",
        "v1 bugs: 0.35 logit scale, centroid sampling, fp16 precision; v2 holds val nDCG@10 .4871 through E11–E16." if is_en else "v1 결함(0.35 스케일·중심점 샘플링·fp16) 수정 후 v2는 E7 최고점 60.02%, E16까지 58%대 유지",
        "Figure 04 Training Dynamics v1 vs v2",
        tone="clay",
    )
    gx, gy, gw, gh = px + 44, py + 24, pw - 60, 240.0
    for pct in (52, 55, 58, 61, 64):
        yp = gy + gh * (1.0 - (pct - 52.0) / 13.0)
        parts.append(f'<line class="pf-grid-dot" x1="{gx}" y1="{yp:.1f}" x2="{gx + gw}" y2="{yp:.1f}"/>')
        parts.append(f'<text class="pf-mono" x="{gx - 8}" y="{yp + 3:.1f}" text-anchor="end">{pct}%</text>')
    parts.append(f'<line class="pf-axis" x1="{gx}" y1="{gy + gh}" x2="{gx + gw}" y2="{gy + gh}"/>')
    for ep in range(1, 17):
        xp = gx + gw * ((ep - 1) / 15.0)
        if ep in (1, 2, 4, 7, 10, 13, 16):
            parts.append(f'<text class="pf-mono" x="{xp:.1f}" y="{gy + gh + 18}" text-anchor="middle">E{ep}</text>')
    for pts_raw, color, dash in [
        (v1_h, _C["clay"], "6 3"),
        (v2_h, _C["slate"], ""),
    ]:
        pts = [(gx + gw * ((r["epoch"] - 1) / 15.0), gy + gh * (1.0 - (r["val_top5"] - 52.0) / 13.0), r["epoch"], r["val_top5"]) for r in pts_raw]
        d_s = " ".join(("M" if i == 0 else "L") + f" {x:.1f} {y:.1f}" for i, (x, y, _, _) in enumerate(pts))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<path d="{d_s}" fill="none" stroke="{color}" stroke-width="2.6"{da}/>')
        for x, y, ep, _ in pts:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.6" fill="{color}"/>')

    parts.append(f'<line x1="{gx}" y1="{py + 8}" x2="{gx + 24}" y2="{py + 8}" stroke="{_C["clay"]}" stroke-width="2.4" stroke-dasharray="5 3"/>')
    parts.append(f'<text class="pf-lbl" x="{gx + 30}" y="{py + 12}">{"v1 Buggy MLP (peaks E2 61.9%, drops 54.1%)" if is_en else "v1 결함 MLP (E2 61.9% 후 54.1% 붕괴)"}</text>')
    parts.append(f'<line x1="{gx + 340}" y1="{py + 8}" x2="{gx + 364}" y2="{py + 8}" stroke="{_C["slate"]}" stroke-width="2.8"/>')
    parts.append(f'<text class="pf-lbl" x="{gx + 370}" y="{py + 12}">{"v2 Fixed Adapter (peaks E7 60.0%, stable ~58.5%)" if is_en else "v2 수정 어댑터 (E7 60.0% · 안정 유지)"}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def render_fig05_backbone_lora_text_svg(stats: Mapping[str, Any] = DEFAULT_REPORT_STATS, *, lang: str = "ko") -> str:
    _validate_lang(lang)
    is_en = lang == "en"
    lora = stats["mrl_adapter"]["backbone_lora"]
    eg_l = lora["eg2_unseen_participant"]
    bg_l = lora["bge_double_unseen"]
    parts, px, py, pw, _ = _paper_frame(
        "FIG 05",
        "REAL TRANSFORMER BACKBONE LoRA (<0.14% PARAMS · MPS)",
        "Upper-Layer Backbone LoRA Improves Both EG2 Top-1 & BGE Double-Unseen" if is_en else "상위층 트랜스포머 백본 LoRA 실제 학습 결과 (EG2 & BGE-M3)",
        "Last-8 encoder layers in float32 over frozen bfloat16 (93–172s/run, zero NaNs)" if is_en else "상위 8개 층에 float32 LoRA만 미세조정 (전체 파라미터 0.07–0.14%, NaN 0회)",
        "Overcomes post-hoc MLP Top-1 drop on EG2 (+4.66%p, p=.0002) and lifts BGE double-unseen Top-5 +8.57%p (p=.0008)." if is_en else "정적 MLP가 못 올린 EG2 Top-1(+4.66%p)과 BGE 완전미지 Top-5(+8.57%p) 모두 통계적으로 유의하게 향상",
        "Figure 05 Upper-Layer Text Backbone LoRA",
        tone="sage",
    )
    for ci, (cx, ctitle, csub, metrics) in enumerate([
        (
            px,
            "EG2 Text · Unseen Users (828q)" if is_en else "EG2 텍스트 · 미지 참가자 (828질의)",
            "370,688 params (0.1366%) · 172s",
            [
                ("Top-1", eg_l["frozen_top1"], eg_l["lora_top1"], "+4.7%p (p=.0002)"),
                ("Top-5 (256d)", eg_l["frozen_top5"], 73.44, "+1.0%p (3× smaller)" if is_en else "+1.0%p (3배 압축)"),
                ("Top-10", 86.11, eg_l["lora_top10"], "+1.3%p"),
                ("nDCG@10 (×100)", eg_l["frozen_ndcg10"] * 100.0, eg_l["lora_ndcg10"] * 100.0, ".587 → .618 (p=.0002)"),
            ],
        ),
        (
            px + 366,
            "BGE-M3 · Double Unseen (161q)" if is_en else "BGE-M3 · 완전 미지 (161질의)",
            "393,216 params (0.0692%) · 93s",
            [
                ("Top-1", bg_l["frozen_top1"], bg_l["lora_top1"], "+4.9%p (RRF p=.007)"),
                ("Top-5", bg_l["frozen_top5"], bg_l["lora_top5"], "+8.6%p (p=.0008)"),
                ("nDCG@10 (×100)", bg_l["frozen_ndcg10"] * 100.0, 60.65, ".562 → .607 (p=.0002)"),
                ("BM25+LoRA nDCG", 58.75, bg_l["lora_rrf_ndcg10"] * 100.0, ".588 → .625 (p=.0008)"),
            ],
        ),
    ]):
        parts.append(f'<rect class="pf-paper" x="{cx}" y="{py}" width="346" height="296" rx="10"/>')
        parts.append(f'<text class="pf-title-sm" x="{cx + 16}" y="{py + 24}">{escape(ctitle)}</text>')
        parts.append(f'<text class="pf-mono" x="{cx + 16}" y="{py + 40}">{escape(csub)}</text>')
        parts.append(f'<line class="pf-axis" x1="{cx + 16}" y1="{py + 50}" x2="{cx + 330}" y2="{py + 50}"/>')
        for mi, (mn, bval, aval, mnote) in enumerate(metrics):
            my = py + 62 + mi * 58
            parts.append(f'<text class="pf-lbl" x="{cx + 16}" y="{my + 12}">{escape(mn)}</text>')
            parts.append(f'<text class="pf-val" x="{cx + 330}" y="{my + 12}" text-anchor="end" style="fill:{_C["sage"]}">{escape(mnote)}</text>')
            bw_c = 314.0
            parts.append(f'<rect class="pf-card" x="{cx + 16}" y="{my + 18}" width="{bw_c}" height="9" rx="3"/>')
            parts.append(f'<rect class="pf-shuffle" x="{cx + 16}" y="{my + 18}" width="{bw_c * bval / 100.0:.1f}" height="9" rx="3"/>')
            parts.append(f'<rect class="pf-card" x="{cx + 16}" y="{my + 30}" width="{bw_c}" height="12" rx="3"/>')
            parts.append(f'<rect class="pf-sage" x="{cx + 16}" y="{my + 30}" width="{bw_c * aval / 100.0:.1f}" height="12" rx="3"/>')
    parts.append("</svg>")
    return "\n".join(parts)


def render_fig06_pure_vision_svg(stats: Mapping[str, Any] = DEFAULT_REPORT_STATS, *, lang: str = "ko") -> str:
    _validate_lang(lang)
    is_en = lang == "en"
    vis = stats["mrl_adapter"]["vision_audit_182"]
    parts, px, py, pw, _ = _paper_frame(
        "FIG 06",
        "2025 CATALOG PURE VISION k-NN (182 CLUSTERS · ZERO TEXT)",
        "Photo-Only Classification Purity: 64d Optical Features vs. EG2 Vision 768d" if is_en else "텍스트 0% 순수 이미지 k-NN 분류 정확도 (182 실물 클러스터)",
        "Evaluated strictly on photo embeddings with zero text labels or leakage" if is_en else "설명 글자를 모두 제거하고 오직 소재 사진만 보고 재질·색상·외관느낌·카테고리 분류",
        "Finish Feel surges +20.27%p (35.8% → 56.1%); physical twin recovery reaches 87.5% (14/16) across 8 duplicate pairs." if is_en else "육안 질감('외관느낌')이 35.8% → 56.1%(+20.27%p) 급상승; 동일 실물 8쌍 복제 탐지 87.5% (14/16)",
        "Figure 06 Pure Vision k-NN Purity",
        tone="sage",
    )
    parts.append(f'<rect class="pf-shuffle" x="{px}" y="{py + 4}" width="12" height="9" rx="2"/>')
    parts.append(f'<text class="pf-mono" x="{px + 18}" y="{py + 12}">{"64d Handcrafted Visual Features (57.05% Macro)" if is_en else "64d 수작업 시각특성 (평균 57.05%)"}</text>')
    parts.append(f'<rect class="pf-sage" x="{px + 330}" y="{py + 4}" width="12" height="9" rx="2"/>')
    parts.append(f'<text class="pf-mono" x="{px + 348}" y="{py + 12}" style="fill:{_C["sage"]};font-weight:700">{"EmbeddingGemma 2 Vision 768d (68.00% Macro)" if is_en else "EmbeddingGemma 2 비전 768d (평균 68.00%)"}</text>')

    bx, bw = px + 148, 384.0
    for pct in (25, 50, 75, 100):
        gx = bx + bw * (pct / 100.0)
        parts.append(f'<line class="pf-grid-dot" x1="{gx:.1f}" y1="{py + 28}" x2="{gx:.1f}" y2="{py + 278}"/>')
        parts.append(f'<text class="pf-mono" x="{gx:.1f}" y="{py + 295}" text-anchor="middle">{pct}%</text>')
    for idx, f_row in enumerate(vis["facets"]):
        ry = py + 32 + idx * 49
        is_macro = idx == len(vis["facets"]) - 1
        if is_macro:
            parts.append(f'<line class="pf-axis" x1="{px}" y1="{ry - 6}" x2="{px + pw}" y2="{ry - 6}"/>')
        lbl = f_row["en"] if is_en else f_row["ko"]
        w_b = bw * (f_row["vis64"] / 100.0)
        w_e = bw * (f_row["eg2_768"] / 100.0)
        parts.append(f'<text class="{"pf-lbl-b" if is_macro else "pf-lbl"}" x="{px}" y="{ry + 21}">{escape(lbl)}</text>')
        parts.append(f'<rect class="pf-shuffle" x="{bx}" y="{ry + 3}" width="{w_b:.1f}" height="12" rx="3"/>')
        parts.append(f'<rect class="pf-sage" x="{bx}" y="{ry + 18}" width="{w_e:.1f}" height="15" rx="3"/>')
        delta = f_row["eg2_768"] - f_row["vis64"]
        parts.append(f'<text class="pf-val" x="{bx + w_e + 10:.1f}" y="{ry + 29}" style="fill:{_C["sage"]}">{f_row["vis64"]:.1f}% → {f_row["eg2_768"]:.1f}% ({delta:+.1f}%p)</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def render_fig07_crossmodal_lora_svg(stats: Mapping[str, Any] = DEFAULT_REPORT_STATS, *, lang: str = "ko") -> str:
    _validate_lang(lang)
    is_en = lang == "en"
    vis = stats["mrl_adapter"]["vision_audit_182"]
    xm_z = vis["cross_modal_182_zero_shot"]
    xm_l = vis["cross_modal_lora_36"]
    parts, px, py, pw, _ = _paper_frame(
        "FIG 07",
        "CROSS-MODAL TEXT → PHOTO (182 ZERO-SHOT & 36 UNSEEN LoRA)",
        "Korean Affective Queries Retrieve Matching Unseen Material Photos" if is_en else "한국어 감성 문장 → 실물 사진 크로스모달 검색 (영샷 & 미지 36종 LoRA)",
        "Zero-shot hits 83× random on 182 clusters; Last-4 text + Last-2 vision LoRA (0.068% params) hits 75% R@1" if is_en else "학습 전 83배(45.6%) → 상위층(텍스트4+비전2) LoRA 후 미지 36종서 R@1 75.0% · R@10 100% 달성",
        f"Unseen 36-cluster bootstrap MRR delta +.1734 (p=.0004, Wilcoxon p=.0090); 512d LoRA reaches R@1 {xm_l['after_512']['r1']:.2f}% / MRR {xm_l['after_512']['mrr']:.3f}." if is_en else f"미지 36종 5,000 부트스트랩 MRR p=.0004 (Wilcoxon p=.0090); 512d 압축 LoRA는 R@1 {xm_l['after_512']['r1']:.2f}% / MRR {xm_l['after_512']['mrr']:.3f}",
        "Figure 07 Cross-Modal Zero-Shot and Backbone LoRA",
        tone="sage",
    )
    # Left: 182 Zero-Shot summary card
    parts.append(f'<rect class="pf-paper" x="{px}" y="{py}" width="248" height="292" rx="10"/>')
    parts.append(f'<text class="pf-k" x="{px + 14}" y="{py + 22}">{"ZERO-SHOT (182 CLUSTERS)" if is_en else "학습 전 영샷 (182 클러스터)"}</text>')
    parts.append(f'<text class="pf-val-lg" x="{px + 14}" y="{py + 58}" style="fill:{_C["slate"]}">45.6% <tspan style="font-size:12px">R@1 (83×)</tspan></text>')
    parts.append(f'<text class="pf-mono" x="{px + 14}" y="{py + 76}">{"vs 0.55% random · Med Rank 2.0" if is_en else "무작위 0.55% 대비 · 중앙순위 2.0위"}</text>')
    for i, (ml, mv) in enumerate([("Recall@5 (768d)", xm_z["768"]["r5"]), ("Recall@10 (768d)", xm_z["768"]["r10"]), ("Recall@20 (768d)", xm_z["768"]["r20"]), ("Recall@5 (256d MRL)", xm_z["256"]["r5"])]):
        my = py + 96 + i * 44
        parts.append(f'<text class="pf-lbl" x="{px + 14}" y="{my + 12}" style="font-size:9.8px">{ml}</text>')
        parts.append(f'<text class="pf-val" x="{px + 234}" y="{my + 12}" text-anchor="end">{mv:.1f}%</text>')
        parts.append(f'<rect class="pf-card" x="{px + 14}" y="{my + 18}" width="220" height="8" rx="3"/>')
        parts.append(f'<rect class="pf-slate" x="{px + 14}" y="{my + 18}" width="{220 * mv / 100.0:.1f}" height="8" rx="3"/>')

    # Right: Unseen 36-Cluster Cross-Modal LoRA paired bars
    rx = px + 266
    parts.append(f'<rect class="pf-card" x="{rx}" y="{py}" width="{pw - 266}" height="292" rx="10" stroke="{_C["line"]}"/>')
    parts.append(f'<text class="pf-k" x="{rx + 18}" y="{py + 22}" style="fill:{_C["sage"]}">{"UNSEEN 36 CLUSTERS · BACKBONE LoRA (341s)" if is_en else "완전 미지 36종 · 백본 LoRA 전후 (341초 MPS)"}</text>')
    b7, a7 = xm_l["before_768"], xm_l["after_768"]
    bx2, bw2 = rx + 108, 198.0
    for pct in (25, 50, 75, 100):
        gx = bx2 + bw2 * (pct / 100.0)
        parts.append(f'<line class="pf-grid-dot" x1="{gx:.1f}" y1="{py + 42}" x2="{gx:.1f}" y2="{py + 256}"/>')
        parts.append(f'<text class="pf-mono" x="{gx:.1f}" y="{py + 272}" text-anchor="middle">{pct}%</text>')
    for idx, (lbl, bv, av, is_mrr) in enumerate([("Recall@1", b7["r1"], a7["r1"], False), ("Recall@5", b7["r5"], a7["r5"], False), ("Recall@10", b7["r10"], a7["r10"], False), ("MRR (×100)", b7["mrr"] * 100, a7["mrr"] * 100, True)]):
        ry = py + 48 + idx * 52
        parts.append(f'<text class="pf-lbl" x="{rx + 18}" y="{ry + 20}">{lbl}</text>')
        parts.append(f'<rect class="pf-shuffle" x="{bx2}" y="{ry + 2}" width="{bw2 * bv / 100.0:.1f}" height="12" rx="3"/>')
        parts.append(f'<rect class="pf-sage" x="{bx2}" y="{ry + 17}" width="{bw2 * av / 100.0:.1f}" height="15" rx="3"/>')
        vtxt = f"{b7['mrr']:.3f} → {a7['mrr']:.3f}" if is_mrr else f"{bv:.1f}% → {av:.1f}% ({av - bv:+.1f})"
        parts.append(f'<text class="pf-val" x="{bx2 + bw2 * av / 100.0 + 8:.1f}" y="{ry + 28}" style="fill:{_C["sage"]}">{vtxt}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def render_fig08_matryoshka_curve_svg(stats: Mapping[str, Any] = DEFAULT_REPORT_STATS, *, lang: str = "ko") -> str:
    _validate_lang(lang)
    is_en = lang == "en"
    dense = stats["dense_lopo"]
    vis = stats["mrl_adapter"]["vision_audit_182"]
    xm_l = vis["cross_modal_lora_36"]
    parts, px, py, pw, _ = _paper_frame(
        "FIG 08",
        "MATRYOSHKA DIMENSION EFFICIENCY (128d – 768d)",
        "Performance vs. Storage Trade-Off: 256d–512d Efficiency Sweet Spot" if is_en else "Matryoshka(마트료시카) 차원 압축별 성능·저장용량 효율 곡선",
        "Truncating leading dimensions cuts footprint up to 6× (546 KB → 91 KB) on 182 clusters" if is_en else "앞쪽 128~512차원만 잘라 써도 핵심 순위 유지 (256~512차원이 가성비 최적 구간)",
        "At 256d (182 KB, 1.73 ms), Pure Vision holds 66.6%, LOPO hits 67.0%, and Cross-Modal LoRA achieves 97.2% Recall@5." if is_en else "256d(182 KB, 1.73ms)에서 순수 비전 66.6%, LOPO Top-5 67.0%, 크로스모달 LoRA R@5 97.2% 달성",
        "Figure 08 Matryoshka Efficiency Curve",
        tone="slate",
    )
    dims = ["128d (91 KB)", "256d (182 KB)", "512d (364 KB)", "768d (546 KB)"]
    # Cross-modal LoRA was trained/evaluated at 256/512/768d only: no 128d point is drawn.
    s_xm: list[float | None] = [None, xm_l["after_256"]["r1"], xm_l["after_512"]["r1"], xm_l["after_768"]["r1"]]
    s_lopo = [dense["eg2_dense_128"]["top5"], dense["eg2_dense_256"]["top5"], dense["eg2_dense_512"]["top5"], dense["eg2_dense_768"]["top5"]]
    s_vis = [vis["by_dim_macro"]["128"], vis["by_dim_macro"]["256"], vis["by_dim_macro"]["512"], vis["by_dim_macro"]["768"]]

    y_lo, y_hi = 58.0, 82.0
    gx, gy, gw, gh = px + 48, py + 34, pw - 96, 222.0

    def _y(v: float) -> float:
        return gy + gh * (1.0 - (v - y_lo) / (y_hi - y_lo))

    def _x(i: int) -> float:
        return gx + gw * (i / 3.0)

    sw_x1, sw_x2 = _x(1) - 26, _x(2) + 26
    parts.append(f'<rect x="{sw_x1:.1f}" y="{gy}" width="{sw_x2 - sw_x1:.1f}" height="{gh:.1f}" fill="{_C["sage_tint"]}" fill-opacity="0.65"/>')
    parts.append(f'<text class="pf-k" x="{(sw_x1 + sw_x2) / 2:.1f}" y="{gy + gh - 10:.1f}" text-anchor="middle" style="fill:{_C["sage"]}">{"256d–512d SWEET SPOT" if is_en else "256d–512d 최적 구간"}</text>')
    for pct in (60, 65, 70, 75, 80):
        yp = _y(pct)
        parts.append(f'<line class="pf-grid-dot" x1="{gx}" y1="{yp:.1f}" x2="{gx + gw}" y2="{yp:.1f}"/>')
        parts.append(f'<text class="pf-mono" x="{gx - 10}" y="{yp + 3:.1f}" text-anchor="end">{pct}%</text>')
    parts.append(f'<line class="pf-axis" x1="{gx}" y1="{gy + gh}" x2="{gx + gw}" y2="{gy + gh}"/>')
    for i, dl in enumerate(dims):
        parts.append(f'<text class="pf-lbl" x="{_x(i):.1f}" y="{gy + gh + 20}" text-anchor="middle">{dl}</text>')

    # Place each label on the free side of its point: the higher of LOPO/vision goes above, the lower below.
    def _off(own: float, other: float) -> float:
        return -10.0 if own >= other else 17.0

    series = [
        (s_xm, [-10.0] * 4, _C["sage"], "Cross-Modal LoRA R@1 (36 unseen)" if is_en else "크로스모달 LoRA R@1 (미지 36)"),
        (s_lopo, [_off(a, b) for a, b in zip(s_lopo, s_vis)], _C["slate"], "EG2 Text LOPO Top-5 (4,032q)" if is_en else "EG2 텍스트 LOPO Top-5 (4,032)"),
        (s_vis, [_off(b, a) for a, b in zip(s_lopo, s_vis)], _C["ochre"], "Pure Vision Macro Top-1 (182)" if is_en else "순수 이미지 4축 평균 Top-1 (182)"),
    ]
    lx = px
    for vals, offs, color, lbl in series:
        pts = [(_x(i), _y(v), v, offs[i]) for i, v in enumerate(vals) if v is not None]
        d_s = " ".join(("M" if i == 0 else "L") + f" {x:.1f} {y:.1f}" for i, (x, y, _, _) in enumerate(pts))
        parts.append(f'<path d="{d_s}" fill="none" stroke="{color}" stroke-width="2.4" stroke-linejoin="round"/>')
        for x, y, v, off in pts:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.8" fill="{_C["card"]}" stroke="{color}" stroke-width="2"/>')
            parts.append(f'<text class="pf-val" x="{x:.1f}" y="{y + off:.1f}" text-anchor="middle" style="fill:{color};font-size:9.4px">{v:.1f}%</text>')
        parts.append(f'<line x1="{lx:.1f}" y1="{py + 8}" x2="{lx + 20:.1f}" y2="{py + 8}" stroke="{color}" stroke-width="2.4"/>')
        parts.append(f'<text class="pf-lbl" x="{lx + 25:.1f}" y="{py + 12}" style="font-size:9.8px">{escape(lbl)}</text>')
        lx += 25 + _text_width(lbl, 9.8) + 20
    parts.append("</svg>")
    return "\n".join(parts)


def render_fig09_ambiguity_entropy_svg(stats: Mapping[str, Any] = DEFAULT_REPORT_STATS, *, lang: str = "ko") -> str:
    _validate_lang(lang)
    is_en = lang == "en"
    amb = stats["ambiguity_audit"]
    parts, px, py, pw, _ = _paper_frame(
        "FIG 09",
        "NLP LEXICAL AMBIGUITY AUDIT · 4,032 RESPONSES · 342 TERMS",
        "Abstract Sensory Words Scatter Across Specimens While Physical Terms Anchor" if is_en else "어휘 모호성 감사: 추상 감성어(분산) vs 구체 물리 지시어(집중)",
        "Normalized specimen entropy H_norm computed over 4,032 Korean CMF descriptions (BGE-M3)" if is_en else "한국어 감성 응답 4,032건 중 한 단어가 몇 종의 시편에 흩어져 쓰이는지 표준화 엔트로피로 측정",
        "Motivates Track B's Lexicon-Referent Bridge linking vague terms (질감, 촉감) to physical anchors (우드, 헤어라인)." if is_en else "Track B '어휘-지시대상 브리지'가 모호한 감성어를 구체적 실물 시편과 강제로 연결해 오해를 푸는 실증 근거",
        "Figure 09 Lexical Ambiguity Entropy",
        tone="ochre",
    )
    rows = [(r, True) for r in amb["ambiguous"]] + [(r, False) for r in amb["grounded"]]
    bx, bw = px + 188, 344.0
    for idx, (r, is_amb) in enumerate(rows):
        off = 12 if idx >= 5 else 0
        ry = py + 12 + idx * 27 + off
        if idx == 5:
            parts.append(f'<line class="pf-axis" x1="{px}" y1="{ry - 7}" x2="{px + pw}" y2="{ry - 7}" stroke-dasharray="3 3"/>')
        lbl = f'{r["term"]} ({r["en"]})' if is_en else r["term"]
        tone = "clay" if is_amb else "sage"
        w_b = bw * float(r["entropy"])
        parts.append(f'<text class="pf-lbl" x="{px}" y="{ry + 13}">{escape(lbl)}</text>')
        parts.append(f'<rect class="pf-{tone}" x="{bx}" y="{ry + 2}" width="{w_b:.1f}" height="14" rx="3"/>')
        unit = " specimens" if is_en else "종 시편"
        parts.append(f'<text class="pf-val" x="{bx + w_b + 8:.1f}" y="{ry + 13}" style="fill:{_C[tone]}">H {r["entropy"]:.3f} · {r["specimens"]}{unit}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def render_fig10_qbc_scaffolding_svg(stats: Mapping[str, Any] = DEFAULT_REPORT_STATS, *, lang: str = "ko") -> str:
    _validate_lang(lang)
    is_en = lang == "en"
    sim = stats["committee_sim"]
    parts, px, py, pw, _ = _paper_frame(
        "FIG 10",
        "OFFLINE QBC SIMULATION (NOT HUMAN PILOT)",
        "Track A Query-by-Committee Alignment & Catalog Scaffolding Readiness" if is_en else "Track A QBC 가설 위원회 능동 선택 일치율 (오프라인 시뮬레이션)",
        "5 latent CMF personas across 182 physical clusters (127 train / 55 test · Clicks 1–5)" if is_en else "182 실물 클러스터(127/55) · 5개 가상 디자이너 페르소나 기준 5회 클릭 일치율(Kendall τ)",
        "Offline facet-utility simulation (0.8944 mean vs 0.7835 single-facet); M3 human pilot required for final UX claim." if is_en else "가상 페르소나 기반 오프라인 시뮬레이션 결과(5클릭 τ=0.9998); 실제 인간 파일럿 검증(M3)이 다음 단계",
        "Figure 10 QBC Active Alignment Simulation",
        tone="ochre",
    )
    gx, gy, gw, gh = px + 54, py + 28, pw - 110, 232.0
    for tv in (0.75, 0.80, 0.85, 0.90, 0.95, 1.00):
        yp = gy + gh * (1.0 - (tv - 0.72) / 0.29)
        parts.append(f'<line class="pf-grid-dot" x1="{gx}" y1="{yp:.1f}" x2="{gx + gw}" y2="{yp:.1f}"/>')
        parts.append(f'<text class="pf-mono" x="{gx - 8}" y="{yp + 3:.1f}" text-anchor="end">{tv:.2f}</text>')
    parts.append(f'<line class="pf-axis" x1="{gx}" y1="{gy + gh}" x2="{gx + gw}" y2="{gy + gh}"/>')
    for ci, cnum in enumerate(sim["clicks"]):
        xp = gx + gw * (ci / 4.0)
        parts.append(f'<text class="pf-lbl" x="{xp:.1f}" y="{gy + gh + 19}" text-anchor="middle">Click {cnum}</text>')
    for vals, color, sw_px, dash, lbl, y_adj in [
        (sim["single_facet"]["values"], _C["ochre"], "2.2", "5 3", "Single-Facet (.7835)" if is_en else "단일 속성 (.7835)", 16),
        (sim["random_pair"]["values"], _C["stone"], "2.2", "", "Random Pair (.8284)" if is_en else "무작위 쌍 (.8284)", -4),
        (sim["hypothesis_committee"]["values"], _C["slate"], "3.0", "", "QBC Committee (.8944)" if is_en else "QBC 가설 위원회 (.8944)", -10),
    ]:
        pts = [(gx + gw * (i / 4.0), gy + gh * (1.0 - (v - 0.72) / 0.29), v) for i, v in enumerate(vals)]
        d_s = " ".join(("M" if i == 0 else "L") + f" {x:.1f} {y:.1f}" for i, (x, y, _) in enumerate(pts))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<path d="{d_s}" fill="none" stroke="{color}" stroke-width="{sw_px}"{da}/>')
        for x, y, _ in pts:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.0" fill="{color}"/>')
        parts.append(f'<text class="pf-val" x="{pts[-1][0] + 9:.1f}" y="{pts[-1][1] + 3.5:.1f}" style="fill:{color}">{pts[-1][2]:.4f}</text>')
    lx = gx
    for color, dash, leg_lbl in [
        (_C["slate"], "", "QBC Committee (.8944)" if is_en else "QBC 위원회 (평균 .8944)"),
        (_C["stone"], "", "Random (.8284)" if is_en else "무작위 대비 (.8284)"),
        (_C["ochre"], "5 3", "Single-Facet (.7835)" if is_en else "단일 속성 (.7835)"),
    ]:
        da = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<line x1="{lx:.1f}" y1="{py + 8}" x2="{lx + 20:.1f}" y2="{py + 8}" stroke="{color}" stroke-width="2.5"{da}/>')
        parts.append(f'<text class="pf-lbl" x="{lx + 26:.1f}" y="{py + 12}" style="font-size:9.8px">{escape(leg_lbl)}</text>')
        lx += 26 + _text_width(leg_lbl, 9.8) + 22
    parts.append("</svg>")
    return "\n".join(parts)


PAPER_FIGURE_RENDERERS: tuple[tuple[str, Any], ...] = (
    ("fig01-prior-pooling-signal", render_fig01_prior_signal_svg),
    ("fig02-lopo-retrieval-progression", render_fig02_lopo_progression_svg),
    ("fig03-three-split-generalization", render_fig03_three_splits_svg),
    ("fig04-training-dynamics-v1-vs-v2", render_fig04_training_dynamics_svg),
    ("fig05-backbone-lora-text-gains", render_fig05_backbone_lora_text_svg),
    ("fig06-pure-vision-knn-purity", render_fig06_pure_vision_svg),
    ("fig07-crossmodal-zeroshot-and-lora", render_fig07_crossmodal_lora_svg),
    ("fig08-matryoshka-efficiency-curve", render_fig08_matryoshka_curve_svg),
    ("fig09-lexical-ambiguity-entropy", render_fig09_ambiguity_entropy_svg),
    ("fig10-qbc-and-scaffolding-impact", render_fig10_qbc_scaffolding_svg),
)

DASHBOARD_EXTRA_RENDERERS: tuple[tuple[str, Any], ...] = (
    ("before-after-scorecard", render_before_after_scorecard_svg),
    ("rag-rerank-flow", render_rag_rerank_flow_svg),
    ("finetune-ollama-map", render_finetune_ollama_map_svg),
    ("research-insights-atlas", render_research_insights_atlas_svg),
)


def render_paper_figures_bundle(
    stats: Mapping[str, Any] = DEFAULT_REPORT_STATS, *, lang: str = "ko"
) -> dict[str, str]:
    """Return {stem: svg_text} for all 10 standalone paper figures in lang."""
    _validate_lang(lang)
    return {stem: fn(stats, lang=lang) for stem, fn in PAPER_FIGURE_RENDERERS}


def render_extra_dashboards_bundle(
    stats: Mapping[str, Any] = DEFAULT_REPORT_STATS, *, lang: str = "ko"
) -> dict[str, str]:
    """Return {stem: svg_text} for the 4 insight/explainer composite dashboards."""
    _validate_lang(lang)
    return {stem: fn(stats, lang=lang) for stem, fn in DASHBOARD_EXTRA_RENDERERS}
