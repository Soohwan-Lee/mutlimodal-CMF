"""Standalone paper-ready SVG figures (Fig. 01-10) and the explainer diagram bundle.

Figures carry no figure number, title or prose: those belong in the caption. Each SVG
holds only axes, short labels, values and a legend, drawn with ``cmf.figkit``.
Stays Python 3.10+ stdlib-only.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from cmf.diagrams import (
    render_before_after_scorecard_svg,
    render_finetune_ollama_map_svg,
    render_rag_rerank_flow_svg,
    render_research_insights_atlas_svg,
)
from cmf.figkit import (
    K,
    arrow,
    close,
    line,
    open_svg,
    panel_label,
    rect,
    swatch,
    text,
    tw,
    x_ticks,
    y_ticks,
)
from cmf.report import DEFAULT_REPORT_STATS, _validate_lang

__all__ = [
    "PAPER_FIGURE_RENDERERS",
    "DASHBOARD_EXTRA_RENDERERS",
    "render_paper_figures_bundle",
    "render_extra_dashboards_bundle",
    "render_before_after_scorecard_svg",
    "render_rag_rerank_flow_svg",
    "render_finetune_ollama_map_svg",
    "render_research_insights_atlas_svg",
]

W = 720


def _t(is_en: bool, en: str, ko: str) -> str:
    return en if is_en else ko


def _hbar(parts: list[str], x0: float, y: float, full: float, val: float, hi: float, color: str, h: float, label: str | None, *, label_fill: str | None = None, bold: bool = False) -> float:
    w = max(2.0, full * min(1.0, val / hi))
    rect(parts, x0, y, w, h, fill=color, rx=1.5)
    if label is not None:
        text(parts, x0 + w + 6, y + h / 2 + 3.7, label, "t-v", fill=label_fill or K["ink2"], weight=650 if bold else 550, size=10.5)
    return x0 + w


# ---------------------------------------------------------------------------
# Fig. 01  Prior signal vs. shuffle, pooling and compression
# ---------------------------------------------------------------------------


def render_fig01_prior_signal_svg(stats: Mapping[str, Any] = DEFAULT_REPORT_STATS, *, lang: str = "ko") -> str:
    _validate_lang(lang)
    en = lang == "en"
    p = stats["prior_confirmed"]
    H = 276
    parts = open_svg(W, H, _t(en, "Within-set discrimination versus label shuffle, and the effect of pooling and keyword compression", "세트 내 변별력과 라벨 셔플 대조, 응답 합산과 키워드 압축 효과"))

    # (a)
    panel_label(parts, 24, 26, "a", _t(en, "Within-set discrimination", "세트 내 변별력"))
    lx = 24.0
    lx = swatch(parts, lx, 50, K["accent"], "openai-3-large")
    swatch(parts, lx, 50, K["base"], _t(en, "Label shuffle", "라벨 셔플"))
    x0, full = 96.0, 210.0
    x_ticks(parts, x0, full, 66, 232, (0, 50, 100), 0, 100, "{:g}%")
    rows = [("Pair AUC", p["auc"], p["shuffle_auc"]), ("Top-5", p["top5"], p["shuffle_top5"]), ("Top-1", p["top1"], p["shuffle_top1"])]
    for i, (lbl, v, s) in enumerate(rows):
        y = 76 + i * 54
        text(parts, 24, y + 17, lbl, "t-b")
        _hbar(parts, x0, y, full, v, 100, K["accent"], 14, f"{v:.1f}%", label_fill=K["accent"], bold=True)
        _hbar(parts, x0, y + 17, full, s, 100, K["base"], 9, f"{s:.1f}%", label_fill=K["muted"])
    line(parts, x0, 66, x0, 232, cls="axis")

    # (b)
    bx = 396.0
    line(parts, bx - 24, 14, bx - 24, H - 14, stroke=K["grid"])
    panel_label(parts, bx, 26, "b", _t(en, "Why one designer's words fall short", "한 사람의 언어만으로는 부족한 이유"))
    x1, full2 = bx + 92, 150.0
    groups = [
        (_t(en, "Top-1 when pooling responses", "응답 합산 시 Top-1"), [(_t(en, "1 response", "응답 1개"), 10.8, K["base"], "10.8%"), (_t(en, "10 responses", "응답 10개"), 64.5, K["accent"], "64.5%")], 100.0),
        (_t(en, "Within-set gap", "세트 내 변별 Gap"), [(_t(en, "Raw text", "원문"), 0.0408, K["accent"], ".0408"), (_t(en, "Keywords", "키워드 압축"), 0.0234, K["base"], ".0234")], 0.05),
    ]
    for gi, (gt, bars, hi) in enumerate(groups):
        gy = 58 + gi * 104
        text(parts, bx, gy, gt, "t-s", weight=600, fill=K["ink2"])
        for bi, (bl, bv, bc, bt) in enumerate(bars):
            y = gy + 12 + bi * 26
            text(parts, bx, y + 13, bl, "t-b")
            _hbar(parts, x1, y, full2, bv, hi, bc, 16, bt, label_fill=K["accent"] if bc == K["accent"] else K["muted"], bold=bc == K["accent"])
        line(parts, x1, gy + 8, x1, gy + 68, cls="axis")
    return close(parts)


# ---------------------------------------------------------------------------
# Fig. 02  LOPO retrieval progression
# ---------------------------------------------------------------------------


def render_fig02_lopo_progression_svg(stats: Mapping[str, Any] = DEFAULT_REPORT_STATS, *, lang: str = "ko") -> str:
    _validate_lang(lang)
    en = lang == "en"
    m0, d = stats["m0_bm25"], stats["dense_lopo"]
    rows = [
        (_t(en, "BM25, auto-expanded", "BM25 자동 확장"), m0["set_macro_expanded"]["top5"], K["base"]),
        (_t(en, "BM25, raw text", "BM25 원문"), m0["set_macro_raw"]["top5"], K["base"]),
        ("BGE-M3 dense", d["bge_m3_dense"]["top5"], K["accent_mid"]),
        ("BM25 + KoSimCSE (RRF)", d["kosimcse_rrf"]["top5"], K["accent_mid"]),
        ("BM25 + BGE-M3 (RRF)", d["bge_m3_rrf"]["top5"], K["accent_mid"]),
        ("EmbeddingGemma 2", d["eg2_dense_768"]["top5"], K["accent"]),
    ]
    H = 40 + len(rows) * 34 + 46
    parts = open_svg(W, H, _t(en, "Within-set LOPO Top-5 from BM25 to EmbeddingGemma 2", "참가자 홀드아웃(LOPO) Top-5: BM25에서 EmbeddingGemma 2까지"))
    lx = 24.0
    lx = swatch(parts, lx, 24, K["base"], _t(en, "Lexical", "어휘 기반"))
    lx = swatch(parts, lx, 24, K["accent_mid"], _t(en, "Dense / hybrid", "Dense · 하이브리드"))
    swatch(parts, lx, 24, K["accent"], _t(en, "EmbeddingGemma 2 (768-d, frozen)", "EmbeddingGemma 2 (768d, 동결)"))
    x0, full, top = 200.0, 430.0, 40.0
    bot = top + len(rows) * 34 + 4
    x_ticks(parts, x0, full, top, bot, (0, 20, 40, 60, 80), 0, 80, "{:g}")
    text(parts, x0 + full / 2, bot + 30, _t(en, "Top-5 accuracy (%)", "Top-5 정확도 (%)"), "t-axis", anchor="middle")
    for i, (lbl, v, c) in enumerate(rows):
        y = top + 8 + i * 34
        best = i == len(rows) - 1
        text(parts, x0 - 12, y + 13, lbl, "t-b", anchor="end", weight=650 if best else None, fill=K["ink"] if best else None)
        _hbar(parts, x0, y, full, v, 80, c, 18, f"{v:.2f}%", label_fill=K["accent"] if best else K["ink2"], bold=best)
    line(parts, x0, top, x0, bot, cls="axis")
    return close(parts)


# ---------------------------------------------------------------------------
# Fig. 03  Three disjoint splits
# ---------------------------------------------------------------------------


def render_fig03_three_splits_svg(stats: Mapping[str, Any] = DEFAULT_REPORT_STATS, *, lang: str = "ko") -> str:
    _validate_lang(lang)
    en = lang == "en"
    sp = stats["mrl_adapter"]["three_splits"]
    H = 330
    parts = open_svg(W, H, _t(en, "Top-5 on three disjoint generalization splits", "3종 비중복 분할에서의 Top-5"))
    series = [
        ("BM25", "#d9dde2"),
        (_t(en, "BGE-M3 frozen", "BGE-M3 동결"), "#b9c9d6"),
        ("BGE-M3 v2 + RRF", K["accent_mid"]),
        (_t(en, "EG2 frozen", "EG2 동결"), "#bcd2c4"),
        (_t(en, "Best adapted", "최고 적응 모델"), K["accent"]),
    ]
    lx = 24.0
    for name, c in series:
        lx = swatch(parts, lx, 24, c, name)
    groups = [
        ("unseen_participant", _t(en, "Unseen participants", "미지 참가자"), "eg2_lora_256d", "EG2 LoRA 256d"),
        ("unseen_specimen", _t(en, "Unseen specimens", "미지 시편"), "eg2_v2", "EG2 v2"),
        ("double_unseen", _t(en, "Double unseen", "완전 미지"), "bge_lora_1024d", "BGE LoRA 1024d"),
    ]
    x0, top, ph = 64.0, 52.0, 196.0
    pw = W - x0 - 24
    y_ticks(parts, x0, pw, top, ph, (0, 20, 40, 60, 80), 0, 85, "{:g}")
    parts.append(f'<text class="t-axis" transform="translate(22 {top + ph / 2:.1f}) rotate(-90)" text-anchor="middle">{_t(en, "Top-5 (%)", "Top-5 (%)")}</text>')
    gw = pw / 3
    bw, gap = 30.0, 6.0
    for gi, (key, gname, best_key, best_name) in enumerate(groups):
        s = sp[key]
        vals = [s["bm25"], s["bge_frozen"], s["bge_v2_rrf"], s["eg2_frozen"], s[best_key]]
        cx = x0 + gw * gi + gw / 2
        start = cx - (5 * bw + 4 * gap) / 2
        for bi, v in enumerate(vals):
            bx = start + bi * (bw + gap)
            bh = ph * v / 85.0
            rect(parts, bx, top + ph - bh, bw, bh, fill=series[bi][1], rx=1.5)
            best = bi == 4
            text(parts, bx + bw / 2, top + ph - bh - 5, f"{v:.1f}%", "t-v", anchor="middle", size=9.5, weight=700 if best else 500, fill=K["accent"] if best else K["ink2"])
        text(parts, cx, top + ph + 20, gname, "t-b", anchor="middle", weight=600, fill=K["ink"])
        text(parts, cx, top + ph + 35, f"n = {s['queries']:,} {_t(en, 'queries', '질의')}", "t-s", anchor="middle")
        text(parts, cx, top + ph + 50, f"{_t(en, 'best', '최고')}: {best_name}", "t-xs", anchor="middle")
    line(parts, x0, top + ph, x0 + pw, top + ph, cls="axis")
    return close(parts)


# ---------------------------------------------------------------------------
# Fig. 04  v1 vs v2 training dynamics
# ---------------------------------------------------------------------------


def render_fig04_training_dynamics_svg(stats: Mapping[str, Any] = DEFAULT_REPORT_STATS, *, lang: str = "ko") -> str:
    _validate_lang(lang)
    en = lang == "en"
    v1 = stats["mrl_adapter"]["v1_history"]
    v2 = stats["mrl_adapter"]["v2_history"]
    H = 300
    parts = open_svg(W, H, _t(en, "Validation Top-5 per epoch, v1 MLP versus fixed v2 adapter", "에폭별 검증 Top-5: v1 MLP와 수정된 v2 어댑터"))
    x0, top, pw, ph = 64.0, 30.0, 520.0, 210.0
    lo, hi = 52.0, 64.0

    def X(ep: float) -> float:
        return x0 + pw * (ep - 1) / 15.0

    def Y(v: float) -> float:
        return top + ph * (1 - (v - lo) / (hi - lo))

    y_ticks(parts, x0, pw, top, ph, (52, 56, 60, 64), lo, hi, "{:g}")
    for ep in (1, 4, 8, 12, 16):
        text(parts, X(ep), top + ph + 16, str(ep), "t-tick", anchor="middle")
    line(parts, x0, top + ph, x0 + pw, top + ph, cls="axis")
    text(parts, x0 + pw / 2, top + ph + 36, _t(en, "Epoch", "에폭"), "t-axis", anchor="middle")
    parts.append(f'<text class="t-axis" transform="translate(22 {top + ph / 2:.1f}) rotate(-90)" text-anchor="middle">{_t(en, "Validation Top-5 (%)", "검증 Top-5 (%)")}</text>')
    for hist, color, sw_ in ((v1, K["red"], 1.8), (v2, K["accent"], 2.2)):
        pts = [(X(r["epoch"]), Y(r["val_top5"])) for r in hist]
        d = " ".join(("M" if i == 0 else "L") + f" {x:.1f} {y:.1f}" for i, (x, y) in enumerate(pts))
        parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw_}" stroke-linejoin="round"/>')
        for x, y in pts:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.4" fill="{K["white"]}" stroke="{color}" stroke-width="1.4"/>')
    # annotations
    pk1 = max(v1, key=lambda r: r["val_top5"])
    pk2 = max(v2, key=lambda r: r["val_top5"])
    text(parts, X(pk1["epoch"]), Y(pk1["val_top5"]) - 9, f"{_t(en, 'peak', '최고')} {pk1['val_top5']:.1f}", "t-v", anchor="middle", fill=K["red"], size=10)
    text(parts, X(pk2["epoch"]) - 9, Y(pk2["val_top5"]) + 4, f"{_t(en, 'peak', '최고')} {pk2['val_top5']:.1f}", "t-v", anchor="end", fill=K["accent"], size=10)
    e1, e2 = v1[-1], v2[-1]
    text(parts, X(16) + 10, Y(e2["val_top5"]) + 4, f"v2 {_t(en, 'adapter', '어댑터')}  {e2['val_top5']:.1f}", "t-v", fill=K["accent"], weight=650)
    text(parts, X(16) + 10, Y(e1["val_top5"]) + 4, f"v1 MLP  {e1['val_top5']:.1f}", "t-v", fill=K["red"], weight=650)
    return close(parts)


# ---------------------------------------------------------------------------
# Fig. 05  Backbone LoRA (dumbbells)
# ---------------------------------------------------------------------------


def _dumbbell_panel(parts: list[str], x: float, y: float, rows: Sequence[tuple[str, float, float, str, str]], lo: float, hi: float, *, track_x: float, track_w: float, val_x: float) -> None:
    for i, (lbl, a, b, txt, ptxt) in enumerate(rows):
        ry = y + i * 46
        text(parts, x, ry + 4, lbl, "t-b")
        line(parts, track_x, ry, track_x + track_w, ry, stroke=K["grid"], sw=1)
        xa = track_x + track_w * (a - lo) / (hi - lo)
        xb = track_x + track_w * (b - lo) / (hi - lo)
        line(parts, xa, ry, xb, ry, stroke=K["accent_mid"], sw=2.5)
        parts.append(f'<circle cx="{xa:.1f}" cy="{ry:.1f}" r="4.5" fill="{K["white"]}" stroke="{K["base2"]}" stroke-width="1.6"/>')
        parts.append(f'<circle cx="{xb:.1f}" cy="{ry:.1f}" r="4.8" fill="{K["accent"]}"/>')
        text(parts, val_x, ry + 4, txt, "t-v", weight=600)
        if ptxt:
            text(parts, val_x, ry + 18, ptxt, "t-xs")


def render_fig05_backbone_lora_text_svg(stats: Mapping[str, Any] = DEFAULT_REPORT_STATS, *, lang: str = "ko") -> str:
    _validate_lang(lang)
    en = lang == "en"
    lo_ = stats["mrl_adapter"]["backbone_lora"]
    eg, bg = lo_["eg2_unseen_participant"], lo_["bge_double_unseen"]
    H = 262
    parts = open_svg(W, H, _t(en, "Upper-layer backbone LoRA, frozen versus LoRA", "상위층 백본 LoRA: 동결 대비 LoRA"))
    lx = 24.0
    parts.append(f'<circle cx="{lx + 5:.1f}" cy="20.5" r="4.3" fill="{K["white"]}" stroke="{K["base2"]}" stroke-width="1.6"/>')
    text(parts, lx + 15, 24, _t(en, "Frozen", "동결"), "t-s", fill=K["ink2"])
    lx += 15 + tw(_t(en, "Frozen", "동결"), 10) + 18
    swatch(parts, lx, 24, K["accent"], "LoRA", kind="dot")
    panels = [
        (24.0, _t(en, "EmbeddingGemma 2 · unseen participants", "EmbeddingGemma 2 · 미지 참가자"), f"n = 828 · {eg['pct']:.2f}% {_t(en, 'params', '파라미터')}", [
            ("Top-1", eg["frozen_top1"], eg["lora_top1"], f"{eg['frozen_top1']:.1f} → {eg['lora_top1']:.1f}", "p = .0002"),
            ("Top-5", eg["frozen_top5"], eg["lora_top5"], f"{eg['frozen_top5']:.1f} → {eg['lora_top5']:.1f}", ""),
            ("nDCG@10", eg["frozen_ndcg10"] * 100, eg["lora_ndcg10"] * 100, f".{round(eg['frozen_ndcg10'] * 1000):03d} → .{round(eg['lora_ndcg10'] * 1000):03d}", "p = .0002"),
        ]),
        (380.0, _t(en, "BGE-M3 · double unseen", "BGE-M3 · 완전 미지"), f"n = 161 · {bg['pct']:.2f}% {_t(en, 'params', '파라미터')}", [
            ("Top-1", bg["frozen_top1"], bg["lora_top1"], f"{bg['frozen_top1']:.1f} → {bg['lora_top1']:.1f}", ""),
            ("Top-5", bg["frozen_top5"], bg["lora_top5"], f"{bg['frozen_top5']:.1f} → {bg['lora_top5']:.1f}", "p = .0008"),
            ("nDCG@10", bg["frozen_ndcg10"] * 100, 60.65, f".{round(bg['frozen_ndcg10'] * 1000):03d} → .607", "p = .0002"),
        ]),
    ]
    for pi, (px, title, sub, rows) in enumerate(panels):
        panel_label(parts, px, 58, "ab"[pi], title)
        text(parts, px + 14, 74, sub, "t-s")
        _dumbbell_panel(parts, px, 112, rows, 30, 80, track_x=px + 64, track_w=160, val_x=px + 244)
        for t in (30, 55, 80):
            gx = px + 64 + 160 * (t - 30) / 50
            text(parts, gx, 112 + 2 * 46 + 38, f"{t}", "t-tick", anchor="middle")
            line(parts, gx, 100, gx, 112 + 2 * 46 + 24, stroke=K["grid"], dash="2 3")
        if pi == 0:
            line(parts, 356, 44, 356, H - 16, stroke=K["grid"])
    return close(parts)


# ---------------------------------------------------------------------------
# Fig. 06  Pure vision k-NN purity
# ---------------------------------------------------------------------------


def render_fig06_pure_vision_svg(stats: Mapping[str, Any] = DEFAULT_REPORT_STATS, *, lang: str = "ko") -> str:
    _validate_lang(lang)
    en = lang == "en"
    facets = stats["mrl_adapter"]["vision_audit_182"]["facets"]
    H = 60 + len(facets) * 44 + 40
    parts = open_svg(W, H, _t(en, "Photo-only k-NN Top-1 purity by facet", "사진만으로 본 k-NN Top-1 순도 (속성별)"))
    lx = swatch(parts, 24, 24, K["base"], _t(en, "Handcrafted features (64-d)", "수작업 시각 특징 (64d)"))
    swatch(parts, lx, 24, K["accent"], "EmbeddingGemma 2 Vision (768-d)")
    x0, full, top = 150.0, 420.0, 44.0
    bot = top + len(facets) * 44 + 6
    x_ticks(parts, x0, full, top, bot, (0, 25, 50, 75, 100), 0, 100, "{:g}")
    text(parts, x0 + full / 2, bot + 30, _t(en, "Top-1 purity (%)", "Top-1 순도 (%)"), "t-axis", anchor="middle")
    text(parts, W - 24, top + 2, "Δ (pp)" if en else "Δ (%p)", "t-s", anchor="end")
    for i, f in enumerate(facets):
        y = top + 12 + i * 44
        macro = i == len(facets) - 1
        if macro:
            line(parts, 24, y - 8, W - 24, y - 8, stroke=K["rule"])
        lbl = f["en"] if en else f["ko"]
        if macro:
            lbl = _t(en, "Macro average", "4축 평균")
        text(parts, x0 - 12, y + 14, lbl, "t-b", anchor="end", weight=650 if macro else None, fill=K["ink"] if macro else None)
        _hbar(parts, x0, y, full, f["vis64"], 100, K["base"], 10, f"{f['vis64']:.1f}%", label_fill=K["muted"])
        _hbar(parts, x0, y + 12, full, f["eg2_768"], 100, K["accent"], 14, f"{f['eg2_768']:.1f}%", label_fill=K["accent"], bold=True)
        text(parts, W - 24, y + 17, f"+{f['eg2_768'] - f['vis64']:.1f}", "t-v", anchor="end", fill=K["accent"], weight=700 if macro or f["en"] == "Finish Feel" else 550)
    line(parts, x0, top, x0, bot, cls="axis")
    return close(parts)


# ---------------------------------------------------------------------------
# Fig. 07  Cross-modal text -> photo
# ---------------------------------------------------------------------------


def render_fig07_crossmodal_lora_svg(stats: Mapping[str, Any] = DEFAULT_REPORT_STATS, *, lang: str = "ko") -> str:
    _validate_lang(lang)
    en = lang == "en"
    vis = stats["mrl_adapter"]["vision_audit_182"]
    z, rnd = vis["cross_modal_182_zero_shot"]["768"], vis["cross_modal_182_zero_shot"]["random"]
    b7, a7 = vis["cross_modal_lora_36"]["before_768"], vis["cross_modal_lora_36"]["after_768"]
    H = 290
    parts = open_svg(W, H, _t(en, "Korean affective text to material photo retrieval", "한국어 감성 문장 → 소재 사진 검색"))

    # (a) zero-shot
    panel_label(parts, 24, 26, "a", _t(en, "Zero-shot · 182 clusters", "학습 전 · 182 클러스터"))
    lx = swatch(parts, 24, 50, K["accent_mid"], "EG2 768-d")
    parts.append(f'<line x1="{lx + 4:.1f}" y1="41" x2="{lx + 4:.1f}" y2="51" stroke="{K["ink"]}" stroke-width="1.6"/>')
    text(parts, lx + 11, 50, _t(en, "Random", "무작위"), "t-s", fill=K["ink2"])
    x0, full = 74.0, 210.0
    x_ticks(parts, x0, full, 64, 242, (0, 50, 100), 0, 100, "{:g}%")
    for i, (lbl, k) in enumerate((("R@1", "r1"), ("R@5", "r5"), ("R@10", "r10"), ("R@20", "r20"))):
        y = 74 + i * 42
        text(parts, 24, y + 13, lbl, "t-b")
        _hbar(parts, x0, y, full, z[k], 100, K["accent_mid"], 18, f"{z[k]:.1f}%", bold=True)
        rx = x0 + full * rnd[k] / 100
        line(parts, rx, y - 3, rx, y + 21, stroke=K["ink"], sw=1.6)
    line(parts, x0, 64, x0, 242, cls="axis")

    # (b) LoRA on 36 unseen
    bx = 388.0
    line(parts, bx - 26, 14, bx - 26, H - 14, stroke=K["grid"])
    panel_label(parts, bx, 26, "b", _t(en, "Backbone LoRA · 36 unseen clusters", "백본 LoRA · 미지 36 클러스터"))
    lx = swatch(parts, bx, 50, K["base"], _t(en, "Frozen", "동결"))
    swatch(parts, lx, 50, K["accent"], "LoRA")
    x1, full2 = bx + 50, 200.0
    x_ticks(parts, x1, full2, 64, 242, (0, 50, 100), 0, 100, "{:g}%")
    rows = [("R@1", b7["r1"], a7["r1"], False), ("R@5", b7["r5"], a7["r5"], False), ("R@10", b7["r10"], a7["r10"], False), ("MRR", b7["mrr"] * 100, a7["mrr"] * 100, True)]
    for i, (lbl, bv, av, is_mrr) in enumerate(rows):
        y = 72 + i * 42
        text(parts, bx, y + 15, lbl, "t-b")
        bt = f".{round(bv * 10):03d}" if is_mrr else f"{bv:.1f}%"
        at = f".{round(av * 10):03d}" if is_mrr else f"{av:.1f}%"
        _hbar(parts, x1, y, full2, bv, 100, K["base"], 9, bt, label_fill=K["muted"])
        _hbar(parts, x1, y + 11, full2, av, 100, K["accent"], 14, at, label_fill=K["accent"], bold=True)
    line(parts, x1, 64, x1, 242, cls="axis")
    return close(parts)


# ---------------------------------------------------------------------------
# Fig. 08  Matryoshka dimension vs accuracy and storage
# ---------------------------------------------------------------------------


def render_fig08_matryoshka_curve_svg(stats: Mapping[str, Any] = DEFAULT_REPORT_STATS, *, lang: str = "ko") -> str:
    _validate_lang(lang)
    en = lang == "en"
    d = stats["dense_lopo"]
    vis = stats["mrl_adapter"]["vision_audit_182"]
    xm = vis["cross_modal_lora_36"]
    dims = [("128", "91 KB"), ("256", "182 KB"), ("512", "364 KB"), ("768", "546 KB")]
    s_xm: list[float | None] = [None, xm["after_256"]["r1"], xm["after_512"]["r1"], xm["after_768"]["r1"]]
    s_lopo = [d[f"eg2_dense_{k}"]["top5"] for k, _ in dims]
    s_vis = [vis["by_dim_macro"][k] for k, _ in dims]
    H = 318
    parts = open_svg(W, H, _t(en, "Matryoshka dimension versus accuracy and cache size", "Matryoshka 차원별 성능과 캐시 크기"))
    series = [
        (s_xm, K["accent"], _t(en, "Cross-modal LoRA R@1 (36 unseen)", "크로스모달 LoRA R@1 (미지 36)")),
        (s_lopo, K["green"], _t(en, "Text LOPO Top-5 (4,032 queries)", "텍스트 LOPO Top-5 (4,032 질의)")),
        (s_vis, K["amber"], _t(en, "Photo-only macro Top-1 (182)", "사진 전용 4축 평균 Top-1 (182)")),
    ]
    lx = 24.0
    for _, c, name in series:
        lx = swatch(parts, lx, 24, c, name, kind="line")
    x0, top, pw, ph = 70.0, 48.0, 560.0, 196.0
    lo, hi = 58.0, 82.0

    def X(i: int) -> float:
        return x0 + pw * i / 3

    def Y(v: float) -> float:
        return top + ph * (1 - (v - lo) / (hi - lo))

    rect(parts, X(1) - 30, top, X(2) - X(1) + 60, ph, fill=K["fill"])
    y_ticks(parts, x0, pw, top, ph, (60, 65, 70, 75, 80), lo, hi, "{:g}")
    text(parts, (X(1) + X(2)) / 2, top + 14, _t(en, "256–512-d", "256–512d"), "t-xs", anchor="middle")
    line(parts, x0, top + ph, x0 + pw, top + ph, cls="axis")
    for i, (dm, kb) in enumerate(dims):
        text(parts, X(i), top + ph + 17, f"{dm}-d" if en else f"{dm}d", "t-b", anchor="middle", weight=600)
        text(parts, X(i), top + ph + 31, kb, "t-xs", anchor="middle")
    text(parts, x0 + pw / 2, top + ph + 52, _t(en, "Embedding dimension (photo cache, 182 clusters)", "임베딩 차원 (사진 캐시 크기, 182 클러스터)"), "t-axis", anchor="middle")
    parts.append(f'<text class="t-axis" transform="translate(24 {top + ph / 2:.1f}) rotate(-90)" text-anchor="middle">{_t(en, "Score (%)", "성능 (%)")}</text>')

    def off(a: float, b: float) -> float:
        return -9.0 if a >= b else 16.0

    offs = [[-9.0] * 4, [off(a, b) for a, b in zip(s_lopo, s_vis)], [off(b, a) for a, b in zip(s_lopo, s_vis)]]
    for (vals, c, _), oo in zip(series, offs):
        pts = [(X(i), Y(v), v, oo[i]) for i, v in enumerate(vals) if v is not None]
        dd = " ".join(("M" if i == 0 else "L") + f" {x:.1f} {y:.1f}" for i, (x, y, _, _) in enumerate(pts))
        parts.append(f'<path d="{dd}" fill="none" stroke="{c}" stroke-width="2" stroke-linejoin="round"/>')
        for x, y, v, o in pts:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.4" fill="{K["white"]}" stroke="{c}" stroke-width="1.8"/>')
            text(parts, x, y + o, f"{v:.1f}", "t-v", anchor="middle", fill=c, size=9.8)
    return close(parts)


# ---------------------------------------------------------------------------
# Fig. 09  Lexical ambiguity entropy
# ---------------------------------------------------------------------------


def render_fig09_ambiguity_entropy_svg(stats: Mapping[str, Any] = DEFAULT_REPORT_STATS, *, lang: str = "ko") -> str:
    _validate_lang(lang)
    en = lang == "en"
    amb = stats["ambiguity_audit"]
    H = 340
    parts = open_svg(W, H, _t(en, "Normalized specimen entropy of abstract versus physical CMF terms", "추상 감성어와 물리 지시어의 시편 엔트로피"))
    x0, full = 170.0, 380.0
    top, bot = 22.0, 296.0
    x_ticks(parts, x0, full, top, bot, (0, 0.25, 0.5, 0.75, 1.0), 0, 1, "{:g}")
    text(parts, x0 + full / 2, bot + 32, _t(en, "Normalized entropy across specimens (H)", "시편 분산 정규화 엔트로피 (H)"), "t-axis", anchor="middle")
    text(parts, W - 24, top + 8, _t(en, "specimens", "시편 수"), "t-s", anchor="end")
    y = top + 14
    for gname, rows, color in (
        (_t(en, "Abstract feel words", "추상 감성어"), amb["ambiguous"], K["red"]),
        (_t(en, "Physical terms", "물리 지시어"), amb["grounded"], K["green"]),
    ):
        text(parts, 24, y + 6, gname, "t-s", weight=650, fill=color)
        y += 16
        for r in rows:
            lbl = f"{r['en']} ({r['term']})" if en else r["term"]
            text(parts, x0 - 12, y + 11, lbl, "t-b", anchor="end")
            _hbar(parts, x0, y, full, r["entropy"], 1.0, color, 14, f"{r['entropy']:.3f}", label_fill=color)
            text(parts, W - 24, y + 11, f"{r['specimens']}", "t-v", anchor="end", weight=500, fill=K["muted"])
            y += 23
        y += 10
    line(parts, x0, top, x0, bot, cls="axis")
    return close(parts)


# ---------------------------------------------------------------------------
# Fig. 10  QBC simulation
# ---------------------------------------------------------------------------


def render_fig10_qbc_scaffolding_svg(stats: Mapping[str, Any] = DEFAULT_REPORT_STATS, *, lang: str = "ko") -> str:
    _validate_lang(lang)
    en = lang == "en"
    sim = stats["committee_sim"]
    H = 290
    parts = open_svg(W, H, _t(en, "Offline simulation: Kendall tau to a latent persona over five clicks", "오프라인 시뮬레이션: 5회 클릭 동안 잠재 페르소나와의 Kendall τ"))
    x0, top, pw, ph = 64.0, 24.0, 460.0, 206.0
    lo, hi = 0.70, 1.0

    def X(i: int) -> float:
        return x0 + pw * i / 4

    def Y(v: float) -> float:
        return top + ph * (1 - (v - lo) / (hi - lo))

    y_ticks(parts, x0, pw, top, ph, (0.7, 0.8, 0.9, 1.0), lo, hi, "{:.2f}")
    for i, c in enumerate(sim["clicks"]):
        text(parts, X(i), top + ph + 16, str(c), "t-tick", anchor="middle")
    line(parts, x0, top + ph, x0 + pw, top + ph, cls="axis")
    text(parts, x0 + pw / 2, top + ph + 36, _t(en, "Clicks", "클릭 수"), "t-axis", anchor="middle")
    parts.append(f'<text class="t-axis" transform="translate(22 {top + ph / 2:.1f}) rotate(-90)" text-anchor="middle">Kendall τ</text>')
    series = [
        (sim["single_facet"], K["amber"], "4 3", 1.8, _t(en, "Single facet", "단일 속성")),
        (sim["random_pair"], K["base2"], None, 1.8, _t(en, "Random pair", "무작위 쌍")),
        (sim["hypothesis_committee"], K["accent"], None, 2.4, _t(en, "QBC committee", "QBC 가설 위원회")),
    ]
    for s, c, dash, sw_, name in series:
        pts = [(X(i), Y(v)) for i, v in enumerate(s["values"])]
        dd = " ".join(("M" if i == 0 else "L") + f" {x:.1f} {y:.1f}" for i, (x, y) in enumerate(pts))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<path d="{dd}" fill="none" stroke="{c}" stroke-width="{sw_}"{da} stroke-linejoin="round"/>')
        for x, y in pts:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="{c}"/>')
        ex, ey = pts[-1]
        text(parts, ex + 12, ey - 1, name, "t-b", fill=c if c != K["base2"] else K["muted"], weight=650)
        text(parts, ex + 12, ey + 13, f"{s['values'][-1]:.4f} · {_t(en, 'mean', '평균')} {s['mean']:.4f}", "t-s")
    return close(parts)


# ---------------------------------------------------------------------------
# Fig. 11  Pool size & token-length sensitivity + multi-view vision
# ---------------------------------------------------------------------------


def render_fig11_pool_length_multiview_svg(stats: Mapping[str, Any] = DEFAULT_REPORT_STATS, *, lang: str = "ko") -> str:
    _validate_lang(lang)
    en = lang == "en"
    v2 = stats["v2_audit"]
    pl = v2["pool_length"]
    views = v2["vision_views"]
    H = 340
    parts = open_svg(
        W,
        H,
        _t(
            en,
            "Pool size and token length sensitivity, and multi-view cross-modal MRR",
            "후보군 크기·입력 길이 민감도와 이미지 표현별 크로스모달 MRR",
        ),
    )

    # (a) Pool size & token length line plot
    panel_label(parts, 24, 24, "a", _t(en, "Pool & length sensitivity (MRR)", "후보군·입력 길이 민감도 (MRR)"))
    lx = swatch(parts, 24, 44, K["accent_mid"], _t(en, "36 pool LoRA", "36풀 LoRA"), kind="line")
    lx = swatch(parts, lx, 44, K["base2"], _t(en, "36 Frozen", "36 동결"), kind="line", dash="4 3")
    lx = swatch(parts, 24, 59, K["accent"], _t(en, "182 pool LoRA", "182풀 LoRA"), kind="line")
    swatch(parts, lx, 59, K["red"], _t(en, "182 Frozen", "182 동결"), kind="line", dash="4 3")

    x0, top, pw, ph = 60.0, 76.0, 224.0, 198.0
    lo, hi = 0.30, 1.00

    def X(i: int) -> float:
        return x0 + pw * i / 3.0

    def Y(v: float) -> float:
        return top + ph * (1.0 - (v - lo) / (hi - lo))

    y_ticks(parts, x0, pw, top, ph, (0.3, 0.5, 0.7, 0.9, 1.0), lo, hi, "{:.1f}")
    x_labels = (
        (_t(en, "1st sent.", "첫 문장"), 0),
        ("128 tok", 1),
        ("256 tok", 2),
        ("512 tok", 3),
    )
    for lbl, i in x_labels:
        text(parts, X(i), top + ph + 16, lbl, "t-tick", anchor="middle")
    line(parts, x0, top + ph, x0 + pw, top + ph, cls="axis")

    series_a = [
        (pl["unseen36_lora_mrr"], K["accent_mid"], None, 2.0, 0),
        (pl["unseen36_frozen_mrr"], K["base2"], "4 3", 1.7, -4),
        (pl["full182_lora_mrr"], K["accent"], None, 2.4, 7),
        (pl["full182_frozen_mrr"], K["red"], "4 3", 1.8, 3),
    ]
    for vals, color, dash, sw_, y_off in series_a:
        pts = [(X(i), Y(v)) for i, v in enumerate(vals)]
        dd = " ".join(("M" if i == 0 else "L") + f" {x:.1f} {y:.1f}" for i, (x, y) in enumerate(pts))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<path d="{dd}" fill="none" stroke="{color}" stroke-width="{sw_}"{da} stroke-linejoin="round"/>')
        for x, y in pts:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.8" fill="{color}"/>')
        ex, ey = pts[-1]
        text(parts, ex + 8, ey + y_off, f".{round(vals[-1] * 1000):03d}", "t-v", size=9.5, fill=color, weight=650 if not dash else 500)
    text(parts, 24, 326, _t(en, "182/182 descriptions > 128 tok (median 294.5)", "182종 전부 128토큰 초과 (중앙 294.5토큰)"), "t-s")

    # (b) Multi-view cross-modal 182-pool horizontal bars
    line(parts, 344, 14, 344, H - 14, stroke=K["grid"])
    bx = 360.0
    panel_label(parts, bx, 24, "b", _t(en, "Cross-modal MRR by photo view (182)", "이미지 표현별 182풀 크로스모달 (MRR)"))
    text(parts, bx + 14, 44, _t(en, "Frozen EG2 768d · Korean text → photo", "동결 EG2 768d · 감성 문장 → 순수 사진"), "t-s")
    x1, full2, top2 = bx + 98.0, 148.0, 68.0
    bot2 = top2 + len(views) * 34 + 6
    x_ticks(parts, x1, full2, top2, bot2, (0.0, 0.25, 0.50, 0.70), 0.0, 0.70, "{:.2g}")
    text(parts, x1 + full2 / 2, top2 + len(views) * 34 + 34, "MRR", "t-axis", anchor="middle")
    for i, vw in enumerate(views):
        y = top2 + 6 + i * 34
        best = vw["key"] == "multi_view_fusion"
        c = K["accent"] if best else (K["red"] if vw["key"] == "luminance_only" else K["accent_mid"])
        lbl = vw["en"] if en else vw["ko"]
        text(parts, x1 - 8, y + 13, lbl, "t-b", anchor="end", weight=650 if best else None, fill=K["ink"] if best else None)
        _hbar(parts, x1, y, full2, vw["mrr"], 0.70, c, 17, f".{round(vw['mrr'] * 1000):03d}", label_fill=K["accent"] if best else K["ink2"], bold=best)
    line(parts, x1, top2, x1, bot2, cls="axis")
    text(parts, bx, 326, _t(en, "Twins Top-1: same photo 100% · diff photo 50%", "복제쌍 Top-1: 동일사진 100% · 다른사진 50%"), "t-s")
    return close(parts)


# ---------------------------------------------------------------------------
# Fig. 12  M0–M7 leak-free ablation & explicit constraints
# ---------------------------------------------------------------------------


def render_fig12_m0_m7_constraints_svg(stats: Mapping[str, Any] = DEFAULT_REPORT_STATS, *, lang: str = "ko") -> str:
    _validate_lang(lang)
    en = lang == "en"
    v2 = stats["v2_audit"]
    rows = v2["m0_m7_full182"]
    exp = v2["explicit_constraints"]
    H = 354
    parts = open_svg(
        W,
        H,
        _t(
            en,
            "Leak-free M0-M7 full-182 ablation and explicit constraint benchmark",
            "누수 제거 M0–M7 182풀 절제 실험 및 명시 제약 벤치마크",
        ),
    )

    # (a) M0-M7 full 182 MRR + R@1
    panel_label(parts, 24, 24, "a", _t(en, "Leak-free M0–M7 full-182 ablation", "누수 제거 M0–M7 182풀 절제 (MRR)"))
    text(parts, 38, 44, _t(en, "Zero affective text in M0–M7 catalog indexes", "색인 원문 0% · M0은 구조 메타만 사용"), "t-s")
    lx = swatch(parts, 24, 62, K["accent"], "MRR (R@1%)")
    swatch(parts, lx, 62, K["amber"], _t(en, "Interactive sim (M7)", "대화형 시뮬 (M7)"))

    x0, full, top = 122.0, 172.0, 74.0
    bot = top + len(rows) * 26 + 4
    x_ticks(parts, x0, full, top, bot, (0.0, 0.25, 0.50, 0.75, 1.0), 0.0, 1.0, "{:g}")
    for i, r in enumerate(rows):
        y = top + 4 + i * 26
        is_best_static = r["id"] == "M2"
        is_sim = r["id"] == "M7"
        c = K["amber"] if is_sim else (K["accent"] if is_best_static else (K["base"] if r["id"] == "M0" else K["accent_mid"]))
        lbl = f"{r['id']} {r['en']}" if en else r["ko"]
        text(parts, x0 - 8, y + 12, lbl, "t-s", anchor="end", weight=650 if (is_best_static or is_sim) else 500, fill=K["ink"] if (is_best_static or is_sim) else K["ink2"])
        _hbar(parts, x0, y, full, r["mrr"], 1.0, c, 15, f".{round(r['mrr'] * 1000):03d} ({r['r1']:.0f}%)", label_fill=K["accent"] if is_best_static else K["ink2"], bold=is_best_static or is_sim)
    line(parts, x0, top, x0, bot, cls="axis")
    text(parts, 24, 338, _t(en, "Parentheses show Recall@1; M7 = 1-click oracle sim.", "괄호는 Recall@1(%); M7은 1클릭 오라클 시뮬."), "t-s")

    # (b) Explicit constraint benchmark (Sat@5 vs Violation@5)
    line(parts, 376, 14, 376, H - 14, stroke=K["grid"])
    bx = 392.0
    panel_label(parts, bx, 24, "b", _t(en, "Explicit constraint check (32q)", "명시 제약 벤치마크 (32질의 · 182풀)"))
    lx = swatch(parts, bx, 46, K["green"], _t(en, "Constraint Sat@5 (%)", "제약 만족률 (%)"))
    swatch(parts, lx, 46, K["red"], _t(en, "Violation@5 (%)", "위반률 (%)"))

    x1, top2, pw2, ph2 = bx + 36.0, 74.0, 224.0, 198.0
    y_ticks(parts, x1, pw2, top2, ph2, (0, 25, 50, 75, 100), 0, 100, "{:g}")
    models_b = [("M2", "M2 Text LoRA"), ("M5", "M5 MM+Mat"), ("M6", "M6 +Constr")]
    gw = pw2 / 3.0
    bw, gap = 25.0, 5.0
    for gi, (mk, mlbl) in enumerate(models_b):
        d = exp[mk]
        cx = x1 + gw * gi + gw / 2.0
        sx = cx - (2 * bw + gap) / 2.0
        for bi, (val, col) in enumerate(((d["sat5"], K["green"]), (d["viol5"], K["red"]))):
            bx_i = sx + bi * (bw + gap)
            bh = ph2 * val / 100.0
            rect(parts, bx_i, top2 + ph2 - bh, bw, bh, fill=col, rx=1.5)
            text(parts, bx_i + bw / 2.0, top2 + ph2 - bh - 5, f"{val:.1f}%", "t-v", size=9.2, anchor="middle", fill=col, weight=650)
        text(parts, cx, top2 + ph2 + 18, mlbl, "t-b", size=10.2, anchor="middle", weight=650 if mk == "M6" else 500, fill=K["ink"])
        text(parts, cx, top2 + ph2 + 33, f"nDCG .{round(d['ndcg5'] * 1000):03d}", "t-xs", anchor="middle")
    line(parts, x1, top2 + ph2, x1 + pw2, top2 + ph2, cls="axis")
    text(parts, bx, 338, _t(en, "M6 eliminates avoid violations (47.5% → 0.0%).", "M6은 명시 조건 위반을 47.5% → 0.0%로 차단."), "t-s")
    return close(parts)


# ---------------------------------------------------------------------------
# Fig. 13  Group 5-Fold CV, Multi-Seed & LOCO
# ---------------------------------------------------------------------------


def render_fig13_kfold_seed_loco_svg(stats: Mapping[str, Any] = DEFAULT_REPORT_STATS, *, lang: str = "ko") -> str:
    _validate_lang(lang)
    en = lang == "en"
    v2 = stats["v2_audit"]
    kf, fs, ts = v2["kfold_182"], v2["five_seed_full182"], v2["three_seed_joint_full182"]
    loco = v2["loco"]
    H = 304
    parts = open_svg(
        W,
        H,
        _t(
            en,
            "Group 5-Fold CV, multi-seed stability, and Leave-One-Category-Out MRR",
            "그룹 5-Fold 교차 검증, 다중 시드 안정성 및 카테고리 제외(LOCO) 일반화",
        ),
    )

    # (a) 5-Fold & Multi-Seed Mean ± SD whiskers
    panel_label(parts, 24, 24, "a", _t(en, "5-Fold CV & multi-seed (full 182)", "5-Fold CV & 다중 시드 (182풀 MRR)"))
    text(parts, 38, 44, _t(en, "Mean ± 1 SD MRR across folds / seeds", "폴드 · 시드 평균 ± 1 SD (MRR)"), "t-s")
    x0, full, top = 140.0, 174.0, 66.0
    bot = 250.0
    lo, hi = 0.30, 0.90
    x_ticks(parts, x0, full, top, bot, (0.3, 0.5, 0.7, 0.9), lo, hi, "{:.1f}")
    rows_a = [
        (_t(en, "5-Fold Frozen", "5-Fold 동결"), kf["frozen_mrr"], kf["frozen_std"], K["base2"], ""),
        (_t(en, "5-Fold LoRA", "5-Fold LoRA"), kf["lora_mrr"], kf["lora_std"], K["accent"], "p = .0002"),
        (_t(en, "5-Seed Text LoRA", "5-시드 Text"), fs["mrr"], fs["mrr_std"], K["green"], "R@5 92.8%"),
        (_t(en, "3-Seed Joint LoRA", "3-시드 Joint"), ts["mrr"], ts["mrr_std"], K["accent_mid"], "R@5 86.1%"),
    ]
    for i, (lbl, mu, sd, c, note_s) in enumerate(rows_a):
        ry = 94.0 + i * 44.0
        text(parts, x0 - 10, ry + 4, lbl, "t-b", anchor="end", weight=650 if i in (1, 2) else 500)
        line(parts, x0, ry, x0 + full, ry, stroke=K["grid"], sw=1)
        xm = x0 + full * (mu - lo) / (hi - lo)
        xl = x0 + full * (max(lo, mu - sd) - lo) / (hi - lo)
        xr = x0 + full * (min(hi, mu + sd) - lo) / (hi - lo)
        line(parts, xl, ry, xr, ry, stroke=c, sw=2.2)
        line(parts, xl, ry - 4, xl, ry + 4, stroke=c, sw=1.5)
        line(parts, xr, ry - 4, xr, ry + 4, stroke=c, sw=1.5)
        parts.append(f'<circle cx="{xm:.1f}" cy="{ry:.1f}" r="4.5" fill="{c}"/>')
        text(parts, xm, ry - 10, f".{round(mu * 1000):03d} ± .{round(sd * 1000):03d}", "t-v", size=9.5, anchor="middle", fill=c, weight=650)
        if note_s:
            text(parts, xm, ry + 15, note_s, "t-xs", anchor="middle")
    text(parts, 24, 288, _t(en, "Pooled 182-cluster ΔMRR = +.139 (p = .0002)", "통합 182클러스터 ΔMRR = +.139 (p = .0002)"), "t-s")

    # (b) LOCO dumbbells
    line(parts, 344, 14, 344, H - 14, stroke=K["grid"])
    bx = 360.0
    panel_label(parts, bx, 24, "b", _t(en, "Leave-One-Category-Out (MRR)", "카테고리 제외 교차 검증 (LOCO)"))
    lx = bx
    parts.append(f'<circle cx="{lx + 5:.1f}" cy="40.5" r="4" fill="{K["white"]}" stroke="{K["base2"]}" stroke-width="1.5"/>')
    text(parts, lx + 14, 44, _t(en, "Frozen", "동결"), "t-s", fill=K["ink2"])
    lx += 14 + tw(_t(en, "Frozen", "동결"), 10) + 14
    lx = swatch(parts, lx, 44, K["accent"], _t(en, "Gain", "개선"), kind="dot")
    swatch(parts, lx, 44, K["red"], _t(en, "Domain drop", "도메인 하락"), kind="dot")

    tx, tw_b = bx + 78.0, 154.0
    val_x = tx + tw_b + 12.0
    lo_b, hi_b = 0.30, 0.90
    for t in (0.3, 0.5, 0.7, 0.9):
        gx = tx + tw_b * (t - lo_b) / (hi_b - lo_b)
        line(parts, gx, 76, gx, 250, stroke=K["grid"], dash="2 3")
        text(parts, gx, 264, f"{t:.1f}", "t-tick", anchor="middle")
    for i, item in enumerate(loco):
        ry = 104.0 + i * 54.0
        a, b = item["frozen_mrr"], item["lora_mrr"]
        drop = b < a
        col = K["red"] if drop else K["accent"]
        line_col = "#d9a596" if drop else K["accent_mid"]
        lbl = f"{item['en']} ({item['n']})" if en else f"{item['cat']} ({item['n']})"
        text(parts, bx, ry + 4, lbl, "t-b", weight=600)
        line(parts, tx, ry, tx + tw_b, ry, stroke=K["grid"], sw=1)
        xa = tx + tw_b * (a - lo_b) / (hi_b - lo_b)
        xb = tx + tw_b * (b - lo_b) / (hi_b - lo_b)
        line(parts, xa, ry, xb, ry, stroke=line_col, sw=2.5)
        parts.append(f'<circle cx="{xa:.1f}" cy="{ry:.1f}" r="4.5" fill="{K["white"]}" stroke="{K["base2"]}" stroke-width="1.6"/>')
        parts.append(f'<circle cx="{xb:.1f}" cy="{ry:.1f}" r="4.8" fill="{col}"/>')
        text(parts, val_x, ry + 3, f".{round(a * 1000):03d} → .{round(b * 1000):03d}", "t-v", size=10, fill=col, weight=650)
        text(parts, val_x, ry + 16, f"p = {item['p']:.4f}" if item["p"] < 0.01 else f"p = {item['p']:.3f}", "t-xs")
    text(parts, bx, 288, _t(en, "Beauty holdout shows honest cross-domain drop.", "뷰티 전체 제외 시 솔직한 도메인 이동 하락 관찰."), "t-s")
    return close(parts)


# ---------------------------------------------------------------------------
# Fig. 14  6-regime QBC robustness & Tier-C property/conflict audit
# ---------------------------------------------------------------------------


def render_fig14_committee_tierc_svg(stats: Mapping[str, Any] = DEFAULT_REPORT_STATS, *, lang: str = "ko") -> str:
    _validate_lang(lang)
    en = lang == "en"
    v2 = stats["v2_audit"]
    regimes = v2["committee_robustness"]
    tc = v2["tier_c_props"]
    H = 376
    parts = open_svg(
        W,
        H,
        _t(
            en,
            "6-regime committee robustness simulation and Tier-C property/conflict audit",
            "6-체제 위원회 견고성 시뮬레이션 및 Tier-C 물성·상충 감사",
        ),
    )

    # (a) 6-regime committee robustness (Kendall tau dots)
    panel_label(parts, 24, 24, "a", _t(en, "6-regime committee sim (mean τ)", "6-체제 QBC 견고성 시뮬 (평균 τ)"))
    text(parts, 38, 44, _t(en, "182 clusters (127/55) · offline simulation", "182클러스터 (127/55) · 인간 실험 아님"), "t-s")
    lx = swatch(parts, 24, 62, K["accent"], "QBC", kind="dot")
    lx = swatch(parts, lx, 62, K["base2"], _t(en, "Random", "무작위"), kind="dot")
    swatch(parts, lx, 62, K["amber"], _t(en, "1-Facet", "단일속성"), kind="dot")

    x0, full, top = 128.0, 166.0, 78.0
    bot = top + len(regimes) * 38
    x_ticks(parts, x0, full, top, bot, (0.0, 0.25, 0.50, 0.75), 0.0, 0.78, "{:.2g}")
    for i, r in enumerate(regimes):
        ry = top + 18 + i * 38
        lbl = r["en"] if en else r["ko"]
        text(parts, x0 - 8, ry + 4, lbl, "t-s", anchor="end", fill=K["ink2"])
        line(parts, x0, ry, x0 + full, ry, stroke=K["grid"], sw=1)
        vals = sorted(((r["facet"], K["amber"]), (r["rand"], K["base2"]), (r["qbc"], K["accent"])), key=lambda z: z[0])
        line(parts, x0 + full * vals[0][0] / 0.78, ry, x0 + full * vals[-1][0] / 0.78, ry, stroke=K["box"], sw=1.4)
        for v, c in ((r["facet"], K["amber"]), (r["rand"], K["base2"]), (r["qbc"], K["accent"])):
            cx = x0 + full * min(1.0, max(0.0, v / 0.78))
            parts.append(f'<circle cx="{cx:.1f}" cy="{ry:.1f}" r="4.2" fill="{c}" stroke="{K["white"]}" stroke-width="0.9"/>')
        text(parts, x0 + full + 10, ry + 4, f".{round(r['qbc'] * 1000):03d}", "t-v", size=9.8, fill=K["accent"] if r["qbc"] >= 0.5 else K["red"], weight=650)
    line(parts, x0, top, x0, bot, cls="axis")
    text(parts, 24, 336, _t(en, "Label shows QBC mean τ; out-of-model needs escape.", "오른쪽 수치 = QBC 평균 τ; 모델 밖은 자유검색 필요."), "t-s")

    # (b) Tier-C physical coverage & conflict counts
    line(parts, 356, 14, 356, H - 14, stroke=K["grid"])
    bx = 372.0
    panel_label(parts, bx, 24, "b", _t(en, "Tier-C properties & review alerts (190)", "Tier-C 물성 서술 & 검토 경보 (190종)"))
    text(parts, bx + 14, 44, _t(en, "111/190 extracted (328 values) · Tier-A lab = 0", "111종 328건 서술 수치 · 실측 Tier-A = 0건"), "t-s", fill=K["red"])

    x1, full2 = bx + 98.0, 152.0
    y = 66.0
    for m in tc["metrics"]:
        lbl = m["en"] if en else m["ko"]
        text(parts, x1 - 8, y + 10, lbl, "t-s", anchor="end")
        _hbar(parts, x1, y, full2, m["count"], 120.0, K["accent_mid"], 13, str(m["count"]), label_fill=K["ink2"])
        y += 20.0
    line(parts, bx, y + 4, W - 24, y + 4, stroke=K["rule"])
    al = tc["alert_specimens"]
    text(
        parts,
        bx,
        y + 20,
        _t(
            en,
            f"Review alerts: {al['conflict_or_check']}/190 (conflict {al['conflict']} · check {al['check']})",
            f"검토 경보 {al['conflict_or_check']}/190종 (충돌 {al['conflict']} · 확인 필요 {al['check']})",
        ),
        "t-s",
        weight=650,
        fill=K["ink"],
    )
    y += 28.0
    kind_color = {"conflict": K["red"], "check": K["amber"], "note": K["base2"]}
    kind_label = {"conflict": _t(en, "conflict", "충돌"), "check": _t(en, "check", "확인"), "note": _t(en, "note", "참고")}
    for c_item in tc["conflicts"]:
        lbl = c_item["en"] if en else c_item["ko"]
        col = kind_color[c_item["kind"]]
        text(parts, x1 - 8, y + 10, lbl, "t-s", anchor="end", fill=K["ink2"] if c_item["kind"] != "note" else K["muted"])
        _hbar(parts, x1, y, full2, c_item["count"], 120.0, col, 13, f"{c_item['count']} {kind_label[c_item['kind']]}", label_fill=col)
        y += 20.0
    gc = tc["gloss_consistency"]
    text(
        parts,
        bx,
        y + 12,
        _t(
            en,
            f"Gloss word vs tag: {gc['agreement']:.0%} agree [{gc['lo']:.0%}–{gc['hi']:.0%}], κ {gc['kappa']:.2f}",
            f"광택어 vs 등록 외관 일치 {gc['agreement']:.0%} [{gc['lo']:.0%}–{gc['hi']:.0%}], κ {gc['kappa']:.2f}",
        ),
        "t-s",
        weight=650,
        fill=K["ink2"],
    )
    text(
        parts,
        bx,
        y + 28,
        _t(en, f"{gc['clusters']} comparable clusters · exploratory", f"비교 가능 {gc['clusters']}클러스터 · 탐색적 결과"),
        "t-s",
    )
    text(parts, bx, H - 14, _t(en, "Only same-construct pairs count as conflict; all values keep [C].", "같은 개념끼리만 '충돌', 나머지는 '확인 필요'. 수치는 모두 [추정·C]."), "t-s")
    return close(parts)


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
    ("fig11-pool-length-and-multiview", render_fig11_pool_length_multiview_svg),
    ("fig12-m0-m7-ablation-and-constraints", render_fig12_m0_m7_constraints_svg),
    ("fig13-kfold-seed-loco-generalization", render_fig13_kfold_seed_loco_svg),
    ("fig14-committee-robustness-and-tierc", render_fig14_committee_tierc_svg),
)

DASHBOARD_EXTRA_RENDERERS: tuple[tuple[str, Any], ...] = (
    ("before-after-scorecard", render_before_after_scorecard_svg),
    ("rag-rerank-flow", render_rag_rerank_flow_svg),
    ("finetune-ollama-map", render_finetune_ollama_map_svg),
    ("research-insights-atlas", render_research_insights_atlas_svg),
)


def render_paper_figures_bundle(stats: Mapping[str, Any] = DEFAULT_REPORT_STATS, *, lang: str = "ko") -> dict[str, str]:
    """Return {stem: svg_text} for all 10 standalone paper figures in lang."""
    _validate_lang(lang)
    return {stem: fn(stats, lang=lang) for stem, fn in PAPER_FIGURE_RENDERERS}


def render_extra_dashboards_bundle(stats: Mapping[str, Any] = DEFAULT_REPORT_STATS, *, lang: str = "ko") -> dict[str, str]:
    """Return {stem: svg_text} for the explainer diagrams (scorecard, RAG, fine-tuning, atlas)."""
    _validate_lang(lang)
    return {stem: fn(stats, lang=lang) for stem, fn in DASHBOARD_EXTRA_RENDERERS}
