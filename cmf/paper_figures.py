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


def render_paper_figures_bundle(stats: Mapping[str, Any] = DEFAULT_REPORT_STATS, *, lang: str = "ko") -> dict[str, str]:
    """Return {stem: svg_text} for all 10 standalone paper figures in lang."""
    _validate_lang(lang)
    return {stem: fn(stats, lang=lang) for stem, fn in PAPER_FIGURE_RENDERERS}


def render_extra_dashboards_bundle(stats: Mapping[str, Any] = DEFAULT_REPORT_STATS, *, lang: str = "ko") -> dict[str, str]:
    """Return {stem: svg_text} for the explainer diagrams (scorecard, RAG, fine-tuning, atlas)."""
    _validate_lang(lang)
    return {stem: fn(stats, lang=lang) for stem, fn in DASHBOARD_EXTRA_RENDERERS}
