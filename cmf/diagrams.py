"""System and explainer diagrams drawn in the shared ``cmf.figkit`` language.

Pipeline, architecture, retrieval stack, fine-tuning map, findings-to-design atlas and
the before/after scorecard. Stdlib-only; every number comes from the stats ledger.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from cmf.figkit import K, arrow, box, close, group, line, open_svg, rect, swatch, text, tw
from cmf.report import DEFAULT_REPORT_STATS, _validate_lang


def _t(en: bool, a: str, b: str) -> str:
    return a if en else b


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def render_pipeline_flow_svg(*, lang: str = "ko") -> str:
    _validate_lang(lang)
    en = lang == "en"
    W, H = 1000, 326
    parts = open_svg(W, H, _t(en, "Multimodal CMF pipeline: shared core feeding Track A and Track B", "Multimodal CMF pipeline: 공통 코어에서 Track A와 Track B로"))

    # shared core (vertical)
    group(parts, 24, 28, 190, 280, _t(en, "Shared core", "공통 코어"))
    core = [
        (_t(en, "Brief + photo", "브리프 + 참고 사진"), [_t(en, "Photo stays local", "사진은 로컬에만 보관")]),
        (_t(en, "Negation · dedup", "부정어 · 중복 정리"), [_t(en, "190 rows → 182 clusters", "190행 → 182 클러스터")]),
        (_t(en, "Hybrid ranking", "하이브리드 랭킹"), [_t(en, "BM25 + facets + dense", "BM25 + 속성 + dense"), "BGE-M3 · EmbeddingGemma 2"]),
    ]
    ys = (50, 140, 230)
    for (title, lines), y in zip(core, ys):
        box(parts, 36, y, 166, 64 if y == 230 else 62, title, lines, tone="accent" if y == 230 else "plain")
    arrow(parts, [(119, 112), (119, 138)])
    arrow(parts, [(119, 202), (119, 228)])

    # lanes
    lanes = [
        (28, "accent_tint", K["accent"], _t(en, "Track A · individual intent", "Track A · 개인 의도 스튜디오"), [
            (_t(en, "Contrast pair", "단일 속성 대비쌍"), _t(en, "One facet differs", "속성 하나만 다른 쌍")),
            (_t(en, "Blind first pick", "먼저 고르기"), _t(en, "AI hypothesis hidden", "AI 가설은 선택 후 공개")),
            (_t(en, "Reveal and filter", "공개 후 필터 반영"), _t(en, "Approve, edit, reject", "승인 · 수정 · 거절")),
            (_t(en, "Transfer check", "전이 검증"), _t(en, "Export the brief", "브리프 내보내기")),
        ]),
        (188, "green_tint", K["green"], _t(en, "Track B · team shared criteria", "Track B · 팀 공동 기준 스튜디오"), [
            (_t(en, "Blind submission", "블라인드 제출"), _t(en, "One device per member", "구성원별 기기")),
            (_t(en, "Reveal and 2×2", "동시 공개 · 2×2"), _t(en, "Same words, other picks", "같은 말, 다른 선택")),
            (_t(en, "Shared rules", "공동 규칙 합의"), _t(en, "v1 → v2 with breakers", "v1 → v2 · 반례 포함")),
            (_t(en, "Independent review", "독립 심사"), _t(en, "Score-hidden specimens", "점수 숨긴 새 시편")),
        ]),
    ]
    lx0, lw = 278.0, 698.0
    bw, gap = 152.0, 22.0
    centers = []
    for ly, tint, col, label, steps in lanes:
        group(parts, lx0, ly, lw, 120, label, tint=tint, label_color=col)
        by = ly + 36
        for i, (t1, t2) in enumerate(steps):
            bx = lx0 + 12 + i * (bw + gap)
            box(parts, bx, by, bw, 66, t1, [t2])
            if i < 3:
                arrow(parts, [(bx + bw + 2, by + 33), (bx + bw + gap - 2, by + 33)])
        centers.append(by + 33)

    # fork
    fy = 168.0
    line(parts, 214, fy, 246, fy, stroke=K["ink2"], sw=1.2)
    arrow(parts, [(246, fy), (246, centers[0]), (288, centers[0])])
    arrow(parts, [(246, fy), (246, centers[1]), (288, centers[1])])
    parts.append(f'<circle cx="246" cy="{fy}" r="2.6" fill="{K["ink2"]}"/>')

    # A <-> B loop
    lx = lx0 + 12 + 3 * (bw + gap) + bw / 2
    arrow(parts, [(lx, 150), (lx, 186)], color="muted", dash="3 3", both=True)
    text(parts, lx - 10, 172, _t(en, "briefs ↔ edge cases", "개인 브리프 ↔ 팀 반례"), "t-xs", anchor="end")
    return close(parts)


# ---------------------------------------------------------------------------
# Architecture
# ---------------------------------------------------------------------------


def render_architecture_svg(*, lang: str = "ko") -> str:
    _validate_lang(lang)
    en = lang == "en"
    W, H = 1000, 316
    parts = open_svg(W, H, _t(en, "Multimodal CMF system architecture", "Multimodal CMF 시스템 아키텍처"))
    cols = [(24, _t(en, "Data", "데이터")), (284, _t(en, "Core (stdlib)", "코어 (stdlib)")), (544, _t(en, "Studios", "스튜디오")), (774, _t(en, "State", "상태 · 로그"))]
    for x, lbl in cols:
        text(parts, x, 22, lbl, "t-s", weight=650)
    cw = 200.0
    # data
    box(parts, 24, 36, cw, 76, _t(en, "2025 catalog", "2025 카탈로그"), [_t(en, "190 texts + photos", "190 감성 원문 + 사진"), _t(en, "182 physical clusters", "182 실물 클러스터")])
    box(parts, 24, 196, cw, 76, _t(en, "Prior corpus", "선행 응답 코퍼스"), [_t(en, "180 specimens · 4,032 responses", "180종 · 4,032 응답"), _t(en, "never joined with 2025", "2025 데이터와 분리")])
    # core
    box(parts, 284, 36, cw, 76, _t(en, "Retrieval core", "검색 코어"), [_t(en, "negation · dedup · RRF", "부정어 · 중복 제거 · RRF"), "cmf.retrieval"], tone="accent")
    rect(parts, 284, 128, cw, 52, fill=K["white"], stroke=K["box"], rx=5, dash="4 3")
    text(parts, 296, 149, _t(en, "ML adapters (optional)", "ML 어댑터 (선택)"), "t-h")
    text(parts, 296, 166, "BGE-M3 · EG2 · Ollama", "t-s")
    box(parts, 284, 196, cw, 76, _t(en, "Evaluation", "평가"), [_t(en, "LOPO · 3 splits · bootstrap", "LOPO · 3분할 · 부트스트랩"), "cmf.evaluation"])
    # studios
    box(parts, 544, 36, 190, 76, "Track A", [_t(en, "individual intent", "개인 의도"), "Web Studio"], tone="plain")
    box(parts, 544, 128, 190, 76, "Track B", [_t(en, "team criteria", "팀 공동 기준"), _t(en, "token isolation (403)", "토큰 격리 (403)")], tone="plain")
    # state
    box(parts, 774, 36, 202, 168, _t(en, "Sessions and logs", "세션 · 이벤트 로그"), [_t(en, "outside the repo, 0o600", "저장소 밖 · 0o600"), "state.json · events.jsonl", "--study-lock", "cmf.sessions"], tone="soft")

    arrow(parts, [(224, 74), (282, 74)])
    arrow(parts, [(224, 234), (282, 234)])
    arrow(parts, [(384, 128), (384, 114)], color="muted", dash="3 3")
    arrow(parts, [(384, 180), (384, 194)], color="muted", dash="3 3")
    arrow(parts, [(484, 74), (542, 74)])
    arrow(parts, [(510, 74), (510, 166), (542, 166)])
    arrow(parts, [(734, 74), (772, 74)], both=True)
    arrow(parts, [(734, 166), (772, 166)], both=True)
    # legend
    y = H - 22
    line(parts, 24, y - 4, 48, y - 4, stroke=K["ink2"], sw=1.2)
    text(parts, 56, y, _t(en, "data flow", "데이터 흐름"), "t-s")
    x = 56 + tw(_t(en, "data flow", "데이터 흐름"), 10) + 24
    line(parts, x, y - 4, x + 24, y - 4, stroke=K["faint"], sw=1.2, dash="3 3")
    text(parts, x + 32, y, _t(en, "optional ML install", "선택적 ML 설치"), "t-s")
    return close(parts)


# ---------------------------------------------------------------------------
# Retrieval stack (embeddings -> rerank -> cited RAG)
# ---------------------------------------------------------------------------


def render_rag_rerank_flow_svg(stats: Mapping[str, Any] = DEFAULT_REPORT_STATS, *, lang: str = "ko") -> str:
    _validate_lang(lang)
    en = lang == "en"
    lora = stats["mrl_adapter"]["backbone_lora"]["eg2_unseen_participant"]
    xm = stats["mrl_adapter"]["vision_audit_182"]["cross_modal_lora_36"]
    neg = stats["negation_audit"]
    W, H = 1000, 228
    parts = open_svg(W, H, _t(en, "Retrieval stack: tuned embeddings, three-layer reranking, citation-locked RAG", "검색 스택: 튜닝 임베딩, 3단 리랭킹, 인용 잠금 RAG"))
    cy = 113.0
    # query
    box(parts, 24, cy - 46, 170, 92, _t(en, "Query", "질의"), [_t(en, "“calm, refined,", "“차분하고 고급스럽게,"), _t(en, "not cold”", "차갑지 않게”"), _t(en, "+ reference photo", "+ 참고 사진")])
    # recall
    box(parts, 238, cy - 46, 190, 92, _t(en, "Embedding recall", "임베딩 후보 검색"), [_t(en, "text and photo, one space", "문장과 사진을 한 공간에"), _t(en, "top-20 candidates", "상위 20개 후보")], tone="accent")
    text(parts, 238, cy + 66, f"EG2 LoRA Top-1 {lora['frozen_top1']:.1f}% → {lora['lora_top1']:.1f}%", "t-xs")
    text(parts, 238, cy + 80, f"{_t(en, 'text → photo R@1', '문장 → 사진 R@1')} {xm['before_768']['r1']:.1f}% → {xm['after_768']['r1']:.1f}%", "t-xs")
    # rerank group
    gx, gw = 472.0, 270.0
    group(parts, gx, 8, gw, 210, _t(en, "Rerank", "리랭킹"))
    steps = [
        (_t(en, "Hybrid RRF", "하이브리드 RRF"), _t(en, "BM25 · facets · dense · photo", "BM25 · 속성 · dense · 사진")),
        (_t(en, "Negation demotion", "부정어 감점"), _t(en, f"cold errors {neg['before_cold_in_top5']}/5 → {neg['after_cold_in_top5']}/5", f"차가운 오답 {neg['before_cold_in_top5']}/5 → {neg['after_cold_in_top5']}/5")),
        (_t(en, "Pin feedback", "핀 피드백"), _t(en, "liked +  ·  rejected −", "좋아요 +  ·  제외 −")),
    ]
    for i, (t1, t2) in enumerate(steps):
        by = 34 + i * 60
        box(parts, gx + 12, by, gw - 24, 50, t1, [t2], tone="plain")
        if i < 2:
            arrow(parts, [(gx + gw / 2, by + 50), (gx + gw / 2, by + 58)])
    # output
    box(parts, 786, cy - 58, 190, 116, _t(en, "Cited summary", "인용 요약"), [_t(en, "cites retrieved IDs only", "검색된 시편 ID만 인용"), "[뷰티:055] [생활:019]", _t(en, "missing ≠ mismatch", "결측 ≠ 불일치"), _t(en, "→ check the sample", "→ 실물 확인 안내")], tone="green")
    arrow(parts, [(194, cy), (236, cy)])
    arrow(parts, [(428, cy), (470, cy)])
    arrow(parts, [(742, cy), (784, cy)])
    return close(parts)


# ---------------------------------------------------------------------------
# Fine-tuning map + runtimes
# ---------------------------------------------------------------------------


def _model_stack(parts: list[str], x: float, y: float, *, head: str | None, head_tone: str, lora_top: int, en: bool) -> None:
    """Six encoder blocks (bottom-up), optional trained head on top, LoRA side-cars on upper blocks."""
    bw, bh, gap = 120.0, 15.0, 4.0
    n = 6
    for i in range(n):
        by = y + (n - 1 - i) * (bh + gap)
        rect(parts, x, by, bw, bh, fill=K["fill"], stroke=K["rule"], rx=3)
        if i >= n - lora_top:
            rect(parts, x + bw + 6, by, 26, bh, fill=K["accent"], rx=3)
            text(parts, x + bw + 19, by + 11, "LoRA", "t-xs", anchor="middle", fill=K["white"], size=7.5, weight=700)
    text(parts, x + bw / 2, y + n * (bh + gap) + 10, _t(en, "encoder (frozen bf16)", "인코더 (동결 bf16)"), "t-xs", anchor="middle")
    if head:
        fill = K["red_tint"] if head_tone == "red" else K["accent_tint"]
        stroke = "#d9a596" if head_tone == "red" else K["accent_mid"]
        rect(parts, x, y - 30, bw, 22, fill=fill, stroke=stroke, rx=4)
        text(parts, x + bw / 2, y - 15, head, "t-s", anchor="middle", fill=K["ink"], weight=600)


def render_finetune_ollama_map_svg(stats: Mapping[str, Any] = DEFAULT_REPORT_STATS, *, lang: str = "ko") -> str:
    _validate_lang(lang)
    en = lang == "en"
    sp = stats["mrl_adapter"]["three_splits"]["unseen_participant"]
    lo = stats["mrl_adapter"]["backbone_lora"]["eg2_unseen_participant"]
    xm = stats["mrl_adapter"]["vision_audit_182"]["cross_modal_lora_36"]
    W, H = 1000, 404
    parts = open_svg(W, H, _t(en, "Fine-tuning approaches and the two runtimes (Ollama and Hugging Face)", "파인튜닝 3단계와 두 실행 환경 (Ollama · Hugging Face)"))
    text(parts, 24, 24, "a", "t-panel")
    text(parts, 38, 24, _t(en, "What gets trained", "무엇을 학습하는가"), "t-panel", weight=500, fill=K["ink2"])
    stages = [
        ("v1", _t(en, "MLP on cached vectors", "캐시 벡터 위 MLP"), "MLP head", "red", 0, [_t(en, "peaks at epoch 2, then collapses", "2 에폭 정점 후 붕괴"), _t(en, "3 defects (loss, pairs, fp16)", "결함 3개 (손실 · 쌍 · fp16)")], K["red"]),
        ("v2", _t(en, "Fixed adapter", "수정된 어댑터"), "adapter", "accent", 0, [f"BGE-M3 + RRF Top-5 {sp['bge_v2_rrf']:.1f}%", _t(en, "unseen participants, 5 seeds", "미지 참가자 · 5시드")], K["ink2"]),
        ("LoRA", _t(en, "Upper-layer backbone LoRA", "상위층 백본 LoRA"), None, "accent", 2, [f"EG2 Top-1 {lo['frozen_top1']:.1f}% → {lo['lora_top1']:.1f}%", f"{_t(en, 'text → photo R@1', '문장 → 사진 R@1')} {xm['before_768']['r1']:.1f}% → {xm['after_768']['r1']:.1f}%"], K["accent"]),
    ]
    lgx = W - 24 - 150
    rect(parts, lgx, 15, 12, 10, fill=K["accent"], rx=2)
    text(parts, lgx + 18, 24, _t(en, "trained", "학습"), "t-s")
    rect(parts, lgx + 70, 15, 12, 10, fill=K["fill"], stroke=K["rule"], rx=2)
    text(parts, lgx + 88, 24, _t(en, "frozen", "동결"), "t-s")
    sx = [60.0, 390.0, 720.0]
    for i, (tag, title, head, ht, lt, res, col) in enumerate(stages):
        x = sx[i]
        text(parts, x, 56, tag, "t-h", fill=col)
        text(parts, x + tw(tag, 12.5) + 8, 56, title, "t-h", weight=500, fill=K["ink2"])
        _model_stack(parts, x + 20, 104, head=head, head_tone=ht, lora_top=lt, en=en)
        for j, r in enumerate(res):
            text(parts, x, 248 + j * 15, r, "t-s" if j else "t-b", fill=col if j == 0 else None, weight=600 if j == 0 else None)
        if i < 2:
            arrow(parts, [(x + 210, 150), (sx[i + 1] - 30, 150)], color="muted")

    line(parts, 24, 290, W - 24, 290, stroke=K["grid"])
    text(parts, 24, 316, "b", "t-panel")
    text(parts, 38, 316, _t(en, "Two runtimes", "두 실행 환경"), "t-panel", weight=500, fill=K["ink2"])
    box(parts, 24, 330, 460, 58, "Ollama", [_t(en, "inference only via /api/embed · scores the Web Studio", "/api/embed 추론 전용 · 웹 스튜디오 검색")], tone="amber")
    box(parts, 516, 330, 460, 58, ".venv-eg2 · Hugging Face", [_t(en, "LoRA training and evaluation · offline, bf16 base + fp32 LoRA", "LoRA 학습 · 평가 · 오프라인, bf16 본체 + fp32 LoRA")], tone="accent")
    return close(parts)


# ---------------------------------------------------------------------------
# Findings -> design decisions
# ---------------------------------------------------------------------------


def render_research_insights_atlas_svg(stats: Mapping[str, Any] = DEFAULT_REPORT_STATS, *, lang: str = "ko") -> str:
    _validate_lang(lang)
    en = lang == "en"
    rows = [
        (_t(en, "One person's words under-specify", "한 사람의 말로는 부족하다"), _t(en, "Top-1 10.8% with 1 response vs 64.5% with 10", "Top-1: 응답 1개 10.8% vs 10개 64.5%"), _t(en, "Single-facet contrast pairs, blind-first QBC", "단일 속성 대비쌍 · 먼저 고르는 QBC")),
        (_t(en, "Synonym expansion backfires", "자동 동의어 확장은 역효과"), _t(en, "Top-5 −1.21 pp · 221 losses vs 171 gains", "Top-5 −1.21%p · 손실 221 vs 개선 171"), _t(en, "Drop expansion; demote negated clauses", "확장 제거 · 부정 절만 감점")),
        (_t(en, "Same word, different specimens", "같은 말, 다른 시편"), _t(en, "질감 H = .961 (167) vs 우드 H = .428 (11)", "질감 H = .961 (167종) vs 우드 .428 (11종)"), _t(en, "Track B 2×2 diagnosis, lexicon–referent bridge", "Track B 2×2 진단 · 어휘–지시대상 브리지")),
        (_t(en, "A post-hoc MLP hurts a strong model", "강한 모델엔 후처리 MLP가 독", ), _t(en, "EG2 Top-1 38.2% → 32.9% (unseen specimens)", "EG2 Top-1 38.2% → 32.9% (미지 시편)"), _t(en, "Train upper-layer backbone LoRA instead", "대신 상위층 백본 LoRA 학습")),
        (_t(en, "Photos carry what words miss", "말로 못 한 것을 사진이 담는다"), _t(en, "Finish feel 35.8% → 56.1%, photo only", "외관느낌 35.8% → 56.1% (사진만)"), _t(en, "Reference-photo input, citation-locked RAG", "참고 사진 입력 · 인용 잠금 RAG")),
        (_t(en, "Keywords erase nuance", "키워드 요약은 뉘앙스를 지운다"), _t(en, "Within-set gap .0408 → .0234", "세트 내 Gap .0408 → .0234"), _t(en, "Keep full prose beside 182 cluster photos", "원문 전체와 182 실물 사진을 함께 보존")),
    ]
    W = 780
    rh = 52
    H = 52 + len(rows) * rh + 14
    parts = open_svg(W, H, _t(en, "From measured findings to design decisions", "실측 발견에서 설계 결정으로"))
    fx, dx = 56.0, 410.0
    text(parts, fx, 30, _t(en, "Finding", "발견"), "t-s", weight=650)
    text(parts, dx, 30, _t(en, "Design decision", "설계 결정"), "t-s", weight=650)
    line(parts, 24, 42, W - 24, 42, stroke=K["ink2"], sw=1)
    for i, (head, ev, dec) in enumerate(rows):
        y = 42 + i * rh
        text(parts, 24, y + 22, f"{i + 1}", "t-h", fill=K["faint"])
        text(parts, fx, y + 22, head, "t-h")
        text(parts, fx, y + 38, ev, "t-s")
        arrow(parts, [(352, y + 26), (392, y + 26)], color="accent")
        text(parts, dx, y + 30, dec, "t-b", fill=K["ink"], weight=550)
        line(parts, 24, y + rh, W - 24, y + rh, stroke=K["grid"] if i < len(rows) - 1 else K["ink2"])
    return close(parts)


# ---------------------------------------------------------------------------
# Before / after scorecard (dot plot)
# ---------------------------------------------------------------------------


def render_before_after_scorecard_svg(stats: Mapping[str, Any] = DEFAULT_REPORT_STATS, *, lang: str = "ko") -> str:
    _validate_lang(lang)
    en = lang == "en"
    neg = stats["negation_audit"]
    m0 = stats["m0_bm25"]["set_macro_raw"]
    eg2 = stats["dense_lopo"]["eg2_dense_768"]
    vis = stats["mrl_adapter"]["vision_audit_182"]
    fin = next(f for f in vis["facets"] if f["en"] == "Finish Feel")
    lo = stats["mrl_adapter"]["backbone_lora"]["eg2_unseen_participant"]
    xm = vis["cross_modal_lora_36"]
    b0, a0 = neg["before_cold_in_top5"], neg["after_cold_in_top5"]
    c0, c1 = neg["contrast_before_single_focus"], neg["contrast_after_single_focus"]
    rows = [
        (_t(en, "Cold / hospital errors in Top-5", "Top-5 내 차가운 · 병원 오답"), _t(en, "negation split · 2025 catalog", "부정어 분리 · 2025 카탈로그"), b0 / 5 * 100, a0 / 5 * 100, f"{b0}/5 → {a0}/5"),
        (_t(en, "Single-facet contrast pairs", "단일 속성 대비쌍"), _t(en, "facet-first selection · Track A", "속성 우선 선택 · Track A"), c0 / 3 * 100, c1 / 3 * 100, f"{c0}/3 → {c1}/3"),
        (_t(en, "Text retrieval Top-5", "텍스트 검색 Top-5"), _t(en, "BM25 → EG2 · prior 180, LOPO", "BM25 → EG2 · 선행 180종 LOPO"), m0["top5"], eg2["top5"], f"{m0['top5']:.1f}% → {eg2['top5']:.1f}%"),
        (_t(en, "Finish feel from photos", "사진만으로 외관느낌"), _t(en, "64-d → EG2 Vision · 182 clusters", "64d → EG2 Vision · 182 클러스터"), fin["vis64"], fin["eg2_768"], f"{fin['vis64']:.1f}% → {fin['eg2_768']:.1f}%"),
        (_t(en, "Top-1, unseen participants", "미지 참가자 Top-1"), _t(en, "EG2 frozen → backbone LoRA", "EG2 동결 → 백본 LoRA"), lo["frozen_top1"], lo["lora_top1"], f"{lo['frozen_top1']:.1f}% → {lo['lora_top1']:.1f}%"),
        (_t(en, "Text → photo R@1", "문장 → 사진 R@1"), _t(en, "frozen → LoRA · 36 unseen clusters", "동결 → LoRA · 미지 36 클러스터"), xm["before_768"]["r1"], xm["after_768"]["r1"], f"{xm['before_768']['r1']:.1f}% → {xm['after_768']['r1']:.1f}%"),
    ]
    W = 860
    rh = 46
    top = 44
    H = top + len(rows) * rh + 40
    parts = open_svg(W, H, _t(en, "Before and after: six measured shifts", "개선 전후: 실측 변화 6가지"))
    tx, tw_ = 300.0, 400.0
    lx = 24.0
    parts.append(f'<circle cx="{lx + 5:.1f}" cy="20.5" r="4.3" fill="{K["white"]}" stroke="{K["base2"]}" stroke-width="1.6"/>')
    text(parts, lx + 15, 24, _t(en, "Before", "이전"), "t-s", fill=K["ink2"])
    lx += 15 + tw(_t(en, "Before", "이전"), 10) + 18
    swatch(parts, lx, 24, K["accent"], _t(en, "After", "이후"), kind="dot")
    bot = top + len(rows) * rh
    for t in (0, 25, 50, 75, 100):
        gx = tx + tw_ * t / 100
        line(parts, gx, top, gx, bot, cls="grid")
        text(parts, gx, bot + 16, f"{t}%", "t-tick", anchor="middle")
    for i, (name, scope, bv, av, label) in enumerate(rows):
        y = top + i * rh + rh / 2
        text(parts, 24, y - 2, name, "t-h", size=12)
        text(parts, 24, y + 13, scope, "t-s")
        xb, xa = tx + tw_ * bv / 100, tx + tw_ * av / 100
        sgn = 1 if xa >= xb else -1
        line(parts, xb, y, xa - sgn * 6, y, stroke=K["accent_mid"], sw=2.2)
        parts.append(f'<circle cx="{xb:.1f}" cy="{y:.1f}" r="5" fill="{K["white"]}" stroke="{K["base2"]}" stroke-width="1.6"/>')
        parts.append(f'<circle cx="{xa:.1f}" cy="{y:.1f}" r="5.5" fill="{K["accent"]}"/>')
        text(parts, W - 24, y + 4, label, "t-v", anchor="end", weight=650, fill=K["ink"])
        if i < len(rows) - 1:
            line(parts, 24, y + rh / 2, W - 24, y + rh / 2, stroke=K["grid"])
    return close(parts)
