"""Plain-language explainer figures for first-time readers (Korean + English).

Six standalone SVGs that explain *what this project is* without jargon:

1. ``explain-01-problem``   — why words alone fail when choosing materials
2. ``explain-02-how``       — the five steps a user goes through
3. ``explain-03-tracks``    — Track A (one person) vs Track B (a team), incl. the 2×2 diagnosis
4. ``explain-04-engine``    — embeddings, fine-tuning and cited RAG as pictures
5. ``explain-05-results``   — what has been verified so far (offline, scoped)
6. ``explain-06-roadmap``   — done / next without people / needs people

Stdlib-only, drawn with the shared ``cmf.figkit`` language. Usage::

    python3 -m cmf.explainers --svg-dir docs/assets/explain
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from pathlib import Path

from cmf.figkit import K, arrow, close, line, open_svg, rect, text, tw

# Material-like swatch colours (illustrative only, not measured colours).
_MAT = [
    ("#d9d4cc", "matte"), ("#8a9098", "gloss"), ("#3a3f45", "gloss"), ("#c49a72", "rough"),
    ("#ece6da", "matte"), ("#a3b8c8", "gloss"), ("#b56a4f", "rough"), ("#6f7d6a", "matte"),
    ("#f3f1ec", "gloss"), ("#2f4858", "matte"), ("#d8b4a0", "rough"), ("#9c9a94", "matte"),
    ("#e2c9a6", "matte"), ("#5b6470", "gloss"), ("#c7cfc4", "rough"), ("#7a5a46", "matte"),
    ("#b9bec4", "gloss"), ("#e6d3c7", "rough"),
]

_LIGHT_TEXT = "#ffffff"


def _t(en: bool, a: str, b: str) -> str:
    return a if en else b


def _heading(parts: list[str], x: float, y: float, s: str, sub: str | None = None) -> None:
    text(parts, x, y, s, "t-h", size=16, weight=700)
    if sub:
        text(parts, x, y + 19, sub, "t-s", size=11.5)


def _badge(parts: list[str], cx: float, cy: float, label: str, color: str, *, r: float = 11.0) -> None:
    parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:g}" fill="{color}"/>')
    text(parts, cx, cy + 4.2, label, "t-h", anchor="middle", fill=_LIGHT_TEXT, size=12)


def _person(parts: list[str], cx: float, cy: float, color: str, *, s: float = 1.0) -> None:
    """A minimal person glyph; (cx, cy) is the centre of the head."""
    parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{7 * s:.1f}" fill="{color}"/>')
    w, h = 22 * s, 13 * s
    x0, y0 = cx - w / 2, cy + 10 * s
    parts.append(
        f'<path d="M {x0:.1f} {y0 + h:.1f} L {x0:.1f} {y0 + 6 * s:.1f} '
        f'Q {x0:.1f} {y0:.1f} {x0 + 6 * s:.1f} {y0:.1f} L {x0 + w - 6 * s:.1f} {y0:.1f} '
        f'Q {x0 + w:.1f} {y0:.1f} {x0 + w:.1f} {y0 + 6 * s:.1f} L {x0 + w:.1f} {y0 + h:.1f} Z" fill="{color}"/>'
    )


def _swatch(parts: list[str], cx: float, cy: float, r: float, color: str, finish: str, *, ring: str | None = None) -> None:
    parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{color}" stroke="#00000018" stroke-width="1"/>')
    if finish == "gloss":
        parts.append(
            f'<ellipse cx="{cx - r * 0.32:.1f}" cy="{cy - r * 0.36:.1f}" rx="{r * 0.42:.1f}" ry="{r * 0.22:.1f}" '
            f'fill="#ffffff" fill-opacity="0.55" transform="rotate(-28 {cx - r * 0.32:.1f} {cy - r * 0.36:.1f})"/>'
        )
    elif finish == "rough":
        for dx, dy in ((-0.35, -0.2), (0.2, -0.38), (0.35, 0.15), (-0.1, 0.32), (-0.42, 0.22), (0.05, -0.02)):
            parts.append(f'<circle cx="{cx + dx * r:.1f}" cy="{cy + dy * r:.1f}" r="{max(0.9, r * 0.07):.1f}" fill="#00000030"/>')
    if ring:
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r + 4:.1f}" fill="none" stroke="{ring}" stroke-width="2.4"/>')


def _card(parts: list[str], x: float, y: float, w: float, h: float, *, tone: str = "plain", sw: float = 1.0) -> None:
    fill, stroke = {
        "plain": (K["white"], K["box"]),
        "soft": (K["fill"], K["rule"]),
        "accent": (K["accent_tint"], K["accent_mid"]),
        "green": (K["green_tint"], "#9fbfac"),
        "red": (K["red_tint"], "#d9a596"),
        "amber": (K["amber_tint"], "#d6b98a"),
    }[tone]
    rect(parts, x, y, w, h, fill=fill, stroke=stroke, rx=9, sw=sw)


def _lines(parts: list[str], x: float, y: float, rows: Sequence[str], *, cls: str = "t-b", step: float = 16.0, size: float | None = None, fill: str | None = None, anchor: str = "start") -> float:
    for i, r in enumerate(rows):
        text(parts, x, y + i * step, r, cls, size=size, fill=fill, anchor=anchor)
    return y + len(rows) * step


def _tone_color(tone: str) -> str:
    return {"accent": K["accent"], "green": K["green"], "amber": K["amber"], "red": K["red"]}[tone]


# ---------------------------------------------------------------------------
# 1. The problem
# ---------------------------------------------------------------------------


def render_problem_svg(*, lang: str = "ko") -> str:
    en = lang == "en"
    W, H = 1000, 420
    parts = open_svg(W, H, _t(en, "Why words alone fail when choosing materials", "왜 말만으로는 소재를 고르기 어려운가"))
    _heading(parts, 24, 34, _t(en, "The problem: words and materials do not line up", "문제: 말과 실제 소재가 딱 맞아떨어지지 않는다"),
             _t(en, "Color · Material · Finish (CMF) decisions start from feeling words, but each person pictures a different sample.",
                "CMF(색·소재·마감)를 정할 때는 '느낌 단어'로 시작하지만, 사람마다 떠올리는 시편이 다릅니다."))

    # left: the designer's brief
    _card(parts, 24, 84, 268, 236, tone="soft")
    _person(parts, 62, 120, K["ink2"], s=1.15)
    text(parts, 88, 124, _t(en, "A designer says…", "디자이너의 요청"), "t-h", size=13)
    rect(parts, 40, 160, 236, 92, fill=K["white"], stroke=K["box"], rx=12)
    parts.append(f'<path d="M 66 160 L 74 148 L 84 160 Z" fill="{K["white"]}" stroke="{K["box"]}" stroke-width="1"/>')
    line(parts, 67, 160, 83, 160, stroke=K["white"], sw=2)
    _lines(parts, 56, 190, [
        _t(en, "“Calm and premium,", "“차분하고 고급스럽게,"),
        _t(en, "but not cold like", "병원 기구처럼"),
        _t(en, "a hospital tool.”", "차갑지는 않게”"),
    ], size=13, step=19, fill=K["ink"])
    _lines(parts, 40, 280, [
        _t(en, "Feeling words, a negation,", "느낌 단어 + 부정 표현 + 비교."),
        _t(en, "a comparison — no material named.", "소재 이름은 하나도 없음."),
    ], cls="t-s", step=15)

    arrow(parts, [(296, 202), (330, 202)], sw=1.6)

    # middle: the catalog and divergent picks
    _card(parts, 334, 84, 300, 236)
    text(parts, 350, 108, _t(en, "182 real material samples", "실물 시편 182개 (2025 카탈로그)"), "t-h", size=13)
    cols, r = 6, 15.0
    picks_a = {3, 4}
    picks_b = {6, 13}
    for i, (c, fin) in enumerate(_MAT):
        cx = 366 + (i % cols) * 46
        cy = 146 + (i // cols) * 46
        ring = K["accent"] if i in picks_a else (K["red"] if i in picks_b else None)
        _swatch(parts, cx, cy, r, c, fin, ring=ring)
    y = 290
    parts.append(f'<circle cx="356" cy="{y - 4}" r="6" fill="none" stroke="{K["accent"]}" stroke-width="2.4"/>')
    text(parts, 368, y, _t(en, "Person A's picks", "A가 떠올린 시편"), "t-s", fill=K["ink2"])
    parts.append(f'<circle cx="486" cy="{y - 4}" r="6" fill="none" stroke="{K["red"]}" stroke-width="2.4"/>')
    text(parts, 498, y, _t(en, "Person B's picks", "B가 떠올린 시편"), "t-s", fill=K["ink2"])
    text(parts, 350, 310, _t(en, "Same sentence, different samples.", "같은 문장인데 고른 시편이 다릅니다."), "t-s", weight=650, fill=K["ink"])

    arrow(parts, [(638, 202), (668, 202)], sw=1.6)

    # right: three reasons
    reasons = [
        ("red", _t(en, "Words are vague", "단어가 모호하다"),
         _t(en, "“Texture” is used for 129 samples", "‘질감’ 한 단어가 129개 시편에"),
         _t(en, "that look very different.", "흩어져 쓰입니다.")),
        ("amber", _t(en, "Taste is hard to say", "취향은 말로 다 안 나온다"),
         _t(en, "People find their criteria", "직접 비교해 봐야"),
         _t(en, "only by comparing samples.", "기준이 드러납니다.")),
        ("accent", _t(en, "Teams think they agree", "팀은 합의한 줄 안다"),
         _t(en, "Same word, but members", "같은 단어를 쓰면서"),
         _t(en, "picked different samples.", "서로 다른 시편을 고릅니다.")),
    ]
    for i, (tone, title, l1, l2) in enumerate(reasons):
        y0 = 84 + i * 80
        _card(parts, 672, y0, 304, 72, tone=tone)
        _badge(parts, 694, y0 + 22, str(i + 1), _tone_color(tone))
        text(parts, 714, y0 + 27, title, "t-h", size=13)
        text(parts, 714, y0 + 46, l1, "t-s", size=10.5)
        text(parts, 714, y0 + 61, l2, "t-s", size=10.5)

    # goal band
    _card(parts, 24, 338, 952, 62, tone="green", sw=1.2)
    text(parts, 44, 364, _t(en, "Goal of this research", "이 연구의 목표"), "t-h", size=13.5, fill=K["green"])
    text(parts, 44, 384, _t(en, "Not to let the AI pick for you — to help people and teams build judgment criteria they can still use after the tool is turned off.",
                            "AI가 대신 골라 주는 것이 아니라, 사람과 팀이 도구를 끈 뒤에도 스스로 쓸 수 있는 판단 기준을 만들도록 돕는 것."), "t-b", size=12, fill=K["ink"])
    return close(parts)


# ---------------------------------------------------------------------------
# 2. How it works (five steps)
# ---------------------------------------------------------------------------


def render_how_svg(*, lang: str = "ko") -> str:
    en = lang == "en"
    W, H = 1000, 396
    parts = open_svg(W, H, _t(en, "How the studio works in five steps", "스튜디오 사용 흐름 5단계"))
    _heading(parts, 24, 34, _t(en, "How it works: five steps", "어떻게 쓰나: 5단계"),
             _t(en, "Steps 1–2 are the search engine; steps 3–4 are the scaffolding (the main contribution); step 5 is what the paper measures.",
                "1–2단계는 검색 엔진, 3–4단계는 생각을 돕는 장치(스캐폴딩·핵심 기여), 5단계는 논문이 측정하는 것입니다."))
    steps = [
        ("accent", _t(en, "Say and show", "말하고 보여주기"),
         [_t(en, "Write the feeling you want", "원하는 느낌을 문장으로"), _t(en, "and add a reference photo.", "쓰고 참고 사진을 올림")],
         _t(en, "“warm matte, no metal look”", "“따뜻한 무광, 금속 느낌 X”")),
        ("accent", _t(en, "AI finds options", "AI가 후보 찾기"),
         [_t(en, "Out of 182 real samples,", "실물 시편 182개 중"), _t(en, "the closest ones by meaning.", "의미가 가까운 것을 찾음")],
         _t(en, "12 candidates + sample IDs", "후보 12개 + 근거 시편 번호")),
        ("green", _t(en, "Compare, refine", "비교하며 다듬기"),
         [_t(en, "Pick one of two; the AI asks", "둘 중 하나 고르기, 애매한"), _t(en, "back when a word is vague.", "단어는 AI가 되물음")],
         _t(en, "“texture = glossy or rough?”", "“질감 = 유광? 거친 표면?”")),
        ("green", _t(en, "Keep it as criteria", "기준으로 남기기"),
         [_t(en, "Save a personal brief or", "개인 브리프나 팀 규칙"), _t(en, "team rules with exceptions.", "(반례 포함)으로 저장")],
         _t(en, "matte · wood tone · no metal", "무광 · 우드톤 · 금속 제외")),
        ("amber", _t(en, "Test on new ones", "새 시편으로 확인"),
         [_t(en, "Judge unseen samples the", "처음 보는 시편도 도구 없이"), _t(en, "same way, tool turned off?", "같은 기준으로 판단하는가")],
         _t(en, "hidden-score pair test", "점수 숨긴 시편 쌍 판정")),
    ]
    bw, gap, x0, y0, bh = 172.0, 24.0, 24.0, 100.0, 196.0
    for i, (tone, title, desc, ex) in enumerate(steps):
        bx = x0 + i * (bw + gap)
        _card(parts, bx, y0, bw, bh, tone=tone)
        _badge(parts, bx + 24, y0 + 26, str(i + 1), _tone_color(tone), r=13)
        text(parts, bx + 44, y0 + 31, title, "t-h", size=13.5)
        _lines(parts, bx + 14, y0 + 66, desc, cls="t-b", size=11.2, step=17)
        rect(parts, bx + 10, y0 + 120, bw - 20, 60, fill=K["white"], stroke=K["rule"], rx=6)
        text(parts, bx + 20, y0 + 140, _t(en, "Example", "예시"), "t-xs", weight=650)
        text(parts, bx + 20, y0 + 162, ex, "t-s", size=10.5, fill=K["ink"])
        if i < 4:
            arrow(parts, [(bx + bw + 3, y0 + bh / 2), (bx + bw + gap - 3, y0 + bh / 2)], sw=1.6)

    # brackets
    def bracket(xa: float, xb: float, y: float, label: str, color: str) -> None:
        parts.append(f'<path d="M {xa:.1f} {y - 8:.1f} L {xa:.1f} {y:.1f} L {xb:.1f} {y:.1f} L {xb:.1f} {y - 8:.1f}" fill="none" stroke="{color}" stroke-width="1.6"/>')
        text(parts, (xa + xb) / 2, y + 20, label, "t-h", anchor="middle", size=12, fill=color)

    yb = y0 + bh + 22
    bracket(x0, x0 + 2 * bw + gap, yb, _t(en, "Search engine (foundation)", "검색 엔진 (기반)"), K["accent"])
    bracket(x0 + 2 * (bw + gap), x0 + 4 * bw + 3 * gap, yb, _t(en, "Scaffolding (main contribution)", "스캐폴딩 (핵심 기여)"), K["green"])
    bracket(x0 + 4 * (bw + gap), x0 + 5 * bw + 4 * gap, yb, _t(en, "Transfer (what we measure)", "전이 (측정 대상)"), K["amber"])

    # loop arrow 5 -> 3
    lx5 = x0 + 4 * (bw + gap) + bw / 2
    lx3 = x0 + 2 * (bw + gap) + bw / 2
    arrow(parts, [(lx5, y0 - 4), (lx5, 86), (lx3, 86), (lx3, y0 - 4)], color="muted", dash="4 3")
    text(parts, (lx3 + lx5) / 2, 81, _t(en, "if the criteria fail, refine again", "기준이 안 맞으면 다시 다듬기"), "t-xs", anchor="middle")
    return close(parts)


# ---------------------------------------------------------------------------
# 3. Two tracks
# ---------------------------------------------------------------------------


def render_tracks_svg(*, lang: str = "ko") -> str:
    en = lang == "en"
    W, H = 1000, 600
    parts = open_svg(W, H, _t(en, "Track A for one person, Track B for a team", "Track A는 개인, Track B는 팀"))
    _heading(parts, 24, 34, _t(en, "Two tracks: one person, and a team", "두 가지 트랙: 혼자 쓸 때와 팀이 쓸 때"),
             _t(en, "Both share the same search engine; what differs is how the system helps people think.",
                "검색 엔진은 같고, 사람의 생각을 돕는 방식이 다릅니다."))

    def lane(y: float, tone: str, n_people: int, title: str, sub: str, steps: Sequence[tuple[str, str]]) -> None:
        col = _tone_color(tone)
        _card(parts, 24, y, 952, 150, tone=tone)
        for k in range(n_people):
            _person(parts, 58 + k * 18 - (n_people - 1) * 9, y + 50, col, s=0.95)
        text(parts, 58, y + 100, title, "t-h", anchor="middle", size=13, fill=col)
        text(parts, 58, y + 117, sub, "t-xs", anchor="middle")
        bw, gap, bx0 = 156.0, 18.0, 114.0
        for i, (t1, t2) in enumerate(steps):
            bx = bx0 + i * (bw + gap)
            rect(parts, bx, y + 30, bw, 92, fill=K["white"], stroke=K["box"], rx=8)
            _badge(parts, bx + 18, y + 50, str(i + 1), col, r=10)
            text(parts, bx + 34, y + 55, t1, "t-h", size=12)
            rows = t2.split("\n")
            _lines(parts, bx + 12, y + 80, rows, cls="t-s", size=10.5, step=15)
            if i < len(steps) - 1:
                arrow(parts, [(bx + bw + 2, y + 76), (bx + bw + gap - 2, y + 76)], sw=1.4)

    lane(70, "accent", 1, "Track A", _t(en, "one person", "개인"), [
        (_t(en, "Describe", "말로 설명"), _t(en, "sentence + photo\n“warm, not shiny”", "문장 + 참고 사진\n“따뜻하게, 번쩍이지 않게”")),
        (_t(en, "Pick first", "먼저 고르기"), _t(en, "choose between two\nAI guess stays hidden", "두 시편 중 하나 선택\nAI 추측은 가려 둠")),
        (_t(en, "Reveal", "추측 공개"), _t(en, "see the AI's guess\nand a counter-argument", "AI 추측과 반론을 봄\n승인 · 수정 · 거절")),
        (_t(en, "Filter", "1클릭 반영"), _t(en, "keep or drop a facet\nwith one click", "외관 · 소재 조건을\n한 번에 유지·제외")),
        (_t(en, "My brief", "나의 브리프"), _t(en, "criteria others can\nread and reuse", "다른 사람도 읽고\n재사용하는 기준 문서")),
    ])
    lane(250, "green", 3, "Track B", _t(en, "a team", "팀"), [
        (_t(en, "Pick alone", "각자 몰래"), _t(en, "each member picks\non their own device", "각자 자기 기기에서\n다른 사람 모르게 선택")),
        (_t(en, "Reveal", "동시 공개"), _t(en, "everyone's picks\nshown at once", "모두의 선택을\n한꺼번에 공개")),
        (_t(en, "Diagnose", "차이 진단"), _t(en, "2×2 below: where\ndo we really differ?", "아래 2×2 표로\n진짜 차이를 찾음")),
        (_t(en, "Agree rules", "규칙 합의"), _t(en, "rules + edge cases\n(“rule-breakers”)", "규칙 + 경계 반례\n(룰 브레이커)")),
        (_t(en, "Blind check", "독립 확인"), _t(en, "apply the rules to\nnew hidden samples", "처음 보는 시편에\n규칙을 적용해 봄")),
    ])
    # A <-> B link
    arrow(parts, [(900, 222), (900, 248)], color="muted", dash="3 3", both=True)
    text(parts, 890, 240, _t(en, "personal briefs feed team talks; team edge cases feed back", "개인 브리프 → 팀 회의, 팀 반례 → 개인 기준"), "t-xs", anchor="end")
    # pointer from Diagnose to the 2×2 panel
    dx = 114 + 2 * (156 + 18) + 78
    arrow(parts, [(dx, 374), (dx, 424)], color="accent", sw=1.4)

    # 2×2 panel
    py = 430
    _card(parts, 24, py, 952, 156, tone="soft")
    text(parts, 44, py + 26, _t(en, "The 2×2 diagnosis", "2×2 차이 진단이란?"), "t-h", size=13.5)
    _lines(parts, 44, py + 50, [
        _t(en, "Compare two members on two questions:", "두 사람을 두 가지 질문으로 비교합니다."),
        _t(en, "did they use the same words?", "① 같은 단어를 썼나?"),
        _t(en, "did they pick the same samples?", "② 같은 시편을 골랐나?"),
        _t(en, "The red cell is the one teams miss.", "빨간 칸이 회의에서 가장 놓치기 쉬운 경우입니다."),
    ], cls="t-s", size=11, step=17)
    gx, gy, cw, ch = 430.0, py + 34, 250.0, 54.0
    text(parts, gx + cw / 2, gy - 8, _t(en, "same samples", "같은 시편"), "t-s", anchor="middle", weight=650)
    text(parts, gx + cw * 1.5, gy - 8, _t(en, "different samples", "다른 시편"), "t-s", anchor="middle", weight=650)
    text(parts, gx - 10, gy + ch / 2 + 4, _t(en, "same words", "같은 단어"), "t-s", anchor="end", weight=650)
    text(parts, gx - 10, gy + ch * 1.5 + 4 + 6, _t(en, "different words", "다른 단어"), "t-s", anchor="end", weight=650)
    cells = [
        (0, 0, "green", _t(en, "Real agreement", "진짜 합의"), _t(en, "keep as a shared rule", "공동 규칙으로 유지")),
        (1, 0, "red", _t(en, "Hidden disagreement!", "숨은 불일치!"), _t(en, "same word, different meaning", "같은 말, 다른 뜻 → 먼저 짚기")),
        (0, 1, "amber", _t(en, "Different wording only", "표현만 다름"), _t(en, "build a shared vocabulary", "용어 사전으로 연결")),
        (1, 1, "plain", _t(en, "Open difference", "드러난 차이"), _t(en, "discuss directly", "바로 논의 가능")),
    ]
    for cx_i, cy_i, tone, t1, t2 in cells:
        x = gx + cx_i * cw
        y = gy + cy_i * (ch + 6)
        _card(parts, x + 3, y, cw - 6, ch, tone=tone, sw=1.6 if tone == "red" else 1.0)
        text(parts, x + 16, y + 22, t1, "t-h", size=12.5, fill=K["red"] if tone == "red" else K["ink"])
        text(parts, x + 16, y + 40, t2, "t-s", size=10.5)
    return close(parts)


# ---------------------------------------------------------------------------
# 4. Inside the engine
# ---------------------------------------------------------------------------


def _map_frame(parts: list[str], x: float, y: float, w: float, h: float) -> None:
    rect(parts, x, y, w, h, fill=K["white"], stroke=K["rule"], rx=6)
    for k in range(1, 4):
        line(parts, x + w * k / 4, y + 4, x + w * k / 4, y + h - 4, cls="grid")
        line(parts, x + 4, y + h * k / 4, x + w - 4, y + h * k / 4, cls="grid")


_DOTS = [(0.15, 0.2), (0.3, 0.7), (0.45, 0.35), (0.6, 0.8), (0.75, 0.25), (0.85, 0.6), (0.2, 0.5), (0.55, 0.15), (0.9, 0.85), (0.38, 0.88), (0.68, 0.5), (0.1, 0.85)]


def _star(parts: list[str], cx: float, cy: float, r: float, color: str) -> None:
    import math

    pts = []
    for k in range(10):
        rr = r if k % 2 == 0 else r * 0.45
        a = -math.pi / 2 + k * math.pi / 5
        pts.append(f"{cx + rr * math.cos(a):.1f},{cy + rr * math.sin(a):.1f}")
    parts.append(f'<polygon points="{" ".join(pts)}" fill="{color}"/>')


def render_engine_svg(*, lang: str = "ko") -> str:
    en = lang == "en"
    W, H = 1000, 400
    parts = open_svg(W, H, _t(en, "Inside the search engine: embeddings, fine-tuning, cited RAG", "검색 엔진 안쪽: 임베딩, 파인튜닝, 근거 달린 RAG"))
    _heading(parts, 24, 34, _t(en, "Inside the search engine, in pictures", "검색 엔진 안쪽을 그림으로"),
             _t(en, "Three ideas are enough: a meaning map, a small adjustment of that map, and explanations that must cite their sources.",
                "세 가지만 알면 됩니다: 의미 지도, 그 지도의 작은 보정, 그리고 근거를 반드시 다는 설명."))
    pw, gap, y0, ph = 304.0, 20.0, 76.0, 300.0
    titles = [
        ("accent", _t(en, "Embedding = a meaning map", "임베딩 = 의미 지도")),
        ("green", _t(en, "Fine-tuning = adjust the map", "파인튜닝 = 지도 보정")),
        ("amber", _t(en, "RAG = explain with sources", "RAG = 근거 달린 설명")),
    ]
    for i, (tone, title) in enumerate(titles):
        x = 24 + i * (pw + gap)
        _card(parts, x, y0, pw, ph, tone="soft")
        _badge(parts, x + 22, y0 + 24, chr(ord("a") + i), _tone_color(tone))
        text(parts, x + 42, y0 + 29, title, "t-h", size=13.5)

    # (a) text + photo -> same map
    x = 24
    rect(parts, x + 16, y0 + 54, 110, 46, fill=K["white"], stroke=K["box"], rx=6)
    text(parts, x + 26, y0 + 73, _t(en, "Text", "글"), "t-xs", weight=650)
    text(parts, x + 26, y0 + 90, _t(en, "“warm matte wood”", "“따뜻한 무광 우드”"), "t-s", size=10.5, fill=K["ink"])
    rect(parts, x + 16, y0 + 112, 110, 46, fill=K["white"], stroke=K["box"], rx=6)
    text(parts, x + 26, y0 + 131, _t(en, "Photo", "사진"), "t-xs", weight=650)
    _swatch(parts, x + 100, y0 + 135, 14, "#c49a72", "rough")
    mx, my, mw, mh = x + 160, y0 + 54, 128, 104
    _map_frame(parts, mx, my, mw, mh)
    for fx, fy in _DOTS:
        parts.append(f'<circle cx="{mx + fx * mw:.1f}" cy="{my + fy * mh:.1f}" r="3.2" fill="{K["base2"]}"/>')
    qx, qy = mx + 0.36 * mw, my + 0.55 * mh
    _star(parts, qx, qy, 7, K["accent"])
    parts.append(f'<circle cx="{qx + 13:.1f}" cy="{qy - 6:.1f}" r="5" fill="#c49a72" stroke="{K["ink2"]}" stroke-width="1"/>')
    parts.append(f'<circle cx="{qx + 6:.1f}" cy="{qy - 3:.1f}" r="19" fill="none" stroke="{K["accent"]}" stroke-width="1.4" stroke-dasharray="3 2"/>')
    arrow(parts, [(x + 128, y0 + 77), (qx - 10, qy - 2)], color="accent")
    arrow(parts, [(x + 128, y0 + 135), (qx + 8, qy + 2)], color="accent")
    _lines(parts, x + 16, y0 + 190, [
        _t(en, "Text and photos become points", "글과 사진을 같은 지도 위의"),
        _t(en, "on the same map.", "점(좌표)으로 바꿉니다."),
        _t(en, "Closer points = closer meaning.", "가까울수록 의미가 비슷합니다."),
        _t(en, "Search = find the nearest photos.", "검색 = 가장 가까운 사진 찾기."),
    ], cls="t-b", size=11.2, step=18)
    text(parts, x + 16, y0 + 282, _t(en, "Model: EmbeddingGemma 2 (Google, open)", "모델: EmbeddingGemma 2 (Google 공개 모델)"), "t-xs")

    # (b) before / after
    x = 24 + pw + gap
    for k, (lbl, far) in enumerate(((_t(en, "before", "보정 전"), True), (_t(en, "after", "보정 후"), False))):
        bx = x + 16 + k * 142
        _map_frame(parts, bx, y0 + 64, 128, 94)
        text(parts, bx + 64, y0 + 56, lbl, "t-s", anchor="middle", weight=650)
        for fx, fy in _DOTS[:8]:
            parts.append(f'<circle cx="{bx + fx * 128:.1f}" cy="{y0 + 64 + fy * 94:.1f}" r="2.8" fill="{K["base2"]}"/>')
        sx, sy = bx + 30, y0 + 64 + 60
        tx, ty = (bx + 104, y0 + 64 + 26) if far else (bx + 44, y0 + 64 + 52)
        _star(parts, sx, sy, 7, K["accent"])
        parts.append(f'<circle cx="{tx:.1f}" cy="{ty:.1f}" r="5.5" fill="#c49a72" stroke="{K["ink2"]}" stroke-width="1"/>')
        line(parts, sx, sy, tx, ty, stroke=K["red"] if far else K["green"], sw=1.6, dash="3 2")
    arrow(parts, [(x + 146, y0 + 111), (x + 156, y0 + 111)], sw=1.4)
    _lines(parts, x + 16, y0 + 190, [
        _t(en, "A sentence and its correct photo", "문장과 정답 사진이 멀리 있으면"),
        _t(en, "that sit far apart get pulled closer.", "가까워지도록 조금만 학습합니다."),
        _t(en, "Only 0.06% of the model is trained", "모델의 0.06%만 추가 학습(LoRA)."),
        _t(en, "(LoRA); tested on 36 unseen samples.", "학습에 안 쓴 36개 시편으로 평가."),
    ], cls="t-b", size=11.2, step=18)
    text(parts, x + 16, y0 + 282, _t(en, "★ = your sentence   ● = the correct photo", "★ = 내 문장   ● = 정답 사진"), "t-xs")

    # (c) cited RAG
    x = 24 + 2 * (pw + gap)
    rect(parts, x + 16, y0 + 54, pw - 32, 44, fill=K["white"], stroke=K["box"], rx=6)
    text(parts, x + 28, y0 + 72, _t(en, "Retrieved samples", "검색된 시편"), "t-xs", weight=650)
    for k, (c, fin) in enumerate(((_MAT[3][0], "rough"), (_MAT[0][0], "matte"), (_MAT[12][0], "matte"))):
        _swatch(parts, x + 40 + k * 70, y0 + 86, 7, c, fin)
        text(parts, x + 52 + k * 70, y0 + 90, f"#{(12, 47, 103)[k]}", "t-s", fill=K["ink"])
    arrow(parts, [(x + pw / 2, y0 + 100), (x + pw / 2, y0 + 114)], sw=1.4)
    rect(parts, x + 16, y0 + 116, pw - 32, 58, fill=K["white"], stroke=K["amber"], rx=6, sw=1.4)
    _lines(parts, x + 28, y0 + 138, [
        _t(en, "“#12 and #47 are matte wood tones;", "“#12·#47은 무광 우드톤이고,"),
        _t(en, "#103 adds a soft-touch coating.”", "#103은 소프트 코팅이 더해짐.”"),
    ], cls="t-s", size=10.5, step=16, fill=K["ink"])
    _lines(parts, x + 16, y0 + 206, [
        _t(en, "The explanation may only cite", "설명은 실제로 검색된 시편 번호만"),
        _t(en, "samples that were actually found.", "인용할 수 있습니다."),
        _t(en, "No source → it cannot say it.", "근거가 없으면 말할 수 없습니다."),
    ], cls="t-b", size=11.2, step=18)
    text(parts, x + 16, y0 + 282, _t(en, "Sample IDs and wording are illustrative.", "시편 번호와 문장은 예시입니다."), "t-xs")
    return close(parts)


# ---------------------------------------------------------------------------
# 5. What has been verified
# ---------------------------------------------------------------------------

# Scope 7-b model comparison (2025 catalog, group 5-fold x 3 seeds, fold pool, full query). Source of truth:
# Obsidian "CMF - Verified Results Ledger" §4; raw JSON in CMF-private/results/261215-model-zoo-kfold/.
MODEL_ZOO_R1 = [
    # (name, sub, frozen R@1 %, LoRA R@1 % (fold x seed mean), Holm-adjusted hierarchical-bootstrap p, reads full text)
    ("EmbeddingGemma 2", "Google · text 270M + vision 170M", 68.1, 83.2, "<.001", True),
    ("Korean CLIP", "clip-vit-large-patch14-ko", 40.7, 57.7, "<.001", False),
    ("SigLIP 2 so400m", "Google · 400M vision", 26.4, 38.3, "<.001", False),
    ("SigLIP 2 base", "Google · base", 15.9, 20.2, ".016", False),
]


def render_results_svg(*, lang: str = "ko") -> str:
    en = lang == "en"
    W, H = 1000, 420
    parts = open_svg(W, H, _t(en, "What has been verified so far", "지금까지 확인된 것"))
    _heading(parts, 24, 34, _t(en, "What we know so far (offline, no people yet)", "지금까지 확인된 것 (오프라인 · 아직 사람 실험 전)"),
             _t(en, "5-fold test (36–38 unseen samples each time): how often is the correct photo ranked first from its description?",
                "5번 나눠 시험(매번 처음 보는 시편 36–38개): 설명 문장만으로 정답 사진을 1등으로 찾은 비율"))
    # chart
    cx0, cw, cy0 = 210.0, 420.0, 96.0
    rh = 62.0
    _card(parts, 24, 74, 640, 336 - 30, tone="plain")
    for k in (0, 25, 50, 75, 100):
        gx = cx0 + cw * k / 100
        line(parts, gx, cy0 - 6, gx, cy0 + 4 * rh - 14, cls="grid")
        text(parts, gx, cy0 + 4 * rh + 2, f"{k}%", "t-tick", anchor="middle")
    for i, (name, sub, fz, lo, p, full) in enumerate(MODEL_ZOO_R1):
        y = cy0 + 14 + i * rh
        text(parts, 40, y, name, "t-h", size=12.5, fill=K["accent"] if i == 0 else K["ink"])
        text(parts, 40, y + 16, sub, "t-xs")
        tag = _t(en, "reads the whole text", "문장 전체를 읽음") if full else _t(en, "cut after 64–77 tokens", "앞부분만 읽음(64–77토큰)")
        text(parts, 40, y + 31, tag, "t-xs", fill=K["green"] if full else K["red"], weight=650)
        xf, xl = cx0 + cw * fz / 100, cx0 + cw * lo / 100
        good = lo > fz
        col = K["accent"] if good else K["faint"]
        line(parts, xf, y + 4, xl, y + 4, stroke=col, sw=4)
        parts.append(f'<circle cx="{xf:.1f}" cy="{y + 4:.1f}" r="6.5" fill="{K["white"]}" stroke="{K["base2"]}" stroke-width="2.2"/>')
        parts.append(f'<circle cx="{xl:.1f}" cy="{y + 4:.1f}" r="7" fill="{col}"/>')
        d = lo - fz
        lab = f"{fz:.1f} → {lo:.1f}%"
        right = max(xf, xl) + 14
        anchor = "start"
        if right + 110 > 650:
            right, anchor = min(xf, xl) - 14, "end"
        text(parts, right, y + 1, lab, "t-v", size=11, anchor=anchor)
        text(parts, right, y + 16, (f"+{d:.1f}%p" if d >= 0 else f"−{abs(d):.1f}%p") + (f"  (p{p})" if p.startswith("<") else f"  (p={p})"), "t-s", size=10, anchor=anchor, fill=K["green"] if good and p != ".05" else K["muted"])
    ly = 366
    parts.append(f'<circle cx="46" cy="{ly - 4}" r="5.5" fill="{K["white"]}" stroke="{K["base2"]}" stroke-width="2"/>')
    text(parts, 58, ly, _t(en, "as downloaded", "원래 모델"), "t-s", fill=K["ink2"])
    parts.append(f'<circle cx="160" cy="{ly - 4}" r="6" fill="{K["accent"]}"/>')
    text(parts, 172, ly, _t(en, "after fine-tuning (5 folds × 3 runs)", "파인튜닝 후 (5묶음 × 3회 평균)"), "t-s", fill=K["ink2"])
    text(parts, 652, ly, _t(en, "2025 catalog · 182 samples, 5-fold", "2025 카탈로그 · 182개, 5-fold"), "t-xs", anchor="end")

    # take-aways
    msgs = [
        ("accent", _t(en, "The engine is already strong", "검색 엔진은 이미 충분히 강함"),
         [_t(en, "~8 in 10 correct at rank 1 after tuning.", "튜닝 후 10번 중 약 8번 1등에 정답."), _t(en, "So the paper's value is the scaffolding.", "논문의 가치는 '생각 돕기'에 있음.")]),
        ("green", _t(en, "Reading the full text matters", "긴 설명을 끝까지 읽는 게 중요"),
         [_t(en, "Other models cut long Korean texts;", "다른 모델은 긴 한국어 설명을"), _t(en, "tuning cannot fix what they never read.", "잘라 읽어 튜닝 효과가 작음.")]),
        ("amber", _t(en, "Weak spot: photo + edit request", "약한 곳: 사진 + 수정 요청"),
         [_t(en, "“Like this, but more matte” is still", "“이 사진에서 더 무광으로”는"), _t(en, "hard (MRR .04 before training).", "아직 어려움 (학습 전 MRR .04).")]),
    ]
    for i, (tone, title, rows) in enumerate(msgs):
        y0 = 74 + i * 114
        _card(parts, 684, y0, 292, 102, tone=tone)
        _badge(parts, 706, y0 + 24, str(i + 1), _tone_color(tone))
        text(parts, 726, y0 + 29, title, "t-h", size=12.5)
        _lines(parts, 700, y0 + 58, rows, cls="t-s", size=10.8, step=17, fill=K["ink2"])
    return close(parts)


# ---------------------------------------------------------------------------
# 6. Roadmap
# ---------------------------------------------------------------------------


def render_roadmap_svg(*, lang: str = "ko") -> str:
    en = lang == "en"
    W, H = 1000, 470
    parts = open_svg(W, H, _t(en, "Roadmap: done, next without people, needs people", "로드맵: 완료 · 사람 없이 다음 · 사람이 필요"))
    _heading(parts, 24, 34, _t(en, "Where we are and what comes next", "지금 어디까지 왔고, 다음은 무엇인가"),
             _t(en, "Offline steps sharpen the design rationale; only human studies can confirm the main claim.",
                "오프라인 작업은 '왜 이렇게 설계했나'를 채우고, 핵심 주장은 사람 실험으로만 확인됩니다."))
    cols = [
        ("green", "✓", _t(en, "Done", "완료"), [
            (_t(en, "182 real samples cleaned", "실물 시편 182개 정리"), _t(en, "duplicates merged, photos checked", "중복 통합 · 사진 검증")),
            (_t(en, "Search engine + fine-tuning", "검색 엔진 + 파인튜닝"), _t(en, "text ↔ photo, unseen samples", "글 ↔ 사진, 미지 시편 평가")),
            (_t(en, "Model comparison", "비슷한 크기 모델 비교"), _t(en, "4 models, before vs after", "4종, 튜닝 전후")),
            (_t(en, "Track A · Track B studios", "Track A · B 스튜디오"), _t(en, "local web app, logs outside repo", "로컬 웹앱, 기록은 저장소 밖")),
            (_t(en, "Vague-word questions", "모호한 단어 되묻기"), _t(en, "e.g. “texture” → 4 options", "예: ‘질감’ → 보기 4개")),
            (_t(en, "Same word, other samples", "같은 단어, 다른 시편 탐지"), _t(en, "flags hidden team splits", "팀의 숨은 불일치 표시")),
        ]),
        ("accent", "→", _t(en, "Next · no people needed", "다음 · 사람 없이 가능"), [
            (_t(en, "Repeat with 5 splits", "5번 나눠 다시 검증"), _t(en, "rule out a lucky test set", "운 좋은 결과인지 확인")),
            (_t(en, "Simulated users", "가상 사용자 실험"), _t(en, "remove one feature at a time", "기능을 하나씩 빼며 효과 측정")),
            (_t(en, "When to ask back", "언제 되물어야 하나"), _t(en, "predict likely mistakes", "틀릴 순간을 미리 예측")),
            (_t(en, "Fact-check explanations", "설명 문장 사실 점검"), _t(en, "cited vs invented content", "인용 정확도 · 지어낸 내용")),
            (_t(en, "Simulated teams", "가상 팀 시뮬레이션"), _t(en, "plant disagreements, detect them", "심어 둔 이견을 찾는지")),
            (_t(en, "Photo condition tests", "사진 조건 변화 테스트"), _t(en, "light, angle, cropping", "조명 · 각도 · 잘림")),
        ]),
        ("amber", "●", _t(en, "Needs people", "사람이 필요"), [
            (_t(en, "Pilot: 3–5 individuals", "파일럿: 개인 3–5명"), _t(en, "Track A, locked conditions", "Track A, 조건 잠금 모드")),
            (_t(en, "Pilot: 2–3 teams", "파일럿: 2–3팀"), _t(en, "Track B, blind review", "Track B, 독립 심사")),
            (_t(en, "Real designer queries", "실제 디자이너 검색어"), _t(en, "written from photos", "사진을 보고 쓴 문장 수집")),
            (_t(en, "Blind error coding", "오류 블라인드 코딩"), _t(en, "why did search fail?", "검색이 왜 틀렸나 분류")),
        ]),
    ]
    cw, gap = 304.0, 20.0
    for i, (tone, mark, title, items) in enumerate(cols):
        x = 24 + i * (cw + gap)
        col = _tone_color(tone)
        _card(parts, x, 76, cw, 376, tone=tone)
        _badge(parts, x + 24, 102, mark, col, r=12)
        text(parts, x + 46, 107, title, "t-h", size=14, fill=col)
        for k, (t1, t2) in enumerate(items):
            y = 140 + k * 51
            rect(parts, x + 12, y - 4, cw - 24, 44, fill=K["white"], stroke=K["rule"], rx=6)
            text(parts, x + 24, y + 14, t1, "t-h", size=12)
            text(parts, x + 24, y + 31, t2, "t-s", size=10.5)
        if i < 2:
            arrow(parts, [(x + cw + 3, 102), (x + cw + gap - 3, 102)], sw=1.6)
    return close(parts)


# ---------------------------------------------------------------------------
# Bundle + CLI
# ---------------------------------------------------------------------------

EXPLAINERS: dict[str, Callable[..., str]] = {
    "explain-01-problem": render_problem_svg,
    "explain-02-how": render_how_svg,
    "explain-03-tracks": render_tracks_svg,
    "explain-04-engine": render_engine_svg,
    "explain-05-results": render_results_svg,
    "explain-06-roadmap": render_roadmap_svg,
}


def render_explainers_bundle(*, lang: str = "ko") -> dict[str, str]:
    if lang not in ("ko", "en"):
        raise ValueError(f"lang must be 'ko' or 'en', got {lang!r}")
    return {stem: fn(lang=lang) for stem, fn in EXPLAINERS.items()}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--svg-dir", type=Path, required=True, help="Output directory (e.g. docs/assets/explain)")
    parser.add_argument("--lang", choices=("ko", "en", "both"), default="both")
    args = parser.parse_args(argv)
    out = args.svg_dir.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    langs = ("ko", "en") if args.lang == "both" else (args.lang,)
    n = 0
    for lg in langs:
        for stem, svg in render_explainers_bundle(lang=lg).items():
            (out / (f"{stem}.svg" if lg == "ko" else f"{stem}-en.svg")).write_text(svg, encoding="utf-8")
            n += 1
    print(f"Wrote {n} explainer SVGs to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
