"""NLP group alignment primitives: claim parsing, pragmatic bridges, rule audits, and corpus ambiguity."""

import argparse
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
from typing import Any
import unicodedata

from cmf.evidence import EvidenceCard
from cmf.generation import _words
from cmf.ingest import load_response_sets, load_responses
from cmf.retrieval import parse_negated_clauses
from cmf.splits import DEFAULT_RESPONSES


_CLAUSE_SEPARATORS_RE = re.compile(r"[,.;/\n]+")
_CONJUNCTION_MARK_RE = re.compile(
    r"\s+(?=(?:반면에|반면|대신에|대신|그러나|하지만|그렇지만)\b)|"
    r"((?:좋고|선호하고|원하고|허용하고|피하고|피하며|싫고|싫어하고|아닌데|않고|않으며|않은데|말고|빼고|제외하고))\s+"
)

_SCOPE_LEXICON: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("손잡이", ("손잡이", "그립", "핸들", "버튼", "노브", "다이얼", "스위치")),
    ("넓은 전면", ("넓은 전면", "넓은 면", "전면부", "전면", "바디", "본체", "몸체", "하우징", "커버")),
    ("외관", ("외관", "외부", "겉면", "테두리", "프레임", "베젤", "캡", "뚜껑")),
    ("내부", ("내부", "안쪽", "속면", "라이너")),
)

_ASPECT_LEXICON: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("무광", ("무광", "매트", "무광택", "matte")),
    ("유광/광택", ("고광택", "유광", "광택", "반사", "번쩍", "번들", "글로시", "glossy")),
    ("금속", ("스테인리스", "알루미늄", "브러시드", "메탈릭", "금속", "메탈", "스틸", "크롬")),
    ("직물/패브릭", ("패브릭", "직물", "텍스타일", "직조", "니트")),
    ("가죽", ("가죽", "레더", "leather", "스웨이드")),
    ("나무/우드", ("우드결", "원목", "목재", "나무", "우드")),
    ("플라스틱/수지", ("플라스틱", "실리콘", "우레탄", "아크릴", "사출", "러버", "고무")),
    ("돌/세라믹/유리", ("세라믹", "도자기", "석재", "스톤", "유리", "글래스")),
    ("차가운 인상", ("차갑", "차가", "냉감", "차가움", "병원", "의료", "실험실")),
    ("따뜻한 인상", ("따뜻", "따스", "온기", "포근", "아늑")),
    ("촉감/거칠기", ("촉감", "질감", "거칠", "거친", "매끄", "부드러", "보송", "까슬", "미끈")),
    ("지문·오염", ("지문", "얼룩", "오염", "스크래치", "흠집")),
    ("색감/톤", ("차분", "정적", "어두", "어둡", "밝", "네온", "원색", "채도", "무채", "고급", "세련")),
)

_POSITIVE_PREDICATES = (
    "좋",
    "선호",
    "허용",
    "유지",
    "원하",
    "원해",
    "추천",
    "괜찮",
    "어울",
    "고르",
)


def _clause_is_pure_avoid(clause_norm: str, pos_norm: str, parsed_clauses: Sequence[str]) -> bool:
    has_avoid_marker = bool(parsed_clauses) or any(m in clause_norm for m in _AVOID_MARKERS)
    if not has_avoid_marker:
        return False
    if not pos_norm:
        return True
    # Single-predicate clause (e.g. "차가운 금속을 피하고 싶어요"): modifier "차가운" shares the avoid verb
    return not any(pred in pos_norm for pred in _POSITIVE_PREDICATES)
_AVOID_MARKERS = (
    "싫",
    "피하",
    "피해",
    "제외",
    "금지",
    "불가",
    "안 ",
    "아닌",
    "말고",
    "없",
    "회피",
    "지 않",
    "하지 않",
    "지않",
)

_GENERIC_SCOPES = frozenset({"", "전체", "공통", "공통 적용", "적용 부위/맥락 지정 필요"})

_AUDIT_STOPWORDS = frozenset(
    {
        "것",
        "같다",
        "같은",
        "같음",
        "같고",
        "분위기",
        "인상",
        "감성",
        "준다",
        "주며",
        "주고",
        "주는",
        "줍니다",
        "전달",
        "형성",
        "형성한다",
        "형성하며",
        "이미지",
        "이미지를",
        "이미지가",
        "않은",
        "않고",
        "않다",
        "않는",
        "느낌",
        "느낌의",
        "느낌이",
        "느낌이다",
        "느껴지",
        "느껴진",
        "느껴진다",
        "느껴지는",
        "느껴짐",
        "느끼게",
        "느끼",
        "한다",
        "하게",
        "있는",
        "있다",
        "있음",
        "있고",
        "있을",
        "없는",
        "없다",
        "없음",
        "매우",
        "조금",
        "약간",
        "아주",
        "너무",
        "정말",
        "가장",
        "정도",
        "정도의",
        "부분",
        "제품",
        "소재",
        "표면",
        "재질",
        "디자인",
        "적용",
        "사용",
        "보임",
        "보여",
        "보인다",
        "보이는",
        "생각",
        "하며",
        "하고",
        "하는",
        "한",
        "된",
        "되는",
        "되어",
        "될",
        "듯한",
        "듯이",
        "처럼",
        "같이",
        "보다",
        "위해",
        "대한",
        "또는",
        "그리고",
        "하지만",
        "그러나",
        "때문에",
    }
)


def _norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _canonical_scope(clause_norm: str) -> str:
    for canonical, cues in _SCOPE_LEXICON:
        for cue in cues:
            if _norm(cue) in clause_norm:
                return canonical
    return "전체"


def _matching_aspects(text_norm: str) -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    seen_aspects: set[str] = set()
    for aspect, cues in _ASPECT_LEXICON:
        for cue in cues:
            cue_norm = _norm(cue)
            if cue_norm in text_norm:
                if aspect not in seen_aspects:
                    seen_aspects.add(aspect)
                    found.append((aspect, cue))
                break
    return found


def _split_clauses(text: str) -> list[str]:
    marked = _CONJUNCTION_MARK_RE.sub(
        lambda m: f"{m.group(1)}\n" if m.group(1) else "\n",
        text.strip(),
    )
    clauses: list[str] = []
    for seg in _CLAUSE_SEPARATORS_RE.split(marked):
        clean = seg.strip()
        if clean:
            clauses.append(clean)
    return clauses


def extract_cmf_claims(text: str) -> list[dict[str, str]]:
    """Extract structured `(scope, aspect, polarity, clause_text)` claims from Korean CMF text."""
    raw = text.strip()
    if not raw:
        return []

    claims: list[dict[str, str]] = []
    seen_keys: set[tuple[str, str, str]] = set()

    for clause in _split_clauses(raw):
        clause_norm = _norm(clause)
        scope = _canonical_scope(clause_norm)
        parsed = parse_negated_clauses(clause)
        avoid_norm = _norm(" ".join(parsed.avoid_terms) + " " + " ".join(parsed.clauses))
        pos_norm = _norm(parsed.positive_query) if parsed.positive_query else ""

        clause_is_pure_avoid = _clause_is_pure_avoid(clause_norm, pos_norm, parsed.clauses)

        added_from_clause = False
        if avoid_norm.strip():
            for aspect, cue in _matching_aspects(avoid_norm):
                key = (scope, aspect, "avoid")
                if key not in seen_keys:
                    seen_keys.add(key)
                    claims.append(
                        {
                            "scope": scope,
                            "aspect": aspect,
                            "polarity": "avoid",
                            "clause_text": clause,
                            "matched_cue": cue,
                        }
                    )
                    added_from_clause = True

        target_pos_norm = clause_norm if (not parsed.clauses and not clause_is_pure_avoid) else pos_norm
        if clause_is_pure_avoid:
            for aspect, cue in _matching_aspects(clause_norm):
                key = (scope, aspect, "avoid")
                if key not in seen_keys:
                    seen_keys.add(key)
                    claims.append(
                        {
                            "scope": scope,
                            "aspect": aspect,
                            "polarity": "avoid",
                            "clause_text": clause,
                            "matched_cue": cue,
                        }
                    )
                    added_from_clause = True
        elif target_pos_norm:
            for aspect, cue in _matching_aspects(target_pos_norm):
                if (scope, aspect, "avoid") in seen_keys:
                    continue
                key = (scope, aspect, "keep")
                if key not in seen_keys:
                    seen_keys.add(key)
                    claims.append(
                        {
                            "scope": scope,
                            "aspect": aspect,
                            "polarity": "keep",
                            "clause_text": clause,
                            "matched_cue": cue,
                        }
                    )
                    added_from_clause = True

        # Fallback: preserve negated keyword claims even if not in predefined aspect lexicon.
        if not added_from_clause and parsed.avoid_terms:
            cue = parsed.avoid_terms[0]
            key = (scope, cue, "avoid")
            if key not in seen_keys:
                seen_keys.add(key)
                claims.append(
                    {
                        "scope": scope,
                        "aspect": cue,
                        "polarity": "avoid",
                        "clause_text": clause,
                        "matched_cue": cue,
                    }
                )

    return claims


def detect_scope_aspect_conflicts(
    claims_a: Sequence[Mapping[str, str]],
    claims_b: Sequence[Mapping[str, str]],
) -> list[dict[str, Any]]:
    """Detect reversed polarity on `(scope, aspect)` and swapped part-scope disagreements."""
    conflicts: list[dict[str, Any]] = []
    seen_signatures: set[tuple[str, ...]] = set()

    # 1) Direct same-scope (or one generic scope) reversed polarity on the same aspect.
    for ca in claims_a:
        for cb in claims_b:
            if ca["aspect"] != cb["aspect"] or ca["polarity"] == cb["polarity"]:
                continue
            sa, sb = ca["scope"], cb["scope"]
            same_or_generic = sa == sb or sa in _GENERIC_SCOPES or sb in _GENERIC_SCOPES
            if not same_or_generic:
                continue
            scope_label = sa if sa == sb else (sa if sa not in _GENERIC_SCOPES else sb)
            sig = ("polarity", scope_label, ca["aspect"])
            if sig in seen_signatures:
                continue
            seen_signatures.add(sig)
            pol_a_ko = "선호/유지" if ca["polarity"] == "keep" else "회피"
            pol_b_ko = "선호/유지" if cb["polarity"] == "keep" else "회피"
            conflicts.append(
                {
                    "conflict_type": "reversed_polarity",
                    "scope": scope_label,
                    "aspect": ca["aspect"],
                    "member_a_polarity": ca["polarity"],
                    "member_b_polarity": cb["polarity"],
                    "summary": (
                        f"'{scope_label}' 부위의 '{ca['aspect']}'에 대해 "
                        f"A는 {pol_a_ko}, B는 {pol_b_ko}로 입장이 정반대입니다."
                    ),
                }
            )

    # 2) Swapped part scopes on the same aspect (high lexical overlap trap!).
    part_a_by_aspect: dict[str, list[Mapping[str, str]]] = defaultdict(list)
    part_b_by_aspect: dict[str, list[Mapping[str, str]]] = defaultdict(list)
    for ca in claims_a:
        if ca["scope"] not in _GENERIC_SCOPES:
            part_a_by_aspect[ca["aspect"]].append(ca)
    for cb in claims_b:
        if cb["scope"] not in _GENERIC_SCOPES:
            part_b_by_aspect[cb["aspect"]].append(cb)

    for aspect in sorted(set(part_a_by_aspect) & set(part_b_by_aspect)):
        keeps_a = {c["scope"] for c in part_a_by_aspect[aspect] if c["polarity"] == "keep"}
        avoids_a = {c["scope"] for c in part_a_by_aspect[aspect] if c["polarity"] == "avoid"}
        keeps_b = {c["scope"] for c in part_b_by_aspect[aspect] if c["polarity"] == "keep"}
        avoids_b = {c["scope"] for c in part_b_by_aspect[aspect] if c["polarity"] == "avoid"}

        # Detect A wanting keep(scope_x) & B wanting keep(scope_y) where roles swap or clash.
        if keeps_a and keeps_b and keeps_a != keeps_b and (avoids_a & keeps_b or avoids_b & keeps_a or len(keeps_a | keeps_b) >= 2):
            sig = ("swapped", aspect, ",".join(sorted(keeps_a)), ",".join(sorted(keeps_b)))
            if sig in seen_signatures:
                continue
            seen_signatures.add(sig)
            conflicts.append(
                {
                    "conflict_type": "swapped_scope",
                    "scope": f"{'/'.join(sorted(keeps_a))} vs {'/'.join(sorted(keeps_b))}",
                    "aspect": aspect,
                    "member_a_scopes": sorted(keeps_a),
                    "member_b_scopes": sorted(keeps_b),
                    "summary": (
                        f"'{aspect}' 자체는 공통 언급되었으나 적용 부위가 "
                        f"({', '.join(sorted(keeps_a))} ↔ {', '.join(sorted(keeps_b))})로 엇갈립니다."
                    ),
                }
            )

    return conflicts


_BRIDGE_FACETS: tuple[str, ...] = ("소재유형", "외관느낌", "표면처리", "색상유형", "카테고리")


def _member_facet_profile(
    picks: Sequence[str], cards: Mapping[str, EvidenceCard]
) -> dict[str, Counter[str]]:
    profile: dict[str, Counter[str]] = defaultdict(Counter)
    for sid in picks:
        card = cards.get(sid)
        if card is None:
            continue
        obs = card.observed_facets()
        for facet in _BRIDGE_FACETS:
            val = obs.get(facet, "").strip()
            if val:
                profile[facet][val] += 1
    return profile


def build_lexicon_referent_bridge(
    member_a: str,
    sub_a: Mapping[str, object],
    member_b: str,
    sub_b: Mapping[str, object],
    cards: Mapping[str, EvidenceCard],
) -> dict[str, Any]:
    """Build a pragmatic grounding translation between two members' words and chosen referents."""
    picks_a = [str(s) for s in sub_a.get("project_fit_picks", ())]  # type: ignore[attr-defined]
    picks_b = [str(s) for s in sub_b.get("project_fit_picks", ())]  # type: ignore[attr-defined]
    prof_a = _member_facet_profile(picks_a, cards)
    prof_b = _member_facet_profile(picks_b, cards)

    summary_a = {
        facet: counts.most_common(1)[0][0]
        for facet, counts in prof_a.items()
        if counts
    }
    summary_b = {
        facet: counts.most_common(1)[0][0]
        for facet, counts in prof_b.items()
        if counts
    }

    shared_ground: list[str] = []
    divergent_facets: list[dict[str, str]] = []
    for facet in _BRIDGE_FACETS:
        va = summary_a.get(facet)
        vb = summary_b.get(facet)
        if not va or not vb:
            continue
        if _norm(va) == _norm(vb):
            shared_ground.append(f"{facet}:{va}")
        else:
            divergent_facets.append({"facet": facet, "member_a": va, "member_b": vb})

    a_desc = "·".join(f"{k}={v}" for k, v in list(summary_a.items())[:3]) or "미관측"
    b_desc = "·".join(f"{k}={v}" for k, v in list(summary_b.items())[:3]) or "미관측"
    shared_txt = ", ".join(shared_ground[:3]) or "공통 지배 속성 없음"
    div_txt = (
        ", ".join(f"{d['facet']}({d['member_a']} vs {d['member_b']})" for d in divergent_facets[:3])
        or "주요 속성 방향 일치"
    )
    translation_note = (
        f"{member_a}의 선택 지시체[{a_desc}] ↔ {member_b}의 선택 지시체[{b_desc}] | "
        f"공통 물리 기반: {shared_txt} | 분기 속성: {div_txt}."
    )
    return {
        "member_a": member_a,
        "member_b": member_b,
        "member_a_profile": summary_a,
        "member_b_profile": summary_b,
        "shared_ground": shared_ground,
        "divergent_facets": divergent_facets,
        "translation_note": translation_note,
    }


def _claim_covered_by_rule(claim: Mapping[str, str], rule: Mapping[str, object]) -> bool:
    rule_text = _norm(
        " ".join(
            [
                str(rule.get("scope", "")),
                str(rule.get("statement", "")),
                " ".join(str(x) for x in rule.get("include_keywords", ())),  # type: ignore[attr-defined]
                " ".join(str(x) for x in rule.get("exclude_keywords", ())),  # type: ignore[attr-defined]
            ]
        )
    )
    cue = _norm(str(claim.get("matched_cue", "")))
    if cue and cue in rule_text:
        return True
    aspect = str(claim.get("aspect", ""))
    for lex_aspect, cues in _ASPECT_LEXICON:
        if lex_aspect == aspect:
            if any(_norm(c) in rule_text for c in cues):
                return True
    return False


def _cosine_sim(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right) or not left:
        return 0.0
    dot = 0.0
    l_sq = 0.0
    r_sq = 0.0
    for a, b in zip(left, right):
        fa = float(a)
        fb = float(b)
        dot += fa * fb
        l_sq += fa * fa
        r_sq += fb * fb
    if l_sq <= 0.0 or r_sq <= 0.0:
        return 0.0
    return dot / (math.sqrt(l_sq) * math.sqrt(r_sq))


def audit_rule_alignment(
    session: Mapping[str, object],
    cards: Mapping[str, EvidenceCard],
    *,
    text_encoder: Callable[[Sequence[str]], Sequence[Sequence[float]]] | None = None,
) -> dict[str, Any]:
    """Audit team rules for omitted member constraints, contradictions, and hidden edge breakers."""
    submissions: Mapping[str, Mapping[str, object]] = session.get("submissions", {})  # type: ignore[assignment]
    rules: Sequence[Mapping[str, object]] = session.get("rules", ())  # type: ignore[assignment]
    approved = [r for r in rules if r.get("status") == "team_approved"]
    active_rules = approved or [r for r in rules if r.get("status") != "superseded"]

    # 1) Unaddressed member avoid or part-scoped constraints (minority/pluralism preservation)
    member_claims: list[dict[str, str]] = []
    for mid in sorted(submissions):
        sub = submissions[mid]
        texts = [str(sub.get("brief_text", ""))]
        texts.extend(str(c) for c in sub.get("must_constraints", ()))  # type: ignore[attr-defined]
        texts.extend(str(r) for r in (sub.get("reasons", {}) or {}).values())  # type: ignore[union-attr]
        joined = " . ".join(t for t in texts if t.strip())
        for claim in extract_cmf_claims(joined):
            member_claims.append({**claim, "member_id": mid})

    unaddressed: list[dict[str, str]] = []
    seen_unaddressed: set[tuple[str, str, str]] = set()
    for claim in member_claims:
        if claim["polarity"] != "avoid" and claim["scope"] in _GENERIC_SCOPES:
            continue
        if any(_claim_covered_by_rule(claim, rule) for rule in approved):
            continue
        sig = (claim["member_id"], claim["scope"], claim["aspect"])
        if sig in seen_unaddressed:
            continue
        seen_unaddressed.add(sig)
        unaddressed.append(
            {
                "member_id": claim["member_id"],
                "scope": claim["scope"],
                "aspect": claim["aspect"],
                "polarity": claim["polarity"],
                "clause_text": claim["clause_text"],
                "warning": (
                    f"{claim['member_id']}의 [{claim['scope']} · {claim['aspect']}({claim['polarity']})] "
                    "조건이 승인된 팀 규칙에 아직 반영되지 않았습니다."
                ),
            }
        )

    # 2) Rule-vs-rule contradictions on overlapping scopes
    contradictions: list[dict[str, Any]] = []
    for i in range(len(active_rules)):
        for j in range(i + 1, len(active_rules)):
            r1, r2 = active_rules[i], active_rules[j]
            s1 = _norm(str(r1.get("scope", "")))
            s2 = _norm(str(r2.get("scope", "")))
            t1 = {w for w in _words(s1) if len(w) >= 2}
            t2 = {w for w in _words(s2) if len(w) >= 2}
            scope_overlap = (
                s1 in _GENERIC_SCOPES
                or s2 in _GENERIC_SCOPES
                or s1 == s2
                or bool(t1 & t2)
            )
            if not scope_overlap:
                continue
            inc1 = {_norm(str(k)) for k in r1.get("include_keywords", ()) if str(k).strip()}  # type: ignore[attr-defined]
            exc1 = {_norm(str(k)) for k in r1.get("exclude_keywords", ()) if str(k).strip()}  # type: ignore[attr-defined]
            inc2 = {_norm(str(k)) for k in r2.get("include_keywords", ()) if str(k).strip()}  # type: ignore[attr-defined]
            exc2 = {_norm(str(k)) for k in r2.get("exclude_keywords", ()) if str(k).strip()}  # type: ignore[attr-defined]

            conflicts_terms: list[str] = []
            for a, b in ((inc1, exc2), (inc2, exc1)):
                for ka in a:
                    for kb in b:
                        if ka == kb or (len(ka) >= 2 and ka in kb) or (len(kb) >= 2 and kb in ka):
                            conflicts_terms.append(f"{ka} vs !{kb}")
            if conflicts_terms:
                contradictions.append(
                    {
                        "rule_a": str(r1["rule_id"]),
                        "rule_b": str(r2["rule_id"]),
                        "conflict_terms": sorted(set(conflicts_terms)),
                        "message": (
                            f"{r1['rule_id']}와 {r2['rule_id']}가 겹치는 범위에서 "
                            f"포함·제외 키워드({', '.join(sorted(set(conflicts_terms)))})가 충돌합니다."
                        ),
                    }
                )

    # 3) Hidden semantic rule breakers: match approved rule positives while clashing with avoid claims
    avoid_claims = [c for c in member_claims if c["polarity"] == "avoid"]
    avoid_encoded: dict[str, Sequence[float]] = {}
    card_encoded: dict[str, Sequence[float]] = {}
    if text_encoder is not None and avoid_claims and approved and cards:
        avoid_texts = list(dict.fromkeys(c["clause_text"] for c in avoid_claims))
        sample_cards = [cards[sid] for sid in sorted(cards)[:60]]
        card_texts = [f"{c.affective_text} {c.metadata_text()}" for c in sample_cards]
        try:
            all_vecs = text_encoder(avoid_texts + card_texts)
            if len(all_vecs) == len(avoid_texts) + len(card_texts):
                avoid_encoded = dict(zip(avoid_texts, all_vecs[: len(avoid_texts)]))
                card_encoded = dict(zip((c.specimen_id for c in sample_cards), all_vecs[len(avoid_texts) :]))
        except Exception:
            avoid_encoded = {}
            card_encoded = {}

    semantic_breakers: list[dict[str, Any]] = []
    if approved and avoid_claims:
        for sid in sorted(cards):
            card = cards[sid]
            haystack = _norm(f"{card.affective_text} {card.metadata_text()}")
            matched_rids = [
                str(r["rule_id"])
                for r in approved
                if sid in set(r.get("positive_ids", ()))  # type: ignore[arg-type]
                or any(_norm(str(k)) in haystack for k in r.get("include_keywords", ()))  # type: ignore[attr-defined]
            ]
            if not matched_rids:
                continue
            for claim in avoid_claims:
                cue = _norm(claim.get("matched_cue", ""))
                lexical_hit = bool(cue and cue in haystack)
                sem_score = (
                    _cosine_sim(card_encoded[sid], avoid_encoded[claim["clause_text"]])
                    if sid in card_encoded and claim["clause_text"] in avoid_encoded
                    else None
                )
                if lexical_hit or (sem_score is not None and sem_score >= 0.58):
                    semantic_breakers.append(
                        {
                            "specimen_id": sid,
                            "matched_rule_ids": matched_rids,
                            "conflicting_member_id": claim["member_id"],
                            "conflicting_aspect": claim["aspect"],
                            "semantic_similarity": round(sem_score, 4) if sem_score is not None else None,
                            "reason": (
                                f"규칙({', '.join(matched_rids)})에 부합하나 {claim['member_id']}의 "
                                f"회피 조건('{claim['aspect']}')과 충돌할 수 있는 경계 시편입니다."
                            ),
                        }
                    )
                    break
            if len(semantic_breakers) >= 3:
                break

    return {
        "approved_rule_count": len(approved),
        "unaddressed_member_claims": unaddressed,
        "rule_contradictions": contradictions,
        "semantic_rule_breakers": semantic_breakers,
    }


def _jaccard_tokens(left: str, right: str) -> float:
    a = {w for w in _words(left) if w}
    b = {w for w in _words(right) if w}
    if not a and not b:
        return 0.0
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def compute_alignment_trajectory(
    session: Mapping[str, object],
    *,
    transfer_agreement_rate: float | None = None,
) -> dict[str, Any]:
    """Track surface lexical convergence separately from pragmatic rule specificity & transfer."""
    submissions: Mapping[str, Mapping[str, object]] = session.get("submissions", {})  # type: ignore[assignment]
    briefs = [
        str(sub.get("brief_text", "")).strip()
        for sub in submissions.values()
        if str(sub.get("brief_text", "")).strip()
    ]
    pair_overlaps: list[float] = []
    for i in range(len(briefs)):
        for j in range(i + 1, len(briefs)):
            pair_overlaps.append(_jaccard_tokens(briefs[i], briefs[j]))
    surface_overlap = (sum(pair_overlaps) / len(pair_overlaps)) if pair_overlaps else None

    rules: Sequence[Mapping[str, object]] = session.get("rules", ())  # type: ignore[assignment]
    approved = [r for r in rules if r.get("status") == "team_approved"]
    if approved:
        scoped_ratio = sum(
            1 for r in approved if _norm(str(r.get("scope", ""))) not in _GENERIC_SCOPES
        ) / len(approved)
        bounded_ratio = sum(
            1
            for r in approved
            if r.get("exclude_keywords") or r.get("counterexample_ids")
        ) / len(approved)
    else:
        scoped_ratio = 0.0
        bounded_ratio = 0.0

    diags: Sequence[Mapping[str, object]] = session.get("diagnosis_items", ())  # type: ignore[assignment]
    confirmed_diag_ratio = (
        sum(1 for d in diags if d.get("approval_state") in ("user_approved", "user_edited")) / len(diags)
        if diags
        else 0.0
    )
    pragmatic_specificity = 0.4 * scoped_ratio + 0.4 * bounded_ratio + 0.2 * confirmed_diag_ratio

    summary = (
        f"표면 어휘 겹침 {surface_overlap:.2f}" if surface_overlap is not None else "표면 어휘 비교 전"
    ) + (
        f" · 규칙 구체성 {pragmatic_specificity:.2f}"
        f"(적용범위 {scoped_ratio:.0%}, 예외명시 {bounded_ratio:.0%})"
    )
    if transfer_agreement_rate is not None:
        summary += f" · 독립 심사 일치율 {transfer_agreement_rate:.0%}"

    return {
        "surface_lexical_overlap": round(surface_overlap, 4) if surface_overlap is not None else None,
        "approved_rule_count": len(approved),
        "scoped_rule_ratio": round(scoped_ratio, 4),
        "bounded_rule_ratio": round(bounded_ratio, 4),
        "diagnosis_confirmed_ratio": round(confirmed_diag_ratio, 4),
        "pragmatic_specificity": round(pragmatic_specificity, 4),
        "transfer_agreement_rate": (
            round(transfer_agreement_rate, 4) if transfer_agreement_rate is not None else None
        ),
        "trajectory_summary": summary,
    }


def _canonical_ko_term(word: str) -> str:
    clean = unicodedata.normalize("NFKC", word).casefold().strip()
    if len(clean) < 2 or clean in _AUDIT_STOPWORDS:
        return ""
    if clean.isdigit():
        return ""
    for suffix in (
        "스러운",
        "스럽고",
        "스러우며",
        "스러움",
        "적인",
        "적이고",
        "적으로",
        "에서는",
        "으로",
        "에서",
        "하다",
        "하며",
        "하고",
        "한다",
        "하는",
        "이나",
        "이지만",
        "처럼",
        "같이",
        "보다",
        "까지",
        "부터",
        "이라",
        "은",
        "는",
        "이",
        "가",
        "을",
        "를",
        "의",
        "도",
        "로",
    ):
        if len(clean) >= len(suffix) + 2 and clean.endswith(suffix):
            stripped = clean[: -len(suffix)]
            if len(stripped) >= 2:
                return stripped
    return clean


def run_ambiguity_audit(
    responses_path: Path = DEFAULT_RESPONSES,
    *,
    embedding_cache_path: Path | None = None,
    min_count: int = 20,
    top_k: int = 20,
) -> dict[str, Any]:
    """Quantify which Korean CMF terms scatter across incompatible specimens & embeddings."""
    resolved_resp = responses_path.expanduser()
    responses = load_responses(resolved_resp)
    specimen_sets = load_response_sets(resolved_resp)

    doc_vectors: dict[str, list[float]] = {}
    dim = 0
    model_id = ""
    if embedding_cache_path is not None:
        src = embedding_cache_path.expanduser()
        if not src.is_file():
            raise FileNotFoundError(f"Embedding cache not found: {src}")
        payload = json.loads(src.read_text(encoding="utf-8"))
        model_id = str(payload.get("model_id", ""))
        raw_vecs = payload.get("doc_vectors") or payload.get("vectors") or {}
        doc_vectors = {str(k): [float(x) for x in v] for k, v in raw_vecs.items()}
        if doc_vectors:
            dim = len(next(iter(doc_vectors.values())))

    term_specimens: dict[str, Counter[str]] = defaultdict(Counter)
    term_participants: dict[str, set[str]] = defaultdict(set)
    term_sets: dict[str, set[str]] = defaultdict(set)
    term_surface: dict[str, Counter[str]] = defaultdict(Counter)
    term_vec_sum: dict[str, list[float]] = {}
    term_vec_count: Counter[str] = Counter()

    for participant_id, specimen_id, text in responses:
        set_id = specimen_sets.get(specimen_id, "")
        tokens_in_doc: set[str] = set()
        for raw_tok in _words(text):
            if raw_tok in _AUDIT_STOPWORDS or len(raw_tok) < 2:
                continue
            canon = _canonical_ko_term(raw_tok)
            if not canon or canon in _AUDIT_STOPWORDS:
                continue
            term_surface[canon][raw_tok] += 1
            if canon in tokens_in_doc:
                continue
            tokens_in_doc.add(canon)
            term_specimens[canon][specimen_id] += 1
            term_participants[canon].add(participant_id)
            if set_id:
                term_sets[canon].add(set_id)

        if dim > 0 and text in doc_vectors:
            vec = doc_vectors[text]
            for canon in tokens_in_doc:
                acc = term_vec_sum.get(canon)
                if acc is None:
                    term_vec_sum[canon] = [float(x) for x in vec]
                else:
                    for idx, val in enumerate(vec):
                        acc[idx] += float(val)
                term_vec_count[canon] += 1

    total_specimens = max(1, len(specimen_sets))
    max_entropy = math.log(total_specimens) if total_specimens > 1 else 1.0

    rows: list[dict[str, Any]] = []
    for canon, spec_counts in term_specimens.items():
        occ = sum(spec_counts.values())
        if occ < min_count:
            continue
        entropy = 0.0
        for cnt in spec_counts.values():
            p = cnt / occ
            if p > 0.0:
                entropy -= p * math.log(p)
        entropy_norm = entropy / max_entropy if max_entropy > 0 else 0.0

        emb_dispersion: float | None = None
        vec_n = term_vec_count.get(canon, 0)
        if dim > 0 and vec_n >= 2 and canon in term_vec_sum:
            sq_sum = sum(val * val for val in term_vec_sum[canon])
            mean_pair_cos = (sq_sum - vec_n) / (vec_n * (vec_n - 1))
            mean_pair_cos = max(-1.0, min(1.0, mean_pair_cos))
            emb_dispersion = round(1.0 - mean_pair_cos, 4)

        ambiguity_index = round(
            0.55 * entropy_norm
            + 0.25 * (len(spec_counts) / total_specimens)
            + 0.20 * (emb_dispersion if emb_dispersion is not None else entropy_norm),
            4,
        )
        rows.append(
            {
                "term": canon,
                "top_surface_forms": [w for w, _ in term_surface[canon].most_common(3)],
                "occurrences": occ,
                "participant_count": len(term_participants[canon]),
                "distinct_specimens": len(spec_counts),
                "distinct_sets": len(term_sets[canon]),
                "specimen_entropy_norm": round(entropy_norm, 4),
                "embedding_dispersion": emb_dispersion,
                "ambiguity_index": ambiguity_index,
                "top_specimens": [
                    {"specimen_id": sid, "count": cnt}
                    for sid, cnt in spec_counts.most_common(3)
                ],
            }
        )

    most_ambiguous = sorted(
        rows,
        key=lambda r: (-r["ambiguity_index"], -r["distinct_specimens"], -r["occurrences"], r["term"]),
    )[:top_k]
    most_grounded = sorted(
        rows,
        key=lambda r: (r["ambiguity_index"], r["distinct_specimens"], -r["occurrences"], r["term"]),
    )[:top_k]

    return {
        "responses_total": len(responses),
        "specimens_total": total_specimens,
        "candidate_terms_count": len(rows),
        "min_count": min_count,
        "embedding_model_id": model_id or None,
        "most_ambiguous_terms": most_ambiguous,
        "most_grounded_terms": most_grounded,
    }


# Top cross-specimen ambiguity terms from the prior 4,032-response audit (term names only; stats stay in that scope).
PRIOR_AUDIT_AMBIGUOUS_TERMS = frozenset({"질감", "촉감", "부드러운", "고급", "차가운"})
# Facets whose atomic values are well populated in the 2025 catalog (표면처리/색상유형/소재유형 are too sparse or binary).
CLARIFY_FACETS = ("외관느낌", "소재1")
APPEARANCE_LABEL_KO = {
    "Glossy": "유광·광택",
    "Rough": "거친 표면",
    "Rubber-like": "고무 같은",
    "Colorful": "다채색",
    "Stone-like": "석재 같은",
    "Graphic": "그래픽·패턴",
    "Bio": "바이오 소재감",
    "Brushed": "브러시드·헤어라인",
    "Fabric-like": "패브릭 같은",
    "Wood-like": "우드 같은",
    "Composite": "복합 소재감",
    "Leather-like": "가죽 같은",
}
_QUERY_WORD_RE = re.compile(r"[가-힣A-Za-z]{2,}")
_CLARIFY_GENERIC_WORDS = frozenset({"컬러", "색상", "색감", "느낌", "소재", "표면", "제품", "디자인", "마감", "재질"})


def _facet_atoms(facet: str, raw: str) -> set[str]:
    """Split multi-valued facet strings into filterable atoms (substring-compatible with evaluate_constraints)."""
    raw = str(raw or "").strip()
    if not raw:
        return set()
    if facet == "소재1":
        top = re.sub(r"\(.*", "", raw.split(">", 1)[0]).strip()
        return {top} if top else set()
    return {re.sub(r"\(.*?\)", "", part).strip() for part in raw.split(",") if part.strip()}


def _match_stem(term: str) -> str:
    """Strip one adjectival ending so 부드러운 also matches 부드러움/부드럽고 in catalog prose."""
    if len(term) >= 3 and term[-1] in ("운", "한", "인", "은", "던"):
        return term[:-1]
    return term


def _norm_entropy(counts: Sequence[int]) -> float:
    total = sum(counts)
    if total <= 0 or len(counts) < 2:
        return 0.0
    ent = -sum((c / total) * math.log(c / total) for c in counts if c > 0)
    return ent / math.log(len(counts))


def detect_query_ambiguity(
    query: str,
    cards: Mapping[str, EvidenceCard],
    *,
    min_specimens: int = 8,
    min_entropy: float = 0.75,
    min_option_count: int = 3,
    skip_facets: Sequence[str] = (),
    max_terms: int = 2,
    max_options: int = 4,
) -> list[dict[str, Any]]:
    """Flag query words whose catalog usage spreads across many facet values, with 1-click clarifying options.

    Grounding is the active catalog itself: a word is ambiguous here when the specimens whose affective text
    uses it disagree on a physical facet (e.g. 질감 used for both 매트 and 펄 finishes). Options are the facet
    values those specimens actually carry, so every suggestion maps to an existing filter.
    """
    words: list[str] = []
    for raw in _QUERY_WORD_RE.findall(query or ""):
        canon = _canonical_ko_term(raw)
        if canon and canon not in words and canon not in _CLARIFY_GENERIC_WORDS:
            words.append(canon)
    if not words:
        return []

    skip = set(skip_facets)
    texts = {sid: unicodedata.normalize("NFKC", card.affective_text or "").casefold() for sid, card in cards.items()}
    nudges: list[dict[str, Any]] = []
    for term in words:
        stem = _match_stem(term)
        if len(stem) < 2:
            continue
        users = [sid for sid, txt in texts.items() if stem in txt]
        if len(users) < min_specimens:
            continue
        best: tuple[float, str, Counter[str]] | None = None
        for facet in CLARIFY_FACETS:
            if facet in skip:
                continue
            vals: Counter[str] = Counter()
            for sid in users:
                for atom in _facet_atoms(facet, cards[sid].observed_facets().get(facet, "")):
                    vals[atom] += 1
            vals = Counter({v: c for v, c in vals.items() if c >= min_option_count})
            if len(vals) < 3 or sum(vals.values()) < min_specimens:
                continue
            ent = _norm_entropy(list(vals.values()))
            if best is None or ent > best[0]:
                best = (ent, facet, vals)
        if best is None or best[0] < min_entropy:
            continue
        ent, facet, vals = best
        nudges.append(
            {
                "term": term,
                "specimens_using_term": len(users),
                "facet": facet,
                "facet_entropy_norm": round(ent, 4),
                "prior_audit_ambiguous": term in PRIOR_AUDIT_AMBIGUOUS_TERMS,
                "options": [
                    {"value": v, "label": APPEARANCE_LABEL_KO.get(v, v), "count": c} for v, c in vals.most_common(max_options)
                ],
                "prompt": (
                    f"‘{term}’은(는) 카탈로그 {len(users)}개 시편에서 서로 다른 "
                    f"{'외관' if facet == '외관느낌' else '소재'}에 함께 쓰였습니다. 어느 쪽을 뜻하나요?"
                ),
            }
        )
    nudges.sort(key=lambda n: (-int(n["prior_audit_ambiguous"]), -n["facet_entropy_norm"], n["term"]))
    return nudges[:max_terms]


def _text_terms(text: str) -> set[str]:
    return {c for c in (_canonical_ko_term(w) for w in _QUERY_WORD_RE.findall(text or "")) if c and c not in _CLARIFY_GENERIC_WORDS}


def find_shared_term_referent_splits(
    text_a: str,
    picks_a: Sequence[str],
    text_b: str,
    picks_b: Sequence[str],
    cards: Mapping[str, EvidenceCard],
    *,
    max_terms: int = 3,
) -> list[dict[str, Any]]:
    """Concrete 'same word, different specimen' evidence for Track B.

    For words both members used that are catalog-ambiguous (see ``detect_query_ambiguity``), compare the facet
    atoms of each member's picks on the facet that word is most spread over. A split is reported only when the
    two members' picks share no atom on that facet, i.e. the shared word is pointing at different physical looks.
    """
    shared = sorted(_text_terms(text_a) & _text_terms(text_b))
    if not shared or not picks_a or not picks_b:
        return []
    out: list[dict[str, Any]] = []
    for term in shared:
        nudges = detect_query_ambiguity(term, cards, max_terms=1)
        if not nudges:
            continue
        facet = str(nudges[0]["facet"])

        def _atoms(picks: Sequence[str]) -> Counter[str]:
            cnt: Counter[str] = Counter()
            for sid in picks:
                if sid in cards:
                    cnt.update(_facet_atoms(facet, cards[sid].observed_facets().get(facet, "")))
            return cnt

        atoms_a, atoms_b = _atoms(picks_a), _atoms(picks_b)
        if not atoms_a or not atoms_b or set(atoms_a) & set(atoms_b):
            continue
        out.append(
            {
                "term": term,
                "facet": facet,
                "member_a_values": [APPEARANCE_LABEL_KO.get(v, v) for v, _ in atoms_a.most_common(3)],
                "member_b_values": [APPEARANCE_LABEL_KO.get(v, v) for v, _ in atoms_b.most_common(3)],
                "catalog_specimens_using_term": nudges[0]["specimens_using_term"],
            }
        )
        if len(out) >= max_terms:
            break
    return out


def _save_outside_repo_json(path: Path, payload: Mapping[str, Any]) -> Path:
    expanded = path.expanduser()
    if expanded.is_symlink():
        raise ValueError("Output path cannot be a symbolic link.")
    dest = expanded.resolve()
    repository = Path(__file__).resolve().parents[1]
    if dest.is_relative_to(repository):
        raise ValueError("Output JSON must reside outside this repository.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    os.replace(tmp, dest)
    return dest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    audit_p = sub.add_parser("ambiguity-audit", help="Quantify CMF term dispersion across responses")
    audit_p.add_argument("--responses", type=Path, default=DEFAULT_RESPONSES)
    audit_p.add_argument("--embedding-cache", type=Path)
    audit_p.add_argument("--min-count", type=int, default=20)
    audit_p.add_argument("--top-k", type=int, default=20)
    audit_p.add_argument("--out", type=Path)

    args = parser.parse_args(argv)
    try:
        if args.command == "ambiguity-audit":
            report = run_ambiguity_audit(
                args.responses,
                embedding_cache_path=args.embedding_cache,
                min_count=args.min_count,
                top_k=args.top_k,
            )
            if args.out is not None:
                _save_outside_repo_json(args.out, report)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
