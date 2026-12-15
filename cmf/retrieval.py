"""Provenance-aware retrieval, negation parsing, RRF fusion, and diagnostic contrast."""

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import re
import unicodedata

from cmf.evidence import EvidenceCard
from cmf.generation import QueryExpansion, RetrievalIndex, _words, contrast_facets


RankerFn = Callable[[str], Sequence[tuple[str, float]]]

STRUCTURED_DIAGNOSTIC_FACETS: tuple[str, ...] = (
    "외관느낌",
    "표면처리",
    "소재유형",
    "색상유형",
    "카테고리",
    "제품유형별",
)

PROSE_FALLBACK_FACETS: tuple[str, ...] = (
    "제품 특징",
    "소재 기술",
)

DIAGNOSTIC_FACETS: tuple[str, ...] = STRUCTURED_DIAGNOSTIC_FACETS + PROSE_FALLBACK_FACETS

_CLAUSE_SPLIT_RE = re.compile(r"[,.;/\n]+")
_NEGATION_ENDINGS = r"(?:않으면서|않은데|않도록|않으며|않게|않은|않는|않고|않아)"
_NEGATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?:(?P<context>[^\s,.;/\n]+(?:\s+[^\s,.;/\n]+){0,2})\s*(?:처럼|같이|같은)\s+)?"
        rf"(?P<stem>[^\s,.;/\n]+?)(?:지(?:는)?\s*{_NEGATION_ENDINGS}|하지(?:는)?\s*{_NEGATION_ENDINGS})(?=\s|$)"
    ),
    re.compile(
        r"(?:(?:너무|과하게|지나치게)\s+)?"
        r"(?:(?P<context>[^\s,.;/\n]+(?:\s+[^\s,.;/\n]+){0,2})\s*(?:처럼|같이|같은)\s+)?"
        r"(?P<stem>[^\s,.;/\n]{2,}?)(?:이면|면)\s*싫(?:어서|으면|어도|고|어|은|다|음)(?=\s|$)"
    ),
    re.compile(r"(?P<stem>[^\s,.;/\n]{2,}?)(?:이|가)?\s*아닌(?=\s|$)"),
    re.compile(
        r"(?P<stem>[^\s,.;/\n]{2,}?)\s*"
        r"(?:말고|없이|없는|빼고|제외하고|제외하며|제외|피하고|피해서|피해)(?=\s|$)"
    ),
    re.compile(r"(?:^|\s)안\s+(?P<stem>[^\s,.;/\n]{2,})(?=\s|$)"),
)
_CONTEXT_STOP_WORDS = frozenset({"같은", "느낌", "느낌의", "기구", "인상", "스타일", "분위기"})
# A contrastive connective ("고급스럽지만 병원처럼 차갑지 않은") ends the positive part: the negation
# context must not reach back across it, or the wanted word is penalized.
_CONTRAST_ENDINGS = ("지만", "는데", "은데", "면서", "으며", "지마는")


def _norm(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _expand_korean_negated_stem(token: str) -> list[str]:
    clean = _norm(token)
    for suffix in ("처럼", "같이", "같은", "은", "는", "이", "가", "을", "를", "의", "한", "적", "인"):
        if len(clean) > len(suffix) + 1 and clean.endswith(suffix):
            clean = clean[: -len(suffix)]
            break
    if len(clean) < 2:
        return []

    forms: list[str] = [clean]
    if clean.endswith("하") and len(clean) >= 3:
        forms.append(clean[:-1])
    if clean.endswith("거리") and len(clean) >= 4:
        forms.extend([clean[:-1], clean[:-2]])
    if clean.endswith(("스럽", "스러")) and len(clean) >= 4:
        forms.append(clean[:-2])
    if len(clean) >= 2:
        last = clean[-1]
        prefix = clean[:-1]
        irregular_b = {
            "갑": "가",
            "겁": "거",
            "볍": "벼",
            "럽": "러",
            "둡": "두",
            "답": "다",
        }
        if last in irregular_b:
            forms.append(prefix + irregular_b[last])
        if clean.endswith(("가운", "가움")):
            forms.extend([clean[:-2] + "갑", clean[:-1]])
        elif clean.endswith(("거운", "거움")):
            forms.extend([clean[:-2] + "겁", clean[:-1]])
        elif clean.endswith(("벼운", "벼움")):
            forms.extend([clean[:-2] + "볍", clean[:-1]])
        elif clean.endswith(("러운", "러움")):
            forms.extend([clean[:-2] + "럽", clean[:-1]])
        elif clean.endswith(("두운", "두움")):
            forms.extend([clean[:-2] + "둡", clean[:-1]])
        elif clean.endswith("친"):
            forms.append(prefix + "칠")
        elif clean.endswith("칠"):
            forms.append(prefix + "친")
    return list(dict.fromkeys(term for term in forms if len(term) >= 2))


@dataclass(frozen=True)
class ParsedNegation:
    raw_query: str
    positive_query: str
    avoid_terms: tuple[str, ...]
    clauses: tuple[str, ...]


def parse_negated_clauses(query: str) -> ParsedNegation:
    """Separate Korean negation phrases so BM25 does not reward avoided concepts."""
    raw = query.strip()
    if not raw:
        return ParsedNegation(raw_query="", positive_query="", avoid_terms=(), clauses=())

    positive_segments: list[str] = []
    avoid_terms: list[str] = []
    clauses: list[str] = []

    for segment in _CLAUSE_SPLIT_RE.split(raw):
        working = segment.strip()
        if not working:
            continue
        spans: list[tuple[int, int]] = []
        for pattern in _NEGATION_PATTERNS:
            for match in pattern.finditer(working):
                group_dict = match.groupdict()
                context = (group_dict.get("context") or "").strip()
                stem = (group_dict.get("stem") or "").strip()
                if not stem and not context:
                    continue
                start, end = match.span()
                if context:
                    words = context.split()
                    cut = max((i + 1 for i, w in enumerate(words) if w.endswith(_CONTRAST_ENDINGS)), default=0)
                    if cut:
                        context = " ".join(words[cut:])
                        ctx_start = match.start("context")
                        start = working.find(words[cut], ctx_start) if cut < len(words) else match.start("stem")
                clauses.append(working[start:end].strip())
                spans.append((start, end))
                for word in _words(context):
                    if len(word) >= 2 and word not in _CONTEXT_STOP_WORDS:
                        for form in _expand_korean_negated_stem(word):
                            if form not in avoid_terms:
                                avoid_terms.append(form)
                for form in _expand_korean_negated_stem(stem):
                    if form not in avoid_terms:
                        avoid_terms.append(form)

        if not spans:
            positive_segments.append(working)
        else:
            spans.sort()
            kept_chars: list[str] = []
            cursor = 0
            for start, end in spans:
                if start > cursor:
                    kept_chars.append(working[cursor:start])
                cursor = max(cursor, end)
            if cursor < len(working):
                kept_chars.append(working[cursor:])
            remainder = " ".join("".join(kept_chars).split())
            if remainder:
                positive_segments.append(remainder)

    positive_query = " ".join(positive_segments).strip()
    return ParsedNegation(
        raw_query=raw,
        positive_query=positive_query,
        avoid_terms=tuple(avoid_terms),
        clauses=tuple(dict.fromkeys(clauses)),
    )


def reciprocal_rank_fusion(
    rankings: Mapping[str, Sequence[tuple[str, float]]], *, k: int = 60
) -> list[tuple[str, float]]:
    """Fuse positive hits across multiple rankings using Reciprocal Rank Fusion."""
    if k < 0:
        raise ValueError("RRF constant k must be non-negative.")
    fused: dict[str, float] = defaultdict(float)
    for name in sorted(rankings):
        rank_pos = 0
        for specimen_id, score in rankings[name]:
            if score <= 0.0:
                continue
            rank_pos += 1
            fused[specimen_id] += 1.0 / (k + rank_pos)
    return sorted(fused.items(), key=lambda item: (-item[1], item[0]))


@dataclass(frozen=True)
class ConstraintCheck:
    matched: tuple[str, ...]
    violated: tuple[str, ...]
    unknown: tuple[str, ...]
    status: str  # "match" | "partial_unknown" | "violated"

    def to_dict(self) -> dict[str, object]:
        return {
            "matched": list(self.matched),
            "violated": list(self.violated),
            "unknown": list(self.unknown),
            "status": self.status,
        }


def _avoid_term_matches(term: str, searchable: str, tokens: Sequence[str]) -> bool:
    """Match short (<=2-char) single-word avoid terms only on token boundaries/prefixes."""
    clean = _norm(term)
    if not clean:
        return False
    if len(clean) <= 2 and " " not in clean:
        return any(tok == clean or tok.startswith(clean) for tok in tokens)
    return clean in searchable


def evaluate_constraints(
    card: EvidenceCard,
    *,
    keep_facets: Mapping[str, str] | None = None,
    avoid_facets: Mapping[str, str] | None = None,
    avoid_terms: Sequence[str] = (),
) -> ConstraintCheck:
    """Check constraints against a specimen card, distinguishing missing from violated."""
    matched: list[str] = []
    violated: list[str] = []
    unknown: list[str] = []

    searchable = _norm(f"{card.affective_text} {card.metadata_text()}")
    searchable_tokens = _words(searchable)
    for raw_term in avoid_terms:
        term = _norm(raw_term)
        if not term:
            continue
        if _avoid_term_matches(term, searchable, searchable_tokens):
            violated.append(f"회피어:{raw_term.strip()}")
        else:
            matched.append(f"회피어:{raw_term.strip()} 미포함")

    observed = card.observed_facets()
    for facet, expected in (keep_facets or {}).items():
        expected_clean = _norm(expected)
        if not expected_clean:
            continue
        actual_raw = observed.get(facet, "").strip()
        if not actual_raw:
            unknown.append(f"유지조건:{facet}(결측)")
        else:
            actual = _norm(actual_raw)
            if expected_clean in actual or actual in expected_clean:
                matched.append(f"유지조건:{facet}={actual_raw}")
            else:
                violated.append(f"유지조건:{facet} 불일치(관측:{actual_raw})")

    for facet, forbidden in (avoid_facets or {}).items():
        forbidden_clean = _norm(forbidden)
        if not forbidden_clean:
            continue
        actual_raw = observed.get(facet, "").strip()
        if not actual_raw:
            unknown.append(f"제외조건:{facet}(결측)")
        else:
            actual = _norm(actual_raw)
            if forbidden_clean in actual or actual in forbidden_clean:
                violated.append(f"제외조건:{facet}={actual_raw}")
            else:
                matched.append(f"제외조건:{facet} 회피확인")

    if violated:
        status = "violated"
    elif unknown:
        status = "partial_unknown"
    else:
        status = "match"

    return ConstraintCheck(
        matched=tuple(matched),
        violated=tuple(violated),
        unknown=tuple(unknown),
        status=status,
    )


@dataclass(frozen=True)
class DiagnosticPair:
    first_id: str
    second_id: str
    differing_facets: dict[str, tuple[str, str]]
    shared_facets: dict[str, str]
    single_facet_focus: bool
    confounds_warning: str
    hypothesis_text: str
    question_prompt: str
    diagnostic_score: float

    def to_dict(self) -> dict[str, object]:
        return {
            "first_id": self.first_id,
            "second_id": self.second_id,
            "differing_facets": {k: list(v) for k, v in self.differing_facets.items()},
            "shared_facets": dict(self.shared_facets),
            "single_facet_focus": self.single_facet_focus,
            "confounds_warning": self.confounds_warning,
            "hypothesis_text": self.hypothesis_text,
            "question_prompt": self.question_prompt,
            "diagnostic_score": round(self.diagnostic_score, 4),
        }


def select_diagnostic_pairs(
    cards: Mapping[str, EvidenceCard],
    candidate_ids: Sequence[str],
    *,
    seen_pairs: Sequence[tuple[str, str]] = (),
    max_pairs: int = 3,
    pool_limit: int = 12,
) -> list[DiagnosticPair]:
    """Select contrast pairs prioritizing single structured CMF facet isolation."""
    seen = {frozenset((left, right)) for left, right in seen_pairs}
    pool = [sid for sid in candidate_ids if sid in cards][:pool_limit]
    if len(pool) < 2 or max_pairs < 1:
        return []

    observed_map = {sid: cards[sid].observed_facets() for sid in pool}
    scored_pairs: list[DiagnosticPair] = []

    for i in range(len(pool)):
        for j in range(i + 1, len(pool)):
            first_id = pool[i]
            second_id = pool[j]
            first_cluster = cards[first_id].physical_cluster_id or first_id
            second_cluster = cards[second_id].physical_cluster_id or second_id
            if first_cluster == second_cluster:
                continue
            if frozenset((first_id, second_id)) in seen:
                continue

            raw_diff = contrast_facets(observed_map, first_id, second_id)
            differing = {
                facet: raw_diff[facet]
                for facet in STRUCTURED_DIAGNOSTIC_FACETS
                if facet in raw_diff
            }
            used_prose_fallback = False
            if not differing:
                differing = {
                    facet: raw_diff[facet]
                    for facet in PROSE_FALLBACK_FACETS
                    if facet in raw_diff
                }
                used_prose_fallback = bool(differing)

            shared: dict[str, str] = {}
            first_facets = observed_map[first_id]
            second_facets = observed_map[second_id]
            for facet in STRUCTURED_DIAGNOSTIC_FACETS:
                v1 = first_facets.get(facet, "").strip()
                v2 = second_facets.get(facet, "").strip()
                if v1 and v2 and _norm(v1) == _norm(v2):
                    shared[facet] = v1

            diff_count = len(differing)
            single_focus = diff_count == 1 and not used_prose_fallback
            rank_bonus = 1.0 / (1.0 + 0.25 * (i + j))
            if diff_count == 0:
                score = 0.2 + 0.4 * len(shared) + rank_bonus
                confounds = (
                    "관측된 구조 속성 차이가 없어 원문 감성 표현과 사진 단서를 직접 대조해야 합니다."
                )
                hypothesis = (
                    f"{first_id}와 {second_id}는 기록된 구조 속성이 같거나 결측이므로, "
                    f"감성 원문 표현 차이({cards[first_id].affective_text[:28]}… vs "
                    f"{cards[second_id].affective_text[:28]}…)가 선택을 가르는지 확인이 필요합니다."
                )
                prompt = f"{first_id}와 {second_id}의 감성 묘사와 사진 중 어느 쪽이 의도에 더 가깝습니까?"
            else:
                if single_focus and shared:
                    focus_bonus = 6.5
                elif single_focus:
                    focus_bonus = 4.5
                elif diff_count == 2 and not used_prose_fallback:
                    focus_bonus = 2.5
                else:
                    focus_bonus = 0.5 if not used_prose_fallback else 0.0
                score = focus_bonus + 1.15 * len(shared) - 1.2 * max(0, diff_count - 1) + rank_bonus
                shared_desc = (
                    ", ".join(f"{k}={v}" for k, v in list(shared.items())[:3])
                    if shared
                    else "공통 구조 속성 미확인"
                )
                diff_items = list(differing.items())
                primary_facet, (left_val, right_val) = diff_items[0]
                if single_focus:
                    confounds = ""
                    hypothesis = (
                        f"공통 조건({shared_desc})은 같고 '{primary_facet}'이 "
                        f"'{left_val}'({first_id}) 대 '{right_val}'({second_id})로 갈립니다."
                    )
                    prompt = (
                        f"'{primary_facet}'에서 {left_val}({first_id})와 "
                        f"{right_val}({second_id}) 중 어느 쪽이 의도에 가깝습니까?"
                    )
                else:
                    diff_summary = ", ".join(
                        f"{facet}({vals[0]} vs {vals[1]})" for facet, vals in diff_items[:3]
                    )
                    confounds = (
                        f"복합 차이({diff_count}개 속성: {', '.join(differing)})가 함께 있어 "
                        "단일 원인으로 확정할 수 없습니다."
                    )
                    hypothesis = (
                        f"{first_id}와 {second_id}는 [{shared_desc}]를 공유하지만 "
                        f"{diff_summary}가 함께 달라 원인 분리가 필요합니다."
                    )
                    prompt = (
                        f"{first_id}와 {second_id}의 복합 차이({', '.join(list(differing)[:2])}) 중 "
                        "어느 쪽 방향이 더 적합합니까?"
                    )

            scored_pairs.append(
                DiagnosticPair(
                    first_id=first_id,
                    second_id=second_id,
                    differing_facets=differing,
                    shared_facets=shared,
                    single_facet_focus=single_focus,
                    confounds_warning=confounds,
                    hypothesis_text=hypothesis,
                    question_prompt=prompt,
                    diagnostic_score=score,
                )
            )

    scored_pairs.sort(key=lambda pair: (-pair.diagnostic_score, pair.first_id, pair.second_id))
    return scored_pairs[:max_pairs]


@dataclass(frozen=True)
class SearchCandidate:
    specimen_id: str
    rank: int
    score: float
    base_score: float
    matched_terms: tuple[str, ...]
    constraint_check: ConstraintCheck
    card: EvidenceCard

    def to_dict(self) -> dict[str, object]:
        return {
            "specimen_id": self.specimen_id,
            "rank": self.rank,
            "score": round(self.score, 6),
            "base_score": round(self.base_score, 6),
            "matched_terms": list(self.matched_terms),
            "constraint_check": self.constraint_check.to_dict(),
            "card": self.card.to_public_dict(),
        }


@dataclass(frozen=True)
class SearchResponse:
    raw_query: str
    executed_query: str
    mode: str
    use_feedback_rerank: bool
    candidates: tuple[SearchCandidate, ...]
    representatives: tuple[SearchCandidate, ...]
    near_counterexamples: tuple[SearchCandidate, ...]
    physical_check_recommended: tuple[SearchCandidate, ...]
    expansion: QueryExpansion
    detected_negations: tuple[str, ...] = ()
    negation_clauses: tuple[str, ...] = ()
    deduplicated_cluster_count: int = 0

    def to_dict(self) -> dict[str, object]:
        return {
            "raw_query": self.raw_query,
            "executed_query": self.executed_query,
            "mode": self.mode,
            "use_feedback_rerank": self.use_feedback_rerank,
            "detected_negations": list(self.detected_negations),
            "negation_clauses": list(self.negation_clauses),
            "deduplicated_cluster_count": self.deduplicated_cluster_count,
            "candidates": [item.to_dict() for item in self.candidates],
            "representatives": [item.to_dict() for item in self.representatives],
            "near_counterexamples": [item.to_dict() for item in self.near_counterexamples],
            "physical_check_recommended": [
                item.to_dict() for item in self.physical_check_recommended
            ],
            "expansion_suggestions": {
                "terms": list(self.expansion.terms),
                "evidence_ids": list(self.expansion.evidence_ids),
                "term_evidence": {k: list(v) for k, v in self.expansion.term_evidence.items()},
            },
        }


class CMFSearchEngine:
    """Search engine supporting raw BM25, negation parsing, RRF, and external rankers."""

    def __init__(self, cards: Mapping[str, EvidenceCard]):
        self.cards = dict(cards)
        self.raw_index = RetrievalIndex(
            {sid: card.affective_text for sid, card in self.cards.items()}
        )
        self.meta_index = RetrievalIndex(
            {sid: card.metadata_text() for sid, card in self.cards.items()}
        )
        self._external_rankers: dict[str, RankerFn] = {}

    def register_ranker(self, name: str, ranker: RankerFn) -> None:
        """Register an external dense or multimodal ranker (e.g., EmbeddingGemma 2)."""
        if not name or name in ("raw", "expanded", "rrf_metadata", "rrf_all"):
            raise ValueError(f"Reserved ranker name: {name}")
        self._external_rankers[name] = ranker

    def available_modes(self) -> tuple[str, ...]:
        base = ["raw", "expanded", "rrf_metadata"]
        if self._external_rankers:
            base.append("rrf_all")
            base.extend(sorted(self._external_rankers))
        return tuple(base)

    def _base_scores(self, query: str, mode: str) -> dict[str, float]:
        if mode == "raw":
            ranking = self.raw_index.rank(query, expand=False)
        elif mode == "expanded":
            ranking = self.raw_index.rank(query, expand=True)
        elif mode == "rrf_metadata":
            ranking = reciprocal_rank_fusion(
                {
                    "raw": self.raw_index.rank(query, expand=False),
                    "metadata": self.meta_index.rank(query, expand=False),
                }
            )
        elif mode == "rrf_all":
            sources: dict[str, Sequence[tuple[str, float]]] = {
                "raw": self.raw_index.rank(query, expand=False),
                "metadata": self.meta_index.rank(query, expand=False),
            }
            for name, fn in self._external_rankers.items():
                sources[name] = fn(query)
            ranking = reciprocal_rank_fusion(sources)
        elif mode in self._external_rankers:
            ranking = list(self._external_rankers[mode](query))
        else:
            raise ValueError(f"Unknown retrieval mode: {mode}")
        return {sid: score for sid, score in ranking if score > 0.0}

    def search(
        self,
        query: str,
        *,
        mode: str = "raw",
        top: int = 12,
        keep_terms: Sequence[str] = (),
        avoid_terms: Sequence[str] = (),
        keep_facets: Mapping[str, str] | None = None,
        avoid_facets: Mapping[str, str] | None = None,
        positive_ids: Sequence[str] = (),
        negative_ids: Sequence[str] = (),
        use_feedback_rerank: bool = True,
        parse_negations: bool = True,
        ignored_negations: Sequence[str] = (),
        deduplicate_clusters: bool = True,
    ) -> SearchResponse:
        clean_raw = query.strip()
        clean_keep = [term.strip() for term in keep_terms if term.strip()]
        ignored_norm = {_norm(term) for term in ignored_negations if term.strip()}

        if parse_negations and clean_raw:
            parsed = parse_negated_clauses(clean_raw)
            detected_negations = tuple(
                term for term in parsed.avoid_terms if _norm(term) not in ignored_norm
            )
            negation_clauses = parsed.clauses
            positive_base = parsed.positive_query or clean_raw
        else:
            detected_negations = ()
            negation_clauses = ()
            positive_base = clean_raw

        executed_query = " ".join(part for part in (positive_base, *clean_keep) if part).strip()
        if not executed_query:
            return SearchResponse(
                raw_query=clean_raw,
                executed_query="",
                mode=mode,
                use_feedback_rerank=use_feedback_rerank,
                candidates=(),
                representatives=(),
                near_counterexamples=(),
                physical_check_recommended=(),
                expansion=QueryExpansion(
                    query="", terms=(), evidence_ids=(), term_evidence={}
                ),
                detected_negations=detected_negations,
                negation_clauses=negation_clauses,
            )

        merged_avoid = list(
            dict.fromkeys([*(t.strip() for t in avoid_terms if t.strip()), *detected_negations])
        )
        base_scores = self._base_scores(executed_query, mode)
        expansion = self.raw_index.expand(positive_base or executed_query)

        pos_tokens: set[str] = set()
        pos_facets: dict[str, set[str]] = defaultdict(set)
        for pid in positive_ids:
            card = self.cards.get(pid)
            if card is None:
                continue
            pos_tokens.update(_words(card.affective_text))
            for facet, val in card.observed_facets().items():
                pos_facets[facet].add(_norm(val))

        neg_tokens: set[str] = set()
        neg_set = set(negative_ids)
        for nid in negative_ids:
            card = self.cards.get(nid)
            if card is not None:
                neg_tokens.update(_words(card.affective_text))

        query_tokens = [tok for tok in _words(executed_query) if len(tok) >= 2]
        candidates_all: list[SearchCandidate] = []

        for sid, base_score in base_scores.items():
            card = self.cards[sid]
            check = evaluate_constraints(
                card,
                keep_facets=keep_facets,
                avoid_facets=avoid_facets,
                avoid_terms=merged_avoid,
            )
            score = base_score

            # Query-intrinsic negation/avoid demotion always applies independently of feedback rerank.
            if check.status == "violated":
                score *= 0.25
            elif check.matched and not use_feedback_rerank:
                score *= 1.0 + min(0.15, 0.04 * len(check.matched))

            if use_feedback_rerank:
                if sid in positive_ids:
                    score *= 1.2
                elif pos_tokens:
                    overlap = len(set(_words(card.affective_text)) & pos_tokens)
                    facet_overlap = sum(
                        _norm(val) in pos_facets.get(facet, set())
                        for facet, val in card.observed_facets().items()
                    )
                    score *= 1.0 + min(0.35, 0.04 * overlap + 0.06 * facet_overlap)

                if sid in neg_set:
                    score *= 0.25
                elif neg_tokens:
                    neg_overlap = len(set(_words(card.affective_text)) & neg_tokens)
                    if neg_overlap:
                        score *= max(0.5, 1.0 - 0.03 * neg_overlap)

                if check.matched:
                    score *= 1.0 + min(0.25, 0.08 * len(check.matched))

            searchable = _norm(f"{card.affective_text} {card.metadata_text()}")
            matched_terms = tuple(
                dict.fromkeys(tok for tok in query_tokens if tok in searchable)
            )
            candidates_all.append(
                SearchCandidate(
                    specimen_id=sid,
                    rank=0,
                    score=score,
                    base_score=base_score,
                    matched_terms=matched_terms,
                    constraint_check=check,
                    card=card,
                )
            )

        candidates_all.sort(key=lambda item: (-item.score, -item.base_score, item.specimen_id))
        deduplicated_cluster_count = 0
        if deduplicate_clusters:
            seen_clusters: set[str] = set()
            working_candidates: list[SearchCandidate] = []
            for item in candidates_all:
                cluster_id = item.card.physical_cluster_id or item.specimen_id
                if cluster_id in seen_clusters:
                    deduplicated_cluster_count += 1
                    continue
                seen_clusters.add(cluster_id)
                working_candidates.append(item)
        else:
            working_candidates = candidates_all

        ranked_candidates = tuple(
            SearchCandidate(
                specimen_id=item.specimen_id,
                rank=idx,
                score=item.score,
                base_score=item.base_score,
                matched_terms=item.matched_terms,
                constraint_check=item.constraint_check,
                card=item.card,
            )
            for idx, item in enumerate(working_candidates[:top], 1)
        )

        raw_pool = sorted(
            working_candidates,
            key=lambda item: (-item.base_score, item.specimen_id),
        )[: max(25, top)]

        representatives = tuple(
            item for item in ranked_candidates if item.constraint_check.status != "violated"
        )[:6]
        rep_ids = {item.specimen_id for item in representatives}

        counterexamples: list[SearchCandidate] = []
        anchor = (
            representatives[0].card
            if representatives
            else (ranked_candidates[0].card if ranked_candidates else None)
        )
        for item in raw_pool:
            if item.specimen_id in positive_ids:
                continue
            is_violated = item.constraint_check.status == "violated" or item.specimen_id in neg_set
            has_contrast = bool(
                anchor is not None
                and item.specimen_id not in rep_ids
                and contrast_facets(
                    {
                        anchor.specimen_id: anchor.observed_facets(),
                        item.specimen_id: item.card.observed_facets(),
                    },
                    anchor.specimen_id,
                    item.specimen_id,
                )
            )
            if is_violated or has_contrast:
                counterexamples.append(item)
            if len(counterexamples) >= 4:
                break

        physical_checks = tuple(
            item
            for item in raw_pool
            if item.constraint_check.status == "partial_unknown" or len(item.card.missing_fields) >= 2
        )[:4]

        return SearchResponse(
            raw_query=clean_raw,
            executed_query=executed_query,
            mode=mode,
            use_feedback_rerank=use_feedback_rerank,
            candidates=ranked_candidates,
            representatives=representatives,
            near_counterexamples=tuple(counterexamples),
            physical_check_recommended=physical_checks,
            expansion=expansion,
            detected_negations=detected_negations,
            negation_clauses=negation_clauses,
            deduplicated_cluster_count=deduplicated_cluster_count,
        )
