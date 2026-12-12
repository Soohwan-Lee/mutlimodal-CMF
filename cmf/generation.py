"""Deterministic text retrieval and recommendation for CMF specimens."""

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import math
import re
import unicodedata


_WORD = re.compile(r"[^\W_]+")
_STOP_WORDS = frozenset({
    "and", "for", "the", "with", "같은", "느낌", "느낌의", "있는", "이런", "저런",
})


def _words(text: str) -> list[str]:
    return _WORD.findall(unicodedata.normalize("NFKC", text).casefold())


def _document_features(words: Iterable[str]) -> Counter[str]:
    return Counter(
        word[start : start + width]
        for word in words
        for width in range(1, min(3, len(word)) + 1)
        for start in range(len(word) - width + 1)
    )


def _query_features(words: Iterable[str]) -> set[str]:
    return {
        word[start : start + width]
        for word in words
        for width in range(min(2, len(word)), min(3, len(word)) + 1)
        for start in range(len(word) - width + 1)
    }


@dataclass(frozen=True)
class QueryExpansion:
    query: str
    terms: tuple[str, ...]
    evidence_ids: tuple[str, ...]
    term_evidence: dict[str, tuple[str, ...]]


class RetrievalIndex:
    """Index searchable text once and reuse it across queries."""

    def __init__(self, documents: Mapping[str, str]):
        self._ids = tuple(sorted(documents))
        word_sets: dict[str, set[str]] = {}
        postings: dict[str, dict[str, int]] = defaultdict(dict)
        lengths: dict[str, int] = {}
        for specimen_id in self._ids:
            words = _words(documents[specimen_id])
            word_sets[specimen_id] = set(words)
            features = _document_features(words)
            lengths[specimen_id] = sum(features.values())
            for feature, frequency in features.items():
                postings[feature][specimen_id] = frequency

        self._word_sets = word_sets
        self._word_df = Counter(word for words in word_sets.values() for word in words)
        self._postings = postings
        self._idf = {
            feature: math.log1p((len(self._ids) - len(docs) + 0.5) / (len(docs) + 0.5))
            for feature, docs in postings.items()
        }
        average_length = sum(lengths.values()) / max(1, len(self._ids)) or 1.0
        self._length_weights = {
            specimen_id: 1.2 * (0.25 + 0.75 * length / average_length)
            for specimen_id, length in lengths.items()
        }

    def _score(self, words: Iterable[str]) -> dict[str, float]:
        features = _query_features(words)
        scores: dict[str, float] = defaultdict(float)
        for feature in sorted(features):
            if feature not in self._postings:
                continue
            weight = self._idf[feature] / len(features)
            for specimen_id, frequency in self._postings[feature].items():
                scores[specimen_id] += (
                    weight * frequency * 2.2 / (frequency + self._length_weights[specimen_id])
                )
        return scores

    def _ordered(self, scores: Mapping[str, float]) -> list[tuple[str, float]]:
        return sorted(
            ((specimen_id, scores.get(specimen_id, 0.0)) for specimen_id in self._ids),
            key=lambda result: (-result[1], result[0]),
        )

    def expand(self, query: str) -> QueryExpansion:
        """Return terms observed in up to three positive raw-query hits."""
        query_words = _words(query)
        return self._expand(query, query_words, self._score(query_words))

    def _expand(
        self, query: str, query_words: list[str], scores: Mapping[str, float]
    ) -> QueryExpansion:
        evidence = sorted(scores.items(), key=lambda result: (-result[1], result[0]))[:3]
        weights: Counter[str] = Counter()
        support: dict[str, list[str]] = defaultdict(list)
        for specimen_id, score in evidence:
            for term in self._word_sets[specimen_id]:
                if (
                    len(term) < 2
                    or not term.isalpha()
                    or term in _STOP_WORDS
                    or self._word_df[term] == len(self._ids)
                    or any(term in word or word in term for word in query_words)
                ):
                    continue
                support[term].append(specimen_id)
                weights[term] += score * math.log1p(len(self._ids) / self._word_df[term])

        terms = tuple(sorted(weights, key=lambda term: (-weights[term], term))[:4])
        return QueryExpansion(
            query=query,
            terms=terms,
            evidence_ids=tuple(specimen_id for specimen_id, _ in evidence),
            term_evidence={term: tuple(support[term]) for term in terms},
        )

    def rank(self, query: str, expand: bool = False) -> list[tuple[str, float]]:
        """Rank every specimen, with ascending identifiers breaking ties."""
        query_words = _words(query)
        scores = self._score(query_words)
        if expand:
            expansion = self._expand(query, query_words, scores)
            for term in expansion.terms:
                for specimen_id, score in self._score([term]).items():
                    scores[specimen_id] += 0.35 * score / len(expansion.terms)
        return self._ordered(scores)


def rank(
    documents: Mapping[str, str], query: str, expand: bool = False
) -> list[tuple[str, float]]:
    """Rank specimens for a single query."""
    return RetrievalIndex(documents).rank(query, expand)
