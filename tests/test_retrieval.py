import unittest

from cmf.evidence import EvidenceCard, UNVERIFIED_MODALITIES
from cmf.retrieval import (
    CMFSearchEngine,
    evaluate_constraints,
    parse_negated_clauses,
    reciprocal_rank_fusion,
    select_diagnostic_pairs,
)


def _card(
    specimen_id: str,
    text: str,
    *,
    input_facets: dict[str, str] | None = None,
    catalog_facets: dict[str, str] | None = None,
    missing: tuple[str, ...] = (),
    physical_cluster_id: str = "",
) -> EvidenceCard:
    category, _, sequence = specimen_id.partition(":")
    return EvidenceCard(
        specimen_id=specimen_id,
        category=category,
        sequence=sequence,
        name=f"이름-{specimen_id}",
        code=f"CODE-{specimen_id}",
        affective_text=text,
        source_file=f"demo - {category}.csv",
        source_row=2,
        catalog_facets=catalog_facets or {},
        input_join_status="verified_code_match" if input_facets else "unmatched",
        input_facets=input_facets or {},
        missing_fields=missing,
        observation_modes=("catalog_text",),
        unverified_modalities=UNVERIFIED_MODALITIES,
        physical_cluster_id=physical_cluster_id,
    )


class RetrievalEngineTests(unittest.TestCase):
    def setUp(self):
        self.cards = {
            "가전:1": _card(
                "가전:1",
                "차분하고 은은한 무광 금속 표면",
                input_facets={"소재유형": "금속", "외관느낌": "무광", "표면처리": "아노다이징"},
            ),
            "가전:2": _card(
                "가전:2",
                "차분하고 은은한 유광 금속 표면",
                input_facets={"소재유형": "금속", "외관느낌": "유광", "표면처리": "아노다이징"},
            ),
            "뷰티:1": _card(
                "뷰티:1",
                "병원 기구처럼 차갑고 매끈한 유광 금속 스틸",
                input_facets={"소재유형": "플라스틱", "외관느낌": "유광", "표면처리": "증착"},
                missing=("제품 특징", "소재 기술"),
            ),
            "생활:1": _card(
                "생활:1",
                "차분하고 보송한 무광 직물 질감",
                input_facets={"소재유형": "직물", "표면처리": "직조"},
                missing=("외관느낌", "제품 특징", "소재 기술"),
            ),
        }
        self.engine = CMFSearchEngine(self.cards)

    def test_rrf_ignores_zero_scores_and_breaks_ties_deterministically(self):
        fused = reciprocal_rank_fusion(
            {
                "r1": [("b", 1.0), ("a", 0.5), ("zero", 0.0)],
                "r2": [("a", 2.0), ("b", 1.0)],
            }
        )
        self.assertEqual([sid for sid, _ in fused], ["a", "b"])

    def test_constraints_separate_unknown_from_violated(self):
        check_unknown = evaluate_constraints(
            self.cards["생활:1"],
            keep_facets={"외관느낌": "무광"},
        )
        self.assertEqual(check_unknown.status, "partial_unknown")
        self.assertIn("유지조건:외관느낌(결측)", check_unknown.unknown)

        check_violated = evaluate_constraints(
            self.cards["뷰티:1"],
            avoid_terms=("병원",),
            keep_facets={"외관느낌": "무광"},
        )
        self.assertEqual(check_violated.status, "violated")
        self.assertTrue(any("회피어:병원" in item for item in check_violated.violated))

    def test_search_modes_stratification_and_external_ranker_registration(self):
        res = self.engine.search(
            "차분한 금속",
            mode="rrf_metadata",
            avoid_terms=("병원",),
            keep_facets={"외관느낌": "무광"},
            positive_ids=("가전:1",),
            negative_ids=("뷰티:1",),
        )
        self.assertEqual(res.raw_query, "차분한 금속")
        self.assertEqual(res.candidates[0].specimen_id, "가전:1")
        self.assertTrue(any(item.specimen_id == "생활:1" for item in res.physical_check_recommended))
        self.assertTrue(res.near_counterexamples)

        # Register external dense ranker hook and evaluate rrf_all
        self.engine.register_ranker(
            "embedding_gemma_stub",
            lambda _q: [("생활:1", 0.99), ("가전:1", 0.80)],
        )
        self.assertIn("rrf_all", self.engine.available_modes())
        fused_res = self.engine.search("차분한 표면", mode="rrf_all")
        self.assertTrue(fused_res.candidates)

    def test_diagnostic_pairs_prefer_single_facet_isolation_and_warn_on_confounds(self):
        pairs = select_diagnostic_pairs(
            self.cards,
            ["가전:1", "가전:2", "뷰티:1"],
            max_pairs=3,
        )
        self.assertTrue(pairs)
        top = pairs[0]
        self.assertEqual({top.first_id, top.second_id}, {"가전:1", "가전:2"})
        self.assertTrue(top.single_facet_focus)
        self.assertEqual(top.confounds_warning, "")
        self.assertIn("외관느낌", top.differing_facets)

        multi = [p for p in pairs if not p.single_facet_focus]
        self.assertTrue(multi)
        self.assertIn("복합 차이", multi[0].confounds_warning)

        skipped = select_diagnostic_pairs(
            self.cards,
            ["가전:1", "가전:2", "뷰티:1"],
            seen_pairs=[("가전:1", "가전:2")],
        )
        self.assertFalse(any({p.first_id, p.second_id} == {"가전:1", "가전:2"} for p in skipped))

    def test_korean_negation_parsing_demotes_avoided_specimens_and_keeps_counterexample(self):
        query = "차분하고 고급스럽게, 병원 기구처럼 차갑지 않게"
        parsed = parse_negated_clauses(query)
        self.assertEqual(parsed.positive_query, "차분하고 고급스럽게")
        self.assertIn("병원", parsed.avoid_terms)
        self.assertIn("차가", parsed.avoid_terms)
        self.assertIn("차갑", parsed.avoid_terms)

        cards = {
            "가전:1": _card(
                "가전:1",
                "차분하고 고급스러운 따뜻한 무광 표면",
                input_facets={"소재유형": "금속", "외관느낌": "무광"},
            ),
            "뷰티:1": _card(
                "뷰티:1",
                "차분하고 고급스럽지만 병원 기구처럼 차가운 스틸",
                input_facets={"소재유형": "금속", "외관느낌": "유광"},
            ),
        }
        eng = CMFSearchEngine(cards)
        res = eng.search(query, mode="raw", use_feedback_rerank=False)
        self.assertEqual(res.candidates[0].specimen_id, "가전:1")
        self.assertEqual([c.specimen_id for c in res.representatives], ["가전:1"])
        self.assertTrue(any(c.specimen_id == "뷰티:1" for c in res.near_counterexamples))
        self.assertEqual(res.near_counterexamples[0].constraint_check.status, "violated")

    def test_structured_single_facet_isolation_beats_prose_differences(self):
        cards = {
            "A:1": _card(
                "A:1",
                "차분한 표면",
                input_facets={"소재유형": "금속", "외관느낌": "무광"},
                catalog_facets={"제품 특징": "긴 서술 1", "소재 기술": "기술 A"},
            ),
            "A:2": _card(
                "A:2",
                "차분한 표면",
                input_facets={"소재유형": "금속", "외관느낌": "유광"},
                catalog_facets={"제품 특징": "전혀 다른 서술 2", "소재 기술": "기술 B"},
            ),
            "A:3": _card(
                "A:3",
                "차분한 표면",
                input_facets={"소재유형": "플라스틱", "외관느낌": "유광"},
                catalog_facets={"제품 특징": "긴 서술 1", "소재 기술": "기술 A"},
            ),
        }
        pairs = select_diagnostic_pairs(cards, ["A:1", "A:2", "A:3"], max_pairs=2)
        self.assertEqual({pairs[0].first_id, pairs[0].second_id}, {"A:1", "A:2"})
        self.assertTrue(pairs[0].single_facet_focus)
        self.assertEqual(list(pairs[0].differing_facets.keys()), ["외관느낌"])

    def test_cluster_deduplication_in_search_and_diagnostic_pairs(self):
        cards = {
            "가전:1": _card(
                "가전:1",
                "차분하고 은은한 무광 금속",
                input_facets={"소재유형": "금속", "외관느낌": "무광"},
                physical_cluster_id="가전:1",
            ),
            "생활:1": _card(
                "생활:1",
                "차분하고 은은한 무광 금속",
                input_facets={"소재유형": "금속", "외관느낌": "유광"},
                physical_cluster_id="가전:1",
            ),
            "뷰티:1": _card(
                "뷰티:1",
                "차분하고 은은한 유광 금속",
                input_facets={"소재유형": "금속", "외관느낌": "유광"},
                physical_cluster_id="뷰티:1",
            ),
        }
        eng = CMFSearchEngine(cards)
        deduped = eng.search("차분한 무광 금속", deduplicate_clusters=True)
        self.assertEqual(deduped.deduplicated_cluster_count, 1)
        self.assertEqual([c.specimen_id for c in deduped.candidates], ["가전:1", "뷰티:1"])

        raw_all = eng.search("차분한 무광 금속", deduplicate_clusters=False)
        self.assertEqual(raw_all.deduplicated_cluster_count, 0)
        self.assertEqual(len(raw_all.candidates), 3)

        pairs = select_diagnostic_pairs(cards, ["가전:1", "생활:1", "뷰티:1"], max_pairs=3)
        self.assertFalse(
            any({p.first_id, p.second_id} == {"가전:1", "생활:1"} for p in pairs)
        )
        self.assertTrue(
            any({p.first_id, p.second_id} == {"가전:1", "뷰티:1"} for p in pairs)
        )

    def test_negation_context_stops_at_contrastive_connective(self):
        parsed = parse_negated_clauses("차분하고 고급스럽지만 병원 기구처럼 차갑지 않은 손잡이")
        self.assertNotIn("고급스럽지만", parsed.avoid_terms)
        self.assertIn("고급스럽지만", parsed.positive_query)
        self.assertIn("병원", parsed.avoid_terms)
        self.assertIn("차갑", parsed.avoid_terms)
        self.assertEqual(parsed.clauses, ("병원 기구처럼 차갑지 않은",))
        self.assertIn("번쩍", parse_negated_clauses("따뜻하지만 번쩍이지 않는 플라스틱").avoid_terms)

    def test_extended_korean_negations_and_short_avoid_boundaries(self):
        parsed = parse_negated_clauses("차분한 무광, 너무 번들거리면 싫고, 유광은 빼고, 차갑지 않은데")
        self.assertIn("차분한 무광", parsed.positive_query)
        self.assertIn("번들", parsed.avoid_terms)
        self.assertIn("유광", parsed.avoid_terms)
        self.assertIn("차갑", parsed.avoid_terms)
        self.assertNotIn("너무", parsed.positive_query)

        safe_card = _card("가전:10", "지금 따뜻한 무광 표면", input_facets={"소재유형": "직물"})
        metal_card = _card("가전:11", "은은한 금속 표면", input_facets={"소재유형": "금속"})
        self.assertEqual(evaluate_constraints(safe_card, avoid_terms=("금",)).status, "match")
        self.assertEqual(evaluate_constraints(metal_card, avoid_terms=("금",)).status, "violated")


if __name__ == "__main__":
    unittest.main()
