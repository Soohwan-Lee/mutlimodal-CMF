import unittest

from cmf.evidence import EvidenceCard, UNVERIFIED_MODALITIES
from cmf.retrieval import (
    CMFSearchEngine,
    evaluate_constraints,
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


if __name__ == "__main__":
    unittest.main()
