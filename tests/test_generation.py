import unittest

from cmf.generation import RetrievalIndex, contrast_facets, group_shortlist, rank


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.documents = {
            "b": "유광 거울",
            "a": "면 직물",
            "c": "보송한 벨벳",
            "d": "포근한 벨벳",
        }

    def test_korean_variation_matches(self):
        self.assertEqual(rank(self.documents, "보송함")[0][0], "c")

    def test_zero_scores_are_stably_sorted(self):
        self.assertEqual(rank(self.documents, ""), [(key, 0.0) for key in "abcd"])
        self.assertEqual(rank({}, "무광"), [])

    def test_feedback_with_document_evidence(self):
        index = RetrievalIndex(self.documents)
        expansion = index.expand("보송한")
        self.assertEqual(expansion.terms, ("벨벳",))
        self.assertEqual(expansion.term_evidence, {"벨벳": ("c",)})
        self.assertEqual(index.rank("보송한", expand=True)[1][0], "d")

    def test_no_feedback_when_query_has_no_hits(self):
        index = RetrievalIndex(self.documents)
        self.assertEqual(index.expand("철재").terms, ())
        self.assertEqual(index.rank("철재", expand=True), index.rank("철재"))


class GroupRecommendationTests(unittest.TestCase):
    def test_minority_option_enters_shortlist(self):
        rankings = {
            "member1": [("x", 10.0), ("y", 9.0), ("z", 0.0)],
            "member2": [("x", 2.0), ("y", 1.8), ("z", 0.0)],
            "member3": [("z", 1.0), ("x", 0.0), ("y", 0.0)],
        }
        average = group_shortlist(rankings, 2, minority_aware=False)
        shortlist = group_shortlist(rankings, 2)
        self.assertEqual([pick.specimen_id for pick in average], ["x", "y"])
        self.assertEqual([pick.specimen_id for pick in shortlist], ["x", "z"])
        self.assertEqual(shortlist[1].representative_for, ("member3",))

    def test_shortlist_keeps_stable_ties_and_allows_empty_inputs(self):
        rankings = {"member": [("b", 0.0), ("a", 0.0)]}
        self.assertEqual(group_shortlist({}, 3), [])
        self.assertEqual(group_shortlist(rankings, 0), [])
        self.assertEqual(group_shortlist({"member": []}, 1, minority_aware=False), [])
        picks = group_shortlist(rankings, 4)
        self.assertEqual([pick.specimen_id for pick in picks], ["a", "b"])
        self.assertEqual(picks[0].representative_for, ())

    def test_contrast_uses_shared_facets_with_observed_values(self):
        facets = {
            "a": {"material": "금속", "finish": " MATT ", "category": "", "texture": "요철"},
            "b": {"material": "플라스틱", "finish": "matt", "category": "기타"},
        }
        self.assertEqual(contrast_facets(facets, "a", "b"), {"material": ("금속", "플라스틱")})
