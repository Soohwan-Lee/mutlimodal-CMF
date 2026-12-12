import unittest

from cmf.generation import RetrievalIndex, rank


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
