from contextlib import redirect_stdout
from io import StringIO
import json
from math import log2
import unittest
from unittest.mock import patch

from cmf.evaluation import _paired_bootstrap, evaluate_groups, evaluate_lopo, main, rank_metrics
from cmf.generation import RetrievalIndex


class EvaluationTests(unittest.TestCase):
    def test_search_returns_only_positive_matches(self):
        documents = {"texture": "매끄러운 표면", "color": "붉은 색감"}
        for query, expected_ids in (("unknown", []), ("매끄러운", ["texture"])):
            with (
                self.subTest(query=query),
                patch("cmf.evaluation.load_catalog", return_value=documents),
                redirect_stdout(StringIO()) as output,
            ):
                self.assertEqual(main(["search", query]), 0)
                result = json.loads(output.getvalue())
                self.assertEqual([match["specimen_id"] for match in result["results"]], expected_ids)

    def test_bootstrap_preserves_paired_differences(self):
        baseline = [{"hit": 0.0}, {"hit": 0.5}]
        comparison = [{"hit": 0.25}, {"hit": 0.75}]
        interval = _paired_bootstrap(baseline, comparison, "hit")
        self.assertEqual(interval, {"difference": 0.25, "lower_95": 0.25, "upper_95": 0.25})

    def test_tied_scores_receive_expected_metrics(self):
        ranking = [("first", 1.0), ("target", 0.5), ("tie", 0.5), ("last", 0.0)]
        scores = rank_metrics(ranking, "target")
        self.assertEqual(scores["top1"], 0.0)
        self.assertEqual(scores["top5"], 1.0)
        self.assertAlmostEqual(scores["mrr"], (1 / 2 + 1 / 3) / 2)
        self.assertAlmostEqual(scores["ndcg10"], (1 / log2(3) + 1 / log2(4)) / 2)
        self.assertEqual(rank_metrics(ranking, "absent")["mrr"], 0.0)
        self.assertEqual(rank_metrics([("a", 0.0), ("b", 0.0)], "b")["top1"], 0.5)

    def test_lopo_rebuilds_set_filtered_index_and_macro_averages_participants(self):
        responses = [
            ("one", "a", "매끄러운 표면"),
            ("one", "missing", "붉은 광택"),
            ("two", "a", "매끄러운 질감"),
        ]
        with patch("cmf.evaluation.RetrievalIndex", wraps=RetrievalIndex) as index:
            result = evaluate_lopo(responses, specimen_sets={"a": "A", "missing": "B"})

        self.assertCountEqual(
            [call.args[0] for call in index.call_args_list],
            [{"a": "매끄러운 표면"}, {"a": "매끄러운 질감"}, {}],
        )
        self.assertEqual(result["queries"], 3)
        self.assertEqual(result["missing_training_targets"], 1)
        self.assertEqual(result["candidate_counts"], [0, 1])
        self.assertEqual(result["participant_macro"]["raw"]["top1"], 0.75)
        self.assertEqual(result["participant_macro"]["expanded"]["top1"], 0.75)

    def test_group_trials_cover_same_and_different_targets(self):
        responses = [
            (member, specimen, text)
            for member in ("one", "two", "three", "four")
            for specimen, text in (("a", "거친 마찰"), ("b", "반투명 광택"), ("c", "붉은 나무"))
        ]
        with patch("cmf.evaluation.RetrievalIndex", wraps=RetrievalIndex) as index:
            result = evaluate_groups(responses, trials_per_team=3)

        index.assert_called_once_with({"a": "거친 마찰", "b": "반투명 광택", "c": "붉은 나무"})
        self.assertEqual(result["teams"], 1)
        self.assertEqual(result["trials_per_team"], 3)
        for scenario in ("same_target", "minority_target", "distinct_targets"):
            for metrics in result["team_macro"][scenario].values():
                self.assertEqual(metrics["member_target_recall"], 1.0)
                self.assertEqual(metrics["all_targets_covered"], 1.0)
        self.assertEqual(result["team_macro"]["minority_target"]["mean"]["minority_target_recall"], 1.0)


if __name__ == "__main__":
    unittest.main()
