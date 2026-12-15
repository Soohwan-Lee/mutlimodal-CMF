import tempfile
import unittest
from pathlib import Path

from cmf.evidence import UNVERIFIED_MODALITIES, EvidenceCard
from cmf.simulate_scaffolding import (
    CONDITIONS,
    _save_private,
    cluster_bootstrap_diff,
    holm,
    pairwise_accuracy,
    simulate,
    utility,
)

_APPEAR = ("Glossy", "Rough", "Rubber-like", "Stone-like")
_MAT = ("플라스틱", "금속", "섬유")
_WORDS = ("고급스러운 질감", "부드러운 질감", "차분한 질감", "단단한 질감")


def _card(i: int) -> EvidenceCard:
    cat = ("가전", "뷰티", "생활")[i % 3]
    return EvidenceCard(
        specimen_id=f"{cat}:{i:03d}",
        category=cat,
        sequence=str(i),
        name=f"시편-{i}",
        code=f"C-{i}",
        affective_text=f"{_WORDS[i % 4]}이 느껴지는 {('광택', '거친', '말랑한', '돌')[i % 4]} 표면의 시편입니다.",
        source_file="demo.csv",
        source_row=2,
        catalog_facets={"외관느낌": _APPEAR[i % 4]},
        input_join_status="verified_code_match",
        input_facets={"소재1": _MAT[(i // 4) % 3] + " > 세부", "색상유형": ("Solid", "Multi")[i % 2]},
        missing_fields=(),
        observation_modes=("catalog_text",),
        unverified_modalities=UNVERIFIED_MODALITIES,
    )


class SimulateScaffoldingTests(unittest.TestCase):
    def test_utility_is_facet_jaccard(self):
        a, b, c = _card(0), _card(4), _card(1)
        self.assertEqual(utility(a, a, ("외관느낌",)), 1.0)
        self.assertEqual(utility(b, a, ("외관느낌",)), 1.0)  # same appearance, different material
        self.assertEqual(utility(b, a, ("외관느낌", "소재1")), 0.5)
        self.assertEqual(utility(c, a, ("외관느낌",)), 0.0)

    def test_pairwise_accuracy_handles_ties(self):
        pool = ["a", "b", "c"]
        truth = {"a": 1.0, "b": 0.5, "c": 0.0}
        self.assertEqual(pairwise_accuracy(pool, {"a": 3, "b": 2, "c": 1}, truth), 1.0)
        self.assertEqual(pairwise_accuracy(pool, {"a": 0, "b": 0, "c": 0}, truth), 0.5)

    def test_cluster_bootstrap_and_holm(self):
        res = cluster_bootstrap_diff([1.0] * 6, [0.0] * 6, ["g1", "g1", "g2", "g2", "g3", "g3"], n_resamples=200)
        self.assertEqual(res["delta"], 1.0)
        self.assertEqual(res["n_groups"], 3)
        self.assertLess(res["p"], 0.05)
        adj = holm({"x": 0.01, "y": 0.04, "z": 0.5})
        self.assertEqual(adj["x"], 0.03)
        self.assertEqual(adj["y"], 0.08)
        self.assertEqual(adj["z"], 0.5)

    def test_simulation_runs_every_condition_and_is_deterministic(self):
        cards = {c.specimen_id: c for c in (_card(i) for i in range(24))}
        a = simulate(cards, max_targets=3, n_resamples=200, noise_levels=(0.0,), taste_types=("appearance",))
        b = simulate(cards, max_targets=3, n_resamples=200, noise_levels=(0.0,), taste_types=("appearance",))
        self.assertEqual(a["summary"], b["summary"])
        self.assertEqual(set(a["summary"]["conditions"]), set(CONDITIONS))
        for row in a["rows"]:
            for m in ("target_rr", "sat5", "util_ndcg5", "transfer_pair_acc"):
                self.assertGreaterEqual(row[m], 0.0)
                self.assertLessEqual(row[m], 1.0)
        self.assertIn("not human evidence", a["disclaimer"])

    def test_private_writer_rejects_repo_paths(self):
        repo = Path(__file__).resolve().parents[1]
        with self.assertRaises(ValueError):
            _save_private(repo / "sim.json", {"x": 1})
        with tempfile.TemporaryDirectory() as tmp:
            out = _save_private(Path(tmp) / "sim.json", {"x": 1})
            self.assertTrue(out.exists())


if __name__ == "__main__":
    unittest.main()
