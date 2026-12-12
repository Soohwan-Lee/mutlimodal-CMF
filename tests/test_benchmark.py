import json
import tempfile
import unittest
from pathlib import Path

from cmf.benchmark import evaluate_catalog_benchmark, load_query_judgments
from cmf.evidence import EvidenceCard, UNVERIFIED_MODALITIES
from cmf.retrieval import CMFSearchEngine


def _card(specimen_id: str, text: str) -> EvidenceCard:
    category, _, sequence = specimen_id.partition(":")
    return EvidenceCard(
        specimen_id=specimen_id,
        category=category,
        sequence=sequence,
        name=f"시편-{specimen_id}",
        code=f"C-{specimen_id}",
        affective_text=text,
        source_file=f"demo - {category}.csv",
        source_row=2,
        catalog_facets={},
        input_join_status="verified_code_match",
        input_facets={"소재유형": "금속"},
        missing_fields=(),
        observation_modes=("catalog_text",),
        unverified_modalities=UNVERIFIED_MODALITIES,
    )


class BenchmarkTests(unittest.TestCase):
    def test_benchmark_metrics_and_avoid_violation(self):
        cards = {
            "가전:1": _card("가전:1", "차분하고 고급스러운 따뜻한 금속"),
            "가전:2": _card("가전:2", "차분하지만 병원 기구처럼 차가운 금속"),
            "생활:1": _card("생활:1", "보송한 직물 표면"),
        }
        engine = CMFSearchEngine(cards)
        with tempfile.TemporaryDirectory() as tmp:
            qpath = Path(tmp) / "queries.jsonl"
            qpath.write_text(
                json.dumps(
                    {
                        "query_id": "Q1",
                        "query": "차분하고 고급스럽게, 병원 기구처럼 차갑지 않게",
                        "relevant_ids": ["가전:1"],
                        "avoid_ids": ["가전:2"],
                    },
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
            judgments = load_query_judgments(qpath)
            report = evaluate_catalog_benchmark(engine, judgments, modes=("raw", "rrf_metadata"))
            self.assertEqual(report["queries"], 1)
            raw = report["modes"]["raw"]
            self.assertEqual(raw["top1"], 1.0)
            self.assertEqual(raw["recall_at_20"], 1.0)
            self.assertEqual(raw["ndcg_at_5"], 1.0)
            self.assertIn("p50", raw["latency_ms"])


if __name__ == "__main__":
    unittest.main()
