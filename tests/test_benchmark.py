from contextlib import redirect_stdout
from io import StringIO
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cmf.benchmark import (
    _write_outside_report,
    evaluate_catalog_benchmark,
    load_query_judgments,
    main as benchmark_main,
)
from cmf.evidence import EvidenceCard, UNVERIFIED_MODALITIES
from cmf.retrieval import CMFSearchEngine


def _card(specimen_id: str, text: str, *, cluster_id: str = "") -> EvidenceCard:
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
        physical_cluster_id=cluster_id,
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
                        "notes": "type=brief",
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
            self.assertIn("brief", report["by_query_type"])
            self.assertEqual(report["by_query_type"]["brief"]["queries"], 1)

    def test_physical_twin_equivalence_and_lora_cli_wiring(self):
        cards = {
            "가전:1": _card("가전:1", "고유알파단어 금속", cluster_id="CL-TWIN"),
            "뷰티:9": _card("뷰티:9", "무관한 설명", cluster_id="CL-TWIN"),
            "생활:1": _card("생활:1", "보송한 직물 표면", cluster_id="CL-OTHER"),
        }
        engine = CMFSearchEngine(cards)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            qpath = tmp_dir / "queries.jsonl"
            qpath.write_text(
                json.dumps(
                    {
                        "query_id": "Q-TWIN",
                        "query": "고유알파단어",
                        "relevant_ids": ["뷰티:9"],
                        "notes": "type=photo",
                    },
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
            judgments = load_query_judgments(qpath)
            twin_ok = evaluate_catalog_benchmark(engine, judgments, modes=("raw",), expand_physical_twins=True)
            self.assertEqual(twin_ok["modes"]["raw"]["top1"], 1.0)
            exact_only = evaluate_catalog_benchmark(engine, judgments, modes=("raw",), expand_physical_twins=False)
            self.assertLess(exact_only["modes"]["raw"]["top1"], 1.0)

            lora_pt = tmp_dir / "eg2-lora.pt"
            lora_pt.write_bytes(b"stub-lora")
            img_cache = tmp_dir / "img-cache.json"
            img_cache.write_text("{}", encoding="utf-8")
            out_json = tmp_dir / "bench-out.json"

            def _fake_register(eng, spec, **kwargs):
                name, _ = spec.split("=", 1)
                eng.register_ranker(name, lambda _q: [("가전:1", 0.99), ("생활:1", 0.1)])
                return name

            buf = StringIO()
            with (
                patch("cmf.benchmark.load_evidence_cards", return_value=cards),
                patch("cmf.benchmark.discover_default_workbook", return_value=None),
                patch("cmf.benchmark.register_cached_ranker", side_effect=_fake_register) as reg_mock,
                redirect_stdout(buf),
            ):
                rc = benchmark_main(
                    [
                        "--queries",
                        str(qpath),
                        "--catalog",
                        str(tmp_dir),
                        "--no-workbook",
                        "--modes",
                        "raw",
                        "--lora-weights",
                        f"eg2_lora_test={lora_pt}",
                        "--lora-cache",
                        str(img_cache),
                        "--out",
                        str(out_json),
                    ]
                )
            self.assertEqual(rc, 0)
            reg_mock.assert_called_once()
            self.assertEqual(reg_mock.call_args.kwargs["lora_path"], lora_pt)
            saved = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertIn("eg2_lora_test", saved["modes"])
            self.assertEqual(saved["modes"]["eg2_lora_test"]["top1"], 1.0)

        with self.assertRaisesRegex(ValueError, "outside this repository"):
            _write_outside_report(Path(__file__).parent / "forbidden-bench.json", {"ok": False})


if __name__ == "__main__":
    unittest.main()
