import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree as ET

from cmf.report import (
    main,
    render_architecture_svg,
    render_benchmark_charts_svg,
    render_experiments_charts_svg,
    render_multimodal_deepdive_svg,
    render_pipeline_flow_svg,
    write_visual_html_report,
)


class ReportTests(unittest.TestCase):
    def test_svgs_are_valid_xml_in_both_languages(self):
        for lang in ("ko", "en"):
            pipe_svg = render_pipeline_flow_svg(lang=lang)
            bench_svg = render_benchmark_charts_svg(lang=lang)
            exp_svg = render_experiments_charts_svg(lang=lang)
            mm_svg = render_multimodal_deepdive_svg(lang=lang)
            arch_svg = render_architecture_svg(lang=lang)
            ET.fromstring(pipe_svg)
            ET.fromstring(bench_svg)
            ET.fromstring(exp_svg)
            ET.fromstring(mm_svg)
            ET.fromstring(arch_svg)
            self.assertIn("BGE-M3", pipe_svg)
            self.assertIn("97.0%", bench_svg)
            self.assertIn("53.12%", bench_svg)
            self.assertIn("63.60%", bench_svg)
            self.assertIn("68.76%", bench_svg)
            self.assertIn("68.7%", exp_svg)
            self.assertIn("75.1%", exp_svg)
            self.assertIn("0.961", exp_svg)
            self.assertIn("0.9998", exp_svg)
            self.assertIn("68.0%", mm_svg)
            self.assertIn("56.1%", mm_svg)
            self.assertIn("75.0%", mm_svg)
            self.assertIn("0.845", mm_svg)
            self.assertIn("cmf.retrieval", arch_svg)

        self.assertIn("Confirmed Prior Signal", render_benchmark_charts_svg(lang="en"))
        self.assertIn("확정 선행 신호", render_benchmark_charts_svg(lang="ko"))
        self.assertIn("architecture", render_architecture_svg(lang="en").casefold())
        self.assertIn("pipeline", render_pipeline_flow_svg(lang="en").casefold())

        with self.assertRaises(ValueError):
            render_benchmark_charts_svg(lang="fr")
        with self.assertRaises(ValueError):
            render_experiments_charts_svg(lang="es")
        with self.assertRaises(ValueError):
            render_multimodal_deepdive_svg(lang="it")
        with self.assertRaises(ValueError):
            render_architecture_svg(lang="jp")
        with self.assertRaises(ValueError):
            render_pipeline_flow_svg(lang="de")

    def test_visual_html_report_enforces_outside_repo_boundary(self):
        inside = Path(__file__).resolve().parents[1] / "bad-report.html"
        with self.assertRaises(ValueError):
            write_visual_html_report(inside)

        with tempfile.TemporaryDirectory() as tmp:
            svg_dir = Path(tmp) / "svgs"
            html_path = Path(tmp) / "report.html"
            self.assertEqual(
                main(["--svg-dir", str(svg_dir), "--lang", "both", "--html", str(html_path)]),
                0,
            )
            self.assertTrue((svg_dir / "pipeline-flow.svg").is_file())
            self.assertTrue((svg_dir / "pipeline-flow-en.svg").is_file())
            self.assertTrue((svg_dir / "benchmark-charts.svg").is_file())
            self.assertTrue((svg_dir / "experiments-charts.svg").is_file())
            self.assertTrue((svg_dir / "multimodal-deepdive.svg").is_file())
            self.assertTrue((svg_dir / "architecture-overview.svg").is_file())
            self.assertTrue((svg_dir / "benchmark-charts-en.svg").is_file())
            self.assertTrue((svg_dir / "experiments-charts-en.svg").is_file())
            self.assertTrue((svg_dir / "multimodal-deepdive-en.svg").is_file())
            self.assertTrue((svg_dir / "architecture-overview-en.svg").is_file())
            content = html_path.read_text(encoding="utf-8")
            self.assertIn("Multimodal CMF", content)
            self.assertIn("63.60%", content)
            self.assertIn("68.76%", content)
            self.assertIn("<svg", content)


if __name__ == "__main__":
    unittest.main()
