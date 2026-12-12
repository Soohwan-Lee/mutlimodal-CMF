import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree as ET

from cmf.report import main, render_architecture_svg, render_benchmark_charts_svg, write_visual_html_report


class ReportTests(unittest.TestCase):
    def test_svgs_are_valid_xml_without_private_paths(self):
        bench_svg = render_benchmark_charts_svg()
        arch_svg = render_architecture_svg()
        ET.fromstring(bench_svg)
        ET.fromstring(arch_svg)
        self.assertIn("97.0%", bench_svg)
        self.assertIn("53.12%", bench_svg)
        self.assertIn("cmf.retrieval", arch_svg)

    def test_visual_html_report_enforces_outside_repo_boundary(self):
        inside = Path(__file__).resolve().parents[1] / "bad-report.html"
        with self.assertRaises(ValueError):
            write_visual_html_report(inside)

        with tempfile.TemporaryDirectory() as tmp:
            svg_dir = Path(tmp) / "svgs"
            html_path = Path(tmp) / "report.html"
            self.assertEqual(main(["--svg-dir", str(svg_dir), "--html", str(html_path)]), 0)
            self.assertTrue((svg_dir / "benchmark-charts.svg").is_file())
            self.assertTrue((svg_dir / "architecture-overview.svg").is_file())
            content = html_path.read_text(encoding="utf-8")
            self.assertIn("Multimodal CMF", content)
            self.assertIn("<svg", content)


if __name__ == "__main__":
    unittest.main()
