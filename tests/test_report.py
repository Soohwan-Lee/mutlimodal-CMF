import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree as ET

from cmf.paper_figures import (
    DASHBOARD_EXTRA_RENDERERS,
    PAPER_FIGURE_RENDERERS,
    render_extra_dashboards_bundle,
    render_paper_figures_bundle,
)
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

            extras = render_extra_dashboards_bundle(lang=lang)
            self.assertEqual(len(extras), len(DASHBOARD_EXTRA_RENDERERS))
            for svg_txt in extras.values():
                ET.fromstring(svg_txt)
            self.assertIn("75.0%", extras["before-after-scorecard"])
            self.assertIn("39.2%", extras["rag-rerank-flow"])
            self.assertIn("Ollama", extras["finetune-ollama-map"])

            paper_figs = render_paper_figures_bundle(lang=lang)
            self.assertEqual(len(paper_figs), len(PAPER_FIGURE_RENDERERS))
            for svg_txt in paper_figs.values():
                ET.fromstring(svg_txt)
            self.assertIn("97.0%", paper_figs["fig01-prior-pooling-signal"])
            self.assertIn("68.76%", paper_figs["fig02-lopo-retrieval-progression"])
            self.assertIn("75.1%", paper_figs["fig03-three-split-generalization"])
            self.assertIn("56.1%", paper_figs["fig06-pure-vision-knn-purity"])
            self.assertIn("75.0%", paper_figs["fig07-crossmodal-zeroshot-and-lora"])
            self.assertIn("294.5", paper_figs["fig11-pool-length-and-multiview"])
            self.assertIn("100.0%", paper_figs["fig12-m0-m7-ablation-and-constraints"])
            self.assertIn(".0002", paper_figs["fig13-kfold-seed-loco-generalization"])
            self.assertIn(".682", paper_figs["fig14-committee-robustness-and-tierc"])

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
            render_paper_figures_bundle(lang="fr")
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
            for stem, _ in DASHBOARD_EXTRA_RENDERERS:
                self.assertTrue((svg_dir / f"{stem}.svg").is_file())
                self.assertTrue((svg_dir / f"{stem}-en.svg").is_file())
            for stem, _ in PAPER_FIGURE_RENDERERS:
                self.assertTrue((svg_dir / "paper" / f"{stem}.svg").is_file())
                self.assertTrue((svg_dir / "paper" / f"{stem}-en.svg").is_file())
            content = html_path.read_text(encoding="utf-8")
            self.assertIn("Multimodal CMF", content)
            self.assertIn("63.60%", content)
            self.assertIn("68.76%", content)
            self.assertIn("Kendall τ", content)
            self.assertIn("<svg", content)


if __name__ == "__main__":
    unittest.main()
