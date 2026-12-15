import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from cmf.explainers import EXPLAINERS, main, render_explainers_bundle


class ExplainerFigureTests(unittest.TestCase):
    def test_every_explainer_is_wellformed_and_self_contained(self):
        for lang in ("ko", "en"):
            bundle = render_explainers_bundle(lang=lang)
            self.assertEqual(set(bundle), set(EXPLAINERS))
            for stem, svg in bundle.items():
                root = ET.fromstring(svg)
                self.assertTrue(root.tag.endswith("svg"), stem)
                self.assertNotIn("http://", svg.replace("http://www.w3.org/2000/svg", ""), stem)
                self.assertNotIn("https://", svg, stem)
                self.assertNotIn("<script", svg, stem)

    def test_language_variants_differ(self):
        ko = render_explainers_bundle(lang="ko")
        en = render_explainers_bundle(lang="en")
        for stem in EXPLAINERS:
            self.assertNotEqual(ko[stem], en[stem], stem)
        self.assertIn("스캐폴딩", ko["explain-02-how"])
        self.assertIn("Scaffolding", en["explain-02-how"])

    def test_rejects_unknown_language(self):
        with self.assertRaises(ValueError):
            render_explainers_bundle(lang="fr")

    def test_cli_writes_both_languages(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(main(["--svg-dir", tmp]), 0)
            names = sorted(p.name for p in Path(tmp).glob("*.svg"))
            self.assertEqual(len(names), 2 * len(EXPLAINERS))
            self.assertIn("explain-01-problem.svg", names)
            self.assertIn("explain-01-problem-en.svg", names)


if __name__ == "__main__":
    unittest.main()
