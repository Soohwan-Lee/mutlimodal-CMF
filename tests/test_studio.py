from contextlib import redirect_stdout
import csv
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from cmf.studio import main


class StudioTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.catalog = Path(directory.name)
        for category, text in (("가전", "보송한 벨벳"), ("뷰티", "포근한 벨벳"), ("생활", "차가운 금속")):
            with (self.catalog / f"test - {category}.csv").open(
                "w", encoding="utf-8", newline=""
            ) as handle:
                writer = csv.writer(handle)
                writer.writerow(("구분", "샘플명", "샘플 코드명", "감성 언어"))
                writer.writerow(("1", "시편", "A", text))

    def run_studio(self, *args):
        output = StringIO()
        with redirect_stdout(output):
            self.assertEqual(main(["--catalog", str(self.catalog), *args]), 0)
        return output.getvalue()

    def test_suggestions_require_acceptance_and_can_be_compared(self):
        original = self.run_studio("individual", "보송한")
        self.assertIn("벨벳  [감성어 출처 가전:1]", original)
        self.assertIn("적용한 제안어  없음", original)
        self.assertNotIn("뷰티:1", original)

        updated = self.run_studio(
            "individual", "보송한", "--accept", "벨벳", "--compare", "가전:1", "뷰티:1"
        )
        self.assertIn("적용한 제안어  벨벳", updated)
        self.assertIn("카테고리  가전 / 뷰티", updated)
        self.assertNotIn("생활:1", updated)

    def test_interactive_rejects_invalid_choice_then_accepts(self):
        with patch("builtins.input", side_effect=["보송한", "9", "1", "1 2"]):
            output = self.run_studio("individual")
        self.assertIn("사이의 번호", output)
        self.assertIn("적용한 제안어  벨벳", output)
        self.assertIn("시편 비교", output)

    def test_group_reports_both_shortlists_without_zero_score_fillers(self):
        output = self.run_studio("group", "--member", "A=보송한", "--member", "B=차가운")
        self.assertIn("평균 점수", output)
        self.assertIn("낮은 구성원 점수 우선", output)
        self.assertIn("A 1.00, B 0.00", output)
        self.assertIn("A 0.00, B 1.00", output)
        self.assertNotIn("뷰티:1", output)


if __name__ == "__main__":
    unittest.main()
