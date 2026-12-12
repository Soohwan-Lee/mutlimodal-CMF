import csv
import tempfile
import unittest
from pathlib import Path

from cmf.ingest import audit_catalog, audit_responses, load_catalog, load_response_sets, load_responses


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        csv.writer(handle).writerows(rows)


class IngestTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    def catalog_sheet(self, category, rows):
        write_csv(
            self.directory / f"fixture - {category}.csv",
            [["구분", "샘플명", "샘플 코드명", "감성 언어"], *rows],
        )

    def test_catalog_retains_category_ids_and_reports_join_conflicts(self):
        self.catalog_sheet("가전", [["001", "샘플 A (Sample A)", " Ａ ", "반짝임\n광택"]])
        self.catalog_sheet("뷰티", [["001", "샘플 B", "", "매끈한"], ["002", "샘플 D", "D", "따뜻한"]])
        self.catalog_sheet("생활", [["001", "샘플 C", "C", "거친"]])
        write_csv(
            self.directory / "fixture - INPUT.csv",
            [
                ["구분", "샘플명 국문", "샘플고유코드"],
                ["가전", "", ""],
                ["001", "샘플 A", "a"],
                ["뷰티", "", ""],
                ["001", "샘플 B", ""],
                ["생활", "", ""],
                ["001", "샘플 C", "Z"],
                ["003", "샘플 E", "E"],
            ],
        )
        self.assertEqual(
            load_catalog(self.directory),
            {"가전:001": "반짝임\n광택", "뷰티:001": "매끈한", "뷰티:002": "따뜻한", "생활:001": "거친"},
        )
        self.assertEqual(
            audit_catalog(self.directory),
            {
                "catalog_specimens": 4,
                "input_specimens": 4,
                "paired_category_sequences": 3,
                "catalog_only": 1,
                "input_only": 1,
                "pairs_with_matching_codes": 1,
                "pairs_with_conflicting_codes": 1,
                "pairs_with_missing_codes": 1,
                "pairs_with_matching_name_prefixes": 3,
            },
        )

    def test_catalog_rejects_duplicate_category_sequence(self):
        row = ["001", "예시", "ABC", "거친"]
        self.catalog_sheet("가전", [row, row])
        with self.assertRaisesRegex(ValueError, "duplicate specimen sequence"):
            load_catalog(self.directory)

    def test_response_loader_and_metadata_audit(self):
        path = self.directory / "responses_long.csv"
        metadata = self.directory / "specimen_meta.csv"
        write_csv(
            path,
            [
                ["participant_id", "specimen_id", "text", "set", "specimen_name", "specimen_label"],
                [" P1 ", "01", " 부드럽고, 따뜻함 ", "group-a", "A", "A1"],
                ["P2", "01", "거침", "group-a", "A", "A2"],
                ["P2", "02", "차가움", "group-b", "B", "B1"],
            ],
        )
        write_csv(metadata, [["specimen_id", "specimen_name", "specimen_label"], ["01", "A", "A1"]])
        self.assertEqual(
            load_responses(path),
            [("P1", "01", "부드럽고, 따뜻함"), ("P2", "01", "거침"), ("P2", "02", "차가움")],
        )
        self.assertEqual(load_response_sets(path), {"01": "group-a", "02": "group-b"})
        self.assertEqual(
            audit_responses(path, metadata),
            {
                "responses": 3,
                "participants": 2,
                "response_specimens": 2,
                "metadata_specimens": 1,
                "paired_specimen_ids": 1,
                "response_only_specimens": 1,
                "metadata_only_specimens": 0,
                "responses_with_matching_metadata": 1,
            },
        )

    def test_responses_reject_duplicate_pairs_and_invalid_sets(self):
        path = self.directory / "responses_long.csv"
        header = ["participant_id", "specimen_id", "text", "set"]
        row = ["P1", "01", "부드러운", "group-a"]
        write_csv(path, [header, row, row])
        with self.assertRaisesRegex(ValueError, "duplicate participant and specimen"):
            load_responses(path)

        write_csv(path, [header, row, ["P2", "01", "거친", "group-b"]])
        with self.assertRaisesRegex(ValueError, "conflicting specimen set"):
            load_response_sets(path)
