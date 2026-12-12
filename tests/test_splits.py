import csv
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from cmf.splits import build_catalog_splits, build_manifest, build_response_splits
from tests.test_workbook import ART_NS, DRAWING_NS, MAIN_NS, REL_NS, relationships


def _write_csv(path: Path, rows: list[list[str]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        csv.writer(handle).writerows(rows)


def _write_shared_image_workbook(path: Path, png_bytes: bytes) -> None:
    with ZipFile(path, "w") as archive:
        archive.writestr(
            "xl/workbook.xml",
            f'<workbook xmlns="{MAIN_NS}" xmlns:r="{REL_NS}"><sheets>'
            '<sheet name="가전" r:id="s1"/><sheet name="생활" r:id="s2"/></sheets></workbook>',
        )
        archive.writestr(
            "xl/_rels/workbook.xml.rels",
            relationships(
                ("s1", "worksheet", "worksheets/s1.xml"),
                ("s2", "worksheet", "worksheets/s2.xml"),
            ),
        )
        for idx, text in ((1, "사진1"), (2, "사진2")):
            archive.writestr(
                f"xl/worksheets/s{idx}.xml",
                f'<worksheet xmlns="{MAIN_NS}" xmlns:r="{REL_NS}"><sheetData>'
                f'<row r="2"><c r="A2"><v>1</v></c><c r="E2" t="inlineStr"><is><t>{text}</t></is></c></row>'
                f'</sheetData><drawing r:id="d1"/></worksheet>',
            )
            archive.writestr(
                f"xl/worksheets/_rels/s{idx}.xml.rels",
                relationships(("d1", "drawing", f"../drawings/d{idx}.xml")),
            )
            archive.writestr(
                f"xl/drawings/d{idx}.xml",
                f'<wsDr xmlns="{DRAWING_NS}" xmlns:r="{REL_NS}" xmlns:a="{ART_NS}">'
                '<oneCellAnchor><from><row>1</row><col>1</col></from>'
                '<pic><blipFill><a:blip r:embed="pic"/></blipFill></pic></oneCellAnchor></wsDr>',
            )
            archive.writestr(
                f"xl/drawings/_rels/d{idx}.xml.rels",
                relationships(("pic", "image", "../media/shared.png")),
            )
        archive.writestr("xl/media/shared.png", png_bytes)


class SplitsTests(unittest.TestCase):
    def test_response_splits_are_deterministic_and_stratified_without_overlap(self):
        responses = []
        specimen_sets = {}
        for set_id, offset in (("A", 0), ("B", 10)):
            for p_idx in range(1, 6):
                pid = f"{set_id}-P{p_idx}"
                for s_idx in range(1, 6):
                    sid = f"S{offset + s_idx:02d}"
                    specimen_sets[sid] = set_id
                    responses.append((pid, sid, f"감성어 {set_id} {s_idx}"))

        first = build_response_splits(responses, specimen_sets, seed=42)
        second = build_response_splits(responses, specimen_sets, seed=42)
        self.assertEqual(first, second)

        p_splits = first["participant_splits"]
        s_splits = first["specimen_splits"]
        self.assertEqual(len(p_splits), 10)
        self.assertEqual(len(s_splits), 10)
        for set_id in ("A", "B"):
            self.assertEqual(
                set(first["summary"]["participants_by_set"][set_id].keys()),
                {"train", "val", "test"},
            )
            self.assertEqual(sum(first["summary"]["participants_by_set"][set_id].values()), 5)
            self.assertEqual(sum(first["summary"]["specimens_by_set"][set_id].values()), 5)

    def test_catalog_splits_cluster_shared_codes_and_images_and_ignore_empty_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_csv(
                root / "demo - 가전.csv",
                [
                    ["구분", "샘플명", "샘플 코드명", "감성 언어"],
                    ["1", "사진공유1", "UNIQ-1", "사진1"],
                    ["2", "금속1", "CODE-X", "차가운 금속"],
                    ["3", "무코드1", "", "부드러운"],
                ],
            )
            _write_csv(
                root / "demo - 뷰티.csv",
                [
                    ["구분", "샘플명", "샘플 코드명", "감성 언어"],
                    ["1", "금속2", "code-x", "차분한 금속"],
                    ["2", "무코드2", "", "거친"],
                ],
            )
            _write_csv(
                root / "demo - 생활.csv",
                [
                    ["구분", "샘플명", "샘플 코드명", "감성 언어"],
                    ["1", "사진공유2", "UNIQ-2", "사진2"],
                    ["2", "단독", "UNIQ-3", "매트"],
                ],
            )

            no_wb = build_catalog_splits(root, seed=42)
            self.assertEqual(no_wb["multi_specimen_clusters"], [["가전:2", "뷰티:1"]])
            self.assertEqual(no_wb["cluster_count"], 6)

            workbook = root / "demo.xlsx"
            _write_shared_image_workbook(workbook, b"\x89PNG\r\n\x1a\nshared-image")
            with_wb = build_catalog_splits(root, workbook_path=workbook, seed=42)
            self.assertEqual(with_wb["verified_images"], 2)
            self.assertEqual(
                with_wb["multi_specimen_clusters"],
                [["가전:1", "생활:1"], ["가전:2", "뷰티:1"]],
            )
            self.assertEqual(with_wb["cluster_count"], 5)
            self.assertEqual(
                with_wb["specimen_splits"]["가전:1"],
                with_wb["specimen_splits"]["생활:1"],
            )
            self.assertEqual(
                with_wb["specimen_splits"]["가전:2"],
                with_wb["specimen_splits"]["뷰티:1"],
            )

    def test_manifest_never_leaks_absolute_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            sample = Path(tmp) / "responses.csv"
            sample.write_text("a,b,c\n", encoding="utf-8")
            manifest = build_manifest(
                files={"responses": sample, "missing": Path(tmp) / "missing.csv"},
                method_config={"scope": "within-set"},
            )
            self.assertEqual(manifest["file_sha256"]["responses"]["filename"], "responses.csv")
            self.assertNotIn("missing", manifest["file_sha256"])
            self.assertNotIn(str(tmp), str(manifest))


if __name__ == "__main__":
    unittest.main()
