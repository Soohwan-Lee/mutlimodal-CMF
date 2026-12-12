import csv
import tempfile
import unittest
from pathlib import Path

from cmf.evidence import load_evidence_cards
from cmf.workbook import index_verified_images, read_image_bytes
from tests.test_workbook import write_fixture


def _write_csv(path: Path, rows: list[list[str]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        csv.writer(handle).writerows(rows)


class EvidenceTests(unittest.TestCase):
    def test_evidence_cards_isolate_unverified_input_joins_and_index_workbook_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cat_header = [
                "구분", "샘플명", "샘플 코드명", "감성 언어",
                "제품 특징", "소재 기술", "적용 가능한 제품 영역", "디자이너 입장에서 유용한 추가 서술 정보 제안",
            ]
            _write_csv(
                root / "demo - 가전.csv",
                [
                    cat_header,
                    ["1", "유광 금속", "C-100", "예시", "견고함", "아노다이징", "가전 전면", ""],
                    ["2", "무광 수지", "C-200", "차분한 무광", "", "", "", ""],
                ],
            )
            _write_csv(
                root / "demo - 뷰티.csv",
                [
                    cat_header,
                    ["1", "빈코드 시편", "", "따뜻한 촉감", "가벼움", "사출", "용기 캡", ""],
                ],
            )
            _write_csv(
                root / "demo - 생활.csv",
                [
                    cat_header,
                    ["1", "미매칭 시편", "C-400", "매끄러운 표면", "내수성", "코팅", "생활 손잡이", ""],
                ],
            )
            _write_csv(
                root / "demo - INPUT.csv",
                [
                    ["구분", "샘플명 국문", "샘플고유코드", "소재유형", "외관느낌", "표면처리"],
                    ["가전", "", "", "", "", ""],
                    ["1", "유광 금속", "c-100", "금속", "은은한 유광", "아노다이징"],
                    ["2", "무광 수지", "WRONG-CODE", "플라스틱", "무광", "블라스팅"],
                    ["뷰티", "", "", "", "", ""],
                    ["1", "빈코드 시편", "", "플라스틱", "소프트 터치", "코팅"],
                ],
            )

            png_bytes = b"\x89PNG\r\n\x1a\nverified-sample"
            workbook = root / "demo.xlsx"
            write_fixture(workbook, inline=True, image=png_bytes, media_name="s1.png", image_rows=(2,))

            cards = load_evidence_cards(root, workbook_path=workbook)
            self.assertEqual(len(cards), 4)

            c1 = cards["가전:1"]
            self.assertEqual(c1.input_join_status, "verified_code_match")
            self.assertEqual(c1.input_facets["소재유형"], "금속")
            self.assertEqual(c1.input_facets["외관느낌"], "은은한 유광")
            self.assertEqual(c1.observation_modes, ("catalog_text", "workbook_photo"))
            self.assertIsNotNone(c1.image_ref)
            assert c1.image_ref is not None
            self.assertEqual(read_image_bytes(workbook, c1.image_ref.target), png_bytes)

            c2 = cards["가전:2"]
            self.assertEqual(c2.input_join_status, "code_conflict")
            self.assertEqual(c2.input_facets, {})
            self.assertIn("INPUT 메타데이터(코드 상충)", c2.missing_fields)

            c3 = cards["뷰티:1"]
            self.assertEqual(c3.input_join_status, "code_missing")
            self.assertEqual(c3.input_facets, {})
            self.assertIn("INPUT 메타데이터(코드 누락)", c3.missing_fields)

            c4 = cards["생활:1"]
            self.assertEqual(c4.input_join_status, "unmatched")
            self.assertEqual(c4.input_facets, {})
            self.assertIn("INPUT 메타데이터(미연결)", c4.missing_fields)

            refs = index_verified_images(workbook, {"가전:1": "예시"})
            self.assertEqual(list(refs), ["가전:1"])
            with self.assertRaises(ValueError):
                read_image_bytes(workbook, "xl/workbook.xml")

    def test_load_evidence_cards_clusters_duplicate_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cat_header = [
                "구분", "샘플명", "샘플 코드명", "감성 언어",
                "제품 특징", "소재 기술", "적용 가능한 제품 영역", "디자이너 입장에서 유용한 추가 서술 정보 제안",
            ]
            _write_csv(root / "demo - 가전.csv", [cat_header, ["1", "금속 A", "DUP-10", "차분한 금속", "", "", "", ""]])
            _write_csv(root / "demo - 뷰티.csv", [cat_header, ["1", "금속 B", "dup-10", "차분한 금속", "", "", "", ""]])
            _write_csv(root / "demo - 생활.csv", [cat_header, ["1", "직물 C", "UNIQ-1", "따뜻한 직물", "", "", "", ""]])
            cards = load_evidence_cards(root)
            self.assertEqual(cards["가전:1"].physical_cluster_id, "가전:1")
            self.assertEqual(cards["뷰티:1"].physical_cluster_id, "가전:1")
            self.assertEqual(cards["생활:1"].physical_cluster_id, "생활:1")


if __name__ == "__main__":
    unittest.main()
