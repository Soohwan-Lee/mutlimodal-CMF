from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from cmf.evidence import EvidenceCard, UNVERIFIED_MODALITIES
from cmf.gallery import Card, Section, build_blind_photo_sections, write_gallery
from cmf.studio import main
from cmf.workbook import VerifiedImageRef


class GalleryTests(unittest.TestCase):
    def test_output_escapes_text_and_includes_only_visible_image(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "sheet.html"
            write_gallery(
                output,
                "<script>제목</script>",
                [("근거", 'A & "B"')],
                [Section("후보", [Card("가전:1", "0.50", highlight="<구성원>")])],
                {"가전:1": ("image/png", b"visible"), "가전:2": ("image/png", b"private")},
            )
            page = output.read_text(encoding="utf-8")
            self.assertIn("&lt;script&gt;제목&lt;/script&gt;", page)
            self.assertIn("A &amp; &quot;B&quot;", page)
            self.assertIn("data:image/png;base64,dmlzaWJsZQ==", page)
            self.assertNotIn("cHJpdmF0ZQ==", page)
            self.assertIn("&lt;구성원&gt;", page)
            self.assertIn("Content-Security-Policy", page)

    def test_output_refuses_checkout_and_never_overwrites(self):
        arguments = ("제목", [], [], {})
        with self.assertRaisesRegex(ValueError, "저장소 밖"):
            write_gallery(Path(__file__).parent / "gallery-should-not-exist.html", *arguments)
        with TemporaryDirectory() as directory:
            output = Path(directory) / "existing.html"
            output.write_text("keep", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                write_gallery(output, *arguments)
            self.assertEqual(output.read_text(encoding="utf-8"), "keep")

    def test_cli_limits_images_to_the_selected_comparison_pair(self):
        catalog = {"가전:1": "벨벳", "뷰티:1": "벨벳", "생활:1": "벨벳"}
        with TemporaryDirectory() as directory:
            output = Path(directory) / "sheet.html"
            with (
                patch("cmf.studio.load_catalog", return_value=catalog),
                patch("cmf.studio.workbook.load_images", return_value={}) as load_images,
                redirect_stdout(StringIO()),
            ):
                result = main([
                    "individual", "벨벳", "--compare", "가전:1", "뷰티:1",
                    "--html", str(output), "--workbook", "local.xlsx",
                ])
            self.assertEqual(result, 0)
            load_images.assert_called_once_with(Path("local.xlsx"), catalog, {"가전:1", "뷰티:1"})
            page = output.read_text(encoding="utf-8")
            self.assertIn("가전:1", page)
            self.assertIn("뷰티:1", page)
            self.assertNotIn("생활:1", page)

    def test_blind_photo_sections_exclude_catalog_text_and_dedupe_twins(self):
        def _mk(sid: str, secret_text: str, cid: str) -> EvidenceCard:
            cat, _, seq = sid.partition(":")
            return EvidenceCard(
                specimen_id=sid,
                category=cat,
                sequence=seq,
                name=f"비밀소재명-{sid}",
                code=f"SECRET-{sid}",
                affective_text=secret_text,
                source_file="demo.csv",
                source_row=2,
                catalog_facets={"제품 특징": "비밀특징"},
                input_join_status="verified_code_match",
                input_facets={"소재유형": "비밀금속"},
                missing_fields=(),
                observation_modes=("catalog_text", "verified_workbook_photo"),
                unverified_modalities=UNVERIFIED_MODALITIES,
                image_ref=VerifiedImageRef(sid, "xl/media/image1.png", "image/png", "abc", 10, "wb.xlsx"),
                physical_cluster_id=cid,
            )

        cards = {
            "가전:001": _mk("가전:001", "절대노출금지감성문장A", "CL-1"),
            "뷰티:002": _mk("뷰티:002", "절대노출금지감성문장B", "CL-1"),
            "생활:003": _mk("생활:003", "절대노출금지감성문장C", "CL-2"),
        }
        sections, selected = build_blind_photo_sections(cards, deduplicate_clusters=True)
        self.assertEqual(selected, {"가전:001", "생활:003"})
        with TemporaryDirectory() as directory:
            out = Path(directory) / "blind.html"
            write_gallery(
                out,
                "블라인드 시트",
                [("모드", "블라인드")],
                sections,
                {"가전:001": ("image/png", b"img1"), "생활:003": ("image/png", b"img3")},
            )
            html = out.read_text(encoding="utf-8")
            self.assertIn("가전:001", html)
            self.assertIn("생활:003", html)
            self.assertIn("동일 실물 ID: 뷰티:002", html)
            self.assertNotIn("절대노출금지감성문장", html)
            self.assertNotIn("비밀소재명", html)
            self.assertNotIn("비밀금속", html)
