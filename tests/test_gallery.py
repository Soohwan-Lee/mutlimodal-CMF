from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from cmf.gallery import Card, Section, write_gallery
from cmf.studio import main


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
