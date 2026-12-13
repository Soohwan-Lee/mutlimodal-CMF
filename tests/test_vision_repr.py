"""Tests for Stage 3 deterministic multi-view CMF image representation extraction."""

import importlib.util
import io
import unittest

from cmf.adapters.vision_repr import extract_cmf_image_views, extract_color_histogram


HAS_PIL = importlib.util.find_spec("PIL") is not None and importlib.util.find_spec("numpy") is not None


class VisionReprTests(unittest.TestCase):
    def test_module_imports_cleanly_under_stdlib_only(self) -> None:
        import cmf.adapters.vision_repr as vr

        self.assertTrue(callable(vr.extract_cmf_image_views))
        self.assertTrue(callable(vr.extract_color_histogram))

    @unittest.skipUnless(HAS_PIL, "Optional Pillow/numpy not installed in base Python")
    def test_deterministic_views_foreground_crop_and_luminance(self) -> None:
        from PIL import Image, ImageDraw
        import numpy as np

        img = Image.new("RGB", (120, 120), (240, 240, 240))
        draw = ImageDraw.Draw(img)
        draw.rectangle([28, 30, 92, 90], fill=(160, 70, 50))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        raw_bytes = buf.getvalue()

        views = extract_cmf_image_views(raw_bytes)
        self.assertEqual(views["global"].size, (120, 120))
        self.assertTrue(views["foreground_used_mask"])
        fw, fh = views["foreground"].size
        self.assertLess(fw, 110)
        self.assertGreaterEqual(fw, 60)
        self.assertEqual(views["center_crop"].size, (72, 72))
        self.assertEqual(len(views["texture_patches"]), 4)

        lum_arr = np.asarray(views["luminance_only"])
        self.assertEqual(lum_arr.shape[2], 3)
        self.assertTrue(np.array_equal(lum_arr[:, :, 0], lum_arr[:, :, 1]))
        self.assertTrue(np.array_equal(lum_arr[:, :, 1], lum_arr[:, :, 2]))

        hist = extract_color_histogram(raw_bytes)
        self.assertEqual(len(hist), 24)
        norm_sq = sum(x * x for x in hist)
        self.assertAlmostEqual(norm_sq, 1.0, places=4)


if __name__ == "__main__":
    unittest.main()
