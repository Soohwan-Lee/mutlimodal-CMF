import base64
import importlib.util
import io
import json
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

from cmf.adapters.multimodal import (
    CMFVisualFeatureBackend,
    CachedEmbeddingIndex,
    build_embedding_ranker,
    fuse_embedding_indices,
)
from cmf.rag import build_multimodal_rag_grounding
from cmf.webapp import create_server


_HAS_VISUAL_DEPS = (
    importlib.util.find_spec("PIL") is not None
    and importlib.util.find_spec("numpy") is not None
)
_HAS_TORCH = importlib.util.find_spec("torch") is not None


class MultimodalRagAndFinetuneTests(unittest.TestCase):
    def test_rag_grounding_citations_and_fuse_indices(self):
        search_payload = {
            "representatives": [
                {
                    "specimen_id": "가전:1",
                    "score": 1.25,
                    "constraint_check": {"status": "ok", "violated": [], "unknown": []},
                    "card": {
                        "input_join_status": "verified_code_match",
                        "observed_facets": {"카테고리": "가전", "소재유형": "직물", "외관느낌": "무광"},
                        "missing_fields": [],
                    },
                }
            ],
            "near_counterexamples": [
                {
                    "specimen_id": "뷰티:1",
                    "score": 0.9,
                    "constraint_check": {"status": "violated", "violated": ["차갑"], "unknown": []},
                    "card": {
                        "input_join_status": "verified_code_match",
                        "observed_facets": {"카테고리": "뷰티", "소재유형": "금속"},
                        "missing_fields": ["표면처리"],
                    },
                }
            ],
            "physical_check_recommended": [],
            "negation_clauses": ["차갑지 않게"],
        }
        rag = build_multimodal_rag_grounding(
            "차분하고 차갑지 않게",
            search_payload,
            visual_summary={"summary_ko": "중간 톤 · 따뜻한 색온도 · 저반사·무광 경향"},
            visual_hits=[("가전:1", 0.91)],
        )
        self.assertIn("[가전:1]", rag["evidence_summary"])
        self.assertIn("[뷰티:1]", rag["evidence_summary"])
        self.assertEqual(len(rag["visual_match_notes"]), 2)

        t_idx = CachedEmbeddingIndex(
            model_id="text-m", backend="transformers", modality="text", dim=2,
            vectors={"가전:1": [1.0, 0.0], "뷰티:1": [0.0, 1.0]},
        )
        i_idx = CachedEmbeddingIndex(
            model_id="vis-m", backend="visual_cmf", modality="image", dim=2,
            vectors={"가전:1": [0.8, 0.6], "생활:9": [1.0, 0.0]},
        )
        fused = fuse_embedding_indices(t_idx, i_idx, text_weight=0.7)
        self.assertEqual(fused.modality, "multimodal")
        self.assertEqual(fused.dim, 4)
        self.assertEqual(sorted(fused.vectors), ["가전:1"])

        class _FakeTextOnlyEncoder:
            def encode_query(self, q: str) -> list[float]:
                del q
                return [1.0, 0.0]

        mm_ranker = build_embedding_ranker(fused, _FakeTextOnlyEncoder())
        mm_hits = mm_ranker("차분한")
        self.assertEqual(len(mm_hits), 1)
        self.assertGreater(mm_hits[0][1], 0.99)

    def test_finetune_module_imports_cleanly_under_stdlib_only(self):
        import cmf.adapters.finetune as ft

        self.assertTrue(callable(ft.create_lora_linear_class))
        self.assertTrue(callable(ft.matryoshka_infonce_loss))
        repo_bad = Path(__file__).resolve().parents[1] / "bad-weights.pt"
        with self.assertRaises(ValueError):
            ft._validate_external_out(repo_bad)

    @unittest.skipUnless(_HAS_VISUAL_DEPS, "Optional Pillow/numpy not installed in base Python")
    def test_visual_backend_and_webapp_reference_photo_multimodal_search(self):
        from PIL import Image  # type: ignore[import-not-found]

        def _make_png(rgb: tuple[int, int, int]) -> bytes:
            img = Image.new("RGB", (64, 64), color=rgb)
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            return buf.getvalue()

        warm_png = _make_png((215, 160, 120))
        cool_png = _make_png((110, 150, 210))
        vis = CMFVisualFeatureBackend()
        v_warm = vis.encode_image_bytes(warm_png)
        v_cool = vis.encode_image_bytes(cool_png)
        self.assertEqual(len(v_warm), 64)
        self.assertNotEqual(v_warm, v_cool)

        with tempfile.TemporaryDirectory() as cat_tmp, tempfile.TemporaryDirectory() as sess_tmp:
            root = Path(cat_tmp)
            header = "구분,샘플명,샘플 코드명,감성 언어,제품 특징,소재 기술,적용 가능한 제품 영역,유용정보\n"
            (root / "demo - 가전.csv").write_text(
                header + "1,따뜻한 직물,C1,차분하고 따뜻한 직물,,직조,,\n2,차가운 금속,C2,차분하지만 차가운 금속,,연마,,\n",
                encoding="utf-8",
            )
            (root / "demo - 뷰티.csv").write_text(header + "1,블루 스틸,C3,차가운 금속 블루,,아노다이징,,\n", encoding="utf-8")
            (root / "demo - 생활.csv").write_text(header + "1,내추럴,C4,차분한 우드,,가공,,\n", encoding="utf-8")
            (root / "demo - INPUT.csv").write_text(
                "구분,샘플명 국문,샘플고유코드,소재유형,외관느낌,표면처리\n"
                "가전,,,,,\n1,따뜻한 직물,c1,직물,무광,직조\n2,차가운 금속,c2,금속,유광,연마\n"
                "뷰티,,,,,\n1,블루 스틸,c3,금속,유광,아노다이징\n생활,,,,,\n1,내추럴,c4,나무,무광,가공\n",
                encoding="utf-8",
            )
            vis_cache = Path(sess_tmp) / "vis.json"
            CachedEmbeddingIndex(
                model_id="cmf-visual-64d",
                backend="visual_cmf",
                modality="image",
                dim=64,
                vectors={"가전:1": v_warm, "가전:2": v_cool, "뷰티:1": v_cool, "생활:1": v_warm},
            ).save(vis_cache)

            server, _ = create_server(
                host="127.0.0.1",
                port=0,
                catalog_dir=root,
                use_workbook=False,
                sessions_dir=Path(sess_tmp),
                visual_cache=vis_cache,
            )
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_address[1]}"
            opener = build_opener(ProxyHandler({}))
            try:
                b64 = "data:image/png;base64," + base64.b64encode(warm_png).decode("ascii")
                req1 = Request(f"{base}/api/ind/sessions", data=json.dumps({"raw_brief": "차분한"}).encode("utf-8"), method="POST", headers={"Content-Type": "application/json"})
                with opener.open(req1, timeout=5) as resp:
                    created = json.loads(resp.read().decode("utf-8"))
                sid = created["session"]["session_id"]

                req2 = Request(
                    f"{base}/api/ind/sessions/{sid}/search",
                    data=json.dumps({"raw_brief": "차분한", "reference_image_b64": b64}).encode("utf-8"),
                    method="POST",
                    headers={"Content-Type": "application/json"},
                )
                with opener.open(req2, timeout=5) as resp:
                    searched = json.loads(resp.read().decode("utf-8"))
                self.assertIn("visual_hits", searched["search"])
                self.assertIn("rag_grounding", searched["search"])
                self.assertEqual(searched["search"]["visual_hits"][0]["specimen_id"] in ("가전:1", "생활:1"), True)
            finally:
                server.shutdown()
                server.server_close()

    @unittest.skipUnless(_HAS_TORCH, "Optional PyTorch not installed in base Python")
    def test_lora_and_matryoshka_loss_gradient_flow(self):
        import torch  # type: ignore[import-not-found]
        from cmf.adapters.finetune import (
            create_contrastive_adapter_class,
            inject_lora_layers,
            matryoshka_infonce_loss,
        )

        nn = torch.nn
        mod = nn.Sequential(nn.Linear(32, 32), nn.Linear(32, 32))
        replaced = inject_lora_layers(mod, torch, target_substrings=("0", "1"), rank=4, alpha=8.0)
        self.assertEqual(replaced, 2)
        q = torch.randn(4, 32)
        p = torch.randn(4, 32)
        n = torch.randn(4, 32)
        loss = matryoshka_infonce_loss(torch, mod(q), mod(p), mod(n), dims=(16, 32))
        loss.backward()
        self.assertGreater(float(loss.item()), 0.0)

        AdapterCls = create_contrastive_adapter_class(torch)
        adp = AdapterCls(32)
        out = adp(q, dim_slice=16)
        self.assertEqual(tuple(out.shape), (4, 16))


if __name__ == "__main__":
    unittest.main()
