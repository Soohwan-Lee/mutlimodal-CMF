import base64
import importlib.util
import io
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

from cmf.adapters.finetune import (
    _partition_responses_strict,
    paired_bootstrap_significance,
)
from cmf.adapters.multimodal import (
    CMFVisualFeatureBackend,
    CachedEmbeddingIndex,
    OllamaEmbeddingBackend,
    build_embedding_ranker,
    evaluate_multimodal_catalog,
    fuse_embedding_indices,
)
from cmf.evidence import EvidenceCard, UNVERIFIED_MODALITIES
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

    @unittest.skipUnless(_HAS_TORCH, "Optional PyTorch not installed in base Python")
    def test_inject_lora_layers_respects_min_layer_by_prefix(self):
        import torch  # type: ignore[import-not-found]
        from cmf.adapters.finetune import inject_lora_layers

        class _Block(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.q_proj = torch.nn.Linear(8, 8)
                self.mlp = torch.nn.Linear(8, 8)

        class _Enc(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layers = torch.nn.ModuleList([_Block() for _ in range(4)])
                self.embedding_projection = torch.nn.Linear(8, 8)

        class _Dummy(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.language_model = _Enc()

        m = _Dummy()
        cnt = inject_lora_layers(
            m,
            torch,
            target_substrings=("q_proj", "embedding_projection"),
            min_layer_by_prefix={"language_model.layers.": 2},
            rank=2,
            alpha=4.0,
        )
        # Layers 2 and 3 q_proj (2 modules) + embedding_projection (1 module) = 3
        self.assertEqual(cnt, 3)
        self.assertFalse(hasattr(m.language_model.layers[0].q_proj, "lora_A"))
        self.assertFalse(hasattr(m.language_model.layers[1].q_proj, "lora_A"))
        self.assertTrue(hasattr(m.language_model.layers[2].q_proj, "lora_A"))
        self.assertTrue(hasattr(m.language_model.layers[3].q_proj, "lora_A"))
        self.assertTrue(hasattr(m.language_model.embedding_projection, "lora_A"))

    @unittest.skipUnless(_HAS_TORCH, "Optional PyTorch not installed in base Python")
    def test_fixed_infonce_false_negative_mask_and_fp32_lora_over_bf16(self):
        import torch  # type: ignore[import-not-found]
        from cmf.adapters.finetune import create_lora_linear_class, matryoshka_infonce_loss

        F = torch.nn.functional
        q = F.normalize(torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.05, 0.0, 0.0]]), dim=-1)
        p = F.normalize(torch.tensor([[0.99, 0.0, 0.0, 0.0], [0.98, 0.05, 0.0, 0.0]]), dim=-1)
        hard_far = F.normalize(torch.tensor([[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]), dim=-1)
        hard_close = F.normalize(torch.tensor([[0.995, 0.0, 0.0, 0.0], [0.99, 0.05, 0.0, 0.0]]), dim=-1)

        loss_masked = matryoshka_infonce_loss(torch, q, p, hard_far, dims=(4,), specimen_ids=("S1", "S1"))
        loss_unmasked = matryoshka_infonce_loss(torch, q, p, hard_far, dims=(4,), specimen_ids=("S1", "S2"))
        loss_hard = matryoshka_infonce_loss(torch, q, p, hard_close, dims=(4,), specimen_ids=("S1", "S1"))
        self.assertLess(float(loss_masked.item()), float(loss_unmasked.item()))
        self.assertGreater(float(loss_hard.item()), float(loss_masked.item()))

        LoRALinear = create_lora_linear_class(torch)
        base = torch.nn.Linear(8, 8).to(torch.bfloat16)
        lora = LoRALinear(base, rank=4, alpha=8.0)
        self.assertEqual(lora.lora_A.dtype, torch.float32)
        self.assertEqual(lora.lora_B.dtype, torch.float32)
        x = torch.randn(2, 8, dtype=torch.bfloat16)
        opt = torch.optim.SGD([lora.lora_A, lora.lora_B], lr=0.1)
        loss1 = (lora(x) ** 2).sum()
        loss1.backward()
        opt.step()
        opt.zero_grad()
        loss2 = (lora(x) ** 2).sum()
        loss2.backward()
        self.assertGreater(float(lora.lora_A.grad.abs().sum().item()), 0.0)

    def test_paired_bootstrap_significance_and_three_split_modes(self):
        same = paired_bootstrap_significance([0.4, 0.5, 0.6, 0.4, 0.5, 0.6], [0.4, 0.5, 0.6, 0.4, 0.5, 0.6], n_resamples=300)
        self.assertAlmostEqual(same["delta_mean"], 0.0)
        self.assertFalse(same["significant_05"])

        better = paired_bootstrap_significance([0.2] * 30, [0.55] * 30, n_resamples=500)
        self.assertGreater(better["delta_mean"], 0.3)
        self.assertTrue(better["significant_05"])
        self.assertLess(better["p_value"], 0.01)

        responses = [
            (f"P{p}", f"S{s}", f"text-{p}-{s}")
            for p in range(1, 11)
            for s in range(1, 11)
        ]
        sets = {f"S{s}": ("A" if s <= 5 else "B") for s in range(1, 11)}
        for mode in ("unseen_participant", "unseen_specimen", "double_unseen"):
            sp = _partition_responses_strict(responses, sets, split_mode=mode, seed=42)
            self.assertGreater(len(sp["train_rows"]), 0)
            self.assertGreater(len(sp["val_rows"]), 0)
            self.assertGreater(len(sp["test_rows"]), 0)
            if mode in ("unseen_participant", "double_unseen"):
                self.assertTrue(sp["train_parts"].isdisjoint(sp["test_parts"]))
            if mode in ("unseen_specimen", "double_unseen"):
                self.assertTrue(sp["train_specs"].isdisjoint(sp["test_specs"]))

    def test_ollama_multimodal_image_payload_and_prefix_formatting(self):
        captured: list[dict] = []

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                captured.append(payload)
                items = payload.get("input", [])
                vecs = [[1.0, 0.0, 0.0, 0.0] if isinstance(x, dict) else [0.0, 1.0, 0.0, 0.0] for x in items]
                body = json.dumps({"embeddings": vecs}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

        srv = HTTPServer(("127.0.0.1", 0), _Handler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        self.addCleanup(lambda: (srv.shutdown(), srv.server_close(), t.join(timeout=2)))

        backend = OllamaEmbeddingBackend(
            "embeddinggemma-2:440m",
            base_url=f"http://127.0.0.1:{srv.server_address[1]}",
        )
        q_vec = backend.encode_query("차분한 무광")
        _ = backend.encode_texts(["직물 시편"], is_query=False)
        img_vec = backend.encode_image_bytes(b"\x89PNG\r\n\x1a\n", caption="")
        mm_vec = backend.encode_image_bytes(b"\x89PNG\r\n\x1a\n", caption="부드러운 패브릭")

        self.assertEqual(len(q_vec), 4)
        self.assertEqual(img_vec, [1.0, 0.0, 0.0, 0.0])
        self.assertEqual(mm_vec, [1.0, 0.0, 0.0, 0.0])
        self.assertEqual(captured[0]["input"], ["task: search result | query: 차분한 무광"])
        self.assertEqual(captured[1]["input"], ["title: CMF Specimen | text: 직물 시편"])
        self.assertIn("image", captured[2]["input"][0])
        self.assertNotIn("text", captured[2]["input"][0])
        self.assertEqual(
            captured[3]["input"][0]["text"],
            "title: CMF Specimen | text: 부드러운 패브릭",
        )

    def test_evaluate_multimodal_catalog_knn_cross_modal_and_twins(self):
        def _mk(sid: str, mat: str, col: str, fin: str, cid: str) -> EvidenceCard:
            cat, _, seq = sid.partition(":")
            return EvidenceCard(
                specimen_id=sid,
                category=cat,
                sequence=seq,
                name=sid,
                code=f"C-{cid}",
                affective_text=f"{mat} {col} {fin}",
                source_file="demo.csv",
                source_row=1,
                catalog_facets={},
                input_join_status="verified_code_match",
                input_facets={"카테고리": cat, "소재유형": mat, "색상유형": col, "외관느낌": fin},
                missing_fields=(),
                observation_modes=("catalog_text",),
                unverified_modalities=(),
                physical_cluster_id=cid,
            )

        cards = {
            "가전:1": _mk("가전:1", "금속", "실버", "유광", "C1"),
            "뷰티:1": _mk("뷰티:1", "금속", "실버", "유광", "C1"),  # Duplicate twin of 가전:1
            "가전:2": _mk("가전:2", "금속", "실버", "유광", "C2"),
            "생활:1": _mk("생활:1", "직물", "베이지", "무광", "C3"),
            "생활:2": _mk("생활:2", "직물", "베이지", "무광", "C4"),
            "뷰티:2": _mk("뷰티:2", "플라스틱", "블랙", "무광", "C5"),
        }
        twin_v = [0.8 if i < 64 else (0.6 if i >= 192 else 0.0) for i in range(256)]
        metal_v = [1.0 if i < 64 else 0.0 for i in range(256)]
        fabric_v = [1.0 if 64 <= i < 128 else 0.0 for i in range(256)]
        plastic_v = [1.0 if 128 <= i < 192 else 0.0 for i in range(256)]
        vecs = {
            "가전:1": twin_v,
            "뷰티:1": twin_v,
            "가전:2": metal_v,
            "생활:1": fabric_v,
            "생활:2": fabric_v,
            "뷰티:2": plastic_v,
        }
        img_idx = CachedEmbeddingIndex(
            model_id="google/embeddinggemma-2",
            backend="embeddinggemma2",
            modality="image",
            dim=256,
            vectors=vecs,
        )
        audit = evaluate_multimodal_catalog(
            cards,
            image_indices={"eg2": img_idx},
            text_query_vectors=vecs,
            cross_modal_index_key="eg2",
            matryoshka_dims=(128, 256),
        )
        self.assertEqual(audit["clusters_total"], 5)
        self.assertEqual(audit["duplicate_clusters"], [["가전:1", "뷰티:1"]])
        self.assertEqual(audit["duplicate_twin_recovery"]["eg2"]["twin_top1"], 1.0)
        self.assertEqual(audit["vision_knn_purity"]["eg2"]["by_dim"]["256"]["facets"]["소재유형"]["top1"], 0.8)
        self.assertIsNotNone(audit["cross_modal_text_to_photo"])
        self.assertIn("256", audit["cross_modal_text_to_photo"]["by_dim"])

    def test_rag_grounding_emits_tier_c_properties_and_conflicts(self):
        from cmf.adapters.multimodal import EmbeddingGemma2Backend
        from cmf.evidence import EvidenceCard
        from cmf.properties import extract_specimen_properties
        from cmf.rag import build_multimodal_rag_grounding

        metal_warm = EvidenceCard(
            specimen_id="가전:099",
            category="가전",
            sequence="099",
            name="온감 금속 샘플",
            code="M-099",
            affective_text="따뜻하고 포근한 무광 감성의 알루미늄 샘플",
            source_file="demo.csv",
            source_row=1,
            catalog_facets={"소재 기술": "광택도는 60° 기준 85 이상 수준임. 연필 경도 2H 정도."},
            input_join_status="verified_code_match",
            input_facets={"소재1": "금속(Metals) > 알루미늄", "외관느낌": "Rubber-like"},
            missing_fields=(),
            observation_modes=("affective",),
            unverified_modalities=(),
        )
        prof = extract_specimen_properties(metal_warm)
        rag = build_multimodal_rag_grounding(
            "따뜻한 무광",
            {"representatives": [{"specimen_id": "가전:099", "score": 1.0, "card": metal_warm.to_public_dict()}]},
            cards={"가전:099": metal_warm},
            property_profiles={"가전:099": prof},
        )
        self.assertTrue(any("[C]" in line for line in rag["property_citations"]))
        self.assertTrue(any("온감 감성" in line or "고광택" in line for line in rag["conflict_alerts"]))
        self.assertEqual(rag["cited_specimens"][0]["provenance_tier"], "C_CATALOG_NARRATIVE")

        be = EmbeddingGemma2Backend(load_vision=False)
        with self.assertRaises(ValueError):
            be.encode_composed(b"fake", "따뜻한")


if __name__ == "__main__":
    unittest.main()
