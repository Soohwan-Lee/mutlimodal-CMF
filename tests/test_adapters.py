from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import threading
import unittest

from cmf.adapters.multimodal import (
    CachedEmbeddingIndex,
    EmbeddingGemma2Backend,
    NoOpReranker,
    OllamaEmbeddingBackend,
    TransformersEmbeddingBackend,
    check_environment,
    cosine_similarity,
    evaluate_dense_lopo,
    l2_normalize,
    parse_cache_spec,
    register_cached_ranker,
    truncate_matryoshka,
    validate_cache_path,
)
from cmf.benchmark import QueryJudgment, evaluate_catalog_benchmark
from cmf.evidence import EvidenceCard, UNVERIFIED_MODALITIES
from cmf.retrieval import CMFSearchEngine


def _card(specimen_id: str, text: str) -> EvidenceCard:
    category, _, sequence = specimen_id.partition(":")
    return EvidenceCard(
        specimen_id=specimen_id,
        category=category,
        sequence=sequence,
        name=f"시편-{specimen_id}",
        code=f"C-{specimen_id}",
        affective_text=text,
        source_file=f"demo - {category}.csv",
        source_row=2,
        catalog_facets={},
        input_join_status="verified_code_match",
        input_facets={"소재유형": "금속"},
        missing_fields=(),
        observation_modes=("catalog_text",),
        unverified_modalities=UNVERIFIED_MODALITIES,
    )


class _MockOllamaHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        return

    def do_GET(self) -> None:
        if self.path == "/api/tags":
            body = json.dumps({"models": [{"name": "nomic-embed-text:latest"}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        if self.path == "/api/embed":
            inputs = payload.get("input", [])
            vecs = []
            for text in inputs:
                t = str(text)
                if "병원" in t or "차가운" in t:
                    vecs.append([0.0, 1.0, 0.0, 0.0])
                elif "따뜻한" in t or "차분한" in t:
                    vecs.append([1.0, 0.0, 0.0, 0.0])
                else:
                    vecs.append([0.3, 0.3, 0.8, 0.0])
            body = json.dumps({"embeddings": vecs}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()


class MultimodalAdapterTests(unittest.TestCase):
    def test_vector_helpers_and_matryoshka_truncation(self):
        norm = l2_normalize([3.0, 4.0, 0.0])
        self.assertAlmostEqual(norm[0], 0.6)
        self.assertAlmostEqual(norm[1], 0.8)
        self.assertEqual(l2_normalize([0.0, 0.0]), [0.0, 0.0])

        trunc = truncate_matryoshka([3.0, 4.0, 99.0], 2)
        self.assertEqual(len(trunc), 2)
        self.assertAlmostEqual(cosine_similarity(trunc, [0.6, 0.8]), 1.0)
        with self.assertRaises(ValueError):
            truncate_matryoshka([1.0, 2.0], 4)

    def test_cache_outside_repo_boundary_and_0600_roundtrip(self):
        repo_path = Path(__file__).resolve().parents[1] / "bad-cache.json"
        with self.assertRaises(ValueError):
            validate_cache_path(repo_path)

        with tempfile.TemporaryDirectory() as tmp:
            link_path = Path(tmp) / "link.json"
            target = Path(tmp) / "real.json"
            target.write_text("{}", encoding="utf-8")
            link_path.symlink_to(target)
            with self.assertRaises(ValueError):
                validate_cache_path(link_path)

            idx = CachedEmbeddingIndex(
                model_id="google/embeddinggemma-2",
                modality="multimodal",
                dim=4,
                vectors={
                    "가전:1": [1.0, 0.0, 0.0, 0.0],
                    "가전:2": [0.0, 1.0, 0.0, 0.0],
                    "생활:1": [0.2, 0.1, 0.9, 0.0],
                },
                dataset_hash="abc123",
            )
            saved = idx.save(Path(tmp) / "gemma2.json")
            mode = stat.S_IMODE(saved.stat().st_mode)
            self.assertEqual(mode, 0o600)

            loaded = CachedEmbeddingIndex.load(saved)
            self.assertEqual(loaded.model_id, "google/embeddinggemma-2")
            self.assertEqual(loaded.modality, "multimodal")
            ranked = loaded.rank_vector([1.0, 0.0, 0.0, 0.0], matryoshka_dim=2)
            self.assertEqual(ranked[0][0], "가전:1")
            self.assertEqual(ranked[1][0], "생활:1")

    def test_ollama_mock_registration_rrf_and_benchmark(self):
        server = HTTPServer(("127.0.0.1", 0), _MockOllamaHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(lambda: (server.shutdown(), server.server_close(), thread.join(timeout=2)))
        base_url = f"http://127.0.0.1:{server.server_address[1]}"

        env = check_environment(ollama_url=base_url)
        self.assertTrue(env["ollama_reachable"])
        self.assertIn("nomic-embed-text:latest", env["ollama_models"])

        cards = {
            "가전:1": _card("가전:1", "차분하고 고급스러운 따뜻한 금속"),
            "가전:2": _card("가전:2", "차분하지만 병원 기구처럼 차가운 금속"),
            "생활:1": _card("생활:1", "보송한 직물 표면"),
        }
        engine = CMFSearchEngine(cards)
        backend = OllamaEmbeddingBackend("nomic-embed-text:latest", base_url=base_url)

        with tempfile.TemporaryDirectory() as tmp:
            vecs = backend.encode_texts([cards[sid].affective_text for sid in sorted(cards)])
            idx = CachedEmbeddingIndex(
                model_id="nomic-embed-text:latest",
                modality="text",
                dim=4,
                vectors=dict(zip(sorted(cards), vecs)),
            )
            cache_file = idx.save(Path(tmp) / "ollama.json")
            name = register_cached_ranker(
                engine,
                f"dense_ollama={cache_file}",
                ollama_url=base_url,
            )
            self.assertEqual(name, "dense_ollama")
            self.assertIn("dense_ollama", engine.available_modes())
            self.assertIn("rrf_all", engine.available_modes())

            judgments = [
                QueryJudgment(
                    query_id="Q1",
                    query="차분한 손잡이, 병원 기구처럼 차갑지 않게",
                    relevant_ids=("가전:1",),
                    avoid_ids=("가전:2",),
                )
            ]
            report = evaluate_catalog_benchmark(
                engine,
                judgments,
                modes=("raw", "dense_ollama", "rrf_all"),
            )
            self.assertEqual(report["modes"]["dense_ollama"]["top1"], 1.0)
            self.assertEqual(report["modes"]["rrf_all"]["top1"], 1.0)

    def test_parse_cache_spec_and_noop_reranker_and_missing_deps(self):
        name, p = parse_cache_spec("/tmp/gemma.json")
        self.assertEqual(name, "gemma")
        self.assertEqual(p, Path("/tmp/gemma.json"))

        reranker = NoOpReranker()
        self.assertEqual(reranker.rerank("q", [("가전:1", 0.5)], {}), [("가전:1", 0.5)])

        saved_torch = sys.modules.get("torch")
        sys.modules["torch"] = None  # type: ignore[assignment]
        try:
            gemma = EmbeddingGemma2Backend()
            with self.assertRaises(RuntimeError) as ctx:
                gemma.encode_query("따뜻한 금속")
            self.assertIn("optional dependencies", str(ctx.exception))
        finally:
            if saved_torch is None:
                sys.modules.pop("torch", None)
            else:
                sys.modules["torch"] = saved_torch

        saved_torch_2 = sys.modules.get("torch")
        sys.modules["torch"] = None  # type: ignore[assignment]
        try:
            tf = TransformersEmbeddingBackend("BAAI/bge-m3", local_files_only=True)
            with self.assertRaises(RuntimeError) as tf_ctx:
                tf.encode_query("차분한 무광")
            self.assertIn("optional dependencies", str(tf_ctx.exception))
        finally:
            if saved_torch_2 is None:
                sys.modules.pop("torch", None)
            else:
                sys.modules["torch"] = saved_torch_2

    def test_evaluate_dense_lopo_within_set_participant_held_out(self):
        responses = [
            ("P1", "S1", "따뜻한 패브릭 질감"),
            ("P1", "S2", "차가운 스틸 광택"),
            ("P2", "S1", "포근한 천 소재"),
            ("P2", "S2", "냉정한 병원 금속"),
            ("P3", "S1", "온기 있는 직물"),
            ("P3", "S2", "매끈한 병원 스테인리스"),
        ]
        specimen_sets = {"S1": "A", "S2": "A"}
        doc_vectors = {}
        for _, sid, text in responses:
            doc_vectors[text] = [1.0, 0.0] if sid == "S1" else [0.0, 1.0]
        report = evaluate_dense_lopo(
            responses,
            specimen_sets,
            doc_vectors=doc_vectors,
            model_id="mock-dense",
        )
        self.assertEqual(report["scope"], "within-set")
        self.assertEqual(report["participants"], 3)
        self.assertEqual(report["queries"], 6)
        self.assertEqual(report["set_macro"]["dense"]["top1"], 1.0)
        self.assertIn("bm25_raw", report["set_macro"])
        self.assertIn("rrf_bm25_dense", report["set_macro"])
        self.assertEqual(report["query_micro"]["dense"]["top1"], 1.0)


if __name__ == "__main__":
    unittest.main()
