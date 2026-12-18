import csv
import json
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import ProxyHandler, Request, build_opener

from cmf.webapp import create_server
from tests.test_workbook import write_fixture


def _write_csv(path: Path, rows: list[list[str]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        csv.writer(handle).writerows(rows)


class WebAppTests(unittest.TestCase):
    def setUp(self):
        self.catalog_tmp = tempfile.TemporaryDirectory()
        self.sessions_tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.catalog_tmp.cleanup)
        self.addCleanup(self.sessions_tmp.cleanup)

        root = Path(self.catalog_tmp.name)
        header = [
            "구분", "샘플명", "샘플 코드명", "감성 언어",
            "제품 특징", "소재 기술", "적용 가능한 제품 영역", "디자이너 입장에서 유용한 추가 서술 정보 제안",
        ]
        _write_csv(
            root / "demo - 가전.csv",
            [
                header,
                ["1", "은은한 금속", "C-100", "예시", "견고함", "아노다이징", "손잡이", ""],
                ["2", "차분한 유광", "C-200", "차분하고 은은한 유광 금속", "광택", "도장", "전면", ""],
            ],
        )
        _write_csv(
            root / "demo - 뷰티.csv",
            [
                header,
                ["1", "차가운 무광", "C-300", "차분하지만 차가운 무광 금속", "경량", "사출", "캡", ""],
            ],
        )
        _write_csv(
            root / "demo - 생활.csv",
            [
                header,
                ["1", "따뜻한 직물", "C-400", "차분하고 보송한 직물 표면", "포근함", "직조", "그립", ""],
            ],
        )
        _write_csv(
            root / "demo - INPUT.csv",
            [
                ["구분", "샘플명 국문", "샘플고유코드", "소재유형", "외관느낌", "표면처리"],
                ["가전", "", "", "", "", ""],
                ["1", "은은한 금속", "c-100", "금속", "무광", "아노다이징"],
                ["2", "차분한 유광", "c-200", "금속", "유광", "아노다이징"],
                ["뷰티", "", "", "", "", ""],
                ["1", "차가운 무광", "c-300", "금속", "무광", "블라스팅"],
                ["생활", "", "", "", "", ""],
                ["1", "따뜻한 직물", "c-400", "직물", "무광", "직조"],
            ],
        )

        self.png_bytes = b"\x89PNG\r\n\x1a\nweb-test-image"
        workbook = root / "demo.xlsx"
        write_fixture(workbook, inline=True, image=self.png_bytes, media_name="a.png", image_rows=(2,))

        self.server, self.context = create_server(
            host="127.0.0.1",
            port=0,
            catalog_dir=root,
            workbook_path=workbook,
            sessions_dir=Path(self.sessions_tmp.name),
        )
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self._stop_server)
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.opener = build_opener(ProxyHandler({}))

    def _stop_server(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def _request(self, path: str, *, method: str = "GET", body: dict | None = None, headers: dict | None = None):
        data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
        req_headers = dict(headers or {})
        if data is not None:
            req_headers["Content-Type"] = "application/json"
        req = Request(f"{self.base_url}{path}", data=data, method=method, headers=req_headers)
        with self.opener.open(req, timeout=5) as resp:
            raw = resp.read()
            ctype = resp.headers.get("Content-Type", "")
            return resp.status, dict(resp.headers), json.loads(raw.decode("utf-8")) if "application/json" in ctype else raw

    def test_static_security_headers_and_image_streaming(self):
        status, headers, html = self._request("/")
        self.assertEqual(status, 200)
        self.assertEqual(headers["X-Content-Type-Options"], "nosniff")
        self.assertEqual(headers["Referrer-Policy"], "no-referrer")
        self.assertIn("default-src 'self'", headers["Content-Security-Policy"])
        self.assertIn(b"CMF", html)

        # Participant editions share the studio page; the bundled font is served locally.
        for edition in ("/personal", "/team"):
            status, _, page = self._request(edition)
            self.assertEqual(status, 200)
            self.assertEqual(page, html)
        status, headers, font = self._request("/static/fonts/PretendardVariable.woff2")
        self.assertEqual(status, 200)
        self.assertEqual(headers["Content-Type"], "font/woff2")
        self.assertEqual(font[:4], b"wOF2")

        with self.assertRaises(HTTPError) as ctx:
            self._request("/static/../webapp.py")
        self.assertEqual(ctx.exception.code, 404)

        _, _, meta = self._request("/api/meta")
        self.assertEqual(meta["catalog_specimens"], 4)
        self.assertEqual(meta["verified_photos"], 1)
        self.assertEqual(meta["verified_input_joins"], 4)

        img_path = f"/api/image/{quote('가전:1', safe='')}"
        status, img_headers, payload = self._request(img_path)
        self.assertEqual(status, 200)
        self.assertEqual(payload, self.png_bytes)

        with self.assertRaises(HTTPError) as not_mod:
            self._request(img_path, headers={"If-None-Match": img_headers["ETag"]})
        self.assertEqual(not_mod.exception.code, 304)

    def test_individual_end_to_end_flow(self):
        status, _, created = self._request(
            "/api/ind/sessions",
            method="POST",
            body={"condition": "diagnostic_pair", "retrieval_mode": "rrf_metadata", "raw_brief": "차분한 금속"},
        )
        self.assertEqual(status, 201)
        sid = created["session"]["session_id"]
        self.assertIn("latency_ms", created["search"])
        self.assertTrue(created["search"]["candidates"])
        self.assertTrue(created["diagnostic_pairs"])
        _, _, sess_list = self._request("/api/ind/sessions")
        self.assertTrue(any(item["session_id"] == sid for item in sess_list["sessions"]))

        # Pin then undo
        _, _, pinned = self._request(
            f"/api/ind/sessions/{sid}/action",
            method="POST",
            body={"action": "pin", "specimen_id": "가전:2", "reason": "은은한 유광"},
        )
        self.assertEqual(pinned["session"]["pinned_ids"], ["가전:2"])
        _, _, undone = self._request(f"/api/ind/sessions/{sid}/undo", method="POST", body={})
        self.assertTrue(undone["undone"])
        self.assertEqual(undone["view"]["session"]["pinned_ids"], [])

        # Judge pair (hypothesis gated until after choice), then edit hypothesis
        _, _, judged = self._request(
            f"/api/ind/sessions/{sid}/judge-pair",
            method="POST",
            body={
                "first_id": "가전:2",
                "second_id": "뷰티:1",
                "choice": "A",
                "reason": "차가운 느낌 제외",
                "visual_focus_point": {"side": "A", "x": 0.4, "y": 0.6},
            },
        )
        jid = judged["judgment"]["judgment_id"]
        self.assertEqual(judged["judgment"]["visual_focus_point"], {"side": "A", "x": 0.4, "y": 0.6})
        self.assertTrue(judged["judgment"]["hypothesis_revealed_after_choice"])
        self.assertEqual(judged["judgment"]["hypothesis_status"], "ai_proposed")

        self._request(
            f"/api/ind/sessions/{sid}/reflection",
            method="POST",
            body={"reflection_type": "restored", "note": "초기 의도를 정확히 언어화"},
        )
        ann_status, _, ann = self._request(
            "/api/annotations",
            method="POST",
            body={"query": "따뜻한 직물 질감", "relevant_ids": ["생활:1"], "avoid_ids": ["뷰티:1"]},
        )
        self.assertEqual(ann_status, 201)
        self.assertTrue(ann["query_id"].startswith("Q-"))

        _, _, reviewed = self._request(
            f"/api/ind/sessions/{sid}/hypothesis",
            method="POST",
            body={"judgment_id": jid, "status": "user_edited", "edited_hypothesis": "온기 있는 금속 선호"},
        )
        self.assertEqual(reviewed["judgment"]["hypothesis_status"], "user_edited")

        # Transfer check
        _, _, tgen = self._request(
            f"/api/ind/sessions/{sid}/transfer",
            method="POST",
            body={"action": "generate", "count": 2},
        )
        tid = tgen["session"]["transfer_trials"][0]["trial_id"]
        for role in ("self", "partner"):
            _, _, tdone = self._request(
                f"/api/ind/sessions/{sid}/transfer",
                method="POST",
                body={"action": "judge", "trial_id": tid, "actor_role": role, "choice": "A"},
            )
        self.assertEqual(tdone["transfer_metrics"]["self_partner_agreement"], 1.0)

        # Exports & M2 JSONL log check
        _, _, md_bytes = self._request(f"/api/ind/sessions/{sid}/export?format=md")
        self.assertIn("온기 있는 금속 선호", md_bytes.decode("utf-8"))
        events_file = Path(self.sessions_tmp.name) / f"ind_{sid}.events.jsonl"
        self.assertTrue(events_file.is_file())
        self.assertGreaterEqual(len(events_file.read_text(encoding="utf-8").splitlines()), 5)

    def test_group_blind_privacy_reveal_rules_and_transfer(self):
        status, _, created = self._request(
            "/api/grp/sessions",
            method="POST",
            body={
                "project_brief": "차분한 손잡이",
                "required_constraints": ["차가운 인상 회피"],
                "members": [
                    {"member_id": "M1", "display_name": "디자이너 A", "role": "CMF"},
                    {"member_id": "M2", "display_name": "디자이너 B", "role": "ID"},
                ],
            },
        )
        self.assertEqual(status, 201)
        sid = created["session_id"]

        # M1 submits privately
        self._request(
            f"/api/grp/sessions/{sid}/submit",
            method="POST",
            body={
                "member_id": "M1",
                "brief_text": "차분하고 은은한 금속 표면",
                "project_fit_picks": ["가전:2"],
                "reasons": {"가전:2": "차분한 유광"},
                "peer_predictions": {"M2": {"predicted_picks": ["가전:2"], "confidence": 0.9}},
            },
        )
        # Before reveal, M2 cannot inspect M1's submission
        _, _, m2_pre = self._request(f"/api/grp/sessions/{sid}?viewer=M2")
        self.assertFalse(m2_pre["revealed"])
        self.assertEqual(m2_pre["submitted_members"], ["M1"])
        self.assertEqual(m2_pre["submissions"], {})

        # M2 submits & simultaneous reveal runs
        self._request(
            f"/api/grp/sessions/{sid}/submit",
            method="POST",
            body={
                "member_id": "M2",
                "brief_text": "차분하고 은은한 금속 질감",
                "project_fit_picks": ["뷰티:1"],
                "reasons": {"뷰티:1": "무광이라 안정적"},
                "peer_predictions": {"M1": {"predicted_picks": ["가전:2"], "confidence": 1.0}},
            },
        )
        _, _, revealed = self._request(f"/api/grp/sessions/{sid}/reveal", method="POST", body={})
        self.assertTrue(revealed["revealed"])
        self.assertEqual(revealed["diagnosis_items"][0]["divergence_type"], "same_words_different_picks")
        self.assertAlmostEqual(revealed["peer_prediction_metrics"]["hit_rate"], 0.5)

        diag_id = revealed["diagnosis_items"][0]["diagnosis_id"]
        self._request(
            f"/api/grp/sessions/{sid}/confirm-diagnosis",
            method="POST",
            body={"diagnosis_id": diag_id, "member_id": "M1", "status": "user_approved", "note": "확인"},
        )

        # Draft from diagnosis then approve explicit rule to surface rule-breakers
        _, _, drafted = self._request(
            f"/api/grp/sessions/{sid}/rules",
            method="POST",
            body={"action": "draft_from_diagnosis", "diagnosis_id": diag_id},
        )
        self.assertEqual(drafted["rules"][0]["status"], "ai_draft")

        _, _, approved = self._request(
            f"/api/grp/sessions/{sid}/rules",
            method="POST",
            body={
                "action": "upsert",
                "rule_id": drafted["rules"][0]["rule_id"],
                "scope": "손잡이",
                "statement": "무광 금속 우선, 차가운 인상 제외",
                "include_keywords": ["무광", "금속"],
                "exclude_keywords": ["차가운"],
                "positive_ids": ["가전:1"],
                "status": "team_approved",
                "author": "M1",
            },
        )
        self.assertTrue(
            any(b["specimen_id"] == "뷰티:1" for b in approved["rule_evaluation"]["rule_breakers"])
        )

        # Independent transfer evaluation (blind until reveal_transfer)
        _, _, tgen = self._request(
            f"/api/grp/sessions/{sid}/transfer",
            method="POST",
            body={"action": "generate", "count": 2},
        )
        tid = tgen["transfer_trials"][0]["trial_id"]
        self._request(
            f"/api/grp/sessions/{sid}/transfer",
            method="POST",
            body={"action": "judge", "trial_id": tid, "member_id": "M1", "decision": "accept", "constraints_met": True},
        )
        _, _, blind_m2 = self._request(f"/api/grp/sessions/{sid}?viewer=M2")
        self.assertFalse(blind_m2["transfer_revealed"])
        self.assertEqual(blind_m2["transfer_trials"][0]["judgments"], {})
        self.assertIsNone(blind_m2["transfer_metrics"]["pairwise_agreement_rate"])

        self._request(
            f"/api/grp/sessions/{sid}/transfer",
            method="POST",
            body={"action": "judge", "trial_id": tid, "member_id": "M2", "decision": "accept", "constraints_met": True},
        )
        _, _, tdone = self._request(
            f"/api/grp/sessions/{sid}/transfer",
            method="POST",
            body={"action": "reveal_transfer"},
        )
        self.assertEqual(tdone["transfer_metrics"]["pairwise_agreement_rate"], 1.0)

        _, _, pq = self._request(
            f"/api/grp/sessions/{sid}/physical-check",
            method="POST",
            body={"specimen_id": "뷰티:1", "reason": "실물 냉감 확인", "actor_id": "M1"},
        )
        self.assertEqual(len(pq["physical_check_queue"]), 1)
        _, _, grp_list = self._request("/api/grp/sessions")
        self.assertTrue(any(item["session_id"] == sid for item in grp_list["sessions"]))

        _, _, md_bytes = self._request(f"/api/grp/sessions/{sid}/export?format=md")
        self.assertIn("뷰티:1", md_bytes.decode("utf-8"))

    def test_study_lock_hypothesis_filter_and_member_token_isolation(self):
        self.context.study_lock = True
        _, _, meta = self._request("/api/meta")
        self.assertTrue(meta["study_lock"])

        _, _, created = self._request(
            "/api/ind/sessions",
            method="POST",
            body={"condition": "diagnostic_pair", "retrieval_mode": "raw", "raw_brief": "차분한 금속"},
        )
        sid = created["session"]["session_id"]
        self.assertTrue(created["session"]["study_locked"])

        with self.assertRaises(HTTPError) as locked_err:
            self._request(
                f"/api/ind/sessions/{sid}/search",
                method="POST",
                body={"raw_brief": "차분한 금속", "condition": "list"},
            )
        self.assertEqual(locked_err.exception.code, 400)

        # Judge pair returns differing_facets & refreshes search; apply_pair_facet sets filters
        _, _, judged = self._request(
            f"/api/ind/sessions/{sid}/judge-pair",
            method="POST",
            body={"first_id": "가전:1", "second_id": "가전:2", "choice": "A", "reason": "무광 선호"},
        )
        self.assertIn("외관느낌", judged["judgment"]["differing_facets"])
        self.assertIsNotNone(judged["view"]["search"])

        _, _, applied = self._request(
            f"/api/ind/sessions/{sid}/action",
            method="POST",
            body={"action": "apply_pair_facet", "facet": "외관느낌", "keep_value": "무광", "avoid_value": "유광"},
        )
        self.assertEqual(applied["session"]["keep_facets"], {"외관느낌": "무광"})
        self.assertEqual(applied["session"]["avoid_facets"], {"외관느낌": "유광"})
        self.context.study_lock = False

        # Multi-device member token isolation in Track B
        _, _, grp = self._request(
            "/api/grp/sessions",
            method="POST",
            body={
                "project_brief": "손잡이",
                "members": [
                    {"member_id": "M1", "display_name": "A"},
                    {"member_id": "M2", "display_name": "B"},
                ],
            },
        )
        gsid = grp["session_id"]
        m1_tok = grp["member_tokens"]["M1"]
        m2_tok = grp["member_tokens"]["M2"]

        self._request(
            f"/api/grp/sessions/{gsid}/submit",
            method="POST",
            headers={"X-CMF-Token": m1_tok},
            body={"member_id": "M1", "brief_text": "무광", "project_fit_picks": ["가전:1"]},
        )
        # Member token locks viewer_id regardless of ?viewer= param and hides tokens
        _, _, m2_view = self._request(
            f"/api/grp/sessions/{gsid}?viewer=M1", headers={"X-CMF-Token": m2_tok}
        )
        self.assertEqual(m2_view["auth_role"], "member")
        self.assertEqual(m2_view["viewer_id"], "M2")
        self.assertNotIn("member_tokens", m2_view)
        self.assertEqual(m2_view["submissions"], {})

        # Cross-member submit and facilitator-only reveal return 403
        with self.assertRaises(HTTPError) as impersonate_err:
            self._request(
                f"/api/grp/sessions/{gsid}/submit",
                method="POST",
                headers={"X-CMF-Token": m2_tok},
                body={"member_id": "M1", "brief_text": "위조", "project_fit_picks": ["가전:2"]},
            )
        self.assertEqual(impersonate_err.exception.code, 403)

        self._request(
            f"/api/grp/sessions/{gsid}/submit",
            method="POST",
            headers={"X-CMF-Token": m2_tok},
            body={"member_id": "M2", "brief_text": "유광", "project_fit_picks": ["가전:2"]},
        )
        with self.assertRaises(HTTPError) as reveal_err:
            self._request(
                f"/api/grp/sessions/{gsid}/reveal",
                method="POST",
                headers={"X-CMF-Token": m2_tok},
                body={},
            )
        self.assertEqual(reveal_err.exception.code, 403)

    def test_cached_ranker_wires_semantic_encoder_and_503_guard(self):
        from cmf.adapters.multimodal import CachedEmbeddingIndex
        from cmf.webapp import build_context

        cache_path = Path(self.sessions_tmp.name) / "mock-bge.json"
        CachedEmbeddingIndex(
            model_id="BAAI/bge-m3",
            backend="transformers",
            modality="text",
            dim=2,
            vectors={"가전:1": [1.0, 0.0], "가전:2": [0.0, 1.0], "뷰티:1": [0.7, 0.7]},
        ).save(cache_path)

        ctx = build_context(
            Path(self.catalog_tmp.name),
            workbook_path=None,
            sessions_dir=Path(self.sessions_tmp.name) / "sessions_dense",
            embedding_caches=(f"bge={cache_path}",),
        )
        self.assertIn("bge", ctx.engine.available_modes())
        self.assertIn("rrf_all", ctx.engine.available_modes())
        self.assertEqual(ctx.semantic_encoder_model, "BAAI/bge-m3")
        self.assertIsNotNone(ctx.text_encoder)
        self.assertEqual(ctx.physical_clusters, 4)

        # Registering a failing external ranker returns 503 JSON instead of 500
        def _broken_ranker(_query: str):
            raise RuntimeError("External backend unavailable")

        self.context.engine.register_ranker("broken", _broken_ranker)
        _, _, created = self._request(
            "/api/ind/sessions",
            method="POST",
            body={"condition": "diagnostic_pair", "retrieval_mode": "raw", "raw_brief": "테스트"},
        )
        sid = created["session"]["session_id"]
        with self.assertRaises(HTTPError) as err:
            self._request(
                f"/api/ind/sessions/{sid}/search",
                method="POST",
                body={"raw_brief": "테스트", "retrieval_mode": "broken"},
            )
        self.assertEqual(err.exception.code, 503)

    def test_stage5_reference_photo_persistence_visual_union_properties_and_csp(self):
        import base64
        from cmf.adapters.multimodal import CachedEmbeddingIndex

        class _MockVisualBackend:
            def describe_image_bytes(self, _raw: bytes) -> dict[str, object]:
                return {"summary_ko": "테스트 차분 무광 시각 특징"}

            def encode_image_bytes(self, _raw: bytes) -> list[float]:
                return [1.0, 0.0]

        class _MockComposedBackend:
            def encode_composed(self, _raw: bytes, _text: str) -> list[float]:
                return [1.0, 0.0]

        self.context.visual_index = CachedEmbeddingIndex(
            model_id="mock-vis",
            modality="image",
            dim=2,
            vectors={"뷰티:1": [1.0, 0.0], "가전:1": [0.0, 1.0], "가전:2": [0.0, 1.0], "생활:1": [0.1, 0.9]},
        )
        self.context.visual_backend = _MockVisualBackend()
        self.context.composed_backend = _MockComposedBackend()
        self.context.active_visual_label = "mock-vis"

        _, _, meta = self._request("/api/meta")
        self.assertTrue(meta["visual_search_ready"])
        self.assertTrue(meta["composed_search_ready"])

        _, _, created = self._request(
            "/api/ind/sessions",
            method="POST",
            body={"condition": "diagnostic_pair", "retrieval_mode": "raw", "raw_brief": "따뜻한 직물"},
        )
        sid = created["session"]["session_id"]
        b64_img = "data:image/png;base64," + base64.b64encode(self.png_bytes).decode("ascii")

        # 1) Search with text ("따뜻한 직물" -> matches 생활:1 only) + photo pointing at 뷰티:1
        _, _, s1 = self._request(
            f"/api/ind/sessions/{sid}/search",
            method="POST",
            body={"raw_brief": "따뜻한 직물", "top": 4, "reference_image_b64": b64_img},
        )
        sr1 = s1["search"]
        self.assertTrue(sr1["has_persisted_reference_image"])
        self.assertTrue(sr1["composed_active"])
        by_id = {c["specimen_id"]: c for c in sr1["candidates"]}
        self.assertIn("뷰티:1", by_id)
        self.assertTrue(
            "visual" in by_id["뷰티:1"]["union_sources"] or "composed" in by_id["뷰티:1"]["union_sources"]
        )
        self.assertIn("property_profile", by_id["뷰티:1"])
        self.assertIn("cross_modal_conflicts", by_id["뷰티:1"])

        # 2) Facet action WITHOUT re-uploading photo keeps persisted reference photo active
        _, _, act_res = self._request(
            f"/api/ind/sessions/{sid}/action",
            method="POST",
            body={"action": "set_keep_facet", "facet": "외관느낌", "value": "무광"},
        )
        self.assertTrue(act_res["search"]["has_persisted_reference_image"])
        self.assertTrue(act_res["session"]["has_reference_image"])

        # 3) Explicit clear_reference_image drops server-side session photo
        _, _, s3 = self._request(
            f"/api/ind/sessions/{sid}/search",
            method="POST",
            body={"raw_brief": "따뜻한 직물", "clear_reference_image": True, "top": 4},
        )
        self.assertFalse(s3["search"]["has_persisted_reference_image"])
        self.assertFalse(s3["session"]["has_reference_image"])

        # 4) Strict CSP check on served HTML + JS
        _, _, spec_detail = self._request(f"/api/specimens/{quote('뷰티:1', safe='')}")
        self.assertIn("property_profile", spec_detail)
        self.assertIn("cross_modal_conflicts", spec_detail)
        _, _, raw_html = self._request("/")
        index_html = raw_html.decode("utf-8")
        self.assertNotIn("http://", index_html)
        self.assertNotIn("https://", index_html)
        self.assertNotRegex(index_html, r"\bon[a-z]+\s*=")


class Stage6HoldoutWebAppTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        self.catalog_dir = root / "catalog"
        self.sessions_dir = root / "sessions"
        self.catalog_dir.mkdir(parents=True, exist_ok=True)
        self.sessions_dir.mkdir(parents=True, exist_ok=True)

        rows_by_cat = {
            "가전": [
                ("1", "가전시편1", "CD-TWIN", "유니크트윈질감 따뜻한 무광 금속", "무광", "금속", "Solid"),
                ("2", "가전시편2", "CD-G2", "차분한 유광 금속 표면", "유광", "금속", "Solid"),
                ("3", "가전시편3", "CD-G3", "보송한 반광 고무 감촉", "반광", "고무", "Solid"),
                ("4", "가전시편4", "CD-G4", "매트한 세라믹 질감", "무광", "세라믹", "Solid"),
            ],
            "뷰티": [
                ("1", "뷰티시편1", "CD-B1", "차가운 유광 유리 느낌", "유광", "유리", "Clear"),
                ("2", "뷰티시편2", "CD-B2", "은은한 펄 반광 케이스", "반광", "플라스틱", "Pearl"),
                ("3", "뷰티시편3", "CD-B3", "부드러운 실리콘 무광", "무광", "실리콘", "Solid"),
                ("4", "뷰티시편4", "CD-TWIN", "유니크트윈질감 뷰티 복제 시편", "무광", "금속", "Solid"),
            ],
            "생활": [
                ("1", "생활시편1", "CD-L1", "포근한 패브릭 직물 표면", "무광", "직물", "Solid"),
                ("2", "생활시편2", "CD-L2", "자연스러운 우드결 반광", "반광", "목재", "Wood"),
                ("3", "생활시편3", "CD-L3", "단단한 아노다이징 금속", "반광", "금속", "Solid"),
                ("4", "생활시편4", "CD-L4", "담백한 스톤 무광 마감", "무광", "석재", "Solid"),
            ],
        }
        import csv

        for cat, rows in rows_by_cat.items():
            path = self.catalog_dir / f"demo - {cat}.csv"
            with path.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["구분", "샘플명", "샘플 코드명", "감성 언어", "외관느낌", "소재유형", "색상유형"])
                for seq, name, code, text, fin, mat, col in rows:
                    writer.writerow([seq, name, code, text, fin, mat, col])

        with (self.catalog_dir / "demo - INPUT.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["구분", "샘플명 국문", "샘플고유코드", "소재유형", "외관느낌", "색상유형"])
            for cat, rows in rows_by_cat.items():
                writer.writerow([cat, "", "", "", "", ""])
                for seq, name, code, _txt, fin, mat, col in rows:
                    writer.writerow([seq, name, code, mat, fin, col])

        from cmf.webapp import create_server

        self.server, self.context = create_server(
            host="127.0.0.1",
            port=0,
            catalog_dir=self.catalog_dir,
            use_workbook=False,
            sessions_dir=self.sessions_dir,
            study_lock=True,
        )
        import urllib.request as urllib_request

        self.base_url = f"http://127.0.0.1:{self.server.server_port}"
        self.opener = urllib_request.build_opener(urllib_request.ProxyHandler({}))
        self._urllib_request = urllib_request
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=3)
        self.temp_dir.cleanup()

    def _req(self, path: str, *, method: str = "GET", body: dict | None = None):
        data = None if body is None else json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = self._urllib_request.Request(
            f"{self.base_url}{path}", data=data, method=method, headers=headers
        )
        with self.opener.open(req) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def test_study_lock_blocks_reserved_holdout_and_isolates_twins_on_transfer(self):
        status, ind_payload = self._req(
            "/api/ind/sessions",
            method="POST",
            body={"condition": "diagnostic_pair", "raw_brief": "유니크트윈질감 차분한 무광"},
        )
        self.assertEqual(status, 201)
        ind = ind_payload["session"]
        sid = ind["session_id"]
        reserved = set(ind["reserved_transfer_cluster_ids"])
        self.assertEqual(len(reserved), 3)

        twin_cid = self.context.cards["가전:1"].physical_cluster_id
        self.assertEqual(twin_cid, self.context.cards["뷰티:4"].physical_cluster_id)

        _, search_payload = self._req(
            f"/api/ind/sessions/{sid}/search",
            method="POST",
            body={"query": "유니크트윈질감 따뜻한 무광 금속", "top_k": 5},
        )
        search_res = search_payload["search"]
        for group_key in ("candidates", "representatives", "near_counterexamples"):
            for item in search_res.get(group_key, ()):
                cid = self.context.cards[item["specimen_id"]].physical_cluster_id
                self.assertNotIn(cid, reserved)

        _, refreshed = self._req(f"/api/ind/sessions/{sid}")
        exposed_before_transfer = set(refreshed["session"]["exposed_cluster_ids"])
        self.assertGreaterEqual(len(exposed_before_transfer), 1)
        if twin_cid not in reserved:
            self.assertIn(twin_cid, exposed_before_transfer)

        _, after_transfer = self._req(
            f"/api/ind/sessions/{sid}/transfer",
            method="POST",
            body={"action": "generate", "count": 2},
        )
        ind_trials = after_transfer["session"]["transfer_trials"]
        self.assertGreaterEqual(len(ind_trials), 1)
        for trial in ind_trials:
            for end in ("first_id", "second_id"):
                cid = self.context.cards[trial[end]].physical_cluster_id
                self.assertNotIn(cid, exposed_before_transfer)

        # Group flow: submit + reveal + transfer excludes submitted/revealed & twin clusters
        _, grp = self._req(
            "/api/grp/sessions",
            method="POST",
            body={
                "project_brief": "유니크트윈질감 금속 기준",
                "members": [
                    {"member_id": "M1", "role": "CMF"},
                    {"member_id": "M2", "role": "ID"},
                ],
            },
        )
        gid = grp["session_id"]
        self._req(
            f"/api/grp/sessions/{gid}/submit",
            method="POST",
            body={"member_id": "M1", "brief_text": "금속", "project_fit_picks": ["가전:1"]},
        )
        self._req(
            f"/api/grp/sessions/{gid}/submit",
            method="POST",
            body={"member_id": "M2", "brief_text": "직물", "project_fit_picks": ["생활:1"]},
        )
        _, grp_revealed = self._req(f"/api/grp/sessions/{gid}/reveal", method="POST", body={})
        grp_exposed = set(grp_revealed["exposed_cluster_ids"])
        self.assertIn(twin_cid, grp_exposed)

        _, grp_transfer = self._req(
            f"/api/grp/sessions/{gid}/transfer",
            method="POST",
            body={"action": "generate", "count": 3},
        )
        self.assertGreaterEqual(len(grp_transfer["transfer_trials"]), 1)
        for trial in grp_transfer["transfer_trials"]:
            spec_id = trial["specimen_id"]
            self.assertNotIn(spec_id, {"가전:1", "뷰티:4", "생활:1"})
            self.assertNotIn(self.context.cards[spec_id].physical_cluster_id, grp_exposed)

    def test_blind_collect_page_and_text_free_api(self):
        with self.opener.open(f"{self.base_url}/collect") as resp:
            html_body = resp.read().decode("utf-8")
            self.assertEqual(resp.status, 200)
            self.assertIn("CMF 블라인드 질의 수집", html_body)
            self.assertIn("Content-Security-Policy", dict(resp.headers.items()))

        status, blind = self._req("/api/blind-specimens?dedupe=1")
        self.assertEqual(status, 200)
        self.assertGreaterEqual(blind["total"], 1)
        for item in blind["specimens"]:
            self.assertNotIn("affective_text", item)
            self.assertNotIn("name", item)
            self.assertNotIn("observed_facets", item)
            self.assertIn("specimen_id", item)

        st_post, saved = self._req(
            "/api/annotations",
            method="POST",
            body={
                "query": "이 시편보다 광택을 낮추고 결을 곱게",
                "relevant_ids": ["가전:1"],
                "avoid_ids": ["생활:1"],
                "actor_id": "designer-test",
                "notes": "type=cir; anchor=가전:2",
            },
        )
        self.assertEqual(st_post, 201)
        st_sum, summary = self._req("/api/annotations/summary")
        self.assertEqual(st_sum, 200)
        self.assertEqual(summary["total"], 1)
        self.assertEqual(summary["by_type"]["cir"], 1)
        self.assertIn(saved["query_id"], summary["recent_query_ids"])
        self.assertNotIn("광택을 낮추고", json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    unittest.main()
