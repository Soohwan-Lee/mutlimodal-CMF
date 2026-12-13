import json
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

from cmf.committee import (
    DEFAULT_COMMITTEE_PERSONAS,
    benchmark_committee_simulation,
    generate_devils_advocate,
    init_committee_weights,
    score_specimen_for_persona,
    select_committee_pair,
    simulate_committee_robustness,
    update_committee_weights,
)
from cmf.evidence import EvidenceCard, UNVERIFIED_MODALITIES
from cmf.webapp import create_server


def _card(sid: str, name: str, text: str, cluster: str = "", **facets: str) -> EvidenceCard:
    cat, _, seq = sid.partition(":")
    return EvidenceCard(
        specimen_id=sid,
        category=cat,
        sequence=seq,
        name=name,
        code=f"C-{sid}",
        affective_text=text,
        source_file=f"demo - {cat}.csv",
        source_row=2,
        catalog_facets={},
        input_join_status="verified_code_match",
        input_facets=facets,
        missing_fields=(),
        observation_modes=("catalog_text",),
        unverified_modalities=UNVERIFIED_MODALITIES,
        physical_cluster_id=cluster or f"cluster:{sid}",
    )


class CommitteeTests(unittest.TestCase):
    def setUp(self):
        self.cards = {
            "가전:1": _card("가전:1", "따뜻한 직물", "따뜻하고 포근한 패브릭 촉감", 외관느낌="무광", 소재유형="직물"),
            "가전:2": _card("가전:2", "차분한 금속", "은은하고 차분한 무광 아노다이징 금속", 외관느낌="무광", 소재유형="금속"),
            "뷰티:1": _card("뷰티:1", "차가운 크롬", "차가운 거울 고광택 크롬 스틸", 외관느낌="유광", 소재유형="금속"),
            "생활:1": _card("생활:1", "실용 사출", "지문과 스크래치에 강한 매끈한 플라스틱", 외관느낌="유광", 소재유형="플라스틱"),
            "가전:3": _card("가전:3", "뉴트럴 우드", "차분한 뉴트럴 베이지 원목 결", 외관느낌="무광", 소재유형="나무"),
            "생활:2": _card("생활:2", "원색 광택", "화려한 네온 오렌지 유광", 외관느낌="유광", 소재유형="플라스틱"),
        }

    def test_soft_prior_floor_bayesian_update_and_qbc_cluster_dedup(self):
        prior = init_committee_weights("따뜻한 직물 소재", ["포근"], ["차가운"])
        self.assertAlmostEqual(sum(prior.values()), 1.0, places=4)
        for weight in prior.values():
            self.assertGreaterEqual(weight, 0.08 - 1e-6)

        # Repeated preferences matching gloss_restraint should raise its posterior
        updated = update_committee_weights(
            prior,
            self.cards,
            [
                {"first_id": "가전:2", "second_id": "뷰티:1", "choice": "A"},
                {"first_id": "가전:3", "second_id": "생활:2", "choice": "A"},
            ],
        )
        self.assertGreater(
            updated["gloss_restraint"] + updated["tactile_warmth"],
            updated["metallic_precision"] * 0.5,
        )

        # Duplicate cluster check: never select two specimens sharing physical_cluster_id
        dup_cards = dict(self.cards)
        dup_cards["뷰티:99"] = _card(
            "뷰티:99",
            "가전1 복제",
            "따뜻하고 포근한 패브릭 촉감",
            cluster=self.cards["가전:1"].physical_cluster_id,
            외관느낌="무광",
            소재유형="직물",
        )
        pair = select_committee_pair(
            dup_cards, ["가전:1", "뷰티:99", "뷰티:1", "가전:2"], updated
        )
        self.assertIsNotNone(pair)
        assert pair is not None
        c1 = dup_cards[pair["first_id"]].physical_cluster_id
        c2 = dup_cards[pair["second_id"]].physical_cluster_id
        self.assertNotEqual(c1, c2)

        devils = generate_devils_advocate(
            self.cards, list(self.cards), updated, pinned_ids=["가전:1"]
        )
        self.assertIsNotNone(devils)
        assert devils is not None
        self.assertNotEqual(devils["target_specimen_id"], devils["counterexample_id"])

    def test_deterministic_simulation_on_small_catalog(self):
        # Expand catalog to >= 12 unique clusters
        sim_cards = dict(self.cards)
        for idx in range(10, 18):
            sim_cards[f"생활:{idx}"] = _card(
                f"생활:{idx}",
                f"추가시편{idx}",
                "차분한 무광 금속 표면" if idx % 2 == 0 else "따뜻한 가죽 원목 질감",
                외관느낌="무광" if idx % 2 == 0 else "유광",
                소재유형="금속" if idx % 2 == 0 else "가죽",
            )
        r1 = benchmark_committee_simulation(sim_cards, max_clicks=3, seed=7)
        r2 = benchmark_committee_simulation(sim_cards, max_clicks=3, seed=7)
        self.assertEqual(r1, r2)
        self.assertIn("hypothesis_committee", r1["policies"])
        self.assertIsNotNone(r1["policies"]["hypothesis_committee"]["by_click"]["click_3"])

    def test_webapp_hypothesis_committee_blind_lock_then_reveal(self):
        with tempfile.TemporaryDirectory() as cat_tmp, tempfile.TemporaryDirectory() as sess_tmp:
            root = Path(cat_tmp)
            header = [
                "구분", "샘플명", "샘플 코드명", "감성 언어",
                "제품 특징", "소재 기술", "적용 가능한 제품 영역", "유용정보",
            ]
            (root / "demo - 가전.csv").write_text(
                ",".join(header)
                + "\n"
                + "\n".join(
                    [
                        "1,은은한 직물,C1,따뜻하고 포근한 무광 직물,포근,직조,손잡이,",
                        "2,차가운 크롬,C2,차갑고 번쩍이는 크롬 금속,광택,도금,전면,",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            (root / "demo - 뷰티.csv").write_text(
                ",".join(header) + "\n1,실용 사출,C3,지문 방지 매끈한 사출,내구,사출,캡,\n",
                encoding="utf-8",
            )
            (root / "demo - 생활.csv").write_text(
                ",".join(header) + "\n1,차분한 금속,C4,차분하고 은은한 무광 금속,안정,아노다이징,그립,\n",
                encoding="utf-8",
            )
            (root / "demo - INPUT.csv").write_text(
                "구분,샘플명 국문,샘플고유코드,소재유형,외관느낌,표면처리\n"
                "가전,,,,,\n1,은은한 직물,c1,직물,무광,직조\n2,차가운 크롬,c2,금속,유광,도금\n"
                "뷰티,,,,,\n1,실용 사출,c3,플라스틱,유광,사출\n"
                "생활,,,,,\n1,차분한 금속,c4,금속,무광,아노다이징\n",
                encoding="utf-8",
            )
            server, _ = create_server(
                host="127.0.0.1",
                port=0,
                catalog_dir=root,
                use_workbook=False,
                sessions_dir=Path(sess_tmp),
            )
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_address[1]}"
            opener = build_opener(ProxyHandler({}))
            try:
                def call(path, method="GET", body=None):
                    data = json.dumps(body).encode("utf-8") if body is not None else None
                    req = Request(f"{base}{path}", data=data, method=method, headers={"Content-Type": "application/json"} if data else {})
                    with opener.open(req, timeout=5) as resp:
                        return json.loads(resp.read().decode("utf-8"))

                meta = call("/api/meta")
                self.assertIn("hypothesis_committee", meta["ind_conditions"])

                created = call(
                    "/api/ind/sessions",
                    method="POST",
                    body={"condition": "hypothesis_committee", "raw_brief": "따뜻하고 무광"},
                )
                sid = created["session"]["session_id"]
                searched = call(
                    f"/api/ind/sessions/{sid}/search",
                    method="POST",
                    body={"raw_brief": "따뜻하고 무광"},
                )
                # Blind-locked before 1st judgment!
                self.assertFalse(searched["committee"]["revealed"])
                self.assertEqual(searched["committee"]["weights"], {})
                self.assertIsNone(searched["committee"]["devils_advocate"])

                first_pair = searched["diagnostic_pairs"][0]
                judged = call(
                    f"/api/ind/sessions/{sid}/judge-pair",
                    method="POST",
                    body={
                        "first_id": first_pair["first_id"],
                        "second_id": first_pair["second_id"],
                        "choice": "A",
                        "reason": "더 따뜻함",
                    },
                )
                # Revealed after 1st judgment!
                self.assertTrue(judged["view"]["committee"]["revealed"])
                self.assertTrue(judged["view"]["committee"]["weights"])
                self.assertIsNotNone(judged["view"]["committee"]["devils_advocate"])
            finally:
                server.shutdown()
                server.server_close()


class CommitteeRobustnessTests(unittest.TestCase):
    def setUp(self):
        rows = [
            ("가전:1", "따뜻하고 포근한 직물 무광 표면 경도 2H Ra 1.2um", "직물", "무광"),
            ("가전:2", "차분한 정적 매트 플라스틱 저반사 광택 8GU", "플라스틱", "무광"),
            ("가전:3", "금속 알루미늄 헤어라인 정밀 아노다이징 4H", "금속", "반광"),
            ("가전:4", "지문 방어 단단한 사출 견고한 실용 표면 3H", "플라스틱", "무광"),
            ("뷰티:1", "투명 유리 반투명 진주 펄 은은한 빛 85GU", "유리", "유광"),
            ("뷰티:2", "부드러운 실리콘 탄성 밀착 반광 고무 감촉", "고무", "반광"),
            ("뷰티:3", "세라믹 스톤 거친 무광 질감 차가운 돌 마감", "세라믹", "무광"),
            ("생활:1", "내추럴 무채 뉴트럴 화이트 톤온톤 고급 무광", "플라스틱", "무광"),
            ("생활:2", "따뜻한 우드결 원목 나무 보송한 자연 질감", "목재", "무광"),
            ("생활:3", "스틸 스테인리스 번쩍 고광택 크롬 90GU", "금속", "유광"),
        ]
        self.cards = {
            sid: _card(sid, f"Sample-{sid}", txt, 외관느낌=fin, 소재유형=mat)
            for sid, txt, mat, fin in rows
        }

    def test_simulate_committee_robustness_schema_determinism_and_bounds(self):
        out_a = simulate_committee_robustness(self.cards, clicks=4, seed=2026)
        out_b = simulate_committee_robustness(self.cards, clicks=4, seed=2026)
        self.assertEqual(out_a, out_b)
        self.assertIn("Offline simulation", out_a["disclaimer"])
        self.assertEqual(out_a["cluster_count"], 10)

        expected_regimes = {
            "in_model_baseline",
            "out_of_model_unseen_persona",
            "blended_2persona",
            "preference_drift_mid_session",
            "noisy_click_20pct",
            "physical_priority_conflict",
        }
        self.assertEqual(set(out_a["regimes"].keys()), expected_regimes)
        for reg_data in out_a["regimes"].values():
            policies = reg_data["policies"]
            self.assertEqual(
                set(policies.keys()), {"single_facet", "random_pair", "hypothesis_committee"}
            )
            for metrics in policies.values():
                self.assertGreaterEqual(metrics["mean_kendall_tau"], -1.0)
                self.assertLessEqual(metrics["mean_kendall_tau"], 1.0)
                self.assertGreaterEqual(metrics["final_kendall_tau"], -1.0)
                self.assertLessEqual(metrics["final_kendall_tau"], 1.0)
                self.assertGreaterEqual(metrics["heldout_pair_accuracy"], 0.0)
                self.assertLessEqual(metrics["heldout_pair_accuracy"], 1.0)
                self.assertGreaterEqual(metrics["top3_overlap"], 0.0)
                self.assertLessEqual(metrics["top3_overlap"], 1.0)


if __name__ == "__main__":
    unittest.main()
