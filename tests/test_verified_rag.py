import unittest
from pathlib import Path

from cmf.adapters.verified_rag import (
    OllamaMultimodalVLMClient,
    _validate_outside_repo,
    apply_verifier_gate,
    audit_rag_claims,
    synthesize_verified_multimodal_rag,
)
from cmf.evidence import EvidenceCard, UNVERIFIED_MODALITIES
from cmf.properties import extract_specimen_properties


def _card(
    sid: str,
    text: str,
    *,
    mat1: str = "금속(Metals) > Aluminum",
    app: str = "Brushed",
    tech: str = "",
) -> EvidenceCard:
    cat, _, seq = sid.partition(":")
    return EvidenceCard(
        specimen_id=sid,
        category=cat,
        sequence=seq,
        name=f"시편-{sid}",
        code=f"CD-{sid}",
        affective_text=text,
        source_file="demo.csv",
        source_row=2,
        catalog_facets={"소재 기술": tech} if tech else {},
        input_join_status="verified_code_match",
        input_facets={
            "소재1": mat1,
            "소재유형": "단일",
            "외관느낌": app,
            "색상유형": "Solid",
            "표면처리": "아노다이징",
        },
        missing_fields=(),
        observation_modes=("catalog_text",),
        unverified_modalities=UNVERIFIED_MODALITIES,
    )


class _StubVLM:
    model = "stub-local-vlm"

    def __init__(self, reply: str) -> None:
        self._reply = reply

    def generate(self, **_kwargs: object) -> str:
        return self._reply


class VerifiedRagTests(unittest.TestCase):
    def test_loopback_and_repo_boundary_guards(self):
        with self.assertRaisesRegex(ValueError, "loopback"):
            OllamaMultimodalVLMClient("gemma4:e4b", base_url="https://example.com:11434")
        with self.assertRaisesRegex(ValueError, "outside this repository"):
            _validate_outside_repo(Path(__file__).parent / "inside-repo.json")

    def test_audit_and_verifier_gate_block_phantom_tactile_and_fabricated_numbers(self):
        cards = {
            "가전:011": _card(
                "가전:011",
                "따뜻하고 포근한 인상의 미세 헤어라인 표면 마감",
                mat1="금속(Metals) > Aluminum",
                app="Brushed",
                tech="표면 연필경도 3H 하드코팅 적용",
            ),
            "생활:026": _card(
                "생활:026",
                "차분한 매트 질감의 플라스틱 케이스",
                mat1="플라스틱(Plastics) > ABS",
                app="Rubber-like",
            ),
        }
        profiles = {sid: extract_specimen_properties(c) for sid, c in cards.items()}

        hallucinated = (
            "[가전:011] 손에 쥐었을 때 매우 따뜻한 감촉과 말랑한 촉감이 확정적이며 광택도 12 GU와 연필경도 3H를 보증합니다. "
            "[뷰티:999] 존재하지 않는 시편은 완벽한 그립감을 제공합니다."
        )
        pre = audit_rag_claims(
            hallucinated,
            allowed_sids=["가전:011", "생활:026"],
            rep_sids=["가전:011", "생활:026"],
            cards=cards,
            property_profiles=profiles,
        )
        self.assertTrue(pre["has_phantom_citation"])
        self.assertTrue(pre["has_unverified_tactile_overclaim"])
        self.assertTrue(pre["has_fabricated_numeric_property"])
        self.assertFalse(pre["is_fully_compliant"])

        gated = apply_verifier_gate(
            hallucinated,
            query="따뜻한 금속 손잡이",
            allowed_sids=["가전:011", "생활:026"],
            rep_sids=["가전:011", "생활:026"],
            counter_sids=[],
            cards=cards,
            property_profiles=profiles,
        )
        post = gated["post_gate_audit"]
        self.assertNotIn("뷰티:999", gated["gated_text"])
        self.assertNotIn("12 GU", gated["gated_text"])
        self.assertIn("3H", gated["gated_text"])
        self.assertIn("[추정·C]", gated["gated_text"])
        self.assertFalse(post["has_phantom_citation"])
        self.assertFalse(post["has_unverified_tactile_overclaim"])
        self.assertFalse(post["has_numeric_violation"])
        self.assertEqual(post["representative_citation_recall"], 1.0)
        self.assertEqual(post["mandatory_alert_recall"], 1.0)
        self.assertTrue(post["is_fully_compliant"])

    def test_synthesize_verified_multimodal_rag_enriches_grounding_payload(self):
        cards = {
            "가전:011": _card("가전:011", "은은한 헤어라인 금속 표면"),
        }
        profiles = {sid: extract_specimen_properties(c) for sid, c in cards.items()}
        search_payload = {
            "representatives": [{"specimen_id": "가전:011", "score": 0.91, "card": cards["가전:011"].to_public_dict()}],
            "near_counterexamples": [],
            "physical_check_recommended": [],
            "negation_clauses": [],
        }
        stub = _StubVLM("[가전:011] 만지면 부드러운 촉감이 느껴지며 광택도 9 GU입니다.")
        enriched = synthesize_verified_multimodal_rag(
            "은은한 금속",
            search_payload,
            cards=cards,
            property_profiles=profiles,
            vlm_client=stub,  # type: ignore[arg-type]
        )
        self.assertTrue(enriched["vlm_synthesis"]["active"])
        self.assertTrue(enriched["vlm_synthesis"]["post_gate_audit"]["is_fully_compliant"])
        self.assertIn("[가전:011]", enriched["evidence_summary"])

    def test_byte_token_recovery_query_echo_and_sentence_scoped_alerts(self):
        cards = {
            "가전:015": _card(
                "가전:015",
                "따뜻하고 포근한 인상의 매트 블랙 알루미늄 마감",
                mat1="금속(Metals) > Aluminum",
                app="Brushed",
                tech="광택도 1.0 GU 저광 마감",
            ),
            "가전:022": _card(
                "가전:022",
                "차분한 금속 마감",
                mat1="금속(Metals) > Aluminum",
                app="Metallic",
            ),
        }
        profiles = {sid: extract_specimen_properties(c) for sid, c in cards.items()}
        raw = (
            "[가전:015] 요청하신 '광택 수치 10 GU 미만의 매트 블랙'에 근접하며 광택도 1.0 GU[추정·C]이나 금속 기재 냉감 확인이 필요합니다. "
            "[가전:022] 요청하신 조건과는 거리가 <0xEB><0xA9><0x89>니다. "
            "전반적으로 두 시편 모두 시각적 비교 후 실물 확인을 권장합니다."
        )
        pre = audit_rag_claims(
            raw,
            allowed_sids=["가전:015", "가전:022"],
            rep_sids=["가전:015", "가전:022"],
            cards=cards,
            property_profiles=profiles,
            query="광택 수치 10 GU 미만의 매트 블랙",
        )
        self.assertTrue(pre["has_corrupted_byte_token"])
        self.assertFalse(pre["has_fabricated_numeric_property"])

        gated = apply_verifier_gate(
            raw,
            query="광택 수치 10 GU 미만의 매트 블랙",
            allowed_sids=["가전:015", "가전:022"],
            rep_sids=["가전:015", "가전:022"],
            counter_sids=[],
            cards=cards,
            property_profiles=profiles,
            has_negation=False,
        )
        self.assertIn("멉니다", gated["gated_text"])
        self.assertIn("10 GU 미만", gated["gated_text"])
        self.assertIn("[가전:015], [가전:022] 전반적으로", gated["gated_text"])
        self.assertTrue(gated["post_gate_audit"]["is_fully_compliant"])


if __name__ == "__main__":
    unittest.main()
