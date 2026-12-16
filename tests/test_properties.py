"""Tests for stdlib-only provenance-graded physical property engine."""

import unittest

from cmf.evidence import EvidenceCard
from cmf.properties import (
    _gloss_agreement,
    classify_gloss_prose,
    classify_gloss_registry,
    compute_property_similarity,
    detect_cross_modal_conflicts,
    extract_specimen_properties,
    parse_property_query,
    score_property_compatibility,
)


def _card(
    sid: str,
    *,
    aff: str,
    mat: str = "플라스틱(Plastics) > ABS",
    app: str = "Matte",
    proc: str = "사출성형",
    tech: str = "",
    verified: bool = True,
) -> EvidenceCard:
    return EvidenceCard(
        specimen_id=sid,
        category="가전",
        sequence="001",
        name=sid,
        code=sid,
        affective_text=aff,
        source_file="test.csv",
        source_row=1,
        catalog_facets={"소재 기술": tech} if tech else {},
        input_join_status="verified_code_match" if verified else "conflict",
        input_facets={
            "소재유형": "단일소재",
            "소재1": mat,
            "외관느낌": app,
            "색상유형": "Solid",
            "기술공정1": proc,
        }
        if verified
        else {},
        missing_fields=(),
        observation_modes=("affective",),
        unverified_modalities=(),
    )


class PropertiesEngineTests(unittest.TestCase):
    def test_narrative_extraction_enforces_tier_c_on_hedged_prose(self) -> None:
        c = _card(
            "가전:001",
            aff="은은한 금속 느낌과 매끈한 표면",
            mat="금속(Metals) > 알루미늄",
            app="Rubber-like",
            tech="광택도는 60° 기준 85 이상 수준임. 표면의 미세 거칠기(Ra 약 0.4~0.8 ㎛)와 연필 경도 2H~3H 수준, 열전도율은 약 160~170 W/m·K.",
        )
        prof = extract_specimen_properties(c)
        self.assertEqual(prof.material_family, "금속(Metals)")
        self.assertEqual(prof.measurements["gloss_gu"].tier, "C_CATALOG_NARRATIVE")
        self.assertEqual(prof.measurements["gloss_gu"].band, "glossy")
        self.assertEqual(prof.measurements["roughness_ra_um"].value_min, 0.4)
        self.assertEqual(prof.measurements["roughness_ra_um"].value_max, 0.8)
        self.assertEqual(prof.measurements["pencil_hardness"].band, "medium")
        self.assertEqual(prof.measurements["thermal_w_mk"].band, "conductive")

    def test_query_parsing_and_compatibility_and_conflicts(self) -> None:
        metal_warm = _card(
            "가전:002",
            aff="따뜻하고 부드러운 무광 인상을 주는 금속 샘플",
            mat="금속(Metals) > 알루미늄",
            app="Rubber-like",
            tech="광택도는 60° 기준 85 이상 수준임.",
        )
        prof = extract_specimen_properties(metal_warm)
        conflicts = detect_cross_modal_conflicts(metal_warm, prof)
        codes = {c["code"] for c in conflicts}
        self.assertIn("warm_affective_vs_metal_substrate", codes)
        self.assertIn("matte_label_vs_high_gloss_narrative", codes)
        self.assertIn("soft_visual_vs_rigid_substrate", codes)
        self.assertIn("narrative_c_no_lab_tier_a", codes)

        q = parse_property_query("무광 플라스틱 소재, 금속처럼 차갑지 않게")
        compat = score_property_compatibility(q, prof)
        self.assertEqual(compat["status"], "violated")
        self.assertLessEqual(compat["score"], 0.25)

    def test_property_similarity_symmetry_and_order(self) -> None:
        p1 = extract_specimen_properties(_card("S1", aff="a", mat="플라스틱(Plastics) > ABS", app="Matte"))
        p2 = extract_specimen_properties(_card("S2", aff="b", mat="플라스틱(Plastics) > PC", app="Matte"))
        p3 = extract_specimen_properties(_card("S3", aff="c", mat="금속(Metals) > SUS", app="Glossy", proc="아노다이징"))
        s12 = compute_property_similarity(p1, p2)
        s13 = compute_property_similarity(p1, p3)
        self.assertAlmostEqual(s12, compute_property_similarity(p2, p1))
        self.assertGreater(s12, s13)

    def test_korean_surface_noun_and_simile_do_not_misclassify_fabric(self) -> None:
        q1 = parse_property_query("매끈한 표면의 차분한 무광 플라스틱")
        self.assertEqual(q1["desired_materials"], ["플라스틱(Plastics)"])
        self.assertNotIn("섬유(Fabric)", q1["desired_materials"])
        self.assertEqual(q1["gloss_level"], "matte")

        q2 = parse_property_query("따뜻한 우드 느낌의 플라스틱 사출 표면")
        plastic = extract_specimen_properties(_card("P1", aff="우드 느낌", mat="플라스틱(Plastics) > ABS", app="Wood-like"))
        compat = score_property_compatibility(q2, plastic)
        self.assertNotIn("천연재료(Naturals)", q2["desired_materials"])
        self.assertEqual(compat["status"], "satisfied")

    def test_long_multi_rater_prose_perceptual_similes_do_not_force_substrate_veto(self) -> None:
        essay = (
            "나무의 결 같은 인상과 금속 브러쉬 텍스처가 어우러져 있고, 멀리서 보면 석재 모양이나 "
            "대리석을 만지듯이 매끈하며 전체적으로 차분하고 세련된 감성을 전달하는 고급 복합 소재임."
        )
        q = parse_property_query(essay)
        self.assertEqual(q["desired_materials"], [])
        self.assertNotIn("천연재료(Naturals)", q["desired_materials"])
        self.assertNotIn("금속(Metals)", q["desired_materials"])

    def test_gloss_prose_classification_respects_negation_and_matte_compounds(self) -> None:
        self.assertEqual(classify_gloss_prose("고광택 표면이 선명함"), "gloss_only")
        self.assertEqual(classify_gloss_prose("번들거리지 않는 매트한 표면"), "matte_only")
        self.assertEqual(classify_gloss_prose("무광택의 부드러운 촉감"), "matte_only")
        self.assertEqual(classify_gloss_prose("유광이 아닌 차분한 느낌"), "none")
        self.assertEqual(classify_gloss_prose("글로시하면서도 일부 매트한 부분"), "both")
        self.assertEqual(classify_gloss_prose("은은한 광택"), "none")
        self.assertEqual(classify_gloss_prose("은은한 광택", include_bare_gloss=True), "gloss_only")

    def test_gloss_registry_classification_treats_rough_as_texture_by_default(self) -> None:
        self.assertEqual(classify_gloss_registry("Glossy,Colorful"), "glossy")
        self.assertEqual(classify_gloss_registry("Glossy,Rough"), "glossy")
        self.assertEqual(classify_gloss_registry("Glossy,Rough", broad=True), "mixed")
        self.assertEqual(classify_gloss_registry("Rubber-like"), "matte_like")
        self.assertEqual(classify_gloss_registry("Bio"), "unlabeled")
        self.assertEqual(classify_gloss_registry(""), "missing")

    def test_gloss_agreement_reports_wilson_and_kappa(self) -> None:
        pairs = [("gloss", "gloss")] * 6 + [("matte", "matte")] * 4 + [("gloss", "matte")] * 2
        res = _gloss_agreement(pairs, seed=0, boots=200)
        self.assertEqual(res["n_comparable"], 12)
        self.assertAlmostEqual(res["agreement"], 10 / 12, places=4)
        lo, hi = res["agreement_wilson95"]
        self.assertLess(lo, res["agreement"])
        self.assertGreater(hi, res["agreement"])
        self.assertGreater(res["cohen_kappa"], 0.0)
        self.assertIsNone(_gloss_agreement([], seed=0, boots=10)["cohen_kappa"])

    def test_alerts_separate_direct_conflicts_from_review_prompts(self) -> None:
        metal = _card(
            "가전:003",
            aff="따뜻하고 부드러운 무광 인상",
            mat="금속(Metals) > 알루미늄",
            app="Rubber-like",
            tech="광택도는 60° 기준 85 이상 수준임.",
        )
        kinds = {c["code"]: (c["kind"], c["label_ko"]) for c in detect_cross_modal_conflicts(metal, extract_specimen_properties(metal))}
        self.assertEqual(kinds["matte_label_vs_high_gloss_narrative"], ("conflict", "충돌"))
        self.assertEqual(kinds["warm_affective_vs_metal_substrate"], ("check", "확인 필요"))
        self.assertEqual(kinds["soft_visual_vs_rigid_substrate"], ("check", "확인 필요"))
        self.assertEqual(kinds["narrative_c_no_lab_tier_a"], ("note", "참고"))

        glossy_prose = _card("가전:004", aff="선명한 오렌지 고광택 표면", app="Rubber-like")
        codes = {c["code"]: c["kind"] for c in detect_cross_modal_conflicts(glossy_prose, extract_specimen_properties(glossy_prose))}
        self.assertEqual(codes.get("gloss_prose_vs_registry_appearance"), "check")
        unverified = _card("가전:005", aff="선명한 오렌지 고광택 표면", app="Rubber-like", verified=False)
        self.assertNotIn(
            "gloss_prose_vs_registry_appearance",
            {c["code"] for c in detect_cross_modal_conflicts(unverified, extract_specimen_properties(unverified))},
        )


if __name__ == "__main__":
    unittest.main()
