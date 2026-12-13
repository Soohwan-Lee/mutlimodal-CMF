"""Tests for stdlib-only provenance-graded physical property engine."""

import unittest

from cmf.evidence import EvidenceCard
from cmf.properties import (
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


if __name__ == "__main__":
    unittest.main()
