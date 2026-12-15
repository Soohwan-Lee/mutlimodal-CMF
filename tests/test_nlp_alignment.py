import tempfile
import unittest
from pathlib import Path

from cmf.evidence import EvidenceCard, UNVERIFIED_MODALITIES
from cmf.nlp_alignment import (
    audit_rule_alignment,
    build_lexicon_referent_bridge,
    compute_alignment_trajectory,
    detect_scope_aspect_conflicts,
    extract_cmf_claims,
    run_ambiguity_audit,
)
from cmf.sessions import (
    create_grp_session,
    reveal_grp_session,
    serialize_grp_for_viewer,
    submit_grp_member,
    upsert_grp_rule,
)


def _card(specimen_id: str, text: str, **facets: str) -> EvidenceCard:
    category, _, sequence = specimen_id.partition(":")
    return EvidenceCard(
        specimen_id=specimen_id,
        category=category,
        sequence=sequence,
        name=f"시편-{specimen_id}",
        code=f"CD-{specimen_id}",
        affective_text=text,
        source_file=f"demo - {category}.csv",
        source_row=2,
        catalog_facets={},
        input_join_status="verified_code_match",
        input_facets=facets,
        missing_fields=(),
        observation_modes=("catalog_text",),
        unverified_modalities=UNVERIFIED_MODALITIES,
    )


class NlpAlignmentTests(unittest.TestCase):
    def setUp(self):
        self.cards = {
            "가전:1": _card("가전:1", "차분한 무광 금속 표면", 외관느낌="무광", 소재유형="금속", 표면처리="아노다이징"),
            "가전:2": _card("가전:2", "따뜻한 직물 패브릭 표면", 외관느낌="무광", 소재유형="직물", 표면처리="직조"),
            "뷰티:1": _card("뷰티:1", "차가운 무광 금속 지문 방지는 약함", 외관느낌="무광", 소재유형="금속", 표면처리="연마"),
        }

    def test_extract_claims_and_swapped_scope_conflicts(self):
        brief_a = "손잡이는 무광 금속이 좋고, 넓은 전면은 차가운 금속을 피하고 싶어요"
        brief_b = "손잡이는 차가운 금속을 피하고? 아니 손잡이는 무광 금속이 싫고 넓은 전면은 무광 금속이 좋아요"
        claims_a = extract_cmf_claims(brief_a)
        claims_b = extract_cmf_claims(brief_b)

        self.assertTrue(
            any(c["scope"] == "손잡이" and c["aspect"] == "무광" and c["polarity"] == "keep" for c in claims_a)
        )
        self.assertTrue(
            any(c["scope"] == "넓은 전면" and c["aspect"] == "차가운 인상" and c["polarity"] == "avoid" for c in claims_a)
        )

        # Classic swapped-scope trap: nearly identical vocabulary, opposite part assignment
        swap_a = extract_cmf_claims("손잡이는 무광 금속이 좋고, 넓은 전면은 무광 금속을 피하고 싶어요")
        swap_b = extract_cmf_claims("손잡이는 무광 금속을 피하고 싶고, 넓은 전면은 무광 금속이 좋아요")
        conflicts = detect_scope_aspect_conflicts(swap_a, swap_b)
        types = {c["conflict_type"] for c in conflicts}
        self.assertIn("reversed_polarity", types)
        self.assertIn("swapped_scope", types)

    def test_lexicon_bridge_and_rule_alignment_audit_and_blind_guard(self):
        session = create_grp_session(
            project_brief="손잡이 마감 합의",
            members=[
                {"member_id": "M1", "display_name": "A", "role": "CMF"},
                {"member_id": "M2", "display_name": "B", "role": "ID"},
            ],
        )
        sub_a = submit_grp_member(
            session,
            member_id="M1",
            brief_text="차분한 무광 소재를 원해요",
            project_fit_picks=["가전:1"],
            must_constraints=["지문 얼룩 회피"],
            reasons={"가전:1": "무광 금속이 정돈되어 보임"},
        )
        # Before reveal, serialize_grp_for_viewer must keep audits empty
        blind = serialize_grp_for_viewer(session, self.cards, viewer_id="M2", auth_role="member")
        self.assertEqual(blind["rule_alignment_audit"], {})
        self.assertEqual(blind["alignment_trajectory"], {})

        sub_b = submit_grp_member(
            session,
            member_id="M2",
            brief_text="차분한 무광 소재를 원해요",
            project_fit_picks=["가전:2"],
            must_constraints=["차가운 느낌 회피"],
            reasons={"가전:2": "패브릭이 따뜻함"},
        )
        bridge = build_lexicon_referent_bridge("M1", sub_a, "M2", sub_b, self.cards)
        self.assertIn("M1", bridge["translation_note"])
        self.assertTrue(any(d["facet"] == "소재유형" for d in bridge["divergent_facets"]))

        reveal_grp_session(session, self.cards)
        diag = session["diagnosis_items"][0]
        self.assertIn("lexicon_bridge", diag)
        self.assertIn("scope_aspect_conflicts", diag)

        # Two conflicting rules + unaddressed avoid claim ("지문" not covered by rules)
        upsert_grp_rule(
            session,
            rule_id="R-01",
            scope="손잡이",
            statement="손잡이는 무광 금속 허용",
            include_keywords=["무광", "금속"],
            exclude_keywords=["차가운"],
            positive_ids=["가전:1"],
            status="team_approved",
        )
        upsert_grp_rule(
            session,
            rule_id="R-02",
            scope="손잡이",
            statement="손잡이 금속 제외 테스트",
            include_keywords=["직물"],
            exclude_keywords=["금속"],
            status="team_approved",
        )
        audit = audit_rule_alignment(session, self.cards)
        self.assertTrue(any(u["member_id"] == "M1" for u in audit["unaddressed_member_claims"]))
        self.assertEqual(len(audit["rule_contradictions"]), 1)
        self.assertTrue(any(sb["specimen_id"] == "뷰티:1" for sb in audit["semantic_rule_breakers"]))

        traj = compute_alignment_trajectory(session, transfer_agreement_rate=0.75)
        self.assertIsNotNone(traj["surface_lexical_overlap"])
        self.assertGreater(traj["pragmatic_specificity"], 0.0)
        self.assertEqual(traj["transfer_agreement_rate"], 0.75)

        revealed_view = serialize_grp_for_viewer(session, self.cards, auth_role="facilitator")
        self.assertIn("unaddressed_member_claims", revealed_view["rule_alignment_audit"])
        self.assertIn("pragmatic_specificity", revealed_view["alignment_trajectory"])

    def test_ambiguity_audit_and_outside_repo_save(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "responses.csv"
            lines = ["set,specimen_id,specimen_name,specimen_label,participant_id,text,n_chars"]
            # '고급스러운' scattered across 3 specimens; '오렌지' anchored tightly to specimen 1
            for pidx in range(1, 5):
                lines.append(f"A,1,S1,001_S1,P{pidx:02d},고급스러운 오렌지 색상,15")
                lines.append(f"A,2,S2,002_S2,P{pidx:02d},고급스러운 블랙 금속,14")
                lines.append(f"A,3,S3,003_S3,P{pidx:02d},고급스러운 화이트 직물,15")
            csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

            report = run_ambiguity_audit(csv_path, min_count=4, top_k=5)
            amb_terms = [r["term"] for r in report["most_ambiguous_terms"]]
            grd_terms = [r["term"] for r in report["most_grounded_terms"]]
            self.assertIn("고급", amb_terms)
            self.assertIn("오렌지", grd_terms)
            amb_map = {r["term"]: r for r in report["most_ambiguous_terms"]}
            grd_map = {r["term"]: r for r in report["most_grounded_terms"]}
            self.assertGreater(amb_map["고급"]["ambiguity_index"], grd_map["오렌지"]["ambiguity_index"])


if __name__ == "__main__":
    unittest.main()


class QueryAmbiguityNudgeTests(unittest.TestCase):
    def setUp(self):
        looks = ["Glossy", "Rough", "Rubber-like", "Glossy,Rough", "Stone-like", "Rough", "Rubber-like", "Glossy", "Stone-like", "Rubber-like", "Stone-like"]
        self.cards = {
            f"가전:{i}": _card(f"가전:{i}", "부드러운 질감이 돋보이는 표면", 외관느낌=look, 소재1="플라스틱 > ABS")
            for i, look in enumerate(looks, 1)
        }
        for i in range(1, 9):
            sid = f"생활:{i}"
            self.cards[sid] = _card(sid, "오렌지 톤 우드 나뭇결", 외관느낌="Wood-like", 소재1="친환경 > 우드")

    def test_flags_spread_term_with_filterable_options(self):
        from cmf.nlp_alignment import detect_query_ambiguity

        nudges = detect_query_ambiguity("부드러운 질감의 무광", self.cards)
        terms = {n["term"] for n in nudges}
        self.assertIn("질감", terms)
        nudge = next(n for n in nudges if n["term"] == "질감")
        self.assertEqual(nudge["facet"], "외관느낌")
        self.assertTrue(nudge["prior_audit_ambiguous"])
        values = [o["value"] for o in nudge["options"]]
        self.assertGreaterEqual(len(values), 3)
        self.assertIn("Glossy", values)  # atom split from "Glossy,Rough"
        self.assertTrue(all(o["count"] >= 3 for o in nudge["options"]))

    def test_grounded_term_and_fixed_facet_are_not_asked(self):
        from cmf.nlp_alignment import detect_query_ambiguity

        self.assertEqual(detect_query_ambiguity("우드 나뭇결", self.cards), [])
        skipped = detect_query_ambiguity("질감", self.cards, skip_facets=["외관느낌", "소재1"])
        self.assertEqual(skipped, [])
        self.assertEqual(detect_query_ambiguity("", self.cards), [])

    def test_shared_term_referent_split_reports_disjoint_looks(self):
        from cmf.nlp_alignment import find_shared_term_referent_splits

        glossy = [sid for sid, c in self.cards.items() if c.observed_facets().get("외관느낌") == "Glossy"]
        rough = [sid for sid, c in self.cards.items() if c.observed_facets().get("외관느낌") == "Rough"]
        splits = find_shared_term_referent_splits("질감이 좋은", glossy, "질감 살린", rough, self.cards)
        self.assertEqual([s["term"] for s in splits], ["질감"])
        self.assertEqual(splits[0]["member_a_values"], ["유광·광택"])
        self.assertEqual(splits[0]["member_b_values"], ["거친 표면"])
        # Overlapping looks or no shared ambiguous word -> no split claimed.
        self.assertEqual(find_shared_term_referent_splits("질감", glossy, "질감", glossy, self.cards), [])
        self.assertEqual(find_shared_term_referent_splits("우드", glossy, "우드", rough, self.cards), [])
