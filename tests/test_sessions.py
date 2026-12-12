import stat
import tempfile
import unittest
from pathlib import Path

from cmf.evidence import EvidenceCard, UNVERIFIED_MODALITIES
from cmf.sessions import (
    SessionStore,
    add_grp_physical_check,
    apply_ind_action,
    compute_ind_transfer_metrics,
    confirm_grp_diagnosis,
    create_grp_session,
    create_grp_transfer_trials,
    create_ind_session,
    create_ind_transfer_trials,
    evaluate_rules,
    evaluate_transfer_agreement,
    export_brief_markdown,
    export_decision_record_markdown,
    record_grp_transfer_judgment,
    record_ind_pair_judgment,
    record_ind_transfer_choice,
    reveal_grp_session,
    reveal_grp_transfer,
    serialize_grp_for_viewer,
    submit_grp_member,
    undo_ind_session,
    update_ind_hypothesis,
    update_ind_reflection,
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


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.cards = {
            "가전:1": _card("가전:1", "차분한 무광 금속", 외관느낌="무광", 소재유형="금속"),
            "가전:2": _card("가전:2", "차분한 유광 금속", 외관느낌="유광", 소재유형="금속"),
            "뷰티:1": _card("뷰티:1", "차가운 무광 금속", 외관느낌="무광", 소재유형="금속"),
            "생활:1": _card("생활:1", "따뜻한 직물 질감", 외관느낌="무광", 소재유형="직물"),
        }

    def test_session_store_refuses_repo_path_and_logs_private_m2_events(self):
        repo_inside = Path(__file__).resolve().parents[1] / "sessions-bad"
        with self.assertRaises(ValueError):
            SessionStore(repo_inside)

        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(Path(tmp), dataset_hash="abc123", engine_version="deadbeef")
            session = create_ind_session(raw_brief="차분한 무광")
            store.save_state("ind", session)
            event = store.append_event(
                session_id=str(session["session_id"]),
                track="ind",
                condition="diagnostic_pair",
                event_type="search",
                actor_id="user",
                candidates_shown=["가전:1", "가전:2"],
                selected_ids=["가전:1"],
                reason="무광 선호",
                visibility_scope="private",
                approval_state="user_authored",
                payload={"mode": "raw"},
            )
            self.assertEqual(event["dataset_hash"], "abc123")
            self.assertEqual(event["engine_version"], "deadbeef")
            events = store.load_events("ind", str(session["session_id"]))
            self.assertEqual(len(events), 1)
            self.assertEqual(len(store.list_sessions("ind")), 1)
            ann = store.append_annotation(query="따뜻한 무광", relevant_ids=["가전:1"], avoid_ids=["뷰티:1"])
            self.assertTrue(ann["query_id"].startswith("Q-"))
            self.assertTrue((Path(tmp) / "independent_queries.jsonl").is_file())
            state_mode = stat.S_IMODE((Path(tmp) / f"ind_{session['session_id']}.state.json").stat().st_mode)
            self.assertEqual(state_mode, 0o600)

    def test_individual_undo_pair_hypothesis_transfer_and_brief_export(self):
        session = create_ind_session(condition="diagnostic_pair", raw_brief="차분한 무광")
        apply_ind_action(session, action="pin", specimen_id="가전:1", reason="은은함")
        apply_ind_action(session, action="add_avoid_term", term="차가운")
        self.assertEqual(session["pinned_ids"], ["가전:1"])
        self.assertEqual(session["avoid_terms"], ["차가운"])

        self.assertTrue(undo_ind_session(session))
        self.assertEqual(session["avoid_terms"], [])
        self.assertEqual(session["pinned_ids"], ["가전:1"])

        judgment = record_ind_pair_judgment(
            session,
            first_id="가전:1",
            second_id="가전:2",
            choice="A",
            reason="반사가 적음",
            visual_focus_point={"side": "A", "x": 0.25, "y": 0.75},
            ai_hypothesis="외관느낌 차이",
        )
        self.assertEqual(judgment["visual_focus_point"], {"side": "A", "x": 0.25, "y": 0.75})
        update_ind_reflection(session, reflection_type="discovered", note="무광 대비 확인")
        self.assertTrue(judgment["hypothesis_revealed_after_choice"])
        self.assertEqual(judgment["hypothesis_status"], "ai_proposed")

        updated = update_ind_hypothesis(
            session,
            judgment_id=str(judgment["judgment_id"]),
            status="user_edited",
            edited_hypothesis="손잡이에서 번쩍임을 피하고 싶음",
        )
        self.assertEqual(updated["hypothesis_status"], "user_edited")

        trials = create_ind_transfer_trials(session, self.cards, count=2)
        self.assertTrue(trials)
        record_ind_transfer_choice(
            session, trial_id=str(trials[0]["trial_id"]), actor_role="self", choice="A", reason="무광"
        )
        record_ind_transfer_choice(
            session, trial_id=str(trials[0]["trial_id"]), actor_role="partner", choice="A", reason="브리프 일치"
        )
        metrics = compute_ind_transfer_metrics(session)
        self.assertEqual(metrics["self_partner_agreement"], 1.0)

        md = export_brief_markdown(session, self.cards)
        self.assertIn("가전:1", md)
        self.assertIn("손잡이에서 번쩍임을 피하고 싶음", md)

    def test_group_blind_privacy_divergence_brier_rules_and_transfer(self):
        session = create_grp_session(
            project_brief="차분한 고급 손잡이",
            required_constraints=["의료기기 인상 회피"],
            members=[
                {"member_id": "M1", "display_name": "디자이너 A", "role": "CMF"},
                {"member_id": "M2", "display_name": "디자이너 B", "role": "ID"},
                {"member_id": "M3", "display_name": "디자이너 C", "role": "PM"},
                {"member_id": "M4", "display_name": "디자이너 D", "role": "Eng"},
            ],
        )

        # M1 & M2: same words, different picks (false agreement)
        submit_grp_member(
            session,
            member_id="M1",
            brief_text="차분하고 고급스러운 금속 표면",
            project_fit_picks=["가전:1"],
            reasons={"가전:1": "무광이라 안정적"},
            peer_predictions={"M2": {"predicted_picks": ["가전:1"], "confidence": 0.8}},
        )
        # Before reveal, M1 must not see M2; M2 cannot see M1
        pre_m2 = serialize_grp_for_viewer(session, self.cards, viewer_id="M2")
        self.assertEqual(pre_m2["submitted_members"], ["M1"])
        self.assertEqual(pre_m2["submissions"], {})

        submit_grp_member(
            session,
            member_id="M2",
            brief_text="차분하고 고급스러운 금속 질감",
            project_fit_picks=["가전:2"],
            reasons={"가전:2": "유광이 선명함"},
            peer_predictions={"M1": {"predicted_picks": ["가전:1"], "confidence": 1.0}},
        )
        # M3: same pick as M1, different reason
        submit_grp_member(
            session,
            member_id="M3",
            brief_text="따뜻하고 매끈한 내구성 소재",
            project_fit_picks=["가전:1"],
            reasons={"가전:1": "기름때가 덜 탈 것 같음"},
            peer_predictions={"M1": {"predicted_picks": ["가전:1"], "confidence": 0.5}},
        )
        # M4: different brief words, same pick as M1, similar reason
        submit_grp_member(
            session,
            member_id="M4",
            brief_text="단단하고 실용적인 산업용 외장재",
            project_fit_picks=["가전:1"],
            reasons={"가전:1": "무광이라 안정적이고 눈부심이 없음"},
        )

        reveal_grp_session(session, self.cards)
        diags = {(d["member_a"], d["member_b"]): d for d in session["diagnosis_items"]}
        self.assertEqual(diags[("M1", "M2")]["divergence_type"], "same_words_different_picks")
        self.assertEqual(diags[("M1", "M3")]["divergence_type"], "same_picks_different_reasons")
        self.assertEqual(diags[("M1", "M4")]["divergence_type"], "different_words_same_picks")

        # Test different_words_same_picks explicitly with M2 vs another matching pick
        peer = session["peer_prediction_metrics"]
        self.assertEqual(peer["total_predictions"], 3)
        # M1->M2 missed (conf 0.8 -> 0.64), M2->M1 hit (conf 1.0 -> 0.0), M3->M1 hit (conf 0.5 -> 0.25)
        self.assertAlmostEqual(peer["hit_rate"], 2 / 3)
        self.assertAlmostEqual(peer["mean_brier"], (0.64 + 0.0 + 0.25) / 3)

        confirm_grp_diagnosis(
            session,
            diagnosis_id=str(diags[("M1", "M2")]["diagnosis_id"]),
            member_id="M1",
            status="user_approved",
            note="광택 기준 차이 확인",
        )

        # Rule versioning + rule-breaker surfacing
        draft = upsert_grp_rule(
            session,
            rule_id="R-01",
            scope="손잡이",
            statement="무광 금속 우선, 차가운 인상 제외",
            include_keywords=["무광", "금속"],
            exclude_keywords=["차가운"],
            positive_ids=["가전:1"],
            status="ai_draft",
        )
        approved = upsert_grp_rule(
            session,
            rule_id="R-01",
            scope="손잡이",
            statement="무광 금속 우선, 차가운 인상 제외",
            include_keywords=["무광", "금속"],
            exclude_keywords=["차가운"],
            positive_ids=["가전:1"],
            status="team_approved",
        )
        self.assertEqual(approved["version"], 2)
        self.assertEqual(draft["status"], "superseded")

        rule_eval = evaluate_rules(self.cards, session["rules"])
        self.assertEqual(rule_eval["approved_rule_count"], 1)
        self.assertTrue(any(b["specimen_id"] == "뷰티:1" for b in rule_eval["rule_breakers"]))

        # Independent transfer evaluation
        trials = create_grp_transfer_trials(session, self.cards, count=2)
        tid = str(trials[0]["trial_id"])
        record_grp_transfer_judgment(
            session, trial_id=tid, member_id="M1", decision="accept", applied_rule_ids=["R-01"], constraints_met=True
        )
        # Before transfer reveal, M2 cannot inspect M1's transfer judgment
        blind_view = serialize_grp_for_viewer(session, self.cards, viewer_id="M2")
        self.assertFalse(blind_view["transfer_revealed"])
        self.assertEqual(blind_view["transfer_trials"][0]["judgments"], {})
        self.assertEqual(blind_view["transfer_trials"][0]["submitted_members"], ["M1"])

        record_grp_transfer_judgment(
            session, trial_id=tid, member_id="M2", decision="accept", applied_rule_ids=["R-01"], constraints_met=True
        )
        reveal_grp_transfer(session)
        add_grp_physical_check(session, specimen_id="뷰티:1", reason="촉감 확인", actor_id="M1")
        transfer = evaluate_transfer_agreement(session)
        self.assertEqual(transfer["pairwise_agreement_rate"], 1.0)
        self.assertEqual(transfer["constraint_satisfaction_rate"], 1.0)

        md = export_decision_record_markdown(session, self.cards)
        self.assertIn("뷰티:1", md)
        self.assertIn("R-01 v2", md)


if __name__ == "__main__":
    unittest.main()
