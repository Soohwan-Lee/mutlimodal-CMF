import csv
import json
from pathlib import Path
import tempfile
import unittest

from cmf.analyze_sessions import (
    analyze_grp_sessions,
    analyze_ind_sessions,
    main,
    write_summary_csv,
)
from cmf.evidence import EvidenceCard, UNVERIFIED_MODALITIES
from cmf.sessions import (
    SessionStore,
    add_grp_physical_check,
    apply_ind_action,
    confirm_grp_diagnosis,
    create_grp_session,
    create_grp_transfer_trials,
    create_ind_session,
    create_ind_transfer_trials,
    record_grp_transfer_judgment,
    record_ind_pair_judgment,
    record_ind_transfer_choice,
    reveal_grp_session,
    reveal_grp_transfer,
    submit_grp_member,
    undo_ind_session,
    update_ind_hypothesis,
    update_ind_reflection,
    upsert_grp_rule,
)


def _card(sid: str, text: str, facets: dict[str, str]) -> EvidenceCard:
    cat, _, seq = sid.partition(":")
    return EvidenceCard(
        specimen_id=sid,
        category=cat,
        sequence=seq,
        name=f"시편-{sid}",
        code=f"C-{sid}",
        affective_text=text,
        source_file="demo.csv",
        source_row=2,
        catalog_facets={},
        input_join_status="verified_code_match",
        input_facets=facets,
        missing_fields=(),
        observation_modes=("catalog_text",),
        unverified_modalities=UNVERIFIED_MODALITIES,
    )


class AnalyzeSessionsTests(unittest.TestCase):
    def test_ind_and_grp_aggregation_and_privacy(self):
        cards = {
            "가전:1": _card("가전:1", "차분하고 따뜻한 브러시드 알루미늄", {"외관느낌": "Satin", "소재유형": "금속"}),
            "가전:2": _card("가전:2", "차분하고 부드러운 무광 세라믹", {"외관느낌": "Matte", "소재유형": "세라믹"}),
            "뷰티:1": _card("뷰티:1", "차가운 고광택 병원 느낌", {"외관느낌": "Glossy", "소재유형": "금속"}),
            "생활:1": _card("생활:1", "따뜻하고 포근한 직물 표면", {"외관느낌": "Fabric", "소재유형": "직물"}),
            "생활:2": _card("생활:2", "담백하고 차분한 가죽", {"외관느낌": "Leather-like", "소재유형": "가죽"}),
            "뷰티:2": _card("뷰티:2", "보송한 실리콘 튜브", {"외관느낌": "Matte", "소재유형": "실리콘"}),
            "생활:3": _card("생활:3", "자연스러운 우드 손잡이", {"외관느낌": "Matte", "소재유형": "목재"}),
        }
        secret_brief = "SECRET_PRIVATE_BRIEF_STRING_NEVER_LEAK"
        secret_reason = "SECRET_REASON_TEXT_NEVER_LEAK"

        with tempfile.TemporaryDirectory() as tmp:
            sdir = Path(tmp)
            store = SessionStore(sdir, dataset_hash="testhash")

            # Track A session
            ind = create_ind_session(condition="diagnostic_pair", raw_brief=secret_brief)
            apply_ind_action(ind, action="pin", specimen_id="가전:1", reason=secret_reason)
            apply_ind_action(ind, action="reject", specimen_id="뷰티:1", reason=secret_reason)
            apply_ind_action(ind, action="physical_check", specimen_id="생활:1", reason=secret_reason)
            apply_ind_action(ind, action="pin", specimen_id="가전:2", reason="temp")
            self.assertTrue(undo_ind_session(ind))
            store.append_event(
                session_id=str(ind["session_id"]),
                track="ind",
                condition="diagnostic_pair",
                event_type="search",
                actor_id="user",
                reason=secret_brief,
                payload={"latency_ms": 12.5},
            )
            store.append_event(
                session_id=str(ind["session_id"]),
                track="ind",
                condition="diagnostic_pair",
                event_type="undo",
                actor_id="user",
                payload={"undone": True},
            )
            j1 = record_ind_pair_judgment(
                ind,
                first_id="가전:1",
                second_id="가전:2",
                choice="A",
                reason=secret_reason,
                visual_focus_point={"side": "A", "x": 0.4, "y": 0.6},
                ai_hypothesis="AI가 제안한 가설",
            )
            update_ind_hypothesis(
                ind, judgment_id=str(j1["judgment_id"]), status="user_approved"
            )
            update_ind_reflection(ind, reflection_type="discovered", note=secret_reason)
            trials = create_ind_transfer_trials(ind, cards, count=1)
            record_ind_transfer_choice(
                ind, trial_id=str(trials[0]["trial_id"]), actor_role="self", choice="A"
            )
            record_ind_transfer_choice(
                ind, trial_id=str(trials[0]["trial_id"]), actor_role="partner", choice="A"
            )
            record_ind_transfer_choice(
                ind, trial_id=str(trials[0]["trial_id"]), actor_role="self_retest", choice="B"
            )
            store.save_state("ind", ind)

            # Track B session
            grp = create_grp_session(
                project_brief=secret_brief,
                condition="blind_reveal_diagnostic_rules",
            )
            submit_grp_member(
                grp,
                member_id="M1",
                brief_text=secret_brief,
                project_fit_picks=["가전:1"],
                reasons={"가전:1": secret_reason},
                peer_predictions={"M2": {"predicted_picks": ["가전:2"], "confidence": 0.8}},
            )
            submit_grp_member(
                grp,
                member_id="M2",
                brief_text=secret_brief,
                project_fit_picks=["가전:2"],
                reasons={"가전:2": secret_reason},
                peer_predictions={"M1": {"predicted_picks": ["가전:1"], "confidence": 0.9}},
            )
            reveal_grp_session(grp, cards)
            diag_id = str(grp["diagnosis_items"][0]["diagnosis_id"])
            confirm_grp_diagnosis(
                grp, diagnosis_id=diag_id, member_id="M1", status="user_approved", note=secret_reason
            )
            r1 = upsert_grp_rule(
                grp, scope="손잡이", statement=secret_reason, include_keywords=["차분"], status="ai_draft"
            )
            upsert_grp_rule(
                grp,
                rule_id=str(r1["rule_id"]),
                scope="손잡이",
                statement=secret_reason,
                include_keywords=["차분"],
                status="team_approved",
            )
            add_grp_physical_check(grp, specimen_id="생활:1", reason=secret_reason, actor_id="M1")
            gt = create_grp_transfer_trials(grp, cards, count=1)
            record_grp_transfer_judgment(
                grp, trial_id=str(gt[0]["trial_id"]), member_id="M1", decision="accept", constraints_met=True, reason=secret_reason
            )
            record_grp_transfer_judgment(
                grp, trial_id=str(gt[0]["trial_id"]), member_id="M2", decision="accept", constraints_met=True, reason=secret_reason
            )
            reveal_grp_transfer(grp)
            store.append_event(
                session_id=str(grp["session_id"]),
                track="grp",
                condition="blind_reveal_diagnostic_rules",
                event_type="simultaneous_reveal",
                actor_id="system",
                visibility_scope="shared",
                approval_state="ai_proposed",
                payload={"latency_ms": 4.2},
            )
            store.save_state("grp", grp)

            ind_summary = analyze_ind_sessions(sdir)
            ov_ind = ind_summary["overall"]
            self.assertEqual(ov_ind["session_count"], 1)
            self.assertEqual(ov_ind["mean_pinned"], 1.0)
            self.assertEqual(ov_ind["total_focus_pins"], 1)
            self.assertEqual(ov_ind["total_undo_events"], 1)
            self.assertEqual(ov_ind["hypothesis_approval"]["user_approved"], 1)
            self.assertEqual(ov_ind["reflection"]["discovered"], 1)
            self.assertEqual(ov_ind["transfer"]["mean_self_partner_agreement"], 1.0)
            self.assertEqual(ov_ind["transfer"]["mean_self_retest_agreement"], 0.0)
            self.assertEqual(ov_ind["latency_ms"]["p50"], 12.5)

            grp_summary = analyze_grp_sessions(sdir)
            ov_grp = grp_summary["overall"]
            self.assertEqual(ov_grp["session_count"], 1)
            self.assertEqual(ov_grp["revealed_count"], 1)
            self.assertEqual(ov_grp["transfer_revealed_count"], 1)
            self.assertEqual(ov_grp["total_peer_predictions"], 2)
            self.assertEqual(ov_grp["mean_peer_hit_rate"], 1.0)
            self.assertEqual(ov_grp["mean_peer_jaccard"], 1.0)
            self.assertIn("mean_peer_jaccard_brier", ov_grp)
            self.assertEqual(ov_grp["max_rule_version_depth"], 2)
            self.assertEqual(ov_grp["transfer"]["mean_pairwise_agreement_rate"], 1.0)
            self.assertEqual(ov_grp["reveal_latency_ms"]["p50"], 4.2)

            summary = {"ind": ind_summary, "grp": grp_summary}
            serialized = json.dumps(summary, ensure_ascii=False)
            self.assertNotIn(secret_brief, serialized)
            self.assertNotIn(secret_reason, serialized)

            inside = Path(__file__).resolve().parents[1] / "bad-summary.csv"
            with self.assertRaises(ValueError):
                write_summary_csv(inside, summary)

            csv_out = Path(tmp) / "summary.csv"
            self.assertEqual(main(["--sessions-dir", str(sdir), "--csv-out", str(csv_out)]), 0)
            csv_text = csv_out.read_text(encoding="utf-8-sig")
            self.assertNotIn(secret_brief, csv_text)
            self.assertNotIn(secret_reason, csv_text)
            with csv_out.open("r", encoding="utf-8-sig") as handle:
                rows = list(csv.reader(handle))
            self.assertEqual(rows[0], ["track", "condition", "metric", "value"])
            self.assertGreater(len(rows), 10)


if __name__ == "__main__":
    unittest.main()
