"""Citation-grounded Multimodal RAG synthesis for CMF affective search & visual matching."""

from collections.abc import Mapping, Sequence
from typing import Any

from cmf.evidence import EvidenceCard
from cmf.properties import (
    SpecimenPropertyProfile,
    detect_cross_modal_conflicts,
    extract_specimen_properties,
)


def _facet_brief(card_dict: Mapping[str, Any]) -> str:
    obs = card_dict.get("observed_facets") or {}
    parts = [
        f"{k}={obs[k]}"
        for k in ("카테고리", "소재유형", "외관느낌", "표면처리", "색상유형")
        if obs.get(k)
    ]
    return ", ".join(parts) if parts else "관측 구조속성 미확인"


def build_multimodal_rag_grounding(
    query: str,
    search_payload: Mapping[str, Any],
    *,
    visual_summary: Mapping[str, Any] | None = None,
    visual_hits: Sequence[tuple[str, float]] = (),
    cards: Mapping[str, EvidenceCard] | None = None,
    property_profiles: Mapping[str, SpecimenPropertyProfile] | None = None,
) -> dict[str, Any]:
    """Build strictly specimen-cited RAG synthesis without fabricating unobserved attributes."""
    reps = list(search_payload.get("representatives", ()))[:3]
    nears = list(search_payload.get("near_counterexamples", ()))[:2]
    phys = list(search_payload.get("physical_check_recommended", ()))[:2]
    neg_clauses = list(search_payload.get("negation_clauses", ()))

    cited: list[dict[str, Any]] = []
    missing_warnings: list[str] = []
    property_citations: list[str] = []
    conflict_alerts: list[str] = []
    visual_map = {str(sid): round(float(score), 4) for sid, score in visual_hits}

    rep_citations: list[str] = []
    for cand in reps:
        sid = str(cand.get("specimen_id", ""))
        card = cand.get("card") or {}
        f_brief = _facet_brief(card)
        vis_sim = visual_map.get(sid)
        ev_card = cards.get(sid) if cards else None
        prof = (
            property_profiles.get(sid)
            if property_profiles
            else (extract_specimen_properties(ev_card) if ev_card is not None else None)
        )
        prop_tags: list[dict[str, Any]] = []
        conflicts: list[dict[str, str]] = []
        if prof is not None:
            for key, meas in prof.measurements.items():
                prop_tags.append(
                    {
                        "name": key,
                        "raw_label": meas.raw_label or (f"{meas.value_min:g}{meas.unit}" if meas.value_min is not None else meas.band),
                        "provenance_tier": meas.tier,
                        "tier_code": "C" if meas.tier == "C_CATALOG_NARRATIVE" else meas.tier[0],
                    }
                )
            if len(prop_tags) > 0:
                summary_p = ", ".join(f"{t['name']}={t['raw_label']}[{t['tier_code']}]" for t in prop_tags[:2])
                property_citations.append(f"[{sid}] {summary_p} (카탈로그 서술 C등급)")
            if ev_card is not None:
                conflicts = [c for c in detect_cross_modal_conflicts(ev_card, prof) if c.get("code") != "narrative_c_no_lab_tier_a"]
                for cf in conflicts[:2]:
                    conflict_alerts.append(f"[{sid}] [{cf.get('label_ko', '확인 필요')}] {cf['title']}: {cf['detail']}")

        cited.append(
            {
                "specimen_id": sid,
                "role": "representative",
                "score": cand.get("score"),
                "facets_summary": f_brief,
                "visual_similarity": vis_sim,
                "input_join_status": card.get("input_join_status", ""),
                "provenance_tier": prof.highest_provenance_tier if prof else "D_PERCEIVED_AFFECTIVE",
                "property_snippets": prop_tags[:3],
                "cross_modal_conflicts": conflicts,
            }
        )
        vis_note = f", 시각유사 {vis_sim:.2f}" if vis_sim is not None else ""
        rep_citations.append(f"[{sid}]({f_brief}{vis_note})")

        missing = list(card.get("missing_fields") or ())
        if missing:
            missing_warnings.append(f"[{sid}] 물성 결측({', '.join(missing[:3])}) — 실물 확인 권장")
        elif card.get("input_join_status") != "verified_code_match":
            missing_warnings.append(f"[{sid}] INPUT 코드 미검증 — 카탈로그 원문만 근거로 사용")

    negation_exclusions: list[str] = []
    for cand in nears:
        sid = str(cand.get("specimen_id", ""))
        card = cand.get("card") or {}
        check = cand.get("constraint_check") or {}
        violated = list(check.get("violated") or ())
        cited.append(
            {
                "specimen_id": sid,
                "role": "counterexample",
                "score": cand.get("score"),
                "facets_summary": _facet_brief(card),
                "visual_similarity": visual_map.get(sid),
                "violated": violated,
            }
        )
        negation_exclusions.append(
            f"[{sid}] 제외 반례"
            + (f" (충돌: {', '.join(violated[:3])})" if violated else "")
        )

    for cand in phys:
        sid = str(cand.get("specimen_id", ""))
        card = cand.get("card") or {}
        if not any(c["specimen_id"] == sid for c in cited):
            cited.append(
                {
                    "specimen_id": sid,
                    "role": "physical_check",
                    "score": cand.get("score"),
                    "facets_summary": _facet_brief(card),
                    "visual_similarity": visual_map.get(sid),
                }
            )

    visual_match_notes: list[str] = []
    if visual_summary and visual_summary.get("summary_ko"):
        visual_match_notes.append(f"참고 사진 시각 특징: {visual_summary['summary_ko']}")
    if visual_hits:
        top_vis = []
        for sid, score in list(visual_hits)[:3]:
            name = cards[sid].name if cards and sid in cards else sid
            top_vis.append(f"[{sid}]({name}, 시각 {score:.2f})")
        visual_match_notes.append("사진 유사 상위 시편: " + ", ".join(top_vis))

    if rep_citations:
        evidence_summary = (
            f"질의 '{query.strip() or '(필터 검색)'}' 기준 대표 근거: "
            + " · ".join(rep_citations)
            + "."
        )
    else:
        evidence_summary = f"질의 '{query.strip()}'에서 조건을 모두 만족하는 대표 시편을 찾지 못했습니다."

    if neg_clauses and negation_exclusions:
        evidence_summary += (
            f" 부정 절({', '.join(neg_clauses[:2])}) 해당 후보 "
            + ", ".join(negation_exclusions)
            + "는 제외 반례로 분리했습니다."
        )

    return {
        "evidence_summary": evidence_summary,
        "cited_specimens": cited,
        "visual_match_notes": visual_match_notes,
        "negation_exclusions": negation_exclusions,
        "missing_modality_warnings": missing_warnings,
        "property_citations": property_citations,
        "conflict_alerts": conflict_alerts,
    }
