"""Track A Hypothesis Committee (Query-by-Committee active disagreement) and Devil's Advocate."""

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
from random import Random
from typing import Any
import unicodedata

from cmf.evidence import EvidenceCard, discover_default_workbook, load_evidence_cards
from cmf.generation import contrast_facets
from cmf.nlp_alignment import _save_outside_repo_json
from cmf.retrieval import STRUCTURED_DIAGNOSTIC_FACETS, select_diagnostic_pairs


DEFAULT_CATALOG = Path.home() / "Desktop" / "CMF-private" / "raw" / "2025"


@dataclass(frozen=True)
class CommitteePersona:
    persona_id: str
    label_ko: str
    description_ko: str
    keep_cues: tuple[str, ...]
    avoid_cues: tuple[str, ...]
    risk_warning_ko: str


DEFAULT_COMMITTEE_PERSONAS: tuple[CommitteePersona, ...] = (
    CommitteePersona(
        persona_id="tactile_warmth",
        label_ko="촉감 · 온기 중시",
        description_ko="직물·가죽·우드 계열의 따뜻한 촉감과 포근한 인상을 우선합니다.",
        keep_cues=("따뜻", "포근", "직물", "패브릭", "가죽", "레더", "나무", "우드", "원목", "부드", "보송"),
        avoid_cues=("차가", "차갑", "냉감", "병원", "의료", "차갑고", "차가운"),
        risk_warning_ko="내오염성이나 스크래치 방어가 약해질 수 있습니다.",
    ),
    CommitteePersona(
        persona_id="gloss_restraint",
        label_ko="저반사 · 무광 절제",
        description_ko="눈부심을 억제하고 차분·정적인 무광/매트 표면 마감을 우선합니다.",
        keep_cues=("무광", "매트", "matte", "차분", "정적", "은은", "저반사", "안정"),
        avoid_cues=("고광택", "유광", "번쩍", "번들", "거울", "크롬", "glossy"),
        risk_warning_ko="지나치게 어둡거나 밋밋해 고급감이 약해 보일 수 있습니다.",
    ),
    CommitteePersona(
        persona_id="metallic_precision",
        label_ko="금속 · 정밀 가공",
        description_ko="금속·알루미늄·헤어라인·아노다이징의 정밀하고 세련된 인상을 우선합니다.",
        keep_cues=("금속", "메탈", "스틸", "스테인리스", "알루미늄", "아노다이징", "헤어라인", "정밀", "세련", "유광"),
        avoid_cues=("고무", "러버", "천", "패브릭", "거친"),
        risk_warning_ko="넓은 면적에 쓰면 병원 기구처럼 차가운 인상을 줄 위험이 있습니다.",
    ),
    CommitteePersona(
        persona_id="surface_durability",
        label_ko="내오염 · 실용 내구",
        description_ko="지문·스크래치 방어와 단단하고 위생적인 실사용 내구성을 우선합니다.",
        keep_cues=("지문", "스크래치", "내구", "견고", "단단", "매끈", "실용", "청결", "오염", "플라스틱", "사출"),
        avoid_cues=("얼룩", "벗겨", "깨지", "까슬"),
        risk_warning_ko="실용성은 높지만 감성적 고급감이나 따뜻함이 부족해 보일 수 있습니다.",
    ),
    CommitteePersona(
        persona_id="color_chroma",
        label_ko="저채도 · 조화 톤",
        description_ko="강한 원색을 피하고 뉴트럴·무채색·톤온톤 색조의 안정감을 우선합니다.",
        keep_cues=("뉴트럴", "내추럴", "무채", "저채도", "화이트", "블랙", "그레이", "베이지", "브라운", "고급"),
        avoid_cues=("네온", "형광", "원색", "자극", "화려"),
        risk_warning_ko="소재 질감 대비가 묻혀 인상이 단조로울 수 있습니다.",
    ),
)

_PERSONA_MAP: dict[str, CommitteePersona] = {p.persona_id: p for p in DEFAULT_COMMITTEE_PERSONAS}


def _norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def score_specimen_for_persona(card: EvidenceCard, persona: CommitteePersona) -> float:
    """Compute deterministic [0.0, 1.0] preference score for a persona on a specimen."""
    haystack = _norm(f"{card.name} {card.affective_text} {card.metadata_text()}")
    score = 0.45
    keep_hits = sum(1 for cue in persona.keep_cues if _norm(cue) in haystack)
    avoid_hits = sum(1 for cue in persona.avoid_cues if _norm(cue) in haystack)
    score += 0.14 * min(4, keep_hits)
    score -= 0.18 * min(3, avoid_hits)
    return round(max(0.0, min(1.0, score)), 4)


def _normalize_weights(raw: Mapping[str, float]) -> dict[str, float]:
    total = sum(max(0.0, float(v)) for v in raw.values())
    if total <= 0.0:
        equal = 1.0 / len(DEFAULT_COMMITTEE_PERSONAS)
        return {p.persona_id: round(equal, 6) for p in DEFAULT_COMMITTEE_PERSONAS}
    return {
        p.persona_id: round(max(0.0, float(raw.get(p.persona_id, 0.0))) / total, 6)
        for p in DEFAULT_COMMITTEE_PERSONAS
    }


def init_committee_weights(
    raw_brief: str,
    keep_terms: Sequence[str] = (),
    avoid_terms: Sequence[str] = (),
) -> dict[str, float]:
    """Initialize soft committee weights ensuring >= 0.08 exploration mass per persona."""
    query_norm = _norm(" ".join([raw_brief, *keep_terms]))
    avoid_norm = _norm(" ".join(avoid_terms))

    raw_scores: dict[str, float] = {}
    for persona in DEFAULT_COMMITTEE_PERSONAS:
        score = 1.0
        for cue in persona.keep_cues:
            c = _norm(cue)
            if c in query_norm:
                score += 0.5
            if c in avoid_norm:
                score = max(0.25, score - 0.35)
        for cue in persona.avoid_cues:
            c = _norm(cue)
            if c in avoid_norm:
                score += 0.35
        raw_scores[persona.persona_id] = score

    likelihood = _normalize_weights(raw_scores)
    uniform = 1.0 / len(DEFAULT_COMMITTEE_PERSONAS)
    # Mix 0.40 * uniform + 0.60 * likelihood => mathematically guarantees w_i >= 0.08
    mixed = {
        pid: 0.40 * uniform + 0.60 * likelihood[pid]
        for pid in likelihood
    }
    return _normalize_weights(mixed)


def _judgment_likelihood(score_a: float, score_b: float, choice: str) -> float:
    diff = score_a - score_b
    if choice == "A":
        return 1.0 / (1.0 + math.exp(-4.5 * diff))
    if choice == "B":
        return 1.0 / (1.0 + math.exp(4.5 * diff))
    avg = 0.5 * (score_a + score_b)
    if choice == "both":
        return max(0.15, min(0.90, avg))
    if choice == "neither":
        return max(0.15, min(0.90, 1.0 - avg))
    return 0.5


def update_committee_weights(
    weights: Mapping[str, float],
    cards: Mapping[str, EvidenceCard],
    pair_judgments: Sequence[Mapping[str, Any]],
) -> dict[str, float]:
    """Bayesian posterior update over persona hypotheses across recorded pair judgments."""
    posterior = dict(_normalize_weights(weights))
    for judgment in pair_judgments:
        first_id = str(judgment.get("first_id", ""))
        second_id = str(judgment.get("second_id", ""))
        choice = str(judgment.get("choice", ""))
        card_a = cards.get(first_id)
        card_b = cards.get(second_id)
        if card_a is None or card_b is None:
            continue
        step_unnorm: dict[str, float] = {}
        for persona in DEFAULT_COMMITTEE_PERSONAS:
            sa = score_specimen_for_persona(card_a, persona)
            sb = score_specimen_for_persona(card_b, persona)
            like = _judgment_likelihood(sa, sb, choice)
            step_unnorm[persona.persona_id] = posterior[persona.persona_id] * (0.12 + 0.88 * like)
        posterior = _normalize_weights(step_unnorm)
    return posterior


def _dedup_pool(cards: Mapping[str, EvidenceCard], candidate_ids: Sequence[str], limit: int) -> list[str]:
    ordered = list(candidate_ids) if candidate_ids else sorted(cards)
    seen_clusters: set[str] = set()
    pool: list[str] = []
    for sid in ordered:
        card = cards.get(sid)
        if card is None:
            continue
        cid = card.physical_cluster_id or sid
        if cid in seen_clusters:
            continue
        seen_clusters.add(cid)
        pool.append(sid)
        if len(pool) >= limit:
            break
    return pool


def select_committee_pair(
    cards: Mapping[str, EvidenceCard],
    candidate_ids: Sequence[str],
    weights: Mapping[str, float],
    *,
    seen_pairs: Sequence[tuple[str, str]] = (),
    pool_limit: int = 24,
) -> dict[str, Any] | None:
    """Select the cluster-deduped pair maximizing weighted Query-by-Committee disagreement."""
    pool = _dedup_pool(cards, candidate_ids, pool_limit)
    if len(pool) < 2:
        return None

    norm_w = _normalize_weights(weights)
    seen_set = {tuple(sorted((str(a), str(b)))) for a, b in seen_pairs}

    observed_map = {sid: cards[sid].observed_facets() for sid in pool}
    score_cache: dict[tuple[str, str], float] = {}
    for sid in pool:
        card = cards[sid]
        for persona in DEFAULT_COMMITTEE_PERSONAS:
            score_cache[(sid, persona.persona_id)] = score_specimen_for_persona(card, persona)

    best_entry: dict[str, Any] | None = None
    best_obj = -1.0

    for i in range(len(pool)):
        for j in range(i + 1, len(pool)):
            first_id, second_id = pool[i], pool[j]
            if tuple(sorted((first_id, second_id))) in seen_set:
                continue

            mass_a = 0.0
            mass_b = 0.0
            supp_a: list[str] = []
            supp_b: list[str] = []
            for persona in DEFAULT_COMMITTEE_PERSONAS:
                pid = persona.persona_id
                diff = score_cache[(first_id, pid)] - score_cache[(second_id, pid)]
                w = norm_w[pid]
                if diff > 0.05:
                    mass_a += w
                    supp_a.append(persona.label_ko)
                elif diff < -0.05:
                    mass_b += w
                    supp_b.append(persona.label_ko)

            # Query-by-Committee balance peaks at 1.0 when active weighted vote splits 50/50.
            qbc_balance = 4.0 * mass_a * mass_b
            if mass_a <= 0.0 or mass_b <= 0.0:
                qbc_balance *= 0.25

            raw_diff = contrast_facets(observed_map, first_id, second_id)
            structured_diffs = {
                facet: list(raw_diff[facet])
                for facet in STRUCTURED_DIAGNOSTIC_FACETS
                if facet in raw_diff
            }
            first_facets = observed_map[first_id]
            second_facets = observed_map[second_id]
            structured_shared = {
                facet: first_facets[facet].strip()
                for facet in STRUCTURED_DIAGNOSTIC_FACETS
                if first_facets.get(facet, "").strip()
                and second_facets.get(facet, "").strip()
                and _norm(first_facets[facet]) == _norm(second_facets[facet])
            }
            single_focus = len(structured_diffs) == 1
            facet_bonus = 0.18 if single_focus else (0.06 if structured_diffs else 0.0)
            rank_bonus = 0.04 / (1.0 + i + j)
            objective = qbc_balance + facet_bonus + rank_bonus

            if objective > best_obj:
                best_obj = objective
                a_labels = ", ".join(supp_a[:2]) or "중립"
                b_labels = ", ".join(supp_b[:2]) or "중립"
                confounds = ""
                if len(structured_diffs) > 1:
                    confounds = (
                        f"복합 차이({len(structured_diffs)}개 속성: {', '.join(structured_diffs)})가 "
                        "함께 있어 단일 원인으로 확정할 수 없습니다."
                    )
                question = (
                    f"가설 위원회가 '{a_labels}'({first_id}) vs '{b_labels}'({second_id})로 "
                    "크게 갈립니다. 어느 쪽이 의도에 가깝습니까?"
                )
                hypothesis = (
                    f"위원회 분기: {first_id} 지지 [{a_labels}] vs {second_id} 지지 [{b_labels}]"
                    + (
                        f" · 구조 차이: {', '.join(f'{k}({v[0]} vs {v[1]})' for k, v in list(structured_diffs.items())[:2])}"
                        if structured_diffs
                        else ""
                    )
                )
                best_entry = {
                    "first_id": first_id,
                    "second_id": second_id,
                    "disagreement_score": round(qbc_balance, 4),
                    "mass_a": round(mass_a, 4),
                    "mass_b": round(mass_b, 4),
                    "supporting_a_personas": supp_a,
                    "supporting_b_personas": supp_b,
                    "differing_facets": structured_diffs,
                    "shared_facets": structured_shared,
                    "single_facet_focus": single_focus,
                    "confounds_warning": confounds,
                    "hypothesis_text": hypothesis,
                    "question_prompt": question,
                }

    return best_entry


def generate_devils_advocate(
    cards: Mapping[str, EvidenceCard],
    candidate_ids: Sequence[str],
    weights: Mapping[str, float],
    *,
    pinned_ids: Sequence[str] = (),
    rejected_ids: Sequence[str] = (),
) -> dict[str, Any] | None:
    """Surface 1 potential blind-spot critique and 1 counterexample specimen against dominant taste."""
    pool = _dedup_pool(cards, list(pinned_ids) + list(candidate_ids), 36)
    if len(pool) < 2:
        return None
    norm_w = _normalize_weights(weights)
    top_pid = max(norm_w, key=lambda pid: norm_w[pid])
    top_persona = _PERSONA_MAP[top_pid]

    # Pick contrasting critique persona (lowest posterior or orthogonal durability/warmth pair)
    complement_order = {
        "tactile_warmth": "surface_durability",
        "gloss_restraint": "metallic_precision",
        "metallic_precision": "tactile_warmth",
        "surface_durability": "tactile_warmth",
        "color_chroma": "gloss_restraint",
    }
    critique_pid = complement_order.get(top_pid, "surface_durability")
    critique_persona = _PERSONA_MAP[critique_pid]

    target_pool = [sid for sid in pinned_ids if sid in cards] or pool
    target_sid = max(
        target_pool,
        key=lambda sid: (
            score_specimen_for_persona(cards[sid], top_persona)
            - 0.4 * score_specimen_for_persona(cards[sid], critique_persona)
        ),
    )

    rejected_set = set(rejected_ids)
    counter_candidates = [sid for sid in pool if sid != target_sid and sid not in rejected_set]
    if not counter_candidates:
        counter_candidates = [sid for sid in pool if sid != target_sid]
    if not counter_candidates:
        return None
    counter_sid = max(
        counter_candidates,
        key=lambda sid: score_specimen_for_persona(cards[sid], critique_persona),
    )

    return {
        "top_persona_id": top_persona.persona_id,
        "top_persona_label": top_persona.label_ko,
        "top_persona_weight": norm_w[top_pid],
        "critique_persona_id": critique_persona.persona_id,
        "critique_persona_label": critique_persona.label_ko,
        "target_specimen_id": target_sid,
        "counterexample_id": counter_sid,
        "blind_spot_warning": (
            f"현재 [{top_persona.label_ko}]({norm_w[top_pid]:.0%}) 방향이 우세합니다. "
            f"반대 비평가([{critique_persona.label_ko}]) 관점 주의: {top_persona.risk_warning_ko}"
        ),
        "question": (
            f"지금 선택한 {target_sid} 대신 대조 시편 {counter_sid}를 비교해 "
            f"[{critique_persona.label_ko}] 기준을 포기해도 괜찮은지 점검해 보세요."
        ),
    }


def build_committee_summary(
    cards: Mapping[str, EvidenceCard],
    candidate_ids: Sequence[str],
    session: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute current committee state for Track A session payloads."""
    raw_brief = str(session.get("raw_brief", ""))
    keep_terms = [str(x) for x in session.get("keep_terms", ())]
    avoid_terms = [str(x) for x in session.get("avoid_terms", ())]
    prior = init_committee_weights(raw_brief, keep_terms, avoid_terms)
    judgments: Sequence[Mapping[str, Any]] = session.get("pair_judgments", ())
    weights = update_committee_weights(prior, cards, judgments)
    seen_pairs = [(str(j["first_id"]), str(j["second_id"])) for j in judgments]
    rec_pair = select_committee_pair(cards, candidate_ids, weights, seen_pairs=seen_pairs)
    devils = generate_devils_advocate(
        cards,
        candidate_ids,
        weights,
        pinned_ids=session.get("pinned_ids", ()),
        rejected_ids=session.get("rejected_ids", ()),
    )
    ranked_personas = sorted(
        (
            {
                "persona_id": p.persona_id,
                "label_ko": p.label_ko,
                "weight": weights[p.persona_id],
                "description_ko": p.description_ko,
            }
            for p in DEFAULT_COMMITTEE_PERSONAS
        ),
        key=lambda row: (-float(row["weight"]), str(row["persona_id"])),
    )
    return {
        "weights": weights,
        "ranked_personas": ranked_personas,
        "top_persona": ranked_personas[0] if ranked_personas else None,
        "recommended_pair": rec_pair,
        "devils_advocate": devils,
    }


def benchmark_committee_simulation(
    cards: Mapping[str, EvidenceCard],
    *,
    max_clicks: int = 5,
    seed: int = 2025,
) -> dict[str, Any]:
    """Compare active pair selectors across latent user profiles on cluster-deduped held-out pairs."""
    cluster_ids = _dedup_pool(cards, sorted(cards), len(cards))
    if len(cluster_ids) < 12:
        raise ValueError("Simulation requires at least 12 deduplicated specimens.")

    rng = Random(seed)
    shuffled = list(cluster_ids)
    rng.shuffle(shuffled)
    split_idx = max(8, int(len(shuffled) * 0.7))
    train_pool = shuffled[:split_idx]
    test_pool = shuffled[split_idx:]
    if len(test_pool) < 6:
        test_pool = shuffled[-8:]

    # Build held-out discriminative pairs (where true preference gap is non-trivial >= 0.08)
    persona_scores: dict[str, dict[str, float]] = {
        sid: {p.persona_id: score_specimen_for_persona(cards[sid], p) for p in DEFAULT_COMMITTEE_PERSONAS}
        for sid in cluster_ids
    }
    diag_candidates = select_diagnostic_pairs(
        cards, train_pool, max_pairs=max_clicks * 3, pool_limit=min(36, len(train_pool))
    )
    all_train_pairs_base = [
        (train_pool[i], train_pool[j])
        for i in range(min(30, len(train_pool)))
        for j in range(i + 1, min(30, len(train_pool)))
    ]

    policies = ("random_pair", "single_facet", "hypothesis_committee")
    curves: dict[str, dict[int, list[float]]] = {
        pol: {k: [] for k in range(1, max_clicks + 1)} for pol in policies
    }

    for user_persona in DEFAULT_COMMITTEE_PERSONAS:
        user_pid = user_persona.persona_id
        true_scores = {sid: persona_scores[sid][user_pid] for sid in cluster_ids}
        heldout_pairs: list[tuple[str, str, str]] = []
        for i in range(len(test_pool)):
            for j in range(i + 1, len(test_pool)):
                a_id, b_id = test_pool[i], test_pool[j]
                diff = true_scores[a_id] - true_scores[b_id]
                if abs(diff) >= 0.08:
                    heldout_pairs.append((a_id, b_id, "A" if diff > 0 else "B"))
        if not heldout_pairs:
            continue

        for pol in policies:
            prior = init_committee_weights("차분한 소재", (), ())
            seen: list[tuple[str, str]] = []
            judgments: list[dict[str, str]] = []

            all_train_pairs = list(all_train_pairs_base)
            rng.shuffle(all_train_pairs)

            for click in range(1, max_clicks + 1):
                weights = update_committee_weights(prior, cards, judgments)
                chosen_pair: tuple[str, str] | None = None
                seen_norm = {tuple(sorted(p)) for p in seen}
                if pol == "hypothesis_committee":
                    qbc = select_committee_pair(
                        cards,
                        train_pool,
                        weights,
                        seen_pairs=seen,
                        pool_limit=min(36, len(train_pool)),
                    )
                    if qbc is not None:
                        chosen_pair = (str(qbc["first_id"]), str(qbc["second_id"]))
                elif pol == "single_facet":
                    for dp in diag_candidates:
                        if tuple(sorted((dp.first_id, dp.second_id))) not in seen_norm:
                            chosen_pair = (dp.first_id, dp.second_id)
                            break
                if chosen_pair is None:
                    for a_id, b_id in all_train_pairs:
                        if tuple(sorted((a_id, b_id))) not in seen_norm:
                            chosen_pair = (a_id, b_id)
                            break
                if chosen_pair is None:
                    break

                seen.append(chosen_pair)
                a_id, b_id = chosen_pair
                choice = "A" if true_scores[a_id] >= true_scores[b_id] else "B"
                judgments.append({"first_id": a_id, "second_id": b_id, "choice": choice})

                updated = update_committee_weights(prior, cards, judgments)
                correct = 0
                for ha, hb, gold in heldout_pairs:
                    scores_ha = persona_scores[ha]
                    scores_hb = persona_scores[hb]
                    pred_a = sum(
                        updated[p.persona_id] * scores_ha[p.persona_id]
                        for p in DEFAULT_COMMITTEE_PERSONAS
                    )
                    pred_b = sum(
                        updated[p.persona_id] * scores_hb[p.persona_id]
                        for p in DEFAULT_COMMITTEE_PERSONAS
                    )
                    pred = "A" if pred_a >= pred_b else "B"
                    if pred == gold:
                        correct += 1
                curves[pol][click].append(correct / len(heldout_pairs))

    summary: dict[str, Any] = {}
    for pol in policies:
        by_click = {
            f"click_{k}": round(sum(curves[pol][k]) / len(curves[pol][k]), 4)
            if curves[pol][k]
            else None
            for k in range(1, max_clicks + 1)
        }
        vals = [v for v in by_click.values() if v is not None]
        summary[pol] = {
            "by_click": by_click,
            "mean_accuracy_over_clicks": round(sum(vals) / len(vals), 4) if vals else None,
        }

    return {
        "cluster_count": len(cluster_ids),
        "train_pool": len(train_pool),
        "test_pool": len(test_pool),
        "personas_evaluated": len(DEFAULT_COMMITTEE_PERSONAS),
        "max_clicks": max_clicks,
        "policies": summary,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sim_p = sub.add_parser("simulate", help="Simulate active pair selection across latent personas")
    sim_p.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    sim_p.add_argument("--no-workbook", action="store_true")
    sim_p.add_argument("--max-clicks", type=int, default=5)
    sim_p.add_argument("--seed", type=int, default=2025)
    sim_p.add_argument("--out", type=Path)

    args = parser.parse_args(argv)
    try:
        if args.command == "simulate":
            cat_dir = args.catalog.expanduser()
            wb = None if args.no_workbook else discover_default_workbook(cat_dir)
            cards = load_evidence_cards(cat_dir, workbook_path=wb)
            report = benchmark_committee_simulation(
                cards, max_clicks=args.max_clicks, seed=args.seed
            )
            if args.out is not None:
                _save_outside_repo_json(args.out, report)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
