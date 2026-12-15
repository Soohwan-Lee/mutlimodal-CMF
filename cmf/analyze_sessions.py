"""Aggregate M2 Track A/B pilot sessions into privacy-safe M3 evaluation metrics."""

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
import csv
import json
import os
from pathlib import Path
from statistics import mean, quantiles
from typing import Any

from cmf.sessions import (
    DEFAULT_SESSIONS_DIR,
    GRP_CONDITIONS,
    IND_CONDITIONS,
    compute_ind_transfer_metrics,
    evaluate_transfer_agreement,
)


def _validate_external_output(path: Path) -> Path:
    expanded = path.expanduser()
    if expanded.is_symlink():
        raise ValueError("Output CSV path cannot be a symbolic link.")
    resolved = expanded.resolve()
    repository = Path(__file__).resolve().parents[1]
    if resolved.is_relative_to(repository):
        raise ValueError("Summary CSV output must reside outside this repository.")
    return resolved


def _percentile_ms(samples: Sequence[float], pct: int) -> float | None:
    if not samples:
        return None
    ordered = sorted(float(s) for s in samples)
    if len(ordered) == 1:
        return round(ordered[0], 3)
    cuts = quantiles(ordered, n=100, method="inclusive")
    idx = min(98, max(0, pct - 1))
    return round(cuts[idx], 3)


def _mean_or_none(values: Sequence[float]) -> float | None:
    return round(mean(values), 4) if values else None


def _load_events(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    events: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if line:
                events.append(json.loads(line))
    return events


def _aggregate_ind_bucket(records: Sequence[tuple[dict[str, Any], list[dict[str, Any]]]]) -> dict[str, object]:
    if not records:
        return {
            "session_count": 0,
            "mean_pinned": None,
            "mean_rejected": None,
            "mean_physical_checks": None,
            "mean_pair_judgments": None,
            "total_focus_pins": 0,
            "mean_focus_pins": None,
            "total_undo_events": 0,
            "mean_undo_events": None,
            "hypothesis_approval": {
                "ai_proposed": 0,
                "user_approved": 0,
                "user_edited": 0,
                "user_rejected": 0,
            },
            "reflection": {"restored": 0, "discovered": 0, "mixed": 0, "unset": 0},
            "transfer": {
                "paired_partner_sessions": 0,
                "mean_self_partner_agreement": None,
                "paired_retest_sessions": 0,
                "mean_self_retest_agreement": None,
            },
            "latency_ms": {"sample_count": 0, "p50": None, "p95": None},
        }

    pins: list[float] = []
    rejects: list[float] = []
    checks: list[float] = []
    pairs: list[float] = []
    focus_pins_per_session: list[float] = []
    undos_per_session: list[float] = []
    hyp_counts: Counter[str] = Counter()
    refl_counts: Counter[str] = Counter()
    partner_rates: list[float] = []
    retest_rates: list[float] = []
    latencies: list[float] = []

    for state, events in records:
        pins.append(float(len(state.get("pinned_ids", ()))))
        rejects.append(float(len(state.get("rejected_ids", ()))))
        checks.append(float(len(state.get("physical_check_queue", ()))))
        pair_items = list(state.get("pair_judgments", ()))
        pairs.append(float(len(pair_items)))

        focus_count = 0
        for item in pair_items:
            if item.get("visual_focus_point") is not None:
                focus_count += 1
            status = str(item.get("hypothesis_status") or "ai_proposed")
            hyp_counts[status] += 1
        focus_pins_per_session.append(float(focus_count))

        undo_count = sum(
            1
            for ev in events
            if ev.get("event_type") == "undo" and ev.get("payload", {}).get("undone", True)
        )
        undos_per_session.append(float(undo_count))

        for ev in events:
            if ev.get("event_type") == "search":
                lat = ev.get("payload", {}).get("latency_ms")
                if isinstance(lat, (int, float)):
                    latencies.append(float(lat))

        refl_type = str((state.get("reflection") or {}).get("type") or "").strip()
        refl_counts[refl_type if refl_type in ("restored", "discovered", "mixed") else "unset"] += 1

        tm = compute_ind_transfer_metrics(state)
        sp = tm.get("self_partner_agreement")
        if isinstance(sp, (int, float)):
            partner_rates.append(float(sp))
        sr = tm.get("self_retest_agreement")
        if isinstance(sr, (int, float)):
            retest_rates.append(float(sr))

    return {
        "session_count": len(records),
        "mean_pinned": _mean_or_none(pins),
        "mean_rejected": _mean_or_none(rejects),
        "mean_physical_checks": _mean_or_none(checks),
        "mean_pair_judgments": _mean_or_none(pairs),
        "total_focus_pins": int(sum(focus_pins_per_session)),
        "mean_focus_pins": _mean_or_none(focus_pins_per_session),
        "total_undo_events": int(sum(undos_per_session)),
        "mean_undo_events": _mean_or_none(undos_per_session),
        "hypothesis_approval": {
            "ai_proposed": hyp_counts["ai_proposed"],
            "user_approved": hyp_counts["user_approved"],
            "user_edited": hyp_counts["user_edited"],
            "user_rejected": hyp_counts["user_rejected"],
        },
        "reflection": {
            "restored": refl_counts["restored"],
            "discovered": refl_counts["discovered"],
            "mixed": refl_counts["mixed"],
            "unset": refl_counts["unset"],
        },
        "transfer": {
            "paired_partner_sessions": len(partner_rates),
            "mean_self_partner_agreement": _mean_or_none(partner_rates),
            "paired_retest_sessions": len(retest_rates),
            "mean_self_retest_agreement": _mean_or_none(retest_rates),
        },
        "latency_ms": {
            "sample_count": len(latencies),
            "p50": _percentile_ms(latencies, 50),
            "p95": _percentile_ms(latencies, 95),
        },
    }


def analyze_ind_sessions(sessions_dir: Path = DEFAULT_SESSIONS_DIR) -> dict[str, object]:
    """Compute privacy-safe numeric/categorical aggregates across Track A sessions."""
    base = sessions_dir.expanduser()
    by_cond: dict[str, list[tuple[dict[str, Any], list[dict[str, Any]]]]] = {
        cond: [] for cond in IND_CONDITIONS
    }
    all_records: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []

    if base.is_dir():
        for state_path in sorted(base.glob("ind_*.state.json")):
            state = json.loads(state_path.read_text(encoding="utf-8"))
            sid = str(state.get("session_id", state_path.stem.removeprefix("ind_").removesuffix(".state")))
            events = _load_events(base / f"ind_{sid}.events.jsonl")
            cond = str(state.get("condition", "unknown"))
            by_cond.setdefault(cond, []).append((state, events))
            all_records.append((state, events))

    return {
        "overall": _aggregate_ind_bucket(all_records),
        "by_condition": {
            cond: _aggregate_ind_bucket(items) for cond, items in by_cond.items()
        },
    }


def _aggregate_grp_bucket(records: Sequence[tuple[dict[str, Any], list[dict[str, Any]]]]) -> dict[str, object]:
    if not records:
        return {
            "session_count": 0,
            "revealed_count": 0,
            "transfer_revealed_count": 0,
            "total_peer_predictions": 0,
            "mean_peer_hit_rate": None,
            "mean_peer_brier": None,
            "mean_peer_jaccard": None,
            "mean_peer_exact_match_rate": None,
            "mean_peer_jaccard_brier": None,
            "divergence_types": {
                "same_words_different_picks": 0,
                "different_words_same_picks": 0,
                "same_picks_different_reasons": 0,
                "different_words_different_picks": 0,
                "aligned": 0,
            },
            "mean_rule_count": None,
            "mean_approved_rule_count": None,
            "max_rule_version_depth": 0,
            "mean_physical_check_queue": None,
            "transfer": {
                "evaluated_sessions": 0,
                "mean_pairwise_agreement_rate": None,
                "mean_constraint_satisfaction_rate": None,
            },
            "reveal_latency_ms": {"sample_count": 0, "p50": None, "p95": None},
        }

    revealed_count = 0
    transfer_revealed_count = 0
    total_peer_preds = 0
    hit_rates: list[float] = []
    briers: list[float] = []
    jaccards: list[float] = []
    exact_matches: list[float] = []
    jaccard_briers: list[float] = []
    div_counts: Counter[str] = Counter()
    rule_counts: list[float] = []
    approved_rule_counts: list[float] = []
    max_version = 0
    check_counts: list[float] = []
    pairwise_rates: list[float] = []
    constraint_rates: list[float] = []
    latencies: list[float] = []

    for state, events in records:
        if state.get("revealed"):
            revealed_count += 1
        if state.get("transfer_revealed"):
            transfer_revealed_count += 1

        peer = state.get("peer_prediction_metrics") or {}
        total_peer_preds += int(peer.get("total_predictions", 0) or 0)
        if isinstance(peer.get("hit_rate"), (int, float)):
            hit_rates.append(float(peer["hit_rate"]))
        if isinstance(peer.get("mean_brier"), (int, float)):
            briers.append(float(peer["mean_brier"]))
        if isinstance(peer.get("mean_jaccard"), (int, float)):
            jaccards.append(float(peer["mean_jaccard"]))
        if isinstance(peer.get("exact_match_rate"), (int, float)):
            exact_matches.append(float(peer["exact_match_rate"]))
        if isinstance(peer.get("mean_jaccard_brier"), (int, float)):
            jaccard_briers.append(float(peer["mean_jaccard_brier"]))

        for diag in state.get("diagnosis_items", ()):
            div_counts[str(diag.get("divergence_type", "aligned"))] += 1

        rules = list(state.get("rules", ()))
        rule_counts.append(float(len(rules)))
        approved = [r for r in rules if r.get("status") == "team_approved"]
        approved_rule_counts.append(float(len(approved)))
        for r in rules:
            ver = int(r.get("version", 1) or 1)
            if ver > max_version:
                max_version = ver

        check_counts.append(float(len(state.get("physical_check_queue", ()))))

        tm = evaluate_transfer_agreement(state)
        if isinstance(tm.get("pairwise_agreement_rate"), (int, float)):
            pairwise_rates.append(float(tm["pairwise_agreement_rate"]))
        if isinstance(tm.get("constraint_satisfaction_rate"), (int, float)):
            constraint_rates.append(float(tm["constraint_satisfaction_rate"]))

        for ev in events:
            if ev.get("event_type") == "simultaneous_reveal":
                lat = ev.get("payload", {}).get("latency_ms")
                if isinstance(lat, (int, float)):
                    latencies.append(float(lat))

    return {
        "session_count": len(records),
        "revealed_count": revealed_count,
        "transfer_revealed_count": transfer_revealed_count,
        "total_peer_predictions": total_peer_preds,
        "mean_peer_hit_rate": _mean_or_none(hit_rates),
        "mean_peer_brier": _mean_or_none(briers),
        "mean_peer_jaccard": _mean_or_none(jaccards),
        "mean_peer_exact_match_rate": _mean_or_none(exact_matches),
        "mean_peer_jaccard_brier": _mean_or_none(jaccard_briers),
        "divergence_types": {
            "same_words_different_picks": div_counts["same_words_different_picks"],
            "different_words_same_picks": div_counts["different_words_same_picks"],
            "same_picks_different_reasons": div_counts["same_picks_different_reasons"],
            "different_words_different_picks": div_counts["different_words_different_picks"],
            "aligned": div_counts["aligned"],
        },
        "mean_rule_count": _mean_or_none(rule_counts),
        "mean_approved_rule_count": _mean_or_none(approved_rule_counts),
        "max_rule_version_depth": max_version,
        "mean_physical_check_queue": _mean_or_none(check_counts),
        "transfer": {
            "evaluated_sessions": len(pairwise_rates),
            "mean_pairwise_agreement_rate": _mean_or_none(pairwise_rates),
            "mean_constraint_satisfaction_rate": _mean_or_none(constraint_rates),
        },
        "reveal_latency_ms": {
            "sample_count": len(latencies),
            "p50": _percentile_ms(latencies, 50),
            "p95": _percentile_ms(latencies, 95),
        },
    }


def analyze_grp_sessions(sessions_dir: Path = DEFAULT_SESSIONS_DIR) -> dict[str, object]:
    """Compute privacy-safe numeric/categorical aggregates across Track B sessions."""
    base = sessions_dir.expanduser()
    by_cond: dict[str, list[tuple[dict[str, Any], list[dict[str, Any]]]]] = {
        cond: [] for cond in GRP_CONDITIONS
    }
    all_records: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []

    if base.is_dir():
        for state_path in sorted(base.glob("grp_*.state.json")):
            state = json.loads(state_path.read_text(encoding="utf-8"))
            sid = str(state.get("session_id", state_path.stem.removeprefix("grp_").removesuffix(".state")))
            events = _load_events(base / f"grp_{sid}.events.jsonl")
            cond = str(state.get("condition", "unknown"))
            by_cond.setdefault(cond, []).append((state, events))
            all_records.append((state, events))

    return {
        "overall": _aggregate_grp_bucket(all_records),
        "by_condition": {
            cond: _aggregate_grp_bucket(items) for cond, items in by_cond.items()
        },
    }


def _flatten_metrics(prefix: str, obj: Mapping[str, Any], out: list[tuple[str, object]]) -> None:
    for key, val in obj.items():
        name = f"{prefix}_{key}" if prefix else str(key)
        if isinstance(val, Mapping):
            _flatten_metrics(name, val, out)
        else:
            out.append((name, "" if val is None else val))


def write_summary_csv(path: Path, summary: Mapping[str, object]) -> Path:
    """Write tidy condition-level metrics CSV outside the git repository (0o600)."""
    dest = _validate_external_output(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    rows: list[list[object]] = []
    for track_key in ("ind", "grp"):
        section = summary.get(track_key)
        if not isinstance(section, Mapping):
            continue
        by_cond = section.get("by_condition", {})
        if isinstance(by_cond, Mapping):
            for cond, metrics in by_cond.items():
                if not isinstance(metrics, Mapping):
                    continue
                flat: list[tuple[str, object]] = []
                _flatten_metrics("", metrics, flat)
                for metric_name, val in flat:
                    rows.append([track_key, cond, metric_name, val])
        overall = section.get("overall")
        if isinstance(overall, Mapping):
            flat_ov: list[tuple[str, object]] = []
            _flatten_metrics("", overall, flat_ov)
            for metric_name, val in flat_ov:
                rows.append([track_key, "overall", metric_name, val])

    tmp = dest.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["track", "condition", "metric", "value"])
        writer.writerows(rows)
    os.replace(tmp, dest)
    return dest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sessions-dir", type=Path, default=DEFAULT_SESSIONS_DIR)
    parser.add_argument("--track", choices=("all", "ind", "grp"), default="all")
    parser.add_argument("--csv-out", type=Path, help="Optional outside-repo CSV summary output")
    args = parser.parse_args(argv)

    summary: dict[str, object] = {}
    try:
        if args.track in ("all", "ind"):
            summary["ind"] = analyze_ind_sessions(args.sessions_dir)
        if args.track in ("all", "grp"):
            summary["grp"] = analyze_grp_sessions(args.sessions_dir)
        if args.csv_out is not None:
            written = write_summary_csv(args.csv_out, summary)
            summary["csv_out"] = str(written)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.exit(1, f"{exc}\n")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
