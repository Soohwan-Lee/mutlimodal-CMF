"""Local, participant-held-out evaluation and catalog search."""

import argparse
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
import csv
import json
from math import isclose, log2
import os
from pathlib import Path
from random import Random
from statistics import mean, quantiles

from cmf.generation import RetrievalIndex, group_shortlist
from cmf.ingest import load_catalog, load_response_sets, load_responses
from cmf.splits import build_manifest


Response = tuple[str, str, str]
Ranking = Sequence[tuple[str, float]]
Metrics = dict[str, float]
GroupScores = defaultdict[str, defaultdict[str, list[Metrics]]]

DEFAULT_RESPONSES = Path.home() / "Desktop/github/smartCMF-quantitative/data/responses_long.csv"
DEFAULT_CATALOG = Path.home() / "Desktop/CMF-private/raw/2025"
TOP_K = (1, 5, 10)
METHODS = ("raw", "expanded")
BOOTSTRAP_RESAMPLES = 5_000


def _rank_bounds(ranking: Ranking, target: str) -> tuple[int, int] | None:
    score = next((score for specimen, score in ranking if specimen == target), None)
    if score is None:
        return None

    preceding = 0
    tied = 0
    for _, other_score in ranking:
        if isclose(score, other_score, rel_tol=0, abs_tol=1e-12):
            tied += 1
        elif other_score > score:
            preceding += 1
    return preceding, tied


def rank_metrics(ranking: Ranking, target: str) -> Metrics:
    """Compute expected exact-target metrics over uniform permutations of ties."""
    bounds = _rank_bounds(ranking, target)
    if bounds is None:
        return {key: 0.0 for key in ("top1", "top5", "top10", "mrr", "ndcg10")}

    preceding, tied = bounds
    positions = range(preceding + 1, preceding + tied + 1)
    metrics = {f"top{k}": sum(position <= k for position in positions) / tied for k in TOP_K}
    metrics["mrr"] = mean(1 / position for position in positions)
    metrics["ndcg10"] = sum(1 / log2(position + 1) for position in positions if position <= 10) / tied
    return metrics


def expected_rank(ranking: Ranking, target: str) -> float | None:
    """Compute the expected 1-based rank over uniform tie permutations."""
    bounds = _rank_bounds(ranking, target)
    if bounds is None:
        return None
    preceding, tied = bounds
    return preceding + (tied + 1) / 2.0


def _average(metrics: Sequence[Metrics]) -> Metrics:
    return {key: mean(row[key] for row in metrics) for key in metrics[0]}


def _paired_bootstrap(
    baseline: Sequence[Metrics], comparison: Sequence[Metrics], metric: str
) -> Metrics:
    differences = [
        right[metric] - left[metric] for left, right in zip(baseline, comparison, strict=True)
    ]
    unit_count = len(differences)
    rng = Random(42)
    replicates = [
        sum(rng.choices(differences, k=unit_count)) / unit_count
        for _ in range(BOOTSTRAP_RESAMPLES)
    ]
    percentiles = quantiles(replicates, n=200, method="inclusive")
    return {
        "difference": mean(differences),
        "lower_95": percentiles[4],
        "upper_95": percentiles[194],
    }


def _partition(responses: Iterable[Response]) -> dict[str, list[tuple[str, str]]]:
    by_participant = defaultdict(list)
    for participant, specimen, query in responses:
        by_participant[participant].append((specimen, query))
    return dict(by_participant)


def _training_documents(
    by_participant: dict[str, list[tuple[str, str]]], held_out: set[str]
) -> dict[str, str]:
    documents = defaultdict(list)
    for participant, responses in by_participant.items():
        if participant not in held_out:
            for specimen, query in responses:
                documents[specimen].append(query)
    return {specimen: "\n".join(queries) for specimen, queries in documents.items()}


def _iter_lopo_evaluations(
    responses: Iterable[Response],
    max_folds: int | None = None,
    *,
    specimen_sets: Mapping[str, str] | None = None,
) -> tuple[list[str], list[str], set[int], int, Iterator[tuple[str, str, str | None, str, Ranking, Ranking]]]:
    by_participant = _partition(responses)
    if len(by_participant) < 2:
        raise ValueError("LOPO requires responses from at least two participants.")
    if max_folds is not None and max_folds < 1:
        raise ValueError("max_folds must be positive.")

    participants = sorted(by_participant)
    Random(42).shuffle(participants)
    folds = participants[:max_folds]
    candidate_counts: set[int] = set()
    missing_targets = 0

    for participant in folds:
        documents = _training_documents(by_participant, {participant})
        for target, _ in by_participant[participant]:
            if target not in documents:
                missing_targets += 1

    def _generate() -> Iterator[tuple[str, str, str | None, str, Ranking, Ranking]]:
        for participant in folds:
            documents = _training_documents(by_participant, {participant})
            indices: dict[str | None, RetrievalIndex] = {}
            for target, query in by_participant[participant]:
                response_set = specimen_sets[target] if specimen_sets is not None else None
                if response_set not in indices:
                    candidates = (
                        documents
                        if specimen_sets is None
                        else {
                            specimen: profile
                            for specimen, profile in documents.items()
                            if specimen_sets[specimen] == response_set
                        }
                    )
                    candidate_counts.add(len(candidates))
                    indices[response_set] = RetrievalIndex(candidates)
                index = indices[response_set]
                raw_ranking = index.rank(query, expand=False)
                expanded_ranking = index.rank(query, expand=True)
                yield participant, target, response_set, query, raw_ranking, expanded_ranking

    return participants, folds, candidate_counts, missing_targets, _generate()


def evaluate_lopo(
    responses: Iterable[Response],
    max_folds: int | None = None,
    *,
    specimen_sets: Mapping[str, str] | None = None,
) -> dict:
    participants, folds, candidate_counts, missing_targets, stream = _iter_lopo_evaluations(
        responses, max_folds, specimen_sets=specimen_sets
    )
    participant_scores: dict[str, dict[str, list[Metrics]]] = defaultdict(
        lambda: {method: [] for method in METHODS}
    )
    by_set_participant_scores: dict[str, dict[str, dict[str, list[Metrics]]]] = defaultdict(
        lambda: defaultdict(lambda: {method: [] for method in METHODS})
    )
    evaluated_queries = 0

    for participant, target, response_set, _, raw_ranking, expanded_ranking in stream:
        evaluated_queries += 1
        rankings = {"raw": raw_ranking, "expanded": expanded_ranking}
        for method in METHODS:
            metric_row = rank_metrics(rankings[method], target)
            participant_scores[participant][method].append(metric_row)
            if response_set is not None:
                by_set_participant_scores[response_set][participant][method].append(metric_row)

    fold_scores: dict[str, list[Metrics]] = {
        method: [_average(participant_scores[participant][method]) for participant in folds]
        for method in METHODS
    }

    report: dict[str, object] = {
        "scope": "global" if specimen_sets is None else "within-set",
        "folds": len(folds),
        "available_folds": len(participants),
        "queries": evaluated_queries,
        "candidate_counts": sorted(candidate_counts),
        "missing_training_targets": missing_targets,
        "participant_macro": {method: _average(scores) for method, scores in fold_scores.items()},
        "paired_participant_bootstrap": {
            "resamples": BOOTSTRAP_RESAMPLES,
            "top5_expanded_minus_raw": _paired_bootstrap(
                fold_scores["raw"], fold_scores["expanded"], "top5"
            ),
        },
    }

    if specimen_sets is not None and by_set_participant_scores:
        by_set: dict[str, dict[str, object]] = {}
        for set_id in sorted(by_set_participant_scores):
            part_map = by_set_participant_scores[set_id]
            raw_part = [_average(part_map[p]["raw"]) for p in sorted(part_map)]
            exp_part = [_average(part_map[p]["expanded"]) for p in sorted(part_map)]
            raw_mean = _average(raw_part)
            exp_mean = _average(exp_part)
            by_set[set_id] = {
                "participants": len(part_map),
                "queries": sum(len(part_map[p]["raw"]) for p in part_map),
                "raw": raw_mean,
                "expanded": exp_mean,
                "top5_expanded_minus_raw": exp_mean["top5"] - raw_mean["top5"],
            }
        set_raw_macro = _average([by_set[s]["raw"] for s in sorted(by_set)])  # type: ignore[arg-type]
        set_exp_macro = _average([by_set[s]["expanded"] for s in sorted(by_set)])  # type: ignore[arg-type]
        report["by_set"] = by_set
        report["set_macro"] = {
            "sets": len(by_set),
            "raw": set_raw_macro,
            "expanded": set_exp_macro,
            "top5_expanded_minus_raw": set_exp_macro["top5"] - set_raw_macro["top5"],
        }

    return report


def _collect_error_details(
    responses: Iterable[Response],
    *,
    specimen_sets: Mapping[str, str] | None = None,
    max_folds: int | None = None,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    participants, folds, candidate_counts, missing_targets, stream = _iter_lopo_evaluations(
        responses, max_folds, specimen_sets=specimen_sets
    )
    per_specimen: dict[str, list[dict[str, float | str]]] = defaultdict(list)
    query_cases: list[dict[str, object]] = []
    total_queries = 0
    dropped_queries = 0
    gained_queries = 0
    net_top5_change = 0.0

    for _, target, response_set, query, raw_ranking, expanded_ranking in stream:
        total_queries += 1
        raw_metrics = rank_metrics(raw_ranking, target)
        exp_metrics = rank_metrics(expanded_ranking, target)
        raw_rank = expected_rank(raw_ranking, target)
        exp_rank = expected_rank(expanded_ranking, target)
        delta_top5 = exp_metrics["top5"] - raw_metrics["top5"]
        delta_mrr = exp_metrics["mrr"] - raw_metrics["mrr"]
        net_top5_change += delta_top5

        set_label = response_set if response_set is not None else "global"
        per_specimen[target].append(
            {
                "set_id": set_label,
                "raw_top1": raw_metrics["top1"],
                "raw_top5": raw_metrics["top5"],
                "expanded_top5": exp_metrics["top5"],
                "delta_top5": delta_top5,
                "raw_mrr": raw_metrics["mrr"],
                "expanded_mrr": exp_metrics["mrr"],
                "delta_mrr": delta_mrr,
                "dropped": 1.0 if delta_top5 < -1e-12 else 0.0,
                "gained": 1.0 if delta_top5 > 1e-12 else 0.0,
            }
        )
        if delta_top5 < -1e-12:
            dropped_queries += 1
            query_cases.append(
                {
                    "outcome_label": "dropped_top5",
                    "set_id": set_label,
                    "specimen_id": target,
                    "raw_rank": raw_rank,
                    "expanded_rank": exp_rank,
                    "raw_top5": raw_metrics["top5"],
                    "expanded_top5": exp_metrics["top5"],
                    "query_text": query,
                }
            )
        elif delta_top5 > 1e-12:
            gained_queries += 1
            query_cases.append(
                {
                    "outcome_label": "gained_top5",
                    "set_id": set_label,
                    "specimen_id": target,
                    "raw_rank": raw_rank,
                    "expanded_rank": exp_rank,
                    "raw_top5": raw_metrics["top5"],
                    "expanded_top5": exp_metrics["top5"],
                    "query_text": query,
                }
            )

    specimen_rows: list[dict[str, object]] = []
    for specimen_id in sorted(per_specimen):
        rows = per_specimen[specimen_id]
        specimen_rows.append(
            {
                "specimen_id": specimen_id,
                "set_id": rows[0]["set_id"],
                "queries": len(rows),
                "raw_top1": mean(float(r["raw_top1"]) for r in rows),
                "raw_top5": mean(float(r["raw_top5"]) for r in rows),
                "expanded_top5": mean(float(r["expanded_top5"]) for r in rows),
                "delta_top5": mean(float(r["delta_top5"]) for r in rows),
                "raw_mrr": mean(float(r["raw_mrr"]) for r in rows),
                "expanded_mrr": mean(float(r["expanded_mrr"]) for r in rows),
                "delta_mrr": mean(float(r["delta_mrr"]) for r in rows),
                "top5_dropped_count": int(sum(float(r["dropped"]) for r in rows)),
                "top5_gained_count": int(sum(float(r["gained"]) for r in rows)),
            }
        )

    summary = {
        "scope": "global" if specimen_sets is None else "within-set",
        "folds": len(folds),
        "available_folds": len(participants),
        "candidate_counts": sorted(candidate_counts),
        "missing_training_targets": missing_targets,
        "total_queries": total_queries,
        "top5_dropped_queries": dropped_queries,
        "top5_gained_queries": gained_queries,
        "net_top5_change": net_top5_change,
        "specimens_evaluated": len(specimen_rows),
        "specimen_rows": specimen_rows,
    }
    return summary, query_cases


def _finalize_error_summary(summary: dict[str, object], top_n: int) -> dict[str, object]:
    rows: list[dict[str, object]] = summary.pop("specimen_rows")  # type: ignore[assignment]
    summary["worst_raw_specimens"] = sorted(
        rows,
        key=lambda row: (float(row["raw_top5"]), float(row["raw_mrr"]), str(row["specimen_id"])),
    )[:top_n]
    summary["biggest_expansion_drops"] = sorted(
        rows,
        key=lambda row: (float(row["delta_top5"]), float(row["delta_mrr"]), str(row["specimen_id"])),
    )[:top_n]
    return summary


def summarize_specimen_errors(
    responses: Iterable[Response],
    *,
    specimen_sets: Mapping[str, str] | None = None,
    max_folds: int | None = None,
    top_n: int = 20,
) -> dict[str, object]:
    """Summarize per-specimen raw retrieval failures and expansion regressions without exposing queries."""
    summary, _ = _collect_error_details(
        responses, specimen_sets=specimen_sets, max_folds=max_folds
    )
    return _finalize_error_summary(summary, top_n)


def _open_private(path: str, flags: int) -> int:
    return os.open(path, flags, 0o600)


def _export_blinded_cases(path: Path, cases: Sequence[dict[str, object]], max_per_label: int) -> Path:
    expanded = path.expanduser()
    if expanded.is_symlink():
        raise ValueError("Case export path cannot be a symbolic link.")
    destination = expanded.resolve()
    repository = Path(__file__).resolve().parents[1]
    if destination.is_relative_to(repository):
        raise ValueError("Case export CSV must be saved outside this repository.")
    destination.parent.mkdir(parents=True, exist_ok=True)

    rng = Random(42)
    dropped = [c for c in cases if c["outcome_label"] == "dropped_top5"]
    gained = [c for c in cases if c["outcome_label"] == "gained_top5"]
    rng.shuffle(dropped)
    rng.shuffle(gained)
    selected = dropped[:max_per_label] + gained[:max_per_label]
    rng.shuffle(selected)

    fieldnames = [
        "case_id",
        "outcome_label",
        "set_id",
        "specimen_id",
        "raw_rank",
        "expanded_rank",
        "raw_top5",
        "expanded_top5",
        "query_text",
        "negation",
        "metaphor",
        "color_material_confusion",
        "generic_modifier",
        "notes",
    ]
    with open(destination, "x", encoding="utf-8-sig", newline="", opener=_open_private) as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index, case in enumerate(selected, 1):
            writer.writerow(
                {
                    "case_id": f"CASE-{index:03d}",
                    "outcome_label": case["outcome_label"],
                    "set_id": case["set_id"],
                    "specimen_id": case["specimen_id"],
                    "raw_rank": case["raw_rank"],
                    "expanded_rank": case["expanded_rank"],
                    "raw_top5": case["raw_top5"],
                    "expanded_top5": case["expanded_top5"],
                    "query_text": case["query_text"],
                    "negation": "",
                    "metaphor": "",
                    "color_material_confusion": "",
                    "generic_modifier": "",
                    "notes": "",
                }
            )
    return destination


def evaluate_groups(
    responses: Iterable[Response],
    k: int = 3,
    max_teams: int | None = None,
    *,
    specimen_sets: Mapping[str, str] | None = None,
    trials_per_team: int = 10,
) -> dict:
    """Compare shortlist coverage in controlled teams from real response data."""
    by_participant = _partition(responses)
    if len(by_participant) < 4:
        raise ValueError("Group evaluation requires at least four participants.")
    if k < 1 or (max_teams is not None and max_teams < 1) or trials_per_team < 1:
        raise ValueError("k, max_teams, and trials_per_team must be positive.")

    # Members need a common specimen set to construct both conditions.
    cohorts = defaultdict(list)
    queries = {participant: dict(rows) for participant, rows in by_participant.items()}
    for participant in sorted(queries):
        cohorts[tuple(sorted(queries[participant]))].append(participant)

    scores: GroupScores = defaultdict(lambda: defaultdict(list))
    rng = Random(42)
    teams = 0
    candidate_counts = set()
    for specimen_ids, members in sorted(cohorts.items()):
        rng.shuffle(members)
        for start in range(0, len(members) - 2, 3):
            team = members[start:start + 3]
            documents = _training_documents(by_participant, set(team))
            if specimen_sets is not None:
                response_set, *other_sets = {specimen_sets[specimen] for specimen in specimen_ids}
                if other_sets:
                    continue
                documents = {
                    specimen: profile for specimen, profile in documents.items()
                    if specimen_sets[specimen] == response_set
                }
            eligible = sorted(set(specimen_ids).intersection(documents))
            if len(eligible) < 3 or len(documents) < k:
                continue
            candidate_counts.add(len(documents))
            index = RetrievalIndex(documents)
            ranking_cache = {}
            team_scores: GroupScores = defaultdict(lambda: defaultdict(list))
            for trial in range(trials_per_team):
                first, second, third = rng.sample(eligible, 3)
                shuffled_team = team[trial % 3:] + team[:trial % 3]
                scenarios = {
                    "same_target": (first, first, first),
                    "minority_target": (first, first, second),
                    "distinct_targets": (first, second, third),
                }
                for scenario, targets in scenarios.items():
                    rankings = {}
                    for member, target in zip(shuffled_team, targets):
                        key = member, target
                        if key not in ranking_cache:
                            ranking_cache[key] = index.rank(queries[member][target])
                        rankings[member] = ranking_cache[key]
                    for method, minority_aware in (("mean", False), ("minority_aware", True)):
                        shortlist = group_shortlist(rankings, k, minority_aware=minority_aware)
                        chosen = {pick.specimen_id for pick in shortlist}
                        covered = [target in chosen for target in targets]
                        metrics = {
                            "member_target_recall": mean(covered),
                            "all_targets_covered": float(all(covered)),
                        }
                        if scenario == "minority_target":
                            metrics["majority_target_recall"] = float(covered[0])
                            metrics["minority_target_recall"] = float(covered[-1])
                        team_scores[scenario][method].append(metrics)
            for scenario, methods in team_scores.items():
                for method, rows in methods.items():
                    scores[scenario][method].append(_average(rows))
            teams += 1
            if teams == max_teams:
                break
        if teams == max_teams:
            break

    if teams == 0:
        raise ValueError("No eligible three-person teams with at least three shared training targets.")
    split_target = scores["minority_target"]
    return {
        "scope": "global" if specimen_sets is None else "within-set",
        "teams": teams,
        "trials_per_team": trials_per_team,
        "shortlist_size": k,
        "candidate_counts": sorted(candidate_counts),
        "team_macro": {
            scenario: {method: _average(rows) for method, rows in methods.items()}
            for scenario, methods in scores.items()
        },
        "paired_team_bootstrap": {
            "resamples": BOOTSTRAP_RESAMPLES,
            "two_to_one_minority_aware_minus_mean": {
                metric: _paired_bootstrap(
                    split_target["mean"], split_target["minority_aware"], metric
                )
                for metric in ("minority_target_recall", "majority_target_recall")
            },
        },
    }


def _positive_int(value: str) -> int:
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    lopo = commands.add_parser("lopo", help="compare raw and expanded queries with LOPO")
    lopo.add_argument("--responses", type=Path, default=DEFAULT_RESPONSES)
    lopo.add_argument("--max-folds", type=_positive_int)
    lopo.add_argument("--scope", choices=("within-set", "global"), default="within-set")

    group = commands.add_parser("group", help="compare group shortlists on synthetic teams")
    group.add_argument("--responses", type=Path, default=DEFAULT_RESPONSES)
    group.add_argument("--max-teams", type=_positive_int)
    group.add_argument("--top", type=_positive_int, default=3)
    group.add_argument("--trials-per-team", type=_positive_int, default=10)
    group.add_argument("--scope", choices=("within-set", "global"), default="within-set")

    errors = commands.add_parser("errors", help="summarize per-specimen retrieval errors")
    errors.add_argument("--responses", type=Path, default=DEFAULT_RESPONSES)
    errors.add_argument("--max-folds", type=_positive_int)
    errors.add_argument("--scope", choices=("within-set", "global"), default="within-set")
    errors.add_argument("--top", type=_positive_int, default=20)
    errors.add_argument("--export-cases", type=Path, help="blinded CSV output outside this repo")

    search = commands.add_parser("search", help="search the locally stored catalog")
    search.add_argument("query")
    search.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    search.add_argument("--top", type=_positive_int, default=5)
    search.add_argument("--expand", action="store_true")

    args = parser.parse_args(argv)
    try:
        if args.command in ("lopo", "group", "errors"):
            response_path = args.responses.expanduser()
            responses = load_responses(response_path)
            specimen_sets = load_response_sets(response_path) if args.scope == "within-set" else None
            if args.command == "lopo":
                result = evaluate_lopo(responses, args.max_folds, specimen_sets=specimen_sets)
                config: dict[str, object] = {
                    "command": "lopo",
                    "scope": args.scope,
                    "max_folds": args.max_folds,
                }
            elif args.command == "group":
                result = evaluate_groups(
                    responses, args.top, args.max_teams,
                    specimen_sets=specimen_sets, trials_per_team=args.trials_per_team,
                )
                config = {
                    "command": "group",
                    "scope": args.scope,
                    "top": args.top,
                    "max_teams": args.max_teams,
                    "trials_per_team": args.trials_per_team,
                }
            else:
                if args.export_cases is not None:
                    summary, cases = _collect_error_details(
                        responses, specimen_sets=specimen_sets, max_folds=args.max_folds
                    )
                    result = _finalize_error_summary(summary, args.top)
                    exported = _export_blinded_cases(args.export_cases, cases, args.top)
                    result["exported_cases_file"] = exported.name
                else:
                    result = summarize_specimen_errors(
                        responses, specimen_sets=specimen_sets, max_folds=args.max_folds, top_n=args.top
                    )
                config = {
                    "command": "errors",
                    "scope": args.scope,
                    "max_folds": args.max_folds,
                    "top": args.top,
                }
            result["manifest"] = build_manifest(files={"responses": response_path}, method_config=config)
        else:
            if not args.query.strip():
                parser.error("search query must contain text")
            catalog_path = args.catalog.expanduser()
            documents = load_catalog(catalog_path)
            index = RetrievalIndex(documents)
            result = {
                "indexed_specimens": len(documents),
                "expanded": args.expand,
                "results": [
                    {"specimen_id": specimen, "score": score}
                    for specimen, score in index.rank(args.query, expand=args.expand)[:args.top]
                    if score > 0.0
                ],
                "manifest": build_manifest(
                    files={"catalog": catalog_path},
                    method_config={"command": "search", "top": args.top, "expand": args.expand},
                ),
            }
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
