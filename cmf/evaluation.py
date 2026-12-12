"""Local, participant-held-out evaluation and catalog search."""

import argparse
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
import json
from math import isclose, log2
from pathlib import Path
from random import Random
from statistics import mean, quantiles

from cmf.generation import RetrievalIndex, group_shortlist
from cmf.ingest import load_catalog, load_response_sets, load_responses


Response = tuple[str, str, str]
Ranking = Sequence[tuple[str, float]]
Metrics = dict[str, float]
GroupScores = defaultdict[str, defaultdict[str, list[Metrics]]]

DEFAULT_RESPONSES = Path.home() / "Desktop/github/smartCMF-quantitative/data/responses_long.csv"
DEFAULT_CATALOG = Path.home() / "Desktop/CMF-private/raw/2025"
TOP_K = (1, 5, 10)
METHODS = ("raw", "expanded")
BOOTSTRAP_RESAMPLES = 5_000


def rank_metrics(ranking: Ranking, target: str) -> Metrics:
    """Compute expected exact-target metrics over uniform permutations of ties."""
    score = next((score for specimen, score in ranking if specimen == target), None)
    if score is None:
        return {key: 0.0 for key in ("top1", "top5", "top10", "mrr", "ndcg10")}

    preceding = 0
    tied = 0
    for _, other_score in ranking:
        if isclose(score, other_score, rel_tol=0, abs_tol=1e-12):
            tied += 1
        elif other_score > score:
            preceding += 1
    positions = range(preceding + 1, preceding + tied + 1)
    metrics = {f"top{k}": sum(position <= k for position in positions) / tied for k in TOP_K}
    metrics["mrr"] = mean(1 / position for position in positions)
    metrics["ndcg10"] = sum(1 / log2(position + 1) for position in positions if position <= 10) / tied
    return metrics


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


def evaluate_lopo(
    responses: Iterable[Response],
    max_folds: int | None = None,
    *,
    specimen_sets: Mapping[str, str] | None = None,
) -> dict:
    by_participant = _partition(responses)
    if len(by_participant) < 2:
        raise ValueError("LOPO requires responses from at least two participants.")
    if max_folds is not None and max_folds < 1:
        raise ValueError("max_folds must be positive.")

    participants = sorted(by_participant)
    Random(42).shuffle(participants)
    folds = participants[:max_folds]
    fold_scores: dict[str, list[Metrics]] = {method: [] for method in METHODS}
    candidate_counts = set()
    evaluated_queries = 0
    missing_targets = 0
    for participant in folds:
        documents = _training_documents(by_participant, {participant})
        indices = {}
        scores: dict[str, list[Metrics]] = {method: [] for method in METHODS}
        for target, query in by_participant[participant]:
            evaluated_queries += 1
            if target not in documents:
                missing_targets += 1
            response_set = specimen_sets[target] if specimen_sets is not None else None
            if response_set not in indices:
                candidates = (
                    documents if specimen_sets is None else {
                        specimen: profile for specimen, profile in documents.items()
                        if specimen_sets[specimen] == response_set
                    }
                )
                candidate_counts.add(len(candidates))
                indices[response_set] = RetrievalIndex(candidates)
            for method in METHODS:
                ranking = indices[response_set].rank(query, expand=method == "expanded")
                scores[method].append(rank_metrics(ranking, target))
        for method in METHODS:
            fold_scores[method].append(_average(scores[method]))

    return {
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

    search = commands.add_parser("search", help="search the locally stored catalog")
    search.add_argument("query")
    search.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    search.add_argument("--top", type=_positive_int, default=5)
    search.add_argument("--expand", action="store_true")

    args = parser.parse_args(argv)
    try:
        if args.command in ("lopo", "group"):
            response_path = args.responses.expanduser()
            responses = load_responses(response_path)
            specimen_sets = load_response_sets(response_path) if args.scope == "within-set" else None
            if args.command == "lopo":
                result = evaluate_lopo(responses, args.max_folds, specimen_sets=specimen_sets)
            else:
                result = evaluate_groups(
                    responses, args.top, args.max_teams,
                    specimen_sets=specimen_sets, trials_per_team=args.trials_per_team,
                )
        else:
            if not args.query.strip():
                parser.error("search query must contain text")
            documents = load_catalog(args.catalog.expanduser())
            index = RetrievalIndex(documents)
            result = {
                "indexed_specimens": len(documents),
                "expanded": args.expand,
                "results": [
                    {"specimen_id": specimen, "score": score}
                    for specimen, score in index.rank(args.query, expand=args.expand)[:args.top]
                    if score > 0.0
                ],
            }
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
