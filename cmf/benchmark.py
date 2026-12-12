"""Offline benchmark harness for independent CMF catalog query judgments."""

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
import json
from math import log2
from pathlib import Path
from statistics import mean, quantiles
import time

from cmf.adapters.multimodal import register_cached_ranker
from cmf.evidence import discover_default_workbook, load_evidence_cards
from cmf.retrieval import CMFSearchEngine
from cmf.splits import build_manifest


DEFAULT_CATALOG = Path.home() / "Desktop" / "CMF-private" / "raw" / "2025"


@dataclass(frozen=True)
class QueryJudgment:
    query_id: str
    query: str
    relevant_ids: tuple[str, ...]
    avoid_ids: tuple[str, ...] = ()
    notes: str = ""


def load_query_judgments(path: Path) -> list[QueryJudgment]:
    """Load independent human query judgments from a JSONL file."""
    judgments: list[QueryJudgment] = []
    with path.expanduser().open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, 1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            query = str(row.get("query", "")).strip()
            relevant = tuple(str(x).strip() for x in row.get("relevant_ids", ()) if str(x).strip())
            if not query or not relevant:
                raise ValueError(f"{path.name}:{line_no}: query and relevant_ids are required")
            query_id = str(row.get("query_id") or f"Q-{len(judgments) + 1:03d}")
            avoid = tuple(str(x).strip() for x in row.get("avoid_ids", ()) if str(x).strip())
            notes = str(row.get("notes", "")).strip()
            judgments.append(
                QueryJudgment(
                    query_id=query_id,
                    query=query,
                    relevant_ids=relevant,
                    avoid_ids=avoid,
                    notes=notes,
                )
            )
    if not judgments:
        raise ValueError(f"{path.name}: no query judgments found")
    return judgments


def _dcg(ranked_ids: Sequence[str], relevant: set[str], k: int) -> float:
    return sum(
        1.0 / log2(idx + 1)
        for idx, sid in enumerate(ranked_ids[:k], 1)
        if sid in relevant
    )


def _ndcg_at_k(ranked_ids: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    ideal_hits = min(len(relevant), k)
    ideal = sum(1.0 / log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return _dcg(ranked_ids, relevant, k) / ideal if ideal > 0 else 0.0


def _percentile_ms(samples: Sequence[float], pct: int) -> float:
    if not samples:
        return 0.0
    if len(samples) == 1:
        return round(samples[0], 3)
    cuts = quantiles(sorted(samples), n=100, method="inclusive")
    idx = min(98, max(0, pct - 1))
    return round(cuts[idx], 3)


def evaluate_catalog_benchmark(
    engine: CMFSearchEngine,
    judgments: Sequence[QueryJudgment],
    *,
    modes: Sequence[str] = ("raw", "expanded", "rrf_metadata"),
) -> dict[str, object]:
    """Evaluate retrieval modes on independent catalog queries and avoid constraints."""
    if not judgments:
        raise ValueError("Benchmark requires at least one query judgment.")

    results: dict[str, object] = {}
    for mode in modes:
        recall20_list: list[float] = []
        ndcg5_list: list[float] = []
        top1_list: list[float] = []
        top5_list: list[float] = []
        mrr_list: list[float] = []
        avoid_any_list: list[float] = []
        avoid_frac_list: list[float] = []
        latencies_ms: list[float] = []

        for item in judgments:
            relevant = set(item.relevant_ids)
            avoid = set(item.avoid_ids)
            t0 = time.perf_counter()
            resp = engine.search(item.query, mode=mode, top=20, use_feedback_rerank=False)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            ranked_ids = [cand.specimen_id for cand in resp.candidates]
            top20_hits = sum(sid in relevant for sid in ranked_ids[:20])
            recall20_list.append(top20_hits / len(relevant))
            ndcg5_list.append(_ndcg_at_k(ranked_ids, relevant, 5))
            top1_list.append(1.0 if ranked_ids[:1] and ranked_ids[0] in relevant else 0.0)
            top5_list.append(1.0 if any(sid in relevant for sid in ranked_ids[:5]) else 0.0)

            first_hit_rank = next(
                (idx for idx, sid in enumerate(ranked_ids, 1) if sid in relevant),
                None,
            )
            mrr_list.append(1.0 / first_hit_rank if first_hit_rank is not None else 0.0)

            if avoid:
                top5_avoids = sum(sid in avoid for sid in ranked_ids[:5])
                avoid_any_list.append(1.0 if top5_avoids > 0 else 0.0)
                avoid_frac_list.append(top5_avoids / min(5, max(1, len(ranked_ids[:5]))))

        results[mode] = {
            "recall_at_20": round(mean(recall20_list), 4),
            "ndcg_at_5": round(mean(ndcg5_list), 4),
            "top1": round(mean(top1_list), 4),
            "top5": round(mean(top5_list), 4),
            "mrr": round(mean(mrr_list), 4),
            "avoid_queries_evaluated": len(avoid_any_list),
            "avoid_violation_any_at_5": (
                round(mean(avoid_any_list), 4) if avoid_any_list else None
            ),
            "avoid_violation_rate_at_5": (
                round(mean(avoid_frac_list), 4) if avoid_frac_list else None
            ),
            "latency_ms": {
                "p50": _percentile_ms(latencies_ms, 50),
                "p95": _percentile_ms(latencies_ms, 95),
            },
        }

    return {
        "queries": len(judgments),
        "catalog_specimens": len(engine.cards),
        "modes": results,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=Path, required=True, help="JSONL file of QueryJudgments")
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--workbook", type=Path)
    parser.add_argument("--no-workbook", action="store_true")
    parser.add_argument("--modes", default="raw,expanded,rrf_metadata")
    parser.add_argument(
        "--embedding-cache",
        action="append",
        default=[],
        help="Repeatable outside-repo cache spec (<name>=<path> or <path>) to evaluate",
    )
    parser.add_argument(
        "--ollama-model",
        help="Optional Ollama embedding model override for encoding queries against cached indices",
    )
    parser.add_argument(
        "--matryoshka-dim",
        type=int,
        help="Optional Matryoshka truncation dimension (e.g., 128, 256, 512)",
    )
    args = parser.parse_args(argv)

    try:
        catalog_dir = args.catalog.expanduser()
        workbook = (
            None
            if args.no_workbook
            else (args.workbook.expanduser() if args.workbook else discover_default_workbook(catalog_dir))
        )
        cards = load_evidence_cards(catalog_dir, workbook_path=workbook)
        engine = CMFSearchEngine(cards)
        registered: list[str] = []
        for spec in args.embedding_cache:
            registered.append(
                register_cached_ranker(
                    engine,
                    spec,
                    ollama_model=args.ollama_model,
                    matryoshka_dim=args.matryoshka_dim,
                )
            )
        judgments = load_query_judgments(args.queries)
        modes = tuple(m.strip() for m in args.modes.split(",") if m.strip())
        for name in registered:
            if name not in modes:
                modes = (*modes, name)
        if registered and "rrf_all" not in modes:
            modes = (*modes, "rrf_all")
        report = evaluate_catalog_benchmark(engine, judgments, modes=modes)
        files = {"queries": args.queries.expanduser(), "catalog": catalog_dir}
        if workbook is not None:
            files["workbook"] = workbook
        report["manifest"] = build_manifest(
            files=files,
            method_config={
                "command": "benchmark",
                "modes": list(modes),
                "registered_rankers": registered,
                "matryoshka_dim": args.matryoshka_dim,
            },
        )
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        parser.exit(1, f"{exc}\n")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
