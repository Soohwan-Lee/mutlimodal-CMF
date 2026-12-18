"""Offline benchmark harness for independent CMF catalog query judgments."""

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
from math import log2
import os
from pathlib import Path
import re
from statistics import mean, quantiles
import time

from cmf.adapters.multimodal import parse_cache_spec, register_cached_ranker
from cmf.evidence import EvidenceCard, discover_default_workbook, load_evidence_cards
from cmf.retrieval import CMFSearchEngine
from cmf.splits import build_manifest


DEFAULT_CATALOG = Path.home() / "Desktop" / "CMF-private" / "raw" / "2025"
DEFAULT_EMBEDDING_CACHE_DIR = Path.home() / "Desktop" / "CMF-private" / "cache" / "embeddings"
_QUERY_TYPE_RE = re.compile(r"(?:^|[;\s,])type\s*=\s*([a-zA-Z0-9_-]+)")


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


def _extract_query_type(notes: str) -> str:
    match = _QUERY_TYPE_RE.search(notes or "")
    return match.group(1).strip().casefold() if match else ""


def _cluster_key(sid: str, cards: Mapping[str, EvidenceCard], *, expand_twins: bool) -> str:
    if not expand_twins:
        return sid
    card = cards.get(sid)
    if card is not None and card.physical_cluster_id:
        return card.physical_cluster_id
    return sid


def _dedupe_ranked_keys(
    ranked_ids: Sequence[str],
    cards: Mapping[str, EvidenceCard],
    *,
    expand_twins: bool,
    limit: int = 20,
) -> list[str]:
    if not expand_twins:
        return list(ranked_ids[:limit])
    seen: set[str] = set()
    deduped: list[str] = []
    for sid in ranked_ids:
        key = _cluster_key(sid, cards, expand_twins=True)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(key)
        if len(deduped) >= limit:
            break
    return deduped


def _score_mode_subset(
    engine: CMFSearchEngine,
    judgments: Sequence[QueryJudgment],
    mode: str,
    *,
    expand_physical_twins: bool,
) -> dict[str, object]:
    recall20_list: list[float] = []
    ndcg5_list: list[float] = []
    top1_list: list[float] = []
    top5_list: list[float] = []
    mrr_list: list[float] = []
    avoid_any_list: list[float] = []
    avoid_frac_list: list[float] = []
    latencies_ms: list[float] = []
    fetch_top = 32 if expand_physical_twins else 20

    for item in judgments:
        relevant = {
            _cluster_key(sid, engine.cards, expand_twins=expand_physical_twins)
            for sid in item.relevant_ids
        }
        avoid = {
            _cluster_key(sid, engine.cards, expand_twins=expand_physical_twins)
            for sid in item.avoid_ids
        } - relevant
        t0 = time.perf_counter()
        resp = engine.search(item.query, mode=mode, top=fetch_top, use_feedback_rerank=False)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        ranked_keys = _dedupe_ranked_keys(
            [cand.specimen_id for cand in resp.candidates],
            engine.cards,
            expand_twins=expand_physical_twins,
            limit=20,
        )
        top20_hits = sum(key in relevant for key in ranked_keys[:20])
        recall20_list.append(top20_hits / len(relevant))
        ndcg5_list.append(_ndcg_at_k(ranked_keys, relevant, 5))
        top1_list.append(1.0 if ranked_keys[:1] and ranked_keys[0] in relevant else 0.0)
        top5_list.append(1.0 if any(key in relevant for key in ranked_keys[:5]) else 0.0)

        first_hit_rank = next(
            (idx for idx, key in enumerate(ranked_keys, 1) if key in relevant),
            None,
        )
        mrr_list.append(1.0 / first_hit_rank if first_hit_rank is not None else 0.0)

        if avoid:
            top5_avoids = sum(key in avoid for key in ranked_keys[:5])
            avoid_any_list.append(1.0 if top5_avoids > 0 else 0.0)
            avoid_frac_list.append(top5_avoids / min(5, max(1, len(ranked_keys[:5]))))

    return {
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


def evaluate_catalog_benchmark(
    engine: CMFSearchEngine,
    judgments: Sequence[QueryJudgment],
    *,
    modes: Sequence[str] = ("raw", "expanded", "rrf_metadata"),
    expand_physical_twins: bool = True,
) -> dict[str, object]:
    """Evaluate retrieval modes on independent catalog queries and avoid constraints."""
    if not judgments:
        raise ValueError("Benchmark requires at least one query judgment.")

    results: dict[str, object] = {}
    for mode in modes:
        results[mode] = _score_mode_subset(
            engine,
            judgments,
            mode,
            expand_physical_twins=expand_physical_twins,
        )

    physical_clusters = len({card.physical_cluster_id or sid for sid, card in engine.cards.items()})
    payload: dict[str, object] = {
        "queries": len(judgments),
        "catalog_specimens": len(engine.cards),
        "physical_clusters": physical_clusters,
        "expand_physical_twins": bool(expand_physical_twins),
        "modes": results,
    }

    typed_groups: dict[str, list[QueryJudgment]] = {}
    for item in judgments:
        qtype = _extract_query_type(item.notes)
        if qtype:
            typed_groups.setdefault(qtype, []).append(item)
    if typed_groups:
        payload["by_query_type"] = {
            qtype: {
                "queries": len(sub_items),
                "modes": {
                    mode: _score_mode_subset(
                        engine,
                        sub_items,
                        mode,
                        expand_physical_twins=expand_physical_twins,
                    )
                    for mode in modes
                },
            }
            for qtype, sub_items in sorted(typed_groups.items())
        }
    return payload


def _parse_named_path(spec: str, *, default_name: str) -> tuple[str, Path]:
    text = spec.strip()
    if "=" in text:
        left, right = text.split("=", 1)
        if left.strip() and right.strip() and not (len(left) == 1 and left.isalpha() and right.startswith("\\")):
            return left.strip(), Path(right.strip()).expanduser()
    return default_name, Path(text).expanduser()


def _discover_lora_image_cache(
    lora_path: Path,
    *,
    explicit_cache: Path | None = None,
    cache_dir: Path = DEFAULT_EMBEDDING_CACHE_DIR,
) -> Path:
    """Resolve a zero-text-leakage image vector cache compatible with an EG2 LoRA checkpoint."""
    if explicit_cache is not None:
        resolved = explicit_cache.expanduser()
        if not resolved.is_file():
            raise FileNotFoundError(f"LoRA target cache not found: {resolved}")
        return resolved

    is_joint = "joint" in lora_path.name.casefold()
    candidates = (
        (
            cache_dir / "catalog-eg2-lora-v2-image.json",
            cache_dir / "catalog-eg2-multiview-image.json",
            cache_dir / "catalog-embeddinggemma2-image.json",
        )
        if is_joint
        else (
            cache_dir / "catalog-eg2-multiview-image.json",
            cache_dir / "catalog-embeddinggemma2-image.json",
            cache_dir / "catalog-eg2-lora-v2-image.json",
        )
    )
    for cand in candidates:
        expanded = cand.expanduser()
        if expanded.is_file():
            return expanded
    raise FileNotFoundError(
        "No image embedding cache found for --lora-weights; pass --lora-cache <outside-repo-image-cache.json>."
    )


def _write_outside_report(path: Path, payload: Mapping[str, object]) -> Path:
    expanded = path.expanduser()
    if expanded.is_symlink():
        raise ValueError("Benchmark output path cannot be a symbolic link.")
    dest = expanded.resolve()
    repo = Path(__file__).resolve().parents[1]
    if dest.is_relative_to(repo):
        raise ValueError("Benchmark results JSON must reside outside this repository.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    os.replace(tmp, dest)
    return dest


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
        "--lora-weights",
        action="append",
        default=[],
        help="Repeatable outside-repo EG2 LoRA checkpoint (<path.pt> or <name>=<path.pt>) to evaluate",
    )
    parser.add_argument(
        "--lora-cache",
        type=Path,
        help="Optional outside-repo image vector cache JSON paired with --lora-weights",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cpu", "mps", "cuda"),
        help="Device for local embedding encoders (default: auto)",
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
    parser.add_argument(
        "--exact-specimen-ids",
        action="store_true",
        help="Disable physical twin cluster equivalence during scoring",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="Optional outside-repo path to save the benchmark report JSON (0o600)",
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
        files: dict[str, Path] = {"queries": args.queries.expanduser(), "catalog": catalog_dir}
        if workbook is not None:
            files["workbook"] = workbook

        for spec in args.embedding_cache:
            r_name = register_cached_ranker(
                engine,
                spec,
                ollama_model=args.ollama_model,
                matryoshka_dim=args.matryoshka_dim,
                device=args.device,
            )
            registered.append(r_name)
            _, cache_path = parse_cache_spec(spec)
            files[f"cache:{r_name}"] = cache_path

        for idx_lora, raw_lora in enumerate(args.lora_weights, 1):
            default_lora_name = "eg2_lora" if len(args.lora_weights) == 1 else f"eg2_lora_{idx_lora}"
            lora_name, lora_pt = _parse_named_path(raw_lora, default_name=default_lora_name)
            if not lora_pt.is_file():
                raise FileNotFoundError(f"LoRA checkpoint not found: {lora_pt}")
            target_cache = _discover_lora_image_cache(lora_pt, explicit_cache=args.lora_cache)
            r_name = register_cached_ranker(
                engine,
                f"{lora_name}={target_cache}",
                matryoshka_dim=args.matryoshka_dim,
                device=args.device,
                lora_path=lora_pt,
            )
            registered.append(r_name)
            files[f"lora_weights:{r_name}"] = lora_pt
            files[f"lora_cache:{r_name}"] = target_cache

        judgments = load_query_judgments(args.queries)
        modes = tuple(m.strip() for m in args.modes.split(",") if m.strip())
        for name in registered:
            if name not in modes:
                modes = (*modes, name)
        if registered and "rrf_all" not in modes:
            modes = (*modes, "rrf_all")
        report = evaluate_catalog_benchmark(
            engine,
            judgments,
            modes=modes,
            expand_physical_twins=not args.exact_specimen_ids,
        )
        report["manifest"] = build_manifest(
            files=files,
            method_config={
                "command": "benchmark",
                "modes": list(modes),
                "registered_rankers": registered,
                "matryoshka_dim": args.matryoshka_dim,
                "expand_physical_twins": not args.exact_specimen_ids,
            },
        )
        if args.out is not None:
            _write_outside_report(args.out, report)
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        parser.exit(1, f"{exc}\n")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
