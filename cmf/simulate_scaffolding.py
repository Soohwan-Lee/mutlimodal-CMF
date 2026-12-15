"""Offline simulated-designer ablation of Track A scaffolds (not human evidence).

Each simulated designer has a hidden *target* specimen and a *taste* over one or two structured
facets (appearance feel ``외관느낌``, top-level material ``소재1``, colour type ``색상유형``). Their
utility for any specimen is the facet-atom Jaccard overlap with the target on those facets. The
simulator never reads the system's persona cues, so the oracle is independent of the QBC committee.

A session: an under-specified Korean brief → BM25 search over the interaction pool → optional
clarifying question (``detect_query_ambiguity``) → optional 5 contrast-pair clicks (random vs
single-facet ``select_diagnostic_pairs``) → final search + an inferred criteria set.

Outcomes:
- search: target reciprocal rank, satisfying@5 (a top-5 item with utility 1), utility nDCG@5
- criteria: precision / recall of inferred keep criteria against the hidden taste atoms
- transfer (tool off): pairwise accuracy of the criteria alone on a held-out pool never shown

Inference resamples *target clusters* (paired cluster bootstrap) and applies Holm correction.

    python3 -m cmf.simulate_scaffolding --out "<HOME>/Desktop/CMF-private/results/<YYMMDD>/sim-scaffolding.json"
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from random import Random
from statistics import mean
from typing import Any

from cmf.evidence import EvidenceCard, discover_default_workbook, load_evidence_cards
from cmf.nlp_alignment import _facet_atoms, detect_query_ambiguity
from cmf.retrieval import CMFSearchEngine, select_diagnostic_pairs
from cmf.splits import DEFAULT_CATALOG

TASTE_TYPES: dict[str, tuple[str, ...]] = {
    "appearance": ("외관느낌",),
    "material": ("소재1",),
    "appearance+material": ("외관느낌", "소재1"),
    "appearance+color": ("외관느낌", "색상유형"),
}
CRITERIA_FACETS = ("외관느낌", "소재1", "색상유형")

# Natural Korean words a designer might use for an atom (used only to write partial briefs).
ATOM_WORDS: dict[str, dict[str, str]] = {
    "외관느낌": {
        "Glossy": "광택 있는", "Rough": "거친", "Rubber-like": "말랑한 고무 같은", "Colorful": "알록달록한",
        "Stone-like": "돌 같은", "Graphic": "패턴이 있는", "Bio": "자연 소재 느낌의", "Brushed": "헤어라인",
        "Fabric-like": "패브릭 같은", "Wood-like": "나무 같은", "Composite": "복합 소재 느낌의", "Leather-like": "가죽 같은",
    },
    "소재1": {
        "플라스틱": "플라스틱", "금속": "금속", "친환경": "친환경 소재", "천연재료": "천연 재료",
        "섬유": "섬유", "유리/세라믹": "세라믹",
    },
    "색상유형": {"Solid": "단색", "Multi": "여러 색", "Iridescence": "펄 느낌"},
}
VAGUE_BRIEFS = ("고급스러운 질감", "부드러운 촉감의 마감", "차분하고 고급스러운 질감", "손에 닿는 촉감이 좋은")

CONDITIONS: dict[str, dict[str, Any]] = {
    "C0_search_only": {"clarify": False, "pairs": None},
    "C1_clarify": {"clarify": True, "pairs": None},
    "C2_pairs_random": {"clarify": False, "pairs": "random"},
    "C3_pairs_single_facet": {"clarify": False, "pairs": "single_facet"},
    "C4_full": {"clarify": True, "pairs": "single_facet"},
}
COMPARISONS = (
    ("C1_clarify", "C0_search_only"),
    ("C3_pairs_single_facet", "C2_pairs_random"),
    ("C4_full", "C3_pairs_single_facet"),
    ("C4_full", "C0_search_only"),
)
METRICS = ("target_rr", "sat5", "util_ndcg5", "crit_precision", "crit_recall", "transfer_pair_acc")


# ---------------------------------------------------------------------------
# Users
# ---------------------------------------------------------------------------


def atoms(card: EvidenceCard, facet: str) -> frozenset[str]:
    return frozenset(_facet_atoms(facet, card.observed_facets().get(facet, "")))


def utility(card: EvidenceCard, target: EvidenceCard, facets: Sequence[str]) -> float:
    vals = []
    for f in facets:
        a, b = atoms(card, f), atoms(target, f)
        vals.append(len(a & b) / len(a | b) if a | b else 0.0)
    return sum(vals) / len(vals)


def make_brief(target: EvidenceCard, facets: Sequence[str], kind: str, rng: Random) -> tuple[str, dict[str, str]]:
    """Return (brief, criteria explicitly named in it)."""
    vague = rng.choice(VAGUE_BRIEFS)
    if kind == "vague":
        return vague, {}
    f = facets[0]
    named = sorted(a for a in atoms(target, f) if a in ATOM_WORDS.get(f, {}))
    if not named:
        return vague, {}
    a = rng.choice(named)
    return f"{ATOM_WORDS[f][a]} {vague}", {f: a}


# ---------------------------------------------------------------------------
# Metrics helpers
# ---------------------------------------------------------------------------


def _dcg(gains: Sequence[float]) -> float:
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def criteria_score(card: EvidenceCard, keep: Mapping[str, str], avoid: Mapping[str, set[str]]) -> float:
    s = 0.0
    for f, v in keep.items():
        s += 1.0 if v in atoms(card, f) else 0.0
    for f, vs in avoid.items():
        s -= sum(1.0 for v in vs if v in atoms(card, f))
    return s


def pairwise_accuracy(pool: Sequence[str], pred: Mapping[str, float], truth: Mapping[str, float]) -> float:
    ok, n = 0.0, 0
    for i in range(len(pool)):
        for j in range(i + 1, len(pool)):
            a, b = pool[i], pool[j]
            dt = truth[a] - truth[b]
            if abs(dt) < 1e-9:
                continue
            n += 1
            dp = pred[a] - pred[b]
            ok += 0.5 if abs(dp) < 1e-9 else (1.0 if (dp > 0) == (dt > 0) else 0.0)
    return ok / n if n else 0.5


# ---------------------------------------------------------------------------
# One simulated session
# ---------------------------------------------------------------------------


def run_session(
    engine: CMFSearchEngine,
    cards: Mapping[str, EvidenceCard],
    pool: Sequence[str],
    heldout: Sequence[str],
    *,
    target: str,
    facets: Sequence[str],
    brief: str,
    brief_criteria: Mapping[str, str],
    condition: Mapping[str, Any],
    noise: float,
    clicks: int,
    rng: Random,
    mode: str = "rrf_metadata",
) -> dict[str, float]:
    tcard = cards[target]
    u = {s: utility(cards[s], tcard, facets) for s in pool}
    votes: dict[tuple[str, str], float] = defaultdict(float)
    for f, a in brief_criteria.items():
        votes[(f, a)] += 2.0
    keep_facets: dict[str, str] = {}

    if condition["clarify"]:
        for nudge in detect_query_ambiguity(brief, {s: cards[s] for s in pool}):
            f = nudge["facet"]
            opts = [o["value"] for o in nudge["options"]]
            if f not in facets or not opts:
                continue  # "doesn't matter to me" → skip
            match = [o for o in opts if o in atoms(tcard, f)]
            if not match:
                continue
            pick = match[0]
            if noise > 0 and rng.random() < noise and len(opts) > 1:
                pick = rng.choice([o for o in opts if o != pick])
            keep_facets[f] = pick
            votes[(f, pick)] += 2.0

    pos: list[str] = []
    neg: list[str] = []
    seen: list[tuple[str, str]] = []
    if condition["pairs"]:
        for _ in range(clicks):
            res = engine.search(brief, mode=mode, top=24, keep_facets=keep_facets or None, positive_ids=pos, negative_ids=neg)
            cand = [c.specimen_id for c in res.candidates]
            if len(cand) < 2:
                cand = list(pool)
            pair: tuple[str, str] | None = None
            if condition["pairs"] == "single_facet":
                dps = select_diagnostic_pairs(cards, cand, seen_pairs=seen, max_pairs=1, pool_limit=24)
                if dps:
                    pair = (dps[0].first_id, dps[0].second_id)
            if pair is None:
                opts = [(a, b) for i, a in enumerate(cand[:24]) for b in cand[i + 1 : 24] if (a, b) not in seen and (b, a) not in seen]
                if not opts:
                    break
                pair = rng.choice(opts)
            a, b = pair
            seen.append(pair)
            ua, ub = u.get(a, utility(cards[a], tcard, facets)), u.get(b, utility(cards[b], tcard, facets))
            if abs(ua - ub) < 1e-9:
                continue  # indifferent: "both / neither" — nothing learned
            win, lose = (a, b) if ua > ub else (b, a)
            if noise > 0 and rng.random() < noise:
                win, lose = lose, win
            pos.append(win)
            neg.append(lose)
            for f in CRITERIA_FACETS:
                wa, la = atoms(cards[win], f), atoms(cards[lose], f)
                if wa == la:
                    continue
                for x in wa - la:
                    votes[(f, x)] += 1.0
                for x in la - wa:
                    votes[(f, x)] -= 1.0

    # inferred criteria
    keep: dict[str, str] = {}
    avoid: dict[str, set[str]] = defaultdict(set)
    for f in CRITERIA_FACETS:
        cands = sorted(((v, x) for (ff, x), v in votes.items() if ff == f), reverse=True)
        if cands and cands[0][0] >= 1.0 and (len(cands) == 1 or cands[0][0] > cands[1][0]):
            keep[f] = cands[0][1]
        for v, x in cands:
            if v <= -1.0:
                avoid[f].add(x)

    final = engine.search(brief, mode=mode, top=len(pool), keep_facets=keep or None, positive_ids=pos, negative_ids=neg)
    ranked = [c.specimen_id for c in final.candidates]
    ranked += [s for s in pool if s not in set(ranked)]  # unretrieved items go last
    rank = ranked.index(target) + 1 if target in ranked else len(pool)
    top5 = ranked[:5]
    ideal = sorted(u.values(), reverse=True)[:5]

    truth_taste = {(f, x) for f in facets for x in atoms(tcard, f)}
    pred_keep = set(keep.items())
    tp = len(pred_keep & truth_taste)
    h_truth = {h: utility(cards[h], tcard, facets) for h in heldout}
    h_pred = {h: criteria_score(cards[h], keep, avoid) for h in heldout}
    return {
        "target_rr": 1.0 / rank,
        "sat5": 1.0 if any(u[s] >= 0.999 for s in top5) else 0.0,
        "util_ndcg5": _dcg([u[s] for s in top5]) / _dcg(ideal) if _dcg(ideal) > 0 else 0.0,
        "crit_precision": tp / len(pred_keep) if pred_keep else 0.0,
        "crit_recall": tp / len(truth_taste) if truth_taste else 0.0,
        "transfer_pair_acc": pairwise_accuracy(list(heldout), h_pred, h_truth),
        "n_keep": float(len(keep)),
        "clarified": float(bool(keep_facets)),
    }


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def cluster_bootstrap_diff(
    a: Sequence[float], b: Sequence[float], groups: Sequence[str], *, n_resamples: int = 2000, seed: int = 7
) -> dict[str, float]:
    """Paired difference mean(a - b) with resampling over groups (target clusters)."""
    by_g: dict[str, list[float]] = defaultdict(list)
    for x, y, g in zip(a, b, groups):
        by_g[g].append(x - y)
    keys = sorted(by_g)
    g_means = [mean(by_g[k]) for k in keys]
    obs = mean(g_means)
    rng = Random(seed)
    boots = sorted(mean(g_means[rng.randrange(len(keys))] for _ in keys) for _ in range(n_resamples))
    lo, hi = boots[int(0.025 * (n_resamples - 1))], boots[int(0.975 * (n_resamples - 1))]
    tail = sum(1 for m in boots if (m <= 0.0 if obs >= 0 else m >= 0.0))
    p = min(1.0, max(1.0 / (n_resamples + 1), 2.0 * tail / n_resamples))
    return {"delta": round(obs, 4), "ci95": [round(lo, 4), round(hi, 4)], "p": round(p, 5), "n_groups": len(keys)}


def holm(pvals: Mapping[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, float] = {}
    running = 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = round(running, 5)
    return out


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def cluster_representatives(cards: Mapping[str, EvidenceCard]) -> list[str]:
    reps: dict[str, str] = {}
    for sid in sorted(cards):
        reps.setdefault(cards[sid].physical_cluster_id or sid, sid)
    return sorted(reps.values())


_W: dict[str, Any] = {}


def _init_worker(cards: Mapping[str, EvidenceCard], pool: Sequence[str], heldout: Sequence[str]) -> None:
    _W["cards"], _W["pool"], _W["heldout"] = cards, list(pool), list(heldout)
    _W["engine"] = CMFSearchEngine({s: cards[s] for s in pool})


def _target_rows(target: str, spec: tuple[Any, ...]) -> list[dict[str, Any]]:
    seed, taste_types, brief_kinds, noise_levels, clicks = spec
    cards, pool, heldout, engine = _W["cards"], _W["pool"], _W["heldout"], _W["engine"]
    out: list[dict[str, Any]] = []
    for tt in taste_types:
        facets = TASTE_TYPES[tt]
        if any(not atoms(cards[target], f) for f in facets):
            continue
        for bk in brief_kinds:
            brief, named = make_brief(cards[target], facets, bk, Random(f"{seed}|{target}|{tt}|{bk}"))
            for nz in noise_levels:
                user = f"{target}|{tt}|{bk}|{nz}"
                for cname, cond in CONDITIONS.items():
                    r = run_session(
                        engine, cards, pool, heldout, target=target, facets=facets, brief=brief, brief_criteria=named,
                        condition=cond, noise=nz, clicks=clicks, rng=Random(f"{seed}|{user}|{cname}"),
                    )
                    out.append({"user": user, "target": target, "taste": tt, "brief": bk, "noise": nz, "condition": cname, **r})
    return out


def simulate(
    cards: Mapping[str, EvidenceCard],
    *,
    seed: int = 2026,
    heldout_frac: float = 0.3,
    noise_levels: Sequence[float] = (0.0, 0.2),
    brief_kinds: Sequence[str] = ("vague", "partial"),
    taste_types: Sequence[str] = tuple(TASTE_TYPES),
    clicks: int = 5,
    max_targets: int | None = None,
    n_resamples: int = 2000,
    progress: bool = False,
    workers: int = 1,
) -> dict[str, Any]:
    reps = cluster_representatives(cards)
    rng = Random(seed)
    order = list(reps)
    rng.shuffle(order)
    n_h = int(round(heldout_frac * len(order)))
    heldout, pool = sorted(order[:n_h]), sorted(order[n_h:])
    rows: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    targets = pool if max_targets is None else pool[:max_targets]
    spec = (seed, tuple(taste_types), tuple(brief_kinds), tuple(noise_levels), clicks)
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(dict(cards), pool, heldout)) as ex:
            for ti, part in enumerate(ex.map(_target_rows, targets, [spec] * len(targets), chunksize=2)):
                rows.extend(part)
                if progress and (ti + 1) % 10 == 0:
                    print(f"[sim] {ti + 1}/{len(targets)} targets, {time.perf_counter() - t0:.0f}s", file=sys.stderr, flush=True)
    else:
        _init_worker(dict(cards), pool, heldout)
        for ti, target in enumerate(targets):
            rows.extend(_target_rows(target, spec))
            if progress and (ti + 1) % 10 == 0:
                print(f"[sim] {ti + 1}/{len(targets)} targets, {time.perf_counter() - t0:.0f}s", file=sys.stderr, flush=True)

    return {
        "mode": "simulated_designer_ablation_v1",
        "disclaimer": "Offline rule-based simulated designers with facet-defined hidden targets; not human evidence. "
                      "Oracle and criteria inference share the catalog facet space, so results test whether the "
                      "interaction can elicit facet criteria, not whether people prefer it.",
        "seed": seed,
        "pool": len(pool),
        "heldout": len(heldout),
        "clicks": clicks,
        "users": len({r["user"] for r in rows}),
        "targets": len({r["target"] for r in rows}),
        "summary": summarize(rows, n_resamples=n_resamples),
        "rows": rows,
    }


def summarize(rows: Sequence[Mapping[str, Any]], *, n_resamples: int = 2000) -> dict[str, Any]:
    by_c: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in rows:
        by_c[r["condition"]].append(r)
    out: dict[str, Any] = {"conditions": {}, "comparisons": {}, "by_regime": {}}
    for c, rs in by_c.items():
        out["conditions"][c] = {m: round(mean(r[m] for r in rs), 4) for m in METRICS} | {"n": len(rs)}

    def aligned(c: str) -> dict[str, Mapping[str, Any]]:
        return {r["user"]: r for r in by_c.get(c, [])}

    raw_p: dict[str, float] = {}
    for a, b in COMPARISONS:
        ra, rb = aligned(a), aligned(b)
        users = sorted(set(ra) & set(rb))
        if not users:
            continue
        for m in METRICS:
            key = f"{a} - {b} | {m}"
            res = cluster_bootstrap_diff([ra[u][m] for u in users], [rb[u][m] for u in users], [ra[u]["target"] for u in users], n_resamples=n_resamples)
            out["comparisons"][key] = res
            raw_p[key] = res["p"]
    for k, p in holm(raw_p).items():
        out["comparisons"][k]["p_holm"] = p
    for dim in ("taste", "brief", "noise"):
        reg: dict[str, Any] = {}
        for val in sorted({str(r[dim]) for r in rows}):
            reg[val] = {
                c: {m: round(mean(r[m] for r in by_c[c] if str(r[dim]) == val), 4) for m in ("sat5", "transfer_pair_acc", "crit_recall")}
                for c in by_c
            }
        out["by_regime"][dim] = reg
    return out


def _save_private(path: Path, payload: Mapping[str, Any]) -> Path:
    repo = Path(__file__).resolve().parents[1]
    resolved = path.expanduser().resolve()
    if resolved.is_relative_to(repo):
        raise ValueError("Simulation results must be written outside the repository.")
    if path.expanduser().is_symlink():
        raise ValueError("Refusing to write through a symlink.")
    resolved.parent.mkdir(parents=True, exist_ok=True)
    tmp = resolved.with_suffix(resolved.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    os.chmod(tmp, 0o600)
    os.replace(tmp, resolved)
    return resolved


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Offline simulated-designer ablation of Track A scaffolds.")
    ap.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    ap.add_argument("--workbook", type=Path)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--clicks", type=int, default=5)
    ap.add_argument("--max-targets", type=int)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 2)))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    cat = args.catalog.expanduser()
    wb = args.workbook.expanduser() if args.workbook else discover_default_workbook(cat)
    cards = load_evidence_cards(cat, workbook_path=wb)
    rep = simulate(cards, seed=args.seed, clicks=args.clicks, max_targets=args.max_targets, n_resamples=args.bootstrap, progress=True, workers=args.workers)
    path = _save_private(args.out, rep)
    print(json.dumps({"out": str(path), "users": rep["users"], "conditions": rep["summary"]["conditions"]}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
