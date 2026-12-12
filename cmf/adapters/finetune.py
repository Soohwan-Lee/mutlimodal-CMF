"""PyTorch-native LoRA & Matryoshka (MRL) contrastive fine-tuning adapters (lazy ML imports)."""

import argparse
from collections import defaultdict
from collections.abc import Mapping, Sequence
import json
import math
import os
from pathlib import Path
from random import Random
from typing import Any

from cmf.evaluation import rank_metrics
from cmf.evidence import EvidenceCard, discover_default_workbook, load_evidence_cards
from cmf.generation import RetrievalIndex
from cmf.ingest import load_response_sets, load_responses
from cmf.retrieval import reciprocal_rank_fusion, select_diagnostic_pairs
from cmf.splits import (
    DEFAULT_CATALOG,
    DEFAULT_RESPONSES,
    build_catalog_splits,
    build_response_splits,
)


def _validate_external_out(path: Path) -> Path:
    expanded = path.expanduser()
    if expanded.is_symlink():
        raise ValueError("Fine-tuning output path cannot be a symbolic link.")
    dest = expanded.resolve()
    repo = Path(__file__).resolve().parents[2]
    if dest.is_relative_to(repo):
        raise ValueError("Fine-tuning weights and metrics must reside outside this repository.")
    return dest


def _save_outside_json(path: Path, payload: dict[str, Any]) -> Path:
    dest = _validate_external_out(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    os.replace(tmp, dest)
    return dest


def _import_torch() -> Any:
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "cmf.adapters.finetune requires PyTorch inside an optional ML Python environment; "
            "core CMF search and studio run with Python stdlib only."
        ) from exc
    return torch


def _select_device(torch: Any, requested: str) -> str:
    if requested != "auto":
        return requested
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def create_lora_linear_class(torch: Any) -> type[Any]:
    """Build a zero-peft LoRALinear wrapper around nn.Linear."""
    nn = torch.nn
    F = torch.nn.functional

    class LoRALinear(nn.Module):
        def __init__(
            self,
            base: Any,
            *,
            rank: int = 8,
            alpha: float = 16.0,
            dropout: float = 0.05,
        ) -> None:
            super().__init__()
            self.base = base
            for param in self.base.parameters():
                param.requires_grad = False
            self.in_features = int(base.in_features)
            self.out_features = int(base.out_features)
            self.rank = max(1, int(rank))
            self.alpha = float(alpha)
            self.scaling = self.alpha / float(self.rank)
            self.drop = nn.Dropout(p=float(dropout)) if dropout > 0 else nn.Identity()

            dev = base.weight.device
            dt = base.weight.dtype
            self.lora_A = nn.Parameter(
                torch.empty(self.in_features, self.rank, device=dev, dtype=dt)
            )
            self.lora_B = nn.Parameter(
                torch.zeros(self.rank, self.out_features, device=dev, dtype=dt)
            )
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        def forward(self, x: Any) -> Any:
            out = self.base(x)
            delta = (self.drop(x) @ self.lora_A @ self.lora_B) * self.scaling
            return out + delta

    return LoRALinear


def inject_lora_layers(
    module: Any,
    torch: Any,
    *,
    target_substrings: Sequence[str] = ("q_proj", "k_proj", "v_proj", "o_proj", "query", "key", "value"),
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.05,
) -> int:
    """Replace matching nn.Linear children in-place with LoRALinear wrappers."""
    LoRALinear = create_lora_linear_class(torch)
    nn = torch.nn
    for param in module.parameters():
        param.requires_grad = False

    targets: list[tuple[Any, str, Any]] = []
    for name, child in module.named_modules():
        if isinstance(child, nn.Linear) and any(sub in name for sub in target_substrings):
            parent = module
            parts = name.split(".")
            for part in parts[:-1]:
                parent = getattr(parent, part)
            targets.append((parent, parts[-1], child))

    for parent, attr, lin in targets:
        setattr(parent, attr, LoRALinear(lin, rank=rank, alpha=alpha, dropout=dropout))
    return len(targets)


def create_contrastive_adapter_class(torch: Any) -> type[Any]:
    """Residual LayerNorm+MLP projection adapter preserving Matryoshka prefixes."""
    nn = torch.nn
    F = torch.nn.functional

    class ContrastiveProjectionAdapter(nn.Module):
        def __init__(self, dim: int, hidden_dim: int | None = None, dropout: float = 0.1) -> None:
            super().__init__()
            hid = hidden_dim or dim
            self.norm = nn.LayerNorm(dim)
            self.fc1 = nn.Linear(dim, hid)
            self.act = nn.GELU()
            self.drop = nn.Dropout(p=dropout)
            self.fc2 = nn.Linear(hid, dim)
            nn.init.zeros_(self.fc2.weight)
            nn.init.zeros_(self.fc2.bias)
            self.res_scale = nn.Parameter(torch.tensor(0.35))

        def forward(self, x: Any, dim_slice: int | None = None) -> Any:
            h = self.fc2(self.drop(self.act(self.fc1(self.norm(x)))))
            out = x + self.res_scale * h
            if dim_slice is not None and dim_slice < out.shape[-1]:
                out = out[..., :dim_slice]
            return F.normalize(out.float(), p=2, dim=-1)

    return ContrastiveProjectionAdapter


def matryoshka_infonce_loss(
    torch: Any,
    q: Any,
    pos_d: Any,
    hard_neg_d: Any | None = None,
    *,
    dims: Sequence[int] = (128, 256, 512, 1024),
    temperature: float = 0.05,
    hard_neg_weight: float = 0.35,
) -> Any:
    """Symmetric Matryoshka InfoNCE loss across truncated sub-dimensions."""
    F = torch.nn.functional
    full_dim = int(q.shape[-1])
    active_dims = sorted({min(int(d), full_dim) for d in dims if int(d) > 0} | {full_dim})
    labels = torch.arange(q.shape[0], device=q.device)
    total_loss = q.new_zeros((), dtype=torch.float32)

    for d in active_dims:
        qd = F.normalize(q[:, :d].float(), p=2, dim=-1)
        pd = F.normalize(pos_d[:, :d].float(), p=2, dim=-1)
        logits_qp = (qd @ pd.T) / temperature
        logits_pq = (pd @ qd.T) / temperature

        if hard_neg_d is not None and hard_neg_d.numel() > 0:
            nd = F.normalize(hard_neg_d[:, :d].float(), p=2, dim=-1)
            hard_logits = ((qd * nd).sum(dim=-1, keepdim=True) / temperature) * hard_neg_weight
            aug_logits = torch.cat([logits_qp, hard_logits], dim=1)
            loss_q = F.cross_entropy(aug_logits, labels)
        else:
            loss_q = F.cross_entropy(logits_qp, labels)
        loss_p = F.cross_entropy(logits_pq, labels)
        total_loss = total_loss + 0.5 * (loss_q + loss_p)

    return total_loss / float(len(active_dims))


def _l2_py(vec: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(float(x) * float(x) for x in vec))
    if norm <= 0.0:
        return [0.0 for _ in vec]
    return [float(x) / norm for x in vec]


def _eval_split_lopo_subset(
    responses: Sequence[tuple[str, str, str]],
    specimen_sets: Mapping[str, str],
    allowed_participants: set[str],
    *,
    raw_vecs: Mapping[str, list[float]],
    adapted_vecs: Mapping[str, list[float]],
    dims: Sequence[int] = (128, 256, 512, 1024),
    k_rrf: int = 60,
) -> dict[str, Any]:
    """Evaluate Frozen vs Adapted vs BM25+Adapted RRF strictly on held-out participants."""
    eval_rows = [row for row in responses if row[0] in allowed_participants and row[2] in raw_vecs]
    if not eval_rows:
        raise ValueError("Held-out split has no evaluable responses.")

    by_participant: dict[str, list[tuple[str, str]]] = defaultdict(list)
    all_docs: dict[str, list[str]] = defaultdict(list)
    spec_by_set: dict[str, list[str]] = defaultdict(list)
    for pid, sid, txt in responses:
        if txt not in raw_vecs:
            continue
        by_participant[pid].append((sid, txt))
        all_docs[sid].append(txt)
    for sid in sorted(all_docs):
        spec_by_set[specimen_sets[sid]].append(sid)

    by_set_part: dict[str, dict[str, dict[str, list[dict[str, float]]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )

    def _spec_centroids(
        vecs: Mapping[str, list[float]], dim: int
    ) -> tuple[dict[str, list[float]], dict[str, dict[str, list[float]]]]:
        tot: dict[str, list[float]] = {}
        by_p: dict[str, dict[str, list[float]]] = defaultdict(dict)
        for pid, sid, txt in responses:
            if txt not in vecs:
                continue
            sub_v = _l2_py(vecs[txt][:dim])
            acc = tot.get(sid)
            if acc is None:
                tot[sid] = list(sub_v)
            else:
                for i, v in enumerate(sub_v):
                    acc[i] += v
            p_acc = by_p[pid].get(sid)
            if p_acc is None:
                by_p[pid][sid] = list(sub_v)
            else:
                for i, v in enumerate(sub_v):
                    p_acc[i] += v
        return tot, by_p

    raw_dim = len(next(iter(raw_vecs.values())))
    raw_tot, raw_by_p = _spec_centroids(raw_vecs, raw_dim)
    adp_by_dim = {d: _spec_centroids(adapted_vecs, d) for d in dims}

    eval_parts = sorted({pid for pid, _, _ in eval_rows})
    for pid in eval_parts:
        part_items = by_participant[pid]
        part_specs = {sid for sid, _ in part_items}
        bm25_indices: dict[str, RetrievalIndex] = {}

        for target_sid, query_txt in part_items:
            set_id = specimen_sets[target_sid]
            pool_sids = spec_by_set[set_id]
            if set_id not in bm25_indices:
                bm25_docs: dict[str, str] = {}
                for sid in pool_sids:
                    if sid in part_specs:
                        rem = [
                            t
                            for o_pid, o_items in by_participant.items()
                            if o_pid != pid
                            for o_sid, t in o_items
                            if o_sid == sid
                        ]
                        bm25_docs[sid] = "\n".join(rem)
                    else:
                        bm25_docs[sid] = "\n".join(all_docs.get(sid, ()))
                bm25_indices[set_id] = RetrievalIndex(bm25_docs)

            bm25_ranking = bm25_indices[set_id].rank(query_txt, expand=False)
            by_set_part[set_id][pid]["bm25_raw"].append(rank_metrics(bm25_ranking, target_sid))

            # Frozen full BGE-M3
            fq = _l2_py(raw_vecs[query_txt])
            f_scores: list[tuple[str, float]] = []
            for sid in pool_sids:
                tot_v = raw_tot[sid]
                p_v = raw_by_p.get(pid, {}).get(sid)
                diff = [tot_v[i] - p_v[i] for i in range(raw_dim)] if p_v is not None else tot_v
                c_vec = _l2_py(diff)
                sim = sum(fq[i] * c_vec[i] for i in range(raw_dim))
                f_scores.append((sid, sim))
            f_rank = sorted(f_scores, key=lambda item: (-item[1], item[0]))
            by_set_part[set_id][pid]["frozen_bge_m3"].append(rank_metrics(f_rank, target_sid))

            # Adapted BGE-M3 across Matryoshka dims + RRF at full dim
            max_d = max(dims)
            for d in dims:
                a_tot, a_by_p = adp_by_dim[d]
                aq = _l2_py(adapted_vecs[query_txt][:d])
                a_scores: list[tuple[str, float]] = []
                for sid in pool_sids:
                    tot_v = a_tot[sid]
                    p_v = a_by_p.get(pid, {}).get(sid)
                    diff = [tot_v[i] - p_v[i] for i in range(d)] if p_v is not None else tot_v
                    c_vec = _l2_py(diff)
                    sim = sum(aq[i] * c_vec[i] for i in range(d))
                    a_scores.append((sid, sim))
                a_rank = sorted(a_scores, key=lambda item: (-item[1], item[0]))
                key = f"adapted_bge_m3_{d}d"
                by_set_part[set_id][pid][key].append(rank_metrics(a_rank, target_sid))
                if d == max_d:
                    rrf_dense = [(sid, score + 2.0) for sid, score in a_rank]
                    fused = reciprocal_rank_fusion(
                        {"bm25": bm25_ranking, "adapted": rrf_dense}, k=k_rrf
                    )
                    by_set_part[set_id][pid]["bm25_plus_adapted_rrf"].append(
                        rank_metrics(fused, target_sid)
                    )

    methods = sorted(next(iter(next(iter(by_set_part.values())).values())).keys())
    set_macro: dict[str, dict[str, float]] = {}
    for m in methods:
        set_means: list[dict[str, float]] = []
        for set_id in sorted(by_set_part):
            p_means = []
            for pid in sorted(by_set_part[set_id]):
                rows = by_set_part[set_id][pid][m]
                keys = rows[0].keys()
                p_means.append({k: sum(r[k] for r in rows) / len(rows) for k in keys})
            keys = p_means[0].keys()
            set_means.append({k: sum(pm[k] for pm in p_means) / len(p_means) for k in keys})
        keys = set_means[0].keys()
        set_macro[m] = {k: round(sum(sm[k] for sm in set_means) / len(set_means), 4) for k in keys}
    return {
        "test_participants": len(eval_parts),
        "test_queries": len(eval_rows),
        "set_macro": set_macro,
    }


def train_and_eval_cached_adapter(
    *,
    responses_path: Path = DEFAULT_RESPONSES,
    lopo_cache_path: Path,
    epochs: int = 12,
    batch_size: int = 128,
    lr: float = 1e-3,
    device: str = "auto",
    seed: int = 2025,
    save_adapter_path: Path | None = None,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Train ContrastiveProjectionAdapter strictly on train participants and evaluate on held-out test."""
    torch = _import_torch()
    torch.manual_seed(seed)
    rng = Random(seed)

    resolved_resp = responses_path.expanduser()
    responses = load_responses(resolved_resp)
    sets = load_response_sets(resolved_resp)
    splits = build_response_splits(responses, sets)
    part_map = splits["participant_splits"]
    train_parts = {pid for pid, sp in part_map.items() if sp == "train"}  # type: ignore[attr-defined]
    val_parts = {pid for pid, sp in part_map.items() if sp == "val"}  # type: ignore[attr-defined]
    test_parts = {pid for pid, sp in part_map.items() if sp == "test"}  # type: ignore[attr-defined]

    cache_src = lopo_cache_path.expanduser()
    if not cache_src.is_file():
        raise FileNotFoundError(f"LOPO embedding cache not found: {cache_src}")
    cache_payload = json.loads(cache_src.read_text(encoding="utf-8"))
    raw_vecs: dict[str, list[float]] = {
        str(k): [float(x) for x in v]
        for k, v in (cache_payload.get("doc_vectors") or {}).items()
    }
    full_dim = len(next(iter(raw_vecs.values())))

    # Strictly use train-split specimens/participants for positive centroids & in-set hard negatives
    train_spec_vecs: dict[str, dict[str, list[float]]] = defaultdict(dict)
    for pid, sid, txt in responses:
        if pid in train_parts and txt in raw_vecs:
            train_spec_vecs[sid][pid] = raw_vecs[txt]

    spec_by_set: dict[str, list[str]] = defaultdict(list)
    for sid in sorted(train_spec_vecs):
        spec_by_set[sets[sid]].append(sid)

    train_pairs: list[tuple[list[float], list[float], list[float]]] = []
    for pid, sid, txt in responses:
        if pid not in train_parts or txt not in raw_vecs:
            continue
        others = [v for other_p, v in train_spec_vecs[sid].items() if other_p != pid]
        if not others:
            continue
        pos_cent = _l2_py([sum(v[i] for v in others) / len(others) for i in range(full_dim)])
        same_set_others = [s for s in spec_by_set[sets[sid]] if s != sid and s in train_spec_vecs]
        neg_sid = rng.choice(same_set_others) if same_set_others else sid
        neg_vecs = list(train_spec_vecs[neg_sid].values())
        neg_cent = _l2_py([sum(v[i] for v in neg_vecs) / len(neg_vecs) for i in range(full_dim)])
        train_pairs.append((raw_vecs[txt], pos_cent, neg_cent))

    val_rows = [(p, s, t) for p, s, t in responses if p in val_parts and t in raw_vecs]

    dev = _select_device(torch, device)
    AdapterCls = create_contrastive_adapter_class(torch)
    adapter = AdapterCls(full_dim, hidden_dim=full_dim, dropout=0.1).to(dev)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=1e-2)

    q_all = torch.tensor([x[0] for x in train_pairs], dtype=torch.float32, device=dev)
    p_all = torch.tensor([x[1] for x in train_pairs], dtype=torch.float32, device=dev)
    n_all = torch.tensor([x[2] for x in train_pairs], dtype=torch.float32, device=dev)

    dims = tuple(sorted({d for d in (128, 256, 512, full_dim) if d <= full_dim}))
    # Pre-build fast tensor validation targets (val queries -> train-only specimen centroids)
    sorted_sids_all = sorted({sid for _, sid, _ in responses})
    sid_to_idx = {sid: i for i, sid in enumerate(sorted_sids_all)}
    train_spec_index_lists: dict[int, list[list[float]]] = defaultdict(list)
    for sid, p_map in train_spec_vecs.items():
        sidx = sid_to_idx[sid]
        for vec in p_map.values():
            train_spec_index_lists[sidx].append(vec)

    set_spec_indices: dict[str, list[int]] = defaultdict(list)
    for sid in sorted_sids_all:
        set_spec_indices[sets[sid]].append(sid_to_idx[sid])

    val_q_tensors_by_set: dict[str, tuple[Any, list[int]]] = {}
    for set_id, sidx_list in set_spec_indices.items():
        sidx_pos = {sidx: pos for pos, sidx in enumerate(sidx_list)}
        q_vecs_set = []
        q_targets = []
        for _, sid, txt in val_rows:
            if sets[sid] == set_id:
                q_vecs_set.append(raw_vecs[txt])
                q_targets.append(sidx_pos[sid_to_idx[sid]])
        if q_vecs_set:
            val_q_tensors_by_set[set_id] = (
                torch.tensor(q_vecs_set, dtype=torch.float32, device=dev),
                q_targets,
            )

    best_val_top5 = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}
    history: list[dict[str, float]] = []

    F = torch.nn.functional
    for epoch in range(1, epochs + 1):
        adapter.train()
        perm = torch.randperm(q_all.shape[0], device=dev)
        epoch_loss = 0.0
        steps = 0
        for start in range(0, q_all.shape[0], batch_size):
            idx = perm[start : start + batch_size]
            if idx.numel() < 4:
                continue
            optimizer.zero_grad()
            aq = adapter(q_all[idx])
            ap = adapter(p_all[idx])
            an = adapter(n_all[idx])
            loss = matryoshka_infonce_loss(torch, aq, ap, an, dims=dims, temperature=0.05)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
            optimizer.step()
            epoch_loss += float(loss.detach().cpu().item())
            steps += 1

        # Fast tensor validation check on strictly disjoint val_parts against train centroids
        adapter.eval()
        with torch.no_grad():
            set_top5s: list[float] = []
            for set_id, sidx_list in set_spec_indices.items():
                if set_id not in val_q_tensors_by_set:
                    continue
                cent_rows = []
                for sidx in sidx_list:
                    vecs = train_spec_index_lists.get(sidx)
                    if vecs:
                        vt = torch.tensor(vecs, dtype=torch.float32, device=dev)
                        cent = F.normalize(adapter(vt).mean(dim=0, keepdim=True), p=2, dim=-1)[0]
                    else:
                        cent = torch.zeros(full_dim, dtype=torch.float32, device=dev)
                    cent_rows.append(cent)
                c_mat = torch.stack(cent_rows, dim=0)
                q_mat, t_pos = val_q_tensors_by_set[set_id]
                q_adp = adapter(q_mat)
                sims = q_adp @ c_mat.T
                top5_idx = torch.topk(sims, k=min(5, c_mat.shape[0]), dim=-1).indices.cpu().tolist()
                hits = sum(1 for pos, top_ids in zip(t_pos, top5_idx) if pos in top_ids)
                set_top5s.append(hits / len(t_pos))
            val_top5 = round(sum(set_top5s) / max(1, len(set_top5s)), 4)

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(epoch_loss / max(1, steps), 4),
                "val_top5": val_top5,
            }
        )
        if val_top5 >= best_val_top5:
            best_val_top5 = val_top5
            best_state = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}

    adapter.load_state_dict(best_state)
    adapter.eval()
    all_texts = sorted(raw_vecs)
    with torch.no_grad():
        all_adapted: dict[str, list[float]] = {}
        for start in range(0, len(all_texts), 512):
            batch_t = all_texts[start : start + 512]
            bt = torch.tensor([raw_vecs[t] for t in batch_t], dtype=torch.float32, device=dev)
            out_vecs = adapter(bt).cpu().tolist()
            for t, vec in zip(batch_t, out_vecs):
                all_adapted[t] = vec

    test_eval = _eval_split_lopo_subset(
        responses,
        sets,
        test_parts,
        raw_vecs=raw_vecs,
        adapted_vecs=all_adapted,
        dims=dims,
    )

    if save_adapter_path is not None:
        dest_pt = _validate_external_out(save_adapter_path)
        dest_pt.parent.mkdir(parents=True, exist_ok=True)
        tmp_pt = dest_pt.with_suffix(".tmp")
        torch.save(
            {
                "model_id": cache_payload.get("model_id", "BAAI/bge-m3"),
                "dim": full_dim,
                "dims": dims,
                "state_dict": best_state,
            },
            tmp_pt,
        )
        os.chmod(tmp_pt, 0o600)
        os.replace(tmp_pt, dest_pt)

    report = {
        "base_model_id": cache_payload.get("model_id", "BAAI/bge-m3"),
        "device": dev,
        "dim": full_dim,
        "matryoshka_dims": list(dims),
        "split_counts": {
            "train_participants": len(train_parts),
            "val_participants": len(val_parts),
            "test_participants": len(test_parts),
            "train_pairs": len(train_pairs),
        },
        "best_val_top5": best_val_top5,
        "history": history,
        "heldout_test": test_eval,
    }
    if out_path is not None:
        _save_outside_json(out_path, report)
    return report


def run_embeddinggemma2_lora(
    *,
    catalog_dir: Path = DEFAULT_CATALOG,
    workbook_path: Path | None = None,
    model_id: str = "google/embeddinggemma-2",
    rank: int = 8,
    alpha: float = 16.0,
    lr: float = 2e-4,
    epochs: int = 3,
    device: str = "auto",
    dry_run: bool = False,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Cluster-safe (182 clusters train/val/test) LoRA + Matryoshka trainer for EmbeddingGemma 2."""
    torch = _import_torch()
    resolved_cat = catalog_dir.expanduser()
    resolved_wb = workbook_path.expanduser() if workbook_path else discover_default_workbook(resolved_cat)
    cards = load_evidence_cards(resolved_cat, workbook_path=resolved_wb)
    splits = build_catalog_splits(resolved_cat, workbook_path=resolved_wb)
    spec_map = splits["specimen_splits"]
    train_ids = {sid for sid, sp in spec_map.items() if sp == "train"}  # type: ignore[attr-defined]
    val_ids = {sid for sid, sp in spec_map.items() if sp == "val"}  # type: ignore[attr-defined]
    test_ids = {sid for sid, sp in spec_map.items() if sp == "test"}  # type: ignore[attr-defined]

    # Verify zero physical-cluster overlap across catalog splits
    cluster_sets = {
        name: {cards[sid].physical_cluster_id or sid for sid in ids if sid in cards}
        for name, ids in (("train", train_ids), ("val", val_ids), ("test", test_ids))
    }
    if (cluster_sets["train"] & cluster_sets["val"]) or (cluster_sets["train"] & cluster_sets["test"]):
        raise RuntimeError("Cluster leakage detected in catalog split.")

    # Build contrastive triplets + hard negatives strictly from train_ids
    train_cards = {sid: cards[sid] for sid in sorted(train_ids) if sid in cards}
    diag_pairs = select_diagnostic_pairs(train_cards, sorted(train_cards), max_pairs=64, pool_limit=len(train_cards))
    hard_neg_map: dict[str, str] = {}
    for dp in diag_pairs:
        hard_neg_map.setdefault(dp.first_id, dp.second_id)
        hard_neg_map.setdefault(dp.second_id, dp.first_id)

    triplets: list[tuple[str, str, str]] = []
    train_list = sorted(train_cards)
    for idx, sid in enumerate(train_list):
        c = train_cards[sid]
        neg_sid = hard_neg_map.get(sid) or train_list[(idx + 1) % len(train_list)]
        neg_c = train_cards[neg_sid]
        neg_hint = next(iter(neg_c.observed_facets().values()), neg_c.name)
        query = f"{c.affective_text}, {neg_hint} 아닌 마감"
        doc_pos = f"{c.name}: {c.affective_text} | {c.metadata_text()}".strip()
        doc_neg = f"{neg_c.name}: {neg_c.affective_text} | {neg_c.metadata_text()}".strip()
        triplets.append((query, doc_pos, doc_neg))

    if dry_run:
        nn = torch.nn
        toy = nn.Sequential(nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 64))
        replaced = inject_lora_layers(toy, torch, target_substrings=("0", "2"), rank=rank, alpha=alpha)
        trainable = [p for p in toy.parameters() if p.requires_grad]
        frozen = [p for p in toy.parameters() if not p.requires_grad]
        opt = torch.optim.AdamW(trainable, lr=lr)
        q = torch.randn(8, 64)
        p = torch.randn(8, 64)
        n = torch.randn(8, 64)
        loss = matryoshka_infonce_loss(torch, toy(q), toy(p), toy(n), dims=(16, 32, 64))
        loss.backward()
        opt.step()
        opt.zero_grad()
        loss2 = matryoshka_infonce_loss(torch, toy(q), toy(p), toy(n), dims=(16, 32, 64))
        loss2.backward()
        grad_ok = all(param.grad is not None and float(param.grad.abs().sum().item()) > 0.0 for param in trainable)
        opt.step()
        return {
            "mode": "dry_run",
            "model_id": model_id,
            "train_clusters": len(cluster_sets["train"]),
            "val_clusters": len(cluster_sets["val"]),
            "test_clusters": len(cluster_sets["test"]),
            "triplets_constructed": len(triplets),
            "lora_modules_injected": replaced,
            "trainable_params": sum(x.numel() for x in trainable),
            "frozen_params": sum(x.numel() for x in frozen),
            "loss": round(float(loss2.item()), 4),
            "grad_verified": grad_ok,
        }

    # Real HF gated run (requires HF_TOKEN & accepted license)
    import transformers  # type: ignore[import-not-found]

    dev = _select_device(torch, device)
    dtype = torch.bfloat16 if dev in ("mps", "cuda") else torch.float32
    cfg = transformers.AutoConfig.from_pretrained(model_id, audio_config=None)
    proc = transformers.AutoProcessor.from_pretrained(model_id)
    model = transformers.AutoModel.from_pretrained(model_id, config=cfg, torch_dtype=dtype)
    replaced = inject_lora_layers(model, torch, rank=rank, alpha=alpha)
    model.to(dev)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-2)

    losses: list[float] = []
    model.train()
    for _epoch in range(epochs):
        for start in range(0, len(triplets), 8):
            batch = triplets[start : start + 8]
            if len(batch) < 2:
                continue
            q_in = proc(text=[f"task: search result | query: {b[0]}" for b in batch], padding=True, truncation=True, return_tensors="pt").to(dev)
            p_in = proc(text=[f"title: CMF Specimen | text: {b[1]}" for b in batch], padding=True, truncation=True, return_tensors="pt").to(dev)
            n_in = proc(text=[f"title: CMF Specimen | text: {b[2]}" for b in batch], padding=True, truncation=True, return_tensors="pt").to(dev)
            q_out = model(**q_in).last_hidden_state.mean(dim=1)
            p_out = model(**p_in).last_hidden_state.mean(dim=1)
            n_out = model(**n_in).last_hidden_state.mean(dim=1)
            optimizer.zero_grad()
            loss = matryoshka_infonce_loss(torch, q_out, p_out, n_out, dims=(128, 256, 512, 768))
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu().item()))

    if out_dir is not None:
        dest_dir = _validate_external_out(out_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        lora_weights = {
            k: v.detach().cpu() for k, v in model.state_dict().items() if "lora_" in k
        }
        adapter_file = dest_dir / "embeddinggemma2-cmf-lora.pt"
        tmp_f = adapter_file.with_suffix(".tmp")
        torch.save({"model_id": model_id, "rank": rank, "alpha": alpha, "state_dict": lora_weights}, tmp_f)
        os.chmod(tmp_f, 0o600)
        os.replace(tmp_f, adapter_file)

    return {
        "mode": "trained",
        "model_id": model_id,
        "device": dev,
        "train_triplets": len(triplets),
        "lora_modules_injected": replaced,
        "mean_loss": round(sum(losses) / max(1, len(losses)), 4),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    adp_p = sub.add_parser("adapt-cached", help="Train residual Matryoshka adapter on participant-split cache")
    adp_p.add_argument("--responses", type=Path, default=DEFAULT_RESPONSES)
    adp_p.add_argument("--lopo-cache", type=Path, required=True)
    adp_p.add_argument("--epochs", type=int, default=12)
    adp_p.add_argument("--batch-size", type=int, default=128)
    adp_p.add_argument("--lr", type=float, default=1e-3)
    adp_p.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    adp_p.add_argument("--save-adapter", type=Path)
    adp_p.add_argument("--out", type=Path)

    gemma_p = sub.add_parser("lora-embeddinggemma2", help="Cluster-safe LoRA+MRL fine-tuning for EmbeddingGemma 2")
    gemma_p.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    gemma_p.add_argument("--workbook", type=Path)
    gemma_p.add_argument("--no-workbook", action="store_true")
    gemma_p.add_argument("--model", default="google/embeddinggemma-2")
    gemma_p.add_argument("--rank", type=int, default=8)
    gemma_p.add_argument("--alpha", type=float, default=16.0)
    gemma_p.add_argument("--lr", type=float, default=2e-4)
    gemma_p.add_argument("--epochs", type=int, default=3)
    gemma_p.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    gemma_p.add_argument("--dry-run", action="store_true")
    gemma_p.add_argument("--out-dir", type=Path)

    args = parser.parse_args(argv)
    try:
        if args.command == "adapt-cached":
            report = train_and_eval_cached_adapter(
                responses_path=args.responses,
                lopo_cache_path=args.lopo_cache,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                device=args.device,
                save_adapter_path=args.save_adapter,
                out_path=args.out,
            )
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0
        if args.command == "lora-embeddinggemma2":
            wb = None if args.no_workbook else (args.workbook or discover_default_workbook(args.catalog.expanduser()))
            report = run_embeddinggemma2_lora(
                catalog_dir=args.catalog,
                workbook_path=wb,
                model_id=args.model,
                rank=args.rank,
                alpha=args.alpha,
                lr=args.lr,
                epochs=args.epochs,
                device=args.device,
                dry_run=args.dry_run,
                out_dir=args.out_dir,
            )
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
