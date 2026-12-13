"""PyTorch-native LoRA & Matryoshka (MRL) contrastive fine-tuning adapters (lazy ML imports)."""

import argparse
from collections import defaultdict
from collections.abc import Mapping, Sequence
import io
import json
import math
import os
from pathlib import Path
from random import Random
import re
from statistics import median
import sys
import time
from typing import Any

from cmf.evaluation import rank_metrics
from cmf.evidence import EvidenceCard, discover_default_workbook, load_evidence_cards
from cmf.generation import RetrievalIndex
from cmf.ingest import load_response_sets, load_responses
from cmf.properties import (
    SpecimenPropertyProfile,
    compute_property_similarity,
    extract_specimen_properties,
    parse_property_query,
    score_property_compatibility,
)
from cmf.retrieval import reciprocal_rank_fusion, select_diagnostic_pairs
from cmf.splits import (
    DEFAULT_CATALOG,
    DEFAULT_RESPONSES,
    build_catalog_splits,
    build_response_splits,
)
from cmf.workbook import read_image_bytes


VALID_SPLIT_MODES: tuple[str, ...] = ("unseen_participant", "unseen_specimen", "double_unseen")


def _validate_external_out(path: Path) -> Path:
    expanded = path.expanduser()
    if expanded.is_symlink():
        raise ValueError("Fine-tuning output path cannot be a symbolic link.")
    dest = expanded.resolve()
    repo = Path(__file__).resolve().parents[2]
    if dest.is_relative_to(repo):
        raise ValueError("Fine-tuning weights and metrics must reside outside this repository.")
    return dest


def _save_outside_json(path: Path, payload: Mapping[str, Any]) -> Path:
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
    """Build a zero-peft LoRALinear wrapper around nn.Linear with float32 LoRA weights."""
    nn = torch.nn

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
            # Keep LoRA adapters in float32 even when frozen backbone uses bfloat16 (prevents MPS gradient underflow).
            self.lora_A = nn.Parameter(
                torch.empty(self.in_features, self.rank, device=dev, dtype=torch.float32)
            )
            self.lora_B = nn.Parameter(
                torch.zeros(self.rank, self.out_features, device=dev, dtype=torch.float32)
            )
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        def forward(self, x: Any) -> Any:
            out = self.base(x)
            x_dropped = self.drop(x)
            if x_dropped.dtype != torch.float32:
                x_dropped = x_dropped.float()
            delta = (x_dropped @ self.lora_A @ self.lora_B) * self.scaling
            if delta.dtype != out.dtype:
                delta = delta.to(out.dtype)
            return out + delta

    return LoRALinear


def inject_lora_layers(
    module: Any,
    torch: Any,
    *,
    target_substrings: Sequence[str] = ("q_proj", "k_proj", "v_proj", "o_proj", "query", "key", "value"),
    min_layer_by_prefix: Mapping[str, int] | None = None,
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
        if not (isinstance(child, nn.Linear) and any(sub in name for sub in target_substrings)):
            continue
        if min_layer_by_prefix:
            skip = False
            for prefix, min_idx in min_layer_by_prefix.items():
                if prefix in name:
                    seg = name.split(prefix, 1)[1].split(".", 1)[0]
                    if seg.isdigit() and int(seg) < int(min_idx):
                        skip = True
                        break
            if skip:
                continue
        parent = module
        parts = name.split(".")
        for part in parts[:-1]:
            parent = getattr(parent, part)
        targets.append((parent, parts[-1], child))

    for parent, attr, lin in targets:
        setattr(parent, attr, LoRALinear(lin, rank=rank, alpha=alpha, dropout=dropout))
    return len(targets)


def load_lora_checkpoint(
    module: Any,
    torch: Any,
    ckpt_path: Path,
    *,
    dropout: float = 0.0,
    trainable: bool = False,
) -> dict[str, Any]:
    """Load saved LoRA weights into a backbone module by inspecting checkpoint state_dict keys."""
    resolved = ckpt_path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"LoRA checkpoint not found: {resolved}")
    try:
        raw_obj = torch.load(resolved, map_location="cpu", weights_only=True)
    except TypeError:
        raw_obj = torch.load(resolved, map_location="cpu")

    if isinstance(raw_obj, Mapping) and "state_dict" in raw_obj:
        metadata = {k: v for k, v in raw_obj.items() if k != "state_dict"}
        state_dict = dict(raw_obj["state_dict"])
    elif isinstance(raw_obj, Mapping):
        metadata = {}
        state_dict = dict(raw_obj)
    else:
        raise ValueError(f"Unsupported LoRA checkpoint payload in {resolved}")

    lora_a_keys = sorted(k for k in state_dict if k.endswith(".lora_A"))
    if not lora_a_keys:
        raise ValueError(f"No '.lora_A' tensors found in checkpoint: {resolved}")

    nn = torch.nn
    LoRALinear = create_lora_linear_class(torch)
    alpha = float(metadata.get("alpha", 16.0))
    modules_loaded = 0
    finite_tensors = 0
    nonzero_tensors = 0
    tensor_count = 0

    for a_key in lora_a_keys:
        mod_path = a_key[: -len(".lora_A")]
        b_key = f"{mod_path}.lora_B"
        if b_key not in state_dict:
            raise KeyError(f"Missing paired lora_B tensor for '{mod_path}' in {resolved}")
        a_tensor = state_dict[a_key]
        b_tensor = state_dict[b_key]
        inferred_rank = int(metadata.get("rank") or a_tensor.shape[1])

        parent = module
        parts = mod_path.split(".")
        for part in parts[:-1]:
            parent = parent[int(part)] if part.isdigit() and hasattr(parent, "__getitem__") else getattr(parent, part)
        attr = parts[-1]
        child = parent[int(attr)] if attr.isdigit() and hasattr(parent, "__getitem__") else getattr(parent, attr)

        if hasattr(child, "lora_A") and hasattr(child, "lora_B"):
            wrapper = child
        elif isinstance(child, nn.Linear):
            wrapper = LoRALinear(child, rank=inferred_rank, alpha=alpha, dropout=dropout)
            setattr(parent, attr, wrapper)
        else:
            raise TypeError(f"Target module '{mod_path}' is {type(child).__name__}, expected nn.Linear or LoRALinear.")

        with torch.no_grad():
            for param, src_t in ((wrapper.lora_A, a_tensor), (wrapper.lora_B, b_tensor)):
                if tuple(param.shape) != tuple(src_t.shape):
                    raise ValueError(
                        f"Shape mismatch on '{mod_path}': expected {tuple(param.shape)}, got {tuple(src_t.shape)}"
                    )
                if not bool(torch.isfinite(src_t).all().item()):
                    raise RuntimeError(f"Non-finite value detected in LoRA tensor '{mod_path}'.")
                param.copy_(src_t.to(device=param.device, dtype=torch.float32))
                param.requires_grad = bool(trainable)
                tensor_count += 1
                finite_tensors += 1
                if float(param.detach().abs().sum().item()) > 0.0:
                    nonzero_tensors += 1
        modules_loaded += 1

    if not trainable:
        for param in module.parameters():
            param.requires_grad = False

    return {
        "checkpoint_path": str(resolved),
        "model_id": str(metadata.get("model_id", "")),
        "rank": int(metadata.get("rank", state_dict[lora_a_keys[0]].shape[1])),
        "alpha": alpha,
        "best_epoch": metadata.get("best_epoch"),
        "modules_loaded": modules_loaded,
        "tensor_count": tensor_count,
        "finite_tensors": finite_tensors,
        "nonzero_tensors": nonzero_tensors,
        "all_zero_tensors": tensor_count - nonzero_tensors,
        "metadata": {k: v for k, v in metadata.items() if isinstance(v, (str, int, float, bool, list, dict)) or v is None},
    }


def create_contrastive_adapter_class(torch: Any) -> type[Any]:
    """Residual LayerNorm+MLP projection adapter preserving Matryoshka prefixes."""
    nn = torch.nn
    F = torch.nn.functional

    class ContrastiveProjectionAdapter(nn.Module):
        def __init__(self, dim: int, hidden_dim: int | None = None, dropout: float = 0.15) -> None:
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
    hard_neg_margin: float = 0.0,
    specimen_ids: Sequence[str] | None = None,
    hard_neg_weight: float | None = None,  # Deprecated kwarg retained only for signature compatibility; unused.
) -> Any:
    """Symmetric Matryoshka InfoNCE loss with full-scale hard negatives and optional false-negative masking."""
    del hard_neg_weight
    F = torch.nn.functional
    full_dim = int(q.shape[-1])
    active_dims = sorted({min(int(d), full_dim) for d in dims if int(d) > 0} | {full_dim})
    bsz = int(q.shape[0])
    labels = torch.arange(bsz, device=q.device)
    total_loss = q.new_zeros((), dtype=torch.float32)

    fn_mask: Any = None
    if specimen_ids is not None and len(specimen_ids) == bsz:
        # Mask off-diagonal entries that belong to the same physical specimen so they are never pushed apart.
        same_rows = [
            [i != j and specimen_ids[i] == specimen_ids[j] for j in range(bsz)]
            for i in range(bsz)
        ]
        if any(any(row) for row in same_rows):
            fn_mask = torch.tensor(same_rows, dtype=torch.bool, device=q.device)

    for d in active_dims:
        qd = F.normalize(q[:, :d].float(), p=2, dim=-1)
        pd = F.normalize(pos_d[:, :d].float(), p=2, dim=-1)
        logits_qp = (qd @ pd.T) / temperature
        logits_pq = (pd @ qd.T) / temperature
        if fn_mask is not None:
            logits_qp = logits_qp.masked_fill(fn_mask, -1e4)
            logits_pq = logits_pq.masked_fill(fn_mask, -1e4)

        if hard_neg_d is not None and hard_neg_d.numel() > 0:
            if hard_neg_d.dim() == 2:
                nd = F.normalize(hard_neg_d[:, :d].float(), p=2, dim=-1)
                hard_logits = ((qd * nd).sum(dim=-1, keepdim=True) + hard_neg_margin) / temperature
            elif hard_neg_d.dim() == 3:
                nd = F.normalize(hard_neg_d[:, :, :d].float(), p=2, dim=-1)
                hard_logits = ((qd.unsqueeze(1) * nd).sum(dim=-1) + hard_neg_margin) / temperature
            else:
                raise ValueError(f"hard_neg_d must be 2D or 3D, got shape {tuple(hard_neg_d.shape)}")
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


def _wilcoxon_p(diffs: Sequence[float]) -> float | None:
    nonzero = [d for d in diffs if abs(d) > 1e-12]
    if len(nonzero) < 5:
        return None
    try:
        from scipy.stats import wilcoxon  # type: ignore[import-not-found]

        stat = wilcoxon(nonzero, zero_method="wilcox", alternative="two-sided")
        return round(float(stat.pvalue), 6)
    except Exception:
        n = len(nonzero)
        ranked = sorted((abs(d), 1 if d > 0 else -1) for d in nonzero)
        w_pos = 0.0
        idx = 0
        while idx < n:
            end = idx + 1
            while end < n and math.isclose(ranked[end][0], ranked[idx][0], rel_tol=0.0, abs_tol=1e-12):
                end += 1
            avg_rank = 0.5 * ((idx + 1) + end)
            for k in range(idx, end):
                if ranked[k][1] > 0:
                    w_pos += avg_rank
            idx = end
        mean_w = n * (n + 1) / 4.0
        sd_w = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
        if sd_w <= 0.0:
            return None
        z = (w_pos - mean_w) / sd_w
        p = math.erfc(abs(z) / math.sqrt(2.0))
        return round(min(1.0, max(0.0, p)), 6)


def paired_bootstrap_significance(
    baseline_scores: Sequence[float],
    comparison_scores: Sequence[float],
    *,
    n_resamples: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute paired bootstrap mean delta, 95% CI, two-sided p-value, and Wilcoxon p."""
    if len(baseline_scores) != len(comparison_scores):
        raise ValueError("baseline_scores and comparison_scores must have equal length.")
    n = len(baseline_scores)
    if n < 2:
        raise ValueError("paired_bootstrap_significance requires at least 2 paired observations.")
    if n_resamples < 100:
        raise ValueError("n_resamples must be >= 100.")

    diffs = [float(b) - float(a) for a, b in zip(baseline_scores, comparison_scores)]
    obs_mean = sum(diffs) / n
    rng = Random(seed)
    boot_means: list[float] = []
    for _ in range(n_resamples):
        boot_means.append(sum(diffs[rng.randrange(n)] for _ in range(n)) / n)
    boot_means.sort()
    ci_lo = boot_means[max(0, int(round(0.025 * (n_resamples - 1))))]
    ci_hi = boot_means[min(n_resamples - 1, int(round(0.975 * (n_resamples - 1))))]
    # Standard two-sided bootstrap p-value: fraction of replicates crossing zero in the opposite tail.
    if obs_mean >= 0.0:
        tail = sum(m <= 0.0 for m in boot_means)
    else:
        tail = sum(m >= 0.0 for m in boot_means)
    p_two = min(1.0, max(1.0 / (n_resamples + 1), 2.0 * (tail / n_resamples)))
    return {
        "n": n,
        "n_resamples": n_resamples,
        "delta_mean": round(obs_mean, 4),
        "ci95_low": round(ci_lo, 4),
        "ci95_high": round(ci_hi, 4),
        "p_value": round(p_two, 6),
        "wilcoxon_p": _wilcoxon_p(diffs),
        "significant_05": bool(p_two < 0.05),
    }


def _partition_responses_strict(
    responses: Sequence[tuple[str, str, str]],
    specimen_sets: Mapping[str, str],
    *,
    split_mode: str = "unseen_participant",
    seed: int = 42,
) -> dict[str, Any]:
    if split_mode not in VALID_SPLIT_MODES:
        raise ValueError(f"Unsupported split_mode '{split_mode}'. Expected one of {VALID_SPLIT_MODES}.")
    splits = build_response_splits(responses, specimen_sets, seed=seed)
    part_map: Mapping[str, str] = splits["participant_splits"]  # type: ignore[assignment]
    spec_map: Mapping[str, str] = splits["specimen_splits"]  # type: ignore[assignment]

    train_parts = {p for p, sp in part_map.items() if sp == "train"}
    val_parts = {p for p, sp in part_map.items() if sp == "val"}
    test_parts = {p for p, sp in part_map.items() if sp == "test"}
    train_specs = {s for s, sp in spec_map.items() if sp == "train"}
    val_specs = {s for s, sp in spec_map.items() if sp == "val"}
    test_specs = {s for s, sp in spec_map.items() if sp == "test"}
    all_parts = set(part_map)
    all_specs = set(spec_map)

    if split_mode == "unseen_participant":
        assert train_parts.isdisjoint(val_parts) and train_parts.isdisjoint(test_parts)
        train_rows = [r for r in responses if r[0] in train_parts]
        val_rows = [r for r in responses if r[0] in val_parts]
        test_rows = [r for r in responses if r[0] in test_parts]
        val_pool_specs = all_specs
        test_pool_specs = all_specs
    elif split_mode == "unseen_specimen":
        assert train_specs.isdisjoint(val_specs) and train_specs.isdisjoint(test_specs)
        train_rows = [r for r in responses if r[1] in train_specs]
        val_rows = [r for r in responses if r[1] in val_specs]
        test_rows = [r for r in responses if r[1] in test_specs]
        val_pool_specs = val_specs
        test_pool_specs = test_specs
    else:  # double_unseen
        assert train_parts.isdisjoint(test_parts) and train_specs.isdisjoint(test_specs)
        assert train_parts.isdisjoint(val_parts) and train_specs.isdisjoint(val_specs)
        train_rows = [r for r in responses if r[0] in train_parts and r[1] in train_specs]
        val_rows = [r for r in responses if r[0] in val_parts and r[1] in val_specs]
        test_rows = [r for r in responses if r[0] in test_parts and r[1] in test_specs]
        val_pool_specs = val_specs
        test_pool_specs = test_specs

    return {
        "split_mode": split_mode,
        "train_rows": train_rows,
        "val_rows": val_rows,
        "test_rows": test_rows,
        "train_parts": train_parts,
        "val_parts": val_parts,
        "test_parts": test_parts,
        "all_parts": all_parts,
        "train_specs": train_specs,
        "val_specs": val_specs,
        "test_specs": test_specs,
        "all_specs": all_specs,
        "val_pool_specs": val_pool_specs,
        "test_pool_specs": test_pool_specs,
    }


def _evaluate_split_subset(
    responses: Sequence[tuple[str, str, str]],
    specimen_sets: Mapping[str, str],
    eval_rows: Sequence[tuple[str, str, str]],
    *,
    raw_doc_vecs: Mapping[str, Sequence[float]],
    raw_q_vecs: Mapping[str, Sequence[float]] | None = None,
    tuned_doc_vecs: Mapping[str, Sequence[float]],
    tuned_q_vecs: Mapping[str, Sequence[float]] | None = None,
    dims: Sequence[int] = (128, 256, 512, 1024),
    candidate_pool_specs: set[str] | None = None,
    reference_participants: set[str] | None = None,
    tuned_prefix: str = "tuned",
    k_rrf: int = 60,
    n_bootstrap: int = 5000,
) -> dict[str, Any]:
    """Evaluate Frozen vs Tuned vs BM25+Tuned RRF on an arbitrary non-leaky split with bootstrap stats."""
    if not eval_rows:
        raise ValueError("Held-out split has no evaluable responses.")
    rq_vecs = raw_q_vecs if raw_q_vecs is not None else raw_doc_vecs
    tq_vecs = tuned_q_vecs if tuned_q_vecs is not None else tuned_doc_vecs
    allowed_ref_parts = reference_participants if reference_participants is not None else {r[0] for r in responses}
    allowed_pool = candidate_pool_specs if candidate_pool_specs is not None else set(specimen_sets)

    by_participant_all: dict[str, list[tuple[str, str]]] = defaultdict(list)
    all_docs_ref: dict[str, list[str]] = defaultdict(list)
    spec_by_set: dict[str, list[str]] = defaultdict(list)

    for pid, sid, txt in responses:
        if txt not in raw_doc_vecs:
            continue
        by_participant_all[pid].append((sid, txt))
        if pid in allowed_ref_parts:
            all_docs_ref[sid].append(txt)

    seen_sids = {sid for _, sid, txt in responses if txt in raw_doc_vecs}
    for sid in sorted(seen_sids):
        if sid in allowed_pool:
            spec_by_set[specimen_sets[sid]].append(sid)

    def _spec_centroids(
        vecs: Mapping[str, Sequence[float]], dim: int
    ) -> tuple[dict[str, list[float]], dict[str, dict[str, list[float]]]]:
        tot: dict[str, list[float]] = {}
        by_p: dict[str, dict[str, list[float]]] = defaultdict(dict)
        for pid, sid, txt in responses:
            if pid not in allowed_ref_parts or txt not in vecs or sid not in allowed_pool:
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

    raw_dim = len(next(iter(raw_doc_vecs.values())))
    valid_dims = tuple(sorted({min(int(d), len(next(iter(tuned_doc_vecs.values())))) for d in dims if int(d) > 0}))
    max_d = max(valid_dims)
    raw_tot, raw_by_p = _spec_centroids(raw_doc_vecs, raw_dim)
    adp_by_dim = {d: _spec_centroids(tuned_doc_vecs, d) for d in valid_dims}

    eval_by_p: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for pid, sid, txt in eval_rows:
        if txt in raw_doc_vecs and txt in rq_vecs and sid in raw_tot:
            eval_by_p[pid].append((sid, txt))
    eval_parts = sorted(eval_by_p)
    if not eval_parts:
        raise ValueError("No evaluable queries matched reference pool.")

    tuned_methods = [f"{tuned_prefix}_{d}d" for d in valid_dims]
    methods = ("bm25_raw", "frozen_dense", "bm25_plus_frozen_rrf", *tuned_methods, f"bm25_plus_{tuned_prefix}_rrf")
    full_tuned_key = f"{tuned_prefix}_{max_d}d"
    tuned_rrf_key = f"bm25_plus_{tuned_prefix}_rrf"

    by_set_part: dict[str, dict[str, dict[str, list[dict[str, float]]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    per_query_rows: dict[str, dict[str, list[float]]] = {
        m: {k: [] for k in ("top1", "top5", "top10", "mrr", "ndcg10")}
        for m in methods
    }

    for pid in eval_parts:
        part_specs = {sid for sid, _ in by_participant_all.get(pid, ())}
        bm25_indices: dict[str, RetrievalIndex] = {}

        for target_sid, query_txt in sorted(eval_by_p[pid]):
            set_id = specimen_sets[target_sid]
            pool_sids = spec_by_set[set_id]
            if set_id not in bm25_indices:
                bm25_docs: dict[str, str] = {}
                for sid in pool_sids:
                    if sid in part_specs and pid in allowed_ref_parts:
                        rem = [
                            t
                            for o_pid, o_items in by_participant_all.items()
                            if o_pid != pid and o_pid in allowed_ref_parts
                            for o_sid, t in o_items
                            if o_sid == sid
                        ]
                        bm25_docs[sid] = "\n".join(rem)
                    else:
                        bm25_docs[sid] = "\n".join(all_docs_ref.get(sid, ()))
                bm25_indices[set_id] = RetrievalIndex(bm25_docs)

            bm25_ranking = bm25_indices[set_id].rank(query_txt, expand=False)

            fq = _l2_py(rq_vecs[query_txt])
            f_scores: list[tuple[str, float]] = []
            for sid in pool_sids:
                tot_v = raw_tot[sid]
                p_v = raw_by_p.get(pid, {}).get(sid) if pid in allowed_ref_parts else None
                diff = [tot_v[i] - p_v[i] for i in range(raw_dim)] if p_v is not None else tot_v
                c_vec = _l2_py(diff)
                f_scores.append((sid, sum(fq[i] * c_vec[i] for i in range(raw_dim))))
            f_rank = sorted(f_scores, key=lambda item: (-item[1], item[0]))
            f_rrf = reciprocal_rank_fusion(
                {"bm25": bm25_ranking, "frozen": [(s, sc + 2.0) for s, sc in f_rank]},
                k=k_rrf,
            )

            row_by_method: dict[str, dict[str, float]] = {
                "bm25_raw": rank_metrics(bm25_ranking, target_sid),
                "frozen_dense": rank_metrics(f_rank, target_sid),
                "bm25_plus_frozen_rrf": rank_metrics(f_rrf, target_sid),
            }

            for d in valid_dims:
                a_tot, a_by_p = adp_by_dim[d]
                aq = _l2_py(tq_vecs[query_txt][:d])
                a_scores: list[tuple[str, float]] = []
                for sid in pool_sids:
                    tot_v = a_tot[sid]
                    p_v = a_by_p.get(pid, {}).get(sid) if pid in allowed_ref_parts else None
                    diff = [tot_v[i] - p_v[i] for i in range(d)] if p_v is not None else tot_v
                    c_vec = _l2_py(diff)
                    a_scores.append((sid, sum(aq[i] * c_vec[i] for i in range(d))))
                a_rank = sorted(a_scores, key=lambda item: (-item[1], item[0]))
                m_key = f"{tuned_prefix}_{d}d"
                row_by_method[m_key] = rank_metrics(a_rank, target_sid)
                if d == max_d:
                    fused = reciprocal_rank_fusion(
                        {"bm25": bm25_ranking, "tuned": [(s, sc + 2.0) for s, sc in a_rank]},
                        k=k_rrf,
                    )
                    row_by_method[tuned_rrf_key] = rank_metrics(fused, target_sid)

            for m_key, metrics in row_by_method.items():
                by_set_part[set_id][pid][m_key].append(metrics)
                for mk, mv in metrics.items():
                    per_query_rows[m_key][mk].append(float(mv))

    set_macro: dict[str, dict[str, float]] = {}
    part_scores: dict[str, dict[str, list[float]]] = {
        m: {k: [] for k in ("top1", "top5", "top10", "mrr", "ndcg10")}
        for m in methods
    }
    for m in methods:
        set_means: list[dict[str, float]] = []
        for set_id in sorted(by_set_part):
            p_means = []
            for pid in sorted(by_set_part[set_id]):
                rows = by_set_part[set_id][pid][m]
                p_mean = {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}
                p_means.append(p_mean)
                for mk, mv in p_mean.items():
                    part_scores[m][mk].append(float(mv))
            set_means.append({k: sum(pm[k] for pm in p_means) / len(p_means) for k in p_means[0]})
        set_macro[m] = {k: round(sum(sm[k] for sm in set_means) / len(set_means), 4) for k in set_means[0]}

    significance: dict[str, Any] = {}
    if n_bootstrap >= 100 and len(per_query_rows["bm25_raw"]["ndcg10"]) >= 2:
        pairs_to_test = [
            ("tuned_vs_frozen", "frozen_dense", full_tuned_key),
            ("tuned_rrf_vs_frozen_rrf", "bm25_plus_frozen_rrf", tuned_rrf_key),
            ("tuned_rrf_vs_bm25", "bm25_raw", tuned_rrf_key),
        ]
        for comp_name, base_m, cmp_m in pairs_to_test:
            significance[comp_name] = {
                "query_level": {
                    metric: paired_bootstrap_significance(
                        per_query_rows[base_m][metric],
                        per_query_rows[cmp_m][metric],
                        n_resamples=n_bootstrap,
                    )
                    for metric in ("ndcg10", "top5", "mrr", "top1")
                },
                "participant_level": {
                    metric: paired_bootstrap_significance(
                        part_scores[base_m][metric],
                        part_scores[cmp_m][metric],
                        n_resamples=n_bootstrap,
                    )
                    for metric in ("ndcg10", "top5", "mrr", "top1")
                }
                if len(part_scores[base_m]["ndcg10"]) >= 2
                else {},
            }

    return {
        "test_participants": len(eval_parts),
        "test_specimens": len({sid for sid, _ in sum((eval_by_p[p] for p in eval_parts), [])}),
        "test_queries": len(per_query_rows["bm25_raw"]["ndcg10"]),
        "pool_size_total": sum(len(v) for v in spec_by_set.values()),
        "set_macro": set_macro,
        "significance": significance,
        "per_query_metrics": per_query_rows,
        "per_participant_metrics": part_scores,
    }


def _mine_train_hard_negatives(
    responses: Sequence[tuple[str, str, str]],
    specimen_sets: Mapping[str, str],
    raw_doc_vecs: Mapping[str, list[float]],
    train_sids: set[str],
    train_parts: set[str] | None,
    *,
    top_k: int = 8,
) -> tuple[dict[str, list[tuple[str, str]]], dict[str, list[str]]]:
    """Precompute per-specimen training entries and same-set semi-hard negative pools strictly from train split."""
    spec_items: dict[str, list[tuple[str, str]]] = defaultdict(list)
    dim = len(next(iter(raw_doc_vecs.values())))
    spec_sums: dict[str, list[float]] = {}
    for pid, sid, txt in responses:
        if sid not in train_sids or txt not in raw_doc_vecs:
            continue
        if train_parts is not None and pid not in train_parts:
            continue
        spec_items[sid].append((pid, txt))
        acc = spec_sums.get(sid)
        v = raw_doc_vecs[txt]
        if acc is None:
            spec_sums[sid] = list(v)
        else:
            for i in range(dim):
                acc[i] += v[i]

    centroids = {sid: _l2_py(vec) for sid, vec in spec_sums.items()}
    by_set: dict[str, list[str]] = defaultdict(list)
    for sid in sorted(centroids):
        by_set[specimen_sets[sid]].append(sid)

    hard_pool: dict[str, list[str]] = {}
    for sid, c_vec in centroids.items():
        same_set = [o for o in by_set[specimen_sets[sid]] if o != sid]
        scored = sorted(
            ((o, sum(a * b for a, b in zip(c_vec, centroids[o]))) for o in same_set),
            key=lambda item: (-item[1], item[0]),
        )
        hard_pool[sid] = [o for o, _ in scored[:top_k]]
    return spec_items, hard_pool


def _build_epoch_unique_batches(
    rng: Random,
    spec_items: Mapping[str, Sequence[tuple[str, str]]],
    hard_pool: Mapping[str, Sequence[str]],
    *,
    batch_size: int = 64,
    passes_per_epoch: int = 12,
) -> list[list[tuple[str, str, str, str]]]:
    """Sample distinct-participant (q_txt, p_txt, n_txt, sid) tuples with 0% same-specimen batch collision."""
    eligible_sids = sorted(sid for sid, rows in spec_items.items() if len(rows) >= 2 and hard_pool.get(sid))
    if not eligible_sids:
        raise ValueError("No eligible training specimens with >=2 responses and hard negatives.")

    batches: list[list[tuple[str, str, str, str]]] = []
    eff_bs = max(2, min(int(batch_size), len(eligible_sids)))
    for _ in range(passes_per_epoch):
        order = list(eligible_sids)
        rng.shuffle(order)
        for start in range(0, len(order), eff_bs):
            chunk_sids = order[start : start + eff_bs]
            if len(chunk_sids) < 2:
                continue
            batch: list[tuple[str, str, str, str]] = []
            for sid in chunk_sids:
                rows = spec_items[sid]
                q_idx = rng.randrange(len(rows))
                p_idx = rng.randrange(len(rows))
                while p_idx == q_idx:
                    p_idx = rng.randrange(len(rows))
                q_txt = rows[q_idx][1]
                p_txt = rows[p_idx][1]
                neg_sid = rng.choice(hard_pool[sid])
                n_txt = rng.choice(spec_items[neg_sid])[1]
                batch.append((q_txt, p_txt, n_txt, sid))
            batches.append(batch)
    return batches


def _quick_val_ndcg10(
    q_vecs_val: Sequence[tuple[str, Any, str]],
    train_spec_centroids: Mapping[str, Any],
    specimen_sets: Mapping[str, str],
    set_specs: Mapping[str, Sequence[str]],
    torch: Any,
) -> tuple[float, float]:
    """Compute validation Top@5 and nDCG@10 against strictly train-split centroids."""
    by_set_c: dict[str, tuple[list[str], Any]] = {}
    for set_id, sids in set_specs.items():
        avail = [s for s in sids if s in train_spec_centroids]
        if avail:
            by_set_c[set_id] = (avail, torch.stack([train_spec_centroids[s] for s in avail], dim=0))

    top5_list: list[float] = []
    ndcg_list: list[float] = []
    for target_sid, q_vec, _ in q_vecs_val:
        set_id = specimen_sets[target_sid]
        if set_id not in by_set_c:
            continue
        avail_sids, c_mat = by_set_c[set_id]
        if target_sid not in avail_sids:
            continue
        target_pos = avail_sids.index(target_sid)
        sims = (q_vec @ c_mat.T).tolist()
        # Rank descending with deterministic tie break
        ranked_idx = sorted(range(len(avail_sids)), key=lambda idx: (-sims[idx], avail_sids[idx]))
        pos_1 = ranked_idx.index(target_pos) + 1
        top5_list.append(1.0 if pos_1 <= 5 else 0.0)
        ndcg_list.append(1.0 / math.log2(pos_1 + 1) if pos_1 <= 10 else 0.0)
    if not ndcg_list:
        return 0.0, 0.0
    return (
        round(sum(top5_list) / len(top5_list), 4),
        round(sum(ndcg_list) / len(ndcg_list), 4),
    )


def train_and_eval_cached_adapter(
    *,
    responses_path: Path = DEFAULT_RESPONSES,
    lopo_cache_path: Path,
    split_mode: str = "unseen_participant",
    epochs: int = 18,
    batch_size: int = 64,
    lr: float = 5e-4,
    dropout: float = 0.15,
    device: str = "auto",
    seed: int = 2025,
    split_seed: int = 42,
    n_bootstrap: int = 5000,
    save_adapter_path: Path | None = None,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Train MRL ContrastiveProjectionAdapter v2 with zero FN-collision, hard-neg mining, and bootstrap stats."""
    torch = _import_torch()
    torch.manual_seed(seed)
    rng = Random(seed)

    resolved_resp = responses_path.expanduser()
    responses = load_responses(resolved_resp)
    sets = load_response_sets(resolved_resp)
    part_split = _partition_responses_strict(responses, sets, split_mode=split_mode, seed=split_seed)

    cache_src = lopo_cache_path.expanduser()
    if not cache_src.is_file():
        raise FileNotFoundError(f"LOPO embedding cache not found: {cache_src}")
    cache_payload = json.loads(cache_src.read_text(encoding="utf-8"))
    raw_doc_vecs: dict[str, list[float]] = {
        str(k): [float(x) for x in v]
        for k, v in (cache_payload.get("doc_vectors") or {}).items()
    }
    raw_q_raw = cache_payload.get("query_vectors")
    raw_q_vecs: dict[str, list[float]] = (
        {str(k): [float(x) for x in v] for k, v in raw_q_raw.items()}
        if isinstance(raw_q_raw, dict) and raw_q_raw
        else raw_doc_vecs
    )
    full_dim = len(next(iter(raw_doc_vecs.values())))

    train_sids_allowed = part_split["train_specs"] if split_mode != "unseen_participant" else part_split["all_specs"]
    train_parts_allowed = part_split["train_parts"] if split_mode != "unseen_specimen" else None
    spec_items, hard_pool = _mine_train_hard_negatives(
        responses,
        sets,
        raw_doc_vecs,
        train_sids_allowed,
        train_parts_allowed,
        top_k=8,
    )

    # Validation pool depends cleanly on split_mode to avoid zero-target mismatches
    val_rows = [r for r in part_split["val_rows"] if r[2] in raw_q_vecs]
    test_rows = [r for r in part_split["test_rows"] if r[2] in raw_q_vecs]

    dev = _select_device(torch, device)
    AdapterCls = create_contrastive_adapter_class(torch)
    adapter = AdapterCls(full_dim, hidden_dim=min(full_dim, 256), dropout=dropout).to(dev)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=1e-2)

    dims = tuple(sorted({d for d in (128, 256, 512, full_dim) if d <= full_dim}))
    passes_per_epoch = max(6, min(14, round(len(part_split["train_rows"]) / max(1, len(spec_items)))))

    # Pre-materialize unique texts onto tensor device for fast epoch batch assembly
    unique_q_needed = sorted({r[2] for r in responses if r[2] in raw_q_vecs})
    q_tensor_map = {t: torch.tensor(raw_q_vecs[t], dtype=torch.float32, device=dev) for t in unique_q_needed}
    doc_tensor_map = {t: torch.tensor(raw_doc_vecs[t], dtype=torch.float32, device=dev) for t in raw_doc_vecs}

    # Strictly keep val reference docs (train_parts) disjoint from val queries (val_parts) across ALL split modes!
    val_eval_rows = [r for r in val_rows if r[0] in part_split["val_parts"]]
    val_spec_docs: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for pid, sid, txt in responses:
        if txt not in raw_doc_vecs or pid not in part_split["train_parts"]:
            continue
        if split_mode == "unseen_participant" or sid in part_split["val_specs"]:
            val_spec_docs[sid].append((pid, txt))

    val_sets_map: dict[str, list[str]] = defaultdict(list)
    for sid in sorted(val_spec_docs):
        val_sets_map[sets[sid]].append(sid)

    total_est_steps = max(1, epochs * passes_per_epoch * max(1, len(spec_items) // batch_size))
    warmup_steps = max(1, total_est_steps // max(1, epochs))
    global_step = 0

    def _update_lr(step_i: int) -> None:
        if step_i < warmup_steps:
            scale = float(step_i + 1) / float(warmup_steps)
        else:
            prog = min(1.0, float(step_i - warmup_steps) / float(max(1, total_est_steps - warmup_steps)))
            scale = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in optimizer.param_groups:
            pg["lr"] = lr * scale

    F = torch.nn.functional
    best_val_score = -1.0
    best_epoch = 0
    best_state = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}
    history: list[dict[str, float]] = []

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        adapter.train()
        batches = _build_epoch_unique_batches(
            rng,
            spec_items,
            hard_pool,
            batch_size=batch_size,
            passes_per_epoch=passes_per_epoch,
        )
        epoch_loss = 0.0
        for batch in batches:
            _update_lr(global_step)
            q_bt = torch.stack([q_tensor_map[b[0]] for b in batch], dim=0)
            p_bt = torch.stack([doc_tensor_map[b[1]] for b in batch], dim=0)
            n_bt = torch.stack([doc_tensor_map[b[2]] for b in batch], dim=0)
            sids_bt = [b[3] for b in batch]
            optimizer.zero_grad()
            aq = adapter(q_bt)
            ap = adapter(p_bt)
            an = adapter(n_bt)
            loss = matryoshka_infonce_loss(
                torch,
                aq,
                ap,
                an,
                dims=dims,
                temperature=0.05,
                specimen_ids=sids_bt,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
            optimizer.step()
            epoch_loss += float(loss.detach().cpu().item())
            global_step += 1

        # Strict validation check
        adapter.eval()
        with torch.no_grad():
            cent_map: dict[str, Any] = {}
            for sid, items in val_spec_docs.items():
                vt = torch.stack([doc_tensor_map[txt] for _, txt in items], dim=0)
                cent_map[sid] = F.normalize(adapter(vt).mean(dim=0, keepdim=True), p=2, dim=-1)[0]
            val_q_vecs: list[tuple[str, Any, str]] = []
            for pid, sid, txt in val_eval_rows:
                if sid in cent_map and txt in q_tensor_map:
                    qv = adapter(q_tensor_map[txt].unsqueeze(0))[0]
                    val_q_vecs.append((sid, qv, pid))
            val_top5, val_ndcg10 = _quick_val_ndcg10(val_q_vecs, cent_map, sets, val_sets_map, torch)

        history.append(
            {
                "epoch": epoch,
                "loss": round(epoch_loss / max(1, len(batches)), 4),
                "val_top5": val_top5,
                "val_ndcg10": val_ndcg10,
            }
        )
        if val_ndcg10 >= best_val_score:
            best_val_score = val_ndcg10
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}

    train_secs = round(time.perf_counter() - t0, 2)
    adapter.load_state_dict(best_state)
    adapter.eval()

    all_doc_texts = sorted(raw_doc_vecs)
    all_q_texts = sorted(raw_q_vecs)
    with torch.no_grad():
        adapted_doc_vecs: dict[str, list[float]] = {}
        for start in range(0, len(all_doc_texts), 512):
            bt = all_doc_texts[start : start + 512]
            out_v = adapter(torch.stack([doc_tensor_map[t] for t in bt], dim=0)).cpu().tolist()
            for t, vec in zip(bt, out_v):
                adapted_doc_vecs[t] = vec
        if raw_q_vecs is raw_doc_vecs:
            adapted_q_vecs = adapted_doc_vecs
        else:
            adapted_q_vecs = {}
            for start in range(0, len(all_q_texts), 512):
                bt = all_q_texts[start : start + 512]
                out_v = adapter(torch.stack([q_tensor_map[t] for t in bt], dim=0)).cpu().tolist()
                for t, vec in zip(bt, out_v):
                    adapted_q_vecs[t] = vec

    eval_results: dict[str, Any] = {}
    if split_mode == "unseen_participant":
        eval_results["full_set_pool"] = _evaluate_split_subset(
            responses,
            sets,
            test_rows,
            raw_doc_vecs=raw_doc_vecs,
            raw_q_vecs=raw_q_vecs,
            tuned_doc_vecs=adapted_doc_vecs,
            tuned_q_vecs=adapted_q_vecs,
            dims=dims,
            candidate_pool_specs=part_split["all_specs"],
            reference_participants=part_split["all_parts"],
            tuned_prefix="adapted_v2",
            n_bootstrap=n_bootstrap,
        )
    else:
        eval_results["full_set_pool"] = _evaluate_split_subset(
            responses,
            sets,
            test_rows,
            raw_doc_vecs=raw_doc_vecs,
            raw_q_vecs=raw_q_vecs,
            tuned_doc_vecs=adapted_doc_vecs,
            tuned_q_vecs=adapted_q_vecs,
            dims=dims,
            candidate_pool_specs=part_split["all_specs"],
            reference_participants=part_split["all_parts"],
            tuned_prefix="adapted_v2",
            n_bootstrap=n_bootstrap,
        )
        eval_results["unseen_only_pool"] = _evaluate_split_subset(
            responses,
            sets,
            test_rows,
            raw_doc_vecs=raw_doc_vecs,
            raw_q_vecs=raw_q_vecs,
            tuned_doc_vecs=adapted_doc_vecs,
            tuned_q_vecs=adapted_q_vecs,
            dims=dims,
            candidate_pool_specs=part_split["test_specs"],
            reference_participants=part_split["all_parts"],
            tuned_prefix="adapted_v2",
            n_bootstrap=n_bootstrap,
        )

    if save_adapter_path is not None:
        dest_pt = _validate_external_out(save_adapter_path)
        dest_pt.parent.mkdir(parents=True, exist_ok=True)
        tmp_pt = dest_pt.with_suffix(".tmp")
        torch.save(
            {
                "version": "v2",
                "base_model_id": cache_payload.get("model_id", "BAAI/bge-m3"),
                "split_mode": split_mode,
                "seed": seed,
                "dim": full_dim,
                "dims": dims,
                "best_epoch": best_epoch,
                "state_dict": best_state,
            },
            tmp_pt,
        )
        os.chmod(tmp_pt, 0o600)
        os.replace(tmp_pt, dest_pt)

    primary = eval_results["full_set_pool"]
    report: dict[str, Any] = {
        "version": "v2",
        "base_model_id": cache_payload.get("model_id", "BAAI/bge-m3"),
        "split_mode": split_mode,
        "seed": seed,
        "device": dev,
        "wall_clock_seconds": train_secs,
        "dim": full_dim,
        "matryoshka_dims": list(dims),
        "trainable_params": sum(p.numel() for p in adapter.parameters() if p.requires_grad),
        "split_counts": {
            "train_rows": len(part_split["train_rows"]),
            "val_rows": len(val_rows),
            "test_rows": len(test_rows),
            "train_specimens_used": len(spec_items),
        },
        "best_epoch": best_epoch,
        "best_val_ndcg10": best_val_score,
        "history": history,
        "heldout_test": {
            "test_participants": primary["test_participants"],
            "test_specimens": primary["test_specimens"],
            "test_queries": primary["test_queries"],
            "set_macro": primary["set_macro"],
            "significance": primary["significance"],
        },
    }
    if "unseen_only_pool" in eval_results:
        u_pool = eval_results["unseen_only_pool"]
        report["heldout_test_unseen_only_pool"] = {
            "pool_size_total": u_pool["pool_size_total"],
            "test_queries": u_pool["test_queries"],
            "set_macro": u_pool["set_macro"],
            "significance": u_pool["significance"],
        }
    if out_path is not None:
        _save_outside_json(out_path, report)
    return report


def run_multiseed_adapter(
    *,
    responses_path: Path = DEFAULT_RESPONSES,
    lopo_cache_path: Path,
    split_mode: str = "unseen_participant",
    seeds: Sequence[int] = (2025, 2026, 2027, 2028, 2029),
    epochs: int = 18,
    batch_size: int = 64,
    lr: float = 5e-4,
    device: str = "auto",
    n_bootstrap: int = 5000,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Run multi-seed ContrastiveProjectionAdapter v2 evaluation and compute mean±std across seeds."""
    seed_runs: list[dict[str, Any]] = []
    for idx, s in enumerate(seeds):
        run_res = train_and_eval_cached_adapter(
            responses_path=responses_path,
            lopo_cache_path=lopo_cache_path,
            split_mode=split_mode,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            device=device,
            seed=s,
            n_bootstrap=(n_bootstrap if idx == 0 else 0),
        )
        seed_runs.append(run_res)

    def _agg_set_macro(key_path: str) -> dict[str, dict[str, dict[str, float]]]:
        sample_macro = seed_runs[0][key_path]["set_macro"]
        agg: dict[str, dict[str, dict[str, float]]] = {}
        for method, metrics in sample_macro.items():
            agg[method] = {}
            for m_name in metrics:
                vals = [float(r[key_path]["set_macro"][method][m_name]) for r in seed_runs]
                mu = sum(vals) / len(vals)
                sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / max(1, len(vals) - 1)) if len(vals) > 1 else 0.0
                agg[method][m_name] = {"mean": round(mu, 4), "std": round(sd, 4)}
        return agg

    summary: dict[str, Any] = {
        "version": "v2_multiseed",
        "base_model_id": seed_runs[0]["base_model_id"],
        "split_mode": split_mode,
        "seeds": list(seeds),
        "dim": seed_runs[0]["dim"],
        "trainable_params": seed_runs[0]["trainable_params"],
        "split_counts": seed_runs[0]["split_counts"],
        "mean_wall_clock_seconds": round(sum(r["wall_clock_seconds"] for r in seed_runs) / len(seed_runs), 2),
        "set_macro_summary": _agg_set_macro("heldout_test"),
        "seed0_significance": seed_runs[0]["heldout_test"]["significance"],
        "seed0_history": seed_runs[0]["history"],
    }
    if "heldout_test_unseen_only_pool" in seed_runs[0]:
        summary["set_macro_unseen_only_summary"] = _agg_set_macro("heldout_test_unseen_only_pool")
        summary["seed0_unseen_only_significance"] = seed_runs[0]["heldout_test_unseen_only_pool"]["significance"]

    if out_path is not None:
        _save_outside_json(out_path, summary)
    return summary


def _pool_hf_hidden(outputs: Any, mask: Any, pooling: str, torch: Any) -> Any:
    F = torch.nn.functional
    hidden = outputs.last_hidden_state.float()
    if pooling == "cls":
        emb = hidden[:, 0]
    else:
        expanded = mask.unsqueeze(-1).expand(hidden.size()).float()
        emb = (hidden * expanded).sum(dim=1) / expanded.sum(dim=1).clamp(min=1e-9)
    return F.normalize(emb, p=2, dim=-1)


def run_backbone_lora(
    *,
    responses_path: Path = DEFAULT_RESPONSES,
    lopo_cache_path: Path,
    model_id: str,
    split_mode: str = "unseen_participant",
    rank: int = 8,
    alpha: float = 16.0,
    lr: float = 1.5e-4,
    epochs: int = 3,
    passes_per_epoch: int | None = None,
    batch_size: int = 16,
    max_length: int = 64,
    last_n_layers: int = 8,
    device: str = "auto",
    seed: int = 2025,
    split_seed: int = 42,
    local_files_only: bool = True,
    n_bootstrap: int = 5000,
    save_lora_path: Path | None = None,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """End-to-end Transformer Backbone LoRA + Matryoshka InfoNCE fine-tuning & 3-split bootstrap evaluation."""
    torch = _import_torch()
    import transformers  # type: ignore[import-not-found]

    torch.manual_seed(seed)
    rng = Random(seed)
    dev = _select_device(torch, device)

    resolved_resp = responses_path.expanduser()
    responses = load_responses(resolved_resp)
    sets = load_response_sets(resolved_resp)
    part_split = _partition_responses_strict(responses, sets, split_mode=split_mode, seed=split_seed)

    cache_payload = json.loads(validate_external_cache_read(lopo_cache_path).read_text(encoding="utf-8"))
    raw_doc_vecs: dict[str, list[float]] = {
        str(k): [float(x) for x in v]
        for k, v in (cache_payload.get("doc_vectors") or {}).items()
    }
    raw_q_raw = cache_payload.get("query_vectors")
    raw_q_vecs = (
        {str(k): [float(x) for x in v] for k, v in raw_q_raw.items()}
        if isinstance(raw_q_raw, dict) and raw_q_raw
        else raw_doc_vecs
    )

    is_gemma = "embeddinggemma" in model_id.casefold()
    pooling = "mean" if is_gemma else ("cls" if "bge" in model_id.casefold() else "mean")
    dtype = torch.bfloat16 if dev in ("mps", "cuda") else torch.float32

    if is_gemma:
        cfg = transformers.AutoConfig.from_pretrained(
            model_id, vision_config=None, audio_config=None, local_files_only=local_files_only
        )
        proc = transformers.AutoProcessor.from_pretrained(model_id, local_files_only=local_files_only)
        tok = proc.tokenizer
        target_substrings = ("q_proj", "k_proj", "v_proj", "o_proj", "embedding_projection")
    else:
        cfg = transformers.AutoConfig.from_pretrained(model_id, local_files_only=local_files_only)
        tok = transformers.AutoTokenizer.from_pretrained(model_id, local_files_only=local_files_only)
        target_substrings = ("query", "key", "value")

    try:
        model = transformers.AutoModel.from_pretrained(
            model_id, config=cfg, dtype=dtype, local_files_only=local_files_only
        )
    except TypeError:
        model = transformers.AutoModel.from_pretrained(
            model_id, config=cfg, torch_dtype=dtype, local_files_only=local_files_only
        )
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    model.to(dev)
    n_layers = int(
        getattr(cfg, "num_hidden_layers", None)
        or getattr(getattr(cfg, "text_config", None), "num_hidden_layers", 24)
    )
    min_layer_map: dict[str, int] | None = None
    if last_n_layers > 0:
        min_idx = max(0, n_layers - int(last_n_layers))
        min_layer_map = {
            "encoder.layer.": min_idx,
            "language_model.layers.": min_idx,
        }
    replaced = inject_lora_layers(
        model,
        torch,
        target_substrings=target_substrings,
        min_layer_by_prefix=min_layer_map,
        rank=rank,
        alpha=alpha,
        dropout=0.05,
    )
    trainable = [p for p in model.parameters() if p.requires_grad]
    frozen_cnt = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    trainable_cnt = sum(p.numel() for p in trainable)

    def _fmt_q(txts: Sequence[str]) -> list[str]:
        return [f"task: search result | query: {t}" for t in txts] if is_gemma else list(txts)

    def _fmt_d(txts: Sequence[str]) -> list[str]:
        return [f"title: none | text: {t}" for t in txts] if is_gemma else list(txts)

    def _encode_batch_grad(formatted: Sequence[str]) -> Any:
        inp = tok(
            list(formatted),
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(dev)
        out = model(**inp)
        return _pool_hf_hidden(out, inp["attention_mask"], pooling, torch)

    def _encode_list_eval(texts: Sequence[str], *, is_query: bool) -> dict[str, list[float]]:
        if not texts:
            return {}
        model.eval()
        formatted = _fmt_q(texts) if is_query else _fmt_d(texts)
        order = sorted(range(len(texts)), key=lambda i: len(formatted[i]))
        out_map: dict[str, list[float]] = {}
        with torch.no_grad():
            for start in range(0, len(order), 64):
                idxs = order[start : start + 64]
                batch_fmt = [formatted[i] for i in idxs]
                emb = _encode_batch_grad(batch_fmt).cpu().tolist()
                for orig_i, vec in zip(idxs, emb):
                    out_map[texts[orig_i]] = vec
        return out_map

    train_sids_allowed = part_split["train_specs"] if split_mode != "unseen_participant" else part_split["all_specs"]
    train_parts_allowed = part_split["train_parts"] if split_mode != "unseen_specimen" else None
    spec_items, hard_pool = _mine_train_hard_negatives(
        responses, sets, raw_doc_vecs, train_sids_allowed, train_parts_allowed, top_k=8
    )

    val_rows = [r for r in part_split["val_rows"] if r[2] in raw_doc_vecs]
    val_eval_rows = [r for r in val_rows if r[0] in part_split["val_parts"]]
    test_rows = [r for r in part_split["test_rows"] if r[2] in raw_doc_vecs]

    val_spec_docs: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for pid, sid, txt in responses:
        if txt not in raw_doc_vecs or pid not in part_split["train_parts"]:
            continue
        if split_mode == "unseen_participant" or sid in part_split["val_specs"]:
            val_spec_docs[sid].append((pid, txt))
    val_doc_unique = sorted({txt for rows in val_spec_docs.values() for _, txt in rows})
    val_q_unique = sorted({r[2] for r in val_eval_rows})
    val_sets_map: dict[str, list[str]] = defaultdict(list)
    for sid in sorted(val_spec_docs):
        val_sets_map[sets[sid]].append(sid)

    full_dim = len(next(iter(raw_doc_vecs.values())))
    dims = tuple(sorted({d for d in (128, 256, 512, full_dim) if d <= full_dim}))
    eff_passes = max(1, int(passes_per_epoch)) if passes_per_epoch is not None else 3

    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-2)
    total_est_steps = max(1, epochs * eff_passes * max(1, len(spec_items) // batch_size))
    warmup_steps = max(1, total_est_steps // 10)
    global_step = 0

    best_val_ndcg = -1.0
    best_epoch = 0
    best_lora = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}
    history: list[dict[str, float]] = []

    F = torch.nn.functional
    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        batches = _build_epoch_unique_batches(
            rng, spec_items, hard_pool, batch_size=batch_size, passes_per_epoch=eff_passes
        )
        epoch_loss = 0.0
        for step_idx, batch in enumerate(batches):
            if global_step < warmup_steps:
                scale = float(global_step + 1) / float(warmup_steps)
            else:
                prog = min(1.0, float(global_step - warmup_steps) / float(max(1, total_est_steps - warmup_steps)))
                scale = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in optimizer.param_groups:
                pg["lr"] = lr * scale

            combined_texts = _fmt_q([b[0] for b in batch]) + _fmt_d([b[1] for b in batch]) + _fmt_d([b[2] for b in batch])
            embs = _encode_batch_grad(combined_texts)
            nb = len(batch)
            aq, ap, an = embs[:nb], embs[nb : 2 * nb], embs[2 * nb :]
            optimizer.zero_grad()
            loss = matryoshka_infonce_loss(
                torch, aq, ap, an, dims=dims, temperature=0.05, specimen_ids=[b[3] for b in batch]
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            epoch_loss += float(loss.detach().cpu().item())
            del embs, aq, ap, an, loss
            if dev == "mps" and (step_idx + 1) % 8 == 0 and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()
            global_step += 1

        val_d_map = _encode_list_eval(val_doc_unique, is_query=False)
        val_q_map = _encode_list_eval(val_q_unique, is_query=is_gemma)
        cent_map: dict[str, Any] = {}
        for sid, items in val_spec_docs.items():
            vt = torch.tensor([val_d_map[txt] for _, txt in items], dtype=torch.float32)
            cent_map[sid] = F.normalize(vt.mean(dim=0, keepdim=True), p=2, dim=-1)[0]
        val_q_vecs = [
            (sid, torch.tensor(val_q_map[txt], dtype=torch.float32), pid)
            for pid, sid, txt in val_eval_rows
            if sid in cent_map and txt in val_q_map
        ]
        val_top5, val_ndcg10 = _quick_val_ndcg10(val_q_vecs, cent_map, sets, val_sets_map, torch)
        mean_ep_loss = round(epoch_loss / max(1, len(batches)), 4)
        history.append(
            {
                "epoch": epoch,
                "loss": mean_ep_loss,
                "val_top5": val_top5,
                "val_ndcg10": val_ndcg10,
            }
        )
        print(
            f"[lora-backbone] epoch {epoch}/{epochs} loss={mean_ep_loss:.4f} "
            f"val_top5={val_top5:.4f} val_ndcg10={val_ndcg10:.4f} elapsed={time.perf_counter() - t0:.1f}s",
            file=sys.stderr,
            flush=True,
        )
        if dev == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()
        if val_ndcg10 >= best_val_ndcg:
            best_val_ndcg = val_ndcg10
            best_epoch = epoch
            best_lora = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}

    train_secs = round(time.perf_counter() - t0, 2)
    # Restore best LoRA checkpoint into live model before full-corpus test encoding
    cur_sd = model.state_dict()
    for k, v in best_lora.items():
        cur_sd[k].copy_(v.to(dev))

    unique_all_texts = sorted(raw_doc_vecs)
    lora_doc_vecs = _encode_list_eval(unique_all_texts, is_query=False)
    lora_q_vecs = _encode_list_eval(unique_all_texts, is_query=True) if is_gemma else lora_doc_vecs

    eval_pool_primary = _evaluate_split_subset(
        responses,
        sets,
        test_rows,
        raw_doc_vecs=raw_doc_vecs,
        raw_q_vecs=raw_q_vecs,
        tuned_doc_vecs=lora_doc_vecs,
        tuned_q_vecs=lora_q_vecs,
        dims=dims,
        candidate_pool_specs=part_split["all_specs"],
        reference_participants=part_split["all_parts"],
        tuned_prefix="lora",
        n_bootstrap=n_bootstrap,
    )

    if save_lora_path is not None:
        dest_pt = _validate_external_out(save_lora_path)
        dest_pt.parent.mkdir(parents=True, exist_ok=True)
        tmp_pt = dest_pt.with_suffix(".tmp")
        torch.save(
            {
                "model_id": model_id,
                "split_mode": split_mode,
                "rank": rank,
                "alpha": alpha,
                "best_epoch": best_epoch,
                "state_dict": best_lora,
            },
            tmp_pt,
        )
        os.chmod(tmp_pt, 0o600)
        os.replace(tmp_pt, dest_pt)

    report: dict[str, Any] = {
        "mode": "backbone_lora",
        "model_id": model_id,
        "split_mode": split_mode,
        "device": dev,
        "rank": rank,
        "alpha": alpha,
        "last_n_layers": int(last_n_layers),
        "passes_per_epoch": eff_passes,
        "wall_clock_seconds": train_secs,
        "lora_modules_injected": replaced,
        "trainable_params": trainable_cnt,
        "frozen_params": frozen_cnt,
        "trainable_pct": round(100.0 * trainable_cnt / max(1, trainable_cnt + frozen_cnt), 4),
        "best_epoch": best_epoch,
        "best_val_ndcg10": best_val_ndcg,
        "history": history,
        "heldout_test": {
            "test_participants": eval_pool_primary["test_participants"],
            "test_specimens": eval_pool_primary["test_specimens"],
            "test_queries": eval_pool_primary["test_queries"],
            "set_macro": eval_pool_primary["set_macro"],
            "significance": eval_pool_primary["significance"],
        },
    }
    if split_mode != "unseen_participant":
        u_pool = _evaluate_split_subset(
            responses,
            sets,
            test_rows,
            raw_doc_vecs=raw_doc_vecs,
            raw_q_vecs=raw_q_vecs,
            tuned_doc_vecs=lora_doc_vecs,
            tuned_q_vecs=lora_q_vecs,
            dims=dims,
            candidate_pool_specs=part_split["test_specs"],
            reference_participants=part_split["all_parts"],
            tuned_prefix="lora",
            n_bootstrap=n_bootstrap,
        )
        report["heldout_test_unseen_only_pool"] = {
            "pool_size_total": u_pool["pool_size_total"],
            "test_queries": u_pool["test_queries"],
            "set_macro": u_pool["set_macro"],
            "significance": u_pool["significance"],
        }

    if out_path is not None:
        _save_outside_json(out_path, report)
    return report


def validate_external_cache_read(path: Path) -> Path:
    expanded = path.expanduser()
    if not expanded.is_file():
        raise FileNotFoundError(f"Cache file not found: {expanded}")
    return expanded


def _eval_cross_modal_clusters(
    cluster_ids: Sequence[str],
    q_vecs: Mapping[str, list[float]],
    img_vecs: Mapping[str, list[float]],
    *,
    dims: Sequence[int] = (128, 256, 512, 768),
) -> tuple[dict[str, dict[str, float]], list[float], list[float]]:
    n = len(cluster_ids)
    by_dim: dict[str, dict[str, float]] = {}
    full_rr: list[float] = []
    full_r5: list[float] = []
    max_d = max(dims)
    for d in dims:
        qn = {cid: _l2_py(q_vecs[cid][:d]) for cid in cluster_ids}
        imn = {cid: _l2_py(img_vecs[cid][:d]) for cid in cluster_ids}
        ranks: list[int] = []
        for cid in cluster_ids:
            qv = qn[cid]
            ranked = sorted(
                ((o, sum(a * b for a, b in zip(qv, imn[o]))) for o in cluster_ids),
                key=lambda item: (-item[1], item[0]),
            )
            pos = next(idx for idx, (o, _) in enumerate(ranked, 1) if o == cid)
            ranks.append(pos)
            if d == max_d:
                full_rr.append(1.0 / pos)
                full_r5.append(1.0 if pos <= 5 else 0.0)
        by_dim[str(d)] = {
            "recall1": round(sum(r <= 1 for r in ranks) / n, 4),
            "recall5": round(sum(r <= 5 for r in ranks) / n, 4),
            "recall10": round(sum(r <= 10 for r in ranks) / n, 4),
            "mrr": round(sum(1.0 / r for r in ranks) / n, 4),
            "median_rank": float(median(ranks)),
        }
    return by_dim, full_rr, full_r5


def run_embeddinggemma2_lora(
    *,
    catalog_dir: Path = DEFAULT_CATALOG,
    workbook_path: Path | None = None,
    model_id: str = "google/embeddinggemma-2",
    rank: int = 8,
    alpha: float = 16.0,
    lr: float = 1e-4,
    epochs: int = 3,
    batch_size: int = 4,
    last_n_text_layers: int = 4,
    last_n_vision_layers: int = 2,
    device: str = "auto",
    local_files_only: bool = True,
    dry_run: bool = False,
    out_dir: Path | None = None,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Cluster-safe (182 clusters 110/36/36) Multimodal Cross-Modal LoRA + MRL trainer for EmbeddingGemma 2."""
    torch = _import_torch()
    resolved_cat = catalog_dir.expanduser()
    resolved_wb = workbook_path.expanduser() if workbook_path else discover_default_workbook(resolved_cat)
    cards = load_evidence_cards(resolved_cat, workbook_path=resolved_wb)
    splits = build_catalog_splits(resolved_cat, workbook_path=resolved_wb)
    spec_map: Mapping[str, str] = splits["specimen_splits"]  # type: ignore[assignment]

    cluster_reps: dict[str, tuple[str, str]] = {}
    for sid in sorted(cards):
        cid = cards[sid].physical_cluster_id or sid
        if cid not in cluster_reps:
            cluster_reps[cid] = (sid, spec_map.get(sid, "train"))

    train_cids = sorted(cid for cid, (_, sp) in cluster_reps.items() if sp == "train")
    val_cids = sorted(cid for cid, (_, sp) in cluster_reps.items() if sp == "val")
    test_cids = sorted(cid for cid, (_, sp) in cluster_reps.items() if sp == "test")
    if (set(train_cids) & set(val_cids)) or (set(train_cids) & set(test_cids)) or (set(val_cids) & set(test_cids)):
        raise RuntimeError("Cluster leakage detected in catalog split.")

    if dry_run:
        nn = torch.nn
        train_cards = {cluster_reps[cid][0]: cards[cluster_reps[cid][0]] for cid in train_cids}
        diag_pairs = select_diagnostic_pairs(train_cards, sorted(train_cards), max_pairs=64, pool_limit=len(train_cards))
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
            "train_clusters": len(train_cids),
            "val_clusters": len(val_cids),
            "test_clusters": len(test_cids),
            "triplets_constructed": len(train_cids) + len(diag_pairs) * 0,
            "lora_modules_injected": replaced,
            "trainable_params": sum(x.numel() for x in trainable),
            "frozen_params": sum(x.numel() for x in frozen),
            "loss": round(float(loss2.item()), 4),
            "grad_verified": grad_ok,
        }

    if resolved_wb is None:
        raise ValueError("Real EmbeddingGemma 2 cross-modal LoRA requires a verified workbook (.xlsx) for photos.")
    import transformers  # type: ignore[import-not-found]
    from PIL import Image  # type: ignore[import-not-found]

    dev = _select_device(torch, device)
    dtype = torch.bfloat16 if dev in ("mps", "cuda") else torch.float32
    cfg = transformers.AutoConfig.from_pretrained(
        model_id, audio_config=None, local_files_only=local_files_only
    )
    proc = transformers.AutoProcessor.from_pretrained(model_id, local_files_only=local_files_only)
    try:
        model = transformers.AutoModel.from_pretrained(
            model_id, config=cfg, dtype=dtype, local_files_only=local_files_only
        )
    except TypeError:
        model = transformers.AutoModel.from_pretrained(
            model_id, config=cfg, torch_dtype=dtype, local_files_only=local_files_only
        )
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    model.to(dev)
    img_tok = getattr(proc, "image_token", "<|image|>")

    # Preload unique cluster images and queries into RAM once
    cluster_data: dict[str, tuple[str, Any, str]] = {}
    for cid, (rep_sid, _) in cluster_reps.items():
        card = cards[rep_sid]
        if card.image_ref is None:
            continue
        raw_bytes = read_image_bytes(resolved_wb, card.image_ref.target)
        pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        cluster_data[cid] = (rep_sid, pil_img, card.affective_text)

    train_cids = [c for c in train_cids if c in cluster_data]
    val_cids = [c for c in val_cids if c in cluster_data]
    test_cids = [c for c in test_cids if c in cluster_data]

    def _encode_clusters(cids: Sequence[str]) -> tuple[dict[str, list[float]], dict[str, list[float]]]:
        model.eval()
        F = torch.nn.functional
        q_out_map: dict[str, list[float]] = {}
        i_out_map: dict[str, list[float]] = {}
        with torch.no_grad():
            for start in range(0, len(cids), 4):
                ch = cids[start : start + 4]
                q_inp = proc(
                    text=[f"task: search result | query: {cluster_data[c][2]}" for c in ch],
                    padding=True,
                    truncation=True,
                    max_length=128,
                    return_tensors="pt",
                ).to(dev)
                qh = model(**q_inp).last_hidden_state.float()
                qm = q_inp["attention_mask"].unsqueeze(-1).expand(qh.size()).float()
                qe = F.normalize((qh * qm).sum(dim=1) / qm.sum(dim=1).clamp(min=1e-9), p=2, dim=-1).cpu().tolist()
                for c, vec in zip(ch, qe):
                    q_out_map[c] = vec
                del q_inp, qh, qm, qe

                i_inp = proc(
                    text=[img_tok for _ in ch],
                    images=[[cluster_data[c][1]] for c in ch],
                    padding=True,
                    return_tensors="pt",
                ).to(dev)
                ih = model(**i_inp).last_hidden_state.float()
                im = i_inp["attention_mask"].unsqueeze(-1).expand(ih.size()).float()
                ie = F.normalize((ih * im).sum(dim=1) / im.sum(dim=1).clamp(min=1e-9), p=2, dim=-1).cpu().tolist()
                for c, vec in zip(ch, ie):
                    i_out_map[c] = vec
                del i_inp, ih, im, ie
                if dev == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                    torch.mps.empty_cache()
        return q_out_map, i_out_map

    # 1) Measure zero-shot BEFORE LoRA on val & unseen 36 test clusters
    base_val_q, base_val_i = _encode_clusters(val_cids)
    base_val_metrics, _, _ = _eval_cross_modal_clusters(val_cids, base_val_q, base_val_i)
    base_test_q, base_test_i = _encode_clusters(test_cids)
    base_test_metrics, base_test_rr, base_test_r5 = _eval_cross_modal_clusters(test_cids, base_test_q, base_test_i)

    # Precompute train-only hard negatives using baseline frozen similarity inside train_cids
    base_tr_q, base_tr_i = _encode_clusters(train_cids)
    tr_hard_negs: dict[str, list[str]] = {}
    for c in train_cids:
        qv = base_tr_q[c]
        scored = sorted(
            ((o, sum(a * b for a, b in zip(qv, base_tr_i[o]))) for o in train_cids if o != c),
            key=lambda item: (-item[1], item[0]),
        )
        tr_hard_negs[c] = [o for o, _ in scored[:4]]
    base_tr_i_t = {c: torch.tensor(base_tr_i[c], dtype=torch.float32, device=dev) for c in train_cids}
    print(
        f"[lora-eg2-xmodal] baseline encoded: val_r5={base_val_metrics['768']['recall5']:.4f} "
        f"val_mrr={base_val_metrics['768']['mrr']:.4f} test_mrr={base_test_metrics['768']['mrr']:.4f}",
        file=sys.stderr,
        flush=True,
    )

    # 2) Inject LoRA across upper text+vision projections + cross-modal embedding_projection layers
    n_text_layers = int(getattr(getattr(cfg, "text_config", None), "num_hidden_layers", 24))
    n_vision_layers = int(getattr(getattr(cfg, "vision_config", None), "num_hidden_layers", 16))
    xmodal_min_layers: dict[str, int] = {}
    if last_n_text_layers > 0:
        xmodal_min_layers["language_model.layers."] = max(0, n_text_layers - int(last_n_text_layers))
    if last_n_vision_layers > 0:
        xmodal_min_layers["vision_tower.encoder.layers."] = max(0, n_vision_layers - int(last_n_vision_layers))
    replaced = inject_lora_layers(
        model,
        torch,
        target_substrings=("q_proj", "k_proj", "v_proj", "o_proj", "embedding_projection"),
        min_layer_by_prefix=xmodal_min_layers or None,
        rank=rank,
        alpha=alpha,
        dropout=0.05,
    )
    trainable = [p for p in model.parameters() if p.requires_grad]
    frozen_cnt = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    trainable_cnt = sum(p.numel() for p in trainable)
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-2)

    rng = Random(2025)
    total_steps = max(1, epochs * max(1, len(train_cids) // batch_size))
    warmup = max(1, total_steps // 10)
    step_i = 0
    F = torch.nn.functional

    best_val_mrr = float(base_val_metrics["768"]["mrr"])
    best_epoch = 0
    best_lora = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}
    history: list[dict[str, float]] = [
        {"epoch": 0, "loss": 0.0, "val_recall5": base_val_metrics["768"]["recall5"], "val_mrr": base_val_metrics["768"]["mrr"]}
    ]

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        order = list(train_cids)
        rng.shuffle(order)
        ep_loss = 0.0
        n_batches = 0
        for start in range(0, len(order), batch_size):
            ch = order[start : start + batch_size]
            if len(ch) < 2:
                continue
            if step_i < warmup:
                sc = float(step_i + 1) / float(warmup)
            else:
                prog = min(1.0, float(step_i - warmup) / float(max(1, total_steps - warmup)))
                sc = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in optimizer.param_groups:
                pg["lr"] = lr * sc

            q_inp = proc(
                text=[f"task: search result | query: {cluster_data[c][2]}" for c in ch],
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt",
            ).to(dev)
            p_inp = proc(
                text=[img_tok for _ in ch],
                images=[[cluster_data[c][1]] for c in ch],
                padding=True,
                return_tensors="pt",
            ).to(dev)
            an = torch.stack([base_tr_i_t[rng.choice(tr_hard_negs[c])] for c in ch], dim=0)

            qh = model(**q_inp).last_hidden_state.float()
            qm = q_inp["attention_mask"].unsqueeze(-1).expand(qh.size()).float()
            aq = F.normalize((qh * qm).sum(dim=1) / qm.sum(dim=1).clamp(min=1e-9), p=2, dim=-1)

            ph = model(**p_inp).last_hidden_state.float()
            pm = p_inp["attention_mask"].unsqueeze(-1).expand(ph.size()).float()
            ap = F.normalize((ph * pm).sum(dim=1) / pm.sum(dim=1).clamp(min=1e-9), p=2, dim=-1)

            optimizer.zero_grad()
            loss = matryoshka_infonce_loss(
                torch, aq, ap, an, dims=(128, 256, 512, 768), temperature=0.05, specimen_ids=ch
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            ep_loss += float(loss.detach().cpu().item())
            del q_inp, p_inp, qh, ph, qm, pm, aq, ap, an, loss
            if dev == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()
            n_batches += 1
            step_i += 1

        vq, vi = _encode_clusters(val_cids)
        vm, _, _ = _eval_cross_modal_clusters(val_cids, vq, vi)
        mean_ep_loss = round(ep_loss / max(1, n_batches), 4)
        history.append(
            {
                "epoch": epoch,
                "loss": mean_ep_loss,
                "val_recall5": vm["768"]["recall5"],
                "val_mrr": vm["768"]["mrr"],
            }
        )
        print(
            f"[lora-eg2-xmodal] epoch {epoch}/{epochs} loss={mean_ep_loss:.4f} "
            f"val_r5={vm['768']['recall5']:.4f} val_mrr={vm['768']['mrr']:.4f} "
            f"elapsed={time.perf_counter() - t0:.1f}s",
            file=sys.stderr,
            flush=True,
        )
        if dev == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()
        if vm["768"]["mrr"] >= best_val_mrr:
            best_val_mrr = float(vm["768"]["mrr"])
            best_epoch = epoch
            best_lora = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}

    train_secs = round(time.perf_counter() - t0, 2)
    cur_sd = model.state_dict()
    for k, v in best_lora.items():
        cur_sd[k].copy_(v.to(dev))

    lora_test_q, lora_test_i = _encode_clusters(test_cids)
    lora_test_metrics, lora_test_rr, lora_test_r5 = _eval_cross_modal_clusters(test_cids, lora_test_q, lora_test_i)

    if out_dir is not None:
        dest_dir = _validate_external_out(out_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        adapter_file = dest_dir / "eg2-cmf-crossmodal-lora.pt"
        tmp_f = adapter_file.with_suffix(".tmp")
        torch.save(
            {
                "model_id": model_id,
                "rank": rank,
                "alpha": alpha,
                "best_epoch": best_epoch,
                "state_dict": best_lora,
            },
            tmp_f,
        )
        os.chmod(tmp_f, 0o600)
        os.replace(tmp_f, adapter_file)

    report = {
        "mode": "crossmodal_unseen_cluster_lora",
        "model_id": model_id,
        "device": dev,
        "last_n_text_layers": int(last_n_text_layers),
        "last_n_vision_layers": int(last_n_vision_layers),
        "wall_clock_seconds": train_secs,
        "train_clusters": len(train_cids),
        "val_clusters": len(val_cids),
        "test_clusters": len(test_cids),
        "lora_modules_injected": replaced,
        "trainable_params": trainable_cnt,
        "frozen_params": frozen_cnt,
        "trainable_pct": round(100.0 * trainable_cnt / max(1, trainable_cnt + frozen_cnt), 4),
        "best_epoch": best_epoch,
        "best_val_mrr": best_val_mrr,
        "history": history,
        "unseen_test_cross_modal": {
            "clusters": len(test_cids),
            "before_zero_shot": base_test_metrics,
            "after_lora": lora_test_metrics,
            "bootstrap_768d_mrr": paired_bootstrap_significance(base_test_rr, lora_test_rr, n_resamples=5000),
            "bootstrap_768d_r5": paired_bootstrap_significance(base_test_r5, lora_test_r5, n_resamples=5000),
        },
    }
    if out_path is not None:
        _save_outside_json(out_path, report)
    return report


_SENT_SPLIT_V2_RE = re.compile(r"(?<!\d)[.?!\n]+|(?<=\D)\.(?=\s|$)")
_FACET_SENT_RE = re.compile(
    r"(색|톤|컬러|질감|촉감|무광|유광|광택|매트|패턴|입자|결|금속|메탈|플라스틱|우드|가죽|패브릭|세라믹|유리|가전|뷰티|손잡이|케이스|용기)"
)


def build_multi_view_queries(card: EvidenceCard) -> list[tuple[str, str]]:
    """Build deterministic length/aspect query views from a single specimen (strictly post-split)."""
    raw = str(card.affective_text or "").strip()
    if not raw:
        return []
    views: list[tuple[str, str]] = [("full", raw)]
    sents = [s.strip() for s in _SENT_SPLIT_V2_RE.split(raw) if len(s.strip()) >= 8]
    if sents:
        views.append(("first_sentence", sents[0]))
        if len(sents) >= 2 and sents[-1] != sents[0]:
            views.append(("tail_sentence", sents[-1]))
        focused = ". ".join(s for s in sents if _FACET_SENT_RE.search(s))
        if focused and focused not in (raw, sents[0], sents[-1]):
            views.append(("facet_focused", focused))
    return views


def soft_multi_positive_matryoshka_loss(
    torch: Any,
    q: Any,
    pos_d: Any,
    hard_neg_d: Any | None = None,
    soft_sim_matrix: Any | None = None,
    *,
    dims: Sequence[int] = (128, 256, 512, 768),
    temperature: float = 0.05,
    soft_alpha: float = 0.22,
    specimen_ids: Sequence[str] | None = None,
) -> Any:
    """Symmetric Matryoshka soft multi-positive contrastive loss preserving compatible CMF alternatives."""
    F = torch.nn.functional
    full_dim = int(q.shape[-1])
    active_dims = sorted({min(int(d), full_dim) for d in dims if int(d) > 0} | {full_dim})
    bsz = int(q.shape[0])

    eye = torch.eye(bsz, device=q.device, dtype=torch.float32)
    if specimen_ids is not None and len(specimen_ids) == bsz:
        same = torch.tensor(
            [[1.0 if specimen_ids[i] == specimen_ids[j] else 0.0 for j in range(bsz)] for i in range(bsz)],
            device=q.device,
            dtype=torch.float32,
        )
        diag_mass = same / same.sum(dim=-1, keepdim=True).clamp(min=1e-9)
    else:
        same = eye
        diag_mass = eye

    if soft_sim_matrix is not None and soft_alpha > 0.0:
        off_sim = soft_sim_matrix.float().to(q.device) * (1.0 - same)
        off_sim = off_sim.clamp(min=0.0)
        row_sum = off_sim.sum(dim=-1, keepdim=True)
        has_nb = (row_sum > 1e-6).float()
        soft_nb = torch.where(has_nb > 0.0, off_sim / row_sum.clamp(min=1e-9), torch.zeros_like(off_sim))
        target_qp = diag_mass * (1.0 - soft_alpha * has_nb) + soft_nb * (soft_alpha * has_nb)
    else:
        target_qp = diag_mass

    extra_cols = 0
    if hard_neg_d is not None and hard_neg_d.numel() > 0:
        extra_cols = 1 if hard_neg_d.dim() == 2 else int(hard_neg_d.shape[1])

    total_loss = q.new_zeros((), dtype=torch.float32)
    for d in active_dims:
        qd = F.normalize(q[:, :d].float(), p=2, dim=-1)
        pd = F.normalize(pos_d[:, :d].float(), p=2, dim=-1)
        logits_qp = (qd @ pd.T) / temperature
        logits_pq = (pd @ qd.T) / temperature

        if extra_cols > 0 and hard_neg_d is not None:
            if hard_neg_d.dim() == 2:
                nd = F.normalize(hard_neg_d[:, :d].float(), p=2, dim=-1)
                hard_logits = (qd * nd).sum(dim=-1, keepdim=True) / temperature
            else:
                nd = F.normalize(hard_neg_d[:, :, :d].float(), p=2, dim=-1)
                hard_logits = (qd.unsqueeze(1) * nd).sum(dim=-1) / temperature
            aug_qp = torch.cat([logits_qp, hard_logits], dim=1)
            pad = torch.zeros((bsz, extra_cols), device=q.device, dtype=torch.float32)
            tgt_aug = torch.cat([target_qp, pad], dim=1)
        else:
            aug_qp = logits_qp
            tgt_aug = target_qp

        loss_qp = -(tgt_aug * F.log_softmax(aug_qp, dim=-1)).sum(dim=-1).mean()
        loss_pq = -(target_qp * F.log_softmax(logits_pq, dim=-1)).sum(dim=-1).mean()
        total_loss = total_loss + 0.5 * (loss_qp + loss_pq)

    return total_loss / float(len(active_dims))


def evaluate_cross_modal_comprehensive(
    query_cids: Sequence[str],
    pool_cids: Sequence[str],
    q_vecs: Mapping[str, Sequence[float]],
    img_vecs: Mapping[str, Sequence[float]],
    *,
    cards: Mapping[str, EvidenceCard] | None = None,
    rep_sid_by_cid: Mapping[str, str] | None = None,
    profiles_by_cid: Mapping[str, SpecimenPropertyProfile] | None = None,
    dim: int = 768,
) -> dict[str, Any]:
    """Evaluate Exact Retrieval (R@1/5/10, MRR) + Semantic Recommendation Quality (nDCG@5, P@5, Compat, Diversity)."""
    qn = {c: _l2_py(q_vecs[c][:dim]) for c in query_cids}
    imn = {c: _l2_py(img_vecs[c][:dim]) for c in pool_cids}

    ranks: list[int] = []
    rr: list[float] = []
    r5: list[float] = []
    ndcg5_list: list[float] = []
    p5_list: list[float] = []
    sat5_list: list[float] = []
    div5_list: list[float] = []

    use_rec = bool(cards and rep_sid_by_cid and profiles_by_cid)
    parsed_queries = (
        {c: parse_property_query(cards[rep_sid_by_cid[c]].affective_text) for c in query_cids}  # type: ignore[index]
        if use_rec
        else {}
    )

    for q_cid in query_cids:
        qv = qn[q_cid]
        ranked = sorted(
            ((o_cid, sum(a * b for a, b in zip(qv, imn[o_cid]))) for o_cid in pool_cids),
            key=lambda item: (-item[1], item[0]),
        )
        pos = next(idx for idx, (o_cid, _) in enumerate(ranked, 1) if o_cid == q_cid)
        ranks.append(pos)
        rr.append(1.0 / pos)
        r5.append(1.0 if pos <= 5 else 0.0)

        if use_rec and profiles_by_cid is not None:
            q_prof = profiles_by_cid[q_cid]
            all_rels: list[int] = []
            top5_cids = [o for o, _ in ranked[:5]]
            for o_cid in pool_cids:
                if o_cid == q_cid:
                    rel = 3
                else:
                    sim = compute_property_similarity(q_prof, profiles_by_cid[o_cid])
                    rel = 2 if sim >= 0.70 else (1 if sim >= 0.45 else 0)
                all_rels.append(rel)
            rel_by_cid = dict(zip(pool_cids, all_rels))
            top5_rels = [rel_by_cid[o] for o in top5_cids]

            dcg5 = sum(((2 ** r - 1) / math.log2(i + 1)) for i, r in enumerate(top5_rels, 1))
            ideal_top5 = sorted(all_rels, reverse=True)[:5]
            idcg5 = sum(((2 ** r - 1) / math.log2(i + 1)) for i, r in enumerate(ideal_top5, 1))
            ndcg5_list.append(dcg5 / idcg5 if idcg5 > 0.0 else 0.0)
            p5_list.append(sum(1 for r in top5_rels if r >= 1) / max(1, len(top5_cids)))

            q_spec = parsed_queries[q_cid]
            sat_hits = sum(
                1
                for o in top5_cids
                if score_property_compatibility(q_spec, profiles_by_cid[o])["status"] != "violated"
            )
            sat5_list.append(sat_hits / max(1, len(top5_cids)))

            pair_divs: list[float] = []
            for i in range(len(top5_cids)):
                for j in range(i + 1, len(top5_cids)):
                    pair_divs.append(1.0 - compute_property_similarity(profiles_by_cid[top5_cids[i]], profiles_by_cid[top5_cids[j]]))
            div5_list.append(sum(pair_divs) / len(pair_divs) if pair_divs else 0.0)

    n = max(1, len(query_cids))
    metrics: dict[str, Any] = {
        "queries": len(query_cids),
        "pool_size": len(pool_cids),
        "dim": dim,
        "recall1": round(sum(r <= 1 for r in ranks) / n, 4),
        "recall5": round(sum(r <= 5 for r in ranks) / n, 4),
        "recall10": round(sum(r <= 10 for r in ranks) / n, 4),
        "mrr": round(sum(rr) / n, 4),
        "median_rank": float(median(ranks)) if ranks else 0.0,
        "per_query_rr": rr,
        "per_query_r5": r5,
    }
    if use_rec:
        metrics["compat_ndcg5"] = round(sum(ndcg5_list) / n, 4)
        metrics["compat_p5"] = round(sum(p5_list) / n, 4)
        metrics["constraint_sat5"] = round(sum(sat5_list) / n, 4)
        metrics["diversity5"] = round(sum(div5_list) / n, 4)
        metrics["per_query_compat_ndcg5"] = ndcg5_list
    return metrics


def run_embeddinggemma2_lora_v2(
    *,
    catalog_dir: Path = DEFAULT_CATALOG,
    workbook_path: Path | None = None,
    model_id: str = "google/embeddinggemma-2",
    train_cids: Sequence[str] | None = None,
    val_cids: Sequence[str] | None = None,
    test_cids: Sequence[str] | None = None,
    train_mode: str = "joint",
    loss_type: str = "soft_multi_positive",
    multi_length_train: bool = True,
    image_view: str = "global",
    cached_image_vecs_by_view: Mapping[str, Mapping[str, Sequence[float]]] | None = None,
    cached_text_vecs_by_cid: Mapping[str, Sequence[float]] | None = None,
    max_length: int = 512,
    rank: int = 8,
    alpha: float = 16.0,
    lr: float = 1e-4,
    epochs: int = 3,
    passes_per_epoch: int | None = None,
    early_stop_patience: int = 2,
    batch_size: int = 4,
    last_n_text_layers: int = 4,
    last_n_vision_layers: int = 2,
    soft_alpha: float = 0.22,
    seed: int = 2025,
    device: str = "auto",
    local_files_only: bool = True,
    save_lora_path: Path | None = None,
    out_path: Path | None = None,
    include_per_query_arrays: bool = False,
) -> dict[str, Any]:
    """Upgraded cluster-safe EmbeddingGemma 2 LoRA v2 (512-tok, multi-length, live negatives, soft multi-positive)."""
    if train_mode not in ("text_only", "vision_only", "joint"):
        raise ValueError(f"Unsupported train_mode: {train_mode}")
    if loss_type not in ("infonce", "soft_multi_positive"):
        raise ValueError(f"Unsupported loss_type: {loss_type}")

    torch = _import_torch()
    import transformers  # type: ignore[import-not-found]
    from PIL import Image  # type: ignore[import-not-found]

    torch.manual_seed(seed)
    rng = Random(seed)

    resolved_cat = catalog_dir.expanduser()
    resolved_wb = workbook_path.expanduser() if workbook_path else discover_default_workbook(resolved_cat)
    if resolved_wb is None:
        raise ValueError("EmbeddingGemma 2 LoRA v2 requires verified workbook (.xlsx).")
    cards = load_evidence_cards(resolved_cat, workbook_path=resolved_wb)
    splits = build_catalog_splits(resolved_cat, workbook_path=resolved_wb)
    spec_map: Mapping[str, str] = splits["specimen_splits"]  # type: ignore[assignment]

    cluster_members: dict[str, list[str]] = {}
    for sid in sorted(cards):
        cid = cards[sid].physical_cluster_id or sid
        cluster_members.setdefault(cid, []).append(sid)

    all_cids = sorted(cid for cid, members in cluster_members.items() if cards[members[0]].image_ref is not None)
    rep_sid_by_cid = {cid: cluster_members[cid][0] for cid in all_cids}
    profiles_by_cid = {cid: extract_specimen_properties(cards[rep_sid_by_cid[cid]]) for cid in all_cids}

    if train_cids is None or val_cids is None or test_cids is None:
        tr = [cid for cid in all_cids if spec_map.get(rep_sid_by_cid[cid], "train") == "train"]
        va = [cid for cid in all_cids if spec_map.get(rep_sid_by_cid[cid], "train") == "val"]
        te = [cid for cid in all_cids if spec_map.get(rep_sid_by_cid[cid], "train") == "test"]
    else:
        tr = [c for c in train_cids if c in rep_sid_by_cid]
        va = [c for c in val_cids if c in rep_sid_by_cid]
        te = [c for c in test_cids if c in rep_sid_by_cid]

    if (set(tr) & set(va)) or (set(tr) & set(te)) or (set(va) & set(te)):
        raise RuntimeError("Physical cluster leakage detected between splits.")

    dev = _select_device(torch, device)
    dtype = torch.bfloat16 if dev in ("mps", "cuda") else torch.float32
    need_live_vision = (train_mode != "text_only") or (cached_image_vecs_by_view is None)
    cfg_kwargs: dict[str, Any] = {"audio_config": None}
    if not need_live_vision:
        cfg_kwargs["vision_config"] = None
    cfg = transformers.AutoConfig.from_pretrained(model_id, local_files_only=local_files_only, **cfg_kwargs)
    proc = transformers.AutoProcessor.from_pretrained(model_id, local_files_only=local_files_only)
    try:
        model = transformers.AutoModel.from_pretrained(model_id, config=cfg, dtype=dtype, local_files_only=local_files_only)
    except TypeError:
        model = transformers.AutoModel.from_pretrained(model_id, config=cfg, torch_dtype=dtype, local_files_only=local_files_only)
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    model.to(dev)
    img_tok = getattr(proc, "image_token", "<|image|>")

    pil_views_by_cid: dict[str, dict[str, Any]] = {}
    if need_live_vision:
        from cmf.adapters.vision_repr import extract_cmf_image_views

        for cid in all_cids:
            sid = rep_sid_by_cid[cid]
            raw_bytes = read_image_bytes(resolved_wb, cards[sid].image_ref.target)  # type: ignore[union-attr]
            if image_view in ("foreground", "multi_view"):
                v = extract_cmf_image_views(raw_bytes)
                pil_views_by_cid[cid] = {
                    "global": v["global"],
                    "foreground": v["foreground"],
                    "center_crop": v["center_crop"],
                }
            else:
                pil_views_by_cid[cid] = {"global": Image.open(io.BytesIO(raw_bytes)).convert("RGB")}

    F = torch.nn.functional
    safe_bs = min(4, max(1, int(batch_size)))

    def _encode_texts_map(cids: Sequence[str], *, q_mode: str = "full", trunc_len: int = max_length) -> dict[str, list[float]]:
        model.eval()
        out_map: dict[str, list[float]] = {}
        with torch.no_grad():
            for start in range(0, len(cids), max(4, safe_bs * 2)):
                ch = cids[start : start + max(4, safe_bs * 2)]
                txts: list[str] = []
                for cid in ch:
                    raw = cards[rep_sid_by_cid[cid]].affective_text
                    if q_mode == "first_sentence":
                        sents = [s.strip() for s in _SENT_SPLIT_V2_RE.split(raw) if len(s.strip()) >= 8]
                        q_body = sents[0] if sents else raw
                    else:
                        q_body = raw
                    txts.append(f"task: search result | query: {q_body}")
                inp = proc(
                    text=txts,
                    padding=True,
                    truncation=True,
                    max_length=trunc_len,
                    return_tensors="pt",
                ).to(dev)
                h = model(**inp).last_hidden_state.float()
                m = inp["attention_mask"].unsqueeze(-1).expand(h.size()).float()
                emb = F.normalize((h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9), p=2, dim=-1).cpu().tolist()
                for c, v in zip(ch, emb):
                    out_map[c] = [float(x) for x in v]
                del inp, h, m, emb
        return out_map

    def _encode_images_map(cids: Sequence[str]) -> dict[str, list[float]]:
        if not need_live_vision and cached_image_vecs_by_view is not None:
            v_key = "multi_view_fusion" if image_view == "multi_view" else ("foreground" if image_view == "foreground" else "global")
            raw_map = cached_image_vecs_by_view[v_key]
            return {cid: list(raw_map[rep_sid_by_cid[cid]]) for cid in cids}
        model.eval()
        out_map: dict[str, list[float]] = {}
        with torch.no_grad():
            for start in range(0, len(cids), safe_bs):
                ch = cids[start : start + safe_bs]
                if image_view == "multi_view":
                    accum = [[0.0] * 768 for _ in ch]
                    sub_views = ("global", "foreground")
                    for sv in sub_views:
                        inp = proc(
                            text=[img_tok for _ in ch],
                            images=[[pil_views_by_cid[c][sv]] for c in ch],
                            padding=True,
                            return_tensors="pt",
                        ).to(dev)
                        h = model(**inp).last_hidden_state.float()
                        m = inp["attention_mask"].unsqueeze(-1).expand(h.size()).float()
                        emb = F.normalize((h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9), p=2, dim=-1).cpu().tolist()
                        for r_i, vec in enumerate(emb):
                            for d_i, val in enumerate(vec):
                                accum[r_i][d_i] += float(val) / len(sub_views)
                        del inp, h, m, emb
                        if dev == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                            torch.mps.empty_cache()
                    for c, avg_v in zip(ch, accum):
                        out_map[c] = _l2_py(avg_v)
                else:
                    sv = "foreground" if image_view == "foreground" else "global"
                    inp = proc(
                        text=[img_tok for _ in ch],
                        images=[[pil_views_by_cid[c][sv]] for c in ch],
                        padding=True,
                        return_tensors="pt",
                    ).to(dev)
                    h = model(**inp).last_hidden_state.float()
                    m = inp["attention_mask"].unsqueeze(-1).expand(h.size()).float()
                    emb = F.normalize((h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9), p=2, dim=-1).cpu().tolist()
                    for c, vec in zip(ch, emb):
                        out_map[c] = [float(x) for x in vec]
                    del inp, h, m, emb
                    if dev == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                        torch.mps.empty_cache()
        return out_map

    n_text_layers = int(getattr(getattr(cfg, "text_config", None), "num_hidden_layers", 24))
    n_vision_layers = int(getattr(getattr(cfg, "vision_config", None), "num_hidden_layers", 16))
    target_subs = ("q_proj", "k_proj", "v_proj", "o_proj", "embedding_projection")

    for p in model.parameters():
        p.requires_grad = False
    replaced = 0
    if train_mode == "text_only":
        replaced += inject_lora_layers(
            model,
            torch,
            target_substrings=target_subs,
            min_layer_by_prefix={"language_model.layers.": max(0, n_text_layers - int(last_n_text_layers))},
            rank=rank,
            alpha=alpha,
            dropout=0.05,
        )
    else:
        LoRALinear = create_lora_linear_class(torch)
        targets = []
        for name, child in model.named_modules():
            if not (isinstance(child, torch.nn.Linear) and any(sub in name for sub in target_subs)):
                continue
            if "language_model.layers." in name:
                if train_mode != "joint":
                    continue
                seg = name.split("language_model.layers.", 1)[1].split(".", 1)[0]
                if seg.isdigit() and int(seg) < max(0, n_text_layers - int(last_n_text_layers)):
                    continue
            if "vision_tower.encoder.layers." in name:
                if train_mode not in ("vision_only", "joint"):
                    continue
                seg = name.split("vision_tower.encoder.layers.", 1)[1].split(".", 1)[0]
                if seg.isdigit() and int(seg) < max(0, n_vision_layers - int(last_n_vision_layers)):
                    continue
            parent = model
            parts = name.split(".")
            for part in parts[:-1]:
                parent = parent[int(part)] if part.isdigit() and hasattr(parent, "__getitem__") else getattr(parent, part)
            targets.append((parent, parts[-1], child))
        for parent, attr, lin in targets:
            setattr(parent, attr, LoRALinear(lin, rank=rank, alpha=alpha, dropout=0.05))
        replaced = len(targets)

    trainable = [p for p in model.parameters() if p.requires_grad]
    frozen_cnt = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    trainable_cnt = sum(p.numel() for p in trainable)
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-2)

    tr_query_views: dict[str, list[str]] = {}
    for cid in tr:
        qviews = [txt for _, txt in build_multi_view_queries(cards[rep_sid_by_cid[cid]])]
        tr_query_views[cid] = qviews if multi_length_train and qviews else [cards[rep_sid_by_cid[cid]].affective_text]

    val_imgs_0 = _encode_images_map(va)
    val_q_0 = _encode_texts_map(va, q_mode="full", trunc_len=max_length)
    val_m0 = evaluate_cross_modal_comprehensive(va, va, val_q_0, val_imgs_0)
    best_val_mrr = float(val_m0["mrr"])
    best_epoch = 0
    best_lora = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}
    history: list[dict[str, float]] = [
        {"epoch": 0, "loss": 0.0, "val_recall1": val_m0["recall1"], "val_recall5": val_m0["recall5"], "val_mrr": val_m0["mrr"]}
    ]

    eff_passes = int(passes_per_epoch) if passes_per_epoch is not None else (2 if train_mode == "text_only" else 1)
    total_steps = max(1, epochs * eff_passes * max(1, len(tr) // safe_bs))
    warmup = max(1, total_steps // 10)
    step_i = 0
    stale_epochs = 0

    if cached_text_vecs_by_cid is not None and all(c in cached_text_vecs_by_cid for c in tr):
        live_tr_q = {c: [float(x) for x in cached_text_vecs_by_cid[c]] for c in tr}
    else:
        live_tr_q = _encode_texts_map(tr, q_mode="full", trunc_len=max_length)

    v_init_key = "multi_view_fusion" if image_view == "multi_view" else ("foreground" if image_view == "foreground" else "global")
    if cached_image_vecs_by_view is not None and v_init_key in cached_image_vecs_by_view and all(rep_sid_by_cid[c] in cached_image_vecs_by_view[v_init_key] for c in tr):
        src_img_map = cached_image_vecs_by_view[v_init_key]
        live_tr_i = {c: [float(x) for x in src_img_map[rep_sid_by_cid[c]]] for c in tr}
    else:
        live_tr_i = _encode_images_map(tr)

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        live_tr_i_t = {c: torch.tensor(live_tr_i[c], dtype=torch.float32, device=dev) for c in tr}
        ep_hard_negs: dict[str, list[str]] = {}
        for c in tr:
            qv = live_tr_q[c]
            candidates = []
            for o in tr:
                if o == c:
                    continue
                if loss_type == "soft_multi_positive" and compute_property_similarity(profiles_by_cid[c], profiles_by_cid[o]) >= 0.65:
                    continue
                candidates.append((o, sum(a * b for a, b in zip(qv, live_tr_i[o]))))
            candidates.sort(key=lambda item: (-item[1], item[0]))
            ep_hard_negs[c] = [o for o, _ in candidates[:4]] or [o for o in tr if o != c][:4]

        model.train()
        ep_loss = 0.0
        n_batches = 0
        for pass_idx in range(eff_passes):
            order = list(tr)
            rng.shuffle(order)
            for start in range(0, len(order), safe_bs):
                ch = order[start : start + safe_bs]
                if len(ch) < 2:
                    continue
                if step_i < warmup:
                    sc = float(step_i + 1) / float(warmup)
                else:
                    prog = min(1.0, float(step_i - warmup) / float(max(1, total_steps - warmup)))
                    sc = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
                for pg in optimizer.param_groups:
                    pg["lr"] = lr * sc

                q_texts: list[str] = []
                is_full_view: list[bool] = []
                for c in ch:
                    avail = tr_query_views[c]
                    if not multi_length_train or len(avail) == 1:
                        raw_q = avail[0]
                        full_flag = True
                    elif eff_passes >= 2:
                        raw_q = avail[0] if (pass_idx == 0 and epoch % 2 == 1) else avail[rng.randrange(len(avail))]
                        full_flag = raw_q == avail[0]
                    else:
                        if rng.random() < 0.50:
                            raw_q = avail[0]
                            full_flag = True
                        else:
                            raw_q = avail[rng.randrange(len(avail))]
                            full_flag = raw_q == avail[0]
                    q_texts.append(f"task: search result | query: {raw_q}")
                    is_full_view.append(full_flag)

                if train_mode in ("text_only", "joint"):
                    q_inp = proc(
                        text=q_texts,
                        padding=True,
                        truncation=True,
                        max_length=max_length,
                        return_tensors="pt",
                    ).to(dev)
                    qh = model(**q_inp).last_hidden_state.float()
                    qm = q_inp["attention_mask"].unsqueeze(-1).expand(qh.size()).float()
                    aq = F.normalize((qh * qm).sum(dim=1) / qm.sum(dim=1).clamp(min=1e-9), p=2, dim=-1)
                else:
                    aq = torch.stack([torch.tensor(live_tr_q[c], dtype=torch.float32, device=dev) for c in ch], dim=0)

                if train_mode in ("vision_only", "joint"):
                    sv_cycle = ("global", "foreground", "center_crop")
                    chosen_sv = sv_cycle[(epoch + pass_idx) % 3] if image_view == "multi_view" else ("foreground" if image_view == "foreground" else "global")
                    p_inp = proc(
                        text=[img_tok for _ in ch],
                        images=[[pil_views_by_cid[c][chosen_sv]] for c in ch],
                        padding=True,
                        return_tensors="pt",
                    ).to(dev)
                    ph = model(**p_inp).last_hidden_state.float()
                    pm = p_inp["attention_mask"].unsqueeze(-1).expand(ph.size()).float()
                    ap = F.normalize((ph * pm).sum(dim=1) / pm.sum(dim=1).clamp(min=1e-9), p=2, dim=-1)
                else:
                    ap = torch.stack([live_tr_i_t[c] for c in ch], dim=0)

                # Rolling step-level live negative bank updates (zero extra vision/text passes!)
                if train_mode in ("text_only", "joint"):
                    aq_cpu = aq.detach().cpu().tolist()
                    for idx_c, (c, full_flag) in enumerate(zip(ch, is_full_view)):
                        if full_flag:
                            live_tr_q[c] = [float(x) for x in aq_cpu[idx_c]]
                if train_mode in ("vision_only", "joint"):
                    ap_cpu = ap.detach().cpu().tolist()
                    for idx_c, c in enumerate(ch):
                        live_tr_i[c] = [float(x) for x in ap_cpu[idx_c]]

                an = torch.stack(
                    [
                        torch.stack([live_tr_i_t[rng.choice(ep_hard_negs[c])] for _ in range(2)], dim=0)
                        for c in ch
                    ],
                    dim=0,
                )

                soft_mat = None
                if loss_type == "soft_multi_positive":
                    rows = []
                    for c1 in ch:
                        r_vals = []
                        for c2 in ch:
                            if c1 == c2:
                                r_vals.append(0.0)
                            else:
                                s = compute_property_similarity(profiles_by_cid[c1], profiles_by_cid[c2])
                                r_vals.append(s if s >= 0.45 else 0.0)
                        rows.append(r_vals)
                    soft_mat = torch.tensor(rows, dtype=torch.float32, device=dev)

                optimizer.zero_grad()
                if loss_type == "soft_multi_positive":
                    loss = soft_multi_positive_matryoshka_loss(
                        torch,
                        aq,
                        ap,
                        an,
                        soft_mat,
                        dims=(128, 256, 512, 768),
                        temperature=0.05,
                        soft_alpha=soft_alpha,
                        specimen_ids=ch,
                    )
                else:
                    loss = matryoshka_infonce_loss(
                        torch, aq, ap, an, dims=(128, 256, 512, 768), temperature=0.05, specimen_ids=ch
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                ep_loss += float(loss.detach().cpu().item())
                del aq, ap, an, loss
                if train_mode in ("text_only", "joint"):
                    del q_inp, qh, qm
                if train_mode in ("vision_only", "joint"):
                    del p_inp, ph, pm
                if dev == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                    torch.mps.empty_cache()
                n_batches += 1
                step_i += 1

        vq = _encode_texts_map(va, q_mode="full", trunc_len=max_length)
        vi = _encode_images_map(va)
        vm = evaluate_cross_modal_comprehensive(va, va, vq, vi)
        mean_ep_loss = round(ep_loss / max(1, n_batches), 4)
        history.append(
            {
                "epoch": epoch,
                "loss": mean_ep_loss,
                "val_recall1": vm["recall1"],
                "val_recall5": vm["recall5"],
                "val_mrr": vm["mrr"],
            }
        )
        print(
            f"[lora-v2 {train_mode}/{loss_type}] ep {epoch}/{epochs} loss={mean_ep_loss:.4f} "
            f"val_r1={vm['recall1']:.4f} val_mrr={vm['mrr']:.4f} elapsed={time.perf_counter() - t0:.1f}s",
            file=sys.stderr,
            flush=True,
        )
        if vm["mrr"] > best_val_mrr + 1e-4:
            best_val_mrr = float(vm["mrr"])
            best_epoch = epoch
            best_lora = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if early_stop_patience > 0 and stale_epochs >= early_stop_patience and epoch >= 2:
                break

    train_secs = round(time.perf_counter() - t0, 2)
    cur_sd = model.state_dict()
    for k, v in best_lora.items():
        cur_sd[k].copy_(v.to(dev))

    all_img_final = _encode_images_map(all_cids)
    q_short = _encode_texts_map(te, q_mode="first_sentence", trunc_len=max_length)
    q_128 = _encode_texts_map(te, q_mode="full", trunc_len=128)
    q_512 = _encode_texts_map(te, q_mode="full", trunc_len=max_length)

    eval_matrix: dict[str, Any] = {}
    for pool_name, pool_list in (("unseen_pool", te), ("full_182_pool", all_cids)):
        pool_out: dict[str, Any] = {}
        for l_key, q_map in (("first_sentence", q_short), ("128_tokens", q_128), ("512_tokens", q_512)):
            res = evaluate_cross_modal_comprehensive(
                te,
                pool_list,
                q_map,
                all_img_final,
                cards=cards,
                rep_sid_by_cid=rep_sid_by_cid,
                profiles_by_cid=profiles_by_cid,
                dim=768,
            )
            if not include_per_query_arrays:
                res.pop("per_query_rr", None)
                res.pop("per_query_r5", None)
                res.pop("per_query_compat_ndcg5", None)
            pool_out[l_key] = res
        eval_matrix[pool_name] = pool_out

    if save_lora_path is not None:
        dest_pt = _validate_external_out(save_lora_path)
        dest_pt.parent.mkdir(parents=True, exist_ok=True)
        tmp_f = dest_pt.with_suffix(".tmp")
        torch.save(
            {
                "model_id": model_id,
                "rank": rank,
                "alpha": alpha,
                "train_mode": train_mode,
                "loss_type": loss_type,
                "multi_length_train": multi_length_train,
                "image_view": image_view,
                "max_length": max_length,
                "last_n_text_layers": last_n_text_layers,
                "last_n_vision_layers": last_n_vision_layers,
                "seed": seed,
                "best_epoch": best_epoch,
                "state_dict": best_lora,
            },
            tmp_f,
        )
        os.chmod(tmp_f, 0o600)
        os.replace(tmp_f, dest_pt)

    report = {
        "mode": "embeddinggemma2_lora_v2",
        "model_id": model_id,
        "train_mode": train_mode,
        "loss_type": loss_type,
        "multi_length_train": multi_length_train,
        "image_view": image_view,
        "max_length": max_length,
        "seed": seed,
        "device": dev,
        "wall_clock_seconds": train_secs,
        "train_clusters": len(tr),
        "val_clusters": len(va),
        "test_clusters": len(te),
        "lora_modules_injected": replaced,
        "trainable_params": trainable_cnt,
        "frozen_params": frozen_cnt,
        "trainable_pct": round(100.0 * trainable_cnt / max(1, trainable_cnt + frozen_cnt), 4),
        "best_epoch": best_epoch,
        "best_val_mrr": best_val_mrr,
        "history": history,
        "evaluations": eval_matrix,
        "saved_lora_path": str(save_lora_path) if save_lora_path is not None else None,
    }
    if out_path is not None:
        _save_outside_json(out_path, report)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    adp_p = sub.add_parser("adapt-cached", help="Train residual Matryoshka adapter v2 (single or multi-seed)")
    adp_p.add_argument("--responses", type=Path, default=DEFAULT_RESPONSES)
    adp_p.add_argument("--lopo-cache", type=Path, required=True)
    adp_p.add_argument("--split-mode", choices=VALID_SPLIT_MODES, default="unseen_participant")
    adp_p.add_argument("--epochs", type=int, default=18)
    adp_p.add_argument("--batch-size", type=int, default=64)
    adp_p.add_argument("--lr", type=float, default=5e-4)
    adp_p.add_argument("--seeds", default="2025", help="Comma-separated seeds e.g. 2025,2026,2027,2028,2029")
    adp_p.add_argument("--bootstrap", type=int, default=5000)
    adp_p.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    adp_p.add_argument("--save-adapter", type=Path)
    adp_p.add_argument("--out", type=Path)

    lora_p = sub.add_parser("lora-backbone", help="End-to-end Transformer Backbone LoRA on cached responses")
    lora_p.add_argument("--responses", type=Path, default=DEFAULT_RESPONSES)
    lora_p.add_argument("--lopo-cache", type=Path, required=True)
    lora_p.add_argument("--model", required=True)
    lora_p.add_argument("--split-mode", choices=VALID_SPLIT_MODES, default="unseen_participant")
    lora_p.add_argument("--rank", type=int, default=8)
    lora_p.add_argument("--alpha", type=float, default=16.0)
    lora_p.add_argument("--lr", type=float, default=1.5e-4)
    lora_p.add_argument("--epochs", type=int, default=3)
    lora_p.add_argument("--passes-per-epoch", type=int)
    lora_p.add_argument("--batch-size", type=int, default=16)
    lora_p.add_argument("--max-length", type=int, default=64)
    lora_p.add_argument("--last-n-layers", type=int, default=8)
    lora_p.add_argument("--local-files-only", action="store_true")
    lora_p.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    lora_p.add_argument("--save-lora", type=Path)
    lora_p.add_argument("--out", type=Path)

    gemma_p = sub.add_parser("lora-embeddinggemma2", help="Cluster-safe Cross-Modal LoRA+MRL on EmbeddingGemma 2")
    gemma_p.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    gemma_p.add_argument("--workbook", type=Path)
    gemma_p.add_argument("--no-workbook", action="store_true")
    gemma_p.add_argument("--model", default="google/embeddinggemma-2")
    gemma_p.add_argument("--rank", type=int, default=8)
    gemma_p.add_argument("--alpha", type=float, default=16.0)
    gemma_p.add_argument("--lr", type=float, default=1e-4)
    gemma_p.add_argument("--epochs", type=int, default=3)
    gemma_p.add_argument("--batch-size", type=int, default=4)
    gemma_p.add_argument("--last-n-text-layers", type=int, default=4)
    gemma_p.add_argument("--last-n-vision-layers", type=int, default=2)
    gemma_p.add_argument("--local-files-only", action="store_true")
    gemma_p.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    gemma_p.add_argument("--dry-run", action="store_true")
    gemma_p.add_argument("--out-dir", type=Path)
    gemma_p.add_argument("--out", type=Path)

    args = parser.parse_args(argv)
    try:
        if args.command == "adapt-cached":
            parsed_seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()] or [2025]
            if len(parsed_seeds) > 1:
                report = run_multiseed_adapter(
                    responses_path=args.responses,
                    lopo_cache_path=args.lopo_cache,
                    split_mode=args.split_mode,
                    seeds=parsed_seeds,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    lr=args.lr,
                    device=args.device,
                    n_bootstrap=args.bootstrap,
                    out_path=args.out,
                )
            else:
                report = train_and_eval_cached_adapter(
                    responses_path=args.responses,
                    lopo_cache_path=args.lopo_cache,
                    split_mode=args.split_mode,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    lr=args.lr,
                    device=args.device,
                    seed=parsed_seeds[0],
                    n_bootstrap=args.bootstrap,
                    save_adapter_path=args.save_adapter,
                    out_path=args.out,
                )
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0
        if args.command == "lora-backbone":
            report = run_backbone_lora(
                responses_path=args.responses,
                lopo_cache_path=args.lopo_cache,
                model_id=args.model,
                split_mode=args.split_mode,
                rank=args.rank,
                alpha=args.alpha,
                lr=args.lr,
                epochs=args.epochs,
                passes_per_epoch=args.passes_per_epoch,
                batch_size=args.batch_size,
                max_length=args.max_length,
                last_n_layers=args.last_n_layers,
                device=args.device,
                local_files_only=args.local_files_only,
                save_lora_path=args.save_lora,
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
                batch_size=args.batch_size,
                last_n_text_layers=args.last_n_text_layers,
                last_n_vision_layers=args.last_n_vision_layers,
                device=args.device,
                local_files_only=args.local_files_only,
                dry_run=args.dry_run,
                out_dir=args.out_dir,
                out_path=args.out,
            )
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
