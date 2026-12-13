"""Multi-view CMF image representation extraction and shape-vs-texture verification."""

import argparse
from collections.abc import Mapping, Sequence
import io
import json
from pathlib import Path
import sys
import time
from typing import Any

from cmf.adapters.audit_v2 import split_twin_recovery, summarize_facet_majority_vs_knn
from cmf.adapters.finetune import (
    _eval_cross_modal_clusters,
    _l2_py,
    _save_outside_json,
    _select_device,
)
from cmf.adapters.multimodal import CachedEmbeddingIndex, l2_normalize
from cmf.evidence import discover_default_workbook, load_evidence_cards
from cmf.splits import DEFAULT_CATALOG, build_catalog_splits
from cmf.workbook import read_image_bytes


DEFAULT_RESULTS_V2 = Path.home() / "Desktop" / "CMF-private" / "results" / "261213-v2"
DEFAULT_MULTIVIEW_CACHE = Path.home() / "Desktop" / "CMF-private" / "cache" / "embeddings" / "catalog-eg2-multiview-image.json"
DEFAULT_ALLVIEWS_CACHE = Path.home() / "Desktop" / "CMF-private" / "cache" / "embeddings" / "catalog-eg2-allviews-vectors.json"


def _crop_fraction(pil_img: Any, *, frac: float) -> Any:
    w, h = pil_img.size
    cw = max(16, int(round(w * frac)))
    ch = max(16, int(round(h * frac)))
    left = max(0, (w - cw) // 2)
    top = max(0, (h - ch) // 2)
    return pil_img.crop((left, top, min(w, left + cw), min(h, top + ch)))


def _detect_foreground_crop(pil_img: Any) -> tuple[Any, bool]:
    """Strip uniform border background via robust border-median color distance; fallback cleanly to 85% inset."""
    import numpy as np  # type: ignore[import-not-found]

    arr = np.asarray(pil_img, dtype=np.float32)
    h, w = arr.shape[:2]
    if h < 16 or w < 16:
        return pil_img, False
    margin = max(2, min(h, w) // 14)
    border = np.concatenate(
        [
            arr[:margin, :, :].reshape(-1, 3),
            arr[-margin:, :, :].reshape(-1, 3),
            arr[:, :margin, :].reshape(-1, 3),
            arr[:, -margin:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_rgb = np.median(border, axis=0)
    bg_dist = np.linalg.norm(border - bg_rgb, axis=1)
    thresh = max(18.0, float(np.percentile(bg_dist, 90)) * 1.45)

    dist_map = np.linalg.norm(arr - bg_rgb, axis=2)
    fg_mask = dist_map > thresh
    area_frac = float(fg_mask.mean())
    if 0.08 <= area_frac <= 0.90:
        ys, xs = np.where(fg_mask)
        y0 = max(0, int(ys.min()) - max(2, h // 40))
        y1 = min(h, int(ys.max()) + max(2, h // 40) + 1)
        x0 = max(0, int(xs.min()) - max(2, w // 40))
        x1 = min(w, int(xs.max()) + max(2, w // 40) + 1)
        if (x1 - x0) >= max(16, w // 5) and (y1 - y0) >= max(16, h // 5):
            return pil_img.crop((x0, y0, x1, y1)), True
    return _crop_fraction(pil_img, frac=0.85), False


def extract_cmf_image_views(image_bytes: bytes) -> dict[str, Any]:
    """Return 5 deterministic CMF visual views (zero random color jitter or blur)."""
    from PIL import Image  # type: ignore[import-not-found]

    global_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    fg_img, used_mask_crop = _detect_foreground_crop(global_img)
    center_img = _crop_fraction(global_img, frac=0.60)

    # 2x2 local texture tiles from inner 70% surface region (isolates grain, hairline, weave)
    inner_tex = _crop_fraction(global_img, frac=0.70)
    iw, ih = inner_tex.size
    mx, my = max(8, iw // 2), max(8, ih // 2)
    patches = [
        inner_tex.crop((0, 0, mx, my)),
        inner_tex.crop((mx, 0, iw, my)),
        inner_tex.crop((0, my, mx, ih)),
        inner_tex.crop((mx, my, iw, ih)),
    ]

    lum_img = center_img.convert("L").convert("RGB")
    return {
        "global": global_img,
        "foreground": fg_img,
        "foreground_used_mask": used_mask_crop,
        "center_crop": center_img,
        "texture_patches": patches,
        "luminance_only": lum_img,
    }


def extract_color_histogram(image_bytes: bytes) -> list[float]:
    """Extract compact 24-d normalized HSV/RGB color distribution descriptor from inner 80% region."""
    import numpy as np  # type: ignore[import-not-found]
    from PIL import Image  # type: ignore[import-not-found]

    rgb = _crop_fraction(Image.open(io.BytesIO(image_bytes)).convert("RGB"), frac=0.80)
    hsv = rgb.convert("HSV")
    rgb_arr = np.asarray(rgb, dtype=np.float32) / 255.0
    hsv_arr = np.asarray(hsv, dtype=np.float32) / 255.0

    h_hist, _ = np.histogram(hsv_arr[:, :, 0], bins=8, range=(0.0, 1.0))
    s_hist, _ = np.histogram(hsv_arr[:, :, 1], bins=4, range=(0.0, 1.0))
    v_hist, _ = np.histogram(hsv_arr[:, :, 2], bins=4, range=(0.0, 1.0))
    h_vec = (h_hist / max(1.0, float(h_hist.sum()))).tolist()
    s_vec = (s_hist / max(1.0, float(s_hist.sum()))).tolist()
    v_vec = (v_hist / max(1.0, float(v_hist.sum()))).tolist()

    rgb_mean = rgb_arr.mean(axis=(0, 1)).tolist()
    rgb_std = rgb_arr.std(axis=(0, 1)).tolist()
    warm_cool = [float(rgb_mean[0] - rgb_mean[2])]
    neutral_ratio = [float((hsv_arr[:, :, 1] < 0.15).mean())]
    return l2_normalize([*h_vec, *s_vec, *v_vec, *rgb_mean, *rgb_std, *warm_cool, *neutral_ratio])


def _encode_pil_batch(
    model: Any,
    proc: Any,
    torch: Any,
    dev: str,
    pil_images: Sequence[Any],
    *,
    batch_size: int = 4,
    progress_label: str = "",
) -> list[list[float]]:
    F = torch.nn.functional
    img_tok = getattr(proc, "image_token", "<|image|>")
    # Never exceed 4 images per vision forward batch on Apple MPS unified memory.
    safe_bs = min(4, max(1, int(batch_size)))
    out: list[list[float]] = []
    with torch.no_grad():
        for b_idx, start in enumerate(range(0, len(pil_images), safe_bs), 1):
            ch = pil_images[start : start + safe_bs]
            inp = proc(
                text=[img_tok for _ in ch],
                images=[[im] for im in ch],
                padding=True,
                return_tensors="pt",
            ).to(dev)
            h = model(**inp).last_hidden_state.float()
            m = inp["attention_mask"].unsqueeze(-1).expand(h.size()).float()
            emb = F.normalize((h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9), p=2, dim=-1).cpu().tolist()
            out.extend([float(x) for x in row] for row in emb)
            del inp, h, m, emb
            if dev == "mps" and hasattr(torch, "mps"):
                if b_idx % 8 == 0 and hasattr(torch.mps, "synchronize"):
                    torch.mps.synchronize()
                if hasattr(torch.mps, "empty_cache"):
                    torch.mps.empty_cache()
            if progress_label and b_idx % 25 == 0:
                print(
                    f"[stage3-vision] {progress_label}: {min(len(pil_images), start + safe_bs)}/{len(pil_images)}",
                    file=sys.stderr,
                    flush=True,
                )
    return out


def encode_image_bytes_multiview(
    backend: Any,
    image_bytes: bytes,
    *,
    view: str = "multi_view",
) -> list[float]:
    """Encode image bytes using specified CMF visual view on an EmbeddingGemma2Backend."""
    backend._ensure_loaded()
    views = extract_cmf_image_views(image_bytes)
    model = backend._model
    proc = backend._processor
    torch = backend._torch
    dev = backend._device

    if view in ("global", "foreground", "center_crop", "luminance_only"):
        return _encode_pil_batch(model, proc, torch, dev, [views[view]], batch_size=1)[0]
    if view == "texture_patches":
        p_vecs = _encode_pil_batch(model, proc, torch, dev, views["texture_patches"], batch_size=4)
        mean_v = [sum(v[d] for v in p_vecs) / len(p_vecs) for d in range(len(p_vecs[0]))]
        return l2_normalize(mean_v)
    if view == "multi_view":
        gfc = _encode_pil_batch(
            model,
            proc,
            torch,
            dev,
            [views["global"], views["foreground"], views["center_crop"]],
            batch_size=3,
        )
        p_vecs = _encode_pil_batch(model, proc, torch, dev, views["texture_patches"], batch_size=4)
        tex_v = l2_normalize([sum(v[d] for v in p_vecs) / len(p_vecs) for d in range(len(p_vecs[0]))])
        combined = [
            (0.25 * gfc[0][d] + 0.25 * gfc[1][d] + 0.25 * gfc[2][d] + 0.25 * tex_v[d])
            for d in range(len(tex_v))
        ]
        return l2_normalize(combined)
    raise ValueError(f"Unknown CMF image view: {view}")


def evaluate_vision_views(
    *,
    catalog_dir: Path = DEFAULT_CATALOG,
    workbook_path: Path | None = None,
    model_id: str = "google/embeddinggemma-2",
    device: str = "auto",
    local_files_only: bool = True,
    batch_size: int = 4,
    multiview_cache_out: Path | None = DEFAULT_MULTIVIEW_CACHE,
    allviews_cache_out: Path | None = DEFAULT_ALLVIEWS_CACHE,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Benchmark all CMF image views across 182 clusters (honest k-NN, twins, and 512-tok cross-modal)."""
    import torch  # type: ignore[import-not-found]
    import transformers  # type: ignore[import-not-found]

    t0 = time.perf_counter()
    resolved_cat = catalog_dir.expanduser()
    resolved_wb = workbook_path.expanduser() if workbook_path else discover_default_workbook(resolved_cat)
    if resolved_wb is None:
        raise ValueError("Stage 3 vision representation audit requires verified workbook (.xlsx).")

    cards = load_evidence_cards(resolved_cat, workbook_path=resolved_wb)
    build_catalog_splits(resolved_cat, workbook_path=resolved_wb)  # Validates split determinism

    cluster_members: dict[str, list[str]] = {}
    for sid in sorted(cards):
        cid = cards[sid].physical_cluster_id or sid
        cluster_members.setdefault(cid, []).append(sid)
    all_cids = sorted(cluster_members)
    rep_by_cid = {cid: members[0] for cid, members in cluster_members.items()}
    rep_sids = [rep_by_cid[cid] for cid in all_cids]

    dev = _select_device(torch, device)
    dtype = torch.bfloat16 if dev in ("mps", "cuda") else torch.float32
    cfg = transformers.AutoConfig.from_pretrained(model_id, audio_config=None, local_files_only=local_files_only)
    proc = transformers.AutoProcessor.from_pretrained(model_id, local_files_only=local_files_only)
    try:
        model = transformers.AutoModel.from_pretrained(model_id, config=cfg, dtype=dtype, local_files_only=local_files_only)
    except TypeError:
        model = transformers.AutoModel.from_pretrained(model_id, config=cfg, torch_dtype=dtype, local_files_only=local_files_only)
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    model.to(dev)
    model.eval()

    # Extract all views for all 190 specimens once
    all_sids = sorted(sid for sid in cards if cards[sid].image_ref is not None)
    views_by_sid: dict[str, dict[str, Any]] = {}
    fg_mask_used_count = 0
    for sid in all_sids:
        raw_bytes = read_image_bytes(resolved_wb, cards[sid].image_ref.target)  # type: ignore[union-attr]
        v = extract_cmf_image_views(raw_bytes)
        views_by_sid[sid] = v
        if v["foreground_used_mask"]:
            fg_mask_used_count += 1

    print(
        f"[stage3-vision] extracted 5 deterministic views for {len(all_sids)} photos "
        f"(foreground mask crop succeeded on {fg_mask_used_count}/{len(all_sids)})",
        file=sys.stderr,
        flush=True,
    )

    view_vectors: dict[str, dict[str, list[float]]] = {}
    safe_bs = min(4, max(1, int(batch_size)))
    for view_key in ("global", "foreground", "center_crop", "luminance_only"):
        imgs = [views_by_sid[s][view_key] for s in all_sids]
        vecs = _encode_pil_batch(model, proc, torch, dev, imgs, batch_size=safe_bs, progress_label=view_key)
        view_vectors[view_key] = dict(zip(all_sids, vecs))
        print(f"[stage3-vision] encoded view '{view_key}'", file=sys.stderr, flush=True)

    # 4 texture patches per specimen -> strictly cap at batch_size<=4 on MPS
    flat_patches = [p for s in all_sids for p in views_by_sid[s]["texture_patches"]]
    flat_vecs = _encode_pil_batch(model, proc, torch, dev, flat_patches, batch_size=safe_bs, progress_label="texture_patches")
    tex_map: dict[str, list[float]] = {}
    for idx_s, s in enumerate(all_sids):
        chunk = flat_vecs[idx_s * 4 : (idx_s + 1) * 4]
        avg = [sum(v[d] for v in chunk) / 4.0 for d in range(len(chunk[0]))]
        tex_map[s] = l2_normalize(avg)
    view_vectors["texture_patches"] = tex_map
    print("[stage3-vision] encoded view 'texture_patches' (2x2)", file=sys.stderr, flush=True)

    # Multi-view fusion across global + foreground + center_crop + texture_patches
    mv_map: dict[str, list[float]] = {}
    for s in all_sids:
        v_g = view_vectors["global"][s]
        v_f = view_vectors["foreground"][s]
        v_c = view_vectors["center_crop"][s]
        v_t = view_vectors["texture_patches"][s]
        mv_map[s] = l2_normalize([0.25 * v_g[d] + 0.25 * v_f[d] + 0.25 * v_c[d] + 0.25 * v_t[d] for d in range(len(v_g))])
    view_vectors["multi_view_fusion"] = mv_map

    # Encode 512-token affective queries once for cross-modal evaluation across every view
    F = torch.nn.functional
    q_vecs_cid: dict[str, list[float]] = {}
    with torch.no_grad():
        for start in range(0, len(all_cids), batch_size):
            ch = all_cids[start : start + batch_size]
            inp = proc(
                text=[f"task: search result | query: {cards[rep_by_cid[c]].affective_text}" for c in ch],
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(dev)
            h = model(**inp).last_hidden_state.float()
            m = inp["attention_mask"].unsqueeze(-1).expand(h.size()).float()
            emb = F.normalize((h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9), p=2, dim=-1).cpu().tolist()
            for c, vec in zip(ch, emb):
                q_vecs_cid[c] = [float(x) for x in vec]
            del inp, h, m, emb
            if dev == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()

    views_report: dict[str, Any] = {}
    for view_key in ("global", "foreground", "center_crop", "texture_patches", "luminance_only", "multi_view_fusion"):
        v_map = view_vectors[view_key]
        img_cid = {cid: v_map[rep_by_cid[cid]] for cid in all_cids}
        cm_dims, _, _ = _eval_cross_modal_clusters(all_cids, q_vecs_cid, img_cid, dims=(256, 768))
        views_report[view_key] = {
            "knn_purity": summarize_facet_majority_vs_knn(cards, rep_sids, v_map),
            "twin_recovery": split_twin_recovery(cards, v_map),
            "cross_modal_512tok_182pool": cm_dims,
        }

    if multiview_cache_out is not None:
        mv_idx = CachedEmbeddingIndex(
            model_id=model_id,
            backend="embeddinggemma2",
            modality="image",
            dim=len(next(iter(mv_map.values()))),
            vectors=mv_map,
        )
        mv_idx.save(multiview_cache_out)
    if allviews_cache_out is not None:
        color_hist_map = {
            s: extract_color_histogram(read_image_bytes(resolved_wb, cards[s].image_ref.target))  # type: ignore[union-attr]
            for s in all_sids
        }
        _save_outside_json(
            allviews_cache_out,
            {
                "model_id": model_id,
                "specimens": len(all_sids),
                "views": view_vectors,
                "color_histogram_24d": color_hist_map,
                "query_512tok_by_cluster": q_vecs_cid,
            },
        )

    # Quantitative shape/background vs surface/texture summary
    g_cm = views_report["global"]["cross_modal_512tok_182pool"]["768"]
    fg_cm = views_report["foreground"]["cross_modal_512tok_182pool"]["768"]
    cc_cm = views_report["center_crop"]["cross_modal_512tok_182pool"]["768"]
    tp_cm = views_report["texture_patches"]["cross_modal_512tok_182pool"]["768"]
    lum_cm = views_report["luminance_only"]["cross_modal_512tok_182pool"]["768"]
    mv_cm = views_report["multi_view_fusion"]["cross_modal_512tok_182pool"]["768"]

    summary = {
        "mode": "stage3_multiview_vision_representation_audit",
        "model_id": model_id,
        "device": dev,
        "wall_clock_seconds": round(time.perf_counter() - t0, 2),
        "specimens": len(all_sids),
        "physical_clusters": len(all_cids),
        "foreground_mask_crop_count": fg_mask_used_count,
        "views": views_report,
        "shape_vs_texture_deltas": {
            "foreground_vs_global_mrr": round(fg_cm["mrr"] - g_cm["mrr"], 4),
            "center_crop_vs_global_mrr": round(cc_cm["mrr"] - g_cm["mrr"], 4),
            "texture_patches_vs_global_mrr": round(tp_cm["mrr"] - g_cm["mrr"], 4),
            "luminance_vs_center_crop_mrr": round(lum_cm["mrr"] - cc_cm["mrr"], 4),
            "multiview_vs_global_mrr": round(mv_cm["mrr"] - g_cm["mrr"], 4),
            "multiview_vs_global_r1": round(mv_cm["recall1"] - g_cm["recall1"], 4),
        },
        "multiview_cache_path": str(multiview_cache_out) if multiview_cache_out is not None else None,
    }
    if out_path is not None:
        _save_outside_json(out_path, summary)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    audit_p = sub.add_parser("audit", help="Benchmark CMF visual views across 182 physical clusters")
    audit_p.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    audit_p.add_argument("--workbook", type=Path)
    audit_p.add_argument("--model", default="google/embeddinggemma-2")
    audit_p.add_argument("--batch-size", type=int, default=4)
    audit_p.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    audit_p.add_argument("--multiview-cache", type=Path, default=DEFAULT_MULTIVIEW_CACHE)
    audit_p.add_argument("--allviews-cache", type=Path, default=DEFAULT_ALLVIEWS_CACHE)
    audit_p.add_argument("--out", type=Path, default=DEFAULT_RESULTS_V2 / "stage3-vision-views-audit.json")

    args = parser.parse_args(argv)
    if args.command == "audit":
        summary = evaluate_vision_views(
            catalog_dir=args.catalog,
            workbook_path=args.workbook,
            model_id=args.model,
            device=args.device,
            local_files_only=True,
            batch_size=args.batch_size,
            multiview_cache_out=args.multiview_cache,
            allviews_cache_out=args.allviews_cache,
            out_path=args.out,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
