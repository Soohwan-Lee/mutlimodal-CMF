"""Optional multimodal embedding & reranker adapters for M3 benchmark ablations.

All imports at module load time use the Python standard library only. Heavy ML
packages (torch, transformers, pillow) are imported lazily inside EmbeddingGemma2Backend
methods so `cmf` stays 100% functional without external packages.
"""

import argparse
import base64
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import platform
from statistics import median
import time
from typing import Any, Protocol
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

from cmf.evaluation import rank_metrics
from cmf.evidence import EvidenceCard, discover_default_workbook, load_evidence_cards
from cmf.generation import RetrievalIndex
from cmf.ingest import load_response_sets, load_responses
from cmf.retrieval import RankerFn, reciprocal_rank_fusion
from cmf.splits import git_head_short
from cmf.workbook import read_image_bytes


DEFAULT_CATALOG = Path.home() / "Desktop" / "CMF-private" / "raw" / "2025"
DEFAULT_RESPONSES = (
    Path.home() / "Desktop" / "github" / "smartCMF-quantitative" / "data" / "responses_long.csv"
)
DEFAULT_EMBEDDING_CACHE_DIR = (
    Path.home() / "Desktop" / "CMF-private" / "cache" / "embeddings"
)
MATRYOSHKA_DIMS: tuple[int, ...] = (128, 256, 512, 768)
SUPPORTED_MODALITIES: tuple[str, ...] = ("text", "image", "multimodal")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def validate_cache_path(path: Path) -> Path:
    """Enforce that embedding caches stay strictly outside the git repository."""
    expanded = path.expanduser()
    if expanded.is_symlink():
        raise ValueError("Embedding cache path cannot be a symbolic link.")
    resolved = expanded.resolve()
    repository = Path(__file__).resolve().parents[2]
    if resolved.is_relative_to(repository):
        raise ValueError("Embedding cache must reside outside this repository.")
    return resolved


def l2_normalize(vector: Sequence[float]) -> list[float]:
    """Return an L2-normalized copy of a dense vector (zeros preserved if norm is 0)."""
    norm_sq = sum(float(v) * float(v) for v in vector)
    if norm_sq <= 0.0:
        return [0.0 for _ in vector]
    inv = 1.0 / math.sqrt(norm_sq)
    return [float(v) * inv for v in vector]


def truncate_matryoshka(vector: Sequence[float], dim: int | None) -> list[float]:
    """Slice to Matryoshka dimension and re-normalize."""
    if dim is None:
        return l2_normalize(vector)
    if dim <= 0:
        raise ValueError(f"Matryoshka dimension must be positive, got {dim}")
    if len(vector) < dim:
        raise ValueError(
            f"Vector dimension {len(vector)} is smaller than requested truncation {dim}"
        )
    return l2_normalize(vector[:dim])


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    """Compute cosine similarity between equal-length vectors."""
    if len(left) != len(right):
        raise ValueError(
            f"Vector dimensions must match ({len(left)} != {len(right)})"
        )
    dot = 0.0
    left_sq = 0.0
    right_sq = 0.0
    for a, b in zip(left, right):
        fa = float(a)
        fb = float(b)
        dot += fa * fb
        left_sq += fa * fa
        right_sq += fb * fb
    if left_sq <= 0.0 or right_sq <= 0.0:
        return 0.0
    return dot / (math.sqrt(left_sq) * math.sqrt(right_sq))


class QueryEncoder(Protocol):
    """Minimal protocol for encoding a CMF text query into a dense embedding."""

    def encode_query(self, query: str) -> list[float]: ...


class MultimodalRerankerProtocol(Protocol):
    """Protocol for top-K late-stage rerankers (e.g., Qwen3-VL-Reranker-2B)."""

    def rerank(
        self,
        query: str,
        candidates: Sequence[tuple[str, float]],
        cards: Mapping[str, EvidenceCard],
    ) -> list[tuple[str, float]]: ...


class NoOpReranker:
    """Identity reranker stub serving as baseline before VL reranking."""

    def rerank(
        self,
        query: str,
        candidates: Sequence[tuple[str, float]],
        cards: Mapping[str, EvidenceCard],
    ) -> list[tuple[str, float]]:
        del query, cards
        return [(sid, float(score)) for sid, score in candidates]


@dataclass(frozen=True)
class CachedEmbeddingIndex:
    """Immutable outside-repo cache of L2-normalized specimen vectors."""

    model_id: str
    modality: str
    dim: int
    vectors: Mapping[str, list[float]]
    dataset_hash: str = ""
    created_at: str = ""
    engine_version: str = ""
    backend: str = ""

    def __post_init__(self) -> None:
        if self.modality not in SUPPORTED_MODALITIES:
            raise ValueError(f"Unsupported embedding modality: {self.modality}")
        if self.dim <= 0:
            raise ValueError(f"Embedding dimension must be positive, got {self.dim}")

    def rank_vector(
        self,
        query_vector: Sequence[float],
        *,
        matryoshka_dim: int | None = None,
    ) -> list[tuple[str, float]]:
        """Score specimens by cosine similarity, clipping negatives for RRF compatibility."""
        q_norm = truncate_matryoshka(query_vector, matryoshka_dim)
        scored: list[tuple[str, float]] = []
        for sid, raw_vec in self.vectors.items():
            s_norm = truncate_matryoshka(raw_vec, matryoshka_dim)
            sim = cosine_similarity(q_norm, s_norm)
            scored.append((sid, round(max(0.0, sim), 6)))
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored

    def save(self, path: Path) -> Path:
        """Persist index outside the git repository with 0o600 permissions."""
        dest = validate_cache_path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_id": self.model_id,
            "backend": self.backend,
            "modality": self.modality,
            "dim": self.dim,
            "dataset_hash": self.dataset_hash,
            "created_at": self.created_at or _utc_now(),
            "engine_version": self.engine_version or git_head_short() or "local",
            "vectors": {
                sid: l2_normalize(vec) for sid, vec in sorted(self.vectors.items())
            },
        }
        tmp = dest.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False)
        os.replace(tmp, dest)
        return dest

    @classmethod
    def load(cls, path: Path) -> "CachedEmbeddingIndex":
        """Load an outside-repo cached embedding index."""
        src = validate_cache_path(path)
        if not src.is_file():
            raise FileNotFoundError(f"Embedding cache not found: {src}")
        data = json.loads(src.read_text(encoding="utf-8"))
        vectors = {
            str(sid): l2_normalize([float(x) for x in vec])
            for sid, vec in dict(data["vectors"]).items()
        }
        dim = int(data.get("dim") or (len(next(iter(vectors.values()))) if vectors else 0))
        return cls(
            model_id=str(data["model_id"]),
            modality=str(data.get("modality", "text")),
            dim=dim,
            vectors=vectors,
            dataset_hash=str(data.get("dataset_hash", "")),
            created_at=str(data.get("created_at", "")),
            engine_version=str(data.get("engine_version", "")),
            backend=str(data.get("backend", "")),
        )


def build_embedding_ranker(
    index: CachedEmbeddingIndex,
    query_encoder: QueryEncoder,
    *,
    matryoshka_dim: int | None = None,
) -> RankerFn:
    """Create a CMFSearchEngine.register_ranker-compatible dense callable."""

    def _rank(query: str) -> Sequence[tuple[str, float]]:
        clean = query.strip()
        if not clean:
            return ()
        query_vec = query_encoder.encode_query(clean)
        eff_dim = matryoshka_dim
        if (
            eff_dim is None
            and index.backend == "multimodal_fusion"
            and 0 < len(query_vec) < index.dim
        ):
            eff_dim = len(query_vec)
        return index.rank_vector(query_vec, matryoshka_dim=eff_dim)

    return _rank


class OllamaEmbeddingBackend:
    """Stdlib-only text & multimodal client for local Ollama `/api/embed` (loopback proxy-safe)."""

    def __init__(
        self,
        model: str,
        *,
        base_url: str = "http://127.0.0.1:11434",
        timeout: float = 120.0,
        use_task_prefixes: bool = True,
        doc_title: str = "CMF Specimen",
    ) -> None:
        if not model.strip():
            raise ValueError("Ollama model name is required.")
        self.model = model.strip()
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)
        self.use_task_prefixes = bool(use_task_prefixes)
        self.doc_title = doc_title.strip() or "none"
        self._opener = build_opener(ProxyHandler({}))

    def _is_embeddinggemma(self) -> bool:
        return "embeddinggemma" in self.model.casefold()

    def _format_texts(
        self,
        texts: Sequence[str],
        *,
        is_query: bool = False,
        doc_title: str | None = None,
    ) -> list[str]:
        raw = [str(t) for t in texts]
        if not (self.use_task_prefixes and self._is_embeddinggemma()):
            return raw
        if is_query:
            return [f"task: search result | query: {t}" for t in raw]
        title = (doc_title if doc_title is not None else self.doc_title).strip() or "none"
        return [f"title: {title} | text: {t}" for t in raw]

    def _post_json(self, path: str, payload: Mapping[str, object]) -> dict[str, Any]:
        req = Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with self._opener.open(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def encode_texts(
        self,
        texts: Sequence[str],
        *,
        is_query: bool = False,
        batch_size: int = 32,
        doc_title: str | None = None,
    ) -> list[list[float]]:
        """Encode one or more strings via batched /api/embed (with /api/embeddings fallback)."""
        items = self._format_texts(texts, is_query=is_query, doc_title=doc_title)
        if not items:
            return []
        step = max(1, int(batch_size))
        results: list[list[float]] = []
        for start in range(0, len(items), step):
            chunk = items[start : start + step]
            try:
                data = self._post_json("/api/embed", {"model": self.model, "input": chunk})
                embeddings = data.get("embeddings")
                if isinstance(embeddings, list) and len(embeddings) == len(chunk):
                    results.extend(l2_normalize(vec) for vec in embeddings)
                    continue
            except URLError:
                raise
            except Exception:
                pass

            for text in chunk:
                data = self._post_json("/api/embeddings", {"model": self.model, "prompt": text})
                vec = data.get("embedding")
                if not isinstance(vec, list):
                    raise RuntimeError(
                        f"Ollama server at {self.base_url} did not return valid embeddings for model '{self.model}'."
                    )
                results.append(l2_normalize(vec))
        return results

    def encode_image_bytes(self, image_bytes: bytes, caption: str = "") -> list[float]:
        """Encode an image (and optional CMF caption) via Ollama multimodal /api/embed."""
        if not image_bytes:
            raise ValueError("Image bytes cannot be empty.")
        b64 = base64.b64encode(image_bytes).decode("ascii")
        clean_caption = caption.strip()
        if clean_caption:
            text_val = (
                self._format_texts([clean_caption], is_query=False)[0]
                if self._is_embeddinggemma()
                else clean_caption
            )
            item: dict[str, str] = {"text": text_val, "image": b64}
        else:
            item = {"image": b64}
        data = self._post_json("/api/embed", {"model": self.model, "input": [item]})
        embeddings = data.get("embeddings")
        if not isinstance(embeddings, list) or not embeddings:
            raise RuntimeError(
                f"Ollama server at {self.base_url} did not return valid image embeddings for model '{self.model}'."
            )
        return l2_normalize(embeddings[0])

    def encode_query(self, query: str) -> list[float]:
        """Encode a query string using the configured Ollama embedding model."""
        vectors = self.encode_texts([query], is_query=True)
        if not vectors:
            raise RuntimeError("Empty embedding response from Ollama.")
        return vectors[0]


class CMFVisualFeatureBackend:
    """Lazy-imported (PIL + numpy) 64-d CMF physical-visual descriptor & encoder."""

    VECTOR_DIM = 64

    def __init__(self, *, resize_px: int = 128) -> None:
        self.resize_px = max(32, int(resize_px))

    def _extract_features(self, image_bytes: bytes) -> tuple[list[float], dict[str, Any]]:
        try:
            from PIL import Image  # type: ignore[import-not-found]
            import numpy as np  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "CMFVisualFeatureBackend requires optional dependencies (Pillow, numpy). "
                "Core CMF search runs without them."
            ) from exc

        if not image_bytes:
            raise ValueError("Image bytes cannot be empty.")

        with Image.open(io.BytesIO(image_bytes)) as img:
            rgb_img = img.convert("RGB")
            w, h = rgb_img.size
            # Center-crop to 80% of min side to reduce outer studio borders/frames
            side = max(16, int(min(w, h) * 0.8))
            left = max(0, (w - side) // 2)
            top = max(0, (h - side) // 2)
            cropped = rgb_img.crop((left, top, left + side, top + side))
            resized = cropped.resize((self.resize_px, self.resize_px))
            hsv_img = resized.convert("HSV")

        rgb = np.asarray(resized, dtype=np.float32) / 255.0
        hsv = np.asarray(hsv_img, dtype=np.float32) / 255.0
        r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
        hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        lum = 0.2126 * r + 0.7152 * g + 0.0722 * b

        # 1) Luminance & Saturation histograms (8 + 8 = 16 dims)
        lum_hist, _ = np.histogram(lum, bins=8, range=(0.0, 1.0))
        sat_hist, _ = np.histogram(sat, bins=8, range=(0.0, 1.0))
        lum_hist = lum_hist.astype(np.float32) / max(1.0, float(lum_hist.sum()))
        sat_hist = sat_hist.astype(np.float32) / max(1.0, float(sat_hist.sum()))

        # 2) Chroma-weighted Hue circular histogram (12 dims)
        hue_hist, _ = np.histogram(hue, bins=12, range=(0.0, 1.0), weights=sat + 1e-4)
        hue_hist = hue_hist.astype(np.float32) / max(1e-6, float(hue_hist.sum()))

        # 3) Opponent color & warmth stats (6 dims)
        warmth = float(np.mean(r - b))
        green_mag = float(np.mean(g - 0.5 * (r + b)))
        neutral_ratio = float(np.mean(sat < 0.15))
        rgb_stats = np.array(
            [
                float(np.mean(r)),
                float(np.mean(g)),
                float(np.mean(b)),
                warmth,
                green_mag,
                neutral_ratio,
            ],
            dtype=np.float32,
        )

        # 4) Specular gloss proxy distribution (6 dims)
        spec_85 = float(np.mean((lum > 0.85) & (sat < 0.25)))
        spec_92 = float(np.mean((lum > 0.92) & (sat < 0.20)))
        p90, p98 = np.percentile(lum, [90, 98]).astype(np.float32).tolist()
        p25, p75 = np.percentile(lum, [25, 75]).astype(np.float32).tolist()
        gloss_feats = np.array(
            [spec_85, spec_92, float(p90), float(p98), float(np.std(lum)), float(p75 - p25)],
            dtype=np.float32,
        )

        # 5) Micro-texture roughness & directional anisotropy (6 + 6 + 4 = 16 dims)
        gx = np.abs(np.diff(lum, axis=1, prepend=lum[:, :1]))
        gy = np.abs(np.diff(lum, axis=0, prepend=lum[:1, :]))
        gx_hist, _ = np.histogram(np.clip(gx * 6.0, 0.0, 1.0), bins=6, range=(0.0, 1.0))
        gy_hist, _ = np.histogram(np.clip(gy * 6.0, 0.0, 1.0), bins=6, range=(0.0, 1.0))
        gx_hist = gx_hist.astype(np.float32) / max(1.0, float(gx_hist.sum()))
        gy_hist = gy_hist.astype(np.float32) / max(1.0, float(gy_hist.sum()))

        lap = (
            np.roll(lum, 1, axis=0)
            + np.roll(lum, -1, axis=0)
            + np.roll(lum, 1, axis=1)
            + np.roll(lum, -1, axis=1)
            - 4.0 * lum
        )
        rough_mean = float(np.mean(np.abs(lap)))
        rough_std = float(np.std(lap))
        gx_mean = float(np.mean(gx))
        gy_mean = float(np.mean(gy))
        anisotropy = abs(gx_mean - gy_mean) / max(1e-6, gx_mean + gy_mean)
        grad_energy = float(np.mean(np.hypot(gx, gy)))
        tex_stats = np.array([rough_mean * 4.0, rough_std * 4.0, anisotropy, grad_energy * 4.0], dtype=np.float32)

        # 6) Spatial 2x2 uniformity deltas (8 dims)
        mid = self.resize_px // 2
        quad_means: list[float] = []
        g_lum = float(np.mean(lum))
        g_sat = float(np.mean(sat))
        for qy in ((0, mid), (mid, self.resize_px)):
            for qx in ((0, mid), (mid, self.resize_px)):
                quad_means.append(float(np.mean(lum[qy[0] : qy[1], qx[0] : qx[1]])) - g_lum)
                quad_means.append(float(np.mean(sat[qy[0] : qy[1], qx[0] : qx[1]])) - g_sat)
        quad_arr = np.array(quad_means, dtype=np.float32)

        raw_vec = np.concatenate(
            [lum_hist, sat_hist, hue_hist, rgb_stats, gloss_feats, gx_hist, gy_hist, tex_stats, quad_arr]
        )
        vec = l2_normalize([float(x) for x in raw_vec.tolist()])

        brightness_val = round(float(g_lum), 4)
        saturation_val = round(float(g_sat), 4)
        warmth_val = round(warmth, 4)
        gloss_val = round(spec_85 + 0.5 * max(0.0, float(p98) - float(p75)), 4)
        rough_val = round(grad_energy, 4)
        aniso_val = round(anisotropy, 4)

        tone_label = "밝은 톤" if brightness_val >= 0.62 else ("어두운 톤" if brightness_val <= 0.36 else "중간 톤")
        temp_label = "따뜻한 색온도" if warmth_val >= 0.03 else ("차가운 색온도" if warmth_val <= -0.03 else "중립 색온도")
        gloss_label = "광택·하이라이트 높음" if gloss_val >= 0.18 else ("저반사·무광 경향" if gloss_val <= 0.07 else "은은한 반광")
        tex_label = "미세 결·질감 뚜렷" if rough_val >= 0.045 else "매끈한 표면"
        if aniso_val >= 0.16:
            tex_label += " (방향성/헤어라인 패턴)"

        summary = {
            "brightness": brightness_val,
            "saturation": saturation_val,
            "warmth": warmth_val,
            "gloss_proxy": gloss_val,
            "texture_roughness": rough_val,
            "anisotropy": aniso_val,
            "summary_ko": f"{tone_label} · {temp_label} · {gloss_label} · {tex_label}",
        }
        return vec, summary

    def encode_image_bytes(self, image_bytes: bytes, caption: str = "") -> list[float]:
        vec, _ = self._extract_features(image_bytes)
        return vec

    def describe_image_bytes(self, image_bytes: bytes) -> dict[str, Any]:
        _, summary = self._extract_features(image_bytes)
        return summary


class EmbeddingGemma2Backend:
    """Lazy-imported adapter for google/embeddinggemma-2 with selective Text+Vision loading."""

    def __init__(
        self,
        model_id: str = "google/embeddinggemma-2",
        *,
        device: str = "auto",
        load_vision: bool = True,
        load_audio: bool = False,
        local_files_only: bool = False,
        batch_size: int = 32,
        max_length: int = 512,
        doc_title: str = "CMF Specimen",
        lora_path: Path | None = None,
    ) -> None:
        self.model_id = model_id
        self.requested_device = device
        self.load_vision = load_vision
        self.load_audio = load_audio
        self.local_files_only = bool(local_files_only)
        self.batch_size = max(1, int(batch_size))
        self.max_length = max(32, int(max_length))
        self.doc_title = doc_title.strip() or "none"
        self.lora_path: Path | None = lora_path.expanduser() if lora_path is not None else None
        self._model: Any = None
        self._processor: Any = None
        self._device: str = "cpu"
        self._torch: Any = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            import torch  # type: ignore[import-not-found]
            import transformers  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "EmbeddingGemma2Backend requires optional dependencies (torch, transformers>=5.18, pillow). "
                "Install them in an isolated uv environment before running `embeddinggemma2` indexing; "
                "core CMF search and studio run with stdlib only."
            ) from exc

        if self.requested_device == "auto":
            if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                device = "mps"
            elif torch.cuda.is_available():
                device = "cuda"
            else:
                device = "cpu"
        else:
            device = self.requested_device

        # EmbeddingGemma 2 explicitly requires bfloat16 or float32 (never float16).
        dtype = torch.bfloat16 if device in ("mps", "cuda") else torch.float32
        keep_vision = bool(self.load_vision)
        if self.lora_path is not None:
            if not self.lora_path.is_file():
                raise FileNotFoundError(f"LoRA checkpoint not found: {self.lora_path}")
            raw_ckpt = torch.load(str(self.lora_path), map_location="cpu", weights_only=True)
            sd = raw_ckpt.get("state_dict", raw_ckpt) if isinstance(raw_ckpt, Mapping) else {}
            if any("vision" in str(k) for k in sd):
                keep_vision = True
                self.load_vision = True

        config_kwargs: dict[str, Any] = {}
        if not self.load_audio:
            config_kwargs["audio_config"] = None
        if not keep_vision:
            config_kwargs["vision_config"] = None

        try:
            auto_config = transformers.AutoConfig.from_pretrained(
                self.model_id,
                local_files_only=self.local_files_only,
                **config_kwargs,
            )
            auto_processor = transformers.AutoProcessor.from_pretrained(
                self.model_id,
                local_files_only=self.local_files_only,
            )
            try:
                auto_model = transformers.AutoModel.from_pretrained(
                    self.model_id,
                    config=auto_config,
                    dtype=dtype,
                    local_files_only=self.local_files_only,
                )
            except TypeError:
                auto_model = transformers.AutoModel.from_pretrained(
                    self.model_id,
                    config=auto_config,
                    torch_dtype=dtype,
                    local_files_only=self.local_files_only,
                )
            if self.lora_path is not None:
                from cmf.adapters.finetune import load_lora_checkpoint

                lora_meta = load_lora_checkpoint(auto_model, torch, self.lora_path, dropout=0.0, trainable=False)
                inner_meta = lora_meta.get("metadata") if isinstance(lora_meta, Mapping) else None
                raw_ctw = (
                    inner_meta.get("composed_text_weight")
                    if isinstance(inner_meta, Mapping) and "composed_text_weight" in inner_meta
                    else lora_meta.get("composed_text_weight")
                )
                if raw_ctw is not None:
                    self._composed_text_weight = float(raw_ctw)
            auto_model.to(device)
            auto_model.eval()
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load '{self.model_id}'. If running offline, ensure it is cached in HF Hub "
                f"and transformers>=5.18 is installed. Original error: {exc}"
            ) from exc

        self._torch = torch
        self._processor = auto_processor
        self._model = auto_model
        self._device = device

    def _pool_output(self, outputs: Any, inputs: Mapping[str, Any]) -> list[list[float]]:
        torch = self._torch
        if hasattr(outputs, "sentence_embedding") and outputs.sentence_embedding is not None:
            emb = outputs.sentence_embedding.float()
        elif hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
            emb = outputs.pooler_output.float()
        else:
            hidden = outputs.last_hidden_state.float()
            mask = inputs.get("attention_mask")
            if mask is not None:
                expanded = mask.unsqueeze(-1).expand(hidden.size()).float()
                emb = (hidden * expanded).sum(dim=1) / expanded.sum(dim=1).clamp(min=1e-9)
            else:
                emb = hidden.mean(dim=1)
        emb = torch.nn.functional.normalize(emb, p=2, dim=-1)
        return [[float(x) for x in row] for row in emb.cpu().tolist()]

    def encode_query(self, query: str) -> list[float]:
        return self.encode_texts([query], is_query=True)[0]

    def encode_texts(
        self,
        texts: Sequence[str],
        *,
        is_query: bool = False,
        doc_title: str | None = None,
    ) -> list[list[float]]:
        if not texts:
            return []
        self._ensure_loaded()
        torch = self._torch
        title = (doc_title if doc_title is not None else self.doc_title).strip() or "none"
        prefix = "task: search result | query: " if is_query else f"title: {title} | text: "
        formatted = [f"{prefix}{t}" for t in texts]
        order = sorted(range(len(formatted)), key=lambda idx: len(formatted[idx]))
        results: list[list[float]] = [[] for _ in formatted]
        for start in range(0, len(order), self.batch_size):
            batch_idx = order[start : start + self.batch_size]
            batch = [formatted[i] for i in batch_idx]
            inputs = self._processor(
                text=batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            inputs = {k: v.to(self._device) for k, v in inputs.items()}
            with torch.no_grad():
                outputs = self._model(**inputs)
            for orig_i, vec in zip(batch_idx, self._pool_output(outputs, inputs)):
                results[orig_i] = vec
        return results

    def encode_images(
        self,
        images_and_captions: Sequence[tuple[bytes, str]],
        *,
        batch_size: int = 8,
    ) -> list[list[float]]:
        """Encode (image_bytes, optional_caption) pairs in GPU/MPS batches."""
        if not images_and_captions:
            return []
        if not self.load_vision:
            raise ValueError("Vision encoder was disabled (load_vision=False).")
        self._ensure_loaded()
        try:
            from PIL import Image  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("Pillow (PIL) is required for image encoding.") from exc
        torch = self._torch
        img_tok = getattr(self._processor, "image_token", "<|image|>")
        step = max(1, int(batch_size))
        if self._device == "mps":
            step = min(step, 4)
        out_vecs: list[list[float]] = []
        for start in range(0, len(images_and_captions), step):
            chunk = images_and_captions[start : start + step]
            pil_images = []
            prompts = []
            for raw_bytes, cap in chunk:
                pil_images.append(Image.open(io.BytesIO(raw_bytes)).convert("RGB"))
                clean_cap = cap.strip()
                if clean_cap:
                    prompts.append(f"title: {self.doc_title} | text: {img_tok} {clean_cap}")
                else:
                    prompts.append(img_tok)
            inputs = self._processor(
                text=prompts,
                images=[[img] for img in pil_images],
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            inputs = {k: v.to(self._device) for k, v in inputs.items()}
            with torch.no_grad():
                outputs = self._model(**inputs)
            out_vecs.extend(self._pool_output(outputs, inputs))
            del inputs, outputs
            if self._device == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()
        return out_vecs

    def encode_image_bytes(self, image_bytes: bytes, caption: str = "") -> list[float]:
        return self.encode_images([(image_bytes, caption)], batch_size=1)[0]

    def _pool_composed_output(
        self,
        outputs: Any,
        inputs: Mapping[str, Any],
        *,
        text_weight: float | None = None,
    ) -> list[list[float]]:
        """Modality-balanced pooling preventing 256 <|image|> tokens from drowning modification text tokens."""
        torch = self._torch
        F = torch.nn.functional
        hidden = outputs.last_hidden_state.float()
        mask = inputs.get("attention_mask")
        input_ids = inputs.get("input_ids")
        img_tok_id = getattr(self._processor, "image_token_id", None)
        if mask is None or input_ids is None or img_tok_id is None:
            return self._pool_output(outputs, inputs)

        w = float(
            text_weight
            if text_weight is not None
            else getattr(self, "_composed_text_weight", 0.75)
        )
        w = min(1.0, max(0.0, w))
        bsz, seq_len, _ = hidden.shape
        pos_idx = torch.arange(seq_len, device=hidden.device).unsqueeze(0).expand(bsz, seq_len)
        valid = mask.float()
        is_img = (input_ids == int(img_tok_id)) & (valid > 0.0)
        has_img = is_img.any(dim=1)
        last_img_pos = torch.where(
            is_img,
            pos_idx,
            torch.full_like(pos_idx, -1),
        ).max(dim=1, keepdim=True).values
        # Modification instruction tokens sit strictly after the <|image|> span and have cross-attended to it.
        is_post_txt = (pos_idx > last_img_pos) & (valid > 0.0) & (~is_img)

        img_m = is_img.float().unsqueeze(-1)
        txt_m = is_post_txt.float().unsqueeze(-1)
        img_cnt = img_m.sum(dim=1)
        txt_cnt = txt_m.sum(dim=1)

        v_img = F.normalize((hidden * img_m).sum(dim=1) / img_cnt.clamp(min=1.0), p=2, dim=-1)
        v_txt = F.normalize((hidden * txt_m).sum(dim=1) / txt_cnt.clamp(min=1.0), p=2, dim=-1)
        all_m = valid.unsqueeze(-1)
        v_all = F.normalize((hidden * all_m).sum(dim=1) / all_m.sum(dim=1).clamp(min=1e-9), p=2, dim=-1)

        both = has_img.unsqueeze(-1) & (txt_cnt > 0.0)
        only_img = has_img.unsqueeze(-1) & (txt_cnt <= 0.0)
        fused = torch.where(
            both,
            (1.0 - w) * v_img + w * v_txt,
            torch.where(only_img, v_img, v_all),
        )
        emb = F.normalize(fused, p=2, dim=-1)
        return [[float(x) for x in row] for row in emb.cpu().tolist()]

    def encode_composed(
        self,
        image_bytes: bytes,
        text: str,
        *,
        text_weight: float | None = None,
    ) -> list[float]:
        """Encode an interleaved reference image + modification query (<|image|> text) with modality-balanced pooling."""
        if not self.load_vision:
            raise ValueError("Vision encoder was disabled (load_vision=False).")
        self._ensure_loaded()
        try:
            from PIL import Image  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("Pillow (PIL) is required for composed image encoding.") from exc
        torch = self._torch
        img_tok = getattr(self._processor, "image_token", "<|image|>")
        clean_t = str(text or "").strip()
        prompt = (
            f"task: search result | query: {img_tok} {clean_t}"
            if clean_t
            else f"task: search result | query: {img_tok}"
        )
        pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        inputs = self._processor(
            text=[prompt],
            images=[[pil_img]],
            padding=True,
            truncation=True,
            max_length=max(768, self.max_length),
            return_tensors="pt",
        )
        inputs = {k: v.to(self._device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self._model(**inputs)
        vec = self._pool_composed_output(outputs, inputs, text_weight=text_weight)[0]
        del inputs, outputs
        if self._device == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()
        return vec


class TransformersEmbeddingBackend:
    """Lazy-imported offline/local HuggingFace embedding adapter (MPS/CUDA/CPU)."""

    def __init__(
        self,
        model_id: str,
        *,
        device: str = "auto",
        pooling: str = "auto",
        batch_size: int = 32,
        max_length: int = 512,
        local_files_only: bool = False,
        query_instruction: str = "",
    ) -> None:
        if not model_id.strip():
            raise ValueError("Transformers model_id is required.")
        self.model_id = model_id.strip()
        self.requested_device = device
        self.pooling = pooling
        self.batch_size = max(1, int(batch_size))
        self.max_length = max(8, int(max_length))
        self.local_files_only = bool(local_files_only)
        self.query_instruction = query_instruction
        self._torch: Any = None
        self._tokenizer: Any = None
        self._model: Any = None
        self._device: str = "cpu"

    def _effective_pooling(self) -> str:
        if self.pooling != "auto":
            return self.pooling
        lowered = self.model_id.casefold()
        if "bge" in lowered:
            return "cls"
        if "qwen" in lowered:
            return "last_token"
        return "mean"

    def _format_texts(self, texts: Sequence[str], *, is_query: bool) -> list[str]:
        if not is_query:
            return [str(t) for t in texts]
        instr = self.query_instruction.strip()
        if not instr and self._effective_pooling() == "last_token" and "qwen" in self.model_id.casefold():
            instr = "Retrieve CMF specimens matching the affective material description"
        if not instr:
            return [str(t) for t in texts]
        return [f"Instruct: {instr}\nQuery: {t}" for t in texts]

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            import torch  # type: ignore[import-not-found]
            import transformers  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "TransformersEmbeddingBackend requires optional dependencies (torch, transformers). "
                "Install/run inside an external Python env while keeping core cmf stdlib-only."
            ) from exc

        if self.requested_device == "auto":
            if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                device = "mps"
            elif torch.cuda.is_available():
                device = "cuda"
            else:
                device = "cpu"
        else:
            device = self.requested_device

        dtype = torch.bfloat16 if device in ("mps", "cuda") else torch.float32
        pooling_mode = self._effective_pooling()
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            self.model_id,
            local_files_only=self.local_files_only,
        )
        if pooling_mode == "last_token" and tokenizer.pad_token is None and tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        try:
            model = transformers.AutoModel.from_pretrained(
                self.model_id,
                dtype=dtype,
                local_files_only=self.local_files_only,
            )
        except TypeError:
            model = transformers.AutoModel.from_pretrained(
                self.model_id,
                torch_dtype=dtype,
                local_files_only=self.local_files_only,
            )
        if hasattr(model, "config") and hasattr(model.config, "use_cache"):
            model.config.use_cache = False
        model.to(device)
        model.eval()

        self._torch = torch
        self._tokenizer = tokenizer
        self._model = model
        self._device = device

    def _pool(self, outputs: Any, inputs: Mapping[str, Any]) -> list[list[float]]:
        torch = self._torch
        hidden = outputs.last_hidden_state
        mode = self._effective_pooling()
        if mode == "cls":
            emb = hidden[:, 0]
        elif mode == "last_token":
            mask = inputs.get("attention_mask")
            if mask is not None and getattr(self._tokenizer, "padding_side", "right") == "left":
                emb = hidden[:, -1]
            elif mask is not None:
                seq_lengths = mask.sum(dim=1) - 1
                batch_idx = torch.arange(hidden.shape[0], device=hidden.device)
                emb = hidden[batch_idx, seq_lengths.clamp(min=0)]
            else:
                emb = hidden[:, -1]
        else:
            mask = inputs.get("attention_mask")
            if mask is not None:
                expanded = mask.unsqueeze(-1).expand(hidden.size()).float()
                emb = (hidden.float() * expanded).sum(dim=1) / expanded.sum(dim=1).clamp(min=1e-9)
            else:
                emb = hidden.float().mean(dim=1)
        emb = torch.nn.functional.normalize(emb.float(), p=2, dim=-1)
        return [[float(x) for x in row] for row in emb.cpu().tolist()]

    def encode_texts(self, texts: Sequence[str], *, is_query: bool = False) -> list[list[float]]:
        if not texts:
            return []
        self._ensure_loaded()
        torch = self._torch
        formatted = self._format_texts(texts, is_query=is_query)
        order = sorted(range(len(formatted)), key=lambda idx: len(formatted[idx]))
        results: list[list[float]] = [[] for _ in formatted]
        for start in range(0, len(order), self.batch_size):
            batch_idx = order[start : start + self.batch_size]
            batch = [formatted[i] for i in batch_idx]
            inputs = self._tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            inputs = {k: v.to(self._device) for k, v in inputs.items()}
            with torch.no_grad():
                outputs = self._model(**inputs)
            for orig_i, vec in zip(batch_idx, self._pool(outputs, inputs)):
                results[orig_i] = vec
        return results

    def encode_query(self, query: str) -> list[float]:
        return self.encode_texts([query], is_query=True)[0]


def _hf_token_present() -> bool:
    if any(os.environ.get(key, "").strip() for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")):
        return True
    token_file = Path.home() / ".cache" / "huggingface" / "token"
    return token_file.is_file() and token_file.stat().st_size > 0


def check_environment(*, ollama_url: str = "http://127.0.0.1:11434") -> dict[str, object]:
    """Inspect local ML/Ollama readiness safely without downloading models or exposing secrets."""
    torch_spec = importlib.util.find_spec("torch")
    transformers_spec = importlib.util.find_spec("transformers")
    pil_spec = importlib.util.find_spec("PIL")

    mps_available: bool | None = None
    if torch_spec is not None:
        try:
            import torch  # type: ignore[import-not-found]

            mps_available = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
        except Exception:
            mps_available = False

    ollama_reachable = False
    ollama_models: list[str] = []
    try:
        opener = build_opener(ProxyHandler({}))
        with opener.open(f"{ollama_url.rstrip('/')}/api/tags", timeout=1.5) as resp:
            if resp.status == 200:
                ollama_reachable = True
                data = json.loads(resp.read().decode("utf-8"))
                ollama_models = [str(m.get("name", "")) for m in data.get("models", ()) if m.get("name")]
    except Exception:
        ollama_reachable = False

    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "torch_installed": torch_spec is not None,
        "mps_available": mps_available,
        "transformers_installed": transformers_spec is not None,
        "pillow_installed": pil_spec is not None,
        "hf_token_present": _hf_token_present(),
        "ollama_reachable": ollama_reachable,
        "ollama_models": ollama_models,
        "default_cache_dir": str(DEFAULT_EMBEDDING_CACHE_DIR),
    }


def _specimen_document_text(card: EvidenceCard, *, include_metadata: bool = False) -> str:
    base = f"{card.name}: {card.affective_text}".strip()
    if include_metadata:
        meta = card.metadata_text()
        if meta:
            return f"{base} | {meta}"
    return base


def _validate_matryoshka_dims(full_dim: int, matryoshka_dims: Sequence[int] | None) -> tuple[int, ...]:
    if not matryoshka_dims:
        return ()
    return tuple(sorted({int(d) for d in matryoshka_dims if 0 < int(d) <= full_dim}))


def build_index_from_catalog(
    *,
    backend_name: str,
    model: str,
    modality: str,
    catalog_dir: Path,
    workbook_path: Path | None,
    include_metadata: bool = False,
    local_files_only: bool = False,
    batch_size: int = 32,
    device: str = "auto",
    lora_path: Path | None = None,
    max_length: int = 512,
) -> CachedEmbeddingIndex:
    """Encode 2025 CMF catalog specimens into a CachedEmbeddingIndex."""
    if modality not in SUPPORTED_MODALITIES:
        raise ValueError(f"Unsupported modality: {modality}")
    cards = load_evidence_cards(catalog_dir, workbook_path=workbook_path)
    vectors: dict[str, list[float]] = {}

    if backend_name == "ollama":
        ollama = OllamaEmbeddingBackend(model=model)
        sids = sorted(cards)
        if modality == "text":
            docs = [_specimen_document_text(cards[sid], include_metadata=include_metadata) for sid in sids]
            vectors = dict(zip(sids, ollama.encode_texts(docs, is_query=False, batch_size=batch_size)))
        else:
            if workbook_path is None:
                raise ValueError("Ollama image/multimodal indexing requires a verified workbook (.xlsx).")
            for sid in sids:
                card = cards[sid]
                if card.image_ref is None:
                    continue
                img_bytes = read_image_bytes(workbook_path, card.image_ref.target)
                caption = (
                    _specimen_document_text(card, include_metadata=include_metadata)
                    if modality == "multimodal"
                    else ""
                )
                vectors[sid] = ollama.encode_image_bytes(img_bytes, caption=caption)
    elif backend_name == "transformers":
        if modality != "text":
            raise ValueError("TransformersEmbeddingBackend supports --modality text.")
        tf_backend = TransformersEmbeddingBackend(
            model_id=model,
            device=device,
            local_files_only=local_files_only,
            batch_size=batch_size,
        )
        sids = sorted(cards)
        docs = [_specimen_document_text(cards[sid], include_metadata=include_metadata) for sid in sids]
        encoded = tf_backend.encode_texts(docs, is_query=False)
        vectors = dict(zip(sids, encoded))
    elif backend_name == "visual_cmf":
        if modality != "image":
            raise ValueError("CMFVisualFeatureBackend supports --modality image.")
        if workbook_path is None:
            raise ValueError("visual_cmf indexing requires a verified workbook (.xlsx).")
        visual = CMFVisualFeatureBackend()
        for sid in sorted(cards):
            card = cards[sid]
            if card.image_ref is None:
                continue
            img_bytes = read_image_bytes(workbook_path, card.image_ref.target)
            vectors[sid] = visual.encode_image_bytes(img_bytes)
    elif backend_name == "embeddinggemma2":
        gemma = EmbeddingGemma2Backend(
            model_id=model.removeprefix("hf:").split("+", 1)[0].strip(),
            device=device,
            load_vision=(modality in ("image", "multimodal")),
            load_audio=False,
            local_files_only=local_files_only,
            batch_size=batch_size,
            max_length=max_length,
            lora_path=lora_path,
        )
        sids = sorted(cards)
        if modality == "text":
            docs = [_specimen_document_text(cards[sid], include_metadata=include_metadata) for sid in sids]
            vectors = dict(zip(sids, gemma.encode_texts(docs, is_query=False)))
        else:
            if workbook_path is None:
                raise ValueError("Image/multimodal indexing requires a verified workbook (.xlsx).")
            img_sids: list[str] = []
            img_pairs: list[tuple[bytes, str]] = []
            for sid in sids:
                card = cards[sid]
                if card.image_ref is None:
                    continue
                img_bytes = read_image_bytes(workbook_path, card.image_ref.target)
                caption = (
                    _specimen_document_text(card, include_metadata=include_metadata)
                    if modality == "multimodal"
                    else ""
                )
                img_sids.append(sid)
                img_pairs.append((img_bytes, caption))
            encoded_imgs = gemma.encode_images(img_pairs, batch_size=min(8, max(1, batch_size)))
            vectors = dict(zip(img_sids, encoded_imgs))
    else:
        raise ValueError(f"Unsupported backend: {backend_name}")

    if not vectors:
        raise ValueError("No specimen embeddings were generated.")
    dim = len(next(iter(vectors.values())))
    return CachedEmbeddingIndex(
        model_id=model,
        backend=backend_name,
        modality=modality,
        dim=dim,
        vectors=vectors,
        created_at=_utc_now(),
        engine_version=git_head_short() or "local",
    )


def fuse_embedding_indices(
    text_index: CachedEmbeddingIndex,
    image_index: CachedEmbeddingIndex,
    *,
    text_weight: float = 0.7,
) -> CachedEmbeddingIndex:
    """Fuse aligned text and visual CachedEmbeddingIndex vectors via weighted L2 concatenation."""
    tw = max(0.05, min(0.95, float(text_weight)))
    w_t = math.sqrt(tw)
    w_v = math.sqrt(1.0 - tw)
    common_ids = sorted(set(text_index.vectors) & set(image_index.vectors))
    if not common_ids:
        raise ValueError("Cannot fuse indices with zero overlapping specimen IDs.")
    fused: dict[str, list[float]] = {}
    for sid in common_ids:
        tv = l2_normalize(text_index.vectors[sid])
        iv = l2_normalize(image_index.vectors[sid])
        fused[sid] = l2_normalize([*(x * w_t for x in tv), *(x * w_v for x in iv)])
    dim = len(next(iter(fused.values())))
    return CachedEmbeddingIndex(
        model_id=f"{text_index.model_id}+{image_index.model_id}",
        backend="multimodal_fusion",
        modality="multimodal",
        dim=dim,
        vectors=fused,
        dataset_hash=text_index.dataset_hash or image_index.dataset_hash,
        created_at=_utc_now(),
        engine_version=git_head_short() or "local",
    )


def _mean_metric_dicts(rows: Sequence[Mapping[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    keys = tuple(rows[0].keys())
    return {k: round(sum(float(r[k]) for r in rows) / len(rows), 4) for k in keys}


def evaluate_dense_lopo(
    responses: Sequence[tuple[str, str, str]],
    specimen_sets: Mapping[str, str],
    *,
    doc_vectors: Mapping[str, Sequence[float]],
    query_vectors: Mapping[str, Sequence[float]] | None = None,
    k_rrf: int = 60,
    model_id: str = "dense",
    matryoshka_dims: Sequence[int] | None = None,
) -> dict[str, object]:
    """Evaluate participant-held-out within-set LOPO retrieval across BM25, dense, RRF, and optional MRL slices."""
    if not responses:
        raise ValueError("LOPO requires non-empty responses.")
    q_vecs = query_vectors if query_vectors is not None else doc_vectors
    by_participant: dict[str, list[tuple[str, str]]] = {}
    spec_total_sums: dict[str, list[float]] = {}
    dim = len(next(iter(doc_vectors.values()))) if doc_vectors else 0
    if dim <= 0:
        raise ValueError("doc_vectors must contain non-empty embeddings.")

    mrl_dims = _validate_matryoshka_dims(dim, matryoshka_dims)

    for participant, specimen, text in responses:
        if specimen not in specimen_sets:
            raise ValueError(f"Specimen {specimen} missing from specimen_sets.")
        if text not in doc_vectors or text not in q_vecs:
            raise ValueError("Missing dense embedding for a response text.")
        by_participant.setdefault(participant, []).append((specimen, text))
        dvec = doc_vectors[text]
        acc = spec_total_sums.get(specimen)
        if acc is None:
            spec_total_sums[specimen] = [float(x) for x in dvec]
        else:
            for idx, val in enumerate(dvec):
                acc[idx] += float(val)

    if len(by_participant) < 2:
        raise ValueError("LOPO requires responses from at least two participants.")

    all_documents: dict[str, list[str]] = {}
    for specimen, _, text in responses:
        all_documents.setdefault(specimen, []).append(text)
    specimens_by_set: dict[str, list[str]] = {}
    for specimen, set_id in specimen_sets.items():
        if specimen in spec_total_sums:
            specimens_by_set.setdefault(set_id, []).append(specimen)
    for set_id in specimens_by_set:
        specimens_by_set[set_id].sort()

    mrl_methods = tuple(
        name
        for d in mrl_dims
        for name in (f"dense_{d}d", f"rrf_{d}d")
    )
    methods = ("bm25_raw", "dense", "rrf_bm25_dense", *mrl_methods)
    micro_rows: dict[str, list[dict[str, float]]] = {m: [] for m in methods}
    by_set_part: dict[str, dict[str, dict[str, list[dict[str, float]]]]] = {}
    participant_order = sorted(by_participant)

    # Pre-index participant -> specimen -> summed vector for O(1) leave-one-participant-out centroid
    part_spec_sums: dict[str, dict[str, list[float]]] = {}
    for participant, items in by_participant.items():
        smap: dict[str, list[float]] = {}
        for specimen, text in items:
            dvec = doc_vectors[text]
            cur = smap.get(specimen)
            if cur is None:
                smap[specimen] = [float(x) for x in dvec]
            else:
                for idx, val in enumerate(dvec):
                    cur[idx] += float(val)
        part_spec_sums[participant] = smap

    for participant in participant_order:
        part_items = by_participant[participant]
        part_smap = part_spec_sums[participant]
        part_by_spec: dict[str, list[str]] = {}
        for specimen, text in part_items:
            part_by_spec.setdefault(specimen, []).append(text)

        bm25_indices: dict[str, RetrievalIndex] = {}
        centroid_by_set: dict[str, dict[str, list[float]]] = {}

        for target, query in part_items:
            set_id = specimen_sets[target]
            if set_id not in bm25_indices:
                bm25_docs: dict[str, str] = {}
                centroids: dict[str, list[float]] = {}
                for sid in specimens_by_set[set_id]:
                    if sid in part_by_spec:
                        rem_texts = [
                            t
                            for p_other, o_items in by_participant.items()
                            if p_other != participant
                            for s_other, t in o_items
                            if s_other == sid
                        ]
                        bm25_docs[sid] = "\n".join(rem_texts)
                    else:
                        bm25_docs[sid] = "\n".join(all_documents.get(sid, ()))
                    total = spec_total_sums[sid]
                    sub = part_smap.get(sid)
                    if sub is not None:
                        diff = [t_v - s_v for t_v, s_v in zip(total, sub)]
                    else:
                        diff = list(total)
                    centroids[sid] = l2_normalize(diff)
                bm25_indices[set_id] = RetrievalIndex(bm25_docs)
                centroid_by_set[set_id] = centroids

            bm25_ranking = bm25_indices[set_id].rank(query, expand=False)
            raw_q = q_vecs[query]
            q_vec = l2_normalize(raw_q)
            dense_scores = []
            for sid in specimens_by_set[set_id]:
                c_vec = centroid_by_set[set_id][sid]
                sim = sum(a * b for a, b in zip(q_vec, c_vec))
                dense_scores.append((sid, sim))
            dense_ranking = sorted(dense_scores, key=lambda item: (-item[1], item[0]))
            rrf_input_dense = [(sid, score + 2.0) for sid, score in dense_ranking]
            rrf_ranking = reciprocal_rank_fusion(
                {"bm25": bm25_ranking, "dense": rrf_input_dense}, k=k_rrf
            )
            rankings: dict[str, list[tuple[str, float]]] = {
                "bm25_raw": bm25_ranking,
                "dense": dense_ranking,
                "rrf_bm25_dense": rrf_ranking,
            }
            if mrl_dims:
                for d in mrl_dims:
                    qd = l2_normalize(raw_q[:d])
                    d_scores = []
                    for sid in specimens_by_set[set_id]:
                        # Note: slice unnormalized sum diff (computed from centroid * norm; since all members had same prefix scale before full L2, slicing sum is exact!)
                        total_d = spec_total_sums[sid][:d]
                        sub = part_smap.get(sid)
                        diff_d = [total_d[i] - sub[i] for i in range(d)] if sub is not None else total_d
                        cd = l2_normalize(diff_d)
                        d_scores.append((sid, sum(qd[i] * cd[i] for i in range(d))))
                    dr = sorted(d_scores, key=lambda item: (-item[1], item[0]))
                    rrf_in = [(sid, sc + 2.0) for sid, sc in dr]
                    rankings[f"dense_{d}d"] = dr
                    rankings[f"rrf_{d}d"] = reciprocal_rank_fusion({"bm25": bm25_ranking, "dense": rrf_in}, k=k_rrf)

            bucket = by_set_part.setdefault(set_id, {}).setdefault(
                participant, {m: [] for m in methods}
            )
            for method in methods:
                row = rank_metrics(rankings[method], target)
                micro_rows[method].append(row)
                bucket[method].append(row)

    by_set_summary: dict[str, dict[str, object]] = {}
    for set_id in sorted(by_set_part):
        part_map = by_set_part[set_id]
        set_entry: dict[str, object] = {
            "participants": len(part_map),
            "queries": sum(len(part_map[p]["bm25_raw"]) for p in part_map),
        }
        for method in methods:
            part_means = [_mean_metric_dicts(part_map[p][method]) for p in sorted(part_map)]
            set_entry[method] = _mean_metric_dicts(part_means)
        by_set_summary[set_id] = set_entry

    set_macro = {
        method: _mean_metric_dicts(
            [by_set_summary[s][method] for s in sorted(by_set_summary)]  # type: ignore[misc]
        )
        for method in methods
    }
    query_micro = {method: _mean_metric_dicts(micro_rows[method]) for method in methods}

    out: dict[str, object] = {
        "scope": "within-set",
        "model_id": model_id,
        "dim": dim,
        "k_rrf": k_rrf,
        "participants": len(participant_order),
        "queries": len(responses),
        "sets": len(by_set_summary),
        "set_macro": set_macro,
        "query_micro": query_micro,
        "by_set": by_set_summary,
    }
    if mrl_dims:
        out["matryoshka"] = {
            str(d): {
                "dense": set_macro[f"dense_{d}d"],
                "rrf": set_macro[f"rrf_{d}d"],
            }
            for d in mrl_dims
        }
    return out


def _clean_facet_label(raw: object) -> str:
    txt = str(raw or "").strip()
    if not txt or txt in ("-", "N/A", "none", "None"):
        return ""
    return txt.split("/", 1)[0].split(",", 1)[0].strip()


def evaluate_multimodal_catalog(
    cards: Mapping[str, EvidenceCard],
    *,
    image_indices: Mapping[str, CachedEmbeddingIndex],
    text_query_vectors: Mapping[str, Sequence[float]] | None = None,
    cross_modal_index_key: str | None = None,
    matryoshka_dims: Sequence[int] = (128, 256, 512, 768),
    vision_facets: Sequence[str] = ("소재유형", "색상유형", "외관느낌", "카테고리"),
) -> dict[str, Any]:
    """Benchmark 182-cluster pure vision purity, cross-modal text->photo retrieval, twin recovery, and footprint."""
    cluster_members: dict[str, list[str]] = {}
    for sid in sorted(cards):
        cid = cards[sid].physical_cluster_id or sid
        cluster_members.setdefault(cid, []).append(sid)

    cluster_reps = sorted(members[0] for members in cluster_members.values())
    duplicate_clusters = [sorted(m) for m in cluster_members.values() if len(m) > 1]

    # Benchmark 1: Pure vision k-NN facet purity (leave-one-cluster-out, zero text)
    vision_knn: dict[str, Any] = {}
    for label, idx in image_indices.items():
        dims_to_run = (idx.dim,) if idx.dim <= 128 else tuple(
            sorted({d for d in (*matryoshka_dims, idx.dim) if 0 < d <= idx.dim})
        )
        rep_sids = [sid for sid in cluster_reps if sid in idx.vectors]
        dim_reports: dict[str, Any] = {}
        for d in dims_to_run:
            norm_vecs = {sid: truncate_matryoshka(idx.vectors[sid], d) for sid in rep_sids}
            facet_out: dict[str, Any] = {}
            macro_top1: list[float] = []
            macro_p5: list[float] = []
            macro_mrr: list[float] = []
            for facet in vision_facets:
                labeled: list[tuple[str, str]] = []
                counts: dict[str, int] = {}
                for sid in rep_sids:
                    lbl = _clean_facet_label(cards[sid].observed_facets().get(facet, ""))
                    if lbl:
                        labeled.append((sid, lbl))
                        counts[lbl] = counts.get(lbl, 0) + 1
                if len(labeled) < 5:
                    continue
                maj_baseline = max(counts.values()) / len(labeled)
                top1_hits = 0
                p5_sum = 0.0
                mrr_sum = 0.0
                for q_idx, (q_sid, q_lbl) in enumerate(labeled):
                    qv = norm_vecs[q_sid]
                    sims = []
                    for o_idx, (o_sid, o_lbl) in enumerate(labeled):
                        if o_idx == q_idx:
                            continue
                        ov = norm_vecs[o_sid]
                        sims.append((sum(a * b for a, b in zip(qv, ov)), o_lbl, o_sid))
                    sims.sort(key=lambda item: (-item[0], item[2]))
                    if sims and sims[0][1] == q_lbl:
                        top1_hits += 1
                    top5 = sims[:5]
                    if top5:
                        p5_sum += sum(1 for _, lbl, _ in top5 if lbl == q_lbl) / len(top5)
                    for rank_i, (_, lbl, _) in enumerate(sims, 1):
                        if lbl == q_lbl:
                            mrr_sum += 1.0 / rank_i
                            break
                n_lbl = len(labeled)
                t1 = round(top1_hits / n_lbl, 4)
                p5 = round(p5_sum / n_lbl, 4)
                mrr = round(mrr_sum / n_lbl, 4)
                facet_out[facet] = {
                    "clusters": n_lbl,
                    "classes": len(counts),
                    "majority_baseline": round(maj_baseline, 4),
                    "top1": t1,
                    "p_at_5": p5,
                    "mrr": mrr,
                }
                macro_top1.append(t1)
                macro_p5.append(p5)
                macro_mrr.append(mrr)
            dim_reports[str(d)] = {
                "facets": facet_out,
                "macro": {
                    "top1": round(sum(macro_top1) / max(1, len(macro_top1)), 4),
                    "p_at_5": round(sum(macro_p5) / max(1, len(macro_p5)), 4),
                    "mrr": round(sum(macro_mrr) / max(1, len(macro_mrr)), 4),
                },
            }
        vision_knn[label] = {
            "model_id": idx.model_id,
            "backend": idx.backend,
            "full_dim": idx.dim,
            "clusters": len(rep_sids),
            "by_dim": dim_reports,
        }

    # Benchmark 2: Zero-shot Cross-Modal Retrieval (Korean affective text -> pure photo index)
    cross_modal: dict[str, Any] | None = None
    target_key = cross_modal_index_key or next(
        (k for k, v in image_indices.items() if "embeddinggemma" in v.model_id.casefold() or v.dim >= 256),
        None,
    )
    if target_key and target_key in image_indices and text_query_vectors:
        img_idx = image_indices[target_key]
        eval_sids = []
        for sid in cluster_reps:
            if sid not in img_idx.vectors:
                continue
            q_vec = text_query_vectors.get(sid) or text_query_vectors.get(cards[sid].affective_text)
            if q_vec is not None:
                eval_sids.append((sid, q_vec))
        if eval_sids:
            q_dim = len(eval_sids[0][1])
            max_shared = min(q_dim, img_idx.dim)
            cm_dims = tuple(sorted({d for d in (*matryoshka_dims, max_shared) if 0 < d <= max_shared}))
            n_pool = len(eval_sids)
            by_dim_cm: dict[str, Any] = {}
            for d in cm_dims:
                q_sliced = {sid: truncate_matryoshka(qv, d) for sid, qv in eval_sids}
                i_sliced = {sid: truncate_matryoshka(img_idx.vectors[sid], d) for sid, _ in eval_sids}
                ranks: list[int] = []
                for q_sid, _ in eval_sids:
                    qv = q_sliced[q_sid]
                    ranked = sorted(
                        ((c_sid, sum(a * b for a, b in zip(qv, i_sliced[c_sid]))) for c_sid, _ in eval_sids),
                        key=lambda item: (-item[1], item[0]),
                    )
                    pos = next(r_i for r_i, (c_sid, _) in enumerate(ranked, 1) if c_sid == q_sid)
                    ranks.append(pos)
                by_dim_cm[str(d)] = {
                    "recall1": round(sum(r <= 1 for r in ranks) / n_pool, 4),
                    "recall5": round(sum(r <= 5 for r in ranks) / n_pool, 4),
                    "recall10": round(sum(r <= 10 for r in ranks) / n_pool, 4),
                    "recall20": round(sum(r <= 20 for r in ranks) / n_pool, 4),
                    "mrr": round(sum(1.0 / r for r in ranks) / n_pool, 4),
                    "mean_rank": round(sum(ranks) / n_pool, 2),
                    "median_rank": float(median(ranks)),
                }
            cross_modal = {
                "image_index": target_key,
                "model_id": img_idx.model_id,
                "clusters": n_pool,
                "random_baseline": {
                    "recall1": round(1.0 / n_pool, 4),
                    "recall5": round(min(1.0, 5.0 / n_pool), 4),
                    "recall10": round(min(1.0, 10.0 / n_pool), 4),
                    "recall20": round(min(1.0, 20.0 / n_pool), 4),
                    "median_rank": round((n_pool + 1) / 2.0, 1),
                },
                "by_dim": by_dim_cm,
            }

    # Benchmark 3: Duplicate Physical-Specimen Recovery (8 twin pairs, full 190 pool)
    duplicate_recovery: dict[str, Any] = {}
    twin_pairs = [sid for grp in duplicate_clusters for sid in grp]
    for label, idx in image_indices.items():
        all_sids = sorted(sid for sid in cards if sid in idx.vectors)
        norm_all = {sid: l2_normalize(idx.vectors[sid]) for sid in all_sids}
        hits1 = 0
        hits5 = 0
        total_q = 0
        for q_sid in twin_pairs:
            if q_sid not in norm_all:
                continue
            cid = cards[q_sid].physical_cluster_id or q_sid
            siblings = {o for o in cluster_members.get(cid, ()) if o != q_sid and o in norm_all}
            if not siblings:
                continue
            total_q += 1
            qv = norm_all[q_sid]
            ranked = sorted(
                ((o_sid, sum(a * b for a, b in zip(qv, norm_all[o_sid]))) for o_sid in all_sids if o_sid != q_sid),
                key=lambda item: (-item[1], item[0]),
            )
            if ranked and ranked[0][0] in siblings:
                hits1 += 1
            if any(sid in siblings for sid, _ in ranked[:5]):
                hits5 += 1
        duplicate_recovery[label] = {
            "queries": total_q,
            "duplicate_clusters": len(duplicate_clusters),
            "twin_top1": round(hits1 / max(1, total_q), 4),
            "twin_top5": round(hits5 / max(1, total_q), 4),
        }

    # Benchmark 4: Storage & latency footprint (pure Python cosine sweep over 182 clusters)
    footprint: dict[str, Any] = {}
    for label, idx in image_indices.items():
        probe_sid = cluster_reps[0] if cluster_reps[0] in idx.vectors else next(iter(idx.vectors))
        probe_vec = idx.vectors[probe_sid]
        sample_dims = (idx.dim,) if idx.dim <= 128 else tuple(sorted({d for d in (128, 256, idx.dim) if d <= idx.dim}))
        for d in sample_dims:
            key = label if d == idx.dim else f"{label}_{d}d"
            q_sub = truncate_matryoshka(probe_vec, d)
            pool = {sid: truncate_matryoshka(idx.vectors[sid], d) for sid in cluster_reps if sid in idx.vectors}
            timings: list[float] = []
            for _ in range(25):
                t0 = time.perf_counter()
                _ = sorted(
                    ((sid, sum(a * b for a, b in zip(q_sub, vec))) for sid, vec in pool.items()),
                    key=lambda item: (-item[1], item[0]),
                )
                timings.append((time.perf_counter() - t0) * 1000.0)
            footprint[key] = {
                "dim": d,
                "bytes_per_specimen_f32": d * 4,
                "catalog_182_kb_f32": round((len(pool) * d * 4) / 1024.0, 2),
                "median_rank_ms": round(median(timings), 3),
            }

    return {
        "clusters_total": len(cluster_reps),
        "specimens_total": len(cards),
        "duplicate_clusters": duplicate_clusters,
        "vision_knn_purity": vision_knn,
        "cross_modal_text_to_photo": cross_modal,
        "duplicate_twin_recovery": duplicate_recovery,
        "footprint": footprint,
    }


def parse_cache_spec(spec: str) -> tuple[str, Path]:
    """Parse `<ranker_name>=<cache_path>` or `<cache_path>` into `(name, Path)`."""
    raw = spec.strip()
    if not raw:
        raise ValueError("Embedding cache specification cannot be empty.")
    if "=" in raw:
        name, _, path_part = raw.partition("=")
        ranker_name = name.strip()
        cache_path = Path(path_part.strip())
    else:
        cache_path = Path(raw)
        ranker_name = cache_path.stem or "dense"
    if not ranker_name:
        raise ValueError(f"Invalid ranker name in cache spec: {spec}")
    return ranker_name, cache_path


def _default_query_encoder(
    model_id: str,
    *,
    ollama_model: str | None = None,
    backend: str = "",
    device: str = "auto",
    local_files_only: bool = True,
    lora_path: Path | None = None,
) -> QueryEncoder:
    if ollama_model and ollama_model.strip():
        return OllamaEmbeddingBackend(model=ollama_model.strip())
    if backend == "multimodal_fusion" and "+" in model_id:
        base_text_model = model_id.split("+", 1)[0].strip()
        return TransformersEmbeddingBackend(
            model_id=base_text_model,
            device=device,
            local_files_only=local_files_only,
        )
    if backend == "transformers":
        return TransformersEmbeddingBackend(
            model_id=model_id,
            device=device,
            local_files_only=local_files_only,
        )
    lowered = model_id.casefold()
    if "embeddinggemma" in lowered or lowered.startswith("hf:"):
        clean_id = model_id.removeprefix("hf:").split("+", 1)[0].strip()
        return EmbeddingGemma2Backend(
            model_id=clean_id,
            device=device,
            load_vision=True,
            load_audio=False,
            local_files_only=local_files_only,
            max_length=512,
            lora_path=lora_path,
        )
    return OllamaEmbeddingBackend(model=model_id)


def register_cached_ranker_details(
    engine: Any,
    spec: str,
    *,
    ollama_model: str | None = None,
    ollama_url: str = "http://127.0.0.1:11434",
    matryoshka_dim: int | None = None,
    encoder: QueryEncoder | None = None,
    device: str = "auto",
    local_files_only: bool = True,
    lora_path: Path | None = None,
) -> tuple[str, CachedEmbeddingIndex, QueryEncoder]:
    """Load an outside-repo CachedEmbeddingIndex, register it, and return (name, index, encoder)."""
    name, cache_path = parse_cache_spec(spec)
    index = CachedEmbeddingIndex.load(cache_path)
    if encoder is None:
        if ollama_model and ollama_model.strip():
            encoder = OllamaEmbeddingBackend(model=ollama_model.strip(), base_url=ollama_url)
        else:
            encoder = _default_query_encoder(
                index.model_id,
                backend=index.backend,
                device=device,
                local_files_only=local_files_only,
                lora_path=lora_path,
            )
            if isinstance(encoder, OllamaEmbeddingBackend):
                encoder = OllamaEmbeddingBackend(model=index.model_id, base_url=ollama_url)
    ranker = build_embedding_ranker(index, encoder, matryoshka_dim=matryoshka_dim)
    engine.register_ranker(name, ranker)
    return name, index, encoder


def register_cached_ranker(
    engine: Any,
    spec: str,
    *,
    ollama_model: str | None = None,
    ollama_url: str = "http://127.0.0.1:11434",
    matryoshka_dim: int | None = None,
    encoder: QueryEncoder | None = None,
    device: str = "auto",
    local_files_only: bool = True,
    lora_path: Path | None = None,
) -> str:
    """Load an outside-repo CachedEmbeddingIndex and register it on `CMFSearchEngine`."""
    name, _, _ = register_cached_ranker_details(
        engine,
        spec,
        ollama_model=ollama_model,
        ollama_url=ollama_url,
        matryoshka_dim=matryoshka_dim,
        encoder=encoder,
        device=device,
        local_files_only=local_files_only,
        lora_path=lora_path,
    )
    return name


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    check_p = sub.add_parser("check", help="Check local Python ML, MPS, and Ollama readiness")
    check_p.add_argument("--ollama-url", default="http://127.0.0.1:11434")

    idx_p = sub.add_parser("index", help="Build and save an outside-repo specimen embedding cache")
    idx_p.add_argument("--backend", choices=("ollama", "transformers", "visual_cmf", "embeddinggemma2"), required=True)
    idx_p.add_argument("--model", default="cmf-visual-64d", help="Ollama tag, HF model ID, or visual descriptor tag")
    idx_p.add_argument("--modality", choices=SUPPORTED_MODALITIES, default="text")
    idx_p.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    idx_p.add_argument("--workbook", type=Path)
    idx_p.add_argument("--no-workbook", action="store_true")
    idx_p.add_argument("--include-metadata", action="store_true")
    idx_p.add_argument("--local-files-only", action="store_true")
    idx_p.add_argument("--batch-size", type=int, default=32)
    idx_p.add_argument("--max-length", type=int, default=512)
    idx_p.add_argument("--lora-weights", type=Path)
    idx_p.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    idx_p.add_argument("--out", type=Path, required=True, help="Output cache JSON outside repo")

    fuse_p = sub.add_parser("fuse", help="Fuse outside-repo text and visual CachedEmbeddingIndex files")
    fuse_p.add_argument("--text-cache", type=Path, required=True)
    fuse_p.add_argument("--image-cache", type=Path, required=True)
    fuse_p.add_argument("--text-weight", type=float, default=0.7)
    fuse_p.add_argument("--out", type=Path, required=True)

    lopo_p = sub.add_parser("lopo-eval", help="Evaluate dense vs BM25 within-set LOPO retrieval")
    lopo_p.add_argument("--responses", type=Path, default=DEFAULT_RESPONSES)
    lopo_p.add_argument("--backend", choices=("ollama", "transformers", "embeddinggemma2"), default="transformers")
    lopo_p.add_argument("--model", required=True)
    lopo_p.add_argument("--local-files-only", action="store_true")
    lopo_p.add_argument("--batch-size", type=int, default=32)
    lopo_p.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    lopo_p.add_argument("--matryoshka-dims", default="", help="Comma-separated dims e.g. 128,256,512,768")
    lopo_p.add_argument("--text-cache", type=Path, help="Optional outside-repo text embedding cache")
    lopo_p.add_argument("--out", type=Path, help="Optional outside-repo JSON output")

    mm_p = sub.add_parser("multimodal-audit", help="Run 182-cluster vision k-NN, cross-modal text->photo, duplicate recovery, and footprint audit")
    mm_p.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    mm_p.add_argument("--workbook", type=Path)
    mm_p.add_argument("--no-workbook", action="store_true")
    mm_p.add_argument("--image-cache", action="append", default=[], help="name=path to image CachedEmbeddingIndex")
    mm_p.add_argument("--cross-modal-key", default="", help="Key in --image-cache for cross-modal text->photo eval")
    mm_p.add_argument("--text-query-cache", type=Path, help="Optional CachedEmbeddingIndex or raw query vector cache")
    mm_p.add_argument("--query-backend", choices=("none", "embeddinggemma2", "ollama"), default="none")
    mm_p.add_argument("--query-model", default="google/embeddinggemma-2")
    mm_p.add_argument("--local-files-only", action="store_true")
    mm_p.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    mm_p.add_argument("--out", type=Path, required=True)

    args = parser.parse_args(argv)
    try:
        if args.command == "check":
            print(json.dumps(check_environment(ollama_url=args.ollama_url), ensure_ascii=False, indent=2))
            return 0
        if args.command == "index":
            catalog_dir = args.catalog.expanduser()
            workbook = (
                None
                if args.no_workbook
                else (
                    args.workbook.expanduser()
                    if args.workbook
                    else discover_default_workbook(catalog_dir)
                )
            )
            index = build_index_from_catalog(
                backend_name=args.backend,
                model=args.model,
                modality=args.modality,
                catalog_dir=catalog_dir,
                workbook_path=workbook,
                include_metadata=args.include_metadata,
                local_files_only=args.local_files_only,
                batch_size=args.batch_size,
                device=args.device,
                lora_path=args.lora_weights,
                max_length=args.max_length,
            )
            saved = index.save(args.out)
            print(
                json.dumps(
                    {
                        "saved": str(saved),
                        "model_id": index.model_id,
                        "backend": index.backend,
                        "modality": index.modality,
                        "dim": index.dim,
                        "count": len(index.vectors),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0
        if args.command == "fuse":
            t_idx = CachedEmbeddingIndex.load(args.text_cache)
            i_idx = CachedEmbeddingIndex.load(args.image_cache)
            fused = fuse_embedding_indices(t_idx, i_idx, text_weight=args.text_weight)
            saved = fused.save(args.out)
            print(
                json.dumps(
                    {
                        "saved": str(saved),
                        "model_id": fused.model_id,
                        "backend": fused.backend,
                        "modality": fused.modality,
                        "dim": fused.dim,
                        "count": len(fused.vectors),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0
        if args.command == "lopo-eval":
            resp_path = args.responses.expanduser()
            responses = load_responses(resp_path)
            sets = load_response_sets(resp_path)
            unique_texts = sorted({text for _, _, text in responses})
            doc_vecs: dict[str, list[float]] = {}
            q_vecs: dict[str, list[float]] | None = None

            cache_path = validate_cache_path(args.text_cache) if args.text_cache else None
            if cache_path is not None and cache_path.is_file():
                cached_payload = json.loads(cache_path.read_text(encoding="utf-8"))
                if cached_payload.get("model_id") == args.model:
                    doc_vecs = dict(cached_payload.get("doc_vectors", {}))
                    raw_q = cached_payload.get("query_vectors")
                    q_vecs = dict(raw_q) if isinstance(raw_q, dict) else None

            needs_asym_query = (
                "embeddinggemma" in args.model.casefold()
                or (args.backend == "transformers" and "qwen" in args.model.casefold())
            )
            missing = [t for t in unique_texts if t not in doc_vecs]
            missing_q = [t for t in unique_texts if (q_vecs is None or t not in q_vecs)] if needs_asym_query else []
            if missing or missing_q:
                if args.backend == "ollama":
                    backend_obj: Any = OllamaEmbeddingBackend(model=args.model)
                    if missing:
                        for t, v in zip(missing, backend_obj.encode_texts(missing, is_query=False, batch_size=args.batch_size)):
                            doc_vecs[t] = v
                    if missing_q:
                        if q_vecs is None:
                            q_vecs = {}
                        for t, v in zip(missing_q, backend_obj.encode_texts(missing_q, is_query=True, batch_size=args.batch_size)):
                            q_vecs[t] = v
                elif args.backend == "embeddinggemma2":
                    backend_obj = EmbeddingGemma2Backend(
                        model_id=args.model,
                        device=args.device,
                        load_vision=False,
                        load_audio=False,
                        local_files_only=args.local_files_only,
                        batch_size=args.batch_size,
                    )
                    if missing:
                        for t, v in zip(missing, backend_obj.encode_texts(missing, is_query=False)):
                            doc_vecs[t] = v
                    if missing_q:
                        if q_vecs is None:
                            q_vecs = {}
                        for t, v in zip(missing_q, backend_obj.encode_texts(missing_q, is_query=True)):
                            q_vecs[t] = v
                else:
                    backend_obj = TransformersEmbeddingBackend(
                        model_id=args.model,
                        device=args.device,
                        local_files_only=args.local_files_only,
                        batch_size=args.batch_size,
                    )
                    if missing:
                        for t, v in zip(missing, backend_obj.encode_texts(missing, is_query=False)):
                            doc_vecs[t] = v
                    if missing_q:
                        if q_vecs is None:
                            q_vecs = {}
                        for t, v in zip(missing_q, backend_obj.encode_texts(missing_q, is_query=True)):
                            q_vecs[t] = v
                if cache_path is not None:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    tmp = cache_path.with_suffix(".tmp")
                    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                    with os.fdopen(fd, "w", encoding="utf-8") as handle:
                        json.dump(
                            {
                                "model_id": args.model,
                                "doc_vectors": doc_vecs,
                                "query_vectors": q_vecs,
                            },
                            handle,
                            ensure_ascii=False,
                        )
                    os.replace(tmp, cache_path)

            parsed_mrl = [int(x.strip()) for x in args.matryoshka_dims.split(",") if x.strip()]
            report = evaluate_dense_lopo(
                responses,
                sets,
                doc_vectors=doc_vecs,
                query_vectors=q_vecs,
                model_id=args.model,
                matryoshka_dims=parsed_mrl or None,
            )
            if args.out is not None:
                dest = validate_cache_path(args.out)
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp_out = dest.with_suffix(".tmp")
                fd_out = os.open(tmp_out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                with os.fdopen(fd_out, "w", encoding="utf-8") as handle:
                    json.dump(report, handle, ensure_ascii=False, indent=2)
                os.replace(tmp_out, dest)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0
        if args.command == "multimodal-audit":
            catalog_dir = args.catalog.expanduser()
            workbook = (
                None
                if args.no_workbook
                else (args.workbook.expanduser() if args.workbook else discover_default_workbook(catalog_dir))
            )
            cards = load_evidence_cards(catalog_dir, workbook_path=workbook)
            image_indices: dict[str, CachedEmbeddingIndex] = {}
            for spec in args.image_cache:
                name, path = parse_cache_spec(spec)
                image_indices[name] = CachedEmbeddingIndex.load(path)
            if not image_indices:
                raise ValueError("Provide at least one --image-cache for multimodal-audit.")

            q_vecs_cm: dict[str, list[float]] | None = None
            cluster_reps: dict[str, str] = {}
            for sid in sorted(cards):
                cid = cards[sid].physical_cluster_id or sid
                cluster_reps.setdefault(cid, sid)
            rep_sids = sorted(cluster_reps.values())

            q_cache_path = validate_cache_path(args.text_query_cache) if args.text_query_cache else None
            if q_cache_path is not None and q_cache_path.is_file():
                q_payload = json.loads(q_cache_path.read_text(encoding="utf-8"))
                q_vecs_cm = {str(k): [float(x) for x in v] for k, v in (q_payload.get("vectors") or q_payload.get("query_vectors") or {}).items()}
            elif args.query_backend != "none":
                texts = [cards[sid].affective_text for sid in rep_sids]
                if args.query_backend == "embeddinggemma2":
                    q_enc: Any = EmbeddingGemma2Backend(
                        model_id=args.query_model,
                        device=args.device,
                        load_vision=False,
                        load_audio=False,
                        local_files_only=args.local_files_only,
                    )
                    vecs = q_enc.encode_texts(texts, is_query=True)
                else:
                    q_enc = OllamaEmbeddingBackend(model=args.query_model)
                    vecs = q_enc.encode_texts(texts, is_query=True)
                q_vecs_cm = dict(zip(rep_sids, vecs))
                if q_cache_path is not None:
                    CachedEmbeddingIndex(
                        model_id=args.query_model,
                        backend=args.query_backend,
                        modality="text",
                        dim=len(vecs[0]),
                        vectors=q_vecs_cm,
                    ).save(q_cache_path)

            report = evaluate_multimodal_catalog(
                cards,
                image_indices=image_indices,
                text_query_vectors=q_vecs_cm,
                cross_modal_index_key=args.cross_modal_key.strip() or None,
            )
            dest = validate_cache_path(args.out)
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp_out = dest.with_suffix(".tmp")
            fd_out = os.open(tmp_out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd_out, "w", encoding="utf-8") as handle:
                json.dump(report, handle, ensure_ascii=False, indent=2)
            os.replace(tmp_out, dest)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0
    except (OSError, ValueError, RuntimeError, URLError) as exc:
        parser.exit(1, f"{exc}\n")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
