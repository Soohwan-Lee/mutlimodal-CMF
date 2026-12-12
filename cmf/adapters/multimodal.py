"""Optional multimodal embedding & reranker adapters for M3 benchmark ablations.

All imports at module load time use the Python standard library only. Heavy ML
packages (torch, transformers, pillow) are imported lazily inside EmbeddingGemma2Backend
methods so `cmf` stays 100% functional without external packages.
"""

import argparse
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
from typing import Any, Protocol
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

from cmf.evidence import EvidenceCard, discover_default_workbook, load_evidence_cards
from cmf.retrieval import RankerFn
from cmf.splits import git_head_short
from cmf.workbook import read_image_bytes


DEFAULT_CATALOG = Path.home() / "Desktop" / "CMF-private" / "raw" / "2025"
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
        return index.rank_vector(query_vec, matryoshka_dim=matryoshka_dim)

    return _rank


class OllamaEmbeddingBackend:
    """Stdlib-only client for local Ollama embedding models (loopback proxy-safe)."""

    def __init__(
        self,
        model: str,
        *,
        base_url: str = "http://127.0.0.1:11434",
        timeout: float = 30.0,
    ) -> None:
        if not model.strip():
            raise ValueError("Ollama model name is required.")
        self.model = model.strip()
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)
        self._opener = build_opener(ProxyHandler({}))

    def _post_json(self, path: str, payload: Mapping[str, object]) -> dict[str, Any]:
        req = Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with self._opener.open(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def encode_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Encode one or more strings via /api/embed (with /api/embeddings fallback)."""
        items = [str(t) for t in texts]
        if not items:
            return []
        try:
            data = self._post_json("/api/embed", {"model": self.model, "input": items})
            embeddings = data.get("embeddings")
            if isinstance(embeddings, list) and len(embeddings) == len(items):
                return [l2_normalize(vec) for vec in embeddings]
        except URLError:
            raise
        except Exception:
            pass

        results: list[list[float]] = []
        for text in items:
            data = self._post_json("/api/embeddings", {"model": self.model, "prompt": text})
            vec = data.get("embedding")
            if not isinstance(vec, list):
                raise RuntimeError(
                    f"Ollama server at {self.base_url} did not return valid embeddings for model '{self.model}'."
                )
            results.append(l2_normalize(vec))
        return results

    def encode_query(self, query: str) -> list[float]:
        """Encode a query string using the configured Ollama embedding model."""
        vectors = self.encode_texts([query])
        if not vectors:
            raise RuntimeError("Empty embedding response from Ollama.")
        return vectors[0]


class EmbeddingGemma2Backend:
    """Lazy-imported adapter for google/embeddinggemma-2 with selective Text+Vision loading."""

    def __init__(
        self,
        model_id: str = "google/embeddinggemma-2",
        *,
        device: str = "auto",
        load_vision: bool = True,
        load_audio: bool = False,
        query_prompt_name: str = "query",
        document_prompt_name: str = "document",
    ) -> None:
        self.model_id = model_id
        self.requested_device = device
        self.load_vision = load_vision
        self.load_audio = load_audio
        self.query_prompt_name = query_prompt_name
        self.document_prompt_name = document_prompt_name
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
                "EmbeddingGemma2Backend requires optional dependencies (torch, transformers, pillow). "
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

        dtype = torch.bfloat16 if device in ("mps", "cuda") else torch.float32
        config_kwargs: dict[str, Any] = {}
        if not self.load_audio:
            config_kwargs["audio_config"] = None
        if not self.load_vision:
            config_kwargs["vision_config"] = None

        try:
            auto_config = transformers.AutoConfig.from_pretrained(self.model_id, **config_kwargs)
            auto_processor = transformers.AutoProcessor.from_pretrained(self.model_id)
            auto_model = transformers.AutoModel.from_pretrained(
                self.model_id,
                config=auto_config,
                torch_dtype=dtype,
            )
            auto_model.to(device)
            auto_model.eval()
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load '{self.model_id}'. If gated on Hugging Face, accept the license "
                f"and set HF_TOKEN in your environment. Original error: {exc}"
            ) from exc

        self._torch = torch
        self._processor = auto_processor
        self._model = auto_model
        self._device = device

    def _pool_output(self, outputs: Any, inputs: Mapping[str, Any]) -> list[list[float]]:
        torch = self._torch
        if hasattr(outputs, "sentence_embedding") and outputs.sentence_embedding is not None:
            emb = outputs.sentence_embedding
        elif hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
            emb = outputs.pooler_output
        else:
            hidden = outputs.last_hidden_state
            mask = inputs.get("attention_mask")
            if mask is not None:
                expanded = mask.unsqueeze(-1).expand(hidden.size()).float()
                emb = (hidden * expanded).sum(dim=1) / expanded.sum(dim=1).clamp(min=1e-9)
            else:
                emb = hidden.mean(dim=1)
        emb = torch.nn.functional.normalize(emb.float(), p=2, dim=-1)
        return [[float(x) for x in row] for row in emb.cpu().tolist()]

    def encode_query(self, query: str) -> list[float]:
        return self.encode_texts([query], is_query=True)[0]

    def encode_texts(self, texts: Sequence[str], *, is_query: bool = False) -> list[list[float]]:
        self._ensure_loaded()
        torch = self._torch
        prefix = "task: search result | query: " if is_query else "title: CMF Specimen | text: "
        formatted = [f"{prefix}{t}" for t in texts]
        inputs = self._processor(
            text=formatted,
            padding=True,
            truncation=True,
            max_length=2048,
            return_tensors="pt",
        )
        inputs = {k: v.to(self._device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self._model(**inputs)
        return self._pool_output(outputs, inputs)

    def encode_image_bytes(self, image_bytes: bytes, caption: str = "") -> list[float]:
        if not self.load_vision:
            raise ValueError("Vision encoder was disabled (load_vision=False).")
        self._ensure_loaded()
        try:
            from PIL import Image  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("Pillow (PIL) is required for image encoding.") from exc
        torch = self._torch
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        text_prompt = caption.strip() or "CMF specimen surface texture, color, gloss, and material impression"
        inputs = self._processor(
            text=[text_prompt],
            images=[image],
            padding=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(self._device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self._model(**inputs)
        return self._pool_output(outputs, inputs)[0]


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


def build_index_from_catalog(
    *,
    backend_name: str,
    model: str,
    modality: str,
    catalog_dir: Path,
    workbook_path: Path | None,
    include_metadata: bool = False,
) -> CachedEmbeddingIndex:
    """Encode 2025 CMF catalog specimens into a CachedEmbeddingIndex."""
    if modality not in SUPPORTED_MODALITIES:
        raise ValueError(f"Unsupported modality: {modality}")
    cards = load_evidence_cards(catalog_dir, workbook_path=workbook_path)
    vectors: dict[str, list[float]] = {}

    if backend_name == "ollama":
        if modality != "text":
            raise ValueError("OllamaEmbeddingBackend currently supports --modality text.")
        ollama = OllamaEmbeddingBackend(model=model)
        sids = sorted(cards)
        docs = [_specimen_document_text(cards[sid], include_metadata=include_metadata) for sid in sids]
        encoded = ollama.encode_texts(docs)
        vectors = dict(zip(sids, encoded))
    elif backend_name == "embeddinggemma2":
        gemma = EmbeddingGemma2Backend(model_id=model, load_vision=(modality in ("image", "multimodal")))
        sids = sorted(cards)
        if modality == "text":
            docs = [_specimen_document_text(cards[sid], include_metadata=include_metadata) for sid in sids]
            vectors = dict(zip(sids, gemma.encode_texts(docs, is_query=False)))
        else:
            if workbook_path is None:
                raise ValueError("Image/multimodal indexing requires a verified workbook (.xlsx).")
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
                vectors[sid] = gemma.encode_image_bytes(img_bytes, caption=caption)
    else:
        raise ValueError(f"Unsupported backend: {backend_name}")

    if not vectors:
        raise ValueError("No specimen embeddings were generated.")
    dim = len(next(iter(vectors.values())))
    return CachedEmbeddingIndex(
        model_id=model,
        modality=modality,
        dim=dim,
        vectors=vectors,
        created_at=_utc_now(),
        engine_version=git_head_short() or "local",
    )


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


def _default_query_encoder(model_id: str, *, ollama_model: str | None = None) -> QueryEncoder:
    if ollama_model and ollama_model.strip():
        return OllamaEmbeddingBackend(model=ollama_model.strip())
    lowered = model_id.casefold()
    if "embeddinggemma" in lowered or lowered.startswith("hf:"):
        clean_id = model_id.removeprefix("hf:")
        return EmbeddingGemma2Backend(model_id=clean_id, load_vision=True, load_audio=False)
    return OllamaEmbeddingBackend(model=model_id)


def register_cached_ranker(
    engine: Any,
    spec: str,
    *,
    ollama_model: str | None = None,
    ollama_url: str = "http://127.0.0.1:11434",
    matryoshka_dim: int | None = None,
    encoder: QueryEncoder | None = None,
) -> str:
    """Load an outside-repo CachedEmbeddingIndex and register it on `CMFSearchEngine`."""
    name, cache_path = parse_cache_spec(spec)
    index = CachedEmbeddingIndex.load(cache_path)
    if encoder is None:
        if ollama_model and ollama_model.strip():
            encoder = OllamaEmbeddingBackend(model=ollama_model.strip(), base_url=ollama_url)
        else:
            encoder = _default_query_encoder(index.model_id, ollama_model=None)
            if isinstance(encoder, OllamaEmbeddingBackend):
                encoder = OllamaEmbeddingBackend(model=index.model_id, base_url=ollama_url)
    ranker = build_embedding_ranker(index, encoder, matryoshka_dim=matryoshka_dim)
    engine.register_ranker(name, ranker)
    return name


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    check_p = sub.add_parser("check", help="Check local Python ML, MPS, and Ollama readiness")
    check_p.add_argument("--ollama-url", default="http://127.0.0.1:11434")

    idx_p = sub.add_parser("index", help="Build and save an outside-repo specimen embedding cache")
    idx_p.add_argument("--backend", choices=("ollama", "embeddinggemma2"), required=True)
    idx_p.add_argument("--model", required=True, help="Ollama tag or HuggingFace model ID")
    idx_p.add_argument("--modality", choices=SUPPORTED_MODALITIES, default="text")
    idx_p.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    idx_p.add_argument("--workbook", type=Path)
    idx_p.add_argument("--no-workbook", action="store_true")
    idx_p.add_argument("--include-metadata", action="store_true")
    idx_p.add_argument("--out", type=Path, required=True, help="Output cache JSON outside repo")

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
            )
            saved = index.save(args.out)
            print(
                json.dumps(
                    {
                        "saved": str(saved),
                        "model_id": index.model_id,
                        "modality": index.modality,
                        "dim": index.dim,
                        "count": len(index.vectors),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0
    except (OSError, ValueError, RuntimeError, URLError) as exc:
        parser.exit(1, f"{exc}\n")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
