"""Optional dense & multimodal retrieval adapters (core remains stdlib-only)."""

from importlib import import_module
from typing import Any

__all__ = [
    "DEFAULT_EMBEDDING_CACHE_DIR",
    "MATRYOSHKA_DIMS",
    "CachedEmbeddingIndex",
    "EmbeddingGemma2Backend",
    "MultimodalRerankerProtocol",
    "NoOpReranker",
    "OllamaEmbeddingBackend",
    "build_embedding_ranker",
    "check_environment",
    "cosine_similarity",
    "l2_normalize",
    "parse_cache_spec",
    "register_cached_ranker",
    "truncate_matryoshka",
    "validate_cache_path",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        module = import_module("cmf.adapters.multimodal")
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
