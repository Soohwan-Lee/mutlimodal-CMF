"""Local stdlib HTTP server for CMF Intent Studio (Track A) and Shared Criteria Studio (Track B)."""

import argparse
import base64
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from hashlib import sha256
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
from pathlib import Path
import secrets
import threading
import time
from typing import Any
from urllib.error import URLError
from urllib.parse import parse_qs, unquote, urlparse
import webbrowser

from cmf.adapters.multimodal import (
    CMFVisualFeatureBackend,
    CachedEmbeddingIndex,
    DEFAULT_EMBEDDING_CACHE_DIR,
    EmbeddingGemma2Backend,
    OllamaEmbeddingBackend,
    TransformersEmbeddingBackend,
    register_cached_ranker_details,
)
from cmf.committee import build_committee_summary
from cmf.evidence import EvidenceCard, discover_default_workbook, load_evidence_cards
from cmf.properties import (
    SpecimenPropertyProfile,
    detect_cross_modal_conflicts,
    extract_specimen_properties,
    parse_property_query,
    score_property_compatibility,
)
from cmf.nlp_alignment import detect_query_ambiguity
from cmf.adapters.verified_rag import OllamaMultimodalVLMClient, synthesize_verified_multimodal_rag
from cmf.rag import build_multimodal_rag_grounding
from cmf.retrieval import (
    CMFSearchEngine,
    evaluate_constraints,
    reciprocal_rank_fusion,
    select_diagnostic_pairs,
)
from cmf.sessions import (
    DEFAULT_SESSIONS_DIR,
    SessionStore,
    add_grp_physical_check,
    apply_ind_action,
    compute_ind_transfer_metrics,
    confirm_grp_diagnosis,
    create_grp_session,
    create_grp_transfer_trials,
    create_ind_session,
    create_ind_transfer_trials,
    record_exposed_clusters,
    select_reserved_transfer_clusters,
    export_brief_dict,
    export_brief_markdown,
    export_decision_record_dict,
    export_decision_record_markdown,
    record_grp_transfer_judgment,
    record_ind_pair_judgment,
    record_ind_transfer_choice,
    reveal_grp_session,
    reveal_grp_transfer,
    serialize_grp_for_viewer,
    submit_grp_member,
    undo_ind_session,
    update_ind_hypothesis,
    update_ind_reflection,
    upsert_grp_rule,
)
from cmf.splits import git_head_short
from cmf.workbook import read_image_bytes


DEFAULT_CATALOG = Path.home() / "Desktop" / "CMF-private" / "raw" / "2025"
STATIC_DIR = Path(__file__).resolve().parent / "static"
STATIC_MIME = {
    "index.html": "text/html; charset=utf-8",
    "collect.html": "text/html; charset=utf-8",
    "styles.css": "text/css; charset=utf-8",
    "app.js": "application/javascript; charset=utf-8",
    "collect.js": "application/javascript; charset=utf-8",
    "fonts/PretendardVariable.woff2": "font/woff2",
}

CSP_HEADER = (
    "default-src 'self'; img-src 'self' data: blob:; "
    "style-src 'self' 'unsafe-inline'; script-src 'self'"
)


def _compute_dataset_hash(cards: Mapping[str, EvidenceCard]) -> str:
    digest = sha256()
    for sid in sorted(cards):
        card = cards[sid]
        digest.update(sid.encode("utf-8"))
        digest.update(card.affective_text.encode("utf-8"))
        digest.update(card.input_join_status.encode("utf-8"))
        if card.image_ref is not None:
            digest.update(card.image_ref.sha256.encode("utf-8"))
    return digest.hexdigest()[:16]


@dataclass
class StudioContext:
    cards: dict[str, EvidenceCard]
    engine: CMFSearchEngine
    store: SessionStore
    workbook_path: Path | None
    dataset_hash: str
    engine_version: str
    lock: threading.Lock
    study_lock: bool = False
    text_encoder: Callable[[Sequence[str]], Sequence[Sequence[float]]] | None = None
    semantic_encoder_model: str = ""
    physical_clusters: int = 0
    visual_index: CachedEmbeddingIndex | None = None
    visual_backend: Any = None
    lora_weights: Path | None = None
    active_lora_label: str = ""
    active_visual_label: str = ""
    property_profiles: Mapping[str, SpecimenPropertyProfile] = field(default_factory=dict)
    session_ref_images: dict[str, bytes] = field(default_factory=dict)
    composed_backend: Any = None
    vlm_rag_client: OllamaMultimodalVLMClient | None = None

    def ind_view(
        self,
        session: dict[str, Any],
        *,
        search_payload: dict[str, Any] | None = None,
        diagnostic_pairs: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        referenced_ids: set[str] = set(session.get("pinned_ids", ()))
        referenced_ids.update(session.get("rejected_ids", ()))
        for entry in session.get("physical_check_queue", ()):
            referenced_ids.add(entry["specimen_id"])
        for entry in session.get("pair_judgments", ()):
            referenced_ids.add(entry["first_id"])
            referenced_ids.add(entry["second_id"])
        for trial in session.get("transfer_trials", ()):
            referenced_ids.add(trial["first_id"])
            referenced_ids.add(trial["second_id"])

        candidate_ids = list(session.get("last_search_candidate_ids", ()))
        seen_pairs = [
            (j["first_id"], j["second_id"]) for j in session.get("pair_judgments", ())
        ]
        committee_raw = (
            build_committee_summary(self.cards, candidate_ids, session)
            if candidate_ids
            else None
        )
        if diagnostic_pairs is None:
            pairs = select_diagnostic_pairs(
                self.cards, candidate_ids, seen_pairs=seen_pairs, max_pairs=3
            )
            diagnostic_pairs = [pair.to_dict() for pair in pairs]
            if (
                session.get("condition") == "hypothesis_committee"
                and committee_raw
                and committee_raw.get("recommended_pair")
            ):
                qbc_pair = dict(committee_raw["recommended_pair"])
                existing = {tuple(sorted((p["first_id"], p["second_id"]))) for p in diagnostic_pairs}
                key = tuple(sorted((qbc_pair["first_id"], qbc_pair["second_id"])))
                if key not in existing:
                    diagnostic_pairs = [qbc_pair, *diagnostic_pairs][:3]
                else:
                    diagnostic_pairs = [
                        qbc_pair if tuple(sorted((p["first_id"], p["second_id"]))) == key else p
                        for p in diagnostic_pairs
                    ]

        for pair in diagnostic_pairs:
            referenced_ids.add(pair["first_id"])
            referenced_ids.add(pair["second_id"])

        judged_count = len(session.get("pair_judgments", ()))
        if committee_raw and judged_count > 0:
            da = committee_raw.get("devils_advocate")
            if da:
                referenced_ids.add(da["target_specimen_id"])
                referenced_ids.add(da["counterexample_id"])
            committee_payload: dict[str, Any] | None = {
                **committee_raw,
                "revealed": True,
            }
        elif committee_raw:
            committee_payload = {
                "revealed": False,
                "weights": {},
                "ranked_personas": [],
                "top_persona": None,
                "recommended_pair": committee_raw.get("recommended_pair"),
                "devils_advocate": None,
            }
        else:
            committee_payload = None

        referenced_cards = {
            sid: self.cards[sid].to_public_dict()
            for sid in sorted(referenced_ids)
            if sid in self.cards
        }
        clean_session = {k: v for k, v in session.items() if k != "undo_stack"}
        clean_session["undo_depth"] = len(session.get("undo_stack", ()))

        return {
            "session": clean_session,
            "search": search_payload,
            "diagnostic_pairs": diagnostic_pairs,
            "committee": committee_payload,
            "referenced_cards": referenced_cards,
            "transfer_metrics": compute_ind_transfer_metrics(session),
        }

    def grp_view(
        self,
        session: dict[str, Any],
        *,
        viewer_id: str | None = None,
        auth_role: str = "facilitator",
    ) -> dict[str, Any]:
        payload = serialize_grp_for_viewer(
            session,
            self.cards,
            viewer_id=viewer_id,
            auth_role=auth_role,
            text_encoder=self.text_encoder,
        )
        referenced_ids: set[str] = set()
        for sub in payload["submissions"].values():
            referenced_ids.update(sub.get("personal_picks", ()))
            referenced_ids.update(sub.get("project_fit_picks", ()))
        for rule in payload["rules"]:
            referenced_ids.update(rule.get("positive_ids", ()))
            referenced_ids.update(rule.get("counterexample_ids", ()))
        for trial in payload["transfer_trials"]:
            referenced_ids.add(trial["specimen_id"])
        for diag in payload["diagnosis_items"]:
            bp = diag.get("boundary_pair")
            if bp:
                referenced_ids.add(bp["first_id"])
                referenced_ids.add(bp["second_id"])

        payload["referenced_cards"] = {
            sid: self.cards[sid].to_public_dict()
            for sid in sorted(referenced_ids)
            if sid in self.cards
        }
        return payload


class _DelegatedVisualBackend:
    """Wrap an embedding encoder for image search while preserving human-readable visual descriptors."""

    def __init__(self, image_encoder: Any, *, descriptor: CMFVisualFeatureBackend | None, model_label: str) -> None:
        self._image_encoder = image_encoder
        self._descriptor = descriptor
        self._model_label = model_label

    def encode_image_bytes(self, image_bytes: bytes, caption: str = "") -> list[float]:
        return self._image_encoder.encode_image_bytes(image_bytes, caption=caption)

    def describe_image_bytes(self, image_bytes: bytes) -> dict[str, Any]:
        if self._descriptor is not None:
            return self._descriptor.describe_image_bytes(image_bytes)
        return {"summary_ko": f"참고 사진 업로드됨 ({self._model_label} 시각 매칭)"}


def _build_safe_text_encoder(
    backend: Any,
) -> Callable[[Sequence[str]], Sequence[Sequence[float]]] | None:
    if backend is None or not callable(getattr(backend, "encode_texts", None)):
        return None
    cache: dict[str, list[float]] = {}
    enc_lock = threading.Lock()

    def _encode(texts: Sequence[str]) -> Sequence[Sequence[float]]:
        with enc_lock:
            missing = [t for t in texts if t not in cache]
            if missing:
                try:
                    vecs = backend.encode_texts(missing)
                    if len(vecs) == len(missing):
                        for txt, vec in zip(missing, vecs):
                            cache[txt] = [float(x) for x in vec]
                except (OSError, ValueError, RuntimeError, URLError):
                    return ()
            return [cache[t] for t in texts if t in cache]

    return _encode


def build_context(
    catalog_dir: Path,
    *,
    workbook_path: Path | None = None,
    sessions_dir: Path | None = None,
    embedding_caches: tuple[str, ...] = (),
    visual_cache: Path | None = None,
    ollama_model: str | None = None,
    transformers_model: str | None = None,
    device: str = "auto",
    matryoshka_dim: int | None = None,
    study_lock: bool = False,
    lora_weights: Path | None = None,
    composed_lora_weights: Path | None = None,
    vlm_rag_model: str | None = None,
) -> StudioContext:
    cards = load_evidence_cards(catalog_dir.expanduser(), workbook_path=workbook_path)
    property_profiles = {sid: extract_specimen_properties(card) for sid, card in cards.items()}
    engine = CMFSearchEngine(cards)
    primary_cache_encoder: Any = None
    primary_cache_model = ""
    resolved_lora: Path | None = lora_weights.expanduser() if lora_weights is not None else None
    resolved_composed_lora: Path | None = (
        composed_lora_weights.expanduser() if composed_lora_weights is not None else None
    )
    active_lora_label = ""
    shared_eg2_lora_backend: Any = None
    dedicated_composed_backend: Any = None
    has_torch = importlib.util.find_spec("torch") is not None
    has_pil = importlib.util.find_spec("PIL") is not None
    has_np = importlib.util.find_spec("numpy") is not None

    if resolved_lora is not None:
        if not resolved_lora.is_file():
            raise FileNotFoundError(f"LoRA checkpoint not found: {resolved_lora}")
        active_lora_label = resolved_lora.name
        if has_torch and has_pil:
            shared_eg2_lora_backend = EmbeddingGemma2Backend(
                model_id="google/embeddinggemma-2",
                device=device,
                load_vision=True,
                load_audio=False,
                local_files_only=True,
                max_length=512,
                lora_path=resolved_lora,
            )

    if resolved_composed_lora is not None:
        if not resolved_composed_lora.is_file():
            raise FileNotFoundError(f"Composed LoRA checkpoint not found: {resolved_composed_lora}")
        active_lora_label = (
            f"{active_lora_label}+{resolved_composed_lora.name}"
            if active_lora_label
            else resolved_composed_lora.name
        )
        if has_torch and has_pil:
            dedicated_composed_backend = EmbeddingGemma2Backend(
                model_id="google/embeddinggemma-2",
                device=device,
                load_vision=True,
                load_audio=False,
                local_files_only=True,
                max_length=512,
                lora_path=resolved_composed_lora,
            )

    for spec in embedding_caches:
        r_name, idx, enc = register_cached_ranker_details(
            engine,
            spec,
            ollama_model=ollama_model,
            matryoshka_dim=matryoshka_dim,
            encoder=(
                shared_eg2_lora_backend
                if (shared_eg2_lora_backend is not None and "embeddinggemma" in spec.casefold())
                else None
            ),
            device=device,
            lora_path=resolved_lora if "embeddinggemma" in spec.casefold() else None,
        )
        del r_name
        if primary_cache_encoder is None and callable(getattr(enc, "encode_texts", None)):
            primary_cache_encoder = enc
            primary_cache_model = idx.model_id

    if resolved_lora is not None and "eg2_lora_v2" not in engine.available_modes():
        candidate_lora_caches = (
            DEFAULT_EMBEDDING_CACHE_DIR / "catalog-eg2-lora-v2-text-best-text.json",
            DEFAULT_EMBEDDING_CACHE_DIR / "catalog-eg2-multiview-image.json",
            DEFAULT_EMBEDDING_CACHE_DIR / "catalog-eg2-lora-v2-multimodal.json",
        )
        for cand_cache in candidate_lora_caches:
            if cand_cache.is_file() and has_torch:
                _, idx, enc = register_cached_ranker_details(
                    engine,
                    f"eg2_lora_v2={cand_cache}",
                    matryoshka_dim=matryoshka_dim,
                    encoder=shared_eg2_lora_backend,
                    device=device,
                    lora_path=resolved_lora,
                )
                if primary_cache_encoder is None and callable(getattr(enc, "encode_texts", None)):
                    primary_cache_encoder = enc
                    primary_cache_model = f"{idx.model_id} ({active_lora_label})"
                break

    visual_index: CachedEmbeddingIndex | None = None
    visual_backend: Any = None
    active_visual_label = ""
    if visual_cache is not None:
        candidate_vis = visual_cache
    elif resolved_lora is not None and has_torch and has_pil and (DEFAULT_EMBEDDING_CACHE_DIR / "catalog-eg2-multiview-image.json").is_file():
        candidate_vis = DEFAULT_EMBEDDING_CACHE_DIR / "catalog-eg2-multiview-image.json"
    else:
        candidate_vis = DEFAULT_EMBEDDING_CACHE_DIR / "catalog-visual-cmf-image.json"
    try:
        if candidate_vis.expanduser().is_file():
            loaded_vis = CachedEmbeddingIndex.load(candidate_vis)
            descriptor = CMFVisualFeatureBackend() if (has_pil and has_np) else None
            if loaded_vis.backend == "ollama":
                vis_model = ollama_model.strip() if (ollama_model and ollama_model.strip()) else loaded_vis.model_id
                visual_index = loaded_vis
                active_visual_label = vis_model
                visual_backend = _DelegatedVisualBackend(
                    OllamaEmbeddingBackend(model=vis_model),
                    descriptor=descriptor,
                    model_label=vis_model,
                )
            elif (
                loaded_vis.backend == "embeddinggemma2"
                and has_pil
                and has_torch
            ):
                visual_index = loaded_vis
                active_visual_label = (
                    f"EG2 multi-view + {active_lora_label}" if active_lora_label else loaded_vis.model_id
                )
                vis_enc = (
                    shared_eg2_lora_backend
                    if (
                        shared_eg2_lora_backend is not None
                        and ("lora-v2" in str(candidate_vis) or "text" in active_lora_label)
                    )
                    else EmbeddingGemma2Backend(
                        model_id=loaded_vis.model_id.removeprefix("hf:").split("+", 1)[0].strip(),
                        device=device,
                        load_vision=True,
                        load_audio=False,
                        local_files_only=True,
                        max_length=512,
                    )
                )
                visual_backend = _DelegatedVisualBackend(
                    vis_enc,
                    descriptor=descriptor,
                    model_label=active_visual_label,
                )
            elif has_pil and has_np:
                visual_index = loaded_vis
                visual_backend = descriptor
                active_visual_label = loaded_vis.model_id or "cmf-visual-64d"
    except (OSError, ValueError, RuntimeError):
        visual_index = None
        visual_backend = None
        active_visual_label = ""

    semantic_backend: Any = None
    semantic_model = ""
    if transformers_model and transformers_model.strip():
        semantic_model = transformers_model.strip()
        semantic_backend = TransformersEmbeddingBackend(
            model_id=semantic_model,
            device=device,
            local_files_only=True,
        )
    elif ollama_model and ollama_model.strip():
        semantic_model = ollama_model.strip()
        semantic_backend = OllamaEmbeddingBackend(model=semantic_model, timeout=15.0)
    elif primary_cache_encoder is not None:
        semantic_backend = primary_cache_encoder
        semantic_model = primary_cache_model

    dataset_hash = _compute_dataset_hash(cards)
    engine_version = git_head_short() or "local"
    physical_clusters = len({c.physical_cluster_id or sid for sid, c in cards.items()})
    store = SessionStore(
        sessions_dir or DEFAULT_SESSIONS_DIR,
        dataset_hash=dataset_hash,
        engine_version=engine_version,
    )
    return StudioContext(
        cards=cards,
        engine=engine,
        store=store,
        workbook_path=workbook_path.expanduser() if workbook_path else None,
        dataset_hash=dataset_hash,
        engine_version=engine_version,
        lock=threading.Lock(),
        study_lock=bool(study_lock),
        text_encoder=_build_safe_text_encoder(semantic_backend),
        semantic_encoder_model=semantic_model,
        physical_clusters=physical_clusters,
        visual_index=visual_index,
        visual_backend=visual_backend,
        lora_weights=resolved_lora,
        active_lora_label=active_lora_label,
        active_visual_label=active_visual_label,
        property_profiles=property_profiles,
        composed_backend=dedicated_composed_backend or shared_eg2_lora_backend,
        vlm_rag_client=(
            OllamaMultimodalVLMClient(model=vlm_rag_model.strip())
            if (vlm_rag_model and vlm_rag_model.strip())
            else None
        ),
    )


def _draft_rule_from_diagnosis(
    session: Mapping[str, Any],
    cards: Mapping[str, EvidenceCard],
    diagnosis_id: str,
) -> dict[str, Any]:
    diag = next(
        (d for d in session.get("diagnosis_items", ()) if d["diagnosis_id"] == diagnosis_id),
        None,
    )
    if diag is None:
        raise KeyError(f"Diagnosis item not found: {diagnosis_id}")
    bp = diag.get("boundary_pair")
    positives = list(diag.get("shared_picks", ()))
    counterexamples = list(diag.get("only_a_picks", ())) + list(diag.get("only_b_picks", ()))
    include_kws: list[str] = []
    exclude_kws: list[str] = []
    if bp and bp.get("differing_facets"):
        facet, values = next(iter(bp["differing_facets"].items()))
        statement = (
            f"[{diag['member_a']} vs {diag['member_b']}] '{facet}' 차이"
            f"({values[0]} vs {values[1]})에 대한 적용 조건 합의 초안"
        )
        include_kws.append(values[0])
        exclude_kws.append(values[1])
    else:
        statement = (
            f"[{diag['member_a']} vs {diag['member_b']}] {diag['divergence_type']} 쟁점 "
            "조건부 기준 초안"
        )
    return upsert_grp_rule(
        session,  # type: ignore[arg-type]
        scope="적용 부위/맥락 지정 필요",
        statement=statement,
        include_keywords=include_kws,
        exclude_keywords=exclude_kws,
        positive_ids=positives[:2],
        counterexample_ids=counterexamples[:2],
        deferred_reason="AI 초안 — 팀 검토 후 적용 범위와 예외 확정 필요",
        status="ai_draft",
        author="ai_draft",
    )


class CMFRequestHandler(BaseHTTPRequestHandler):
    context: StudioContext

    def __init__(self, *args: Any, context: StudioContext, **kwargs: Any):
        self.context = context
        super().__init__(*args, **kwargs)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Keep console clean and avoid logging decoded query parameters.
        return

    def _send_security_headers(self) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", CSP_HEADER)

    def _send_bytes(
        self,
        status: int,
        content_type: str,
        payload: bytes,
        extra_headers: Mapping[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self._send_security_headers()
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        for key, value in (extra_headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(payload)

    def _send_json(self, status: int, data: Any) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, "application/json; charset=utf-8", body)

    def _send_error_json(self, status: int, message: str) -> None:
        self._send_json(status, {"error": message})

    def _read_json_body(self) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length", "0")
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header") from exc
        if length < 0 or length > 2 * 1024 * 1024:
            raise ValueError("Request body size out of bounds")
        if length == 0:
            return {}
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data

    def _serve_static(self, filename: str) -> None:
        if filename not in STATIC_MIME:
            self._send_error_json(HTTPStatus.NOT_FOUND, "Not found")
            return
        path = (STATIC_DIR / filename).resolve()
        if not path.is_file() or not path.is_relative_to(STATIC_DIR.resolve()):
            self._send_error_json(HTTPStatus.NOT_FOUND, "Not found")
            return
        self._send_bytes(HTTPStatus.OK, STATIC_MIME[filename], path.read_bytes())

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)

        # "/" is the full researcher studio; "/personal" and "/team" are the participant-facing
        # editions (same page, the client hides lab-only details and fixes the best configuration).
        if path in ("/", "/personal", "/team"):
            self._serve_static("index.html")
            return
        if path == "/collect":
            self._serve_static("collect.html")
            return
        if path.startswith("/static/"):
            self._serve_static(path[len("/static/"):])
            return

        try:
            if path == "/api/meta":
                self._handle_meta()
                return
            if path == "/api/blind-specimens":
                self._handle_blind_specimens_list(query)
                return
            if path == "/api/annotations/summary":
                self._send_json(HTTPStatus.OK, self.context.store.summarize_annotations())
                return
            if path == "/api/specimens":
                self._handle_specimens_list(query)
                return
            if path.startswith("/api/specimens/"):
                sid = unquote(path[len("/api/specimens/"):])
                card = self.context.cards.get(sid)
                if card is None:
                    self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown specimen: {sid}")
                    return
                pub = card.to_public_dict()
                prof = self.context.property_profiles.get(sid) or extract_specimen_properties(card)
                pub["property_profile"] = prof.to_dict()
                pub["cross_modal_conflicts"] = detect_cross_modal_conflicts(card, prof)
                self._send_json(HTTPStatus.OK, pub)
                return
            if path.startswith("/api/image/"):
                sid = unquote(path[len("/api/image/"):])
                self._handle_image(sid)
                return

            parts = [unquote(seg) for seg in path.strip("/").split("/") if seg]
            if len(parts) >= 3 and parts[:2] == ["api", "ind"] and parts[2] == "sessions":
                self._handle_ind_get(parts[3:], query)
                return
            if len(parts) >= 3 and parts[:2] == ["api", "grp"] and parts[2] == "sessions":
                self._handle_grp_get(parts[3:], query)
                return
            self._send_error_json(HTTPStatus.NOT_FOUND, "Unknown endpoint")
        except KeyError as exc:
            self._send_error_json(HTTPStatus.NOT_FOUND, str(exc))
        except PermissionError as exc:
            self._send_error_json(HTTPStatus.FORBIDDEN, str(exc))
        except ValueError as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
        except (RuntimeError, URLError) as exc:
            self._send_error_json(HTTPStatus.SERVICE_UNAVAILABLE, str(exc))

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        parts = [unquote(seg) for seg in parsed.path.strip("/").split("/") if seg]
        try:
            body = self._read_json_body()
            if parts == ["api", "annotations"]:
                with self.context.lock:
                    rec = self.context.store.append_annotation(
                        query=str(body.get("query", "")),
                        relevant_ids=body.get("relevant_ids", ()),
                        avoid_ids=body.get("avoid_ids", ()),
                        notes=str(body.get("notes", "")),
                        actor_id=str(body.get("actor_id", "annotator")),
                    )
                self._send_json(HTTPStatus.CREATED, rec)
                return
            if len(parts) >= 3 and parts[:2] == ["api", "ind"] and parts[2] == "sessions":
                self._handle_ind_post(parts[3:], body)
                return
            if len(parts) >= 3 and parts[:2] == ["api", "grp"] and parts[2] == "sessions":
                self._handle_grp_post(parts[3:], body, query)
                return
            self._send_error_json(HTTPStatus.NOT_FOUND, "Unknown endpoint")
        except KeyError as exc:
            self._send_error_json(HTTPStatus.NOT_FOUND, str(exc))
        except PermissionError as exc:
            self._send_error_json(HTTPStatus.FORBIDDEN, str(exc))
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
        except (RuntimeError, URLError) as exc:
            self._send_error_json(HTTPStatus.SERVICE_UNAVAILABLE, str(exc))

    def _resolve_grp_auth(
        self, session: Mapping[str, Any], query: Mapping[str, list[str]]
    ) -> tuple[str, str | None]:
        token = (self.headers.get("X-CMF-Token") or query.get("token", [""])[0]).strip()
        if not token:
            return ("facilitator", None)
        fac_tok = str(session.get("facilitator_token") or "")
        if fac_tok and secrets.compare_digest(token, fac_tok):
            return ("facilitator", None)
        member_tokens: Mapping[str, str] = session.get("member_tokens", {})
        for mid, mtok in member_tokens.items():
            if mtok and secrets.compare_digest(token, str(mtok)):
                return ("member", str(mid))
        raise PermissionError("Invalid session token.")

    def _handle_meta(self) -> None:
        cards = self.context.cards
        facet_values: dict[str, set[str]] = {}
        for card in cards.values():
            for facet, val in card.observed_facets().items():
                if facet in ("카테고리", "소재유형", "외관느낌", "색상유형", "표면처리"):
                    facet_values.setdefault(facet, set()).add(val)
        self._send_json(
            HTTPStatus.OK,
            {
                "catalog_specimens": len(cards),
                "physical_clusters": self.context.physical_clusters or len(cards),
                "verified_photos": sum(c.image_ref is not None for c in cards.values()),
                "verified_input_joins": sum(
                    c.input_join_status == "verified_code_match" for c in cards.values()
                ),
                "dataset_hash": self.context.dataset_hash,
                "engine_version": self.context.engine_version,
                "study_lock": self.context.study_lock,
                "semantic_encoder_model": self.context.semantic_encoder_model,
                "visual_search_ready": bool(
                    self.context.visual_index is not None and self.context.visual_backend is not None
                ),
                "lora_weights_active": bool(self.context.active_lora_label),
                "active_lora_label": self.context.active_lora_label,
                "active_visual_label": self.context.active_visual_label,
                "composed_search_ready": bool(
                    self.context.composed_backend is not None and self.context.visual_index is not None
                ),
                "retrieval_modes": list(self.context.engine.available_modes()),
                "ind_conditions": [
                    "list",
                    "free_compare",
                    "diagnostic_pair",
                    "hypothesis_committee",
                ],
                "grp_conditions": [
                    "shared_board",
                    "blind_reveal",
                    "blind_reveal_diagnostic_rules",
                ],
                "facet_options": {
                    facet: sorted(values)[:30] for facet, values in sorted(facet_values.items())
                },
            },
        )

    def _handle_specimens_list(self, query: Mapping[str, list[str]]) -> None:
        q = query.get("q", [""])[0].strip().casefold()
        category = query.get("category", [""])[0].strip()
        limit = min(200, max(1, int(query.get("limit", ["190"])[0])))
        items = []
        for sid in sorted(self.context.cards):
            card = self.context.cards[sid]
            if category and card.category != category:
                continue
            if q and q not in card.affective_text.casefold() and q not in card.name.casefold() and q not in sid.casefold():
                continue
            items.append(
                {
                    "specimen_id": card.specimen_id,
                    "category": card.category,
                    "name": card.name,
                    "code": card.code,
                    "affective_text": card.affective_text,
                    "has_image": card.image_ref is not None,
                    "image_url": card.to_public_dict()["image_url"],
                    "input_join_status": card.input_join_status,
                    "observed_facets": card.observed_facets(),
                    "missing_fields": list(card.missing_fields),
                }
            )
            if len(items) >= limit:
                break
        self._send_json(HTTPStatus.OK, {"specimens": items, "total": len(items)})

    def _handle_blind_specimens_list(self, query: Mapping[str, list[str]]) -> None:
        """Return strictly text-blind specimen records (photo URL + ID + category only, zero catalog text)."""
        category = query.get("category", [""])[0].strip()
        dedupe = query.get("dedupe", ["1"])[0].strip() not in ("0", "false", "no")
        cluster_members: dict[str, list[str]] = defaultdict(list)
        for sid in sorted(self.context.cards):
            cid = self.context.cards[sid].physical_cluster_id or sid
            cluster_members[cid].append(sid)

        seen_clusters: set[str] = set()
        items: list[dict[str, Any]] = []
        for sid in sorted(self.context.cards):
            card = self.context.cards[sid]
            if category and card.category != category:
                continue
            cid = card.physical_cluster_id or sid
            if dedupe:
                if cid in seen_clusters:
                    continue
                seen_clusters.add(cid)
            pub_img = card.to_public_dict().get("image_url")
            items.append(
                {
                    "specimen_id": card.specimen_id,
                    "category": card.category,
                    "physical_cluster_id": cid,
                    "twin_ids": [m for m in cluster_members[cid] if m != sid],
                    "has_image": card.image_ref is not None,
                    "image_url": pub_img,
                }
            )
        self._send_json(
            HTTPStatus.OK,
            {
                "specimens": items,
                "total": len(items),
                "deduplicated_clusters": dedupe,
            },
        )

    def _handle_image(self, sid: str) -> None:
        card = self.context.cards.get(sid)
        if card is None or card.image_ref is None or self.context.workbook_path is None:
            self._send_error_json(HTTPStatus.NOT_FOUND, "Verified image unavailable")
            return
        ref = card.image_ref
        etag = f'"{ref.sha256}"'
        if self.headers.get("If-None-Match") == etag:
            self.send_response(HTTPStatus.NOT_MODIFIED)
            self._send_security_headers()
            self.send_header("ETag", etag)
            self.end_headers()
            return
        data = read_image_bytes(self.context.workbook_path, ref.target)
        self._send_bytes(
            HTTPStatus.OK,
            ref.mime,
            data,
            extra_headers={"ETag": etag, "Cache-Control": "private, max-age=3600"},
        )

    @staticmethod
    def _decode_reference_image(raw_b64: object) -> bytes | None:
        if not raw_b64 or not isinstance(raw_b64, str):
            return None
        cleaned = raw_b64.strip()
        if not cleaned:
            return None
        if cleaned.startswith("data:"):
            _, _, cleaned = cleaned.partition(",")
        if len(cleaned) > 750_000:
            raise ValueError("Reference image exceeds maximum size (~550 KB).")
        try:
            decoded = base64.b64decode(cleaned, validate=True)
        except Exception as exc:
            raise ValueError("Invalid base64 reference_image_b64 payload.") from exc
        if len(decoded) > 550_000:
            raise ValueError("Decoded reference image exceeds 550 KB.")
        return decoded

    def _run_ind_search(
        self,
        session: dict[str, Any],
        top: int = 12,
        *,
        reference_image_bytes: bytes | None = None,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        t0 = time.perf_counter()
        raw_brief = str(session.get("raw_brief", "")).strip()
        prop_filters = session.get("property_filters") if isinstance(session.get("property_filters"), dict) else None
        q_prop_spec = parse_property_query(raw_brief, explicit_filters=prop_filters)
        pool_k = max(top, 30)

        resp = self.context.engine.search(
            raw_brief,
            mode=str(session.get("retrieval_mode", "raw")),
            top=pool_k,
            keep_terms=session.get("keep_terms", ()),
            avoid_terms=session.get("avoid_terms", ()),
            keep_facets=session.get("keep_facets", {}),
            avoid_facets=session.get("avoid_facets", {}),
            positive_ids=session.get("pinned_ids", ()),
            negative_ids=session.get("rejected_ids", ()),
            use_feedback_rerank=bool(session.get("use_feedback_rerank", True)),
            ignored_negations=session.get("ignored_negations", ()),
        )
        payload = resp.to_dict()

        def _dedupe_cluster_hits(raw_hits: Sequence[tuple[str, float]], limit: int = 25) -> list[tuple[str, float]]:
            deduped: list[tuple[str, float]] = []
            seen_c: set[str] = set()
            for h_sid, h_score in raw_hits:
                h_card = self.context.cards.get(h_sid)
                h_cid = (h_card.physical_cluster_id or h_sid) if h_card else h_sid
                if h_cid in seen_c:
                    continue
                seen_c.add(h_cid)
                deduped.append((str(h_sid), float(h_score)))
                if len(deduped) >= limit:
                    break
            return deduped

        visual_summary: dict[str, Any] | None = None
        visual_hits: list[tuple[str, float]] = []
        composed_hits: list[tuple[str, float]] = []
        if reference_image_bytes is not None and self.context.visual_backend is not None:
            visual_summary = self.context.visual_backend.describe_image_bytes(reference_image_bytes)
            if self.context.visual_index is not None:
                q_vis = self.context.visual_backend.encode_image_bytes(reference_image_bytes)
                visual_hits = _dedupe_cluster_hits(self.context.visual_index.rank_vector(q_vis), limit=25)
                if self.context.composed_backend is not None and raw_brief:
                    try:
                        q_comp = self.context.composed_backend.encode_composed(reference_image_bytes, raw_brief)
                        composed_hits = _dedupe_cluster_hits(self.context.visual_index.rank_vector(q_comp), limit=25)
                    except (OSError, ValueError, RuntimeError):
                        composed_hits = []

        property_hits: list[tuple[str, float]] = []
        if q_prop_spec.get("has_constraints") and prop_filters:
            raw_prop_hits: list[tuple[str, float]] = []
            for p_sid, p_prof in self.context.property_profiles.items():
                comp_res = score_property_compatibility(q_prop_spec, p_prof)
                if comp_res["status"] != "violated":
                    raw_prop_hits.append((p_sid, float(comp_res["score"])))
            raw_prop_hits.sort(key=lambda item: (-item[1], item[0]))
            property_hits = _dedupe_cluster_hits(raw_prop_hits, limit=25)

        by_sid: dict[str, dict[str, Any]] = {
            str(c["specimen_id"]): c for c in payload.get("candidates", ())
        }
        represented_clusters: set[str] = {
            (self.context.cards[sid].physical_cluster_id or sid)
            for sid in by_sid
            if sid in self.context.cards
        }
        text_list: list[tuple[str, float]] = [
            (str(c["specimen_id"]), float(c.get("score", 0.0))) for c in payload.get("candidates", ())
        ]
        avoid_merged = list(
            dict.fromkeys(
                [*(str(t).strip() for t in session.get("avoid_terms", ()) if str(t).strip()), *payload.get("detected_negations", ())]
            )
        )

        # Union in visual / composed / property hits even if omitted from text top-K.
        visual_only_added = 0
        for src_label, stream in (("composed", composed_hits), ("visual", visual_hits), ("property", property_hits)):
            for u_sid, u_score in stream:
                u_card = self.context.cards.get(u_sid)
                if u_card is None:
                    continue
                u_cid = u_card.physical_cluster_id or u_sid
                if u_sid in by_sid:
                    sources_list = by_sid[u_sid].setdefault("union_sources", ["text"])
                    if src_label not in sources_list:
                        sources_list.append(src_label)
                    continue
                if u_cid in represented_clusters:
                    continue
                represented_clusters.add(u_cid)
                check = evaluate_constraints(
                    u_card,
                    keep_facets=session.get("keep_facets"),
                    avoid_facets=session.get("avoid_facets"),
                    avoid_terms=avoid_merged,
                )
                by_sid[u_sid] = {
                    "specimen_id": u_sid,
                    "rank": 999,
                    "score": round(float(u_score), 6),
                    "base_score": round(float(u_score), 6),
                    "matched_terms": [],
                    "constraint_check": check.to_dict(),
                    "card": u_card.to_public_dict(),
                    "union_sources": [src_label],
                }
                if src_label in ("visual", "composed"):
                    visual_only_added += 1

        for c in by_sid.values():
            c.setdefault("union_sources", ["text"])

        # Weighted RRF over active retrieval streams
        rrf_scores: dict[str, float] = defaultdict(float)
        stream_weights: list[tuple[float, Sequence[tuple[str, float]]]] = []
        if text_list:
            stream_weights.append((1.0, text_list))
        if composed_hits:
            stream_weights.append((0.90, composed_hits))
        if visual_hits:
            stream_weights.append((0.75, visual_hits))
        if property_hits:
            stream_weights.append((0.35, property_hits))
        for wt, ranking in stream_weights:
            for r_idx, (r_sid, _) in enumerate(ranking, start=1):
                if r_sid in by_sid:
                    rrf_scores[r_sid] += wt / float(60 + r_idx)

        explicit_filter_active = bool(prop_filters)
        clean_cands: list[dict[str, Any]] = []
        viol_cands: list[dict[str, Any]] = []
        for sid, cand in by_sid.items():
            card = self.context.cards.get(sid)
            prof = self.context.property_profiles.get(sid) or (
                extract_specimen_properties(card) if card is not None else None
            )
            comp_res = score_property_compatibility(q_prop_spec, prof) if prof is not None else {
                "score": 0.5,
                "status": "unconstrained",
                "matched": [],
                "violated": [],
                "unverified": [],
                "provenance_tiers": [],
            }
            conflicts = (
                [cf for cf in detect_cross_modal_conflicts(card, prof) if cf.get("code") != "narrative_c_no_lab_tier_a"]
                if (card is not None and prof is not None)
                else []
            )
            cand["property_profile"] = prof.to_dict() if prof is not None else None
            cand["property_compatibility"] = comp_res
            cand["cross_modal_conflicts"] = conflicts

            base_fusion = rrf_scores.get(sid, 0.0)
            if not stream_weights:
                base_fusion = float(cand.get("score", 0.0))
            prop_delta = (
                (0.012 * (float(comp_res["score"]) - 0.5))
                if explicit_filter_active
                else (0.0005 * (float(comp_res["score"]) - 0.5))
            )
            fused_val = base_fusion + prop_delta
            cand["multimodal_rrf_score"] = round(fused_val, 6)

            is_text_viol = (cand.get("constraint_check") or {}).get("status") == "violated"
            is_prop_viol = explicit_filter_active and comp_res.get("status") == "violated"
            if is_text_viol or is_prop_viol:
                viol_cands.append(cand)
            else:
                clean_cands.append(cand)

        if len(stream_weights) > 1 or explicit_filter_active or (reference_image_bytes is not None):
            clean_cands.sort(key=lambda c: (-float(c.get("multimodal_rrf_score", 0.0)), int(c.get("rank", 999)), str(c["specimen_id"])))
            viol_cands.sort(key=lambda c: (-float(c.get("multimodal_rrf_score", 0.0)), int(c.get("rank", 999)), str(c["specimen_id"])))
        else:
            clean_cands.sort(key=lambda c: (int(c.get("rank", 999)), str(c["specimen_id"])))
            viol_cands.sort(key=lambda c: (int(c.get("rank", 999)), str(c["specimen_id"])))

        if bool(self.context.study_lock or session.get("study_locked")):
            reserved_set = {
                str(c) for c in (session.get("reserved_transfer_cluster_ids") or ()) if str(c)
            }
            if reserved_set:
                def _is_reserved(cand: Mapping[str, Any]) -> bool:
                    sid = str(cand.get("specimen_id", ""))
                    card = self.context.cards.get(sid)
                    cid = (card.physical_cluster_id if card else "") or sid
                    return cid in reserved_set

                clean_cands = [c for c in clean_cands if not _is_reserved(c)]
                viol_cands = [c for c in viol_cands if not _is_reserved(c)]
                if visual_hits:
                    visual_hits = [
                        (s, sc)
                        for s, sc in visual_hits
                        if (
                            (self.context.cards[s].physical_cluster_id or s)
                            if s in self.context.cards
                            else s
                        )
                        not in reserved_set
                    ]
                if composed_hits:
                    composed_hits = [
                        (s, sc)
                        for s, sc in composed_hits
                        if (
                            (self.context.cards[s].physical_cluster_id or s)
                            if s in self.context.cards
                            else s
                        )
                        not in reserved_set
                    ]

        ordered = (clean_cands + viol_cands)[:top]
        for idx, cand in enumerate(ordered, 1):
            cand["rank"] = idx
        payload["candidates"] = ordered
        payload["representatives"] = [c for c in ordered if c in clean_cands][:5]
        if viol_cands and not payload.get("near_counterexamples"):
            payload["near_counterexamples"] = [c for c in ordered if c in viol_cands][:3]
        payload["has_persisted_reference_image"] = bool(reference_image_bytes is not None)
        payload["composed_active"] = bool(composed_hits)
        payload["union_sources"] = {
            "text": len(text_list),
            "visual": len(visual_hits),
            "composed": len(composed_hits),
            "property": len(property_hits),
            "union_total": len(by_sid),
            "returned": len(ordered),
            "visual_only_added": visual_only_added,
        }
        payload["engine_runtime_info"] = {
            "semantic_model": self.context.semantic_encoder_model,
            "lora_weights": self.context.active_lora_label,
            "visual_backend": self.context.active_visual_label,
            "composed_ready": bool(self.context.composed_backend is not None),
        }

        candidate_ids = [str(item["specimen_id"]) for item in payload["candidates"]]
        session["last_search_candidate_ids"] = candidate_ids
        total_clusters = len(
            {card.physical_cluster_id or sid for sid, card in self.context.cards.items()}
        )
        if total_clusters >= 6 or bool(self.context.study_lock or session.get("study_locked")):
            record_exposed_clusters(session, self.context.cards, candidate_ids)
        seen_pairs = [(j["first_id"], j["second_id"]) for j in session.get("pair_judgments", ())]
        pairs = select_diagnostic_pairs(
            self.context.cards, candidate_ids, seen_pairs=seen_pairs, max_pairs=3
        )
        if visual_summary is not None:
            payload["visual_query_summary"] = visual_summary
        if visual_hits:
            payload["visual_hits"] = [
                {"specimen_id": sid, "visual_similarity": round(score, 4)}
                for sid, score in visual_hits[:5]
            ]
        if composed_hits:
            payload["composed_hits"] = [
                {"specimen_id": sid, "composed_similarity": round(score, 4)}
                for sid, score in composed_hits[:5]
            ]
        if self.context.vlm_rag_client is not None:
            try:
                payload["rag_grounding"] = synthesize_verified_multimodal_rag(
                    raw_brief,
                    payload,
                    cards=self.context.cards,
                    property_profiles=self.context.property_profiles,
                    workbook_path=self.context.workbook_path,
                    vlm_client=self.context.vlm_rag_client,
                    visual_summary=visual_summary,
                    visual_hits=visual_hits,
                )
            except (OSError, URLError, ValueError, RuntimeError):
                payload["rag_grounding"] = build_multimodal_rag_grounding(
                    raw_brief,
                    payload,
                    visual_summary=visual_summary,
                    visual_hits=visual_hits,
                    cards=self.context.cards,
                    property_profiles=self.context.property_profiles,
                )
        else:
            payload["rag_grounding"] = build_multimodal_rag_grounding(
                raw_brief,
                payload,
                visual_summary=visual_summary,
                visual_hits=visual_hits,
                cards=self.context.cards,
                property_profiles=self.context.property_profiles,
            )
        # Ambiguity nudge: words used across many different appearances/materials in this catalog get 1-click
        # clarifying facet options. Facets the user already fixed are not asked about again.
        payload["ambiguity_nudges"] = detect_query_ambiguity(
            raw_brief,
            self.context.cards,
            skip_facets=list((session.get("keep_facets") or {}).keys()),
        )
        payload["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return payload, [p.to_dict() for p in pairs]

    def _handle_ind_get(self, rest: list[str], query: Mapping[str, list[str]]) -> None:
        if not rest:
            with self.context.lock:
                self._send_json(HTTPStatus.OK, {"sessions": self.context.store.list_sessions("ind")})
            return
        sid = rest[0]
        with self.context.lock:
            session = self.context.store.load_state("ind", sid)
            if len(rest) == 1:
                search_dict = None
                pairs = None
                if str(session.get("raw_brief", "")).strip() or session.get("keep_terms"):
                    search_dict, pairs = self._run_ind_search(session)
                self._send_json(
                    HTTPStatus.OK,
                    self.context.ind_view(session, search_payload=search_dict, diagnostic_pairs=pairs),
                )
                return
            if len(rest) == 2 and rest[1] == "export":
                fmt = query.get("format", ["json"])[0]
                if fmt == "md":
                    md = export_brief_markdown(session, self.context.cards).encode("utf-8")
                    self._send_bytes(
                        HTTPStatus.OK,
                        "text/markdown; charset=utf-8",
                        md,
                        extra_headers={
                            "Content-Disposition": f'attachment; filename="cmf-ind-{sid}.md"'
                        },
                    )
                else:
                    self._send_json(HTTPStatus.OK, export_brief_dict(session, self.context.cards))
                return
        self._send_error_json(HTTPStatus.NOT_FOUND, "Unknown individual endpoint")

    def _handle_ind_post(self, rest: list[str], body: dict[str, Any]) -> None:
        if not rest:
            with self.context.lock:
                session = create_ind_session(
                    condition=str(body.get("condition", "diagnostic_pair")),
                    retrieval_mode=str(body.get("retrieval_mode", "raw")),
                    raw_brief=str(body.get("raw_brief", "")),
                    use_feedback_rerank=bool(body.get("use_feedback_rerank", True)),
                    study_locked=bool(self.context.study_lock or body.get("study_locked", False)),
                    reserved_transfer_cluster_ids=select_reserved_transfer_clusters(
                        self.context.cards
                    ),
                )
                search_dict = None
                pairs = None
                if session["raw_brief"]:
                    search_dict, pairs = self._run_ind_search(session)
                self.context.store.save_state("ind", session)
                self.context.store.append_event(
                    session_id=str(session["session_id"]),
                    track="ind",
                    condition=str(session["condition"]),
                    event_type="session_created",
                    actor_id="user",
                    candidates_shown=session["last_search_candidate_ids"],
                    reason=str(session["raw_brief"]),
                    visibility_scope="private",
                    approval_state="user_authored",
                    payload={"retrieval_mode": session["retrieval_mode"]},
                )
                self._send_json(
                    HTTPStatus.CREATED,
                    self.context.ind_view(session, search_payload=search_dict, diagnostic_pairs=pairs),
                )
                return

        sid = rest[0]
        if len(rest) != 2:
            self._send_error_json(HTTPStatus.NOT_FOUND, "Unknown individual endpoint")
            return
        endpoint = rest[1]

        with self.context.lock:
            session = self.context.store.load_state("ind", sid)
            if endpoint == "search":
                is_locked = bool(self.context.study_lock or session.get("study_locked"))
                if is_locked:
                    if "condition" in body and str(body["condition"]) != str(session.get("condition")):
                        raise ValueError("Study lock is active: condition cannot be changed.")
                    if "retrieval_mode" in body and str(body["retrieval_mode"]) != str(session.get("retrieval_mode")):
                        raise ValueError("Study lock is active: retrieval_mode cannot be changed.")
                if "raw_brief" in body:
                    session["raw_brief"] = str(body["raw_brief"]).strip()
                if "keep_terms" in body:
                    session["keep_terms"] = [str(t).strip() for t in body["keep_terms"] if str(t).strip()]
                if "avoid_terms" in body:
                    session["avoid_terms"] = [str(t).strip() for t in body["avoid_terms"] if str(t).strip()]
                if "ignored_negations" in body:
                    session["ignored_negations"] = [
                        str(t).strip() for t in body["ignored_negations"] if str(t).strip()
                    ]
                if "unsure_notes" in body:
                    session["unsure_notes"] = [str(t).strip() for t in body["unsure_notes"] if str(t).strip()]
                if "keep_facets" in body and isinstance(body["keep_facets"], dict):
                    session["keep_facets"] = {
                        str(k): str(v).strip() for k, v in body["keep_facets"].items() if str(v).strip()
                    }
                if "avoid_facets" in body and isinstance(body["avoid_facets"], dict):
                    session["avoid_facets"] = {
                        str(k): str(v).strip() for k, v in body["avoid_facets"].items() if str(v).strip()
                    }
                if "retrieval_mode" in body:
                    session["retrieval_mode"] = str(body["retrieval_mode"])
                if "condition" in body:
                    session["condition"] = str(body["condition"])
                if "use_feedback_rerank" in body:
                    session["use_feedback_rerank"] = bool(body["use_feedback_rerank"])
                if "property_filters" in body:
                    pf = body.get("property_filters")
                    if isinstance(pf, dict):
                        cleaned_pf = {
                            str(k): (list(v) if isinstance(v, list) else str(v).strip())
                            for k, v in pf.items()
                            if (isinstance(v, list) and v) or (not isinstance(v, list) and str(v or "").strip())
                        }
                        if cleaned_pf:
                            session["property_filters"] = cleaned_pf
                        else:
                            session.pop("property_filters", None)
                    else:
                        session.pop("property_filters", None)
                top = max(1, min(30, int(body.get("top", 12))))
                if body.get("clear_reference_image"):
                    self.context.session_ref_images.pop(sid, None)
                    session["has_reference_image"] = False
                    ref_bytes = None
                else:
                    decoded_ref = self._decode_reference_image(body.get("reference_image_b64"))
                    if decoded_ref is not None:
                        self.context.session_ref_images[sid] = decoded_ref
                    ref_bytes = self.context.session_ref_images.get(sid)
                    session["has_reference_image"] = bool(ref_bytes is not None)
                search_dict, pairs = self._run_ind_search(
                    session, top=top, reference_image_bytes=ref_bytes
                )
                self.context.store.save_state("ind", session)
                self.context.store.append_event(
                    session_id=sid,
                    track="ind",
                    condition=str(session["condition"]),
                    event_type="search",
                    actor_id="user",
                    candidates_shown=session["last_search_candidate_ids"],
                    reason=str(session["raw_brief"]),
                    visibility_scope="private",
                    approval_state="user_authored",
                    payload={
                        "retrieval_mode": session["retrieval_mode"],
                        "use_feedback_rerank": session["use_feedback_rerank"],
                        "latency_ms": search_dict.get("latency_ms"),
                        "ambiguity_terms": [n["term"] for n in search_dict.get("ambiguity_nudges", ())],
                        "keep_facets": dict(session.get("keep_facets") or {}),
                    },
                )
                self._send_json(
                    HTTPStatus.OK,
                    self.context.ind_view(session, search_payload=search_dict, diagnostic_pairs=pairs),
                )
                return

            if endpoint == "action":
                action = str(body.get("action", ""))
                specimen_id = body.get("specimen_id")
                term = body.get("term")
                reason = str(body.get("reason", ""))
                apply_ind_action(
                    session,
                    action=action,
                    specimen_id=str(specimen_id) if specimen_id else None,
                    term=str(term) if term else None,
                    reason=reason,
                    facet=str(body["facet"]) if body.get("facet") is not None else None,
                    value=str(body["value"]) if body.get("value") is not None else None,
                    keep_value=str(body["keep_value"]) if body.get("keep_value") is not None else None,
                    avoid_value=str(body["avoid_value"]) if body.get("avoid_value") is not None else None,
                )
                search_dict = None
                pairs = None
                if action in ("apply_pair_facet", "set_keep_facet", "set_avoid_facet", "pin", "unpin", "reject", "unreject") and (
                    str(session.get("raw_brief", "")).strip()
                    or session.get("keep_terms")
                    or (sid in self.context.session_ref_images)
                ):
                    if action in ("apply_pair_facet", "set_keep_facet", "set_avoid_facet"):
                        search_dict, pairs = self._run_ind_search(
                            session, reference_image_bytes=self.context.session_ref_images.get(sid)
                        )
                self.context.store.save_state("ind", session)
                self.context.store.append_event(
                    session_id=sid,
                    track="ind",
                    condition=str(session["condition"]),
                    event_type=f"action:{action}",
                    actor_id="user",
                    candidates_shown=session.get("last_search_candidate_ids", ()),
                    selected_ids=[str(specimen_id)] if specimen_id else (),
                    reason=reason or str(term or body.get("facet") or ""),
                    visibility_scope="private",
                    approval_state="user_authored",
                )
                self._send_json(
                    HTTPStatus.OK,
                    self.context.ind_view(session, search_payload=search_dict, diagnostic_pairs=pairs),
                )
                return

            if endpoint == "judge-pair":
                first_id = str(body.get("first_id", ""))
                second_id = str(body.get("second_id", ""))
                pairs = select_diagnostic_pairs(self.context.cards, [first_id, second_id], max_pairs=1)
                computed_hyp = pairs[0].hypothesis_text if pairs else ""
                computed_warn = pairs[0].confounds_warning if pairs else ""
                computed_diff = pairs[0].differing_facets if pairs else {}
                judgment = record_ind_pair_judgment(
                    session,
                    first_id=first_id,
                    second_id=second_id,
                    choice=str(body.get("choice", "")),
                    reason=str(body.get("reason", "")),
                    visual_focus_note=str(body.get("visual_focus_note", "")),
                    visual_focus_point=body.get("visual_focus_point"),
                    ai_hypothesis=str(body.get("ai_hypothesis") or computed_hyp),
                    confounds_warning=str(body.get("confounds_warning") or computed_warn),
                    differing_facets=computed_diff,
                )
                search_dict = None
                next_pairs = None
                if str(session.get("raw_brief", "")).strip() or session.get("keep_terms") or (sid in self.context.session_ref_images):
                    search_dict, next_pairs = self._run_ind_search(
                        session, reference_image_bytes=self.context.session_ref_images.get(sid)
                    )
                self.context.store.save_state("ind", session)
                self.context.store.append_event(
                    session_id=sid,
                    track="ind",
                    condition=str(session["condition"]),
                    event_type="pair_judgment",
                    actor_id="user",
                    candidates_shown=[first_id, second_id],
                    selected_ids=[str(judgment["choice"])],
                    reason=str(judgment["reason"]),
                    visibility_scope="private",
                    approval_state="ai_proposed",
                    payload={"judgment_id": judgment["judgment_id"]},
                )
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "judgment": judgment,
                        "view": self.context.ind_view(
                            session, search_payload=search_dict, diagnostic_pairs=next_pairs
                        ),
                    },
                )
                return

            if endpoint == "hypothesis":
                item = update_ind_hypothesis(
                    session,
                    judgment_id=str(body.get("judgment_id", "")),
                    status=str(body.get("status", "")),
                    edited_hypothesis=str(body.get("edited_hypothesis", "")),
                )
                self.context.store.save_state("ind", session)
                self.context.store.append_event(
                    session_id=sid,
                    track="ind",
                    condition=str(session["condition"]),
                    event_type="hypothesis_review",
                    actor_id="user",
                    candidates_shown=[str(item["first_id"]), str(item["second_id"])],
                    reason=str(item["edited_hypothesis"] or item["ai_hypothesis"]),
                    visibility_scope="private",
                    approval_state=str(item["hypothesis_status"]),
                    payload={"judgment_id": item["judgment_id"]},
                )
                self._send_json(
                    HTTPStatus.OK,
                    {"judgment": item, "view": self.context.ind_view(session)},
                )
                return

            if endpoint == "reflection":
                refl = update_ind_reflection(
                    session,
                    reflection_type=str(body.get("reflection_type", "")),
                    note=str(body.get("note", "")),
                )
                self.context.store.save_state("ind", session)
                self.context.store.append_event(
                    session_id=sid,
                    track="ind",
                    condition=str(session["condition"]),
                    event_type="reflection",
                    actor_id="user",
                    reason=refl["note"],
                    visibility_scope="private",
                    approval_state="user_authored",
                    payload={"reflection_type": refl["type"]},
                )
                self._send_json(HTTPStatus.OK, self.context.ind_view(session))
                return

            if endpoint == "undo":
                undone = undo_ind_session(session)
                self.context.store.save_state("ind", session)
                self.context.store.append_event(
                    session_id=sid,
                    track="ind",
                    condition=str(session["condition"]),
                    event_type="undo",
                    actor_id="user",
                    candidates_shown=session.get("last_search_candidate_ids", ()),
                    visibility_scope="private",
                    approval_state="user_authored",
                    payload={"undone": undone},
                )
                self._send_json(
                    HTTPStatus.OK,
                    {"undone": undone, "view": self.context.ind_view(session)},
                )
                return

            if endpoint == "transfer":
                action = str(body.get("action", "generate"))
                if action == "generate":
                    create_ind_transfer_trials(
                        session, self.context.cards, count=max(1, min(8, int(body.get("count", 4))))
                    )
                    self.context.store.save_state("ind", session)
                elif action == "judge":
                    trial = record_ind_transfer_choice(
                        session,
                        trial_id=str(body.get("trial_id", "")),
                        actor_role=str(body.get("actor_role", "self")),
                        choice=str(body.get("choice", "")),
                        reason=str(body.get("reason", "")),
                    )
                    self.context.store.save_state("ind", session)
                    self.context.store.append_event(
                        session_id=sid,
                        track="ind",
                        condition=str(session["condition"]),
                        event_type="transfer_judgment",
                        actor_id=str(body.get("actor_role", "self")),
                        candidates_shown=[str(trial["first_id"]), str(trial["second_id"])],
                        selected_ids=[str(body.get("choice", ""))],
                        reason=str(body.get("reason", "")),
                        visibility_scope="private",
                        approval_state="user_authored",
                    )
                else:
                    raise ValueError(f"Unsupported transfer action: {action}")
                self._send_json(HTTPStatus.OK, self.context.ind_view(session))
                return

        self._send_error_json(HTTPStatus.NOT_FOUND, "Unknown individual endpoint")

    def _handle_grp_get(self, rest: list[str], query: Mapping[str, list[str]]) -> None:
        if not rest:
            with self.context.lock:
                self._send_json(HTTPStatus.OK, {"sessions": self.context.store.list_sessions("grp")})
            return
        sid = rest[0]
        viewer = query.get("viewer", [None])[0]
        with self.context.lock:
            session = self.context.store.load_state("grp", sid)
            auth_role, locked_member = self._resolve_grp_auth(session, query)
            if auth_role == "member":
                viewer = locked_member
            if len(rest) == 1:
                self._send_json(
                    HTTPStatus.OK,
                    self.context.grp_view(session, viewer_id=viewer, auth_role=auth_role),
                )
                return
            if len(rest) == 2 and rest[1] == "export":
                fmt = query.get("format", ["json"])[0]
                if fmt == "md":
                    md = export_decision_record_markdown(session, self.context.cards).encode("utf-8")
                    self._send_bytes(
                        HTTPStatus.OK,
                        "text/markdown; charset=utf-8",
                        md,
                        extra_headers={
                            "Content-Disposition": f'attachment; filename="cmf-grp-{sid}.md"'
                        },
                    )
                else:
                    self._send_json(
                        HTTPStatus.OK, export_decision_record_dict(session, self.context.cards)
                    )
                return
        self._send_error_json(HTTPStatus.NOT_FOUND, "Unknown group endpoint")

    def _handle_grp_post(
        self, rest: list[str], body: dict[str, Any], query: Mapping[str, list[str]] = {}
    ) -> None:
        if not rest:
            with self.context.lock:
                session = create_grp_session(
                    project_brief=str(body.get("project_brief", "")),
                    required_constraints=body.get("required_constraints", ()),
                    members=body.get("members"),
                    condition=str(body.get("condition", "blind_reveal_diagnostic_rules")),
                    study_locked=bool(self.context.study_lock or body.get("study_locked", False)),
                    reserved_transfer_cluster_ids=select_reserved_transfer_clusters(
                        self.context.cards
                    ),
                )
                self.context.store.save_state("grp", session)
                self.context.store.append_event(
                    session_id=str(session["session_id"]),
                    track="grp",
                    condition=str(session["condition"]),
                    event_type="session_created",
                    actor_id="facilitator",
                    reason=str(session["project_brief"]),
                    visibility_scope="shared",
                    approval_state="user_authored",
                )
                self._send_json(HTTPStatus.CREATED, self.context.grp_view(session))
                return

        sid = rest[0]
        if len(rest) != 2:
            self._send_error_json(HTTPStatus.NOT_FOUND, "Unknown group endpoint")
            return
        endpoint = rest[1]

        with self.context.lock:
            session = self.context.store.load_state("grp", sid)
            auth_role, locked_member = self._resolve_grp_auth(session, query)
            if endpoint == "submit":
                member_id = str(body.get("member_id", ""))
                if auth_role == "member" and member_id != locked_member:
                    raise PermissionError("Token is restricted to another member.")
                sub = submit_grp_member(
                    session,
                    member_id=member_id,
                    brief_text=str(body.get("brief_text", "")),
                    personal_picks=body.get("personal_picks", ()),
                    project_fit_picks=body.get("project_fit_picks", ()),
                    must_constraints=body.get("must_constraints", ()),
                    reasons=body.get("reasons"),
                    peer_predictions=body.get("peer_predictions"),
                )
                total_clusters = len(
                    {c.physical_cluster_id or s for s, c in self.context.cards.items()}
                )
                if total_clusters >= 6 or bool(
                    self.context.study_lock or session.get("study_locked")
                ):
                    record_exposed_clusters(
                        session,
                        self.context.cards,
                        list(sub.get("personal_picks", ()))
                        + list(sub.get("project_fit_picks", ())),
                    )
                self.context.store.save_state("grp", session)
                self.context.store.append_event(
                    session_id=sid,
                    track="grp",
                    condition=str(session["condition"]),
                    event_type="member_submit",
                    actor_id=member_id,
                    selected_ids=sub["project_fit_picks"],
                    reason=str(sub["brief_text"]),
                    visibility_scope="private",
                    approval_state="user_authored",
                )
                self._send_json(
                    HTTPStatus.OK,
                    self.context.grp_view(session, viewer_id=member_id, auth_role=auth_role),
                )
                return

            if endpoint == "reveal":
                if auth_role == "member":
                    raise PermissionError("Simultaneous reveal is restricted to the facilitator.")
                t0 = time.perf_counter()
                reveal_grp_session(
                    session, self.context.cards, text_encoder=self.context.text_encoder
                )
                total_clusters = len(
                    {c.physical_cluster_id or s for s, c in self.context.cards.items()}
                )
                if total_clusters >= 6 or bool(
                    self.context.study_lock or session.get("study_locked")
                ):
                    exposed_sids: list[str] = []
                    for diag in session.get("diagnosis_items", ()):
                        for key in ("left_id", "right_id", "specimen_id"):
                            if diag.get(key):
                                exposed_sids.append(str(diag[key]))
                        bp = diag.get("boundary_pair")
                        if isinstance(bp, Mapping):
                            for bp_key in ("first_id", "second_id"):
                                if bp.get(bp_key):
                                    exposed_sids.append(str(bp[bp_key]))
                        for s_item in diag.get("pair", ()) or ():
                            exposed_sids.append(str(s_item))
                    for sub_entry in dict(session.get("submissions", {})).values():
                        exposed_sids.extend(
                            str(x) for x in sub_entry.get("personal_picks", ()) or ()
                        )
                        exposed_sids.extend(
                            str(x) for x in sub_entry.get("project_fit_picks", ()) or ()
                        )
                    record_exposed_clusters(session, self.context.cards, exposed_sids)
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                self.context.store.save_state("grp", session)
                self.context.store.append_event(
                    session_id=sid,
                    track="grp",
                    condition=str(session["condition"]),
                    event_type="simultaneous_reveal",
                    actor_id="system",
                    visibility_scope="shared",
                    approval_state="ai_proposed",
                    payload={
                        "diagnoses": len(session["diagnosis_items"]),
                        "peer_metrics": session["peer_prediction_metrics"],
                        "latency_ms": latency_ms,
                    },
                )
                view = self.context.grp_view(session, auth_role=auth_role)
                view["reveal_latency_ms"] = latency_ms
                self._send_json(HTTPStatus.OK, view)
                return

            if endpoint == "confirm-diagnosis":
                member_id = str(body.get("member_id", ""))
                if auth_role == "member" and member_id != locked_member:
                    raise PermissionError("Token is restricted to another member.")
                item = confirm_grp_diagnosis(
                    session,
                    diagnosis_id=str(body.get("diagnosis_id", "")),
                    member_id=member_id,
                    status=str(body.get("status", "")),
                    note=str(body.get("note", "")),
                )
                self.context.store.save_state("grp", session)
                self.context.store.append_event(
                    session_id=sid,
                    track="grp",
                    condition=str(session["condition"]),
                    event_type="confirm_diagnosis",
                    actor_id=member_id,
                    reason=str(body.get("note", "")),
                    visibility_scope="shared",
                    approval_state=str(body.get("status", "user_approved")),
                    payload={"diagnosis_id": item["diagnosis_id"]},
                )
                self._send_json(
                    HTTPStatus.OK,
                    self.context.grp_view(session, viewer_id=locked_member, auth_role=auth_role),
                )
                return

            if endpoint == "rules":
                action = str(body.get("action", "upsert"))
                if action == "draft_from_diagnosis":
                    rule = _draft_rule_from_diagnosis(
                        session, self.context.cards, str(body.get("diagnosis_id", ""))
                    )
                elif action == "upsert":
                    author = str(body.get("author", locked_member or "team"))
                    if auth_role == "member" and author != locked_member:
                        raise PermissionError("Token is restricted to another member.")
                    rule = upsert_grp_rule(
                        session,
                        rule_id=body.get("rule_id"),
                        scope=str(body.get("scope", "")),
                        statement=str(body.get("statement", "")),
                        include_keywords=body.get("include_keywords", ()),
                        exclude_keywords=body.get("exclude_keywords", ()),
                        positive_ids=body.get("positive_ids", ()),
                        counterexample_ids=body.get("counterexample_ids", ()),
                        deferred_reason=str(body.get("deferred_reason", "")),
                        status=str(body.get("status", "ai_draft")),
                        author=author,
                    )
                else:
                    raise ValueError(f"Unsupported rules action: {action}")
                self.context.store.save_state("grp", session)
                self.context.store.append_event(
                    session_id=sid,
                    track="grp",
                    condition=str(session["condition"]),
                    event_type="rule_upsert",
                    actor_id=str(rule["author"]),
                    selected_ids=rule["positive_ids"],
                    reason=str(rule["statement"]),
                    visibility_scope="shared",
                    approval_state=(
                        "ai_proposed" if rule["status"] == "ai_draft" else "user_approved"
                    ),
                    payload={"rule_id": rule["rule_id"], "version": rule["version"]},
                )
                self._send_json(
                    HTTPStatus.OK,
                    self.context.grp_view(session, viewer_id=locked_member, auth_role=auth_role),
                )
                return

            if endpoint == "physical-check":
                actor_id = str(body.get("actor_id", locked_member or "team"))
                if auth_role == "member" and actor_id != locked_member:
                    raise PermissionError("Token is restricted to another member.")
                add_grp_physical_check(
                    session,
                    specimen_id=str(body.get("specimen_id", "")),
                    reason=str(body.get("reason", "")),
                    actor_id=actor_id,
                )
                self.context.store.save_state("grp", session)
                self.context.store.append_event(
                    session_id=sid,
                    track="grp",
                    condition=str(session["condition"]),
                    event_type="grp_physical_check",
                    actor_id=actor_id,
                    selected_ids=[str(body.get("specimen_id", ""))],
                    reason=str(body.get("reason", "")),
                    visibility_scope="shared",
                    approval_state="user_authored",
                )
                self._send_json(
                    HTTPStatus.OK,
                    self.context.grp_view(session, viewer_id=locked_member, auth_role=auth_role),
                )
                return

            if endpoint == "transfer":
                action = str(body.get("action", "generate"))
                viewer_id: str | None = locked_member
                if action in ("generate", "reveal_transfer") and auth_role == "member":
                    raise PermissionError("Transfer control is restricted to the facilitator.")
                if action == "generate":
                    create_grp_transfer_trials(
                        session, self.context.cards, count=max(1, min(8, int(body.get("count", 4))))
                    )
                    self.context.store.save_state("grp", session)
                elif action == "judge":
                    member_id = str(body.get("member_id", ""))
                    if auth_role == "member" and member_id != locked_member:
                        raise PermissionError("Token is restricted to another member.")
                    viewer_id = member_id
                    trial = record_grp_transfer_judgment(
                        session,
                        trial_id=str(body.get("trial_id", "")),
                        member_id=member_id,
                        decision=str(body.get("decision", "")),
                        applied_rule_ids=body.get("applied_rule_ids", ()),
                        constraints_met=bool(body.get("constraints_met", True)),
                        reason=str(body.get("reason", "")),
                    )
                    self.context.store.save_state("grp", session)
                    self.context.store.append_event(
                        session_id=sid,
                        track="grp",
                        condition=str(session["condition"]),
                        event_type="grp_transfer_judgment",
                        actor_id=member_id,
                        candidates_shown=[str(trial["specimen_id"])],
                        selected_ids=[str(body.get("decision", ""))],
                        reason=str(body.get("reason", "")),
                        visibility_scope="private",
                        approval_state="user_authored",
                    )
                elif action == "reveal_transfer":
                    reveal_grp_transfer(session)
                    self.context.store.save_state("grp", session)
                    self.context.store.append_event(
                        session_id=sid,
                        track="grp",
                        condition=str(session["condition"]),
                        event_type="grp_transfer_reveal",
                        actor_id="facilitator",
                        visibility_scope="shared",
                        approval_state="user_authored",
                    )
                else:
                    raise ValueError(f"Unsupported transfer action: {action}")
                self._send_json(
                    HTTPStatus.OK,
                    self.context.grp_view(session, viewer_id=viewer_id, auth_role=auth_role),
                )
                return

        self._send_error_json(HTTPStatus.NOT_FOUND, "Unknown group endpoint")


class _QuietThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def create_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    catalog_dir: Path = DEFAULT_CATALOG,
    workbook_path: Path | None = None,
    use_workbook: bool = True,
    sessions_dir: Path | None = None,
    embedding_caches: tuple[str, ...] = (),
    visual_cache: Path | None = None,
    ollama_model: str | None = None,
    transformers_model: str | None = None,
    device: str = "auto",
    matryoshka_dim: int | None = None,
    study_lock: bool = False,
    lora_weights: Path | None = None,
    composed_lora_weights: Path | None = None,
    vlm_rag_model: str | None = None,
) -> tuple[ThreadingHTTPServer, StudioContext]:
    resolved_catalog = catalog_dir.expanduser()
    resolved_wb = (
        workbook_path.expanduser()
        if workbook_path is not None
        else (discover_default_workbook(resolved_catalog) if use_workbook else None)
    )
    context = build_context(
        resolved_catalog,
        workbook_path=resolved_wb,
        sessions_dir=sessions_dir,
        embedding_caches=embedding_caches,
        visual_cache=visual_cache,
        ollama_model=ollama_model,
        transformers_model=transformers_model,
        device=device,
        matryoshka_dim=matryoshka_dim,
        study_lock=study_lock,
        lora_weights=lora_weights,
        composed_lora_weights=composed_lora_weights,
        vlm_rag_model=vlm_rag_model,
    )
    handler = partial(CMFRequestHandler, context=context)
    server = _QuietThreadingHTTPServer((host, port), handler)
    return server, context


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--workbook", type=Path)
    parser.add_argument("--no-workbook", action="store_true")
    parser.add_argument("--sessions-dir", type=Path, default=DEFAULT_SESSIONS_DIR)
    parser.add_argument(
        "--embedding-cache",
        action="append",
        default=[],
        help="Optional outside-repo cache spec (<name>=<path> or <path>) to expose in studio modes",
    )
    parser.add_argument(
        "--visual-cache",
        type=Path,
        help="Optional outside-repo CMF visual feature cache JSON for reference-photo RAG",
    )
    parser.add_argument("--ollama-model", help="Optional Ollama model override for cached dense modes")
    parser.add_argument(
        "--transformers-model",
        help="Optional local cached HuggingFace model ID (e.g., BAAI/bge-m3) for Track B semantic similarity",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cpu", "mps", "cuda"),
        help="Device for optional local Transformers backend (default: auto)",
    )
    parser.add_argument("--matryoshka-dim", type=int, help="Optional Matryoshka truncation dim")
    parser.add_argument(
        "--lora-weights",
        type=Path,
        help="Optional EG2 LoRA checkpoint (.pt) for live semantic & interleaved composed image+text search",
    )
    parser.add_argument(
        "--composed-lora-weights",
        type=Path,
        help="Optional dedicated EG2-CMF-v3 CIR LoRA checkpoint (.pt) routed exclusively to reference-photo + text edits",
    )
    parser.add_argument(
        "--vlm-rag-model",
        help="Optional local loopback Ollama VLM (e.g., gemma4:e4b) for Verifier-Gated Multimodal RAG synthesis",
    )
    parser.add_argument(
        "--study-lock",
        action="store_true",
        help="Lock experiment condition and retrieval mode across sessions during pilot runs",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="Open studio URL in local browser")
    args = parser.parse_args(argv)

    try:
        server, context = create_server(
            host=args.host,
            port=args.port,
            catalog_dir=args.catalog,
            workbook_path=args.workbook,
            use_workbook=not args.no_workbook,
            sessions_dir=args.sessions_dir,
            embedding_caches=tuple(args.embedding_cache),
            visual_cache=args.visual_cache,
            ollama_model=args.ollama_model,
            transformers_model=args.transformers_model,
            device=args.device,
            matryoshka_dim=args.matryoshka_dim,
            study_lock=args.study_lock,
            lora_weights=args.lora_weights,
            composed_lora_weights=args.composed_lora_weights,
            vlm_rag_model=args.vlm_rag_model,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")

    actual_host, actual_port = server.server_address[:2]
    url = f"http://{actual_host}:{actual_port}/"
    photos = sum(c.image_ref is not None for c in context.cards.values())
    semantic_note = f", semantic={context.semantic_encoder_model}" if context.semantic_encoder_model else ""
    print(
        f"CMF Studio ready at {url} "
        f"(specimens={len(context.cards)}, clusters={context.physical_clusters}, "
        f"verified_photos={photos}{semantic_note}, hash={context.dataset_hash})"
    )
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nCMF Studio stopped.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
