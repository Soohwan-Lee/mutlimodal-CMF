"""Session persistence, M2 event telemetry, and Individual/Group criteria engines."""

from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from random import Random
import re
import secrets
import unicodedata
from uuid import uuid4

from cmf.evidence import EvidenceCard
from cmf.generation import _words
from cmf.nlp_alignment import (
    audit_rule_alignment,
    build_lexicon_referent_bridge,
    compute_alignment_trajectory,
    detect_scope_aspect_conflicts,
    extract_cmf_claims,
    find_shared_term_referent_splits,
)
from cmf.retrieval import (
    evaluate_constraints,
    parse_negated_clauses,
    select_diagnostic_pairs,
)
from cmf.splits import git_head_short


DEFAULT_SESSIONS_DIR = Path.home() / "Desktop" / "CMF-private" / "sessions"
IND_CONDITIONS = ("list", "free_compare", "diagnostic_pair", "hypothesis_committee")
GRP_CONDITIONS = ("shared_board", "blind_reveal", "blind_reveal_diagnostic_rules")
PAIR_CHOICES = ("A", "B", "both", "neither", "physical_check")
APPROVAL_STATES = (
    "ai_proposed",
    "user_approved",
    "user_rejected",
    "user_edited",
    "user_authored",
)
TRANSFER_DECISIONS = ("accept", "reject", "physical_check")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _token_and_bigram_set(text: str) -> set[str]:
    words = _words(text)
    grams = set(words)
    for word in words:
        for width in (2, 3):
            for start in range(len(word) - width + 1):
                grams.add(word[start : start + width])
    return grams


def _jaccard(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 0.0
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def validate_external_dir(path: Path) -> Path:
    """Ensure session logs and state files are always written outside the git repository."""
    expanded = path.expanduser()
    if expanded.is_symlink():
        raise ValueError("Sessions directory cannot be a symbolic link.")
    resolved = expanded.resolve()
    repository = Path(__file__).resolve().parents[1]
    if resolved.is_relative_to(repository):
        raise ValueError("Sessions directory must reside outside this repository.")
    return resolved


class SessionStore:
    """Manage private session snapshots and append-only M2 JSONL telemetry logs."""

    def __init__(
        self,
        sessions_dir: Path | None = None,
        *,
        dataset_hash: str = "",
        engine_version: str | None = None,
    ):
        self.base_dir = validate_external_dir(sessions_dir or DEFAULT_SESSIONS_DIR)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.dataset_hash = dataset_hash
        self.engine_version = engine_version or git_head_short() or "local"

    def _state_path(self, track: str, session_id: str) -> Path:
        safe_id = "".join(ch for ch in session_id if ch.isalnum() or ch in ("-", "_"))
        if not safe_id or safe_id != session_id:
            raise ValueError("Invalid session_id.")
        return self.base_dir / f"{track}_{safe_id}.state.json"

    def _events_path(self, track: str, session_id: str) -> Path:
        safe_id = "".join(ch for ch in session_id if ch.isalnum() or ch in ("-", "_"))
        if not safe_id or safe_id != session_id:
            raise ValueError("Invalid session_id.")
        return self.base_dir / f"{track}_{safe_id}.events.jsonl"

    def save_state(self, track: str, state: Mapping[str, object]) -> None:
        session_id = str(state["session_id"])
        target = self._state_path(track, session_id)
        tmp = target.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(state, handle, ensure_ascii=False, indent=2)
        os.replace(tmp, target)

    def load_state(self, track: str, session_id: str) -> dict[str, object]:
        target = self._state_path(track, session_id)
        if not target.is_file():
            raise KeyError(f"Session not found: {session_id}")
        with target.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    def append_event(
        self,
        *,
        session_id: str,
        track: str,
        condition: str,
        event_type: str,
        actor_id: str,
        candidates_shown: Sequence[str] = (),
        selected_ids: Sequence[str] = (),
        reason: str = "",
        visibility_scope: str = "private",
        approval_state: str = "user_authored",
        payload: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        if visibility_scope not in ("private", "shared"):
            raise ValueError(f"Invalid visibility_scope: {visibility_scope}")
        if approval_state not in APPROVAL_STATES:
            raise ValueError(f"Invalid approval_state: {approval_state}")
        record: dict[str, object] = {
            "timestamp": _utc_now(),
            "event_id": uuid4().hex[:12],
            "session_id": session_id,
            "track": track,
            "condition": condition,
            "event_type": event_type,
            "actor_id": actor_id,
            "candidates_shown": list(candidates_shown),
            "selected_ids": list(selected_ids),
            "reason": reason,
            "visibility_scope": visibility_scope,
            "approval_state": approval_state,
            "dataset_hash": self.dataset_hash,
            "engine_version": self.engine_version,
            "payload": dict(payload or {}),
        }
        path = self._events_path(track, session_id)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    def load_events(self, track: str, session_id: str) -> list[dict[str, object]]:
        path = self._events_path(track, session_id)
        if not path.is_file():
            return []
        with path.open("r", encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]

    def list_sessions(self, track: str) -> list[dict[str, object]]:
        if track not in ("ind", "grp"):
            raise ValueError(f"Unsupported track: {track}")
        items: list[dict[str, object]] = []
        for path in self.base_dir.glob(f"{track}_*.state.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            items.append(
                {
                    "session_id": str(data.get("session_id", "")),
                    "track": track,
                    "condition": str(data.get("condition", "")),
                    "created_at": str(data.get("created_at", "")),
                    "updated_at": str(data.get("updated_at", "")),
                    "preview": str(
                        data.get("raw_brief") or data.get("project_brief") or "(제목 없음)"
                    )[:60],
                }
            )
        items.sort(key=lambda item: item["updated_at"], reverse=True)
        return items

    def append_annotation(
        self,
        *,
        query: str,
        relevant_ids: Sequence[str],
        avoid_ids: Sequence[str] = (),
        notes: str = "",
        actor_id: str = "annotator",
    ) -> dict[str, object]:
        clean_query = query.strip()
        rel = list(dict.fromkeys(str(x).strip() for x in relevant_ids if str(x).strip()))
        avoid = list(dict.fromkeys(str(x).strip() for x in avoid_ids if str(x).strip()))
        if not clean_query or not rel:
            raise ValueError("Annotation requires non-empty query and relevant_ids.")
        record: dict[str, object] = {
            "timestamp": _utc_now(),
            "query_id": f"Q-{uuid4().hex[:8]}",
            "query": clean_query,
            "relevant_ids": rel,
            "avoid_ids": avoid,
            "notes": notes.strip(),
            "actor_id": actor_id.strip() or "annotator",
            "dataset_hash": self.dataset_hash,
        }
        path = self.base_dir / "independent_queries.jsonl"
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    def summarize_annotations(self) -> dict[str, object]:
        """Return privacy-safe counts of collected independent queries without exposing raw text."""
        path = self.base_dir / "independent_queries.jsonl"
        counts_by_type: dict[str, int] = {"photo": 0, "brief": 0, "cir": 0, "other": 0}
        total = 0
        recent_ids: list[str] = []
        if path.is_file():
            with path.open("r", encoding="utf-8") as handle:
                for raw_line in handle:
                    stripped = raw_line.strip()
                    if not stripped:
                        continue
                    try:
                        row = json.loads(stripped)
                    except json.JSONDecodeError:
                        continue
                    total += 1
                    qid = str(row.get("query_id") or f"Q-{total:03d}")
                    recent_ids.append(qid)
                    notes = str(row.get("notes", "")).casefold()
                    matched = "other"
                    for candidate in ("photo", "brief", "cir"):
                        if f"type={candidate}" in notes or f"type = {candidate}" in notes:
                            matched = candidate
                            break
                    counts_by_type[matched] += 1
        return {
            "total": total,
            "by_type": counts_by_type,
            "recent_query_ids": recent_ids[-8:],
        }


# ---------------------------------------------------------------------------
# Track A: Individual Intent Studio
# ---------------------------------------------------------------------------

_IND_UNDO_KEYS = (
    "raw_brief",
    "keep_terms",
    "avoid_terms",
    "ignored_negations",
    "unsure_notes",
    "keep_facets",
    "avoid_facets",
    "pinned_ids",
    "rejected_ids",
    "specimen_notes",
    "physical_check_queue",
    "pair_judgments",
)


def _snapshot_ind(session: Mapping[str, object]) -> dict[str, object]:
    return json.loads(json.dumps({key: session[key] for key in _IND_UNDO_KEYS}, ensure_ascii=False))


def _push_ind_undo(session: dict[str, object]) -> None:
    stack: list[dict[str, object]] = session.setdefault("undo_stack", [])  # type: ignore[assignment]
    stack.append(_snapshot_ind(session))
    if len(stack) > 50:
        del stack[0]


def _cluster_id(sid: str, cards: Mapping[str, EvidenceCard]) -> str:
    card = cards.get(sid)
    return (card.physical_cluster_id or sid) if card is not None else sid


def select_reserved_transfer_clusters(
    cards: Mapping[str, EvidenceCard],
    *,
    count: int = 16,
    seed: int = 2026,
) -> list[str]:
    """Deterministically reserve a category-stratified holdout set of physical cluster IDs."""
    by_cat: dict[str, list[str]] = defaultdict(list)
    seen_c: set[str] = set()
    for sid in sorted(cards):
        card = cards[sid]
        cid = card.physical_cluster_id or sid
        if cid in seen_c:
            continue
        seen_c.add(cid)
        by_cat[card.category or "기타"].append(cid)

    total_clusters = len(seen_c)
    target_count = min(max(0, int(count)), max(0, total_clusters // 3))
    if target_count <= 0:
        return []

    rng = Random(seed)
    cat_order = sorted(by_cat)
    for cat in cat_order:
        rng.shuffle(by_cat[cat])

    selected: list[str] = []
    idx_by_cat = {cat: 0 for cat in cat_order}
    while len(selected) < target_count:
        progressed = False
        for cat in cat_order:
            pos = idx_by_cat[cat]
            lst = by_cat[cat]
            if pos < len(lst):
                selected.append(lst[pos])
                idx_by_cat[cat] = pos + 1
                progressed = True
                if len(selected) >= target_count:
                    break
        if not progressed:
            break
    return selected


def record_exposed_clusters(
    session: dict[str, object],
    cards: Mapping[str, EvidenceCard],
    specimen_ids: Sequence[str],
) -> list[str]:
    """Record physical cluster IDs shown to participants to guarantee zero leakage into transfer trials."""
    exposed: list[str] = list(session.get("exposed_cluster_ids", ()))  # type: ignore[arg-type]
    seen_c = set(exposed)
    for sid in specimen_ids:
        cid = _cluster_id(str(sid), cards)
        if cid not in seen_c:
            seen_c.add(cid)
            exposed.append(cid)
    session["exposed_cluster_ids"] = exposed
    return exposed


def create_ind_session(
    *,
    condition: str = "diagnostic_pair",
    retrieval_mode: str = "raw",
    raw_brief: str = "",
    use_feedback_rerank: bool = True,
    study_locked: bool = False,
    reserved_transfer_cluster_ids: Sequence[str] = (),
) -> dict[str, object]:
    if condition not in IND_CONDITIONS:
        raise ValueError(f"Unsupported individual condition: {condition}")
    now = _utc_now()
    return {
        "session_id": uuid4().hex[:12],
        "track": "ind",
        "created_at": now,
        "updated_at": now,
        "condition": condition,
        "retrieval_mode": retrieval_mode,
        "use_feedback_rerank": use_feedback_rerank,
        "study_locked": bool(study_locked),
        "raw_brief": raw_brief.strip(),
        "keep_terms": [],
        "avoid_terms": [],
        "ignored_negations": [],
        "unsure_notes": [],
        "keep_facets": {},
        "avoid_facets": {},
        "pinned_ids": [],
        "rejected_ids": [],
        "specimen_notes": {},
        "physical_check_queue": [],
        "pair_judgments": [],
        "transfer_trials": [],
        "reserved_transfer_cluster_ids": list(reserved_transfer_cluster_ids),
        "exposed_cluster_ids": [],
        "transfer_holdout_exhausted": False,
        "reflection": {"type": "", "note": ""},
        "last_search_candidate_ids": [],
        "undo_stack": [],
    }


def apply_ind_action(
    session: dict[str, object],
    *,
    action: str,
    specimen_id: str | None = None,
    term: str | None = None,
    reason: str = "",
    facet: str | None = None,
    value: str | None = None,
    keep_value: str | None = None,
    avoid_value: str | None = None,
) -> dict[str, object]:
    """Mutate an individual session with undo support for pins, rejects, terms, facets, and queues."""
    _push_ind_undo(session)
    pinned: list[str] = session["pinned_ids"]  # type: ignore[assignment]
    rejected: list[str] = session["rejected_ids"]  # type: ignore[assignment]
    notes: dict[str, str] = session["specimen_notes"]  # type: ignore[assignment]
    queue: list[dict[str, str]] = session["physical_check_queue"]  # type: ignore[assignment]
    keep_terms: list[str] = session["keep_terms"]  # type: ignore[assignment]
    avoid_terms: list[str] = session["avoid_terms"]  # type: ignore[assignment]
    keep_facets: dict[str, str] = session.setdefault("keep_facets", {})  # type: ignore[assignment]
    avoid_facets: dict[str, str] = session.setdefault("avoid_facets", {})  # type: ignore[assignment]

    if action == "pin":
        if not specimen_id:
            raise ValueError("pin requires specimen_id")
        if specimen_id in rejected:
            rejected.remove(specimen_id)
        if specimen_id not in pinned:
            pinned.append(specimen_id)
        if reason.strip():
            notes[specimen_id] = reason.strip()
    elif action == "unpin":
        if not specimen_id:
            raise ValueError("unpin requires specimen_id")
        if specimen_id in pinned:
            pinned.remove(specimen_id)
    elif action == "reject":
        if not specimen_id:
            raise ValueError("reject requires specimen_id")
        if specimen_id in pinned:
            pinned.remove(specimen_id)
        if specimen_id not in rejected:
            rejected.append(specimen_id)
        if reason.strip():
            notes[specimen_id] = reason.strip()
    elif action == "unreject":
        if not specimen_id:
            raise ValueError("unreject requires specimen_id")
        if specimen_id in rejected:
            rejected.remove(specimen_id)
    elif action == "physical_check":
        if not specimen_id:
            raise ValueError("physical_check requires specimen_id")
        if not any(item["specimen_id"] == specimen_id for item in queue):
            queue.append(
                {
                    "specimen_id": specimen_id,
                    "reason": reason.strip() or "실물 촉감/광택/스케일 확인 필요",
                    "added_at": _utc_now(),
                }
            )
    elif action == "add_keep_term":
        clean = (term or "").strip()
        if not clean:
            raise ValueError("add_keep_term requires term")
        if clean not in keep_terms:
            keep_terms.append(clean)
    elif action == "remove_keep_term":
        clean = (term or "").strip()
        if clean in keep_terms:
            keep_terms.remove(clean)
    elif action == "add_avoid_term":
        clean = (term or "").strip()
        if not clean:
            raise ValueError("add_avoid_term requires term")
        if clean not in avoid_terms:
            avoid_terms.append(clean)
    elif action == "remove_avoid_term":
        clean = (term or "").strip()
        if clean in avoid_terms:
            avoid_terms.remove(clean)
    elif action == "ignore_negation":
        clean = (term or "").strip()
        if not clean:
            raise ValueError("ignore_negation requires term")
        ignored: list[str] = session.setdefault("ignored_negations", [])  # type: ignore[assignment]
        if clean not in ignored:
            ignored.append(clean)
    elif action == "restore_negation":
        clean = (term or "").strip()
        ignored = session.setdefault("ignored_negations", [])  # type: ignore[assignment]
        if clean in ignored:
            ignored.remove(clean)
    elif action == "clear_feedback":
        pinned.clear()
        rejected.clear()
        notes.clear()
    elif action == "set_keep_facet":
        clean_facet = (facet or "").strip()
        if not clean_facet:
            raise ValueError("set_keep_facet requires facet")
        clean_val = (value or "").strip()
        if clean_val:
            keep_facets[clean_facet] = clean_val
        else:
            keep_facets.pop(clean_facet, None)
    elif action == "set_avoid_facet":
        clean_facet = (facet or "").strip()
        if not clean_facet:
            raise ValueError("set_avoid_facet requires facet")
        clean_val = (value or "").strip()
        if clean_val:
            avoid_facets[clean_facet] = clean_val
        else:
            avoid_facets.pop(clean_facet, None)
    elif action == "apply_pair_facet":
        clean_facet = (facet or "").strip()
        if not clean_facet:
            raise ValueError("apply_pair_facet requires facet")
        clean_keep = (keep_value or "").strip()
        clean_avoid = (avoid_value or "").strip()
        if clean_keep:
            keep_facets[clean_facet] = clean_keep
        if clean_avoid:
            avoid_facets[clean_facet] = clean_avoid
    else:
        session["undo_stack"].pop()  # type: ignore[union-attr]
        raise ValueError(f"Unsupported action: {action}")

    session["updated_at"] = _utc_now()
    return session


def record_ind_pair_judgment(
    session: dict[str, object],
    *,
    first_id: str,
    second_id: str,
    choice: str,
    reason: str = "",
    visual_focus_note: str = "",
    visual_focus_point: Mapping[str, object] | None = None,
    ai_hypothesis: str = "",
    confounds_warning: str = "",
    differing_facets: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, object]:
    if choice not in PAIR_CHOICES:
        raise ValueError(f"Invalid pair choice: {choice}")
    _push_ind_undo(session)
    pinned: list[str] = session["pinned_ids"]  # type: ignore[assignment]
    rejected: list[str] = session["rejected_ids"]  # type: ignore[assignment]
    queue: list[dict[str, str]] = session["physical_check_queue"]  # type: ignore[assignment]
    notes: dict[str, str] = session["specimen_notes"]  # type: ignore[assignment]

    if choice == "A":
        if first_id not in pinned:
            pinned.append(first_id)
        if second_id not in rejected and second_id not in pinned:
            rejected.append(second_id)
    elif choice == "B":
        if second_id not in pinned:
            pinned.append(second_id)
        if first_id not in rejected and first_id not in pinned:
            rejected.append(first_id)
    elif choice == "both":
        for sid in (first_id, second_id):
            if sid not in pinned:
                pinned.append(sid)
    elif choice == "neither":
        for sid in (first_id, second_id):
            if sid in pinned:
                pinned.remove(sid)
            if sid not in rejected:
                rejected.append(sid)
    elif choice == "physical_check":
        for sid in (first_id, second_id):
            if not any(item["specimen_id"] == sid for item in queue):
                queue.append(
                    {
                        "specimen_id": sid,
                        "reason": reason.strip() or "쌍 비교 중 실물 확인 보류",
                        "added_at": _utc_now(),
                    }
                )

    if reason.strip():
        target = first_id if choice == "A" else (second_id if choice == "B" else "")
        if target:
            notes[target] = reason.strip()

    clean_point: dict[str, object] | None = None
    if visual_focus_point and visual_focus_point.get("side") in ("A", "B"):
        clean_point = {
            "side": str(visual_focus_point["side"]),
            "x": round(max(0.0, min(1.0, float(visual_focus_point.get("x", 0.5)))), 4),
            "y": round(max(0.0, min(1.0, float(visual_focus_point.get("y", 0.5)))), 4),
        }

    entry = {
        "judgment_id": uuid4().hex[:10],
        "first_id": first_id,
        "second_id": second_id,
        "choice": choice,
        "reason": reason.strip(),
        "visual_focus_note": visual_focus_note.strip(),
        "visual_focus_point": clean_point,
        "hypothesis_revealed_after_choice": True,
        "ai_hypothesis": ai_hypothesis,
        "confounds_warning": confounds_warning,
        "differing_facets": {
            str(k): [str(v) for v in vals]
            for k, vals in (differing_facets or {}).items()
        },
        "hypothesis_status": "ai_proposed",
        "edited_hypothesis": "",
        "timestamp": _utc_now(),
    }
    session["pair_judgments"].append(entry)  # type: ignore[union-attr]
    session["updated_at"] = _utc_now()
    return entry


def update_ind_hypothesis(
    session: dict[str, object],
    *,
    judgment_id: str,
    status: str,
    edited_hypothesis: str = "",
) -> dict[str, object]:
    if status not in ("user_approved", "user_edited", "user_rejected"):
        raise ValueError(f"Invalid hypothesis review status: {status}")
    judgments: list[dict[str, object]] = session["pair_judgments"]  # type: ignore[assignment]
    for item in judgments:
        if item["judgment_id"] == judgment_id:
            _push_ind_undo(session)
            item["hypothesis_status"] = status
            item["edited_hypothesis"] = edited_hypothesis.strip()
            session["updated_at"] = _utc_now()
            return item
    raise KeyError(f"Pair judgment not found: {judgment_id}")


def update_ind_reflection(
    session: dict[str, object], *, reflection_type: str, note: str = ""
) -> dict[str, str]:
    if reflection_type not in ("", "restored", "discovered", "mixed"):
        raise ValueError(f"Invalid reflection_type: {reflection_type}")
    session["reflection"] = {"type": reflection_type, "note": note.strip()}
    session["updated_at"] = _utc_now()
    return session["reflection"]  # type: ignore[return-value]


def undo_ind_session(session: dict[str, object]) -> bool:
    stack: list[dict[str, object]] = session.get("undo_stack", [])  # type: ignore[assignment]
    if not stack:
        return False
    snapshot = stack.pop()
    for key in _IND_UNDO_KEYS:
        session[key] = snapshot[key]
    session["updated_at"] = _utc_now()
    return True


def _dedup_cluster_ids(
    specimen_ids: Sequence[str], cards: Mapping[str, EvidenceCard]
) -> list[str]:
    seen_clusters: set[str] = set()
    kept: list[str] = []
    for sid in specimen_ids:
        card = cards.get(sid)
        if card is None:
            continue
        cid = card.physical_cluster_id or sid
        if cid in seen_clusters:
            continue
        seen_clusters.add(cid)
        kept.append(sid)
    return kept


def create_ind_transfer_trials(
    session: dict[str, object],
    cards: Mapping[str, EvidenceCard],
    *,
    count: int = 4,
    seed: int = 42,
) -> list[dict[str, object]]:
    """Generate strictly unseen cluster pairs (scores hidden) without ever recycling seen/twin specimens."""
    seen_sids: set[str] = set(session.get("pinned_ids", ())) | set(session.get("rejected_ids", ()))  # type: ignore[arg-type]
    for entry in session.get("physical_check_queue", ()):  # type: ignore[attr-defined]
        seen_sids.add(str(entry["specimen_id"]))
    for item in session.get("pair_judgments", ()):  # type: ignore[attr-defined]
        seen_sids.add(str(item["first_id"]))
        seen_sids.add(str(item["second_id"]))
    for trial in session.get("transfer_trials", ()):  # type: ignore[attr-defined]
        seen_sids.add(str(trial["first_id"]))
        seen_sids.add(str(trial["second_id"]))

    excluded_clusters: set[str] = {_cluster_id(sid, cards) for sid in seen_sids}
    for exp_cid in session.get("exposed_cluster_ids", ()):  # type: ignore[attr-defined]
        excluded_clusters.add(str(exp_cid))

    eligible_sids = [
        sid for sid in sorted(cards) if _cluster_id(sid, cards) not in excluded_clusters
    ]
    reserved_set = {str(x) for x in session.get("reserved_transfer_cluster_ids", ())}  # type: ignore[attr-defined]
    reserved_pool = _dedup_cluster_ids(
        [sid for sid in eligible_sids if _cluster_id(sid, cards) in reserved_set], cards
    )
    other_pool = _dedup_cluster_ids(
        [sid for sid in eligible_sids if _cluster_id(sid, cards) not in reserved_set], cards
    )

    rng = Random(f"{session['session_id']}-{seed}-{len(session.get('transfer_trials', ()))}")
    rng.shuffle(reserved_pool)
    rng.shuffle(other_pool)
    unseen_pool = reserved_pool + other_pool

    if len(unseen_pool) < 2:
        session["transfer_holdout_exhausted"] = True
        session["updated_at"] = _utc_now()
        return []

    # Prioritize unseen boundary pairs with single-facet isolation (hard negatives), then remaining unseen.
    boundary_candidates = select_diagnostic_pairs(
        cards,
        unseen_pool,
        max_pairs=max(count * 3, 6),
        pool_limit=min(48, len(unseen_pool)),
    )
    used_clusters: set[str] = set()
    selected: list[tuple[str, str, str, int]] = []
    for pair in boundary_candidates:
        if len(selected) >= count:
            break
        if not pair.differing_facets:
            continue
        c1, c2 = _cluster_id(pair.first_id, cards), _cluster_id(pair.second_id, cards)
        if c1 == c2 or c1 in used_clusters or c2 in used_clusters:
            continue
        used_clusters.add(c1)
        used_clusters.add(c2)
        strategy = "boundary_single_facet" if pair.single_facet_focus else "boundary_multi_facet"
        selected.append((pair.first_id, pair.second_id, strategy, len(pair.differing_facets)))

    remaining = [sid for sid in unseen_pool if _cluster_id(sid, cards) not in used_clusters]
    idx = 0
    while len(selected) < count and idx + 1 < len(remaining):
        c1 = _cluster_id(remaining[idx], cards)
        c2 = _cluster_id(remaining[idx + 1], cards)
        if c1 != c2 and c1 not in used_clusters and c2 not in used_clusters:
            used_clusters.add(c1)
            used_clusters.add(c2)
            selected.append((remaining[idx], remaining[idx + 1], "random_unseen", 0))
        idx += 2

    trials: list[dict[str, object]] = []
    base_idx = len(session["transfer_trials"])  # type: ignore[arg-type]
    for offset, (first_id, second_id, strategy, diff_count) in enumerate(selected, 1):
        trials.append(
            {
                "trial_id": f"T-{base_idx + offset:02d}",
                "first_id": first_id,
                "second_id": second_id,
                "hidden_scores": True,
                "sampling_strategy": strategy,
                "differing_facet_count": diff_count,
                "judgments": {},
            }
        )
    session["transfer_trials"].extend(trials)  # type: ignore[union-attr]
    session["transfer_holdout_exhausted"] = bool(len(trials) < count)
    session["updated_at"] = _utc_now()
    return trials


def record_ind_transfer_choice(
    session: dict[str, object],
    *,
    trial_id: str,
    actor_role: str,
    choice: str,
    reason: str = "",
) -> dict[str, object]:
    if actor_role not in ("self", "self_retest", "partner"):
        raise ValueError(f"Invalid transfer actor_role: {actor_role}")
    if choice not in PAIR_CHOICES:
        raise ValueError(f"Invalid transfer choice: {choice}")
    for trial in session["transfer_trials"]:  # type: ignore[attr-defined]
        if trial["trial_id"] == trial_id:
            trial["judgments"][actor_role] = {
                "choice": choice,
                "reason": reason.strip(),
                "timestamp": _utc_now(),
            }
            session["updated_at"] = _utc_now()
            return trial
    raise KeyError(f"Transfer trial not found: {trial_id}")


def compute_ind_transfer_metrics(session: Mapping[str, object]) -> dict[str, object]:
    trials: list[dict[str, object]] = session.get("transfer_trials", [])  # type: ignore[assignment]
    partner_pairs = [
        t for t in trials if "self" in t["judgments"] and "partner" in t["judgments"]  # type: ignore[operator]
    ]
    retest_pairs = [
        t for t in trials if "self" in t["judgments"] and "self_retest" in t["judgments"]  # type: ignore[operator]
    ]
    partner_matches = sum(
        t["judgments"]["self"]["choice"] == t["judgments"]["partner"]["choice"]  # type: ignore[index]
        for t in partner_pairs
    )
    retest_matches = sum(
        t["judgments"]["self"]["choice"] == t["judgments"]["self_retest"]["choice"]  # type: ignore[index]
        for t in retest_pairs
    )
    return {
        "total_trials": len(trials),
        "partner_paired_trials": len(partner_pairs),
        "self_partner_agreement": (
            partner_matches / len(partner_pairs) if partner_pairs else None
        ),
        "retest_paired_trials": len(retest_pairs),
        "self_retest_agreement": (
            retest_matches / len(retest_pairs) if retest_pairs else None
        ),
    }


def export_brief_dict(
    session: Mapping[str, object], cards: Mapping[str, EvidenceCard]
) -> dict[str, object]:
    notes: Mapping[str, str] = session.get("specimen_notes", {})  # type: ignore[assignment]
    positives = [
        {
            "specimen_id": sid,
            "name": cards[sid].name if sid in cards else "",
            "affective_text": cards[sid].affective_text if sid in cards else "",
            "reason": notes.get(sid, ""),
            "input_join_status": cards[sid].input_join_status if sid in cards else "",
        }
        for sid in session.get("pinned_ids", [])  # type: ignore[attr-defined]
    ]
    counterexamples = [
        {
            "specimen_id": sid,
            "name": cards[sid].name if sid in cards else "",
            "affective_text": cards[sid].affective_text if sid in cards else "",
            "reason": notes.get(sid, ""),
            "input_join_status": cards[sid].input_join_status if sid in cards else "",
        }
        for sid in session.get("rejected_ids", [])  # type: ignore[attr-defined]
    ]
    return {
        "session_id": session["session_id"],
        "condition": session["condition"],
        "retrieval_mode": session["retrieval_mode"],
        "raw_brief": session["raw_brief"],
        "keep_terms": list(session.get("keep_terms", [])),  # type: ignore[arg-type]
        "avoid_terms": list(session.get("avoid_terms", [])),  # type: ignore[arg-type]
        "unsure_notes": list(session.get("unsure_notes", [])),  # type: ignore[arg-type]
        "keep_facets": dict(session.get("keep_facets", {})),  # type: ignore[arg-type]
        "avoid_facets": dict(session.get("avoid_facets", {})),  # type: ignore[arg-type]
        "positive_examples": positives,
        "counterexamples": counterexamples,
        "physical_check_queue": list(session.get("physical_check_queue", [])),  # type: ignore[arg-type]
        "pair_judgments": list(session.get("pair_judgments", [])),  # type: ignore[arg-type]
        "transfer_metrics": compute_ind_transfer_metrics(session),
        "reflection": dict(session.get("reflection", {})),  # type: ignore[arg-type]
        "exported_at": _utc_now(),
    }


def export_brief_markdown(
    session: Mapping[str, object], cards: Mapping[str, EvidenceCard]
) -> str:
    data = export_brief_dict(session, cards)
    lines = [
        f"# 개인 CMF 판단 브리프 ({data['session_id']})",
        "",
        f"- **실험 조건:** `{data['condition']}` | **검색 모드:** `{data['retrieval_mode']}`",
        f"- **초기 원문 브리프:** {data['raw_brief'] or '(미입력)'}",
        f"- **유지 키워드:** {', '.join(data['keep_terms']) or '없음'}",
        f"- **회피 키워드:** {', '.join(data['avoid_terms']) or '없음'}",
        f"- **유보/불확실 사항:** {', '.join(data['unsure_notes']) or '없음'}",
        "",
        "## 긍정 사례 (Positive Examples)",
    ]
    for item in data["positive_examples"]:
        lines.append(
            f"- **{item['specimen_id']}** ({item['name']}) — 이유: {item['reason'] or '(미기록)'}"
        )
    if not data["positive_examples"]:
        lines.append("- 없음")

    lines.extend(["", "## 제외 반례 (Counterexamples)"])
    for item in data["counterexamples"]:
        lines.append(
            f"- **{item['specimen_id']}** ({item['name']}) — 이유: {item['reason'] or '(미기록)'}"
        )
    if not data["counterexamples"]:
        lines.append("- 없음")

    lines.extend(["", "## 실물 확인 대기열 (Physical Check Queue)"])
    for item in data["physical_check_queue"]:
        lines.append(f"- **{item['specimen_id']}** — {item['reason']}")
    if not data["physical_check_queue"]:
        lines.append("- 없음")

    lines.extend(["", "## 대비 쌍 판단 및 가설 검토 이력"])
    for item in data["pair_judgments"]:
        hyp = item["edited_hypothesis"] or item["ai_hypothesis"]
        lines.append(
            f"- `{item['first_id']}` vs `{item['second_id']}` → 선택: **{item['choice']}** "
            f"({item['hypothesis_status']}) | 이유: {item['reason'] or '없음'} | 가설: {hyp}"
        )
    if not data["pair_judgments"]:
        lines.append("- 없음")

    transfer = data["transfer_metrics"]
    refl = data.get("reflection", {})
    lines.extend(
        [
            "",
            "## 전이 검증 (추천 숨김 새 쌍)",
            f"- 전체 쌍: {transfer['total_trials']}, 타인 브리프 일치율: {transfer['self_partner_agreement']}, "
            f"본인 재검사 일치율: {transfer['self_retest_agreement']}",
            "",
            "## 회고 (의도 복원 vs 취향 발견)",
            f"- 구분: {refl.get('type') or '(미선택)'} | 메모: {refl.get('note') or '없음'}",
        ]
    )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Track B: Group Shared Criteria Studio
# ---------------------------------------------------------------------------


def create_grp_session(
    *,
    project_brief: str,
    required_constraints: Sequence[str] = (),
    members: Sequence[Mapping[str, str]] | None = None,
    condition: str = "blind_reveal_diagnostic_rules",
    study_locked: bool = False,
    reserved_transfer_cluster_ids: Sequence[str] = (),
) -> dict[str, object]:
    if condition not in GRP_CONDITIONS:
        raise ValueError(f"Unsupported group condition: {condition}")
    member_list = (
        [
            {
                "member_id": str(m["member_id"]).strip(),
                "display_name": str(m.get("display_name") or m["member_id"]).strip(),
                "role": str(m.get("role") or "Designer").strip(),
            }
            for m in members
        ]
        if members
        else [
            {"member_id": "M1", "display_name": "디자이너 A", "role": "CMF"},
            {"member_id": "M2", "display_name": "디자이너 B", "role": "ID"},
            {"member_id": "M3", "display_name": "디자이너 C", "role": "PM"},
        ]
    )
    if len(member_list) < 2:
        raise ValueError("Group session requires at least two members.")
    if len({m["member_id"] for m in member_list}) != len(member_list):
        raise ValueError("Member IDs must be unique.")

    now = _utc_now()
    return {
        "session_id": uuid4().hex[:12],
        "track": "grp",
        "created_at": now,
        "updated_at": now,
        "condition": condition,
        "study_locked": bool(study_locked),
        "project_brief": project_brief.strip(),
        "required_constraints": [c.strip() for c in required_constraints if c.strip()],
        "members": member_list,
        "facilitator_token": secrets.token_urlsafe(12),
        "member_tokens": {
            m["member_id"]: secrets.token_urlsafe(12) for m in member_list
        },
        "submissions": {},
        "revealed": False,
        "diagnosis_items": [],
        "peer_prediction_metrics": {},
        "rules": [],
        "physical_check_queue": [],
        "transfer_trials": [],
        "reserved_transfer_cluster_ids": list(reserved_transfer_cluster_ids),
        "exposed_cluster_ids": [],
        "transfer_holdout_exhausted": False,
        "transfer_revealed": False,
    }


def submit_grp_member(
    session: dict[str, object],
    *,
    member_id: str,
    brief_text: str,
    personal_picks: Sequence[str] = (),
    project_fit_picks: Sequence[str] = (),
    must_constraints: Sequence[str] = (),
    reasons: Mapping[str, str] | None = None,
    peer_predictions: Mapping[str, Mapping[str, object]] | None = None,
) -> dict[str, object]:
    valid_ids = {m["member_id"] for m in session["members"]}  # type: ignore[attr-defined]
    if member_id not in valid_ids:
        raise KeyError(f"Unknown member_id: {member_id}")

    cleaned_preds: dict[str, dict[str, object]] = {}
    for target_id, pred in (peer_predictions or {}).items():
        if target_id not in valid_ids or target_id == member_id:
            continue
        conf = max(0.0, min(1.0, float(pred.get("confidence", 0.5))))
        picks = [str(p).strip() for p in pred.get("predicted_picks", []) if str(p).strip()]
        cleaned_preds[target_id] = {
            "predicted_picks": list(dict.fromkeys(picks)),
            "confidence": conf,
        }

    submission = {
        "member_id": member_id,
        "brief_text": brief_text.strip(),
        "personal_picks": list(dict.fromkeys(p.strip() for p in personal_picks if p.strip())),
        "project_fit_picks": list(dict.fromkeys(p.strip() for p in project_fit_picks if p.strip())),
        "must_constraints": [c.strip() for c in must_constraints if c.strip()],
        "reasons": {k.strip(): v.strip() for k, v in (reasons or {}).items() if k.strip() and v.strip()},
        "peer_predictions": cleaned_preds,
        "submitted_at": _utc_now(),
    }
    session["submissions"][member_id] = submission  # type: ignore[index]
    session["updated_at"] = _utc_now()
    return submission


def compute_peer_prediction_metrics(session: Mapping[str, object]) -> dict[str, object]:
    submissions: Mapping[str, Mapping[str, object]] = session.get("submissions", {})  # type: ignore[assignment]
    rows: list[dict[str, object]] = []
    for predictor_id in sorted(submissions):
        preds: Mapping[str, Mapping[str, object]] = submissions[predictor_id].get("peer_predictions", {})  # type: ignore[assignment]
        for target_id in sorted(preds):
            if target_id not in submissions:
                continue
            pred = preds[target_id]
            predicted = set(pred.get("predicted_picks", ()))  # type: ignore[arg-type]
            actual = set(submissions[target_id].get("project_fit_picks", ()))  # type: ignore[arg-type]
            conf = max(0.0, min(1.0, float(pred.get("confidence", 0.5))))
            hit = 1.0 if (predicted & actual) else 0.0
            brier = (conf - hit) ** 2
            jaccard = _jaccard(predicted, actual)
            exact_match = 1.0 if (predicted == actual and bool(actual)) else 0.0
            jaccard_brier = (conf - jaccard) ** 2
            rows.append(
                {
                    "predictor_id": predictor_id,
                    "target_id": target_id,
                    "predicted_picks": sorted(predicted),
                    "actual_picks": sorted(actual),
                    "confidence": conf,
                    "hit": hit,
                    "brier_score": brier,
                    "jaccard": round(jaccard, 4),
                    "exact_match": exact_match,
                    "jaccard_brier": round(jaccard_brier, 4),
                }
            )
    if not rows:
        return {
            "total_predictions": 0,
            "hit_rate": None,
            "mean_brier": None,
            "mean_jaccard": None,
            "exact_match_rate": None,
            "mean_jaccard_brier": None,
            "per_prediction": [],
        }
    return {
        "total_predictions": len(rows),
        "hit_rate": sum(float(r["hit"]) for r in rows) / len(rows),
        "mean_brier": sum(float(r["brier_score"]) for r in rows) / len(rows),
        "mean_jaccard": sum(float(r["jaccard"]) for r in rows) / len(rows),
        "exact_match_rate": sum(float(r["exact_match"]) for r in rows) / len(rows),
        "mean_jaccard_brier": sum(float(r["jaccard_brier"]) for r in rows) / len(rows),
        "per_prediction": rows,
    }


def _cosine_sim(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right) or not left:
        return 0.0
    dot = 0.0
    l_sq = 0.0
    r_sq = 0.0
    for a, b in zip(left, right):
        fa = float(a)
        fb = float(b)
        dot += fa * fb
        l_sq += fa * fa
        r_sq += fb * fb
    if l_sq <= 0.0 or r_sq <= 0.0:
        return 0.0
    return dot / (math.sqrt(l_sq) * math.sqrt(r_sq))


def diagnose_group_alignment(
    session: Mapping[str, object],
    cards: Mapping[str, EvidenceCard],
    *,
    text_encoder: Callable[[Sequence[str]], Sequence[Sequence[float]]] | None = None,
) -> list[dict[str, object]]:
    """Detect false agreement, false disagreement, and reason divergence between pairs."""
    submissions: Mapping[str, Mapping[str, object]] = session.get("submissions", {})  # type: ignore[assignment]
    member_ids = [m["member_id"] for m in session["members"] if m["member_id"] in submissions]  # type: ignore[attr-defined]
    items: list[dict[str, object]] = []

    encoded_texts: dict[str, Sequence[float]] = {}
    if text_encoder is not None and len(member_ids) >= 2:
        unique_texts: list[str] = []
        seen_txt: set[str] = set()
        for mid in member_ids:
            sub = submissions[mid]
            brief = str(sub.get("brief_text", "")).strip()
            if brief and brief not in seen_txt:
                seen_txt.add(brief)
                unique_texts.append(brief)
            for reason_val in (sub.get("reasons", {}) or {}).values():  # type: ignore[union-attr]
                clean_r = str(reason_val).strip()
                if clean_r and clean_r not in seen_txt:
                    seen_txt.add(clean_r)
                    unique_texts.append(clean_r)
        if unique_texts:
            vectors = text_encoder(unique_texts)
            if len(vectors) == len(unique_texts):
                encoded_texts = dict(zip(unique_texts, vectors))

    for idx in range(len(member_ids)):
        for jdx in range(idx + 1, len(member_ids)):
            m1, m2 = member_ids[idx], member_ids[jdx]
            s1, s2 = submissions[m1], submissions[m2]
            brief1 = str(s1.get("brief_text", "")).strip()
            brief2 = str(s2.get("brief_text", "")).strip()
            lex_sim = _jaccard(
                _token_and_bigram_set(brief1),
                _token_and_bigram_set(brief2),
            )
            sem_sim: float | None = None
            if brief1 in encoded_texts and brief2 in encoded_texts:
                sem_sim = _cosine_sim(encoded_texts[brief1], encoded_texts[brief2])

            p1 = set(s1.get("project_fit_picks", ()))  # type: ignore[arg-type]
            p2 = set(s2.get("project_fit_picks", ()))  # type: ignore[arg-type]
            pick_jaccard = _jaccard(p1, p2)
            shared_picks = sorted(p1 & p2)

            reasons1: Mapping[str, str] = s1.get("reasons", {})  # type: ignore[assignment]
            reasons2: Mapping[str, str] = s2.get("reasons", {})  # type: ignore[assignment]
            reason_sims = [
                _jaccard(_token_and_bigram_set(reasons1[sid]), _token_and_bigram_set(reasons2[sid]))
                for sid in shared_picks
                if sid in reasons1 and sid in reasons2
            ]
            reason_sim = sum(reason_sims) / len(reason_sims) if reason_sims else 1.0

            sem_reason_sims = [
                _cosine_sim(encoded_texts[reasons1[sid].strip()], encoded_texts[reasons2[sid].strip()])
                for sid in shared_picks
                if sid in reasons1
                and sid in reasons2
                and reasons1[sid].strip() in encoded_texts
                and reasons2[sid].strip() in encoded_texts
            ]
            sem_reason_sim: float | None = (
                sum(sem_reason_sims) / len(sem_reason_sims) if sem_reason_sims else None
            )

            words_same = (lex_sim >= 0.30) or (sem_sim is not None and sem_sim >= 0.64)
            picks_same = pick_jaccard >= 0.34
            reasons_different = bool(
                shared_picks
                and reason_sims
                and reason_sim < 0.25
                and (sem_reason_sim is None or sem_reason_sim < 0.60)
            )
            sim_desc = (
                f"어휘 {lex_sim:.2f}, 의미 {sem_sim:.2f}"
                if sem_sim is not None
                else f"어휘 유사도 {lex_sim:.2f}"
            )

            if (p1 or p2) and words_same and not picks_same:
                kind = "same_words_different_picks"
                summary = (
                    f"{m1}와 {m2}의 언어 표현은 유사하나({sim_desc}), "
                    f"선택한 적합 시편이 갈립니다(일치도 {pick_jaccard:.2f})."
                )
            elif reasons_different:
                kind = "same_picks_different_reasons"
                summary = (
                    f"{m1}와 {m2}가 공통 시편({', '.join(shared_picks)})을 골랐으나 "
                    f"선택 이유가 다릅니다(이유 유사도 {reason_sim:.2f})."
                )
            elif (p1 or p2) and not words_same and picks_same:
                kind = "different_words_same_picks"
                summary = (
                    f"{m1}와 {m2}의 표현은 다르지만({sim_desc}), "
                    f"같은 시편을 지목했습니다(일치도 {pick_jaccard:.2f})."
                )
            elif (p1 or p2) and not words_same and not picks_same:
                # Different words and different picks: a real disagreement, not alignment.
                kind = "different_words_different_picks"
                summary = (
                    f"{m1}와 {m2}는 표현({sim_desc})도, "
                    f"선택한 시편(일치도 {pick_jaccard:.2f})도 다릅니다 — 실제 이견입니다."
                )
            else:
                kind = "aligned"
                summary = (
                    f"{m1}와 {m2}의 브리프 표현({sim_desc})과 "
                    f"선택 시편(일치도 {pick_jaccard:.2f})이 대체로 일치합니다."
                )

            claims1 = extract_cmf_claims(
                " . ".join([brief1, *(s1.get("must_constraints") or ()), *(reasons1.values())])
            )
            claims2 = extract_cmf_claims(
                " . ".join([brief2, *(s2.get("must_constraints") or ()), *(reasons2.values())])
            )
            scope_conflicts = detect_scope_aspect_conflicts(claims1, claims2)
            lex_bridge = build_lexicon_referent_bridge(m1, s1, m2, s2, cards)
            if scope_conflicts:
                if kind == "aligned":
                    kind = "same_words_different_picks"
                summary = f"{summary} [구조 충돌: {scope_conflicts[0]['summary']}]"
            term_splits = find_shared_term_referent_splits(
                " ".join([brief1, *(reasons1.values())]),
                sorted(p1),
                " ".join([brief2, *(reasons2.values())]),
                sorted(p2),
                cards,
            )
            if term_splits:
                ts = term_splits[0]
                # A shared word that points at different specimens is the "same words, different picks"
                # case even when the rest of the two briefs are worded differently.
                if kind in ("aligned", "different_words_different_picks") and not picks_same:
                    kind = "same_words_different_picks"
                summary = (
                    f"{summary} [같은 단어 ‘{ts['term']}’: {m1}은(는) "
                    f"{'/'.join(ts['member_a_values'])}, {m2}은(는) {'/'.join(ts['member_b_values'])} 쪽을 골랐습니다]"
                )

            pool = sorted((p1 - p2) | (p2 - p1)) or sorted(p1 | p2)
            boundary = select_diagnostic_pairs(cards, pool, max_pairs=1)
            items.append(
                {
                    "diagnosis_id": f"D-{len(items) + 1:02d}",
                    "member_a": m1,
                    "member_b": m2,
                    "divergence_type": kind,
                    "similarity_method": (
                        "semantic_embedding" if (sem_sim is not None or sem_reason_sim is not None) else "lexical_jaccard"
                    ),
                    "lexical_similarity": round(lex_sim, 4),
                    "semantic_similarity": round(sem_sim, 4) if sem_sim is not None else None,
                    "pick_jaccard": round(pick_jaccard, 4),
                    "reason_similarity": round(reason_sim, 4),
                    "semantic_reason_similarity": (
                        round(sem_reason_sim, 4) if sem_reason_sim is not None else None
                    ),
                    "shared_picks": shared_picks,
                    "only_a_picks": sorted(p1 - p2),
                    "only_b_picks": sorted(p2 - p1),
                    "summary": summary,
                    "scope_aspect_conflicts": scope_conflicts,
                    "lexicon_bridge": lex_bridge,
                    "shared_term_splits": term_splits,
                    "boundary_pair": boundary[0].to_dict() if boundary else None,
                    "approval_state": "ai_proposed",
                    "confirmations": {},
                }
            )
    return items


def reveal_grp_session(
    session: dict[str, object],
    cards: Mapping[str, EvidenceCard],
    *,
    text_encoder: Callable[[Sequence[str]], Sequence[Sequence[float]]] | None = None,
) -> dict[str, object]:
    if len(session["submissions"]) < 2:  # type: ignore[arg-type]
        raise ValueError("Simultaneous reveal requires at least two member submissions.")
    session["revealed"] = True
    session["diagnosis_items"] = diagnose_group_alignment(
        session, cards, text_encoder=text_encoder
    )
    session["peer_prediction_metrics"] = compute_peer_prediction_metrics(session)
    session["updated_at"] = _utc_now()
    return session


def confirm_grp_diagnosis(
    session: dict[str, object],
    *,
    diagnosis_id: str,
    member_id: str,
    status: str,
    note: str = "",
) -> dict[str, object]:
    if not session.get("revealed"):
        raise ValueError("Cannot confirm diagnosis before simultaneous reveal.")
    if status not in ("user_approved", "user_edited", "user_rejected"):
        raise ValueError(f"Invalid diagnosis confirmation status: {status}")
    for item in session["diagnosis_items"]:  # type: ignore[attr-defined]
        if item["diagnosis_id"] == diagnosis_id:
            item["confirmations"][member_id] = {
                "status": status,
                "note": note.strip(),
                "updated_at": _utc_now(),
            }
            statuses = {c["status"] for c in item["confirmations"].values()}
            if "user_rejected" in statuses:
                item["approval_state"] = "user_rejected"
            elif "user_edited" in statuses:
                item["approval_state"] = "user_edited"
            elif statuses == {"user_approved"}:
                item["approval_state"] = "user_approved"
            session["updated_at"] = _utc_now()
            return item
    raise KeyError(f"Diagnosis item not found: {diagnosis_id}")


def upsert_grp_rule(
    session: dict[str, object],
    *,
    rule_id: str | None = None,
    scope: str,
    statement: str,
    include_keywords: Sequence[str] = (),
    exclude_keywords: Sequence[str] = (),
    positive_ids: Sequence[str] = (),
    counterexample_ids: Sequence[str] = (),
    deferred_reason: str = "",
    status: str = "ai_draft",
    author: str = "team",
) -> dict[str, object]:
    if status not in ("ai_draft", "team_approved"):
        raise ValueError(f"Invalid rule status: {status}")
    if not statement.strip():
        raise ValueError("Rule statement cannot be empty.")

    rules: list[dict[str, object]] = session["rules"]  # type: ignore[assignment]
    target_rule_id = (rule_id or f"R-{len({r['rule_id'] for r in rules}) + 1:02d}").strip()
    prev_versions = [r for r in rules if r["rule_id"] == target_rule_id]
    next_version = max((int(r["version"]) for r in prev_versions), default=0) + 1  # type: ignore[arg-type]
    previous_uid = prev_versions[-1]["version_uid"] if prev_versions else None
    for r in prev_versions:
        if r["status"] != "superseded":
            r["status"] = "superseded"

    entry = {
        "version_uid": uuid4().hex[:10],
        "rule_id": target_rule_id,
        "version": next_version,
        "scope": scope.strip() or "공통 적용",
        "statement": statement.strip(),
        "include_keywords": [k.strip() for k in include_keywords if k.strip()],
        "exclude_keywords": [k.strip() for k in exclude_keywords if k.strip()],
        "positive_ids": list(dict.fromkeys(p.strip() for p in positive_ids if p.strip())),
        "counterexample_ids": list(dict.fromkeys(c.strip() for c in counterexample_ids if c.strip())),
        "deferred_reason": deferred_reason.strip(),
        "status": status,
        "author": author.strip() or "team",
        "updated_at": _utc_now(),
        "previous_version_id": previous_uid,
    }
    rules.append(entry)
    session["updated_at"] = _utc_now()
    return entry


_GENERIC_SCOPES = frozenset({"", "공통 적용", "적용 부위/맥락 지정 필요", "전체", "공통"})
_GENERIC_SCOPES_NORM = frozenset(_norm(s) for s in _GENERIC_SCOPES)
_CATALOG_CATEGORIES = ("가전", "뷰티", "생활")


def evaluate_rules(
    cards: Mapping[str, EvidenceCard], rules: Sequence[Mapping[str, object]]
) -> dict[str, object]:
    """Rank specimens against team-approved rules with scope weighting and rule-breaker surfacing."""
    approved = [r for r in rules if r.get("status") == "team_approved"]
    if not approved:
        return {
            "approved_rule_count": 0,
            "rule_ranked_candidates": [],
            "rule_breakers": [],
        }

    ranked: list[dict[str, object]] = []
    breakers: list[dict[str, object]] = []

    for sid in sorted(cards):
        card = cards[sid]
        card_meta_norm = _norm(card.metadata_text())
        haystack = _norm(f"{card.affective_text} {card.metadata_text()}")
        matched_rules: list[str] = []
        violated_rules: list[str] = []
        matched_kws: list[str] = []
        violated_kws: list[str] = []
        scope_matched_rules: list[str] = []
        scope_unverified_rules: list[str] = []
        net_score = 0.0

        for rule in approved:
            rid = str(rule["rule_id"])
            inc = [str(k) for k in rule.get("include_keywords", ())]  # type: ignore[attr-defined]
            exc = [str(k) for k in rule.get("exclude_keywords", ())]  # type: ignore[attr-defined]
            pos = set(rule.get("positive_ids", ()))  # type: ignore[arg-type]
            ce = set(rule.get("counterexample_ids", ()))  # type: ignore[arg-type]

            rule_scope = str(rule.get("scope", "")).strip()
            scoped_categories = [cat for cat in _CATALOG_CATEGORIES if cat in rule_scope]
            if (
                scoped_categories
                and card.category not in scoped_categories
                and sid not in pos
                and sid not in ce
            ):
                continue

            inc_hits = [kw for kw in inc if _norm(kw) in haystack]
            exc_hits = [kw for kw in exc if _norm(kw) in haystack]
            is_pos = sid in pos
            is_ce = sid in ce

            pos_hit = bool(inc_hits or is_pos)
            neg_hit = bool(exc_hits or is_ce)

            if pos_hit:
                matched_rules.append(rid)
                matched_kws.extend(inc_hits)
                net_score += len(inc_hits) + (1.5 if is_pos else 0.0)
            if neg_hit:
                violated_rules.append(rid)
                violated_kws.extend(exc_hits)
                net_score -= 1.5 * len(exc_hits) + (2.0 if is_ce else 0.0)

            if (pos_hit or neg_hit) and _norm(rule_scope) not in _GENERIC_SCOPES_NORM:
                scope_tokens = [tok for tok in _words(rule_scope) if len(tok) >= 2]
                if scope_tokens and any(tok in card_meta_norm for tok in scope_tokens):
                    scope_matched_rules.append(rid)
                    if pos_hit:
                        net_score += 0.5
                else:
                    scope_unverified_rules.append(rid)

        if matched_rules or violated_rules:
            ranked.append(
                {
                    "specimen_id": sid,
                    "rule_score": round(net_score, 3),
                    "matched_rules": matched_rules,
                    "violated_rules": violated_rules,
                    "matched_keywords": list(dict.fromkeys(matched_kws)),
                    "violated_keywords": list(dict.fromkeys(violated_kws)),
                    "scope_matched_rules": list(dict.fromkeys(scope_matched_rules)),
                    "scope_unverified_rules": list(dict.fromkeys(scope_unverified_rules)),
                    "card": card.to_public_dict(),
                }
            )
        if matched_rules and violated_rules:
            breakers.append(
                {
                    "specimen_id": sid,
                    "matched_rules": matched_rules,
                    "violated_rules": violated_rules,
                    "matched_keywords": list(dict.fromkeys(matched_kws)),
                    "violated_keywords": list(dict.fromkeys(violated_kws)),
                    "scope_matched_rules": list(dict.fromkeys(scope_matched_rules)),
                    "scope_unverified_rules": list(dict.fromkeys(scope_unverified_rules)),
                    "reason": (
                        f"규칙({', '.join(matched_rules)})의 긍정 조건과 일치하지만 "
                        f"예외/제외 조건({', '.join(violated_rules)})에 걸리는 경계 반례입니다."
                    ),
                    "card": card.to_public_dict(),
                }
            )

    ranked.sort(key=lambda item: (-float(item["rule_score"]), str(item["specimen_id"])))
    breakers.sort(key=lambda item: (-len(item["matched_rules"]) - len(item["violated_rules"]), str(item["specimen_id"])))
    return {
        "approved_rule_count": len(approved),
        "rule_ranked_candidates": ranked[:12],
        "rule_breakers": breakers[:6],
    }


def _audit_grp_trial_constraints(
    card: EvidenceCard, session: Mapping[str, object]
) -> dict[str, object]:
    """Compare specimen metadata against required constraints and team-approved rules."""
    avoid_terms: list[str] = []
    for raw_c in session.get("required_constraints", ()):  # type: ignore[attr-defined]
        text = str(raw_c).strip()
        if not text:
            continue
        rewritten = re.sub(r"\s*(?:인상|느낌)?\s*(?:회피|금지|불가)\s*$", " 피하고", text)
        for clause in (text, rewritten):
            for term in parse_negated_clauses(clause).avoid_terms:
                if term not in avoid_terms:
                    avoid_terms.append(term)
    check = evaluate_constraints(card, avoid_terms=avoid_terms)
    rule_eval = evaluate_rules({card.specimen_id: card}, session.get("rules", ()))  # type: ignore[arg-type]
    matched_rules: list[str] = []
    violated_rules: list[str] = []
    for item in rule_eval["rule_ranked_candidates"]:
        matched_rules.extend(item.get("matched_rules", ()))
        violated_rules.extend(item.get("violated_rules", ()))
    if check.status == "violated" or violated_rules:
        auto_status = "violated"
    elif check.unknown:
        auto_status = "unknown"
    else:
        auto_status = "ok"
    return {
        "status": auto_status,
        "violated_terms": list(check.violated),
        "violated_rules": list(dict.fromkeys(violated_rules)),
        "matched_rules": list(dict.fromkeys(matched_rules)),
        "unknown_fields": list(check.unknown),
    }


def create_grp_transfer_trials(
    session: dict[str, object],
    cards: Mapping[str, EvidenceCard],
    *,
    count: int = 4,
    seed: int = 42,
) -> list[dict[str, object]]:
    seen_sids: set[str] = set()
    for sub in session.get("submissions", {}).values():  # type: ignore[attr-defined]
        seen_sids.update(sub.get("personal_picks", ()))
        seen_sids.update(sub.get("project_fit_picks", ()))
    for rule in session.get("rules", ()):  # type: ignore[attr-defined]
        seen_sids.update(rule.get("positive_ids", ()))
        seen_sids.update(rule.get("counterexample_ids", ()))
    for entry in session.get("physical_check_queue", ()):  # type: ignore[attr-defined]
        seen_sids.add(str(entry["specimen_id"]))
    for existing in session.get("transfer_trials", ()):  # type: ignore[attr-defined]
        seen_sids.add(str(existing["specimen_id"]))

    excluded_clusters: set[str] = {_cluster_id(sid, cards) for sid in seen_sids}
    for exp_cid in session.get("exposed_cluster_ids", ()):  # type: ignore[attr-defined]
        excluded_clusters.add(str(exp_cid))

    eligible_sids = [
        sid for sid in sorted(cards) if _cluster_id(sid, cards) not in excluded_clusters
    ]
    reserved_set = {str(x) for x in session.get("reserved_transfer_cluster_ids", ())}  # type: ignore[attr-defined]
    reserved_pool = _dedup_cluster_ids(
        [sid for sid in eligible_sids if _cluster_id(sid, cards) in reserved_set], cards
    )
    other_pool = _dedup_cluster_ids(
        [sid for sid in eligible_sids if _cluster_id(sid, cards) not in reserved_set], cards
    )
    unseen_pool = reserved_pool + other_pool

    if not unseen_pool:
        session["transfer_holdout_exhausted"] = True
        session["updated_at"] = _utc_now()
        return []

    unseen_cards = {sid: cards[sid] for sid in unseen_pool}
    rule_eval = evaluate_rules(unseen_cards, session.get("rules", ()))  # type: ignore[arg-type]
    selected: list[tuple[str, str]] = []
    picked_clusters: set[str] = set()

    for breaker in rule_eval["rule_breakers"]:
        if len(selected) >= count:
            break
        sid = str(breaker["specimen_id"])
        cid = _cluster_id(sid, cards)
        if sid in unseen_cards and cid not in picked_clusters:
            picked_clusters.add(cid)
            selected.append((sid, "rule_breaker"))

    for cand in rule_eval["rule_ranked_candidates"]:
        if len(selected) >= count:
            break
        sid = str(cand["specimen_id"])
        cid = _cluster_id(sid, cards)
        if sid in unseen_cards and cid not in picked_clusters:
            picked_clusters.add(cid)
            selected.append((sid, "rule_matched"))

    rng = Random(f"{session['session_id']}-{seed}-{len(session.get('transfer_trials', ()))}")
    rem_res = [sid for sid in reserved_pool if _cluster_id(sid, cards) not in picked_clusters]
    rem_oth = [sid for sid in other_pool if _cluster_id(sid, cards) not in picked_clusters]
    rng.shuffle(rem_res)
    rng.shuffle(rem_oth)
    for sid in rem_res + rem_oth:
        if len(selected) >= count:
            break
        cid = _cluster_id(sid, cards)
        if cid not in picked_clusters:
            picked_clusters.add(cid)
            selected.append((sid, "random_unseen"))

    trials: list[dict[str, object]] = []
    base_idx = len(session["transfer_trials"])  # type: ignore[arg-type]
    for offset, (sid, strategy) in enumerate(selected, 1):
        trials.append(
            {
                "trial_id": f"GT-{base_idx + offset:02d}",
                "specimen_id": sid,
                "hidden_scores_and_peer_views": True,
                "sampling_strategy": strategy,
                "judgments": {},
            }
        )
    session["transfer_trials"].extend(trials)  # type: ignore[union-attr]
    session["transfer_holdout_exhausted"] = bool(len(trials) < count)
    session["updated_at"] = _utc_now()
    return trials


def record_grp_transfer_judgment(
    session: dict[str, object],
    *,
    trial_id: str,
    member_id: str,
    decision: str,
    applied_rule_ids: Sequence[str] = (),
    constraints_met: bool = True,
    reason: str = "",
) -> dict[str, object]:
    valid_ids = {m["member_id"] for m in session["members"]}  # type: ignore[attr-defined]
    if member_id not in valid_ids:
        raise KeyError(f"Unknown member_id: {member_id}")
    if decision not in TRANSFER_DECISIONS:
        raise ValueError(f"Invalid transfer decision: {decision}")
    for trial in session["transfer_trials"]:  # type: ignore[attr-defined]
        if trial["trial_id"] == trial_id:
            trial["judgments"][member_id] = {
                "decision": decision,
                "applied_rule_ids": [r.strip() for r in applied_rule_ids if r.strip()],
                "constraints_met": bool(constraints_met),
                "reason": reason.strip(),
                "timestamp": _utc_now(),
            }
            session["updated_at"] = _utc_now()
            return trial
    raise KeyError(f"Group transfer trial not found: {trial_id}")


def evaluate_transfer_agreement(
    session: Mapping[str, object],
    *,
    cards: Mapping[str, EvidenceCard] | None = None,
) -> dict[str, object]:
    trials: list[dict[str, object]] = session.get("transfer_trials", [])  # type: ignore[assignment]
    pair_agreements: list[float] = []
    constraint_flags: list[float] = []
    per_specimen: list[dict[str, object]] = []
    auto_violations = 0

    for trial in trials:
        judgments: Mapping[str, Mapping[str, object]] = trial.get("judgments", {})  # type: ignore[assignment]
        members = sorted(judgments)
        for member_id in members:
            constraint_flags.append(1.0 if judgments[member_id].get("constraints_met") else 0.0)
        sid = str(trial["specimen_id"])
        audit = (
            _audit_grp_trial_constraints(cards[sid], session)
            if (cards is not None and sid in cards)
            else None
        )
        if audit and audit["status"] == "violated":
            auto_violations += 1
        if len(members) < 2:
            continue
        pair_hits: list[float] = []
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                same = judgments[members[i]]["decision"] == judgments[members[j]]["decision"]
                pair_hits.append(1.0 if same else 0.0)
        pair_agreements.extend(pair_hits)
        counts = Counter(str(judgments[m]["decision"]) for m in members)
        entry: dict[str, object] = {
            "trial_id": trial["trial_id"],
            "specimen_id": sid,
            "judgments_count": len(members),
            "decisions": dict(counts),
            "pairwise_agreement": sum(pair_hits) / len(pair_hits),
        }
        if audit is not None:
            entry["auto_constraint_audit"] = audit
        per_specimen.append(entry)

    return {
        "specimens_total": len(trials),
        "paired_specimens": len(per_specimen),
        "pairwise_agreement_rate": (
            sum(pair_agreements) / len(pair_agreements) if pair_agreements else None
        ),
        "constraint_satisfaction_rate": (
            sum(constraint_flags) / len(constraint_flags) if constraint_flags else None
        ),
        "auto_violation_count": auto_violations if cards is not None else None,
        "per_specimen": per_specimen,
    }


def add_grp_physical_check(
    session: dict[str, object],
    *,
    specimen_id: str,
    reason: str = "",
    actor_id: str = "team",
) -> list[dict[str, str]]:
    queue: list[dict[str, str]] = session.setdefault("physical_check_queue", [])  # type: ignore[assignment]
    if not specimen_id.strip():
        raise ValueError("physical_check requires specimen_id")
    if not any(item["specimen_id"] == specimen_id for item in queue):
        queue.append(
            {
                "specimen_id": specimen_id.strip(),
                "reason": reason.strip() or "실물 촉감/적용 스케일/광택 확인 필요",
                "actor_id": actor_id.strip() or "team",
                "added_at": _utc_now(),
            }
        )
        session["updated_at"] = _utc_now()
    return queue


def reveal_grp_transfer(session: dict[str, object]) -> dict[str, object]:
    session["transfer_revealed"] = True
    session["updated_at"] = _utc_now()
    return session


def serialize_grp_for_viewer(
    session: Mapping[str, object],
    cards: Mapping[str, EvidenceCard],
    *,
    viewer_id: str | None = None,
    auth_role: str = "facilitator",
    text_encoder: Callable[[Sequence[str]], Sequence[Sequence[float]]] | None = None,
) -> dict[str, object]:
    """Serialize group session while enforcing blind privacy before simultaneous reveals."""
    if auth_role not in ("facilitator", "member"):
        raise ValueError(f"Unsupported auth_role: {auth_role}")
    revealed = bool(session.get("revealed"))
    transfer_revealed = bool(session.get("transfer_revealed"))
    submissions: Mapping[str, Mapping[str, object]] = session.get("submissions", {})  # type: ignore[assignment]
    submitted_members = [
        m["member_id"] for m in session["members"] if m["member_id"] in submissions  # type: ignore[attr-defined]
    ]

    if revealed:
        visible_submissions = dict(submissions)
    elif viewer_id and viewer_id in submissions:
        visible_submissions = {viewer_id: submissions[viewer_id]}
    else:
        visible_submissions = {}

    rule_eval = evaluate_rules(cards, session.get("rules", ())) if revealed else {  # type: ignore[arg-type]
        "approved_rule_count": 0,
        "rule_ranked_candidates": [],
        "rule_breakers": [],
    }

    raw_trials: list[dict[str, object]] = list(session.get("transfer_trials", ()))  # type: ignore[arg-type]
    if transfer_revealed:
        visible_trials = []
        for trial in raw_trials:
            sid = str(trial["specimen_id"])
            item = dict(trial)
            if sid in cards:
                item["auto_constraint_audit"] = _audit_grp_trial_constraints(cards[sid], session)
            visible_trials.append(item)
        transfer_metrics = evaluate_transfer_agreement(session, cards=cards)
    else:
        visible_trials = []
        for trial in raw_trials:
            judgments: Mapping[str, object] = trial.get("judgments", {})  # type: ignore[assignment]
            own = {viewer_id: judgments[viewer_id]} if (viewer_id and viewer_id in judgments) else {}
            visible_trials.append(
                {
                    **trial,
                    "judgments": own,
                    "submitted_members": sorted(judgments),
                }
            )
        transfer_metrics = {
            "specimens_total": len(raw_trials),
            "paired_specimens": 0,
            "pairwise_agreement_rate": None,
            "constraint_satisfaction_rate": None,
            "auto_violation_count": None,
            "per_specimen": [],
        }

    rule_alignment_audit = (
        audit_rule_alignment(session, cards, text_encoder=text_encoder)
        if revealed
        else {}
    )
    alignment_trajectory = (
        compute_alignment_trajectory(
            session,
            transfer_agreement_rate=(
                transfer_metrics.get("pairwise_agreement_rate")  # type: ignore[arg-type]
                if transfer_revealed
                else None
            ),
        )
        if revealed
        else {}
    )

    payload: dict[str, object] = {
        "session_id": session["session_id"],
        "track": "grp",
        "created_at": session["created_at"],
        "updated_at": session["updated_at"],
        "condition": session["condition"],
        "study_locked": bool(session.get("study_locked", False)),
        "auth_role": auth_role,
        "project_brief": session["project_brief"],
        "required_constraints": list(session.get("required_constraints", [])),  # type: ignore[arg-type]
        "members": list(session["members"]),  # type: ignore[arg-type]
        "submitted_members": submitted_members,
        "revealed": revealed,
        "transfer_revealed": transfer_revealed,
        "viewer_id": viewer_id,
        "submissions": visible_submissions,
        "diagnosis_items": list(session.get("diagnosis_items", [])) if revealed else [],  # type: ignore[arg-type]
        "peer_prediction_metrics": dict(session.get("peer_prediction_metrics", {})) if revealed else {},  # type: ignore[arg-type]
        "rules": list(session.get("rules", [])) if revealed else [],  # type: ignore[arg-type]
        "rule_evaluation": rule_eval,
        "rule_alignment_audit": rule_alignment_audit,
        "alignment_trajectory": alignment_trajectory,
        "physical_check_queue": list(session.get("physical_check_queue", [])),  # type: ignore[arg-type]
        "transfer_trials": visible_trials,
        "transfer_holdout_exhausted": bool(session.get("transfer_holdout_exhausted", False)),
        "transfer_metrics": transfer_metrics,
    }
    if auth_role == "facilitator":
        payload["reserved_transfer_cluster_ids"] = list(
            session.get("reserved_transfer_cluster_ids", [])  # type: ignore[arg-type]
        )
        payload["exposed_cluster_ids"] = list(
            session.get("exposed_cluster_ids", [])  # type: ignore[arg-type]
        )
        if "member_tokens" in session:
            payload["member_tokens"] = dict(session["member_tokens"])  # type: ignore[arg-type]
        if "facilitator_token" in session:
            payload["facilitator_token"] = str(session["facilitator_token"])
    return payload


def export_decision_record_dict(
    session: Mapping[str, object], cards: Mapping[str, EvidenceCard]
) -> dict[str, object]:
    if not session.get("revealed"):
        raise ValueError("Simultaneous reveal must occur before exporting a team decision record.")
    rule_eval = evaluate_rules(cards, session.get("rules", ()))  # type: ignore[arg-type]
    transfer = evaluate_transfer_agreement(session, cards=cards)
    return {
        "session_id": session["session_id"],
        "condition": session["condition"],
        "project_brief": session["project_brief"],
        "required_constraints": list(session.get("required_constraints", [])),  # type: ignore[arg-type]
        "members": list(session["members"]),  # type: ignore[arg-type]
        "submissions": dict(session.get("submissions", {})),  # type: ignore[arg-type]
        "diagnosis_items": list(session.get("diagnosis_items", [])),  # type: ignore[arg-type]
        "peer_prediction_metrics": dict(session.get("peer_prediction_metrics", {})),  # type: ignore[arg-type]
        "rules": list(session.get("rules", [])),  # type: ignore[arg-type]
        "rule_ranked_candidates": [
            {"specimen_id": r["specimen_id"], "rule_score": r["rule_score"], "matched_rules": r["matched_rules"]}
            for r in rule_eval["rule_ranked_candidates"]
        ],
        "rule_breakers": [
            {"specimen_id": b["specimen_id"], "reason": b["reason"]}
            for b in rule_eval["rule_breakers"]
        ],
        "rule_alignment_audit": audit_rule_alignment(session, cards),
        "alignment_trajectory": compute_alignment_trajectory(
            session,
            transfer_agreement_rate=(
                transfer.get("pairwise_agreement_rate")  # type: ignore[arg-type]
                if session.get("transfer_revealed")
                else None
            ),
        ),
        "physical_check_queue": list(session.get("physical_check_queue", [])),  # type: ignore[arg-type]
        "transfer_metrics": transfer,
        "exported_at": _utc_now(),
    }


def export_decision_record_markdown(
    session: Mapping[str, object], cards: Mapping[str, EvidenceCard]
) -> str:
    data = export_decision_record_dict(session, cards)
    lines = [
        f"# 그룹 CMF 공동 판단 기준 결정 기록 ({data['session_id']})",
        "",
        f"- **실험 조건:** `{data['condition']}`",
        f"- **프로젝트 브리프:** {data['project_brief']}",
        f"- **필수 제약:** {', '.join(data['required_constraints']) or '없음'}",
        "",
        "## 상호 예측 정확도 및 정렬 진단",
    ]
    peer = data["peer_prediction_metrics"]
    lines.append(
        f"- 상호 예측 건수: {peer.get('total_predictions', 0)}, 적중률: {peer.get('hit_rate')}, "
        f"평균 Brier 점수: {peer.get('mean_brier')}, "
        f"평균 Jaccard: {peer.get('mean_jaccard')}, "
        f"Jaccard Brier: {peer.get('mean_jaccard_brier')}"
    )
    for diag in data["diagnosis_items"]:
        lines.append(
            f"- **{diag['diagnosis_id']} ({diag['member_a']} vs {diag['member_b']})** "
            f"[{diag['divergence_type']} · {diag['approval_state']}] — {diag['summary']}"
        )

    lines.extend(["", "## 합의된 조건부 규칙 (버전 이력 포함)"])
    for rule in data["rules"]:
        lines.append(
            f"- **{rule['rule_id']} v{rule['version']}** [{rule['status']}] "
            f"({rule['scope']}): {rule['statement']} | "
            f"포함: {', '.join(rule['include_keywords']) or '-'} | "
            f"제외: {', '.join(rule['exclude_keywords']) or '-'}"
        )
    if not data["rules"]:
        lines.append("- 없음")

    lines.extend(["", "## 규칙 경계 반례 (Rule-Breakers)"])
    for br in data["rule_breakers"]:
        lines.append(f"- **{br['specimen_id']}** — {br['reason']}")
    if not data["rule_breakers"]:
        lines.append("- 없음")

    transfer = data["transfer_metrics"]
    traj = data.get("alignment_trajectory", {})
    lines.extend(
        [
            "",
            "## 정렬 궤적 요약 (어휘 겹침 vs 규칙 구체성)",
            f"- {traj.get('trajectory_summary', '-')}",
            "",
            "## 미공개 사례 독립 적용 결과",
            f"- 쌍별 판단 일치율: {transfer['pairwise_agreement_rate']}, "
            f"제약 충족률: {transfer['constraint_satisfaction_rate']}",
        ]
    )
    return "\n".join(lines) + "\n"
