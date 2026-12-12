"""Session persistence, M2 event telemetry, and Individual/Group criteria engines."""

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from random import Random
import unicodedata
from uuid import uuid4

from cmf.evidence import EvidenceCard
from cmf.generation import _words
from cmf.retrieval import select_diagnostic_pairs
from cmf.splits import git_head_short


DEFAULT_SESSIONS_DIR = Path.home() / "Desktop" / "CMF-private" / "sessions"
IND_CONDITIONS = ("list", "free_compare", "diagnostic_pair")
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


def create_ind_session(
    *,
    condition: str = "diagnostic_pair",
    retrieval_mode: str = "raw",
    raw_brief: str = "",
    use_feedback_rerank: bool = True,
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
) -> dict[str, object]:
    """Mutate an individual session with undo support for pins, rejects, terms, and queues."""
    _push_ind_undo(session)
    pinned: list[str] = session["pinned_ids"]  # type: ignore[assignment]
    rejected: list[str] = session["rejected_ids"]  # type: ignore[assignment]
    notes: dict[str, str] = session["specimen_notes"]  # type: ignore[assignment]
    queue: list[dict[str, str]] = session["physical_check_queue"]  # type: ignore[assignment]
    keep_terms: list[str] = session["keep_terms"]  # type: ignore[assignment]
    avoid_terms: list[str] = session["avoid_terms"]  # type: ignore[assignment]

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


def create_ind_transfer_trials(
    session: dict[str, object],
    cards: Mapping[str, EvidenceCard],
    *,
    count: int = 4,
    seed: int = 42,
) -> list[dict[str, object]]:
    """Generate unseen specimen pairs (scores hidden) for post-scaffolding transfer checks."""
    seen = set(session["pinned_ids"]) | set(session["rejected_ids"])  # type: ignore[arg-type]
    for item in session["pair_judgments"]:  # type: ignore[attr-defined]
        seen.add(item["first_id"])
        seen.add(item["second_id"])
    pool = sorted(sid for sid in cards if sid not in seen)
    if len(pool) < 2:
        pool = sorted(cards)
    rng = Random(f"{session['session_id']}-{seed}")
    rng.shuffle(pool)

    trials: list[dict[str, object]] = []
    for idx in range(0, min(len(pool) - 1, count * 2), 2):
        trials.append(
            {
                "trial_id": f"T-{len(session['transfer_trials']) + len(trials) + 1:02d}",  # type: ignore[arg-type]
                "first_id": pool[idx],
                "second_id": pool[idx + 1],
                "hidden_scores": True,
                "judgments": {},
            }
        )
    session["transfer_trials"].extend(trials)  # type: ignore[union-attr]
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
        "project_brief": project_brief.strip(),
        "required_constraints": [c.strip() for c in required_constraints if c.strip()],
        "members": member_list,
        "submissions": {},
        "revealed": False,
        "diagnosis_items": [],
        "peer_prediction_metrics": {},
        "rules": [],
        "physical_check_queue": [],
        "transfer_trials": [],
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
            rows.append(
                {
                    "predictor_id": predictor_id,
                    "target_id": target_id,
                    "predicted_picks": sorted(predicted),
                    "actual_picks": sorted(actual),
                    "confidence": conf,
                    "hit": hit,
                    "brier_score": brier,
                }
            )
    if not rows:
        return {"total_predictions": 0, "hit_rate": None, "mean_brier": None, "per_prediction": []}
    return {
        "total_predictions": len(rows),
        "hit_rate": sum(float(r["hit"]) for r in rows) / len(rows),
        "mean_brier": sum(float(r["brier_score"]) for r in rows) / len(rows),
        "per_prediction": rows,
    }


def diagnose_group_alignment(
    session: Mapping[str, object], cards: Mapping[str, EvidenceCard]
) -> list[dict[str, object]]:
    """Detect false agreement, false disagreement, and reason divergence between pairs."""
    submissions: Mapping[str, Mapping[str, object]] = session.get("submissions", {})  # type: ignore[assignment]
    member_ids = [m["member_id"] for m in session["members"] if m["member_id"] in submissions]  # type: ignore[attr-defined]
    items: list[dict[str, object]] = []

    for idx in range(len(member_ids)):
        for jdx in range(idx + 1, len(member_ids)):
            m1, m2 = member_ids[idx], member_ids[jdx]
            s1, s2 = submissions[m1], submissions[m2]
            lex_sim = _jaccard(
                _token_and_bigram_set(str(s1.get("brief_text", ""))),
                _token_and_bigram_set(str(s2.get("brief_text", ""))),
            )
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

            if (p1 or p2) and lex_sim >= 0.30 and pick_jaccard < 0.34:
                kind = "same_words_different_picks"
                summary = (
                    f"{m1}와 {m2}의 언어 표현은 유사하나(어휘 유사도 {lex_sim:.2f}), "
                    f"선택한 적합 시편이 갈립니다(일치도 {pick_jaccard:.2f})."
                )
            elif shared_picks and reason_sims and reason_sim < 0.25:
                kind = "same_picks_different_reasons"
                summary = (
                    f"{m1}와 {m2}가 공통 시편({', '.join(shared_picks)})을 골랐으나 "
                    f"선택 이유가 다릅니다(이유 유사도 {reason_sim:.2f})."
                )
            elif (p1 or p2) and lex_sim < 0.30 and pick_jaccard >= 0.34:
                kind = "different_words_same_picks"
                summary = (
                    f"{m1}와 {m2}의 표현은 다르지만(어휘 유사도 {lex_sim:.2f}), "
                    f"같은 시편을 지목했습니다(일치도 {pick_jaccard:.2f})."
                )
            else:
                kind = "aligned"
                summary = (
                    f"{m1}와 {m2}의 브리프 표현(유사도 {lex_sim:.2f})과 "
                    f"선택 시편(일치도 {pick_jaccard:.2f})이 대체로 일치합니다."
                )

            pool = sorted((p1 - p2) | (p2 - p1)) or sorted(p1 | p2)
            boundary = select_diagnostic_pairs(cards, pool, max_pairs=1)
            items.append(
                {
                    "diagnosis_id": f"D-{len(items) + 1:02d}",
                    "member_a": m1,
                    "member_b": m2,
                    "divergence_type": kind,
                    "lexical_similarity": round(lex_sim, 4),
                    "pick_jaccard": round(pick_jaccard, 4),
                    "reason_similarity": round(reason_sim, 4),
                    "shared_picks": shared_picks,
                    "only_a_picks": sorted(p1 - p2),
                    "only_b_picks": sorted(p2 - p1),
                    "summary": summary,
                    "boundary_pair": boundary[0].to_dict() if boundary else None,
                    "approval_state": "ai_proposed",
                    "confirmations": {},
                }
            )
    return items


def reveal_grp_session(
    session: dict[str, object], cards: Mapping[str, EvidenceCard]
) -> dict[str, object]:
    if len(session["submissions"]) < 2:  # type: ignore[arg-type]
        raise ValueError("Simultaneous reveal requires at least two member submissions.")
    session["revealed"] = True
    session["diagnosis_items"] = diagnose_group_alignment(session, cards)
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


def evaluate_rules(
    cards: Mapping[str, EvidenceCard], rules: Sequence[Mapping[str, object]]
) -> dict[str, object]:
    """Rank specimens against team-approved rules and intentionally surface rule-breakers."""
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
        haystack = _norm(f"{card.affective_text} {card.metadata_text()}")
        matched_rules: list[str] = []
        violated_rules: list[str] = []
        matched_kws: list[str] = []
        violated_kws: list[str] = []
        net_score = 0.0

        for rule in approved:
            rid = str(rule["rule_id"])
            inc = [str(k) for k in rule.get("include_keywords", ())]  # type: ignore[attr-defined]
            exc = [str(k) for k in rule.get("exclude_keywords", ())]  # type: ignore[attr-defined]
            pos = set(rule.get("positive_ids", ()))  # type: ignore[arg-type]
            ce = set(rule.get("counterexample_ids", ()))  # type: ignore[arg-type]

            inc_hits = [kw for kw in inc if _norm(kw) in haystack]
            exc_hits = [kw for kw in exc if _norm(kw) in haystack]
            is_pos = sid in pos
            is_ce = sid in ce

            if inc_hits or is_pos:
                matched_rules.append(rid)
                matched_kws.extend(inc_hits)
                net_score += len(inc_hits) + (1.5 if is_pos else 0.0)
            if exc_hits or is_ce:
                violated_rules.append(rid)
                violated_kws.extend(exc_hits)
                net_score -= 1.5 * len(exc_hits) + (2.0 if is_ce else 0.0)

        if matched_rules or violated_rules:
            ranked.append(
                {
                    "specimen_id": sid,
                    "rule_score": round(net_score, 3),
                    "matched_rules": matched_rules,
                    "violated_rules": violated_rules,
                    "matched_keywords": list(dict.fromkeys(matched_kws)),
                    "violated_keywords": list(dict.fromkeys(violated_kws)),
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


def create_grp_transfer_trials(
    session: dict[str, object],
    cards: Mapping[str, EvidenceCard],
    *,
    count: int = 4,
    seed: int = 42,
) -> list[dict[str, object]]:
    seen: set[str] = set()
    for sub in session["submissions"].values():  # type: ignore[attr-defined]
        seen.update(sub.get("personal_picks", ()))
        seen.update(sub.get("project_fit_picks", ()))
    for rule in session["rules"]:  # type: ignore[attr-defined]
        seen.update(rule.get("positive_ids", ()))
        seen.update(rule.get("counterexample_ids", ()))

    pool = sorted(sid for sid in cards if sid not in seen) or sorted(cards)
    rng = Random(f"{session['session_id']}-{seed}")
    rng.shuffle(pool)

    trials: list[dict[str, object]] = []
    for sid in pool[:count]:
        trials.append(
            {
                "trial_id": f"GT-{len(session['transfer_trials']) + len(trials) + 1:02d}",  # type: ignore[arg-type]
                "specimen_id": sid,
                "hidden_scores_and_peer_views": True,
                "judgments": {},
            }
        )
    session["transfer_trials"].extend(trials)  # type: ignore[union-attr]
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


def evaluate_transfer_agreement(session: Mapping[str, object]) -> dict[str, object]:
    trials: list[dict[str, object]] = session.get("transfer_trials", [])  # type: ignore[assignment]
    pair_agreements: list[float] = []
    constraint_flags: list[float] = []
    per_specimen: list[dict[str, object]] = []

    for trial in trials:
        judgments: Mapping[str, Mapping[str, object]] = trial.get("judgments", {})  # type: ignore[assignment]
        members = sorted(judgments)
        for member_id in members:
            constraint_flags.append(1.0 if judgments[member_id].get("constraints_met") else 0.0)
        if len(members) < 2:
            continue
        pair_hits: list[float] = []
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                same = judgments[members[i]]["decision"] == judgments[members[j]]["decision"]
                pair_hits.append(1.0 if same else 0.0)
        pair_agreements.extend(pair_hits)
        counts = Counter(str(judgments[m]["decision"]) for m in members)
        per_specimen.append(
            {
                "trial_id": trial["trial_id"],
                "specimen_id": trial["specimen_id"],
                "judgments_count": len(members),
                "decisions": dict(counts),
                "pairwise_agreement": sum(pair_hits) / len(pair_hits),
            }
        )

    return {
        "specimens_total": len(trials),
        "paired_specimens": len(per_specimen),
        "pairwise_agreement_rate": (
            sum(pair_agreements) / len(pair_agreements) if pair_agreements else None
        ),
        "constraint_satisfaction_rate": (
            sum(constraint_flags) / len(constraint_flags) if constraint_flags else None
        ),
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
) -> dict[str, object]:
    """Serialize group session while enforcing blind privacy before simultaneous reveals."""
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
        visible_trials = raw_trials
        transfer_metrics = evaluate_transfer_agreement(session)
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
            "per_specimen": [],
        }

    return {
        "session_id": session["session_id"],
        "track": "grp",
        "created_at": session["created_at"],
        "updated_at": session["updated_at"],
        "condition": session["condition"],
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
        "physical_check_queue": list(session.get("physical_check_queue", [])),  # type: ignore[arg-type]
        "transfer_trials": visible_trials,
        "transfer_metrics": transfer_metrics,
    }


def export_decision_record_dict(
    session: Mapping[str, object], cards: Mapping[str, EvidenceCard]
) -> dict[str, object]:
    if not session.get("revealed"):
        raise ValueError("Simultaneous reveal must occur before exporting a team decision record.")
    rule_eval = evaluate_rules(cards, session.get("rules", ()))  # type: ignore[arg-type]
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
        "physical_check_queue": list(session.get("physical_check_queue", [])),  # type: ignore[arg-type]
        "transfer_metrics": evaluate_transfer_agreement(session),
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
        f"평균 Brier 점수: {peer.get('mean_brier')}"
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
    lines.extend(
        [
            "",
            "## 미공개 사례 독립 적용 결과",
            f"- 쌍별 판단 일치율: {transfer['pairwise_agreement_rate']}, "
            f"제약 충족률: {transfer['constraint_satisfaction_rate']}",
        ]
    )
    return "\n".join(lines) + "\n"
