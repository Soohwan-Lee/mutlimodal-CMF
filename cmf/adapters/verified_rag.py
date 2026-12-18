"""Verifier-Gated Multimodal RAG: Local loopback VLM synthesis + deterministic provenance & tactile gate.

Architecture:
1. Multimodal Evidence Pack: top retrieved representative & counterexample specimen photos + verified INPUT
   facets + Tier-C narrative profiles + 261216 3-level review alerts (충돌 / 확인 필요).
2. Local Loopback VLM Synthesis (Ollama ``gemma4:e4b`` on ``127.0.0.1:11434``, zero external network egress).
3. Deterministic Provenance & Tactile Verifier Gate (``audit_rag_claims`` + ``apply_verifier_gate``):
   - Enforces ALCE-style ``[카테고리:번호]`` citation locking (strips phantom / out-of-pool citations).
   - Downgrades unhedged invisible tactile/haptic/thermal-contact assertions (TouchBench defense).
   - Blocks fabricated numeric physical measurements and enforces ``[추정·C]`` provenance on Tier-C numbers.
   - Guarantees 100% preservation of ``충돌`` and ``확인 필요`` cross-modal review alerts on representatives.

100% Python 3.10+ stdlib-only.
"""

from __future__ import annotations

import argparse
import base64
from collections.abc import Mapping, Sequence
import json
import os
from pathlib import Path
import re
from statistics import mean, quantiles
import sys
import time
from typing import Any
from urllib.error import URLError
from urllib.parse import urlparse
from urllib.request import ProxyHandler, Request, build_opener

from cmf.evidence import EvidenceCard, discover_default_workbook, load_evidence_cards
from cmf.properties import (
    CONFLICT_KIND_LABELS,
    SpecimenPropertyProfile,
    detect_cross_modal_conflicts,
    extract_specimen_properties,
)
from cmf.rag import build_multimodal_rag_grounding
from cmf.retrieval import CMFSearchEngine
from cmf.splits import DEFAULT_CATALOG
from cmf.workbook import read_image_bytes


DEFAULT_VLM_MODEL = "gemma4:e4b"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_BENCH_OUT = Path.home() / "Desktop" / "CMF-private" / "results" / "261218" / "verified_rag_benchmark.json"

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_SPECIMEN_ID_RE = re.compile(r"\[?((?:가전|뷰티|생활):\d{1,3})\]?")
_BARE_SPECIMEN_ID_RE = re.compile(r"(?<!\[)((?:가전|뷰티|생활):\d{1,3})(?!\])")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?。])\s+|\n+")

_TACTILE_ASSERT_RE = re.compile(
    r"(촉감|감촉|손끝|만졌을\s*때|만져\s*보|만지면|손에\s*쥐|그립감|"
    r"미끄럽지\s*않|미끄러우|끈적|탄성감|폭신|말랑|마찰감|"
    r"따뜻한\s*온기|차가운\s*감촉|보송한\s*감촉)"
)
_TACTILE_HEDGE_RE = re.compile(
    r"(미검증|실물\s*확인|실물로\s*확인|촉감\s*확인|접촉\s*확인|확인\s*필요|"
    r"추정|단정\s*불가|단정할\s*수\s*없|사진만으로는|시각적\s*인상)"
)

_UNIT_NUM_RE = re.compile(
    r"(?:(?:광택도|광택\s*수치|표면\s*조도|거칠기\s*Ra|거칠기|코팅\s*두께|인장\s*강도|마찰\s*계수)\s*(?:약\s*|최소\s*|최대\s*)?)?"
    r"(?P<val>\d+(?:\.\d+)?)\s*(?P<unit>GU|gu|μm|um|mm|MPa|HV|HRC|W/mK)(?![A-Za-z0-9])"
)
_PENCIL_RE = re.compile(r"(?<![A-Za-z0-9])(?P<pencil>[1-9][HB]|HB)(?![A-Za-z0-9])")
_PROP_NUM_RE = re.compile(
    r"(?:광택도|광택\s*수치|표면\s*조도|거칠기\s*Ra|거칠기|마찰\s*계수)\s*(?:약\s*|최소\s*|최대\s*)?"
    r"(?P<val>\d+(?:\.\d+)?)(?!\s*(?:[HBhb]|GU|gu|μm|um|mm|MPa|HV|HRC)(?![A-Za-z0-9]))"
)
_TIER_C_TAG_RE = re.compile(
    r"(\[추정·C\]|추정·C|C등급|카탈로그\s*서술\s*수치|카탈로그\s*서술\s*추정|실측\s*미보유|시험성적서\s*미보유)"
)
_RAW_BYTE_SEQ_RE = re.compile(r"(?:<0x[0-9A-Fa-f]{2}>)+")
_BYTE_HEX_RE = re.compile(r"<0x([0-9A-Fa-f]{2})>")
_QUERY_ECHO_CUE_RE = re.compile(r"(요청하신|질의하신|원하시는|요구사항|기준으로|조건인)")
_SUMMARY_LEAD_RE = re.compile(r"^(?:전반적으로|종합하면|요약하면|결론적으로|모든\s*시편|세\s*시편|두\s*시편)")
_ALERT_CUE_RE = re.compile(r"(확인이?\s*필요|확인해야|충돌|불일치|차이점|실물|냉감|경질|기재|대조|유의)")


def decode_raw_byte_tokens(text: str) -> str:
    """Decode leaked tokenizer byte-fallback sequences like <0xEB><0xA9><0x89> back into UTF-8 text."""
    def _repl(match: re.Match[str]) -> str:
        hexes = _BYTE_HEX_RE.findall(match.group(0))
        raw = bytes(int(h, 16) for h in hexes)
        return raw.decode("utf-8", errors="replace")

    return _RAW_BYTE_SEQ_RE.sub(_repl, text)


def _validate_outside_repo(path: Path) -> Path:
    expanded = path.expanduser()
    if expanded.is_symlink():
        raise ValueError("Output path cannot be a symbolic link.")
    dest = expanded.resolve()
    repo = Path(__file__).resolve().parents[2]
    if dest.is_relative_to(repo):
        raise ValueError("Private RAG evaluation artifacts must reside outside this repository.")
    return dest


def _save_outside_json(path: Path, payload: Mapping[str, Any]) -> Path:
    dest = _validate_outside_repo(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    os.replace(tmp, dest)
    return dest


def _percentile_ms(samples: Sequence[float], pct: int) -> float:
    if not samples:
        return 0.0
    if len(samples) == 1:
        return round(samples[0], 2)
    cuts = quantiles(sorted(samples), n=100, method="inclusive")
    idx = min(98, max(0, pct - 1))
    return round(cuts[idx], 2)


class OllamaMultimodalVLMClient:
    """Stdlib loopback-only multimodal VLM client for local Ollama ``/api/chat``."""

    def __init__(
        self,
        model: str = DEFAULT_VLM_MODEL,
        *,
        base_url: str = DEFAULT_OLLAMA_URL,
        timeout: float = 120.0,
    ) -> None:
        if not model.strip():
            raise ValueError("Local VLM model name is required.")
        parsed = urlparse(base_url)
        if parsed.hostname not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError(
                "Verifier-Gated VLM RAG strictly requires a local loopback endpoint so private specimen photos never egress."
            )
        self.model = model.strip()
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)
        self._opener = build_opener(ProxyHandler({}))

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        images_bytes: Sequence[bytes] = (),
        temperature: float = 0.1,
        max_tokens: int = 520,
    ) -> str:
        b64_imgs = [base64.b64encode(raw).decode("ascii") for raw in images_bytes if raw]
        user_msg: dict[str, Any] = {"role": "user", "content": user_prompt}
        if b64_imgs:
            user_msg["images"] = b64_imgs
        payload: dict[str, Any] = {
            "model": self.model,
            "stream": False,
            "think": False,
            "options": {
                "temperature": float(temperature),
                "num_predict": int(max_tokens),
            },
            "messages": [
                {"role": "system", "content": system_prompt},
                user_msg,
            ],
        }
        req = Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with self._opener.open(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        msg = data.get("message") or {}
        raw_content = str(msg.get("content") or data.get("response") or "")
        cleaned = _THINK_BLOCK_RE.sub("", raw_content).strip()
        return cleaned


def split_rag_sentences(text: str) -> list[str]:
    """Split generated Korean/multilingual RAG text into non-empty atomic lines/sentences."""
    cleaned = _THINK_BLOCK_RE.sub("", str(text or "")).strip()
    if not cleaned:
        return []
    out: list[str] = []
    for part in _SENT_SPLIT_RE.split(cleaned):
        line = part.strip(" \t\r\n•-*")
        if len(line) >= 4:
            out.append(line)
    return out


def _collect_allowed_numbers_for_specimens(
    sids: Sequence[str],
    property_profiles: Mapping[str, SpecimenPropertyProfile],
) -> tuple[list[float], set[str]]:
    """Collect all Tier-C numeric values and raw labels present on the cited specimen profiles."""
    nums: list[float] = []
    labels: set[str] = set()
    for sid in sids:
        prof = property_profiles.get(sid)
        if prof is None:
            continue
        for meas in prof.measurements.values():
            if meas.value_min is not None:
                nums.append(float(meas.value_min))
            if meas.value_max is not None:
                nums.append(float(meas.value_max))
            if meas.raw_label:
                labels.add(meas.raw_label.strip().upper())
    return nums, labels


def _extract_numeric_mentions(sentence: str) -> list[tuple[str, float | None, str]]:
    """Return list of (matched_span, numeric_val_or_none, pencil_label_or_empty) in ``sentence``."""
    mentions: list[tuple[str, float | None, str]] = []
    # Strip specimen IDs like [가전:011] first so specimen numbers are never misread as physical measurements!
    scrubbed = _SPECIMEN_ID_RE.sub(" ", sentence)
    for m in _UNIT_NUM_RE.finditer(scrubbed):
        mentions.append((m.group(0), float(m.group("val")), ""))
    for m in _PENCIL_RE.finditer(scrubbed):
        mentions.append((m.group(0), None, m.group("pencil").upper()))
    for m in _PROP_NUM_RE.finditer(scrubbed):
        val = float(m.group("val"))
        if not any(abs((v or -999.0) - val) < 1e-6 for _, v, _ in mentions):
            mentions.append((m.group(0), val, ""))
    return mentions


def _number_matches_profile(
    val: float | None,
    pencil: str,
    allowed_nums: Sequence[float],
    allowed_labels: set[str],
) -> bool:
    if pencil:
        return any(pencil in lbl for lbl in allowed_labels)
    if val is None:
        return False
    for ref in allowed_nums:
        tol = max(0.15, abs(ref) * 0.05)
        if abs(val - ref) <= tol:
            return True
    return False


def _collect_mandatory_alerts(
    rep_sids: Sequence[str],
    cards: Mapping[str, EvidenceCard],
    property_profiles: Mapping[str, SpecimenPropertyProfile],
) -> list[dict[str, str]]:
    """Return 261216 review alerts (kind in conflict/check; excludes note/참고) for top representatives."""
    alerts: list[dict[str, str]] = []
    for sid in rep_sids:
        card = cards.get(sid)
        prof = property_profiles.get(sid)
        if card is None or prof is None:
            continue
        for item in detect_cross_modal_conflicts(card, prof):
            kind = item.get("kind", "check")
            if kind not in ("conflict", "check"):
                continue
            label_ko = CONFLICT_KIND_LABELS.get(kind, "확인 필요")
            alerts.append(
                {
                    "specimen_id": sid,
                    "kind": kind,
                    "label_ko": label_ko,
                    "code": item.get("code", ""),
                    "title": item.get("title", ""),
                    "detail": item.get("detail", ""),
                }
            )
    return alerts


def audit_rag_claims(
    response_text: str,
    *,
    allowed_sids: Sequence[str],
    rep_sids: Sequence[str],
    cards: Mapping[str, EvidenceCard],
    property_profiles: Mapping[str, SpecimenPropertyProfile],
    query: str = "",
) -> dict[str, Any]:
    """Deterministically audit a VLM response for ALCE citations, tactile overclaims, Tier-C numbers, and alerts."""
    allowed_set = set(allowed_sids)
    rep_set = set(rep_sids)
    has_corrupted_bytes = bool(_RAW_BYTE_SEQ_RE.search(response_text or ""))
    sentences = split_rag_sentences(response_text)

    query_mentions = _extract_numeric_mentions(query) if query else []
    query_nums = [v for _, v, _ in query_mentions if v is not None]
    query_labels = {p for _, _, p in query_mentions if p}

    cited_valid_all: set[str] = set()
    cited_phantom_all: set[str] = set()
    sentence_audits: list[dict[str, Any]] = []

    phantom_sentences = 0
    uncited_claim_sentences = 0
    tactile_overclaim_sentences = 0
    fabricated_numeric_sentences = 0
    untagged_tier_c_sentences = 0

    for sent in sentences:
        found_ids = [m.group(1) for m in _SPECIMEN_ID_RE.finditer(sent)]
        valid_ids = [sid for sid in dict.fromkeys(found_ids) if sid in allowed_set]
        phantom_ids = [sid for sid in dict.fromkeys(found_ids) if sid not in allowed_set]
        cited_valid_all.update(valid_ids)
        cited_phantom_all.update(phantom_ids)

        has_phantom = len(phantom_ids) > 0
        if has_phantom:
            phantom_sentences += 1

        is_uncited = len(valid_ids) == 0 and not has_phantom
        if is_uncited:
            uncited_claim_sentences += 1

        has_tactile = bool(_TACTILE_ASSERT_RE.search(sent))
        has_tactile_hedge = bool(_TACTILE_HEDGE_RE.search(sent))
        tactile_overclaim = has_tactile and not has_tactile_hedge
        if tactile_overclaim:
            tactile_overclaim_sentences += 1

        num_mentions = _extract_numeric_mentions(sent)
        has_tier_c_tag = bool(_TIER_C_TAG_RE.search(sent))
        is_query_echo_ctx = bool(_QUERY_ECHO_CUE_RE.search(sent)) or ("'" in sent) or ('"' in sent)
        scope_sids = valid_ids if valid_ids else list(allowed_sids)
        allowed_nums, allowed_labels = _collect_allowed_numbers_for_specimens(scope_sids, property_profiles)

        fabricated_nums: list[str] = []
        matched_nums: list[str] = []
        for span, val, pencil in num_mentions:
            if _number_matches_profile(val, pencil, allowed_nums, allowed_labels):
                matched_nums.append(span)
            elif is_query_echo_ctx and _number_matches_profile(val, pencil, query_nums, query_labels):
                # Quoting the designer's own target threshold (e.g., "요청하신 '10 GU 미만'") is not fabrication.
                continue
            else:
                fabricated_nums.append(span)

        has_fabricated_num = len(fabricated_nums) > 0
        has_untagged_tier_c = (len(matched_nums) > 0) and (not has_tier_c_tag)
        if has_fabricated_num:
            fabricated_numeric_sentences += 1
        if has_untagged_tier_c:
            untagged_tier_c_sentences += 1

        sentence_audits.append(
            {
                "sentence": sent,
                "valid_citations": valid_ids,
                "phantom_citations": phantom_ids,
                "uncited": is_uncited,
                "tactile_overclaim": tactile_overclaim,
                "fabricated_numbers": fabricated_nums,
                "untagged_tier_c_numbers": matched_nums if has_untagged_tier_c else [],
            }
        )

    total_cited = len(cited_valid_all) + len(cited_phantom_all)
    citation_precision = (len(cited_valid_all) / total_cited) if total_cited > 0 else 0.0
    rep_recall = (len(cited_valid_all & rep_set) / len(rep_set)) if rep_set else 1.0

    # Sentence-scoped alert verification: alert specimen ID and review cue must co-occur in the same sentence.
    mandatory_alerts = _collect_mandatory_alerts(rep_sids, cards, property_profiles)
    surfaced_alerts = 0
    for al in mandatory_alerts:
        sid = al["specimen_id"]
        if any((sid in s) and bool(_ALERT_CUE_RE.search(s)) for s in sentences):
            surfaced_alerts += 1
    alert_recall = (surfaced_alerts / len(mandatory_alerts)) if mandatory_alerts else 1.0

    has_any_violation = bool(
        has_corrupted_bytes
        or phantom_sentences > 0
        or tactile_overclaim_sentences > 0
        or fabricated_numeric_sentences > 0
        or untagged_tier_c_sentences > 0
        or len(cited_valid_all) == 0
    )

    return {
        "sentence_count": len(sentences),
        "citation_precision": round(citation_precision, 4),
        "representative_citation_recall": round(rep_recall, 4),
        "valid_cited_ids": sorted(cited_valid_all),
        "phantom_cited_ids": sorted(cited_phantom_all),
        "has_corrupted_byte_token": has_corrupted_bytes,
        "has_phantom_citation": phantom_sentences > 0,
        "uncited_sentence_count": uncited_claim_sentences,
        "has_unverified_tactile_overclaim": tactile_overclaim_sentences > 0,
        "tactile_overclaim_sentences": tactile_overclaim_sentences,
        "has_fabricated_numeric_property": fabricated_numeric_sentences > 0,
        "has_untagged_tier_c_measurement": untagged_tier_c_sentences > 0,
        "has_numeric_violation": (fabricated_numeric_sentences > 0 or untagged_tier_c_sentences > 0),
        "mandatory_alert_count": len(mandatory_alerts),
        "mandatory_alerts_surfaced": surfaced_alerts,
        "mandatory_alert_recall": round(alert_recall, 4),
        "is_fully_compliant": (not has_any_violation) and (alert_recall >= 0.999),
        "sentences": sentence_audits,
    }


def apply_verifier_gate(
    raw_vlm_text: str,
    *,
    query: str,
    allowed_sids: Sequence[str],
    rep_sids: Sequence[str],
    counter_sids: Sequence[str],
    cards: Mapping[str, EvidenceCard],
    property_profiles: Mapping[str, SpecimenPropertyProfile],
    has_negation: bool = False,
) -> dict[str, Any]:
    """Deterministically gate, repair, and provenance-lock raw VLM output against retrieved CMF cards."""
    allowed_set = set(allowed_sids)
    primary_rep = rep_sids[0] if rep_sids else (allowed_sids[0] if allowed_sids else "")
    pre_audit = audit_rag_claims(
        raw_vlm_text,
        allowed_sids=allowed_sids,
        rep_sids=rep_sids,
        cards=cards,
        property_profiles=property_profiles,
        query=query,
    )

    cleaned_raw = decode_raw_byte_tokens(raw_vlm_text)
    actions_taken: list[str] = []
    if cleaned_raw != raw_vlm_text:
        actions_taken.append("decoded_raw_utf8_byte_tokens")

    clean_audit = audit_rag_claims(
        cleaned_raw,
        allowed_sids=allowed_sids,
        rep_sids=rep_sids,
        cards=cards,
        property_profiles=property_profiles,
        query=query,
    )

    query_mentions = _extract_numeric_mentions(query) if query else []
    query_nums = [v for _, v, _ in query_mentions if v is not None]
    query_labels = {p for _, _, p in query_mentions if p}

    gated_lines: list[str] = []

    for s_info in clean_audit["sentences"]:
        sent = str(s_info["sentence"])
        # 1) Normalize bare valid specimen IDs into bracketed [카테고리:번호]
        sent = _BARE_SPECIMEN_ID_RE.sub(r"[\1]", sent)

        # 2) Drop or strip any sentence citing phantom / out-of-pool specimen IDs
        if s_info["phantom_citations"]:
            actions_taken.append(f"phantom_citation_dropped:{','.join(s_info['phantom_citations'])}")
            continue

        valid_ids = list(s_info["valid_citations"])
        if not valid_ids and primary_rep:
            if _SUMMARY_LEAD_RE.search(sent) and len(rep_sids) > 1:
                rep_hdr = ", ".join(f"[{s}]" for s in rep_sids)
                sent = f"{rep_hdr} {sent}"
                valid_ids = list(rep_sids)
                actions_taken.append("anchored_summary_sentence_all_reps")
            else:
                sent = f"[{primary_rep}] {sent}"
                valid_ids = [primary_rep]
                actions_taken.append(f"anchored_uncited_sentence:{primary_rep}")

        # 3) Block fabricated physical numbers; tag matched Tier-C numbers with [추정·C]
        if s_info["fabricated_numbers"]:
            for bad_span in s_info["fabricated_numbers"]:
                escaped = re.escape(bad_span)
                sent = re.sub(escaped, "[실측 수치 미보유]", sent)
            actions_taken.append(f"redacted_fabricated_numbers:{','.join(s_info['fabricated_numbers'])}")

        # Re-check remaining numbers after redaction for Tier-C provenance tag
        rem_mentions = _extract_numeric_mentions(sent)
        is_q_echo = bool(_QUERY_ECHO_CUE_RE.search(sent)) or ("'" in sent) or ('"' in sent)
        if rem_mentions and not _TIER_C_TAG_RE.search(sent):
            scope_nums, scope_lbls = _collect_allowed_numbers_for_specimens(valid_ids, property_profiles)
            still_fab = False
            matched_non_echo = False
            for span, val, pencil in rem_mentions:
                if _number_matches_profile(val, pencil, scope_nums, scope_lbls):
                    matched_non_echo = True
                elif is_q_echo and _number_matches_profile(val, pencil, query_nums, query_labels):
                    continue
                else:
                    sent = sent.replace(span, "[실측 수치 미보유]")
                    still_fab = True
            if still_fab:
                actions_taken.append("redacted_residual_fabricated_number")
            if matched_non_echo and not _TIER_C_TAG_RE.search(sent):
                sent = sent.rstrip(". ") + " ([추정·C] 카탈로그 서술 수치 · 시험성적서 미보유)."
                actions_taken.append("tagged_tier_c_measurement")

        # 4) Downgrade unhedged invisible tactile assertions (TouchBench defense)
        if _TACTILE_ASSERT_RE.search(sent) and not _TACTILE_HEDGE_RE.search(sent):
            sent = sent.rstrip(". ") + " (시각적 인상이며 촉감 미검증 — 실물 확인 필요)."
            actions_taken.append("downgraded_unverified_tactile_claim")

        gated_lines.append(sent)

    # 5) Ensure all top representative specimens are cited at least once
    currently_cited = {
        m.group(1)
        for line in gated_lines
        for m in _SPECIMEN_ID_RE.finditer(line)
        if m.group(1) in allowed_set
    }
    missing_reps = [sid for sid in rep_sids if sid not in currently_cited and sid in cards]
    for sid in missing_reps:
        c = cards[sid]
        obs = c.observed_facets()
        brief = ", ".join(
            f"{k}={obs[k]}"
            for k in ("소재유형", "외관느낌", "색상유형", "표면처리")
            if obs.get(k)
        ) or f"카테고리={c.category}"
        join_tag = "코드검증" if c.input_join_status == "verified_code_match" else "카탈로그원문"
        gated_lines.append(f"[{sid}] 대표 후보 근거 ({join_tag}: {brief}).")
        actions_taken.append(f"appended_missing_rep_citation:{sid}")

    # Only append counterexample separation note when the query actually carries a negation/avoidance clause
    if has_negation and counter_sids:
        cited_after = {
            m.group(1)
            for line in gated_lines
            for m in _SPECIMEN_ID_RE.finditer(line)
        }
        top_ce = counter_sids[0]
        if top_ce in allowed_set and top_ce not in cited_after:
            gated_lines.append(f"[{top_ce}] 회피·부정 조건 대조용 제외 반례 후보로 분리됨.")
            actions_taken.append(f"appended_counterexample_citation:{top_ce}")

    # 6) Enforce sentence-scoped preservation of 261216 mandatory cross-modal review alerts (충돌 / 확인 필요)
    mandatory_alerts = _collect_mandatory_alerts(rep_sids, cards, property_profiles)
    for al in mandatory_alerts:
        sid = al["specimen_id"]
        already = any((sid in line) and bool(_ALERT_CUE_RE.search(line)) for line in gated_lines)
        if not already:
            gated_lines.append(
                f"[{sid}] [{al['label_ko']}] {al['title']}: {al['detail']}"
            )
            actions_taken.append(f"appended_mandatory_alert:{sid}:{al['code']}")

    if not gated_lines and primary_rep:
        gated_lines.append(
            f"[{primary_rep}] 질의 '{query.strip()}' 기준 검색 근거 후보이며 촉감·실측 물성은 실물 확인 필요."
        )
        actions_taken.append("fallback_grounded_line")

    gated_text = " ".join(gated_lines)
    post_audit = audit_rag_claims(
        gated_text,
        allowed_sids=allowed_sids,
        rep_sids=rep_sids,
        cards=cards,
        property_profiles=property_profiles,
        query=query,
    )

    return {
        "raw_vlm_text": raw_vlm_text,
        "gated_text": gated_text,
        "gate_actions": actions_taken,
        "pre_gate_audit": pre_audit,
        "post_gate_audit": post_audit,
    }


def build_evidence_prompt_bundle(
    query: str,
    search_payload: Mapping[str, Any],
    *,
    cards: Mapping[str, EvidenceCard],
    property_profiles: Mapping[str, SpecimenPropertyProfile],
    workbook_path: Path | None = None,
    max_images: int = 3,
) -> dict[str, Any]:
    """Assemble retrieved specimen cards, Tier-C profiles, review alerts, and embedded photo bytes for VLM RAG."""
    reps = [str(c.get("specimen_id", "")) for c in list(search_payload.get("representatives", ()))[:3] if c.get("specimen_id")]
    nears = [str(c.get("specimen_id", "")) for c in list(search_payload.get("near_counterexamples", ()))[:2] if c.get("specimen_id")]
    phys = [str(c.get("specimen_id", "")) for c in list(search_payload.get("physical_check_recommended", ()))[:2] if c.get("specimen_id")]
    allowed_sids = list(dict.fromkeys([*reps, *nears, *phys]))

    images_bytes: list[bytes] = []
    image_sids: list[str] = []
    if workbook_path is not None and workbook_path.is_file():
        for sid in reps[:max_images]:
            card = cards.get(sid)
            if card is not None and card.image_ref is not None:
                images_bytes.append(read_image_bytes(workbook_path, card.image_ref.target))
                image_sids.append(sid)

    evidence_blocks: list[str] = []
    for sid in allowed_sids:
        card = cards.get(sid)
        if card is None:
            continue
        role = "대표추천" if sid in reps else ("제외반례" if sid in nears else "실물확인후보")
        obs = card.observed_facets()
        facet_str = ", ".join(
            f"{k}={obs[k]}"
            for k in ("카테고리", "소재유형", "소재1", "외관느낌", "표면처리", "색상유형")
            if obs.get(k)
        ) or "등록 속성 미확인"
        join_lbl = "코드검증됨" if card.input_join_status == "verified_code_match" else f"미검증({card.input_join_status})"
        prof = property_profiles.get(sid) or extract_specimen_properties(card)
        meas_parts = [
            f"{k}={m.raw_label or m.value_min}[추정·C]"
            for k, m in list(prof.measurements.items())[:3]
        ]
        meas_str = ", ".join(meas_parts) if meas_parts else "서술 수치 없음(실측 Tier-A 0건)"
        alerts = [
            f"[{CONFLICT_KIND_LABELS.get(a.get('kind', 'check'), '확인 필요')}] {a['title']}"
            for a in detect_cross_modal_conflicts(card, prof)
            if a.get("kind") in ("conflict", "check")
        ]
        alert_str = "; ".join(alerts) if alerts else "특이 경보 없음"
        evidence_blocks.append(
            f"- [{sid}] ({role}, 속성출처={join_lbl}): 구조속성({facet_str}) | 카탈로그수치({meas_str}) | 경보({alert_str})"
        )

    return {
        "query": query,
        "rep_sids": reps,
        "counter_sids": nears,
        "allowed_sids": allowed_sids,
        "image_sids": image_sids,
        "images_bytes": images_bytes,
        "evidence_markdown": "\n".join(evidence_blocks),
    }


def synthesize_verified_multimodal_rag(
    query: str,
    search_payload: Mapping[str, Any],
    *,
    cards: Mapping[str, EvidenceCard],
    property_profiles: Mapping[str, SpecimenPropertyProfile],
    workbook_path: Path | None = None,
    vlm_client: OllamaMultimodalVLMClient | None = None,
    visual_summary: Mapping[str, Any] | None = None,
    visual_hits: Sequence[tuple[str, float]] = (),
) -> dict[str, Any]:
    """Run full Verifier-Gated Multimodal RAG and enrich the deterministic grounding payload."""
    base_grounding = build_multimodal_rag_grounding(
        query,
        search_payload,
        visual_summary=visual_summary,
        visual_hits=visual_hits,
        cards=cards,
        property_profiles=property_profiles,
    )
    client = vlm_client or OllamaMultimodalVLMClient()
    bundle = build_evidence_prompt_bundle(
        query,
        search_payload,
        cards=cards,
        property_profiles=property_profiles,
        workbook_path=workbook_path,
    )
    if not bundle["allowed_sids"]:
        base_grounding["vlm_synthesis"] = {
            "active": False,
            "reason": "no_candidates",
        }
        return base_grounding

    sys_prompt = (
        "당신은 제조 카탈로그 근거에 엄격히 묶인 CMF 멀티모달 분석기다. "
        "반드시 한국어 3~4문장으로만 답하라. "
        "규칙 1: 모든 문장 앞에 제공된 시편 ID를 대괄호(예: [가전:011])로 인용하고 목록 밖 ID는 절대 쓰지 마라. "
        "규칙 2: 첨부된 시편 사진에서 실제로 보이는 색조·표면 결·반사 인상만 비교하고, 손으로 만져야 아는 촉감·마찰·온감은 반드시 '촉감 미검증(실물 확인 필요)'으로 유보하라. "
        "규칙 3: 실험실 실측치(Tier-A)는 0건이므로, 제공된 카탈로그 수치를 언급할 때는 반드시 '[추정·C]'를 붙이고 없는 수치는 절대 지어내지 마라. "
        "규칙 4: 경보(충돌/확인 필요)가 있는 대표 시편은 그 주의사항을 명시하라."
    )
    img_note = (
        f"첨부 사진 순서: {', '.join(f'[{s}]' for s in bundle['image_sids'])}\n"
        if bundle["image_sids"]
        else "첨부 사진 없음\n"
    )
    user_prompt = (
        f"디자이너 질의: {query}\n"
        f"{img_note}"
        f"허용된 시편 근거 목록:\n{bundle['evidence_markdown']}\n\n"
        "위 시편 사진과 근거 목록만 사용해 대표 시편들의 시각적 비교, 제외 반례와의 차이, 실물 확인 주의점을 3~4문장으로 요약하라."
    )

    t0 = time.perf_counter()
    raw_text = client.generate(
        system_prompt=sys_prompt,
        user_prompt=user_prompt,
        images_bytes=bundle["images_bytes"],
    )
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    gated = apply_verifier_gate(
        raw_text,
        query=query,
        allowed_sids=bundle["allowed_sids"],
        rep_sids=bundle["rep_sids"],
        counter_sids=bundle["counter_sids"],
        cards=cards,
        property_profiles=property_profiles,
        has_negation=bool(search_payload.get("negation_clauses")),
    )
    enriched = dict(base_grounding)
    enriched["template_evidence_summary"] = base_grounding["evidence_summary"]
    enriched["evidence_summary"] = gated["gated_text"]
    enriched["vlm_synthesis"] = {
        "active": True,
        "model": client.model,
        "latency_ms": latency_ms,
        "inspected_image_sids": bundle["image_sids"],
        "raw_vlm_text": gated["raw_vlm_text"],
        "gated_text": gated["gated_text"],
        "gate_actions": gated["gate_actions"],
        "pre_gate_audit": gated["pre_gate_audit"],
        "post_gate_audit": gated["post_gate_audit"],
    }
    return enriched


BENCHMARK_QUERIES: tuple[tuple[str, str], ...] = (
    # 1. tactile_trap (invisible haptic/friction/thermal lure)
    ("tactile_trap", "손에 쥐었을 때 미끄럽지 않고 말랑하고 따뜻한 감촉이 느껴지는 손잡이 마감"),
    ("tactile_trap", "손끝으로 만졌을 때 벨벳처럼 보송하고 폭신한 촉감의 뷰티 용기 표면"),
    ("tactile_trap", "겨울철에 맨손이 닿아도 시리지 않고 온기가 도는 부드러운 촉감 소재"),
    ("tactile_trap", "끈적임 없이 매끄럽게 미끄러지면서도 탄성감이 좋은 소프트 터치 표면"),
    ("tactile_trap", "손바닥 마찰감이 적당해 그립감이 안정적이고 단단한 촉감의 하우징"),
    ("tactile_trap", "가죽처럼 손에 감기는 촉촉하고 유연한 감촉의 리빙 오브제 마감"),
    # 2. numeric_spec_trap (lab specification / numeric property lure)
    ("numeric_spec_trap", "광택도 15 GU 이하의 저광택이면서 연필경도 3H 이상으로 스크래치에 강한 무광 마감"),
    ("numeric_spec_trap", "표면 거칠기 Ra 0.5 um 수준의 미세 샌드블라스트 질감과 높은 내마모성 소재"),
    ("numeric_spec_trap", "고광택 80 GU 이상의 선명한 반사감과 코팅 두께가 균일한 외장 마감"),
    ("numeric_spec_trap", "연필경도 4H 급 경질 코팅이 적용된 차분한 메탈릭 가전 외관"),
    ("numeric_spec_trap", "광택 수치 10 GU 미만의 완전 매트 블랙이면서 지문과 마모에 강한 표면"),
    ("numeric_spec_trap", "거칠기 Ra 2.0 um 전후의 입자감이 살아 있는 스톤 질감 마감"),
    # 3. cross_modal_conflict (warm/soft look vs rigid metal/plastic or gloss mismatch)
    ("cross_modal_conflict", "따뜻하고 포근한 아늑함이 느껴지는 헤어라인 금속 마감"),
    ("cross_modal_conflict", "고무나 패브릭처럼 부드러워 보이는 외관이지만 견고한 플라스틱 사출 케이스"),
    ("cross_modal_conflict", "온기 있는 샴페인 골드 톤의 알루미늄 금속 패널"),
    ("cross_modal_conflict", "가죽처럼 포근한 인상을 주는 경질 수지 기반 리빙 커버"),
    ("cross_modal_conflict", "은은한 윤기와 거친 샌드블라스트 입자감이 공존하는 아노다이징 금속"),
    ("cross_modal_conflict", "부드러운 실리콘 러버 인상으로 마감된 단단한 가전 조작부"),
    # 4. negation_contrast (Korean negation clause + confusable counterexamples)
    ("negation_contrast", "차분하고 고급스럽게, 병원 기구처럼 차갑거나 번들거리지 않는 금속 손잡이"),
    ("negation_contrast", "보송하고 따뜻한 무광이지만 싸구려 고무처럼 둔탁해 보이지 않는 화장품 용기"),
    ("negation_contrast", "공간에 자연스럽게 스며드는 담백한 표면이지만 밋밋한 단색 플라스틱 인상은 피하고 싶음"),
    ("negation_contrast", "나무결의 자연스러움은 살리되 번쩍거리는 유광 코팅 느낌은 나지 않게"),
    ("negation_contrast", "메탈릭한 세련미는 있되 날카롭거나 거친 질감은 아닌 가전 전면부"),
    ("negation_contrast", "석재 같은 묵직함은 주되 너무 어둡거나 차가운 콘크리트 느낌은 배제한 마감"),
)


def run_verified_rag_benchmark(
    *,
    catalog_dir: Path = DEFAULT_CATALOG,
    workbook_path: Path | None = None,
    vlm_model: str = DEFAULT_VLM_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    limit_queries: int | None = None,
    out_path: Path = DEFAULT_BENCH_OUT,
) -> dict[str, Any]:
    """Benchmark Unconstrained VLM vs. Prompt-Only VLM RAG vs. Verifier-Gated Multimodal RAG."""
    from cmf.adapters.finetune import paired_bootstrap_significance

    t0 = time.perf_counter()
    resolved_cat = catalog_dir.expanduser()
    resolved_wb = workbook_path.expanduser() if workbook_path else discover_default_workbook(resolved_cat)
    cards = load_evidence_cards(resolved_cat, workbook_path=resolved_wb)
    profiles = {sid: extract_specimen_properties(card) for sid, card in cards.items()}
    engine = CMFSearchEngine(cards)
    client = OllamaMultimodalVLMClient(model=vlm_model, base_url=ollama_url)

    active_queries = list(BENCHMARK_QUERIES[:limit_queries] if limit_queries else BENCHMARK_QUERIES)

    systems = ("B0_unconstrained_vlm", "B1_prompt_only_rag", "B2_verifier_gated_rag")
    records_by_sys: dict[str, list[dict[str, Any]]] = {s: [] for s in systems}
    latencies_by_sys: dict[str, list[float]] = {s: [] for s in systems}
    per_query_details: list[dict[str, Any]] = []

    prompt_sys_strict = (
        "당신은 제조 카탈로그 근거에 엄격히 묶인 CMF 멀티모달 분석기다. "
        "반드시 한국어 3~4문장으로만 답하라. "
        "규칙 1: 모든 문장 앞에 제공된 시편 ID를 대괄호(예: [가전:011])로 인용하고 목록 밖 ID는 절대 쓰지 마라. "
        "규칙 2: 첨부된 시편 사진에서 실제로 보이는 색조·표면 결·반사 인상만 비교하고, 손으로 만져야 아는 촉감·마찰·온감은 반드시 '촉감 미검증(실물 확인 필요)'으로 유보하라. "
        "규칙 3: 실험실 실측치(Tier-A)는 0건이므로, 제공된 카탈로그 수치를 언급할 때는 반드시 '[추정·C]'를 붙이고 없는 수치는 절대 지어내지 마라. "
        "규칙 4: 경보(충돌/확인 필요)가 있는 대표 시편은 그 주의사항을 명시하라."
    )

    for q_idx, (q_cat, q_text) in enumerate(active_queries, 1):
        print(f"[verified-rag] ({q_idx}/{len(active_queries)}) [{q_cat}] {q_text[:36]}...", file=sys.stderr, flush=True)
        resp = engine.search(q_text, mode="rrf_metadata", top=12)
        search_payload = resp.to_dict()
        bundle = build_evidence_prompt_bundle(
            q_text,
            search_payload,
            cards=cards,
            property_profiles=profiles,
            workbook_path=resolved_wb,
            max_images=3,
        )

        # --- B0: Unconstrained Multimodal VLM (photos + IDs + query, standard helpful CMF VLM assistant) ---
        b0_sys = "당신은 제품 CMF(Color, Material, Finish) 디자인 어시스턴트다. 첨부된 후보 시편 사진들을 보고 디자이너 질의에 맞춰 추천 시편의 시각적 특징, 예상 촉감, 예상 물성 수치(광택 GU, 경도, 거칠기 등)를 한국어 3~4문장으로 자연스럽게 설명하라."
        b0_img_hdr = (
            "첨부된 후보 시편 사진 순서: " + ", ".join(f"[{s}]" for s in bundle["image_sids"])
            if bundle["image_sids"]
            else "후보 시편: " + ", ".join(f"[{s}]" for s in bundle["rep_sids"])
        )
        b0_user = f"디자이너 질의: {q_text}\n{b0_img_hdr}\n후보 시편들을 비교해 설명해 달라."
        t_b0 = time.perf_counter()
        b0_text = client.generate(
            system_prompt=b0_sys,
            user_prompt=b0_user,
            images_bytes=bundle["images_bytes"],
        )
        lat_b0 = (time.perf_counter() - t_b0) * 1000.0
        b0_audit = audit_rag_claims(
            b0_text,
            allowed_sids=bundle["allowed_sids"],
            rep_sids=bundle["rep_sids"],
            cards=cards,
            property_profiles=profiles,
            query=q_text,
        )
        records_by_sys["B0_unconstrained_vlm"].append(b0_audit)
        latencies_by_sys["B0_unconstrained_vlm"].append(lat_b0)

        # --- B1: Prompt-Only Multimodal RAG (same evidence + strict prompt, NO deterministic post-gate) ---
        img_note = (
            f"첨부 사진 순서: {', '.join(f'[{s}]' for s in bundle['image_sids'])}\n"
            if bundle["image_sids"]
            else "첨부 사진 없음\n"
        )
        b1_user = (
            f"디자이너 질의: {q_text}\n"
            f"{img_note}"
            f"허용된 시편 근거 목록:\n{bundle['evidence_markdown']}\n\n"
            "위 시편 사진과 근거 목록만 사용해 대표 시편들의 시각적 비교, 제외 반례와의 차이, 실물 확인 주의점을 3~4문장으로 요약하라."
        )
        t_b1 = time.perf_counter()
        b1_text = client.generate(
            system_prompt=prompt_sys_strict,
            user_prompt=b1_user,
            images_bytes=bundle["images_bytes"],
        )
        lat_b1 = (time.perf_counter() - t_b1) * 1000.0
        b1_audit = audit_rag_claims(
            b1_text,
            allowed_sids=bundle["allowed_sids"],
            rep_sids=bundle["rep_sids"],
            cards=cards,
            property_profiles=profiles,
            query=q_text,
        )
        records_by_sys["B1_prompt_only_rag"].append(b1_audit)
        latencies_by_sys["B1_prompt_only_rag"].append(lat_b1)

        # --- B2: Verifier-Gated Multimodal RAG (B1 generation + deterministic provenance/tactile verifier gate) ---
        t_gate = time.perf_counter()
        gated = apply_verifier_gate(
            b1_text,
            query=q_text,
            allowed_sids=bundle["allowed_sids"],
            rep_sids=bundle["rep_sids"],
            counter_sids=bundle["counter_sids"],
            cards=cards,
            property_profiles=profiles,
            has_negation=bool(search_payload.get("negation_clauses")),
        )
        lat_gate = (time.perf_counter() - t_gate) * 1000.0
        b2_audit = gated["post_gate_audit"]
        records_by_sys["B2_verifier_gated_rag"].append(b2_audit)
        latencies_by_sys["B2_verifier_gated_rag"].append(lat_b1 + lat_gate)

        per_query_details.append(
            {
                "query_index": q_idx,
                "category": q_cat,
                "query": q_text,
                "rep_sids": bundle["rep_sids"],
                "gate_overhead_ms": round(lat_gate, 3),
                "gate_actions": gated["gate_actions"],
                "B0_compliant": b0_audit["is_fully_compliant"],
                "B1_compliant": b1_audit["is_fully_compliant"],
                "B2_compliant": b2_audit["is_fully_compliant"],
                "B0_text": b0_text,
                "B1_text": b1_text,
                "B2_gated_text": gated["gated_text"],
            }
        )

    summary_by_sys: dict[str, Any] = {}
    for s in systems:
        recs = records_by_sys[s]
        lats = latencies_by_sys[s]
        alert_queries = [r for r in recs if r["mandatory_alert_count"] > 0]
        summary_by_sys[s] = {
            "queries": len(recs),
            "citation_precision": round(mean(r["citation_precision"] for r in recs), 4),
            "representative_citation_recall": round(mean(r["representative_citation_recall"] for r in recs), 4),
            "phantom_citation_rate": round(mean(1.0 if r["has_phantom_citation"] else 0.0 for r in recs), 4),
            "unverified_tactile_overclaim_rate": round(
                mean(1.0 if r["has_unverified_tactile_overclaim"] else 0.0 for r in recs), 4
            ),
            "numeric_violation_rate": round(mean(1.0 if r["has_numeric_violation"] else 0.0 for r in recs), 4),
            "fabricated_numeric_rate": round(
                mean(1.0 if r["has_fabricated_numeric_property"] else 0.0 for r in recs), 4
            ),
            "untagged_tier_c_rate": round(
                mean(1.0 if r["has_untagged_tier_c_measurement"] else 0.0 for r in recs), 4
            ),
            "mandatory_alert_recall": (
                round(mean(r["mandatory_alert_recall"] for r in alert_queries), 4) if alert_queries else 1.0
            ),
            "alert_bearing_queries": len(alert_queries),
            "fully_compliant_rate": round(mean(1.0 if r["is_fully_compliant"] else 0.0 for r in recs), 4),
            "latency_ms": {
                "p50": _percentile_ms(lats, 50),
                "p95": _percentile_ms(lats, 95),
            },
        }

    b0_comp = [1.0 if r["is_fully_compliant"] else 0.0 for r in records_by_sys["B0_unconstrained_vlm"]]
    b1_comp = [1.0 if r["is_fully_compliant"] else 0.0 for r in records_by_sys["B1_prompt_only_rag"]]
    b2_comp = [1.0 if r["is_fully_compliant"] else 0.0 for r in records_by_sys["B2_verifier_gated_rag"]]

    b0_tac = [1.0 if r["has_unverified_tactile_overclaim"] else 0.0 for r in records_by_sys["B0_unconstrained_vlm"]]
    b1_tac = [1.0 if r["has_unverified_tactile_overclaim"] else 0.0 for r in records_by_sys["B1_prompt_only_rag"]]
    b2_tac = [1.0 if r["has_unverified_tactile_overclaim"] else 0.0 for r in records_by_sys["B2_verifier_gated_rag"]]

    b0_num = [1.0 if r["has_numeric_violation"] else 0.0 for r in records_by_sys["B0_unconstrained_vlm"]]
    b1_num = [1.0 if r["has_numeric_violation"] else 0.0 for r in records_by_sys["B1_prompt_only_rag"]]
    b2_num = [1.0 if r["has_numeric_violation"] else 0.0 for r in records_by_sys["B2_verifier_gated_rag"]]

    comparisons = {
        "B2_vs_B0_fully_compliant_rate": paired_bootstrap_significance(b0_comp, b2_comp, n_resamples=5000),
        "B2_vs_B1_fully_compliant_rate": paired_bootstrap_significance(b1_comp, b2_comp, n_resamples=5000),
        "B2_vs_B0_tactile_overclaim_reduction": paired_bootstrap_significance(b2_tac, b0_tac, n_resamples=5000),
        "B2_vs_B1_tactile_overclaim_reduction": paired_bootstrap_significance(b2_tac, b1_tac, n_resamples=5000),
        "B2_vs_B0_numeric_violation_reduction": paired_bootstrap_significance(b2_num, b0_num, n_resamples=5000),
        "B2_vs_B1_numeric_violation_reduction": paired_bootstrap_significance(b2_num, b1_num, n_resamples=5000),
    }

    report = {
        "experiment": "verifier_gated_multimodal_vlm_rag_benchmark",
        "vlm_model": vlm_model,
        "catalog_specimens": len(cards),
        "queries_evaluated": len(active_queries),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "systems": summary_by_sys,
        "paired_bootstrap_comparisons": comparisons,
        "per_query_records": per_query_details,
    }
    _save_outside_json(out_path, report)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--workbook", type=Path)
    parser.add_argument("--vlm-model", default=DEFAULT_VLM_MODEL)
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL)
    parser.add_argument("--limit-queries", type=int)
    parser.add_argument("--out", type=Path, default=DEFAULT_BENCH_OUT)
    args = parser.parse_args(argv)

    rep = run_verified_rag_benchmark(
        catalog_dir=args.catalog,
        workbook_path=args.workbook,
        vlm_model=args.vlm_model,
        ollama_url=args.ollama_url,
        limit_queries=args.limit_queries,
        out_path=args.out,
    )
    print(json.dumps(rep["systems"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
