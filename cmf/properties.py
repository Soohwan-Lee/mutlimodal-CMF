"""Provenance-graded CMF physical property extraction, compatibility scoring, and cross-modal conflict audit (stdlib-only)."""

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
from typing import Any

from cmf.evidence import EvidenceCard, discover_default_workbook, load_evidence_cards
from cmf.retrieval import parse_negated_clauses


DEFAULT_CATALOG = Path.home() / "Desktop" / "CMF-private" / "raw" / "2025"

PROVENANCE_TIERS: dict[str, dict[str, str]] = {
    "A_LAB_MEASURED": {"code": "A", "label_ko": "실측 시험값", "label_en": "Lab Measured"},
    "B_MANUFACTURER_SPEC": {"code": "B", "label_ko": "제조사 공식 사양", "label_en": "Manufacturer Spec"},
    "C_CATALOG_NARRATIVE": {"code": "C", "label_ko": "카탈로그 서술 수치", "label_en": "Catalog Narrative"},
    "D_PERCEIVED_AFFECTIVE": {"code": "D", "label_ko": "지각·감성 표현", "label_en": "Perceived Affective"},
    "E_MODEL_INFERRED": {"code": "E", "label_ko": "AI 추론 속성", "label_en": "Model Inferred"},
}

_SENTENCE_SPLIT_RE = re.compile(r"(?<!\d)[.?!\n]+|(?<=\D)\.(?=\s|$)")
_HEDGE_RE = re.compile(r"(추정|일반적|경향|수준|정도|보통|내외|예상|편|약\s*\d|범위|느낌|경우)")
_LAB_CERT_RE = re.compile(r"(시험\s*성적서|실측\s*결과|계측값)")
_NUM_RANGE_RE = r"(\d+(?:\.\d+)?)(?:\s*[~–-]\s*(\d+(?:\.\d+)?))?"

_GLOSS_RE_LIST = (
    re.compile(rf"(?:광택도|60°\s*광택|광택\s*수치)[^.\n;]{{0,18}}?{_NUM_RANGE_RE}\s*(?:GU)?", re.I),
    re.compile(rf"{_NUM_RANGE_RE}\s*GU\b", re.I),
)
_ROUGH_RE = re.compile(rf"\bRa\s*(?:약\s*)?{_NUM_RANGE_RE}\s*(㎛|μm|um|nm)?", re.I)
_PENCIL_RE = re.compile(r"(?:연필\s*경도|표면\s*경도|경도)[^.\n;]{0,20}?\b([1-9]H|HB|[1-9]B|F|H|Rockwell\s*C\s*\d+(?:\s*[~–-]\s*\d+)?)", re.I)
_PENCIL_ALT_RE = re.compile(r"\b([1-9]H|HB)\s*(?:수준|정도|이상|내외|경도)")
_TENSILE_RE = re.compile(rf"(?:인장\s*강도|굽힘\s*강도|인장)[^.\n;]{{0,18}}?{_NUM_RANGE_RE}\s*(MPa|GPa)", re.I)
_THERMAL_RE = re.compile(rf"(?:열전도율|열전도성|열전도)[^.\n;]{{0,18}}?{_NUM_RANGE_RE}\s*(W/m[^\s,;)]*)?", re.I)
_THICK_RE = re.compile(rf"(?:두께|도막|코팅층|필름)[^.\n;]{{0,24}}?{_NUM_RANGE_RE}\s*(㎛|μm|um|mm)", re.I)
_FRICTION_RE = re.compile(rf"마찰\s*계수(?:는|가)?[^.\n;]{{0,12}}?(?:약\s*)?{_NUM_RANGE_RE}", re.I)
_WEAR_RE = re.compile(r"(내마모|내스크래치|스크래치\s*(?:저항|방지|강화|내성|적)|마모\s*지수)", re.I)

_PENCIL_ORDER: dict[str, int] = {
    "6B": -5, "5B": -4, "4B": -3, "3B": -2, "2B": -1, "B": 0,
    "HB": 1, "F": 2, "H": 3, "2H": 4, "3H": 5, "4H": 6, "5H": 7, "6H": 8, "7H": 9, "8H": 10, "9H": 11,
}

_MATERIAL_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("금속(Metals)", ("금속", "메탈", "알루미늄", "스틸", "스테인리스", "티타늄", "구리", "황동", "metal", "metallic", "aluminum", "steel")),
    ("플라스틱(Plastics)", ("플라스틱", "수지", "폴리", "아크릴", "우레탄", "엘라스토머", "abs", "pc", "pp", "pmma", "tpu", "pvc", "plastic")),
    ("친환경", ("친환경", "바이오", "리사이클", "생분해", "재활용", "eco", "bio", "recycle")),
    ("천연재료(Naturals)", ("우드", "목재", "원목", "나무", "나뭇결", "가죽", "코르크", "스톤", "석재", "대리석", "wood", "leather", "stone")),
    ("섬유(Fabric)", ("패브릭", "직물", "패턴직", "원단", "면직물", "면소재", "코튼", "양모", "울소재", "니트", "fabric", "textile")),
    ("유리/세라믹(Glass/Ceramics)", ("유리", "세라믹", "도자기", "글라스", "glass", "ceramic")),
)

_SIMILE_SUFFIX_RE = re.compile(
    r"^\s*(?:판?\s*같|처럼|과\s*같이|와\s*같이|같은|같지|듯한?|느낌|감성|인상|분위기|무드|스타일|패턴|풍|질감|재질감|텍스처|모양|문양|브러[쉬시]|기법|효과|구현|색감|톤|(?:의\s*)?결|(?:[을를]\s*)?(?:만지듯|연상|모사|흉내|대체))"
)
_SUBSTRATE_MARKER_RE = re.compile(r"(?:소재|재질|기재|원재료|원단|사출|합금|강판|수지|필름|바탕\s*소재)")
_CLAUSE_SPLIT_RE = re.compile(r"[.!?\n,;]+")


def _kw_matches_clause(
    kw: str,
    clause: str,
    *,
    allow_simile: bool,
    require_substrate_marker: bool = False,
) -> bool:
    k_low = kw.casefold()
    if k_low.isascii() and len(k_low) <= 5:
        pattern = re.compile(rf"(?<![a-z0-9]){re.escape(k_low)}(?![a-z0-9])")
    else:
        pattern = re.compile(re.escape(k_low))
    has_sub = bool(_SUBSTRATE_MARKER_RE.search(clause)) if require_substrate_marker else True
    for match in pattern.finditer(clause):
        if allow_simile:
            return True
        tail = clause[match.end() : match.end() + 24]
        if _SIMILE_SUFFIX_RE.match(tail):
            continue
        if require_substrate_marker and not has_sub:
            continue
        return True
    return False

_PROCESS_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("사출", ("사출", "인서트사출", "이중사출", "몰딩", "injection", "molding")),
    ("아노다이징", ("아노다이징", "양극산화", "anodizing")),
    ("코팅", ("코팅", "하드코팅", "uv코팅", "우레탄코팅", "소프트필", "coating")),
    ("도금", ("도금", "증착", "pvd", "스퍼터링", "plating")),
    ("에칭/샌딩", ("에칭", "포토에칭", "샌딩", "샌드블라스트", "블라스트", "etching", "sanding")),
    ("헤어라인/브러싱", ("헤어라인", "브러싱", "hairline", "brushing")),
    ("인쇄/전사", ("인쇄", "실크스크린", "전사", "printing")),
)


@dataclass(frozen=True)
class PropertyMeasurement:
    name: str
    value_min: float | None
    value_max: float | None
    unit: str
    band: str
    tier: str
    source_field: str
    snippet: str
    raw_label: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value_min": self.value_min,
            "value_max": self.value_max,
            "unit": self.unit,
            "band": self.band,
            "tier": self.tier,
            "tier_label_ko": PROVENANCE_TIERS.get(self.tier, {}).get("label_ko", self.tier),
            "source_field": self.source_field,
            "snippet": self.snippet,
            "raw_label": self.raw_label,
        }


@dataclass(frozen=True)
class SpecimenPropertyProfile:
    specimen_id: str
    input_verified: bool
    material_structure: str
    material_family: str
    material_sub: str
    process_family: str
    surface_treatment: str
    molding: str
    machining: str
    appearance: str
    color_type: str
    sustainable_flag: str
    measurements: Mapping[str, PropertyMeasurement] = field(default_factory=dict)
    highest_provenance_tier: str = "D_PERCEIVED_AFFECTIVE"
    process_tags: tuple[str, ...] = ()

    def bands(self) -> dict[str, str]:
        return {k: m.band for k, m in self.measurements.items() if m.band}

    def to_dict(self) -> dict[str, Any]:
        return {
            "specimen_id": self.specimen_id,
            "input_verified": self.input_verified,
            "material_structure": self.material_structure,
            "material_family": self.material_family,
            "material_sub": self.material_sub,
            "process_family": self.process_family,
            "surface_treatment": self.surface_treatment,
            "molding": self.molding,
            "machining": self.machining,
            "appearance": self.appearance,
            "color_type": self.color_type,
            "sustainable_flag": self.sustainable_flag,
            "process_tags": list(self.process_tags),
            "highest_provenance_tier": self.highest_provenance_tier,
            "measurements": {k: v.to_dict() for k, v in self.measurements.items()},
        }


def _clean_val(raw: object) -> str:
    txt = str(raw or "").strip()
    return "" if txt in ("", "-", "N/A", "none", "None") else txt


def _extract_family(raw: str) -> str:
    cleaned = _clean_val(raw)
    return cleaned.split(">", 1)[0].strip() if cleaned else ""


def _split_sentences_preserve_decimals(text: str) -> list[str]:
    return [seg.strip() for seg in _SENTENCE_SPLIT_RE.split(text) if seg.strip()]


def _infer_narrative_tier(sentence: str) -> str:
    # Enforce conservative Tier C grading for catalog prose unless an explicit lab report
    # citation exists without hedge phrases.
    if _LAB_CERT_RE.search(sentence) and not _HEDGE_RE.search(sentence):
        return "A_LAB_MEASURED"
    return "C_CATALOG_NARRATIVE"


def _parse_range_floats(lo_str: str, hi_str: str | None) -> tuple[float, float]:
    lo = float(lo_str)
    hi = float(hi_str) if hi_str else lo
    return (min(lo, hi), max(lo, hi))


def extract_specimen_properties(card: EvidenceCard) -> SpecimenPropertyProfile:
    """Extract verified INPUT taxonomy and provenance-graded Tier-C narrative physical properties."""
    verified = card.input_join_status == "verified_code_match"
    inp = card.input_facets if verified else {}

    mat_struct = _clean_val(inp.get("소재유형", ""))
    mat_sub = _clean_val(inp.get("소재1", ""))
    mat_family = _extract_family(mat_sub)
    proc_full = _clean_val(inp.get("기술공정1", ""))
    proc_family = _extract_family(proc_full)
    surf = _clean_val(inp.get("표면처리", ""))
    mold = _clean_val(inp.get("성형", ""))
    mach = _clean_val(inp.get("가공", ""))
    appear = _clean_val(inp.get("외관느낌", ""))
    color_t = _clean_val(inp.get("색상유형", ""))
    sustain = _clean_val(inp.get("지속가능특징", ""))

    proc_haystack = " ".join(p for p in (proc_full, surf, mold, mach, card.name, *card.catalog_facets.values()) if p).casefold()
    proc_tags = tuple(
        tag for tag, kws in _PROCESS_KEYWORDS if any(kw.casefold() in proc_haystack for kw in kws)
    )

    measurements: dict[str, PropertyMeasurement] = {}
    for src_field, raw_text in card.catalog_facets.items():
        if not raw_text or not raw_text.strip():
            continue
        for sent in _split_sentences_preserve_decimals(raw_text):
            tier = _infer_narrative_tier(sent)
            snippet = sent[:140]

            if "gloss_gu" not in measurements:
                for pat in _GLOSS_RE_LIST:
                    m = pat.search(sent)
                    if m:
                        lo, hi = _parse_range_floats(m.group(1), m.group(2))
                        if 0.0 <= lo <= 200.0:
                            band = "glossy" if lo >= 60.0 else ("semi_gloss" if lo >= 20.0 else "matte")
                            measurements["gloss_gu"] = PropertyMeasurement(
                                "gloss_gu", lo, hi, "GU", band, tier, src_field, snippet
                            )
                            break

            if "roughness_ra_um" not in measurements:
                m = _ROUGH_RE.search(sent)
                if m:
                    lo, hi = _parse_range_floats(m.group(1), m.group(2))
                    unit_raw = (m.group(3) or "μm").strip()
                    if unit_raw.lower() == "nm":
                        lo, hi = lo / 1000.0, hi / 1000.0
                        unit_raw = "μm"
                    band = "smooth" if hi < 0.5 else ("fine_matte" if lo <= 2.0 else "textured")
                    measurements["roughness_ra_um"] = PropertyMeasurement(
                        "roughness_ra_um", round(lo, 4), round(hi, 4), unit_raw, band, tier, src_field, snippet
                    )

            if "pencil_hardness" not in measurements:
                m = _PENCIL_RE.search(sent) or _PENCIL_ALT_RE.search(sent)
                if m:
                    tok = m.group(1).strip()
                    tok_upper = tok.upper()
                    if "ROCKWELL" in tok_upper:
                        band = "hard"
                        ord_val = 12.0
                    else:
                        ord_val = float(_PENCIL_ORDER.get(tok_upper, 3))
                        band = "soft" if ord_val <= 2.0 else ("medium" if ord_val <= 4.0 else "hard")
                    measurements["pencil_hardness"] = PropertyMeasurement(
                        "pencil_hardness", ord_val, ord_val, "pencil", band, tier, src_field, snippet, raw_label=tok
                    )

            if "tensile_mpa" not in measurements:
                m = _TENSILE_RE.search(sent)
                if m:
                    lo, hi = _parse_range_floats(m.group(1), m.group(2))
                    unit = m.group(3)
                    if unit.upper() == "GPA":
                        lo, hi = lo * 1000.0, hi * 1000.0
                    band = "low" if hi < 30.0 else ("medium" if lo <= 100.0 else "high")
                    measurements["tensile_mpa"] = PropertyMeasurement(
                        "tensile_mpa", lo, hi, "MPa", band, tier, src_field, snippet
                    )

            if "thermal_w_mk" not in measurements:
                m = _THERMAL_RE.search(sent)
                if m:
                    lo, hi = _parse_range_floats(m.group(1), m.group(2))
                    band = "insulative" if hi < 10.0 else ("moderate" if lo < 80.0 else "conductive")
                    measurements["thermal_w_mk"] = PropertyMeasurement(
                        "thermal_w_mk", lo, hi, "W/m·K", band, tier, src_field, snippet
                    )

            if "thickness_um" not in measurements:
                m = _THICK_RE.search(sent)
                if m:
                    lo, hi = _parse_range_floats(m.group(1), m.group(2))
                    unit = m.group(3)
                    if unit.lower() == "mm":
                        lo, hi = lo * 1000.0, hi * 1000.0
                    band = "thin_film" if hi < 50.0 else ("coating" if lo <= 500.0 else "thick_layer")
                    measurements["thickness_um"] = PropertyMeasurement(
                        "thickness_um", lo, hi, "μm", band, tier, src_field, snippet
                    )

            if "friction_coeff" not in measurements:
                m = _FRICTION_RE.search(sent)
                if m:
                    lo, hi = _parse_range_floats(m.group(1), m.group(2))
                    if 0.0 <= lo <= 3.0:
                        band = "low_slip" if hi < 0.25 else ("moderate" if lo <= 0.6 else "high_grip")
                        measurements["friction_coeff"] = PropertyMeasurement(
                            "friction_coeff", lo, hi, "μ", band, tier, src_field, snippet
                        )

            if "wear_resistance" not in measurements and _WEAR_RE.search(sent):
                measurements["wear_resistance"] = PropertyMeasurement(
                    "wear_resistance", None, None, "qualitative", "wear_resistant", tier, src_field, snippet
                )

    tiers_present = {m.tier for m in measurements.values()}
    if "A_LAB_MEASURED" in tiers_present:
        highest = "A_LAB_MEASURED"
    elif measurements or verified:
        highest = "C_CATALOG_NARRATIVE"
    else:
        highest = "D_PERCEIVED_AFFECTIVE"

    return SpecimenPropertyProfile(
        specimen_id=card.specimen_id,
        input_verified=verified,
        material_structure=mat_struct,
        material_family=mat_family,
        material_sub=mat_sub,
        process_family=proc_family,
        surface_treatment=surf,
        molding=mold,
        machining=mach,
        appearance=appear,
        color_type=color_t,
        sustainable_flag=sustain,
        measurements=measurements,
        highest_provenance_tier=highest,
        process_tags=proc_tags,
    )


def parse_property_query(
    text: str,
    explicit_filters: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Parse physical constraints from Korean CMF queries (respecting negations) and explicit UI filters."""
    neg = parse_negated_clauses(text)
    pos_txt = (neg.positive_query or text).casefold()
    neg_txt = " ".join((*neg.clauses, *neg.avoid_terms)).casefold()

    pos_clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(pos_txt) if c.strip()]
    neg_clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(neg_txt) if c.strip()]
    is_long_prose = len(text.strip()) > 120

    desired_materials: list[str] = []
    avoid_materials: list[str] = []
    for fam, kws in _MATERIAL_KEYWORDS:
        if any(
            _kw_matches_clause(kw, cl, allow_simile=False, require_substrate_marker=is_long_prose)
            for cl in pos_clauses
            for kw in kws
        ):
            desired_materials.append(fam)
        if any(_kw_matches_clause(kw, cl, allow_simile=True) for cl in neg_clauses for kw in kws):
            avoid_materials.append(fam)

    # Multi-rater catalog essays referencing 2+ different materials reflect visual analogies, not a hard substrate AND.
    if is_long_prose and len(desired_materials) >= 2:
        desired_materials = []

    gloss_level = ""
    avoid_gloss = ""
    has_matte_cue = any(k in pos_txt for k in ("무광", "저광", "매트", "matte"))
    has_semi_cue = any(k in pos_txt for k in ("반광", "세미매트", "은은한 광", "은은한 광택"))
    has_glossy_cue = any(k in pos_txt for k in ("유광", "고광택", "하이그로시", "glossy"))
    if has_matte_cue and not has_glossy_cue:
        gloss_level = "matte"
    elif has_glossy_cue and not has_matte_cue:
        gloss_level = "glossy"
    elif has_semi_cue and not (has_matte_cue and has_glossy_cue):
        gloss_level = "semi_gloss"

    if any(k in neg_txt for k in ("번들거", "고광택", "유광", "glossy")):
        avoid_gloss = "glossy"
    elif any(k in neg_txt for k in ("무광", "매트")):
        avoid_gloss = "matte"

    roughness_level = ""
    has_smooth_cue = any(k in pos_txt for k in ("매끄", "매끈", "평활"))
    has_rough_cue = any(k in pos_txt for k in ("거칠", "거친", "까슬", "우둘투둘", "거친 입자"))
    if has_smooth_cue and not has_rough_cue:
        roughness_level = "smooth"
    elif has_rough_cue and not has_smooth_cue:
        roughness_level = "textured"

    hardness_level = ""
    if any(k in pos_txt for k in ("단단", "고경도", "스크래치", "내마모", "긁히지")):
        hardness_level = "hard"

    thermal_feel = ""
    avoid_thermal = ""
    if any(k in pos_txt for k in ("따뜻", "온기", "포근")):
        thermal_feel = "warm"
    if any(k in neg_txt for k in ("차갑", "차가운", "서늘", "병원", "냉감")):
        avoid_thermal = "cold_metal"

    process_tags = [
        tag
        for tag, kws in _PROCESS_KEYWORDS
        if any(_kw_matches_clause(kw, cl, allow_simile=True) for cl in pos_clauses for kw in kws)
    ]

    if explicit_filters:
        mf = str(explicit_filters.get("material_family", "") or "").strip()
        if mf:
            desired_materials = [mf]
        amf = str(explicit_filters.get("avoid_material_family", "") or "").strip()
        if amf and amf not in avoid_materials:
            avoid_materials.append(amf)
        gl = str(explicit_filters.get("gloss_level", "") or "").strip()
        if gl:
            gloss_level = gl
        rl = str(explicit_filters.get("roughness_level", "") or "").strip()
        if rl:
            roughness_level = rl
        hl = str(explicit_filters.get("hardness_level", "") or "").strip()
        if hl:
            hardness_level = hl
        for tag in explicit_filters.get("process_tags", ()):
            clean_t = str(tag).strip()
            if clean_t and clean_t not in process_tags:
                process_tags.append(clean_t)

    has_constraints = any(
        (desired_materials, avoid_materials, gloss_level, avoid_gloss, roughness_level, hardness_level, thermal_feel, avoid_thermal, process_tags)
    )
    return {
        "has_constraints": has_constraints,
        "desired_materials": desired_materials,
        "avoid_materials": avoid_materials,
        "gloss_level": gloss_level,
        "avoid_gloss": avoid_gloss,
        "roughness_level": roughness_level,
        "hardness_level": hardness_level,
        "thermal_feel": thermal_feel,
        "avoid_thermal": avoid_thermal,
        "process_tags": process_tags,
    }


def _specimen_gloss_band(profile: SpecimenPropertyProfile) -> tuple[str, str]:
    if "gloss_gu" in profile.measurements:
        m = profile.measurements["gloss_gu"]
        return m.band, m.tier
    app = profile.appearance.casefold()
    if any(k in app for k in ("glossy", "metallic")):
        return "glossy", "C_CATALOG_NARRATIVE"
    if any(k in app for k in ("rubber", "rough", "fabric", "stone", "wood", "leather")):
        return "matte", "C_CATALOG_NARRATIVE"
    return "", ""


def score_property_compatibility(
    query_spec: Mapping[str, Any],
    profile: SpecimenPropertyProfile,
) -> dict[str, Any]:
    """Score physical compatibility [0..1] between query constraints and a specimen profile."""
    if not query_spec.get("has_constraints"):
        return {
            "score": 0.5,
            "status": "unconstrained",
            "matched": [],
            "violated": [],
            "unverified": [],
            "provenance_tiers": [profile.highest_provenance_tier],
        }

    matched: list[str] = []
    violated: list[str] = []
    unverified: list[str] = []
    tiers_used: set[str] = {profile.highest_provenance_tier}

    desired_mats = list(query_spec.get("desired_materials") or ())
    if desired_mats:
        if not profile.material_family:
            unverified.append("소재 계열 미검증")
        elif any(dm == profile.material_family or dm in profile.material_sub for dm in desired_mats):
            matched.append(f"소재 일치({profile.material_family})")
        else:
            violated.append(f"소재 불일치({profile.material_family} ≠ {'/'.join(desired_mats)})")

    avoid_mats = list(query_spec.get("avoid_materials") or ())
    if avoid_mats and profile.material_family:
        if any(am == profile.material_family or am in profile.material_sub for am in avoid_mats):
            violated.append(f"회피 소재 해당({profile.material_family})")

    gloss_req = str(query_spec.get("gloss_level") or "")
    gloss_band, gloss_tier = _specimen_gloss_band(profile)
    if gloss_req:
        if not gloss_band:
            unverified.append("광택 수준 미검증")
        elif gloss_band == gloss_req or (gloss_req == "semi_gloss" and gloss_band == "matte"):
            matched.append(f"광택 적합({gloss_band})")
            tiers_used.add(gloss_tier)
        else:
            violated.append(f"광택 상충({gloss_band} ≠ {gloss_req})")
            tiers_used.add(gloss_tier)

    avoid_gloss = str(query_spec.get("avoid_gloss") or "")
    if avoid_gloss and gloss_band and gloss_band == avoid_gloss:
        violated.append(f"회피 광택 해당({gloss_band})")
        tiers_used.add(gloss_tier)

    rough_req = str(query_spec.get("roughness_level") or "")
    if rough_req:
        rm = profile.measurements.get("roughness_ra_um")
        if rm is not None:
            if rm.band == rough_req or (rough_req == "textured" and rm.band == "fine_matte"):
                matched.append(f"조도 적합(Ra {rm.band}, {rm.tier})")
            else:
                violated.append(f"조도 상충(Ra {rm.band} ≠ {rough_req})")
            tiers_used.add(rm.tier)
        elif profile.appearance:
            app = profile.appearance.casefold()
            inferred = "textured" if any(k in app for k in ("rough", "fabric", "stone", "rubber")) else "smooth"
            if inferred == rough_req:
                matched.append(f"외관 조도 일치({profile.appearance})")
            else:
                unverified.append("Ra 수치 미확인")
        else:
            unverified.append("조도 미검증")

    hard_req = str(query_spec.get("hardness_level") or "")
    if hard_req:
        hm = profile.measurements.get("pencil_hardness")
        wm = profile.measurements.get("wear_resistance")
        if hm is not None and hm.band in ("medium", "hard"):
            matched.append(f"경도 서술({hm.raw_label or hm.band}, {hm.tier})")
            tiers_used.add(hm.tier)
        elif wm is not None:
            matched.append(f"내스크래치 서술({wm.tier})")
            tiers_used.add(wm.tier)
        elif profile.material_family == "금속(Metals)":
            matched.append("금속 기재 강성")
        else:
            unverified.append("경도·내스크래치 실측 없음")

    avoid_therm = str(query_spec.get("avoid_thermal") or "")
    if avoid_therm == "cold_metal" and profile.material_family == "금속(Metals)":
        violated.append("금속 열전도 냉감 위험")
    elif query_spec.get("thermal_feel") == "warm" and profile.material_family in ("천연재료(Naturals)", "섬유(Fabric)", "친환경"):
        matched.append(f"온감 소재 계열({profile.material_family})")

    for tag in query_spec.get("process_tags") or ():
        if tag in profile.process_tags:
            matched.append(f"공정 일치({tag})")
        else:
            unverified.append(f"공정 미확인({tag})")

    total_checked = len(matched) + len(violated) + len(unverified)
    if total_checked == 0:
        score = 0.5
        status = "unconstrained"
    else:
        raw_score = (len(matched) + 0.35 * len(unverified) - 1.15 * len(violated)) / float(total_checked)
        score = max(0.0, min(1.0, round((raw_score + 1.0) / 2.0 if violated else raw_score, 4)))
        if violated:
            status = "violated"
            score = min(score, 0.25)
        elif matched and not unverified:
            status = "satisfied"
        elif matched:
            status = "partial"
        else:
            status = "unverified"

    return {
        "score": score,
        "status": status,
        "matched": matched,
        "violated": violated,
        "unverified": unverified,
        "provenance_tiers": sorted(tiers_used),
    }


# Only directly comparable constructs (gloss words vs gloss value) count as a "conflict";
# cross-construct pairs (warmth vs metal, soft look vs rigid substrate) are "check" prompts.
CONFLICT_KIND_LABELS: dict[str, str] = {"conflict": "충돌", "check": "확인 필요", "note": "참고"}


def detect_cross_modal_conflicts(
    card: EvidenceCard,
    profile: SpecimenPropertyProfile,
) -> list[dict[str, str]]:
    """Flag cross-modal (visual/affective vs substrate/numeric) CMF conflicts for human review."""
    conflicts: list[dict[str, str]] = []
    aff = card.affective_text.casefold()
    app = profile.appearance.casefold()

    if any(k in aff for k in ("따뜻", "포근", "온기", "아늑")) and profile.material_family == "금속(Metals)":
        conflicts.append(
            {
                "code": "warm_affective_vs_metal_substrate",
                "severity": "caution",
                "kind": "check",
                "title": "온감 감성 vs 금속 기재",
                "detail": "감성 서술은 따뜻함을 언급하나 기재는 금속(Metals)임 — 실제 접촉 시 냉감 확인 필요.",
            }
        )

    gloss_m = profile.measurements.get("gloss_gu")
    if gloss_m is not None:
        if any(k in aff or k in app for k in ("무광", "매트", "matte", "rubber", "rough")) and (gloss_m.value_min or 0.0) >= 60.0:
            conflicts.append(
                {
                    "code": "matte_label_vs_high_gloss_narrative",
                    "severity": "caution",
                    "kind": "conflict",
                    "title": "무광 인상 vs 고광택 서술",
                    "detail": f"외관/감성은 저광 인상이지만 서술 광택도는 {gloss_m.value_min:g} GU 이상임 ({gloss_m.tier}).",
                }
            )
        elif ("glossy" in app or "고광택" in aff) and (gloss_m.value_max or 999.0) <= 20.0:
            conflicts.append(
                {
                    "code": "glossy_label_vs_low_gloss_narrative",
                    "severity": "caution",
                    "kind": "conflict",
                    "title": "유광 인상 vs 저광택 서술",
                    "detail": f"외관은 Glossy지만 서술 광택 수치는 {gloss_m.value_max:g} GU 이하로 낮음.",
                }
            )

    if any(k in app for k in ("rubber-like", "fabric-like", "leather-like", "soft")) and profile.material_family in (
        "플라스틱(Plastics)",
        "금속(Metals)",
    ):
        conflicts.append(
            {
                "code": "soft_visual_vs_rigid_substrate",
                "severity": "info",
                "kind": "check",
                "title": f"시각({profile.appearance}) vs 실제 기재({profile.material_family})",
                "detail": "사진·외관은 연질/패브릭/고무처럼 보이나 실제 기재는 경질 수지 또는 금속 계열임 — 실물 촉감 대조 권장.",
            }
        )

    if profile.input_verified:
        prose = classify_gloss_prose(card.affective_text)
        reg = classify_gloss_registry(profile.appearance)
        if (prose, reg) in (("gloss_only", "matte_like"), ("matte_only", "glossy")):
            conflicts.append(
                {
                    "code": "gloss_prose_vs_registry_appearance",
                    "severity": "info",
                    "kind": "check",
                    "title": "광택 서술 vs 등록 외관",
                    "detail": f"감성 서술은 {'유광' if prose == 'gloss_only' else '무광'} 표현이지만 등록 외관느낌은 '{profile.appearance}'임 — 등록 태그는 광택과 질감을 섞어 기록하므로 실물 확인 권장.",
                }
            )

    if any(k in profile.measurements for k in ("gloss_gu", "roughness_ra_um", "pencil_hardness", "friction_coeff")) and profile.highest_provenance_tier != "A_LAB_MEASURED":
        conflicts.append(
            {
                "code": "narrative_c_no_lab_tier_a",
                "severity": "info",
                "kind": "note",
                "title": "Tier C 서술 수치 (계측 시험성적서 미첨부)",
                "detail": "포함된 광택·조도·경도 수치는 카탈로그 서술/추정(Tier C)이며 공인 계측 실측값(Tier A)이 아님.",
            }
        )

    for c in conflicts:
        c["label_ko"] = CONFLICT_KIND_LABELS[c["kind"]]
    return conflicts


def compute_property_similarity(
    left: SpecimenPropertyProfile,
    right: SpecimenPropertyProfile,
) -> float:
    """Compute structured CMF property compatibility similarity in [0.0, 1.0]."""
    weights: list[tuple[float, float]] = []

    if left.material_family and right.material_family:
        weights.append((0.30, 1.0 if left.material_family == right.material_family else 0.0))
    if left.material_sub and right.material_sub:
        weights.append((0.15, 1.0 if left.material_sub == right.material_sub else (0.5 if left.material_family == right.material_family else 0.0)))
    if left.appearance and right.appearance:
        weights.append((0.25, 1.0 if left.appearance.casefold() == right.appearance.casefold() else 0.0))
    if left.color_type and right.color_type:
        weights.append((0.08, 1.0 if left.color_type.casefold() == right.color_type.casefold() else 0.0))
    if left.process_family and right.process_family:
        weights.append((0.12, 1.0 if left.process_family == right.process_family else 0.0))
    elif left.process_tags and right.process_tags:
        lset, rset = set(left.process_tags), set(right.process_tags)
        jacc = len(lset & rset) / max(1, len(lset | rset))
        weights.append((0.12, jacc))

    l_gloss, _ = _specimen_gloss_band(left)
    r_gloss, _ = _specimen_gloss_band(right)
    if l_gloss and r_gloss:
        weights.append((0.10, 1.0 if l_gloss == r_gloss else 0.0))

    if not weights:
        return 0.0
    total_w = sum(w for w, _ in weights)
    return round(sum(w * v for w, v in weights) / total_w, 4)


def run_property_audit(
    *,
    catalog_dir: Path = DEFAULT_CATALOG,
    workbook_path: Path | None = None,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Audit structured facets, Tier-C physical coverage, and cross-modal conflicts across all 190 specimens."""
    resolved_cat = catalog_dir.expanduser()
    resolved_wb = workbook_path.expanduser() if workbook_path else discover_default_workbook(resolved_cat)
    cards = load_evidence_cards(resolved_cat, workbook_path=resolved_wb)

    profiles = {sid: extract_specimen_properties(card) for sid, card in cards.items()}
    meas_counts: Counter[str] = Counter()
    tier_counts: Counter[str] = Counter()
    conflict_counts: Counter[str] = Counter()
    kind_specimens: Counter[str] = Counter()
    with_any_numeric = 0
    with_conflicts = 0

    for sid, prof in sorted(profiles.items()):
        if prof.measurements:
            with_any_numeric += 1
        tier_counts[prof.highest_provenance_tier] += 1
        for k, m in prof.measurements.items():
            meas_counts[k] += 1
            tier_counts[f"measurement:{m.tier}"] += 1
        confs = detect_cross_modal_conflicts(cards[sid], prof)
        if confs:
            with_conflicts += 1
        for c in confs:
            conflict_counts[c["code"]] += 1
        for kind in {c["kind"] for c in confs}:
            kind_specimens[kind] += 1

    # Sanity check across 182 physical clusters
    cluster_reps = {}
    for sid in sorted(cards):
        cid = cards[sid].physical_cluster_id or sid
        if cid not in cluster_reps:
            cluster_reps[cid] = profiles[sid]

    summary = {
        "mode": "stage2_provenance_property_audit",
        "specimens": len(cards),
        "physical_clusters": len(cluster_reps),
        "verified_input_joins": sum(1 for p in profiles.values() if p.input_verified),
        "specimens_with_extracted_physical_props": with_any_numeric,
        "measurement_coverage": dict(sorted(meas_counts.items())),
        "provenance_tier_distribution": dict(sorted(tier_counts.items())),
        "specimens_with_conflicts": with_conflicts,
        "conflict_type_counts": dict(sorted(conflict_counts.items())),
        "specimens_by_alert_kind": {k: kind_specimens.get(k, 0) for k in CONFLICT_KIND_LABELS},
        "specimens_with_conflict_or_check": sum(
            1 for sid in cards if any(c["kind"] != "note" for c in detect_cross_modal_conflicts(cards[sid], profiles[sid]))
        ),
        "tier_a_lab_count": sum(
            1
            for p in profiles.values()
            if any(m.tier == "A_LAB_MEASURED" for m in p.measurements.values())
        ),
        "strict_tier_c_note": "Extracted narrative properties without certified lab test reports remain conservatively tagged C_CATALOG_NARRATIVE.",
    }

    if out_path is not None:
        expanded = out_path.expanduser()
        if expanded.is_symlink():
            raise ValueError("Property audit output cannot be a symlink.")
        dest = expanded.resolve()
        repo = Path(__file__).resolve().parents[2]
        if dest.is_relative_to(repo):
            raise ValueError("Property audit results must be saved outside the repository.")
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, ensure_ascii=False, indent=2)
        os.replace(tmp, dest)

    return summary


# --- Gloss consistency: affective prose (감성 언어) vs registry 외관느낌 ------------------------

_GLOSS_WORDS = ("고광택", "하이글로시", "글로시", "유광", "윤기", "번들")
_MATTE_WORDS = ("무광택", "저광택", "무광", "매트", "저광")
_SEMI_WORDS = ("반광택", "반광", "세미글로스", "새틴")
_MATTE_TAGS_STRICT = frozenset({"rubber-like", "fabric-like", "leather-like", "foam"})
_MATTE_TAGS_BROAD = _MATTE_TAGS_STRICT | {"rough", "stone-like", "wood-like"}


def classify_gloss_prose(text: str, *, include_bare_gloss: bool = False) -> str:
    """Classify affective prose as gloss_only / matte_only / both / none, ignoring negated clauses."""
    positive = parse_negated_clauses(text).positive_query.casefold()
    matte = any(w in positive for w in _MATTE_WORDS)
    stripped = positive
    for w in _MATTE_WORDS + _SEMI_WORDS:
        stripped = stripped.replace(w, " ")
    gloss = any(w in stripped for w in _GLOSS_WORDS) or (include_bare_gloss and "광택" in stripped)
    if gloss and matte:
        return "both"
    if gloss:
        return "gloss_only"
    if matte:
        return "matte_only"
    return "none"


def classify_gloss_registry(appearance: str, *, broad: bool = False) -> str:
    """Classify INPUT 외관느낌 tags as glossy / matte_like / mixed / unlabeled / missing."""
    tags = {t.strip().casefold() for t in appearance.split(",") if t.strip()}
    if not tags:
        return "missing"
    glossy = "glossy" in tags
    matte = bool(tags & (_MATTE_TAGS_BROAD if broad else _MATTE_TAGS_STRICT))
    if glossy and matte:
        return "mixed"
    if glossy:
        return "glossy"
    if matte:
        return "matte_like"
    return "unlabeled"


def _wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / den
    return (round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4))


def _kappa(pairs: Sequence[tuple[str, str]]) -> float | None:
    n = len(pairs)
    if n == 0:
        return None
    po = sum(1 for a, b in pairs if a == b) / n
    left, right = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(left[c] * right[c] for c in set(left) | set(right)) / (n * n)
    return None if pe >= 1.0 else round((po - pe) / (1 - pe), 4)


def _gloss_agreement(pairs: Sequence[tuple[str, str]], *, seed: int, boots: int) -> dict[str, Any]:
    import random

    agree = sum(1 for a, b in pairs if a == b)
    kappa = _kappa(pairs)
    rng = random.Random(seed)
    samples = []
    for _ in range(boots if pairs else 0):
        k = _kappa([pairs[rng.randrange(len(pairs))] for _ in pairs])
        if k is not None:
            samples.append(k)
    samples.sort()
    ci = (
        (round(samples[int(0.025 * len(samples))], 4), round(samples[int(0.975 * len(samples)) - 1], 4))
        if samples
        else None
    )
    return {
        "n_comparable": len(pairs),
        "agree": agree,
        "agreement": round(agree / len(pairs), 4) if pairs else None,
        "agreement_wilson95": _wilson(agree, len(pairs)),
        "cohen_kappa": kappa,
        "kappa_bootstrap95": ci,
    }


def run_gloss_consistency_audit(
    *,
    catalog_dir: Path = DEFAULT_CATALOG,
    workbook_path: Path | None = None,
    out_path: Path | None = None,
    seed: int = 0,
    boots: int = 2000,
) -> dict[str, Any]:
    """Exploratory check: do gloss/matte words in 감성 언어 agree with the registry 외관느낌? (cluster unit)"""
    resolved_cat = catalog_dir.expanduser()
    resolved_wb = workbook_path.expanduser() if workbook_path else discover_default_workbook(resolved_cat)
    cards = load_evidence_cards(resolved_cat, workbook_path=resolved_wb)
    reps: dict[str, EvidenceCard] = {}
    for sid in sorted(cards):
        reps.setdefault(cards[sid].physical_cluster_id or sid, cards[sid])

    variants: dict[str, dict[str, Any]] = {}
    for name, bare, broad in (("primary", False, False), ("bare_gloss_word", True, False), ("broad_matte_tags", False, True)):
        table: Counter[tuple[str, str]] = Counter()
        pairs: list[tuple[str, str]] = []
        disagreements: list[dict[str, str]] = []
        for cid, card in sorted(reps.items()):
            prof = extract_specimen_properties(card)
            prose = classify_gloss_prose(card.affective_text, include_bare_gloss=bare)
            reg = classify_gloss_registry(prof.appearance if prof.input_verified else "", broad=broad)
            table[(prose, reg)] += 1
            if prose in ("gloss_only", "matte_only") and reg in ("glossy", "matte_like"):
                p, r = ("gloss" if prose == "gloss_only" else "matte"), ("gloss" if reg == "glossy" else "matte")
                pairs.append((p, r))
                if p != r:
                    disagreements.append({"cluster": cid, "specimen_id": card.specimen_id, "prose": prose, "registry": reg})
        variants[name] = {
            "crosstab": {f"{p}|{r}": n for (p, r), n in sorted(table.items())},
            **_gloss_agreement(pairs, seed=seed, boots=boots),
            "disagreements": disagreements,
        }

    summary = {
        "mode": "gloss_consistency_exploratory",
        "scope": "2025 catalog, physical-cluster representatives",
        "clusters": len(reps),
        "prose_field": "감성 언어",
        "registry_field": "INPUT 외관느낌 (verified joins only)",
        "lexicon": {"gloss": list(_GLOSS_WORDS), "matte": list(_MATTE_WORDS), "semi_ignored": list(_SEMI_WORDS)},
        "registry_matte_tags": {"strict": sorted(_MATTE_TAGS_STRICT), "broad": sorted(_MATTE_TAGS_BROAD)},
        "variants": variants,
        "caveats": [
            "Exploratory; registry has no explicit Matte tag, so matte_like is a proxy.",
            "Independence of prose and registry authorship is unverified.",
            "Disagreement is a review flag, not proof that either source is wrong.",
        ],
    }
    if out_path is not None:
        _write_private_json(out_path, summary)
    return summary


def _write_private_json(out_path: Path, payload: Mapping[str, Any]) -> None:
    expanded = out_path.expanduser()
    if expanded.is_symlink():
        raise ValueError("Audit output cannot be a symlink.")
    dest = expanded.resolve()
    if dest.is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("Audit results must be saved outside the repository.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    os.replace(tmp, dest)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    audit_p = sub.add_parser("audit", help="Run physical property extraction and conflict audit on 2025 catalog")
    gloss_p = sub.add_parser("gloss-check", help="Exploratory 감성 언어 vs 외관느낌 gloss/matte consistency check")
    for p in (audit_p, gloss_p):
        p.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
        p.add_argument("--workbook", type=Path)
        p.add_argument("--no-workbook", action="store_true")
        p.add_argument("--out", type=Path)

    args = parser.parse_args(argv)
    wb = None if args.no_workbook else args.workbook
    if args.command == "audit":
        summary = run_property_audit(catalog_dir=args.catalog, workbook_path=wb, out_path=args.out)
    else:
        summary = run_gloss_consistency_audit(catalog_dir=args.catalog, workbook_path=wb, out_path=args.out)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
