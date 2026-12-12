"""Build provenance-tracked CMF specimen evidence cards from local exports."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
import unicodedata
from urllib.parse import quote

from cmf.ingest import (
    CATEGORIES,
    CATALOG_FIELDS,
    INPUT_FIELDS,
    _catalog_key,
    _normalized,
    _read_rows,
    _sheet_path,
)
from cmf.workbook import VerifiedImageRef, index_verified_images


CATALOG_FACET_COLUMNS: tuple[tuple[str, str], ...] = (
    ("제품 특징", "제품 특징"),
    ("소재 기술", "소재 기술"),
    ("적용 가능한 제품 영역", "적용 가능한 제품 영역"),
    ("디자이너 입장에서 유용한 추가 서술 정보 제안", "디자이너 추가 제안"),
)

INPUT_FACET_COLUMNS: tuple[tuple[str, str], ...] = (
    ("소재유형", "소재유형"),
    ("(소재정보1) 소재", "소재1"),
    ("(기술공정1) 기술", "기술공정1"),
    ("색상(코드)", "색상코드"),
    ("외관느낌", "외관느낌"),
    ("색상유형", "색상유형"),
    ("표면처리", "표면처리"),
    ("성형", "성형"),
    ("가공", "가공"),
    ("제품유형별", "제품유형별"),
    ("제품파트별", "제품파트별"),
    ("소재특징(지속가능)", "지속가능특징"),
)

UNVERIFIED_MODALITIES: tuple[str, ...] = (
    "physical_tactile_contact",
    "instrumental_gloss_measurement",
    "application_scale_context",
)

KEY_EXPECTED_CATALOG_FACETS: tuple[str, ...] = (
    "제품 특징",
    "소재 기술",
    "적용 가능한 제품 영역",
)
KEY_EXPECTED_INPUT_FACETS: tuple[str, ...] = (
    "소재유형",
    "외관느낌",
    "표면처리",
    "제품유형별",
)


@dataclass(frozen=True)
class EvidenceCard:
    specimen_id: str
    category: str
    sequence: str
    name: str
    code: str
    affective_text: str
    source_file: str
    source_row: int
    catalog_facets: Mapping[str, str]
    input_join_status: str
    input_facets: Mapping[str, str]
    missing_fields: tuple[str, ...]
    observation_modes: tuple[str, ...]
    unverified_modalities: tuple[str, ...]
    image_ref: VerifiedImageRef | None = None
    physical_cluster_id: str = ""

    def observed_facets(self) -> dict[str, str]:
        """Return observed facets merged with explicit category context."""
        facets: dict[str, str] = {"카테고리": self.category}
        facets.update(self.input_facets)
        facets.update(self.catalog_facets)
        return facets

    def metadata_text(self) -> str:
        """Build searchable text strictly from verified names, codes, and observed facets."""
        parts = [self.category, self.name, self.code]
        parts.extend(self.input_facets.values())
        parts.extend(self.catalog_facets.values())
        return " ".join(part.strip() for part in parts if part and part.strip())

    def to_public_dict(self) -> dict[str, object]:
        """Serialize card details for local UI rendering with explicit provenance."""
        return {
            "specimen_id": self.specimen_id,
            "category": self.category,
            "sequence": self.sequence,
            "name": self.name,
            "code": self.code,
            "affective_text": self.affective_text,
            "source_file": self.source_file,
            "source_row": self.source_row,
            "catalog_facets": dict(self.catalog_facets),
            "input_join_status": self.input_join_status,
            "input_facets": dict(self.input_facets),
            "observed_facets": self.observed_facets(),
            "missing_fields": list(self.missing_fields),
            "observation_modes": list(self.observation_modes),
            "unverified_modalities": list(self.unverified_modalities),
            "has_image": self.image_ref is not None,
            "image_url": (
                f"/api/image/{quote(self.specimen_id, safe='')}"
                if self.image_ref is not None
                else None
            ),
            "image_sha256": self.image_ref.sha256 if self.image_ref is not None else None,
            "workbook_name": self.image_ref.workbook_name if self.image_ref is not None else None,
            "physical_cluster_id": self.physical_cluster_id or self.specimen_id,
        }


class _ClusterUnionFind:
    def __init__(self, items: list[str]):
        self.parent = {item: item for item in items}

    def find(self, item: str) -> str:
        root = item
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[item] != root:
            nxt = self.parent[item]
            self.parent[item] = root
            item = nxt
        return root

    def union(self, left: str, right: str) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root != right_root:
            if left_root < right_root:
                self.parent[right_root] = left_root
            else:
                self.parent[left_root] = right_root


def discover_default_workbook(catalog_dir: Path) -> Path | None:
    """Locate the primary local XLSX workbook in catalog_dir if present."""
    expanded = catalog_dir.expanduser()
    books = sorted(expanded.glob("*.xlsx"))
    if not books:
        return None
    primary = [path for path in books if "(1)" not in path.stem]
    return primary[0] if primary else books[0]


def _has_sheet(directory: Path, sheet: str) -> bool:
    return any(
        unicodedata.normalize("NFC", path.stem).rsplit(" - ", 1)[-1] == sheet
        for path in directory.glob("*.csv")
    )


def _load_input_rows(directory: Path) -> dict[str, dict[str, str]]:
    if not _has_sheet(directory, "INPUT"):
        return {}
    path = _sheet_path(directory, "INPUT")
    specimens: dict[str, dict[str, str]] = {}
    category: str | None = None
    for line, row in _read_rows(path, INPUT_FIELDS):
        sequence = row["구분"]
        if sequence in CATEGORIES and not any(
            value for field, value in row.items() if field != "구분"
        ):
            category = sequence
            continue
        if category is None:
            raise ValueError(f"{path.name}:{line}: specimen before category")
        key = _catalog_key(category, sequence, path, line)
        if key in specimens:
            raise ValueError(f"{path.name}:{line}: duplicate specimen sequence")
        specimens[key] = row
    if not specimens:
        raise ValueError(f"{path.name}: no specimens")
    return specimens


def load_evidence_cards(
    catalog_dir: Path, workbook_path: Path | None = None
) -> dict[str, EvidenceCard]:
    """Load CMF catalog specimens as provenance-tracked EvidenceCards."""
    directory = catalog_dir.expanduser()
    raw_catalog: dict[str, tuple[str, int, str, str, str, dict[str, str]]] = {}
    texts: dict[str, str] = {}

    for category in CATEGORIES:
        path = _sheet_path(directory, category)
        count = 0
        for line, row in _read_rows(path, CATALOG_FIELDS):
            key = _catalog_key(category, row["구분"], path, line)
            if key in raw_catalog:
                raise ValueError(f"{path.name}:{line}: duplicate specimen sequence")
            if not row["샘플명"] or not row["감성 언어"]:
                raise ValueError(f"{path.name}:{line}: missing name or affective text")
            catalog_facets = {
                label: row[col].strip()
                for col, label in CATALOG_FACET_COLUMNS
                if row.get(col, "").strip()
            }
            raw_catalog[key] = (
                path.name,
                line,
                row["구분"],
                row["샘플명"],
                row["샘플 코드명"],
                catalog_facets,
            )
            texts[key] = row["감성 언어"]
            count += 1
        if count == 0:
            raise ValueError(f"{path.name}: no specimens")

    input_rows = _load_input_rows(directory)
    image_refs: dict[str, VerifiedImageRef] = {}
    if workbook_path is not None:
        image_refs = index_verified_images(workbook_path.expanduser(), texts, texts.keys())

    # Group physically duplicate specimens (identical normalized code or verified image SHA-256)
    # under a deterministic canonical cluster anchor matching cmf.splits.build_catalog_splits.
    sorted_ids = sorted(raw_catalog)
    uf = _ClusterUnionFind(sorted_ids)
    by_code: dict[str, list[str]] = {}
    for specimen_id in sorted_ids:
        norm_code = _normalized(raw_catalog[specimen_id][4])
        if norm_code:
            by_code.setdefault(norm_code, []).append(specimen_id)
    for members in by_code.values():
        head = members[0]
        for member in members[1:]:
            uf.union(head, member)

    by_image_hash: dict[str, list[str]] = {}
    for specimen_id in sorted_ids:
        ref = image_refs.get(specimen_id)
        if ref is not None and ref.sha256:
            by_image_hash.setdefault(ref.sha256, []).append(specimen_id)
    for members in by_image_hash.values():
        head = members[0]
        for member in members[1:]:
            uf.union(head, member)

    cards: dict[str, EvidenceCard] = {}
    for specimen_id in sorted_ids:
        category = specimen_id.partition(":")[0]
        source_file, source_row, sequence, name, code, catalog_facets = raw_catalog[specimen_id]
        input_row = input_rows.get(specimen_id)

        input_facets: dict[str, str] = {}
        if input_row is None:
            join_status = "unmatched"
        else:
            source_code = _normalized(input_row["샘플고유코드"])
            catalog_code = _normalized(code)
            if not source_code or not catalog_code:
                join_status = "code_missing"
            elif source_code != catalog_code:
                join_status = "code_conflict"
            else:
                join_status = "verified_code_match"
                input_facets = {
                    label: input_row[col].strip()
                    for col, label in INPUT_FACET_COLUMNS
                    if input_row.get(col, "").strip()
                }

        missing: list[str] = [
            label for label in KEY_EXPECTED_CATALOG_FACETS if label not in catalog_facets
        ]
        if join_status == "verified_code_match":
            missing.extend(
                label for label in KEY_EXPECTED_INPUT_FACETS if label not in input_facets
            )
        elif join_status == "code_conflict":
            missing.append("INPUT 메타데이터(코드 상충)")
        elif join_status == "code_missing":
            missing.append("INPUT 메타데이터(코드 누락)")
        else:
            missing.append("INPUT 메타데이터(미연결)")

        image_ref = image_refs.get(specimen_id)
        if image_ref is None:
            missing.append("시편 사진")
            modes: tuple[str, ...] = ("catalog_text",)
        else:
            modes = ("catalog_text", "workbook_photo")

        cards[specimen_id] = EvidenceCard(
            specimen_id=specimen_id,
            category=category,
            sequence=sequence,
            name=name,
            code=code,
            affective_text=texts[specimen_id],
            source_file=source_file,
            source_row=source_row,
            catalog_facets=catalog_facets,
            input_join_status=join_status,
            input_facets=input_facets,
            missing_fields=tuple(missing),
            observation_modes=modes,
            unverified_modalities=UNVERIFIED_MODALITIES,
            image_ref=image_ref,
            physical_cluster_id=uf.find(specimen_id),
        )

    return cards
