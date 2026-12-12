"""Read private CMF exports and report validation totals without exporting rows."""

import argparse
import csv
import json
import unicodedata
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple


CATEGORIES = ("가전", "뷰티", "생활")
CATALOG_FIELDS = ("구분", "샘플명", "샘플 코드명", "감성 언어")
INPUT_FIELDS = ("구분", "샘플명 국문", "샘플고유코드")
RESPONSE_FIELDS = ("participant_id", "specimen_id", "text")
SPECIMEN_FIELDS = ("specimen_id", "specimen_name", "specimen_label")


class _CatalogRow(NamedTuple):
    name: str
    code: str
    text: str


def _read_rows(
    path: Path, fields: tuple[str, ...]
) -> Iterator[tuple[int, dict[str, str]]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        headers = reader.fieldnames or []
        if len(set(headers)) != len(headers):
            raise ValueError(f"{path.name}: duplicate column names")
        missing = [field for field in fields if field not in headers]
        if missing:
            raise ValueError(f"{path.name}: missing columns {', '.join(missing)}")

        for row in reader:
            line = reader.line_num
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{path.name}:{line}: incorrect number of fields")
            cleaned = {key: value.strip() for key, value in row.items()}
            if any(cleaned.values()):
                yield line, cleaned


def _sheet_path(directory: Path, sheet: str) -> Path:
    matches = [
        path
        for path in directory.glob("*.csv")
        if unicodedata.normalize("NFC", path.stem).rsplit(" - ", 1)[-1] == sheet
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one {sheet} CSV in the catalog directory")
    return matches[0]


def _catalog_key(category: str, sequence: str, path: Path, line: int) -> str:
    if not sequence.isascii() or not sequence.isdecimal():
        raise ValueError(f"{path.name}:{line}: invalid specimen sequence")
    return f"{category}:{sequence}"


def _catalog_rows(directory: Path) -> dict[str, _CatalogRow]:
    specimens = {}
    for category in CATEGORIES:
        path = _sheet_path(directory, category)
        count = 0
        for line, row in _read_rows(path, CATALOG_FIELDS):
            key = _catalog_key(category, row["구분"], path, line)
            if key in specimens:
                raise ValueError(f"{path.name}:{line}: duplicate specimen sequence")
            if not row["샘플명"] or not row["감성 언어"]:
                raise ValueError(f"{path.name}:{line}: missing name or affective text")
            specimens[key] = _CatalogRow(row["샘플명"], row["샘플 코드명"], row["감성 언어"])
            count += 1
        if count == 0:
            raise ValueError(f"{path.name}: no specimens")
    return specimens


def load_catalog(path: Path) -> dict[str, str]:
    """Read the three category sheets as category:sequence and affective text."""
    return {key: row.text for key, row in _catalog_rows(path).items()}


def _input_rows(directory: Path) -> dict[str, tuple[str, str]]:
    path = _sheet_path(directory, "INPUT")
    specimens = {}
    category = None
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
        specimens[key] = (row["샘플명 국문"], row["샘플고유코드"])
    if not specimens:
        raise ValueError(f"{path.name}: no specimens")
    return specimens


def _normalized(value: str) -> str:
    return unicodedata.normalize("NFKC", value).strip().casefold()


def audit_catalog(path: Path) -> dict[str, int]:
    """Compare category and sequence keys, then check names and codes."""
    catalog = _catalog_rows(path)
    sources = _input_rows(path)
    paired = catalog.keys() & sources.keys()
    code_equal = 0
    code_missing = 0
    name_prefix_equal = 0
    for key in paired:
        source_name, source_code = map(_normalized, sources[key])
        catalog_code = _normalized(catalog[key].code)
        if not source_code or not catalog_code:
            code_missing += 1
        elif source_code == catalog_code:
            code_equal += 1
        if source_name and _normalized(catalog[key].name).startswith(source_name):
            name_prefix_equal += 1
    return {
        "catalog_specimens": len(catalog),
        "input_specimens": len(sources),
        "paired_category_sequences": len(paired),
        "catalog_only": len(catalog) - len(paired),
        "input_only": len(sources) - len(paired),
        "pairs_with_matching_codes": code_equal,
        "pairs_with_conflicting_codes": len(paired) - code_missing - code_equal,
        "pairs_with_missing_codes": code_missing,
        "pairs_with_matching_name_prefixes": name_prefix_equal,
    }


def _response_rows(
    path: Path, fields: tuple[str, ...] = RESPONSE_FIELDS
) -> Iterator[tuple[int, dict[str, str]]]:
    pairs = set()
    for line, row in _read_rows(path, fields):
        if any(not row[field] for field in fields):
            raise ValueError(f"{path.name}:{line}: empty response field")
        pair = (row["participant_id"], row["specimen_id"])
        if pair in pairs:
            raise ValueError(f"{path.name}:{line}: duplicate participant and specimen")
        pairs.add(pair)
        yield line, row
    if not pairs:
        raise ValueError(f"{path.name}: no responses")


def load_responses(path: Path) -> list[tuple[str, str, str]]:
    """Read prior responses as ordered participant, specimen, and text triples."""
    return [
        (row["participant_id"], row["specimen_id"], row["text"])
        for _, row in _response_rows(path)
    ]


def load_response_sets(path: Path) -> dict[str, str]:
    """Read each specimen's assigned set, checking assignments across responses."""
    sets: dict[str, str] = {}
    for line, row in _response_rows(path, (*RESPONSE_FIELDS, "set")):
        specimen, assigned_set = row["specimen_id"], row["set"]
        if sets.setdefault(specimen, assigned_set) != assigned_set:
            raise ValueError(f"{path.name}:{line}: conflicting specimen set")
    return sets


def _specimen_metadata(path: Path) -> dict[str, tuple[str, str]]:
    specimens = {}
    for line, row in _read_rows(path, SPECIMEN_FIELDS):
        if any(not row[field] for field in SPECIMEN_FIELDS):
            raise ValueError(f"{path.name}:{line}: empty specimen metadata field")
        key = row["specimen_id"]
        if key in specimens:
            raise ValueError(f"{path.name}:{line}: duplicate specimen ID")
        specimens[key] = (row["specimen_name"], row["specimen_label"])
    if not specimens:
        raise ValueError(f"{path.name}: no specimen metadata")
    return specimens


def audit_responses(path: Path, metadata_path: Path | None = None) -> dict[str, int]:
    """Count prior responses and optionally compare them with prior metadata."""
    if metadata_path is None:
        responses = load_responses(path)
        return {
            "responses": len(responses),
            "participants": len({participant for participant, _, _ in responses}),
            "response_specimens": len({specimen for _, specimen, _ in responses}),
        }

    metadata = _specimen_metadata(metadata_path)
    rows = [
        row
        for _, row in _response_rows(path, (*RESPONSE_FIELDS, *SPECIMEN_FIELDS[1:]))
    ]
    specimen_ids = {row["specimen_id"] for row in rows}
    matching_ids = specimen_ids & metadata.keys()
    return {
        "responses": len(rows),
        "participants": len({row["participant_id"] for row in rows}),
        "response_specimens": len(specimen_ids),
        "metadata_specimens": len(metadata),
        "paired_specimen_ids": len(matching_ids),
        "response_only_specimens": len(specimen_ids) - len(matching_ids),
        "metadata_only_specimens": len(metadata) - len(matching_ids),
        "responses_with_matching_metadata": sum(
            metadata.get(row["specimen_id"]) == (row["specimen_name"], row["specimen_label"])
            for row in rows
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog-dir", type=Path, help="2025 category and INPUT CSV directory")
    parser.add_argument("--responses", type=Path, help="Prior responses_long.csv")
    parser.add_argument("--specimen-meta", type=Path, help="Prior specimen_meta.csv")
    args = parser.parse_args()
    if args.catalog_dir is None and args.responses is None:
        parser.error("provide --catalog-dir or --responses")
    if args.specimen_meta is not None and args.responses is None:
        parser.error("--specimen-meta requires --responses")

    report = {}
    try:
        if args.catalog_dir is not None:
            report["catalog"] = audit_catalog(args.catalog_dir)
        if args.responses is not None:
            report["prior_responses"] = audit_responses(args.responses, args.specimen_meta)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
