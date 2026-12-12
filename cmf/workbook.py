"""Audit two XLSX catalogs using cell values, embedded media, and drawing anchors."""

import argparse
import hashlib
import json
import posixpath
import re
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import BadZipFile, ZipFile


REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
SPECIMEN_ROW = re.compile(r"A([1-9][0-9]*)\Z")


@dataclass
class _Sheet:
    cells: dict[str, tuple[str, str | Decimal | None, str | None]]
    specimen_rows: set[int]
    anchors: Counter[tuple[int | None, int | None, str]]


def _xml(archive: ZipFile, part: str) -> ET.Element:
    return ET.fromstring(archive.read(part))


def _relations(archive: ZipFile, part: str) -> dict[str, tuple[str, str]]:
    directory, basename = posixpath.split(part)
    rels = posixpath.join(directory, "_rels", f"{basename}.rels")
    if rels not in archive.namelist():
        return {}
    return {
        element.attrib["Id"]: (
            element.attrib["Type"].rsplit("/", 1)[-1],
            posixpath.normpath(posixpath.join(directory, element.attrib["Target"])).lstrip("/"),
        )
        for element in _xml(archive, rels)
        if element.get("TargetMode") != "External"
    }


def _rich_text(element: ET.Element) -> str:
    text_nodes = (node for node in element if node.tag.endswith("}t"))
    direct = "".join(node.text or "" for node in text_nodes)
    runs = "".join(node.text or "" for node in element.findall("{*}r/{*}t"))
    return direct + runs


def _cells(
    sheet: ET.Element, strings: list[str]
) -> dict[str, tuple[str, str | Decimal | None, str | None]]:
    cells = {}
    for cell in sheet.findall("./{*}sheetData/{*}row/{*}c"):
        kind = cell.get("t", "n")
        value = cell.findtext("{*}v")
        formula = cell.findtext("{*}f")
        if kind == "inlineStr":
            inline = cell.find("{*}is")
            value = _rich_text(inline) if inline is not None else ""
            kind = "text"
        elif kind == "s":
            index = int(value) if value is not None else -1
            if not 0 <= index < len(strings):
                raise ValueError("Invalid shared-string index")
            value = strings[index]
            kind = "text"
        elif kind == "str":
            kind = "text"
        elif kind == "n" and value is not None:
            value = Decimal(value)
        if value is not None or formula is not None:
            coordinate = cell.attrib["r"]
            if coordinate in cells:
                raise ValueError("Duplicate worksheet cell coordinate")
            cells[coordinate] = (kind, value, formula)
    return cells


def _is_sequence(value: str | Decimal | None) -> bool:
    if isinstance(value, Decimal):
        return value.is_finite() and value > 0 and value == value.to_integral_value()
    return isinstance(value, str) and value.strip().isascii() and value.strip().isdecimal()


def _anchors(
    archive: ZipFile, part: str, media: dict[str, str]
) -> Counter[tuple[int | None, int | None, str]]:
    relations = _relations(archive, part)
    anchors = Counter()
    for anchor in _xml(archive, part):
        row_text = anchor.findtext("{*}from/{*}row")
        column_text = anchor.findtext("{*}from/{*}col")
        row = int(row_text) + 1 if row_text is not None else None
        column = int(column_text) + 1 if column_text is not None else None
        for blip in anchor.findall(".//{*}pic/{*}blipFill/{*}blip"):
            embed = blip.get(f"{{{REL_NS}}}embed")
            if embed is not None:
                relation_type, target = relations[embed]
                if relation_type != "image" or target not in media:
                    raise ValueError("Unsupported embedded drawing image relationship")
                anchors[row, column, media[target]] += 1
    return anchors


def _read_workbook(path: Path) -> tuple[dict[str, _Sheet], Counter[str]]:
    with ZipFile(path) as archive:
        media = {}
        for part in archive.namelist():
            if part.startswith("xl/media/") and not part.endswith("/"):
                with archive.open(part) as image:
                    digest = hashlib.sha256()
                    for chunk in iter(lambda: image.read(1024 * 1024), b""):
                        digest.update(chunk)
                    media[part] = digest.hexdigest()

        book = "xl/workbook.xml"
        relations = _relations(archive, book)
        strings = []
        for kind, part in relations.values():
            if kind == "sharedStrings":
                strings = [_rich_text(item) for item in _xml(archive, part).findall("{*}si")]

        sheets = {}
        for definition in _xml(archive, book).findall("./{*}sheets/{*}sheet"):
            name = definition.attrib["name"]
            relation_id = definition.attrib[f"{{{REL_NS}}}id"]
            kind, part = relations[relation_id]
            if kind != "worksheet":
                continue
            if name in sheets:
                raise ValueError("Duplicate worksheet name")
            sheet = _xml(archive, part)
            cells = _cells(sheet, strings)
            rows = {
                int(match.group(1))
                for coordinate, (_, value, _) in cells.items()
                if (match := SPECIMEN_ROW.fullmatch(coordinate)) and _is_sequence(value)
            }
            anchors = Counter()
            drawing_relations = _relations(archive, part)
            for drawing in sheet.findall("{*}drawing"):
                drawing_id = drawing.attrib[f"{{{REL_NS}}}id"]
                drawing_kind, drawing_part = drawing_relations[drawing_id]
                if drawing_kind != "drawing":
                    raise ValueError("Invalid worksheet drawing relationship")
                anchors.update(_anchors(archive, drawing_part, media))
            sheets[name] = _Sheet(cells, rows, anchors)
    return sheets, Counter(media.values())


def _sheet_summary(sheet: _Sheet) -> dict[str, int]:
    image_rows = Counter()
    for (row, column, _), count in sheet.anchors.items():
        if row in sheet.specimen_rows and column == 2:
            image_rows[row] += count
    return {
        "nonempty_cells": len(sheet.cells),
        "numbered_rows": len(sheet.specimen_rows),
        "embedded_image_anchors": sum(sheet.anchors.values()),
        "numbered_rows_with_image_in_column_b": len(image_rows),
        "numbered_rows_without_image_in_column_b": len(sheet.specimen_rows - image_rows.keys()),
        "numbered_rows_with_multiple_images_in_column_b": sum(
            count > 1 for count in image_rows.values()
        ),
    }


def audit_workbooks(reference: Path, candidate: Path) -> dict:
    """Report counts; decoded text, image bytes, and media hashes stay in memory."""
    first, first_media = _read_workbook(reference)
    second, second_media = _read_workbook(candidate)
    sheets = {}
    for name in sorted(first.keys() | second.keys()):
        left = first.get(name, _Sheet({}, set(), Counter()))
        right = second.get(name, _Sheet({}, set(), Counter()))
        coordinates = left.cells.keys() | right.cells.keys()
        left_positions = Counter()
        right_positions = Counter()
        for (row, column, _), count in left.anchors.items():
            left_positions[row, column] += count
        for (row, column, _), count in right.anchors.items():
            right_positions[row, column] += count
        sheets[name] = {
            "reference": _sheet_summary(left) if name in first else None,
            "candidate": _sheet_summary(right) if name in second else None,
            "different_cell_values": sum(
                left.cells.get(cell) != right.cells.get(cell) for cell in coordinates
            ),
            "matching_image_anchor_positions": sum((left_positions & right_positions).values()),
            "matching_image_anchors_and_bytes": sum((left.anchors & right.anchors).values()),
        }
    return {
        "reference_media_files": sum(first_media.values()),
        "candidate_media_files": sum(second_media.values()),
        "matching_media_files_by_sha256": sum((first_media & second_media).values()),
        "reference_only_media_files_by_sha256": sum((first_media - second_media).values()),
        "candidate_only_media_files_by_sha256": sum((second_media - first_media).values()),
        "sheets": sheets,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    try:
        report = audit_workbooks(args.reference, args.candidate)
    except (OSError, ValueError, BadZipFile, ET.ParseError, KeyError, InvalidOperation) as error:
        parser.exit(1, f"Workbook audit failed ({type(error).__name__})\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
