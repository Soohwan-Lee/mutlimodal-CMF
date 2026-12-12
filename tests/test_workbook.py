import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from cmf.workbook import REL_NS, audit_workbooks, load_images


MAIN_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
DRAWING_NS = "http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing"
ART_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
PKG_NS = "http://schemas.openxmlformats.org/package/2006/relationships"


def relationships(*records):
    entries = "".join(
        f'<Relationship Id="{key}" Type="{REL_NS}/{kind}" Target="{target}"/>'
        for key, kind, target in records
    )
    return f'<Relationships xmlns="{PKG_NS}">{entries}</Relationships>'


def write_fixture(path, *, inline, image, media_name, image_rows, last_number="2"):
    text_cell = (
        '<c r="E2" t="inlineStr"><is><t>예시</t></is></c>'
        if inline
        else '<c r="E2" t="s"><v>0</v></c>'
    )
    anchors = "".join(
        f"""<oneCellAnchor><from><row>{row - 1}</row><col>1</col></from>
            <pic><blipFill><a:blip r:embed="picture"/></blipFill></pic>
            </oneCellAnchor>"""
        for row in image_rows
    )
    with ZipFile(path, "w") as archive:
        archive.writestr(
            "xl/workbook.xml",
            f"""<workbook xmlns="{MAIN_NS}" xmlns:r="{REL_NS}"><sheets>
                <sheet name="가전" r:id="sheet"/></sheets></workbook>""",
        )
        archive.writestr(
            "xl/_rels/workbook.xml.rels",
            relationships(
                ("sheet", "worksheet", "/xl/worksheets/demo.xml"),
                ("strings", "sharedStrings", "sharedStrings.xml"),
            ),
        )
        archive.writestr(
            "xl/sharedStrings.xml",
            f'<sst xmlns="{MAIN_NS}"><si><r><t>예</t></r><r><t>시</t></r></si></sst>',
        )
        archive.writestr(
            "xl/worksheets/demo.xml",
            f"""<worksheet xmlns="{MAIN_NS}" xmlns:r="{REL_NS}">
                <sheetData>
                  <row r="2"><c r="A2"><v>{'1.0' if inline else '1'}</v></c>{text_cell}</row>
                  <row r="3"><c r="A3"><v>{last_number}</v></c><c r="B3"/></row>
                </sheetData>
                <drawing r:id="drawing"/>
                </worksheet>""",
        )
        archive.writestr(
            "xl/worksheets/_rels/demo.xml.rels",
            relationships(("drawing", "drawing", "../drawings/demo.xml")),
        )
        archive.writestr(
            "xl/drawings/demo.xml",
            f'<wsDr xmlns="{DRAWING_NS}" xmlns:r="{REL_NS}" xmlns:a="{ART_NS}">{anchors}</wsDr>',
        )
        archive.writestr(
            "xl/drawings/_rels/demo.xml.rels",
            relationships(("picture", "image", f"../media/{media_name}")),
        )
        archive.writestr(f"xl/media/{media_name}", image)


class WorkbookAuditTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.reference = Path(temporary.name) / "reference.xlsx"
        self.candidate = Path(temporary.name) / "candidate.xlsx"
        write_fixture(
            self.reference, inline=False, image=b"image-a", media_name="a.png", image_rows=(2, 3)
        )

    def test_equivalent_cells_and_images_despite_storage_differences(self):
        write_fixture(
            self.candidate, inline=True, image=b"image-a", media_name="b.png", image_rows=(2, 3)
        )
        report = audit_workbooks(self.reference, self.candidate)
        self.assertEqual(report["matching_media_files_by_sha256"], 1)
        self.assertEqual(report["reference_only_media_files_by_sha256"], 0)
        sheet = report["sheets"]["가전"]
        self.assertEqual(sheet["different_cell_values"], 0)
        self.assertEqual(sheet["matching_image_anchor_positions"], 2)
        self.assertEqual(sheet["matching_image_anchors_and_bytes"], 2)
        self.assertEqual(sheet["candidate"]["numbered_rows_with_image_in_column_b"], 2)

    def test_coverage_and_media_changes_are_counted_independently(self):
        write_fixture(
            self.candidate,
            inline=True,
            image=b"image-b",
            media_name="a.png",
            image_rows=(2, 2, 4),
            last_number="7",
        )
        report = audit_workbooks(self.reference, self.candidate)
        self.assertEqual(report["matching_media_files_by_sha256"], 0)
        self.assertEqual(report["candidate_only_media_files_by_sha256"], 1)
        sheet = report["sheets"]["가전"]
        self.assertEqual(sheet["different_cell_values"], 1)
        self.assertEqual(sheet["matching_image_anchor_positions"], 1)
        self.assertEqual(sheet["matching_image_anchors_and_bytes"], 0)
        self.assertEqual(sheet["candidate"]["embedded_image_anchors"], 3)
        self.assertEqual(sheet["candidate"]["numbered_rows_without_image_in_column_b"], 1)
        self.assertEqual(sheet["candidate"]["numbered_rows_with_multiple_images_in_column_b"], 1)

    def test_only_requested_rows_with_matching_text_and_a_single_image_load(self):
        image = b"\x89PNG\r\n\x1a\nexample"
        catalog = {"가전:001": "예시\n", "가전:002": "다른 예시"}
        write_fixture(
            self.candidate, inline=True, image=image, media_name="b.png", image_rows=(2, 3)
        )
        self.assertEqual(
            load_images(self.candidate, catalog, ["가전:001", "가전:002", "뷰티:001"]),
            {"가전:001": ("image/png", image)},
        )
        self.assertEqual(load_images(self.candidate, {"가전:001": "다른 문장"}, ["가전:001"]), {})
        self.assertEqual(load_images(self.reference, catalog, ["가전:001"]), {})
        write_fixture(
            self.candidate, inline=True, image=image, media_name="b.png", image_rows=(2, 2)
        )
        self.assertEqual(load_images(self.candidate, catalog, ["가전:001"]), {})
