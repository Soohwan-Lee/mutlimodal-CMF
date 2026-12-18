"""Create private, offline HTML contact sheets for search results and blind photo annotation."""

import argparse
from base64 import b64encode
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from html import escape
import os
from pathlib import Path

from cmf.evidence import EvidenceCard, discover_default_workbook, load_evidence_cards
from cmf.workbook import read_image_bytes


DEFAULT_CATALOG = Path.home() / "Desktop" / "CMF-private" / "raw" / "2025"


@dataclass(frozen=True)
class Card:
    specimen_id: str
    score: str
    details: tuple[str, ...] = ()
    highlight: str = ""


@dataclass(frozen=True)
class Section:
    title: str
    cards: Sequence[Card]
    caption: str = ""


_STYLE = """
* { box-sizing: border-box; }
body { margin: 0; background: #f2f4f7; color: #112037;
  font: 16px/1.6 system-ui, sans-serif; }
main { max-width: 72rem; margin: auto; padding: clamp(1rem, 4vw, 3rem); }
header { border-bottom: 2px solid #1e4673; padding-bottom: 1rem; }
h1 { margin: 0; font-size: clamp(1.8rem, 5vw, 3rem); line-height: 1.24; }
h2 { margin: 1.5rem 0 .45rem; font-size: 1.28rem; }
dl { display: grid; grid-template-columns: max-content auto; gap: .28rem .8rem; }
dt { font-weight: 700; }
dd { margin: 0; overflow-wrap: anywhere; }
.cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 15rem), 1fr));
  gap: .85rem; padding: 0; margin: .6rem 0 1rem; list-style: none; }
.card { min-width: 0; background: #fff; border: 1px solid #cbd4df; border-radius: .5rem; }
.card img { display: block; width: 100%; height: 10rem; object-fit: contain;
  background: #e8edf2; border-radius: .5rem .5rem 0 0; }
.card .copy { padding: .65rem .9rem; }
.card h3 { margin: 0; font-size: 1.05rem; }
.card p { margin: .22rem 0; overflow-wrap: anywhere; }
.score, .caption { color: #344c66; }
.highlight { color: #063a50; background: #e1f4f8; padding: .25rem .45rem; }
"""


def _render_card(card: Card, image: tuple[str, bytes] | None) -> str:
    picture = ""
    if image is not None:
        mime, payload = image
        if mime in {"image/png", "image/jpeg"}:
            src = f"data:{mime};base64,{b64encode(payload).decode('ascii')}"
            picture = f'<img alt="{escape(card.specimen_id)} 시편" src="{src}">'
    score_line = f'<p class="score">{escape(card.score)}</p>' if card.score else ""
    lines = "".join(f"<p>{escape(detail)}</p>" for detail in card.details)
    highlight = f'<p class="highlight">{escape(card.highlight)}</p>' if card.highlight else ""
    return (
        f'<li class="card">{picture}<div class="copy">'
        f"<h3>{escape(card.specimen_id)}</h3>"
        f"{score_line}{lines}{highlight}</div></li>"
    )


def _open_private(path: str, flags: int) -> int:
    return os.open(path, flags, 0o600)


def write_gallery(
    path: Path,
    title: str,
    details: Sequence[tuple[str, str]],
    sections: Sequence[Section],
    images: Mapping[str, tuple[str, bytes]],
) -> Path:
    """Write a contact sheet to a new file outside the project checkout."""
    destination = path.expanduser().resolve()
    repository = Path(__file__).resolve().parents[1]
    if destination.is_relative_to(repository):
        raise ValueError("HTML 파일은 이 저장소 밖에 저장하세요.")
    if path.expanduser().is_symlink():
        raise ValueError("HTML 파일의 출력 경로에 심볼릭 링크를 사용할 수 없습니다.")

    destination.parent.mkdir(parents=True, exist_ok=True)
    summary = "".join(f"<dt>{escape(key)}</dt><dd>{escape(value)}</dd>" for key, value in details)
    panels = []
    for section in sections:
        caption = f'<p class="caption">{escape(section.caption)}</p>' if section.caption else ""
        cards = "".join(_render_card(card, images.get(card.specimen_id)) for card in section.cards)
        content = f'<ul class="cards">{cards}</ul>' if cards else "<p>후보가 없습니다.</p>"
        panels.append(f"<section><h2>{escape(section.title)}</h2>{caption}{content}</section>")

    safe_title = escape(title)
    document = (
        '<!doctype html><html lang="ko"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<meta http-equiv="Content-Security-Policy" '
        'content="default-src \'none\'; img-src data:; style-src \'unsafe-inline\'">'
        f"<title>{safe_title}</title><style>{_STYLE}</style>"
        f"<main><header><h1>{safe_title}</h1><dl>{summary}</dl></header>"
        f'{"".join(panels)}</main></html>'
    )
    with open(destination, "x", encoding="utf-8", opener=_open_private) as handle:
        handle.write(document)
    return destination


def build_blind_photo_sections(
    cards: Mapping[str, EvidenceCard],
    *,
    deduplicate_clusters: bool = True,
    categories: Sequence[str] = (),
) -> tuple[list[Section], set[str]]:
    """Build strictly text-blind photo+ID sections (zero catalog descriptions, names, or facets)."""
    allowed_cats = {c.strip() for c in categories if c.strip()}
    cluster_members: dict[str, list[str]] = defaultdict(list)
    for sid in sorted(cards):
        card = cards[sid]
        if allowed_cats and card.category not in allowed_cats:
            continue
        cid = card.physical_cluster_id or sid
        cluster_members[cid].append(sid)

    by_category: dict[str, list[Card]] = defaultdict(list)
    selected_ids: set[str] = set()
    seen_clusters: set[str] = set()
    for sid in sorted(cards):
        card = cards[sid]
        if allowed_cats and card.category not in allowed_cats:
            continue
        if card.image_ref is None:
            continue
        cid = card.physical_cluster_id or sid
        if deduplicate_clusters:
            if cid in seen_clusters:
                continue
            seen_clusters.add(cid)
        twins = [m for m in cluster_members[cid] if m != sid]
        twin_note = f"동일 실물 ID: {', '.join(twins)}" if (deduplicate_clusters and twins) else ""
        by_category[card.category].append(
            Card(
                specimen_id=sid,
                score="",
                details=(),
                highlight=twin_note,
            )
        )
        selected_ids.add(sid)

    preferred_order = ("가전", "뷰티", "생활")
    ordered_cats = [c for c in preferred_order if c in by_category] + sorted(
        c for c in by_category if c not in preferred_order
    )
    sections = [
        Section(
            title=f"{cat} ({len(by_category[cat])}종)",
            cards=by_category[cat],
            caption="카탈로그 원문·소재명·태그 미노출 (사진 + 시편 ID 전용)",
        )
        for cat in ordered_cats
    ]
    return sections, selected_ids


def write_blind_catalog_sheet(
    out_path: Path,
    *,
    catalog_dir: Path = DEFAULT_CATALOG,
    workbook_path: Path | None = None,
    deduplicate_clusters: bool = True,
    categories: Sequence[str] = (),
) -> Path:
    """Export a 0o600 offline HTML contact sheet showing only specimen photos and IDs."""
    resolved_catalog = catalog_dir.expanduser()
    resolved_wb = (
        workbook_path.expanduser()
        if workbook_path is not None
        else discover_default_workbook(resolved_catalog)
    )
    if resolved_wb is None:
        raise FileNotFoundError(f"내장 사진 통합문서(.xlsx)를 찾을 수 없습니다: {resolved_catalog}")
    cards = load_evidence_cards(resolved_catalog, workbook_path=resolved_wb)
    sections, selected_ids = build_blind_photo_sections(
        cards,
        deduplicate_clusters=deduplicate_clusters,
        categories=categories,
    )
    images: dict[str, tuple[str, bytes]] = {}
    for sid in sorted(selected_ids):
        ref = cards[sid].image_ref
        if ref is not None:
            images[sid] = (ref.mime, read_image_bytes(resolved_wb, ref.target))
    mode_desc = "물리 중복 제거 대표 시편" if deduplicate_clusters else "전체 등록 시편"
    details = [
        ("용도", "독립 인간 질의 수집용 블라인드 사진+ID 시트 (카탈로그 원문·속성 완전 비노출)"),
        ("표시 범위", f"{mode_desc} {len(selected_ids)}종 (전체 {len(cards)}종 중)"),
        ("작성 규칙", "사진만 보고 떠오르는 감성·시각·촉감 표현 또는 수정 지시문을 본인 말로 기록"),
    ]
    return write_gallery(
        out_path,
        "CMF 블라인드 시편 시트 (사진 + ID 전용)",
        details,
        sections,
        images,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="저장소 밖 신규 HTML 출력 경로 (예: <HOME>/Desktop/CMF-private/review/blind-photo-sheet.html)",
    )
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--workbook", type=Path)
    parser.add_argument(
        "--all-specimens",
        action="store_true",
        help="물리 쌍둥이 중복 제거(182종) 대신 전체 시편(190종) 모두 출력",
    )
    parser.add_argument(
        "--category",
        action="append",
        default=[],
        help="특정 카테고리만 필터링 (반복 지정 가능: 가전, 뷰티, 생활)",
    )
    args = parser.parse_args(argv)
    try:
        written = write_blind_catalog_sheet(
            args.out,
            catalog_dir=args.catalog,
            workbook_path=args.workbook,
            deduplicate_clusters=not args.all_specimens,
            categories=tuple(args.category),
        )
    except (OSError, ValueError, FileExistsError) as exc:
        parser.exit(1, f"{exc}\n")
    print(str(written))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
