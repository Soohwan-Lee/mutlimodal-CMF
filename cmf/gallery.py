"""Create private, offline HTML contact sheets for search results."""

from base64 import b64encode
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from html import escape
import os
from pathlib import Path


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
    lines = "".join(f"<p>{escape(detail)}</p>" for detail in card.details)
    highlight = f'<p class="highlight">{escape(card.highlight)}</p>' if card.highlight else ""
    return (
        f'<li class="card">{picture}<div class="copy">'
        f"<h3>{escape(card.specimen_id)}</h3>"
        f'<p class="score">{escape(card.score)}</p>{lines}{highlight}</div></li>'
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
