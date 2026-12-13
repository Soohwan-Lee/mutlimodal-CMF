"""Minimal drawing kit shared by the paper figures and the system diagrams.

Stdlib-only. One visual language for every SVG: white ground, hairline strokes,
one accent hue per figure, sentence-case labels, no shadows, pills or kickers.
"""

from __future__ import annotations

from collections.abc import Sequence
from html import escape

from cmf.report import _C, _FONT_SANS, _text_width

# Neutral ramp tuned for print and for GitHub light/dark (figures carry their own white ground).
K = {
    "ink": "#1d2125",
    "ink2": "#3c434b",
    "muted": "#6b737c",
    "faint": "#9aa1a9",
    "rule": "#d5d9de",
    "grid": "#eceef1",
    "box": "#c3c9d0",
    "fill": "#f6f7f8",
    "base": "#c7ccd2",  # baseline / "before" bars
    "base2": "#a9b0b8",
    "accent": _C["slate"],
    "accent_mid": "#7f9db3",
    "accent_tint": "#edf2f6",
    "green": _C["sage"],
    "green_tint": "#ecf3ee",
    "red": _C["clay"],
    "red_tint": "#f8ece8",
    "amber": _C["ochre"],
    "amber_tint": "#f7f0e2",
    "white": "#ffffff",
}

FONT = _FONT_SANS


def tw(text: str, size: float) -> float:
    return _text_width(text, size) * 0.93


def open_svg(width: float, height: float, aria: str, *, pad_bg: bool = True) -> list[str]:
    css = f"""
  text {{ font-family: {FONT}; fill: {K['ink2']}; font-variant-numeric: tabular-nums; }}
  .t-h {{ font-size: 12.5px; font-weight: 650; fill: {K['ink']}; letter-spacing: -0.005em; }}
  .t-b {{ font-size: 11px; font-weight: 500; fill: {K['ink2']}; }}
  .t-s {{ font-size: 10px; font-weight: 500; fill: {K['muted']}; }}
  .t-xs {{ font-size: 9.5px; font-weight: 500; fill: {K['faint']}; }}
  .t-v {{ font-size: 10.5px; font-weight: 600; fill: {K['ink']}; }}
  .t-panel {{ font-size: 12px; font-weight: 650; fill: {K['ink']}; }}
  .t-tick {{ font-size: 10px; font-weight: 500; fill: {K['muted']}; }}
  .t-axis {{ font-size: 10.5px; font-weight: 500; fill: {K['muted']}; }}
  .grid {{ stroke: {K['grid']}; stroke-width: 1; }}
  .axis {{ stroke: {K['box']}; stroke-width: 1; }}
"""
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width:g} {height:g}" width="{width:g}" height="{height:g}" role="img" aria-label="{escape(aria)}">',
        f"<title>{escape(aria)}</title>",
        f"<style>{css}</style>",
        "<defs>"
        f'<marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        f'<path d="M0 0.8 L10 5 L0 9.2 Z" fill="{K["ink2"]}"/></marker>'
        f'<marker id="ah-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        f'<path d="M0 0.8 L10 5 L0 9.2 Z" fill="{K["accent"]}"/></marker>'
        f'<marker id="ah-m" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        f'<path d="M0 0.8 L10 5 L0 9.2 Z" fill="{K["faint"]}"/></marker>'
        "</defs>",
    ]
    if pad_bg:
        out.append(f'<rect x="0" y="0" width="{width:g}" height="{height:g}" fill="{K["white"]}"/>')
    return out


def close(parts: list[str]) -> str:
    parts.append("</svg>")
    return "\n".join(parts)


def text(parts: list[str], x: float, y: float, s: str, cls: str = "t-b", *, anchor: str = "start", fill: str | None = None, weight: int | None = None, size: float | None = None) -> None:
    style = []
    if fill:
        style.append(f"fill:{fill}")
    if weight:
        style.append(f"font-weight:{weight}")
    if size:
        style.append(f"font-size:{size}px")
    st = f' style="{";".join(style)}"' if style else ""
    an = f' text-anchor="{anchor}"' if anchor != "start" else ""
    parts.append(f'<text class="{cls}" x="{x:.1f}" y="{y:.1f}"{an}{st}>{escape(s)}</text>')


def rect(parts: list[str], x: float, y: float, w: float, h: float, *, fill: str = "none", stroke: str | None = None, rx: float = 0, sw: float = 1, dash: str | None = None) -> None:
    sk = f' stroke="{stroke}" stroke-width="{sw:g}"' if stroke else ""
    da = f' stroke-dasharray="{dash}"' if dash else ""
    parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(0.0, w):.1f}" height="{max(0.0, h):.1f}" rx="{rx:g}" fill="{fill}"{sk}{da}/>')


def line(parts: list[str], x1: float, y1: float, x2: float, y2: float, *, stroke: str | None = None, sw: float = 1, dash: str | None = None, cls: str | None = None) -> None:
    c = f' class="{cls}"' if cls else ""
    sk = f' stroke="{stroke}" stroke-width="{sw:g}"' if stroke else ""
    da = f' stroke-dasharray="{dash}"' if dash else ""
    parts.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}"{c}{sk}{da}/>')


def arrow(parts: list[str], pts: Sequence[tuple[float, float]], *, color: str = "ink", sw: float = 1.2, dash: str | None = None, both: bool = False) -> None:
    marker = {"ink": "ah", "accent": "ah-a", "muted": "ah-m"}[color]
    stroke = {"ink": K["ink2"], "accent": K["accent"], "muted": K["faint"]}[color]
    d = " ".join(("M" if i == 0 else "L") + f" {x:.1f} {y:.1f}" for i, (x, y) in enumerate(pts))
    da = f' stroke-dasharray="{dash}"' if dash else ""
    start = f' marker-start="url(#{marker})"' if both else ""
    parts.append(f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="{sw:g}" stroke-linejoin="round"{da}{start} marker-end="url(#{marker})"/>')


def swatch(parts: list[str], x: float, y: float, color: str, label: str, *, kind: str = "box", dash: str | None = None) -> float:
    """Draw one legend entry with its baseline at y; return the x after it."""
    if kind == "box":
        rect(parts, x, y - 8.5, 10, 10, fill=color, rx=1.5)
    elif kind == "line":
        line(parts, x - 2, y - 3.5, x + 16, y - 3.5, stroke=color, sw=2, dash=dash)
        x += 6
    elif kind == "dot":
        parts.append(f'<circle cx="{x + 5:.1f}" cy="{y - 3.5:.1f}" r="4" fill="{color}"/>')
    text(parts, x + 15, y, label, "t-s", fill=K["ink2"])
    return x + 15 + tw(label, 10) + 18


def panel_label(parts: list[str], x: float, y: float, letter: str, title: str) -> None:
    text(parts, x, y, letter, "t-panel")
    text(parts, x + 14, y, title, "t-panel", weight=500, fill=K["ink2"])


def box(
    parts: list[str],
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    lines: Sequence[str] = (),
    *,
    tone: str = "plain",
    align: str = "left",
    title_size: float = 12.5,
) -> None:
    """A diagram node: hairline box, a bold title and up to a few short grey lines."""
    fill, stroke = {
        "plain": (K["white"], K["box"]),
        "soft": (K["fill"], K["rule"]),
        "accent": (K["accent_tint"], K["accent_mid"]),
        "strong": (K["accent"], K["accent"]),
        "green": (K["green_tint"], "#9fbfac"),
        "red": (K["red_tint"], "#d9a596"),
        "amber": (K["amber_tint"], "#d6b98a"),
    }[tone]
    rect(parts, x, y, w, h, fill=fill, stroke=stroke, rx=5)
    n = len(lines)
    block = 15.0 + n * 14.5
    ty = y + (h - block) / 2.0 + 11.5
    tx = x + w / 2.0 if align == "center" else x + 12
    anchor = "middle" if align == "center" else "start"
    title_fill = K["white"] if tone == "strong" else K["ink"]
    text(parts, tx, ty, title, "t-h", anchor=anchor, fill=title_fill, size=title_size)
    for i, ln in enumerate(lines):
        text(parts, tx, ty + 16.5 + i * 14.5, ln, "t-s", anchor=anchor, fill="#dfe8ef" if tone == "strong" else None)


def group(parts: list[str], x: float, y: float, w: float, h: float, label: str, *, tint: str = "fill", label_color: str | None = None) -> None:
    rect(parts, x, y, w, h, fill=K[tint], rx=8)
    text(parts, x + 12, y + 17, label, "t-s", weight=650, fill=label_color or K["muted"])


def x_ticks(parts: list[str], x0: float, w: float, y_top: float, y_bot: float, ticks: Sequence[float], lo: float, hi: float, fmt: str = "{:g}") -> None:
    for t in ticks:
        gx = x0 + w * (t - lo) / (hi - lo)
        line(parts, gx, y_top, gx, y_bot, cls="grid")
        text(parts, gx, y_bot + 14, fmt.format(t), "t-tick", anchor="middle")


def y_ticks(parts: list[str], x0: float, w: float, y0: float, h: float, ticks: Sequence[float], lo: float, hi: float, fmt: str = "{:g}") -> None:
    for t in ticks:
        gy = y0 + h * (1.0 - (t - lo) / (hi - lo))
        line(parts, x0, gy, x0 + w, gy, cls="grid")
        text(parts, x0 - 8, gy + 3.5, fmt.format(t), "t-tick", anchor="end")
