"""Draw the independent fixed-quota contrasts from recalculated contrasts."""

from __future__ import annotations

import argparse
import csv
import io
import os
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

ROWS = (
    ("E1", "total", "D", "Total vs. D", 0.0),
    ("E2", "total", "U", "Total vs. U", 0.0),
    ("E3", "new", "D", "New vs. D", 0.0),
    ("E4", "persistent", "D", "Persistent vs. D", -0.5),
    ("E5", "total", "DP", "Total vs. D→P", None),
)
SOURCES = (("COCO", "COCO", "#005d8f", 3.45), ("OI", "Open Images", "#9d4b20", -3.45))
WIDTH, HEIGHT = 88 * mm, 64 * mm
INK, NOTE, GRID = "#111820", "#3c4652", "#d6dce2"


def read_intervals(contrasts: Path) -> dict[tuple[str, str], tuple[float, float, float]]:
    """Associate rows by endpoint and source, independent of CSV order."""
    data = contrasts.read_text(encoding="utf-8-sig")
    records = list(csv.DictReader(io.StringIO(data)))
    index = {(r["endpoint"], r["source"]): r for r in records}
    expected = {(e[0], s[0]) for e in ROWS for s in SOURCES}
    if index.keys() != expected or len(index) != len(records):
        raise ValueError("Unexpected or repeated source and endpoint in follow-up contrasts")
    intervals = {}
    for endpoint, measure, comparator, _, margin in ROWS:
        for source, *_ in SOURCES:
            row = index[endpoint, source]
            if (row["measure"], row["comparator"]) != (measure, comparator):
                raise ValueError(f"Wrong outcome or comparator for {endpoint} in {source}")
            if (margin is None) != (row["status"] == "DESCRIPTIVE"):
                raise ValueError(f"Unexpected testing status for {endpoint} in {source}")
            if margin is not None and float(row["margin"]) != margin:
                raise ValueError(f"Wrong test margin for {endpoint} in {source}")
            lo, mean, hi = (float(row[key]) for key in ("lower", "mean", "upper"))
            if not -0.8 <= lo <= mean <= hi <= 6.1:
                raise ValueError(f"Interval out of plotting range for {endpoint} in {source}")
            intervals[endpoint, source] = lo, mean, hi
    return intervals


def plot(contrasts: Path, output: Path, font_dir: Path) -> None:
    intervals = read_intervals(contrasts)
    for style, filename in (("Text", "arial.ttf"), ("Strong", "arialbd.ttf")):
        pdfmetrics.registerFont(TTFont(style, str(font_dir / filename)))
    c = Canvas(str(output), pagesize=(WIDTH, HEIGHT), invariant=1, initialFontName="Text")
    c.setTitle("Fixed-quota gains of D→U on independent images")
    c.setAuthor("")
    c.setCreator("plot_followup.py")

    def line(x1: float, y1: float, x2: float, y2: float, color: str, width: float) -> None:
        c.setStrokeColor(HexColor(color))
        c.setLineWidth(width)
        c.line(x1, y1, x2, y2)

    def text(x: float, y: float, label: str, size: float = 8, align: str = "left",
             color: str = INK, font: str = "Text", mask_grid: bool = False) -> None:
        c.setFont(font, size)
        if mask_grid:
            c.setFillColor(HexColor("#ffffff"))
            c.rect(x - 1, y - 0.65 * size, pdfmetrics.stringWidth(label, font, size) + 2,
                   1.3 * size, stroke=0, fill=1)
        c.setFillColor(HexColor(color))
        draw = {"left": c.drawString, "right": c.drawRightString, "center": c.drawCentredString}
        draw[align](x, y - size * 0.33, label)

    def mark(x: float, y: float, source: str, color: str) -> None:
        c.setFillColor(HexColor(color))
        if source == "COCO":
            c.circle(x, y, 1.94, stroke=0, fill=1)
        else:
            c.rect(x - 1.77, y - 1.77, 3.54, 3.54, stroke=0, fill=1)

    def interval(x1: float, x2: float, y: float, color: str) -> None:
        line(x1, y, x2, y, color, 1.0)
        for x in (x1, x2):
            line(x, y - 1.76, x, y + 1.76, color, 0.82)

    def axis(value: float) -> float:
        return 89 + 25.7 * value

    top, bottom = 161, 30
    left, right = axis(-0.8), axis(6.12)
    for x, (source, name, color, _) in zip((12, 70), SOURCES):
        mark(x, 172, source, color)
        text(x + 6, 172, name, 8.1)
    interval(152, 167, 172, NOTE)
    text(172, 172, "Individual 95% CI", 8.1)
    line(2, top, WIDTH - 2, top, GRID, 0.55)
    for tick in range(7):
        x = axis(tick)
        line(x, bottom, x, top, GRID if tick else NOTE, 0.38 if tick else 0.88)
        line(x, bottom - 2.5, x, bottom, INK, 0.6)
        text(x, 21.5, str(tick), 7.8, "center")
    line(left, bottom, right, bottom, INK, 0.65)
    text(WIDTH / 2, 7.3, "D→U gain in failures detected per 1,000 requests", 8.45, "center")
    for i, (endpoint, _, _, label, margin) in enumerate(ROWS):
        y = top - (i + 0.5) * (top - bottom) / len(ROWS)
        if margin is None:
            c.setDash(2.5, 2)
            line(2, y + 13.1, WIDTH - 2, y + 13.1, "#929da8", 0.6)
            c.setDash()
            text(63, y + 4.7, label, 8.45, "right")
            text(63, y - 5.5, "Descriptive", 7.3, "right", NOTE, "Strong")
        else:
            text(63, y, label, 8.45, "right")
        if endpoint == "E1":
            line(axis(0), y, 99, y, NOTE, 0.66)
            text(102, y, "Superiority threshold 0", 7.25, color=NOTE, mask_grid=True)
        if endpoint == "E4":
            c.setDash(2.5, 1.6)
            line(axis(margin), y - 10, axis(margin), y + 10, INK, 1.1)
            line(112, y, 125, y, INK, 1.1)
            c.setDash()
            text(129, y, "Noninferiority margin −0.5", 7.65, color=NOTE, mask_grid=True)
        for source, _, color, offset in SOURCES:
            lo, mean, hi = intervals[endpoint, source]
            interval(axis(lo), axis(hi), y + offset, color)
            mark(axis(mean), y + offset, source, color)
    c.showPage()
    c.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contrasts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--font-dir", type=Path, default=Path(os.environ.get("WINDIR", ".")) / "Fonts")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file.")
    plot(args.contrasts, args.output, args.font_dir)
