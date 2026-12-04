#!/usr/bin/env python3
"""Generate the figures used by the README (and the PyPI description).

Three assets, all written to ``docs/assets``:

* ``how-it-works.svg`` - the pipeline, drawn as SVG (no dependencies).
* ``speed-4k.svg`` - the six headline rows, plotted from
  ``docs/benchmarks/results.md`` as an SVG (no dependencies).
* ``seam-before-after.jpg`` - one real car cut by a tile seam, standard tiled
  NMS on the left and EASI on the right. Needs the benchmark photo and weights
  in ``bench_runs/assets`` plus the ``ultralytics`` and ``supervision`` extras;
  without them the committed JPEG is kept as is. The same run writes
  ``seam-fusion-card.webp`` (the README animation) and
  ``seam-fusion-floating.webp`` / ``.gif`` (a smooth animation of that case: frame, slicing
  grid, zoom, tiles, pieces, fused box) and ``seam-fusion-floating-2.webp`` / ``.gif`` (the
  same story on a car in a second photo, ``bench_runs/assets/second_photos``).
* ``accuracy-modes.svg`` - AP of the opt-in accuracy modes (the ``LADDER`` constants,
  copied from the release-run JSON files named next to them).

* ``pr-curves.svg`` - precision-recall curves on VisDrone test-dev (``PR_CURVES``; points from
  ``docs/benchmarks/pr-curves-test-dev.json``, written by ``benchmarks/pr_curves.py``).
* ``wrong-boxes.svg`` - wrong boxes per 100 correct ones at the default's recall (``WRONG_ROWS``;
  counts from ``docs/benchmarks/pr-curves-{test-dev,val}.json``).

* ``overlap-ap.svg`` - AP against tile overlap for the fine-tuned yolo11s (``OVERLAP_LINES``;
  numbers from ``docs/benchmarks/overlap-study/*.json``, written by
  ``benchmarks/overlap_study.py``).

* ``social-preview.jpg`` / ``-dark.jpg`` - the repository's link preview (needs Chrome to draw it).

The table printed by ``--table`` is the six-row table used in the README. Every
number comes from the generated results page, never from this script.

    python3 scripts/make_readme_assets.py            # all figures
    python3 scripts/make_readme_assets.py --table    # markdown table only
"""

from __future__ import annotations

import argparse
import functools
import math
import os
import shutil
import sys
from pathlib import Path


def _find_chrome() -> Path | None:
    """Locate a Chrome/Chromium binary from ``CHROME_BIN`` or ``PATH``."""
    candidates = [os.environ.get("CHROME_BIN")] + [
        shutil.which(name) for name in ("google-chrome", "chromium", "chromium-browser")
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return Path(candidate)
    return None


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs" / "benchmarks" / "results.md"
ASSETS = ROOT / "docs" / "assets"
CHROME = _find_chrome()
PHOTO = ROOT / "bench_runs" / "assets" / "dodger_lot_4000.jpg"
CREDIT = "Photo: Tyrone Madera, Wikimedia Commons, CC BY-SA 4.0; crop and boxes added."
# second photo (Wikimedia Commons, CC BY-SA 4.0): Miami traffic jam on I-95, by B137
PHOTO_2 = ROOT / "bench_runs" / "assets" / "second_photos" / "miami_i95" / "miami_i95.jpg"
WEIGHTS = ROOT / "bench_runs" / "assets" / "yolo11n.pt"

BG = "#fcfcfb"
INK = "#0b0b0b"
MUTED = "#52514e"
GRID = "#e4e3df"
BLUE = "#1f4fd8"  # EASI: one flat colour in every figure
LIGHT_BLUE = "#8ea9ee"  # the lighter shade of it (a second measure, a single option)
LAVENDER = "#edf1fa"  # the highlighted card or row (a pale tint of the blue)
BORDER = "#dcdbd6"
CARD = "#ffffff"
SEAM = "#ffd600"  # tile seams, in every figure
BAD = "#e5484d"  # pieces cut by a tile edge
GOOD = "#12a150"  # the fused box
TINT_BAD = "#fdecec"
TINT_GOOD = "#e6f6ed"
TINT_BLUE = "#e8f0fb"
COLORS = {
    "EASI": BLUE,
    "supervision": "#eb6834",
    "obss/sahi": "#1baf7a",
    "Ultralytics tile": "#eda100",
}


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size / 1024:.0f} KB)")


# --------------------------------------------------------------------------- table


def headline_rows() -> tuple[list[str], list[list[str]]]:
    """Return the header and the six headline rows of the generated results page."""
    text = RESULTS.read_text(encoding="utf-8")
    start = text.index("## Headline")
    end = text.index("## Methods")
    lines = [line.strip() for line in text[start:end].splitlines() if line.startswith("|")]
    cells = [[cell.strip() for cell in line.strip("|").split("|")] for line in lines]
    return cells[0], cells[2:]  # skip the markdown separator (cells[1])


def table_markdown() -> str:
    header, rows = headline_rows()
    out = [
        "| " + " | ".join(header) + " |",
        "|---|" + "---:|" * (len(header) - 1),
    ]
    out += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(out)


# -------------------------------------------------------------------------- diagram


FRAME_W, FRAME_H, TILE, STEP = 3840, 2160, 640, 512  # 4K frame, 640 px tiles, 20% overlap
BUS = (1440, 770, 1760, 860)  # longer than the overlap, across the seam of tiles 3 and 4


def _tile_starts(length: int) -> list[int]:
    """Tile offsets along one axis, the last one moved back to the frame edge (the grid of
    ``easi.calculate_slice_grid``)."""
    starts = list(range(0, length - TILE, STEP))
    return [*starts, length - TILE]


def _scene_cars() -> list[tuple[int, int, int, int, str]]:
    """Cars of the drawn aerial scene, in frame pixels: (x1, y1, x2, y2, colour). Only the bus
    crosses a tile overlap inside the row of tiles the diagram shows."""
    paint = ("#f8fafc", "#334155", "#c2410c", "#f8fafc", "#64748b", "#0f766e", "#f8fafc")
    lanes = {  # lane centre -> car centres along the road
        685: (170, 400, 780, 1300, 1840, 2340, 2880, 3360, 3650),
        815: (250, 860, 1900, 2420, 3440),
        945: (130, 780, 1240, 1780, 2270, 2830, 3300, 3700),
        1075: (330, 800, 1380, 1900, 2380, 2900, 3550),
    }
    cars = []
    for y, centres in lanes.items():
        for x in centres:
            cars.append((x - 75, y - 33, x + 75, y + 33))
    for x, centres in {2775: (170, 400, 1330, 1760), 2885: (90, 330, 1480, 2020)}.items():
        for y in centres:
            cars.append((x - 33, y - 75, x + 33, y + 75))
    for row in (1520, 1860):  # car park
        for i in range(13):
            if (i * 7 + row) % 5:
                cars.append((330 + i * 110, row, 396 + i * 110, row + 150))
    return [(*car, paint[(i * 3) % len(paint)]) for i, car in enumerate(cars)]


def _svg_vehicle(x1: int, y1: int, x2: int, y2: int, fill: str) -> str:
    """One vehicle seen from above: body, roof and two windows along its long side."""
    w, h = x2 - x1, y2 - y1
    out = (
        f'<rect x="{x1 + 5}" y="{y1 + 8}" width="{w}" height="{h}" rx="18" fill="#0f172a" '
        f'fill-opacity="0.22"/>'
        f'<rect x="{x1}" y="{y1}" width="{w}" height="{h}" rx="18" fill="{fill}"/>'
    )
    glass = "#1e293b" if fill != "#334155" else "#94a3b8"
    if w >= h:
        parts = ((0.2, 0.12), (0.7, 0.13))
        rects = [(x1 + int(w * f), y1 + 9, int(w * s), h - 18) for f, s in parts]
    else:
        parts = ((0.2, 0.12), (0.7, 0.13))
        rects = [(x1 + 9, y1 + int(h * f), w - 18, int(h * s)) for f, s in parts]
    for x, y, rw, rh in rects:
        out += (
            f'<rect x="{x}" y="{y}" width="{rw}" height="{rh}" rx="6" fill="{glass}" '
            f'fill-opacity="0.75"/>'
        )
    return out


def _svg_bus(box=BUS, fill: str = "#f8fafc", hatch: str = "#cbd5e1", at=(40, 130, 210)) -> str:
    x1, y1, x2, y2 = box
    out = (
        f'<rect x="{x1 + 6}" y="{y1 + 10}" width="{x2 - x1}" height="{y2 - y1}" rx="16" '
        f'fill="#0f172a" fill-opacity="0.25"/>'
        f'<rect x="{x1}" y="{y1}" width="{x2 - x1}" height="{y2 - y1}" rx="16" fill="{fill}"/>'
        f'<rect x="{x2 - 34}" y="{y1 + 10}" width="22" height="{y2 - y1 - 20}" rx="6" '
        f'fill="#1e293b" fill-opacity="0.8"/>'
    )
    for x in (x1 + dx for dx in at):  # roof hatches
        out += (
            f'<rect x="{x}" y="{y1 + 24}" width="52" height="{y2 - y1 - 48}" rx="6" '
            f'fill="{hatch}"/>'
        )
    return out


def _svg_scene() -> str:
    """The aerial scene every panel reuses, in frame pixels."""
    out = [f'<rect width="{FRAME_W}" height="{FRAME_H}" fill="#dfe8dc"/>']
    for x, y, w, h in (  # buildings
        (120, 90, 520, 340), (760, 60, 380, 400), (1330, 110, 620, 300), (2120, 70, 430, 380),
        (3120, 90, 580, 360), (1980, 1330, 520, 300), (1980, 1720, 520, 330),
        (3130, 1320, 560, 700),
    ):  # fmt: skip
        out.append(
            f'<rect x="{x + 18}" y="{y + 24}" width="{w}" height="{h}" rx="16" fill="#0f172a" '
            f'fill-opacity="0.12"/>'
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="16" fill="#f1f0ec"/>'
            f'<rect x="{x + 30}" y="{y + 30}" width="{w - 60}" height="{h - 60}" rx="8" '
            f'fill="#e2e0d9"/>'
        )
    out.append('<rect x="250" y="1440" width="1560" height="640" rx="24" fill="#b9c0ca"/>')
    for row in (1500, 1840):  # parking bays
        for i in range(14):
            x = 308 + i * 110
            out.append(f'<rect x="{x}" y="{row}" width="6" height="190" fill="#ffffff"/>')
    out.append(
        f'<rect y="620" width="{FRAME_W}" height="520" fill="#aab2bf"/>'
        f'<rect x="2700" width="260" height="{FRAME_H}" fill="#aab2bf"/>'
    )
    lane = 'stroke="#ffffff" stroke-width="9" stroke-dasharray="70 60"'
    for y in (750, 1010):
        out.append(f'<path d="M0 {y}H2690M2970 {y}H{FRAME_W}" {lane}/>')
    out.append(
        '<path d="M0 874H2690M2970 874H3840M0 888H2690M2970 888H3840" stroke="#facc15" '
        'stroke-width="7"/>'
        f'<path d="M2830 0V610M2830 1150V{FRAME_H}" {lane}/>'
    )
    for i in range(30):  # trees
        x = 60 + i * 128
        for y, keep in ((555, i % 4), (1215, i % 3)):
            if keep and not 2620 < x < 3040:
                r = 34 + (i * 5) % 14
                out.append(
                    f'<circle cx="{x}" cy="{y}" r="{r}" fill="#8fb58a"/>'
                    f'<circle cx="{x - 9}" cy="{y - 10}" r="{r // 2}" fill="#a8c9a2"/>'
                )
    out.extend(_svg_vehicle(*car) for car in _scene_cars())
    out.append(_svg_bus())
    return "".join(out)


def diagram_svg() -> str:
    """The three steps on one drawn 4K scene. Every panel is a view of that scene in frame
    pixels, so tiles, overlap and objects keep their true proportions."""
    blue, orange, seam, bad, good = COLORS["EASI"], TILE_COLORS[1], SEAM, BAD, GOOD
    font = "system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
    xs, card_w, card_y, card_h = (36, 420, 804), 360, 92, 318
    pic_w, pic_h, pic_y = 320, 180, card_y + 64
    cols, rows = _tile_starts(FRAME_W), _tile_starts(FRAME_H)
    row_y, tile_a, tile_b = rows[1], cols[2], cols[3]
    shared = (tile_b, tile_a + TILE)  # the overlap strip of the two tiles

    def view(x, y, w, h, box, extra="", radius=8, name="v"):
        """A window of the scene: ``box`` (frame pixels) shown at x, y, w, h (slice to fit)."""
        clip = (
            f'<clipPath id="{name}"><rect x="{x}" y="{y}" width="{w}" height="{h}" '
            f'rx="{radius}"/></clipPath>'
        )
        return (
            f'{clip}<g clip-path="url(#{name})"><svg x="{x}" y="{y}" width="{w}" height="{h}" '
            f'viewBox="{box[0]} {box[1]} {box[2]} {box[3]}">'
            f'<use href="#scene"/>{extra}</svg></g>'
        )

    def rect(x1, y1, x2, y2, color, width, rx=4, fill="none", more=""):
        return (
            f'<rect x="{x1}" y="{y1}" width="{x2 - x1}" height="{y2 - y1}" rx="{rx}" '
            f'fill="{fill}" stroke="{color}" stroke-width="{width}" {more}/>'
        )

    def pill(x, y, text, color, w):
        return (
            f'<rect x="{x}" y="{y}" width="{w}" height="22" rx="7" fill="{color}"/>'
            f'<text x="{x + w / 2}" y="{y + 15.5}" font-size="13" font-weight="700" '
            f'fill="#ffffff" text-anchor="middle">{text}</text>'
        )

    cards = []
    for index, (x, title, line1, line2) in enumerate(
        (
            (xs[0], "Slice on the device", "4K frame: 32 tiles of 640 px", "20% overlap (128 px)"),
            (xs[1], "Detect in batches", "Batch 2 of 4, 8 tiles per call", "Boxes stay per tile"),
            (
                xs[2],
                "Fuse across seams",
                "2 cut pieces become 1 box",
                "Only if one continues the other",
            ),
        ),
        start=1,
    ):
        cards.append(
            f'<rect x="{x}" y="{card_y}" width="{card_w}" height="{card_h}" rx="16" '
            f'fill="{LAVENDER if index == 3 else CARD}" stroke="{BORDER}"/>'
            f'<circle cx="{x + 36}" cy="{card_y + 34}" r="16" fill="url(#hot)"/>'
            f'<text x="{x + 36}" y="{card_y + 40}" font-size="17" font-weight="700" '
            f'fill="#ffffff" text-anchor="middle">{index}</text>'
            f'<text x="{x + 62}" y="{card_y + 41}" font-size="20" font-weight="700" '
            f'fill="{INK}">{title}</text>'
            f'<text x="{x + 20}" y="{card_y + 276}" font-size="17" font-weight="600" '
            f'fill="{INK}">{line1}</text>'
            f'<text x="{x + 20}" y="{card_y + 300}" font-size="16" fill="{MUTED}">{line2}</text>'
        )
    chevrons = "".join(
        f'<circle cx="{x + card_w + 12}" cy="{card_y + card_h / 2}" r="17" fill="url(#hot)"/>'
        f'<path d="M{x + card_w + 8} {card_y + card_h / 2 - 7}l7 7l-7 7" fill="none" '
        f'stroke="#ffffff" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>'
        for x in xs[:2]
    )

    # 1. the whole frame with the real grid: overlaps shaded, the two tiles of the seam outlined
    grid = [
        f'<rect x="{x}" width="{TILE - (x - prev)}" height="{FRAME_H}" fill="{seam}" '
        f'fill-opacity="0.26"/>'
        for prev, x in zip(cols, cols[1:], strict=False)
    ]
    grid += [
        f'<rect y="{y}" width="{FRAME_W}" height="{TILE - (y - prev)}" fill="{seam}" '
        f'fill-opacity="0.26"/>'
        for prev, y in zip(rows, rows[1:], strict=False)
    ]
    grid += [
        rect(x, y, x + TILE, y + TILE, "#ffffff", 9, rx=0, more='stroke-opacity="0.9"')
        for y in rows
        for x in cols
    ]
    grid.append(rect(tile_a, row_y, tile_a + TILE, row_y + TILE, blue, 30, rx=0))
    grid.append(rect(tile_b, row_y, tile_b + TILE, row_y + TILE, orange, 30, rx=0))
    slice_panel = view(
        xs[0] + 20, pic_y, pic_w, pic_h, (0, 0, FRAME_W, FRAME_H), "".join(grid), name="p1"
    )

    # 2. the second row of tiles as one batch, each with the boxes its tile alone would give
    size, gap = 74, 8
    detect_panel = []
    objects = [car[:4] for car in _scene_cars()] + [BUS]
    for i, x in enumerate(cols):
        px = xs[1] + 20 + (i % 4) * (size + gap)
        py = pic_y + 12 + (i // 4) * (size + gap)
        marks = []
        for ox1, oy1, ox2, oy2 in objects:
            cut = (max(ox1, x), max(oy1, row_y), min(ox2, x + TILE), min(oy2, row_y + TILE))
            if cut[2] <= cut[0] or cut[3] <= cut[1]:
                continue
            color = blue if cut == (ox1, oy1, ox2, oy2) else bad
            marks.append(rect(*cut, color, 14 if color == blue else 22, rx=8))
        outline = {2: blue, 3: orange}.get(i, BORDER)
        detect_panel.append(
            view(px, py, size, size, (x, row_y, TILE, TILE), "".join(marks), 6, f"t{i}")
            + rect(px, py, px + size, py + size, outline, 3 if i in (2, 3) else 1, rx=6)
        )

    # 3. the same seam enlarged: the two pieces above, the fused box below
    x1, y1, x2, y2 = BUS
    strip_h = 86
    box = (1600 - 320, 815 - 86, 640, 172)
    band = (
        f'<rect x="{shared[0]}" y="0" width="{shared[1] - shared[0]}" height="{FRAME_H}" '
        f'fill="{seam}" fill-opacity="0.42"/>'
        f'<path d="M{shared[1]} 0V{FRAME_H}" stroke="{blue}" stroke-width="5"/>'
        f'<path d="M{shared[0]} 0V{FRAME_H}" stroke="{orange}" stroke-width="5"/>'
    )
    halves = rect(x1 - 4, y1 - 6, shared[1], y2 + 6, bad, 7) + rect(
        shared[0], y1 - 14, x2 + 4, y2 + 14, bad, 7
    )
    fused = rect(x1 - 6, y1 - 8, x2 + 6, y2 + 8, good, 9)
    fx = xs[2] + 20
    fuse_panel = (
        view(fx, pic_y, pic_w, strip_h, box, band + halves, name="f1")
        + view(fx, pic_y + strip_h + 8, pic_w, strip_h, box, band + fused, name="f2")
        + pill(fx + 6, pic_y + 6, "2 pieces", bad, 70)
        + pill(fx + 6, pic_y + strip_h + 14, "1 box", good, 52)
    )

    legend_y, cursor, legend = 444, 36, []
    for kind, color, text in (
        ("box", blue, "Tile A"),
        ("box", orange, "Tile B"),
        ("fill", seam, "Tile overlap"),
        ("box", bad, "Object cut by a tile edge"),
        ("box", good, "Fused box"),
    ):
        style = (
            f'fill="{color}" fill-opacity="0.6"'
            if kind == "fill"
            else f'fill="none" stroke="{color}" stroke-width="3"'
        )
        legend.append(
            f'<rect x="{cursor + 2}" y="{legend_y - 12}" width="20" height="14" rx="3" {style}/>'
            f'<text x="{cursor + 32}" y="{legend_y}" font-size="16" fill="{MUTED}">{text}</text>'
        )
        cursor += 32 + int(len(text) * 7.4) + 34

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="474" \
viewBox="0 0 1200 474" role="img" aria-label="EASI pipeline: slice the frame into overlapping \
tiles on the device, run the detector on batches of tiles, fuse boxes across tile seams">
<defs>
<linearGradient id="hot"><stop offset="0" stop-color="#1f4fd8"/>\
<stop offset="1" stop-color="#1f4fd8"/></linearGradient>
<linearGradient id="best"><stop offset="0" stop-color="#1f4fd8"/>\
<stop offset="1" stop-color="#1f4fd8"/></linearGradient>
<g id="scene">{_svg_scene()}</g></defs>
<rect x="0.5" y="0.5" width="1199" height="473" rx="18" fill="{BG}" stroke="{BORDER}"/>
<g font-family="{font}">
<rect x="36" y="32" width="74" height="32" rx="9" fill="url(#hot)"/>
<text x="73" y="54" font-size="17" font-weight="800" fill="#ffffff" text-anchor="middle">EASI</text>
<text x="128" y="58" font-size="28" font-weight="800" fill="{INK}">How it works</text>
{"".join(cards)}
{slice_panel}
{"".join(detect_panel)}
{fuse_panel}
{chevrons}
{"".join(legend)}
</g>
</svg>
"""


def _svg_side_car(x: int, y: int, w: int, body: str) -> str:
    """A car seen from the side, ``w`` wide, its wheels standing on ``y`` (scaled as a whole)."""
    return (
        f'<g transform="translate({x} {y}) scale({w / 360:.4f})">'
        f'<ellipse cx="180" cy="0" rx="186" ry="12" fill="#0f172a" fill-opacity="0.16"/>'
        f'<path d="M6 -28V-62Q8 -84 40 -90L84 -96L128 -142Q136 -150 150 -150H232Q246 -150 254 -140'
        f'L292 -98L334 -88Q354 -82 354 -60V-28Q354 -18 344 -18H16Q6 -18 6 -28Z" fill="{body}"/>'
        f'<path d="M106 -98L140 -134Q143 -137 148 -137H182V-98ZM194 -137H228Q234 -137 238 -132'
        f'L268 -98H194Z" fill="#dbe6f3"/>'
        f'<rect x="338" y="-74" width="16" height="14" rx="5" fill="#fde68a"/>'
        f'<rect x="6" y="-74" width="14" height="14" rx="5" fill="#f87171"/>'
        + "".join(
            f'<circle cx="{cx}" cy="-28" r="30" fill="#1e293b"/>'
            f'<circle cx="{cx}" cy="-28" r="14" fill="#cbd5e1"/>'
            for cx in (86, 274)
        )
        + "</g>"
    )


def diagram_cards_svg() -> str:
    """The four-card version of the pipeline figure. The frame is exactly 3 x 2 tiles of
    640 px with 20% overlap (1664 x 1152 px), so every tile is visibly a part of it and every
    panel shows the same scene to scale, seen from above as in ``diagram_svg``. The bus is cut
    by tiles A and B of the lower row. Each card has an upper
    picture, a connector and a lower picture: what goes in and what comes out."""
    blue, orange, seam, bad, good = COLORS["EASI"], TILE_COLORS[1], SEAM, BAD, GOOD
    font = "system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
    width, height = 2 * STEP + TILE, STEP + TILE
    xs, card_w, card_y, card_h = (36, 324, 612, 900), 264, 122, 466
    pic_w, inset = 228, 18
    pic_h = pic_w * height / width
    top = card_y + 72
    low = top + pic_h + 36  # the lower picture
    end = low + 140
    car = (330, 816, 778, 944)  # the bus, wider than the 128 px overlap (512 to 640)

    # the street in a flat 3D look: every object is a block, a lit top face over a darker front
    # face and a soft shadow, all straight-on so the tile crops stay rectangles
    def block(x1, y1, x2, y2, e, top, front, rx=14):
        """Footprint ``(x1, y1, x2, y2)`` raised by ``e``: its top face sits ``e`` higher."""
        w, h = x2 - x1, y2 - y1
        return (
            f'<rect x="{x1 + e * 0.5:.0f}" y="{y1 + 10}" width="{w}" height="{h}" rx="{rx}" '
            f'fill="#1e293b" fill-opacity="0.13"/>'
            f'<rect x="{x1}" y="{y1 - e}" width="{w}" height="{h + e}" rx="{rx}" fill="{front}"/>'
            f'<rect x="{x1}" y="{y1 - e}" width="{w}" height="{h}" rx="{rx}" fill="{top}"/>'
            f'<rect x="{x1 + 3}" y="{y1 - e + 3}" width="{w - 6}" height="{h - 6}" rx="{rx - 3}" '
            f'fill="none" stroke="#ffffff" stroke-opacity="0.55" stroke-width="3"/>'
        )

    def glass(x1, y1, x2, y2, e, color):
        """Windscreen, roof and rear window on the top face of a vehicle's block."""
        w, h = x2 - x1, y2 - y1
        out = ""
        for f, size in ((0.16, 0.16), (0.68, 0.15)):
            out += (
                f'<rect x="{x1 + w * f:.0f}" y="{y1 - e + 9}" width="{w * size:.0f}" '
                f'height="{h - 18}" rx="6" fill="{color}" fill-opacity="0.8"/>'
            )
        return out

    ground, curb, asphalt = "#eef1f6", "#e1e6ef", "#cdd5e1"
    scene = (
        f'<rect width="{width}" height="{height}" fill="{ground}"/>'
        f'<rect y="548" width="{width}" height="92" fill="{curb}"/>'
        f'<rect y="964" width="{width}" height="188" fill="{curb}"/>'
        f'<rect y="640" width="{width}" height="324" fill="{asphalt}"/>'
        f'<path d="M0 640H{width}M0 964H{width}" stroke="#b6c0d0" stroke-width="6"/>'
        f'<path d="M0 800H{width}" stroke="#ffffff" stroke-width="11" stroke-dasharray="76 60"/>'
    )
    for x in range(1500, 1640, 36):  # a crossing at the right edge, away from the seam
        scene += (
            f'<rect x="{x}" y="656" width="18" height="292" fill="#ffffff" fill-opacity="0.85"/>'
        )
    houses = (  # footprint x1, x2; height of the block
        (50, 400, 300), (450, 770, 200), (820, 1250, 340), (1300, 1480, 240), (1530, 1650, 150),
    )  # fmt: skip
    for x1, x2, e in houses:
        scene += block(x1, 420, x2, 540, e, "#f7f9fd", "#b9c6dc", rx=10)
        scene += "".join(
            f'<rect x="{x}" y="{420 - e + 26 + 56 * row}" width="38" height="26" rx="5" '
            f'fill="#e6edf9"/>'
            for row in range((e - 50) // 56)
            for x in range(x1 + 30, x2 - 60, 64)
        )
    for cx, cy, r in ((170, 1048, 46), (720, 1060, 40), (1240, 1050, 44)):  # three trees
        scene += (
            f'<ellipse cx="{cx + r * 0.5:.0f}" cy="{cy + 34}" rx="{r}" ry="{r * 0.34:.0f}" '
            f'fill="#1e293b" fill-opacity="0.13"/>'
            f'<rect x="{cx - 7}" y="{cy}" width="14" height="38" rx="5" fill="#9aa6b8"/>'
            f'<circle cx="{cx}" cy="{cy - 8}" r="{r}" fill="#86b79a"/>'
            f'<circle cx="{cx - r * 0.28:.0f}" cy="{cy - 8 - r * 0.3:.0f}" r="{r * 0.5:.0f}" '
            f'fill="#a9d0b8"/>'
        )
    lift = 30  # how far a car's top face stands above its footprint
    cars = (
        (40, 668, 250, 768, "#ffffff", "#c3ccdb"), (30, 830, 240, 930, "#8d9bb0", "#667690"),
        (868, 668, 1014, 768, "#8d9bb0", "#667690"), (868, 830, 1014, 930, "#ffffff", "#c3ccdb"),
        (1200, 668, 1400, 768, "#ffffff", "#c3ccdb"), (1260, 830, 1460, 930, "#8d9bb0", "#667690"),
    )  # fmt: skip
    others = tuple((x1, y1 - lift, x2, y2) for x1, y1, x2, y2, _, _ in cars)  # as drawn
    for x1, y1, x2, y2, tone, side in cars:
        scene += block(x1, y1, x2, y2, lift, tone, side, rx=18)
        scene += glass(x1, y1, x2, y2, lift, "#2b3a52")
    bus_lift = 44
    scene += block(*car, bus_lift, "#4a5b78", "#2f3c53", rx=16)
    for k in range(4):  # roof hatches of the bus
        scene += (
            f'<rect x="{car[0] + 40 + k * 93}" y="{car[1] - bus_lift + 22}" width="52" '
            f'height="{car[3] - car[1] - 44}" rx="6" fill="#d9e2f1"/>'
        )
    car = (car[0], car[1] - bus_lift, car[2], car[3])  # the bus as drawn, for the boxes

    clips = 0

    def view(x, y, w, box, extra="", color=BORDER, stroke=1.5):
        nonlocal clips
        clips += 1
        h = w * box[3] / box[2]
        frame = f'x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}"'
        return (
            f'<clipPath id="c{clips}"><rect {frame} rx="10"/></clipPath>'
            f'<g clip-path="url(#c{clips})"><svg {frame} '
            f'viewBox="{box[0]} {box[1]} {box[2]} {box[3]}"><use href="#cards-scene"/>{extra}'
            f'</svg></g><rect {frame} rx="10" fill="none" stroke="{color}" '
            f'stroke-width="{stroke}"/>'
        )

    def rect(box, color, stroke, more=""):
        return (
            f'<rect x="{box[0]}" y="{box[1]}" width="{box[2] - box[0]}" '
            f'height="{box[3] - box[1]}" rx="8" fill="none" stroke="{color}" '
            f'stroke-width="{stroke}" {more}/>'
        )

    def tag(x, y, letter, color):
        return (
            f'<rect x="{x}" y="{y:.1f}" width="26" height="24" rx="7" fill="{color}"/>'
            f'<text x="{x + 13}" y="{y + 17.5:.1f}" font-size="15" font-weight="800" '
            f'fill="#ffffff" text-anchor="middle">{letter}</text>'
        )

    def down(x, y):
        return (
            f'<path d="M{x - 9} {y - 4:.1f}l9 9l9 -9" fill="none" stroke="{blue}" '
            f'stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>'
        )

    cards = ""
    for i, (x, title, note, pill) in enumerate(
        (
            (xs[0], "Frame", "Full resolution, any size", ""),
            (xs[1], "Slice", "640 px tiles, 20% overlap", ""),
            (xs[2], "Detect", "Tiles run in batches", ""),
            (xs[3], "Fuse", "One box per object", ""),
        ),
        start=1,
    ):
        last = i == 4
        cards += (
            f'<rect x="{x}" y="{card_y}" width="{card_w}" height="{card_h}" rx="18" '
            f'fill="{LAVENDER if last else CARD}" stroke="{"#c9d6f2" if last else BORDER}" '
            f'filter="url(#soft)"/>'
            f'<circle cx="{x + 36}" cy="{card_y + 36}" r="18" '
            f'fill="url(#{"best" if last else "hot"})"/>'
            f'<text x="{x + 36}" y="{card_y + 43}" font-size="19" font-weight="800" '
            f'fill="#ffffff" text-anchor="middle">{i}</text>'
            f'<text x="{x + 66}" y="{card_y + 44}" font-size="23" font-weight="800" '
            f'fill="{INK}">{title}</text>'
            f'<text x="{x + card_w / 2}" y="{card_y + card_h - 22}" font-size="18" '
            f'font-weight="600" fill="{MUTED}" text-anchor="middle">{note}</text>'
        )
        if pill:
            w = 24 + len(pill) * 9
            cards += (
                f'<rect x="{x + card_w - inset - w}" y="{card_y + 23}" width="{w}" height="26" '
                f'rx="13" fill="{"#ffffff" if last else "#e8f0fb"}"/>'
                f'<text x="{x + card_w - inset - w / 2}" y="{card_y + 41}" font-size="14" '
                f'font-weight="700" fill="{BLUE}" '
                f'text-anchor="middle">{pill}</text>'
            )
    mid = (top + end) / 2
    arrows = "".join(
        f'<circle cx="{x + card_w + 12}" cy="{mid:.1f}" r="17" fill="url(#hot)" '
        f'stroke="{BG}" stroke-width="3"/>'
        f'<path d="M{x + card_w + 9} {mid - 7:.1f}l7 7l-7 7" fill="none" stroke="#ffffff" '
        f'stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>'
        for x in xs[:3]
    )
    full = (0, 0, width, height)

    # 1: the frame alone, level with the arrows
    part1 = view(xs[0] + inset, mid - pic_h / 2, pic_w, full)
    zoom = (254, 740, 600, 280)  # the bus, for step 4

    grid = [(row, col) for row in range(2) for col in range(3)]
    plain = "#8e9bb3"
    look = {(1, 0): (blue, "A"), (1, 1): (orange, "B")}  # the two tiles that cut the bus

    def tiles(x0, y0, size, gap, shade):
        out = ""
        for row, col in grid:
            color, letter = look.get((row, col), (plain, ""))
            px, py = x0 + col * (size + gap), y0 + row * (size + gap)
            box = (col * STEP, row * STEP, TILE, TILE)
            out += view(px, py, size, box, shade, color, 3 if letter else 1.5)
            if letter:  # in the bottom corner the bus leaves free
                bx, by = px + (4 if letter == "A" else size - 21), py + size - 18
                out += (
                    f'<rect x="{bx}" y="{by:.1f}" width="17" height="16" rx="5" fill="{color}"/>'
                    f'<text x="{bx + 8.5}" y="{by + 12:.1f}" font-size="11" font-weight="800" '
                    f'fill="#ffffff" text-anchor="middle">{letter}</text>'
                )
        return out

    # 2: the tile grid on the frame, then the six tiles pulled apart
    x = xs[1] + inset
    over = "".join(
        f'<rect x="{c}" width="{TILE - STEP}" height="{height}" fill="{seam}" fill-opacity="0.45"/>'
        for c in (STEP, 2 * STEP)
    ) + (
        f'<rect y="{STEP}" width="{width}" height="{TILE - STEP}" fill="{seam}" '
        f'fill-opacity="0.45"/>'
    )
    edges = rect((8, STEP, TILE, height - 8), blue, 16) + rect(
        (STEP, STEP, STEP + TILE, height - 8), orange, 16
    )
    part2 = (
        view(x, top, pic_w, full, over + edges)
        + down(x + pic_w / 2, low - 18)
        + tiles(x + (pic_w - 214) / 2, low, 66, 8, shade=over)
    )

    # 3: tiles A and B go through the detector; each tile gets its own boxes
    x = xs[2] + inset
    size, space = 106, 39
    centre = x + pic_w / 2
    chip_w, chip_h = 150, 44
    chip_y, chip_x = top + size + space, centre - chip_w / 2
    out_y = chip_y + chip_h + space

    def boxes(row, col):
        x0, y0 = col * STEP, row * STEP
        marks = "".join(
            rect(b, good, 14)
            for b in others
            if x0 <= b[0] and b[2] <= x0 + TILE and y0 <= b[1] and b[3] <= y0 + TILE
        )
        left, right = max(car[0] - 22, x0 + 14), min(car[2] + 22, x0 + TILE - 14)
        cut = (left, car[1] - 12, right, car[3] + 12)
        marks += rect(cut, bad, 18, 'stroke-dasharray="44 24"')
        return marks

    def pair(y, marks=None):
        out = ""
        for (row, col), (color, letter) in look.items():
            px = x if letter == "A" else x + pic_w - size
            extra = marks(row, col) if marks else ""
            out += view(px, y, size, (col * STEP, row * STEP, TILE, TILE), extra, color, 3)
            out += tag(px + (6 if letter == "A" else size - 32), y + size - 30, letter, color)
        return out

    part3 = pair(top)
    for i in range(5):  # the chip's pins
        py = chip_y + 6 + i * 8
        part3 += (
            f'<path d="M{chip_x - 7} {py:.1f}h7M{chip_x + chip_w} {py:.1f}h7" '
            f'stroke="{plain}" stroke-width="3" stroke-linecap="round"/>'
        )
    part3 += (
        f'<rect x="{chip_x}" y="{chip_y:.1f}" width="{chip_w}" height="{chip_h}" rx="12" '
        f'fill="url(#best)"/><text x="{centre}" y="{chip_y + chip_h / 2 + 6:.1f}" '
        f'font-size="19" font-weight="800" fill="#ffffff" text-anchor="middle">Detector</text>'
        + down(centre, top + size + space / 2 - 1)
        + down(centre, chip_y + chip_h + space / 2 - 1)
        + pair(out_y, boxes)
    )

    # 4: the two cut pieces, then the bus in one box
    x = xs[3] + inset
    piece_w, piece = 106, (350, 460)
    piece_y0 = (car[1] + car[3] - piece[1]) // 2
    dash = 'stroke-dasharray="24 14"'
    part4 = ""
    for px, x0, b, color, letter in (
        (x, TILE - piece[0], (car[0] - 14, car[1] - 14, TILE - 8, car[3] + 14), blue, "A"),
        (x + pic_w - piece_w, STEP, (STEP + 8, car[1] - 14, car[2] + 14, car[3] + 14), orange, "B"),
    ):
        part4 += view(
            px, top, piece_w, (x0, piece_y0, *piece), rect(b, bad, 12, dash), color, 3
        ) + tag(px + (7 if letter == "A" else piece_w - 33), top + 7, letter, color)
    piece_h = piece_w * piece[1] / piece[0]
    plus_y = top + piece_h / 2
    cx = x + pic_w / 2
    outer = rect((car[0] - 16, car[1] - 16, car[2] + 16, car[3] + 16), good, 14)
    scale = pic_w / zoom[2]  # the tick sits on the corner of the final box
    low4 = top + piece_h + 44
    tick_x = x + (car[2] + 16 - zoom[0]) * scale
    tick_y = low4 + (car[1] - 16 - zoom[1]) * scale
    part4 += (
        f'<circle cx="{cx}" cy="{plus_y:.1f}" r="15" fill="url(#best)" stroke="{LAVENDER}" '
        f'stroke-width="3"/><path d="M{cx - 6.5} {plus_y:.1f}h13M{cx} {plus_y - 6.5:.1f}v13" '
        f'stroke="#ffffff" stroke-width="3.5" stroke-linecap="round"/>'
        + down(cx, low4 - 22)
        + view(x, low4, pic_w, zoom, outer, good, 2.5)
        + f'<circle cx="{tick_x:.1f}" cy="{tick_y:.1f}" r="13" fill="{good}" '
        f'stroke="#ffffff" stroke-width="2.5"/>'
        f'<path d="M{tick_x - 6:.1f} {tick_y:.1f}l4.5 5l8 -9" fill="none" stroke="#ffffff" '
        f'stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"/>'
    )

    legend_y, cursor, legend = card_y + card_h + 44, 36, ""
    for style, text in (
        (f'fill="none" stroke="{blue}" stroke-width="3"', "Tile A"),
        (f'fill="none" stroke="{orange}" stroke-width="3"', "Tile B"),
        (f'fill="{seam}" fill-opacity="0.7"', "Tile overlap"),
        (
            f'fill="none" stroke="{bad}" stroke-width="3" stroke-dasharray="5 3"',
            "Piece cut by a tile edge",
        ),
        (f'fill="none" stroke="{good}" stroke-width="3"', "Final box"),
    ):
        legend += (
            f'<rect x="{cursor + 2}" y="{legend_y - 13}" width="22" height="15" rx="4" {style}/>'
            f'<text x="{cursor + 34}" y="{legend_y}" font-size="17" fill="{MUTED}">{text}</text>'
        )
        cursor += 34 + int(len(text) * 8) + 34

    total = legend_y + 30
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="1256" height="{total + 56}" \
viewBox="-20 -10 1256 {total + 56}" role="img" aria-label="EASI pipeline in four steps: a \
full-resolution frame, overlapping tiles, a detector batch with boxes per tile, and fusion of the \
two cut pieces into one box">
<defs>
<filter id="lift" x="-4%" y="-6%" width="112%" height="120%">\
<feDropShadow dx="7" dy="11" stdDeviation="9" flood-color="#14224a" flood-opacity="0.32"/>\
</filter>
<filter id="soft" x="-8%" y="-15%" width="120%" height="160%">\
<feDropShadow dx="3" dy="5" stdDeviation="4" flood-color="#14224a" flood-opacity="0.30"/>\
</filter>
<linearGradient id="hot"><stop offset="0" stop-color="#1f4fd8"/>\
<stop offset="1" stop-color="#1f4fd8"/></linearGradient>
<linearGradient id="best"><stop offset="0" stop-color="#1f4fd8"/>\
<stop offset="1" stop-color="#1f4fd8"/></linearGradient>
<g id="cards-scene">{scene}</g></defs>
<rect x="0.5" y="0.5" width="1199" height="{total - 1}" rx="18" fill="{BG}" stroke="{BORDER}" \
filter="url(#lift)"/>
<g font-family="{font}">
<rect x="36" y="32" width="74" height="32" rx="9" fill="url(#hot)"/>
<text x="73" y="54" font-size="17" font-weight="800" fill="#ffffff" text-anchor="middle">EASI</text>
<text x="128" y="58" font-size="28" font-weight="800" fill="{INK}">How it works</text>
<text x="36" y="96" font-size="18" fill="{MUTED}">\
An object cut by a tile edge merges only with the piece that continues past that edge.</text>
{cards}
{part1}
{part2}
{part3}
{part4}
{arrows}
{legend}
</g>
</svg>
"""


SPEED_RUNS = {  # the two release-run speed files behind the headline rows: (PyTorch, TensorRT)
    "pytorch": ("speed-cuda-2026-11-23T123035+0000.json", "yolo11n.pt"),
    "tensorrt": ("speed-cuda-2026-11-23T135845+0000.json", "yolo11n.engine"),
}
SPEED_NAMES = {
    "easi[host]": "EASI",
    "supervision": "supervision",
    "sahi": "obss/sahi",
    "ultralytics-tile": "Ultralytics tile",
}
FRAME_SIZES = {"1080p": "1920 x 1080", "4k": "3840 x 2160", "8k": "7680 x 4320"}


def _run_medians(filename: str, model: str, resolution: str, column: int = 4) -> dict[str, float]:
    """Median ms per library for one model and frame size, from the results page table that
    lists the given speed file (the frame starts in CPU memory for every row used)."""
    lines = RESULTS.read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.strip() == f"`{filename}`")
    values = {}
    for line in lines[start + 1 :]:
        if line.startswith("#"):
            break
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if (
            len(cells) >= 5
            and cells[0] == model
            and cells[1] == resolution
            and cells[2] in SPEED_NAMES
        ):
            values[SPEED_NAMES[cells[2]]] = float(cells[column])
    return values


def speed_values(resolution: str = "4k") -> dict[str, tuple[float, float]]:
    """(FP16, TensorRT FP16) milliseconds per frame of one size, per library."""
    torch_run = _run_medians(*SPEED_RUNS["pytorch"], resolution)
    trt_run = _run_medians(*SPEED_RUNS["tensorrt"], resolution)
    return {name: (ms, trt_run[name]) for name, ms in torch_run.items() if name in trt_run}


CHART_FONT = "system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"


def _chart_svg(height: int, title: str, subtitle: str, label: str, note: str, body: str) -> str:
    """The chart card: same frame, pill and heading as the diagrams."""
    note_text = (
        f'<text x="36" y="{height - 22}" font-size="15" fill="{MUTED}">{note}</text>'
        if note
        else ""
    )
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="1256" height="{height + 56}" \
viewBox="-20 -10 1256 {height + 56}" role="img" aria-label="{label}">
<defs>
<filter id="lift" x="-4%" y="-6%" width="112%" height="120%">\
<feDropShadow dx="7" dy="11" stdDeviation="9" flood-color="#14224a" flood-opacity="0.32"/>\
</filter>
<filter id="soft" x="-8%" y="-15%" width="120%" height="160%">\
<feDropShadow dx="3" dy="5" stdDeviation="4" flood-color="#14224a" flood-opacity="0.30"/>\
</filter>
<linearGradient id="hot"><stop offset="0" stop-color="#1f4fd8"/>\
<stop offset="1" stop-color="#1f4fd8"/></linearGradient>
<linearGradient id="best"><stop offset="0" stop-color="#1f4fd8"/>\
<stop offset="1" stop-color="#1f4fd8"/></linearGradient>
</defs>
<rect x="0.5" y="0.5" width="1199" height="{height - 1}" rx="18" fill="{BG}" stroke="{BORDER}" \
filter="url(#lift)"/>
<g font-family="{CHART_FONT}">
<rect x="36" y="32" width="74" height="32" rx="9" fill="url(#hot)"/>
<text x="73" y="54" font-size="17" font-weight="800" fill="#ffffff" text-anchor="middle">EASI</text>
<text x="128" y="58" font-size="28" font-weight="800" fill="{INK}">{title}</text>
<text x="36" y="96" font-size="18" fill="{MUTED}">{subtitle}</text>
{body}
{note_text}
</g>
</svg>
"""


def _bar(x: float, y: float, w: float, h: float, fill: str, opacity: float = 1.0) -> str:
    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h}" rx="{h / 2}" '
        f'fill="{fill}" fill-opacity="{opacity}"/>'
    )


def _fact_boxes(facts, x0: float, y: float, width: float, k: float = 1.0) -> str:
    """One row of label/value boxes across ``width``; ``k`` scales the text and the height."""
    gap = 12
    room = width - gap * (len(facts) - 1)
    weights = [len(value) + 5 for _, value in facts]
    x, out = float(x0), ""
    for (key, value), weight in zip(facts, weights, strict=True):
        w = room * weight / sum(weights)
        out += (
            f'<rect x="{x:.1f}" y="{y}" width="{w:.1f}" height="{62 * k:g}" rx="12" '
            f'fill="{CARD}" stroke="{BORDER}" filter="url(#soft)"/>'
            f'<text x="{x + 16 * k:.1f}" y="{y + 25 * k:g}" font-size="{14 * k:g}" '
            f'fill="{MUTED}">{key}</text>'
            f'<text x="{x + 16 * k:.1f}" y="{y + 47 * k:g}" font-size="{16 * k:g}" '
            f'font-weight="700" fill="{INK}">{value}</text>'
        )
        x += w + gap
    return out


def speed_chart_svg(resolution: str = "4k") -> str:
    """Time per frame of one size: two bars per library on one scale from zero, EASI
    highlighted; the numbers come from the results page."""
    values = speed_values(resolution)
    label = {"1080p": "1080p", "4k": "4K", "8k": "8K"}[resolution]
    order = sorted(values, key=lambda name: values[name][0])
    x0, top, row_h, full = 250, 132, 90, 660
    scale = full / max(fp16 for fp16, _ in values.values())
    out = [
        f'<text x="{x0 + full + 120}" y="96" font-size="17" fill="{MUTED}" '
        f'text-anchor="end">PyTorch</text>'
        f'<text x="1164" y="96" font-size="17" fill="{MUTED}" text-anchor="end">TensorRT</text>'
    ]
    for row, name in enumerate(order):
        fp16, trt = values[name]
        y, ours = top + row * row_h, name == "EASI"
        if ours:
            out.append(
                f'<rect x="20" y="{y}" width="1160" height="{row_h - 6}" rx="16" '
                f'fill="{LAVENDER}"/>'
            )
        out.append(
            f'<text x="36" y="{y + 50}" font-size="{26 if ours else 20}" '
            f'font-weight="{800 if ours else 600}" fill="{INK}">{name}</text>'
        )
        for ms, dy, h, fill, opacity in (
            (fp16, 17, 28, BLUE if ours else "#8fa0bd", 1.0),
            (trt, 51, 16, LIGHT_BLUE if ours else "#c3cddd", 1.0),
        ):
            out.append(_bar(x0, y + dy, full, h, "#dfe3ea", 0.55))
            out.append(_bar(x0, y + dy, ms * scale, h, fill, opacity))
            if ours:
                out.append(
                    f'<circle cx="{x0 + ms * scale - h / 2:.1f}" cy="{y + dy + h / 2}" '
                    f'r="{h * 0.28:.1f}" fill="#ffffff"/>'
                )
        if ours and resolution == "4k":  # the headline chart states the speed-up
            best = min(v[0] for n, v in values.items() if n != "EASI")
            px = x0 + fp16 * scale + 16
            out.append(
                f'<rect x="{px:.1f}" y="{y + 16}" width="262" height="30" rx="15" '
                f'fill="#ffffff" stroke="{BLUE}" stroke-width="1.5"/>'
                f'<text x="{px + 131:.1f}" y="{y + 37}" font-size="16" font-weight="800" '
                f'fill="{BLUE}" text-anchor="middle">{best / fp16:.1f}x faster than the next best'
                "</text>"
            )
        out.append(
            f'<text x="{x0 + full + 120}" y="{y + 53}" font-size="{34 if ours else 25}" '
            f'font-weight="800" fill="{BLUE if ours else INK}" '
            f'text-anchor="end">{fp16:.1f}</text>'
            f'<text x="1164" y="{y + 51}" font-size="{26 if ours else 21}" font-weight="700" '
            f'fill="{COLORS["EASI"] if ours else MUTED}" text-anchor="end">{trt:.1f}</text>'
        )
    foot = top + row_h * len(order) + 14
    out.append(f'<path d="M36 {foot}H1164" stroke="{BORDER}"/>')
    legend_y = foot + 36
    out.append(
        _bar(36, legend_y - 9, 40, 18, "#8fa0bd")
        + f'<text x="88" y="{legend_y + 6}" font-size="17" font-weight="600" fill="{INK}">'
        "PyTorch (thick bar)</text>"
        + _bar(268, legend_y - 5.5, 40, 11, "#c3cddd")
        + f'<text x="320" y="{legend_y + 6}" font-size="17" font-weight="600" fill="{INK}">'
        "TensorRT (thin bar)</text>"
        + f'<path d="M524 {legend_y - 14}v28" stroke="{BORDER}"/>'
        + f'<rect x="556" y="{legend_y - 9}" width="18" height="18" rx="5" fill="{BLUE}"/>'
        f'<text x="584" y="{legend_y + 6}" font-size="17" fill="{MUTED}">EASI</text>'
        f'<rect x="652" y="{legend_y - 9}" width="18" height="18" rx="5" fill="#8fa0bd"/>'
        f'<text x="680" y="{legend_y + 6}" font-size="17" fill="{MUTED}">Other libraries</text>'
    )
    facts = (
        ("GPU", "RTX 3090"),
        ("Model", "yolo11n, FP16"),
        ("Frame", f"{FRAME_SIZES[resolution]}, from CPU"),
        ("Tiles", "640 px, 20% overlap"),
        ("Batch", "16 tiles"),
        ("Timing", "Median of 10, 2 warm-ups"),
    )
    y = legend_y + 34
    out.append(_fact_boxes(facts, 36, y, 1128))
    return _chart_svg(
        y + 62 + 30,
        f"Time per {label} frame",
        "Milliseconds, lower is better.",
        f"Milliseconds per {label} frame, PyTorch and TensorRT: "
        + "; ".join(f"{n} {values[n][0]:.1f} and {values[n][1]:.1f}" for n in order)
        + ". Median of 10 timed calls after 2 warm-ups on an RTX 3090",
        "",
        "".join(out),
    )


# ------------------------------------------------------------------------- hero


def _font(size: int, bold: bool = False):
    from PIL import ImageFont

    try:
        import matplotlib

        directory = Path(matplotlib.__file__).parent / "mpl-data" / "fonts" / "ttf"
        name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        return ImageFont.truetype(str(directory / name), size)
    except Exception:
        for candidate in (
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "C:/Windows/Fonts/arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ):
            if Path(candidate).exists():
                return ImageFont.truetype(candidate, size)
        return ImageFont.load_default()


def _select_case(boxes, scores, nms_boxes, seams_x, seams_y, width, height, near=None):
    """Pick a landscape car cut into at least two pieces by tile edges: the largest one, or
    with ``near=(x, y)`` the cut car (of any size) whose centre is closest to that point."""

    def area(box):
        return max(box[2] - box[0], 0) * max(box[3] - box[1], 0)

    def overlap(box, other):
        x1, y1 = max(box[0], other[0]), max(box[1], other[1])
        x2, y2 = min(box[2], other[2]), min(box[3], other[3])
        return max(x2 - x1, 0) * max(y2 - y1, 0)

    def clipped(box):
        tol = 2.0
        return any(abs(box[i] - seam) <= tol for i in (0, 2) for seam in seams_x) or any(
            abs(box[i] - seam) <= tol for i in (1, 3) for seam in seams_y
        )

    best = None
    for box, score in zip(boxes, scores, strict=True):
        box_area = area(box)
        in_range = box_area >= 2_000 if near else 40_000 <= box_area <= 90_000
        if not in_range or box[2] - box[0] <= box[3] - box[1]:
            continue
        pieces = [other for other in nms_boxes if overlap(box, other) / max(area(other), 1) > 0.5]
        keep = [
            other
            for other in pieces
            if not any(
                candidate is not other
                and other[0] >= candidate[0] - 3
                and other[1] >= candidate[1] - 3
                and other[2] <= candidate[2] + 3
                and other[3] <= candidate[3] + 3
                and area(candidate) > area(other) * 1.05
                for candidate in pieces
            )
        ]
        if len(keep) < 2 or not all(clipped(piece) for piece in keep):
            continue
        rank = (
            -math.hypot((box[0] + box[2]) / 2 - near[0], (box[1] + box[3]) / 2 - near[1])
            if near
            else box_area
        )
        if best is None or rank > best[0]:
            best = (rank, box, keep, score)
    return None if best is None else best


def _rounded_paste(canvas, picture, xy, radius: int = 14, border: str = BORDER) -> None:
    """Paste ``picture`` with rounded corners and a thin border."""
    from PIL import Image, ImageDraw

    mask = Image.new("L", picture.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        [0, 0, picture.size[0] - 1, picture.size[1] - 1], radius, fill=255
    )
    canvas.paste(picture, xy, mask)
    ImageDraw.Draw(canvas).rounded_rectangle(
        [xy[0], xy[1], xy[0] + picture.size[0] - 1, xy[1] + picture.size[1] - 1],
        radius,
        outline=border,
        width=1,
    )


def _gradient(canvas, rect, radius: int, start: str = "#1b57d6", end: str = "#38b6ff") -> None:
    """A rounded rectangle filled left to right with the palette's gradient."""
    from PIL import Image, ImageDraw

    x1, y1, x2, y2 = (int(v) for v in rect)
    w, h, k = x2 - x1, y2 - y1, 4
    ramp = Image.new("RGB", (w, 1))
    ramp.putdata([_mix(start, end, i / max(1, w - 1)) for i in range(w)])
    mask = Image.new("L", (w * k, h * k), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, w * k - 1, h * k - 1], radius * k, fill=255)
    canvas.paste(ramp.resize((w, h)), (x1, y1), mask.resize((w, h), Image.LANCZOS))


def _text_mid(draw, xy, text: str, font, fill, anchor: str = "l") -> None:
    """Draw ``text`` so the middle of its capital letters sits on ``xy[1]``. PIL's "m" anchor
    centres on the ascender/descender box, which puts text visibly off-centre in a pill."""
    cap = -font.getbbox("H", anchor="ls")[1]
    draw.text((xy[0], xy[1] + cap / 2), text, font=font, fill=fill, anchor=anchor + "s")


def _chip(draw, x: int, y: int, text: str, fg: str, bg: str, size: int = 20) -> int:
    """A rounded label chip; returns its right edge."""
    font = _font(size, bold=True)
    width = int(draw.textlength(text, font=font)) + 28
    draw.rounded_rectangle([x, y, x + width, y + size + 18], 12, fill=bg)
    _text_mid(draw, (x + 14, y + (size + 18) / 2), text, font, fg)
    return x + width


PIECE_COLORS = (BAD, "#8e44d6")  # one colour per cut piece, so each box reads on its own
TILE_COLORS = (COLORS["EASI"], "#f08a24")  # tile A (blue) and tile B (orange)


def _tiles_for_case(windows, pieces, box):
    """The two tiles that produced the leftmost and rightmost cut pieces: tile A ends at the
    left piece's right edge, tile B starts at the right piece's left edge, both on the car's row.
    Returns [(x1, y1, x2, y2), ...] (A then B)."""
    pieces = sorted(pieces, key=lambda item: item[0])
    cy = (box[1] + box[3]) / 2

    def on_row(window):
        return window.y1 <= cy <= window.y2

    row = [w for w in windows if on_row(w)] or list(windows)
    tile_a = min(row, key=lambda w: abs(w.x2 - pieces[0][2]))
    tile_b = min(row, key=lambda w: abs(w.x1 - pieces[-1][0]))
    return [(w.x1, w.y1, w.x2, w.y2) for w in (tile_a, tile_b)]


@functools.lru_cache(maxsize=3)
def _detect(
    x0: int = 0, y0: int = 0, x1: int | None = None, y1: int | None = None, photo: Path = PHOTO
):
    """Run the two pipelines on the benchmark photo, cropped to (x0, y0, x1, y1) (cached: a
    figure may ask twice). A crop moves the tile grid, which is how a car
    further back ends up cut by a seam.
    Returns (image, windows, seams_x, seams_y, boxes, scores, nms_boxes) or an error string."""
    if not photo.exists() or not WEIGHTS.exists():
        return f"{photo.relative_to(ROOT)} or weights not found"
    try:
        import numpy as np
        import supervision as sv
        from PIL import Image
        from ultralytics import YOLO

        import easi
    except ImportError as error:
        return str(error)

    image = np.asarray(Image.open(photo).convert("RGB"))[y0:y1, x0:x1]
    image = np.ascontiguousarray(image)
    height, width = image.shape[:2]
    windows = easi.calculate_slice_grid(width, height, 640, 640, 0.2, 0.2)
    seams_x = {edge for window in windows for edge in (window.x1, window.x2)}
    seams_y = {edge for window in windows for edge in (window.y1, window.y2)}

    model = YOLO(str(WEIGHTS))

    def callback(crop):
        result = model.predict(crop[..., ::-1], conf=0.25, verbose=False, imgsz=640)[0]
        boxes = result.boxes
        return sv.Detections(
            xyxy=boxes.xyxy.cpu().numpy().astype(np.float32),
            confidence=boxes.conf.cpu().numpy().astype(np.float32),
            class_id=boxes.cls.cpu().numpy().astype(int),
        )

    tiled = sv.InferenceSlicer(
        callback=callback,
        slice_wh=640,
        overlap_wh=128,
        overlap_filter=sv.OverlapFilter.NON_MAX_SUPPRESSION,
        iou_threshold=0.5,
    )(image)
    detection = easi.predict(image, str(WEIGHTS), conf=0.25)

    nms_boxes = tiled.xyxy[tiled.class_id == 2]
    mask = detection.labels == 2
    boxes = detection.boxes[mask].cpu().numpy()
    scores = detection.scores[mask].cpu().numpy()
    return image, windows, seams_x, seams_y, boxes, scores, nms_boxes


# A white sedan in the second photo (box centre in the full photo). Cropping from CROP's top
# edge keeps the car inside one tile row, with a tile overlap across its middle.
SECOND_CAR = (1027, 1828)
# The animations use frames that the 640 px / 128 px grid fits exactly (640 + 512 n on each side):
# otherwise the last row and column move back to the frame edge and their lines crowd the others.
FIRST_CROP = (512, 0, 3712, 1664)
CROP = (0, 507, 4224, 2683)


def second_sample(out: Path) -> None:
    """Same animation as the floating variant, zoomed on a car further back."""
    found = _detect(*CROP, photo=PHOTO_2)
    if isinstance(found, str):
        print(f"skipping second sample: {found}")
        return
    image, windows, seams_x, seams_y, boxes, scores, nms_boxes = found
    height, width = image.shape[:2]
    near = (SECOND_CAR[0] - CROP[0], SECOND_CAR[1] - CROP[1])
    case = _select_case(boxes, scores, nms_boxes, seams_x, seams_y, width, height, near=near)
    if case is None:
        print("skipping second sample: no seam case near the chosen car")
        return
    _, box, pieces, _ = case
    tiles = [(rect, None, None) for rect in _tiles_for_case(windows, pieces, box)]
    _seam_gif(out, image, windows, tiles, box, pieces, floating=True)


def first_sample(out: Path, box) -> None:
    """The hero's car, animated. ``FIRST_CROP`` starts on a tile corner of the hero's grid, so
    the car's tiles are the same."""
    found = _detect(*FIRST_CROP)
    if isinstance(found, str):
        print(f"skipping {out.name}: {found}")
        return
    image, windows, seams_x, seams_y, boxes, scores, nms_boxes = found
    height, width = image.shape[:2]
    near = ((box[0] + box[2]) / 2 - FIRST_CROP[0], (box[1] + box[3]) / 2 - FIRST_CROP[1])
    case = _select_case(boxes, scores, nms_boxes, seams_x, seams_y, width, height, near=near)
    if case is None:
        print(f"skipping {out.name}: no clean seam case found")
        return
    _, box, pieces, _ = case
    print(f"first sample: car {[round(float(v)) for v in box]}, {len(pieces)} pieces, near {near}")
    rects = _tiles_for_case(windows, pieces, box)
    tiles = [(rect, HERO_TILES[i], f"Tile {'AB'[i]}") for i, rect in enumerate(rects)]
    _seam_gif(out.with_name("seam-fusion-card.webp"), image, windows, tiles, box, pieces, card=True)
    _seam_gif(out, image, windows, tiles, box, pieces, floating=True)


def _photo_panels() -> tuple[str, str] | None:
    """The two photo panels of ``seam-before-after.jpg`` (tiled NMS, EASI) as JPEG data URIs,
    cropped to 708 x 342 around the car. None if that figure is not there yet."""
    import base64
    import io

    from PIL import Image

    source = ASSETS / "seam-before-after.jpg"
    if not source.exists():
        return None
    whole = Image.open(source).convert("RGB")
    uris = []
    y = HERO_PICTURE_Y + HERO_MARGIN[1] + 66
    for x in HERO_PICTURES:  # the two picture areas of hero_svg
        x += HERO_MARGIN[0] + 97
        # the car and its boxes, stopping above the labels under them
        crop = whole.crop((x, y, x + 513, y + 248)).resize((708, 342), Image.LANCZOS)
        buffer = io.BytesIO()
        crop.save(buffer, "JPEG", quality=92)
        uris.append("data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode())
    return uris[0], uris[1]


def social_preview_svg(dark: bool = False) -> str | None:
    """The 1280 x 640 link preview: the name, the tagline and the platforms on the left; on the
    right the real photograph of ``seam-before-after.jpg``, tiled NMS above and EASI below."""
    panels = _photo_panels()
    if panels is None:
        return None
    bg, ink, muted, line, mark, chip = (
        ("#0d1120", "#ffffff", "#b4bdd3", "#2a3358", "#6b9bff", "#1a1f38")
        if dark
        else (BG, INK, MUTED, BORDER, BLUE, "#ffffff")
    )
    px, pw, ph = 660, 580, 280
    art = ""
    for i, (y, title, count, color, pill, photo) in enumerate((
        (40, "Tiled NMS", "2 boxes", HERO_TWICE, 112, panels[0]),
        (340, "EASI", "1 box", BLUE, 92, panels[1]),
    )):  # fmt: skip
        label = 24 + len(title) * 14
        gx = px + (pw - (label + 8 + pill)) / 2  # the name and count, centred along the bottom
        gy = y + ph - 54
        art += (
            f'<clipPath id="pic{i}"><rect x="{px}" y="{y}" width="{pw}" height="{ph}" rx="22"/>'
            f'</clipPath><g clip-path="url(#pic{i})"><image x="{px}" y="{y}" width="{pw}" '
            f'height="{ph}" preserveAspectRatio="xMidYMid slice" href="{photo}"/></g>'
            f'<rect x="{px}" y="{y}" width="{pw}" height="{ph}" rx="22" fill="none" '
            f'stroke="{line}" stroke-width="2"/>'
            f'<rect x="{gx}" y="{gy}" width="{label}" height="40" rx="20" '
            f'fill="#ffffff" fill-opacity="0.94"/>'
            f'<text x="{gx + label / 2}" y="{gy + 27}" font-size="21" font-weight="800" '
            f'fill="#0b0b0b" text-anchor="middle">{title}</text>'
            f'<rect x="{gx + label + 8}" y="{gy}" width="{pill}" height="40" rx="20" '
            f'fill="{color}"/><text x="{gx + label + 8 + pill / 2}" y="{gy + 27}" font-size="21" '
            f'font-weight="700" fill="#ffffff" text-anchor="middle">{count}</text>'
        )

    def text(y, size, weight, fill, value):
        return (
            f'<text x="64" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill}">'
            f"{value}</text>"
        )

    chips, x = "", 64
    for name, w in (("NVIDIA", 112), ("AMD", 84), ("Apple Silicon", 160)):
        chips += (
            f'<rect x="{x}" y="418" width="{w}" height="42" rx="21" fill="{chip}" '
            f'stroke="{line}" stroke-width="2"/><text x="{x + w / 2}" y="446" font-size="20" '
            f'font-weight="700" fill="{ink}" text-anchor="middle">{name}</text>'
        )
        x += w + 12
    words = (
        text(200, 150, 800, mark, "EASI")
        + text(262, 38, 700, ink, "Edge-Aware Sliced Inference")
        + text(318, 28, 500, muted, "2.3x faster than Ultralytics tiling")
        + text(356, 28, 500, muted, "4.9x faster than SAHI, on 4K")
        + text(392, 17, 500, muted, "yolo11n, FP16, RTX 3090")
        + chips
        + f'<rect x="64" y="496" width="290" height="62" rx="18" fill="{BLUE}"/>'
        + '<text x="209" y="536" font-size="27" font-weight="700" fill="#ffffff" '
        'text-anchor="middle">pip install easi-cv</text>'
        + f'<text x="64" y="610" font-size="15" fill="{muted}">Photo: Tyrone Madera, '
        "Wikimedia Commons, CC BY-SA 4.0; crop and boxes added.</text>"
    )
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="640" '
        f'viewBox="0 0 1280 640"><rect width="1280" height="640" fill="{bg}"/>'
        f'<g font-family="{CHART_FONT}">{words}{art}</g></svg>'
    )


def _svg_to_jpeg(svg_text: str, path: Path, width: int, height: int) -> None:
    """Draw ``svg_text`` with headless Chrome at twice the size, reduced, as a JPEG."""
    import io
    import subprocess
    import tempfile

    from PIL import Image

    with tempfile.TemporaryDirectory() as tmp:
        svg, png = Path(tmp) / "p.svg", Path(tmp) / "p.png"
        svg.write_text(svg_text, encoding="utf-8")
        subprocess.run([str(CHROME), "--headless", "--force-device-scale-factor=2",
                        "--hide-scrollbars", f"--window-size={width},{height}",
                        f"--screenshot={png}", svg.as_uri()],
                       check=True, capture_output=True)  # fmt: skip
        picture = Image.open(io.BytesIO(png.read_bytes())).convert("RGB")
    picture.resize((width, height), Image.LANCZOS).save(path, quality=93, optimize=True)
    print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size / 1024:.0f} KB)")


def social_preview(path: Path, dark: bool = False) -> None:
    """``social_preview_svg`` as a JPEG (GitHub takes no SVG)."""
    if CHROME is None:
        print(f"skipping {path.name}: needs Chrome")
        return
    svg = social_preview_svg(dark)
    if svg is None:
        print(f"skipping {path.name}: needs seam-before-after.jpg")
        return
    _svg_to_jpeg(svg, path, 1280, 640)


HERO_MARGIN = (28, 14)  # white room around the figure's card, for its shadow
HERO_PICTURES = (60, 832)  # left edge of the two photos, inside the card
HERO_PICTURE_Y = 234  # their top edge
HERO_TILES = ("#ff5a5f", "#a3121a")  # tile A, tile B: edges and tags
HERO_PIECES = ("#d6deef", LIGHT_BLUE)  # the two pieces of tiled NMS
HERO_TWICE = "#7e8fae"  # the "2 boxes" count
HERO_PIECES_ANIM = (HERO_TWICE, LIGHT_BLUE)  # the animation's pieces: dark enough for white tags
TINT_TILE_A, TINT_TILE_B = "#ffe9ea", "#f6e1e2"  # pale tints of the tile colours


def hero_svg(photo: str, crop, tiles, box, pieces) -> tuple[str, int]:
    """The before/after figure and its height: two cards, the same photo crop (a data URI) with
    the boxes of tiled NMS and of EASI, the inner tile edges and their overlap named on the
    photo. Boxes and tiles are in frame pixels, as detected."""
    left, top, crop_w, crop_h = crop
    w, card_w, pic_w = 1600, 748, 708
    pic_h = round(pic_w * crop_h / crop_w)
    card_y, pic_y = 152, HERO_PICTURE_Y
    card_h = pic_y - card_y + pic_h + 20
    facts_y = card_y + card_h + 28
    height = facts_y + 78 + 36
    u = crop_w / pic_w  # frame pixels per figure pixel
    (ax1, _, ax2, _), (bx1, _, _, _) = tiles
    tile_a, tile_b = HERO_TILES

    def pill(cx, y, text_w, text, fill, color="#ffffff", size=19, tall=36, more=""):
        return (
            f'<rect x="{cx - text_w / 2:.1f}" y="{y:.1f}" width="{text_w}" height="{tall}" '
            f'rx="{tall / 2}" fill="{fill}" {more}/><text x="{cx:.1f}" '
            f'y="{y + tall / 2 + size * 0.36:.1f}" font-size="{size}" font-weight="700" '
            f'fill="{color}" text-anchor="middle">{text}</text>'
        )

    def fig_x(frame_x, pic_x):
        return pic_x + max(0.0, min(float(pic_w), (frame_x - left) / u))

    parts = sorted(pieces, key=lambda item: item[0])
    body = ""
    for i, (pic_x, title, note, count_w, count, color, shown) in enumerate((
        (HERO_PICTURES[0], "Tiled NMS", "same car counted twice", 122, f"{len(parts)} boxes",
         HERO_TWICE, [(p, HERO_PIECES[n % 2]) for n, p in enumerate(parts)]),
        (HERO_PICTURES[1], "EASI", "one car, one box", 104, "1 box", BLUE, [(box, BLUE)]),
    )):  # fmt: skip
        x = pic_x - 20
        body += (
            f'<rect x="{x}" y="{card_y}" width="{card_w}" height="{card_h}" rx="24" '
            f'fill="{CARD}" stroke="{BORDER}" filter="url(#soft)"/>'
            f'<text x="{x + 24}" y="{card_y + 54}" font-size="32" font-weight="800" '
            f'fill="{BLUE if i else INK}">{title}<tspan dx="16" font-size="22" '
            f'font-weight="500" fill="{MUTED}">{note}</tspan></text>'
            + pill(x + card_w - 22 - count_w / 2, card_y + 20, count_w, count, color,
                   size=23, tall=46)
        )  # fmt: skip
        area = f'x="{left}" y="{top}" width="{crop_w}" height="{crop_h}"'
        hole = "".join(
            f'<rect x="{b[0]:.1f}" y="{b[1]:.1f}" width="{b[2] - b[0]:.1f}" '
            f'height="{b[3] - b[1]:.1f}" rx="{10 * u:.1f}" fill="#000000"/>'
            for b, _ in shown
        )
        overlap = (
            f'<rect x="{bx1:.1f}" y="{top}" width="{ax2 - bx1:.1f}" height="{crop_h}" '
            f'fill="#ffffff" fill-opacity="0.07"/>'
        ) + "".join(
            f'<path d="M{sx:.1f} {top}v{crop_h}" stroke="{c}" stroke-width="{3.5 * u:.2f}" '
            f'stroke-dasharray="{9 * u:.1f} {8 * u:.1f}"/>'
            for sx, c in ((bx1, tile_b), (ax2, tile_a))
        )
        marks = "".join(
            (
                f'<rect x="{b[0]:.1f}" y="{b[1]:.1f}" width="{b[2] - b[0]:.1f}" '
                f'height="{b[3] - b[1]:.1f}" rx="{10 * u:.1f}" fill="none" stroke="#ffffff" '
                f'stroke-width="{9 * u:.2f}"/>'
                if c == BLUE
                else ""
            )
            + f'<rect x="{b[0]:.1f}" y="{b[1]:.1f}" width="{b[2] - b[0]:.1f}" '
            f'height="{b[3] - b[1]:.1f}" rx="{10 * u:.1f}" fill="none" '
            f'stroke="{c}" stroke-width="{5 * u:.2f}"/>'
            for b, c in shown
        )
        body += (
            f'<clipPath id="h{i}"><rect x="{pic_x}" y="{pic_y}" width="{pic_w}" '
            f'height="{pic_h}" rx="18"/></clipPath><g clip-path="url(#h{i})">'
            f'<svg x="{pic_x}" y="{pic_y}" width="{pic_w}" height="{pic_h}" '
            f'viewBox="{left} {top} {crop_w} {crop_h}" preserveAspectRatio="none">'
            f'<image {area} preserveAspectRatio="none" href="{photo}"/>'
            f'<mask id="m{i}" maskUnits="userSpaceOnUse" {area}>'
            f'<rect {area} fill="#ffffff"/>{hole}</mask>'
            f'<rect {area} fill="#0b1020" fill-opacity="0.28" mask="url(#m{i})"/>'
            f"{overlap}{marks}</svg></g>"
        )
        # the tiles' names in the corners, and the overlap between their edges
        body += (
            pill(pic_x + 52, pic_y + 12, 80, "Tile A", tile_a, size=18, tall=34)
            + pill(pic_x + pic_w - 52, pic_y + 12, 80, "Tile B", tile_b, size=18, tall=34)
            + pill((fig_x(bx1, pic_x) + fig_x(ax2, pic_x)) / 2, pic_y + 13, 84, "overlap",
                   "#ffffff", color=INK, size=17, tall=32)
        )  # fmt: skip
        # a label under each box, on the box's own side so the two pieces stay apart
        for n, (b, c) in enumerate(shown):
            label = "1 car" if len(shown) == 1 else f"piece from tile {'AB'[n]}"
            label_w = 90 if len(shown) == 1 else 166
            cx = (fig_x(b[0], pic_x) + fig_x(b[2], pic_x)) / 2
            if len(shown) > 1:
                cx = fig_x(b[0], pic_x) + 70 if n == 0 else fig_x(b[2], pic_x) - 70
            cy = min(pic_y + pic_h - 46, pic_y + (b[3] - top) / u + 10)
            body += pill(cx, cy, label_w, label, c, size=17, tall=32,
                         color="#ffffff" if c == BLUE else INK,
                         more='stroke="#ffffff" stroke-width="2"')  # fmt: skip
    facts = (
        ("Model", "YOLO11n"),
        ("Tiles", "640 px, 20% overlap"),
        ("Boxes", "Other detections hidden"),
        ("Photo", CREDIT.removeprefix("Photo: ").rstrip(".")),
    )
    body += _fact_boxes(facts, 40, facts_y, 1520, 1.25)
    mx, my = HERO_MARGIN
    full_w, full_h = w + 2 * mx, height + 4 * my
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{full_w}" height="{full_h}" '
        f'viewBox="{-mx} {-my} {full_w} {full_h}"><defs>'
        '<filter id="lift" x="-4%" y="-6%" width="112%" height="120%">'
        '<feDropShadow dx="7" dy="11" stdDeviation="9" flood-color="#14224a" '
        'flood-opacity="0.28"/></filter>'
        '<filter id="soft" x="-8%" y="-15%" width="120%" height="140%">'
        '<feDropShadow dx="3" dy="5" stdDeviation="5" flood-color="#14224a" '
        'flood-opacity="0.22"/></filter></defs>'
        f'<rect x="{-mx}" y="{-my}" width="{full_w}" height="{full_h}" fill="#ffffff"/>'
        f'<rect x="1" y="1" width="{w - 2}" height="{height - 2}" rx="24" fill="{BG}" '
        f'stroke="{BORDER}" stroke-width="1.5" filter="url(#lift)"/>'
        f'<g font-family="{CHART_FONT}">'
        f'<rect x="40" y="36" width="98" height="42" rx="12" fill="{BLUE}"/>'
        '<text x="89" y="65" font-size="22" font-weight="800" fill="#ffffff" '
        'text-anchor="middle">EASI</text>'
        f'<text x="160" y="71" font-size="38" font-weight="800" fill="{INK}">One car, cut by a '
        f'tile seam</text><text x="40" y="122" font-size="25" fill="{MUTED}">The car is wider '
        "than the 128 px tile overlap, so no tile sees it whole.</text>"
        f"{body}</g></svg>",
        full_h,
    )


def hero_image(path: Path) -> None:
    found = _detect()
    if isinstance(found, str):
        print(f"skipping {path.name}: {found}")
        return
    if CHROME is None:
        print(f"skipping {path.name}: needs Chrome")
        return
    import base64
    import io

    from PIL import Image

    image, windows, seams_x, seams_y, boxes, scores, nms_boxes = found
    height, width = image.shape[:2]
    case = _select_case(boxes, scores, nms_boxes, seams_x, seams_y, width, height)
    if case is None:
        print(f"skipping {path.name}: no clean seam case found")
        return
    _, box, pieces, _ = case
    tiles = _tiles_for_case(windows, pieces, box)

    box_w, box_h = box[2] - box[0], box[3] - box[1]
    crop_w = int(max(box_w * 1.5, box_h * 1.5 * 1.75))
    crop_h = int(crop_w / 1.75)
    center_x, center_y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    left = int(max(0, min(width - crop_w, center_x - crop_w / 2)))
    top = int(max(0, min(height - crop_h, center_y - crop_h / 2)))
    view = Image.fromarray(image).crop((left, top, left + crop_w, top + crop_h))
    view = view.resize((1416, round(1416 * crop_h / crop_w)), Image.LANCZOS)
    buffer = io.BytesIO()
    view.save(buffer, "PNG")
    photo = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
    svg, svg_h = hero_svg(photo, (left, top, crop_w, crop_h), tiles, box, pieces)
    _svg_to_jpeg(svg, path, 1600 + 2 * HERO_MARGIN[0], svg_h)
    first_sample(path.with_name("seam-fusion-floating.gif"), box)


def _ease(x: float) -> float:
    """Smootherstep from 0 to 1: gentle start and end, no jerk."""
    x = max(0.0, min(1.0, x))
    return x * x * x * (x * (x * 6 - 15) + 10)


def _rgb(color: str) -> tuple[int, int, int]:
    return tuple(int(color[i : i + 2], 16) for i in (1, 3, 5))  # type: ignore[return-value]


def _mix(a: str, b: str, t: float) -> tuple[int, int, int]:
    first, second = _rgb(a), _rgb(b)
    return tuple(int(first[i] + (second[i] - first[i]) * t) for i in range(3))  # type: ignore[return-value]


def _join_short_frames(frames, durations, short: int = 70):
    """Each pair of neighbouring frames of at most ``short`` ms becomes one (the later one)."""
    kept, times, i = [], [], 0
    while i < len(frames):
        pair = i + 1 < len(frames) and max(durations[i], durations[i + 1]) <= short
        last = i + 1 if pair else i
        kept.append(frames[last])
        times.append(sum(durations[i : last + 1]))
        i = last + 1
    return kept, times


def _save_webp(path: Path, frames, durations, quality: int = 80) -> None:
    """Animated WebP, written frame by frame: each frame stores the rectangle that differs from
    the one before. The library encoder drops differences of a few levels, so slow fades leave
    stale patches behind."""
    import io
    import struct

    from PIL import Image, ImageChops

    def chunk(name: bytes, data: bytes) -> bytes:
        return name + struct.pack("<I", len(data)) + data + b"\0" * (len(data) % 2)

    def u24(value: int) -> bytes:
        return struct.pack("<I", value)[:3]

    def still(image) -> bytes:
        """The image chunks of a still WebP (without its RIFF and VP8X headers)."""
        buffer = io.BytesIO()
        opaque = image.getextrema()[3][0] == 255
        (image.convert("RGB") if opaque else image).save(buffer, "WEBP", quality=quality, method=6)
        data, at, out = buffer.getvalue(), 12, b""
        while at < len(data):
            size = struct.unpack("<I", data[at + 4 : at + 8])[0]
            end = at + 8 + size + size % 2
            if data[at : at + 4] in (b"ALPH", b"VP8 ", b"VP8L"):
                out += data[at:end]
            at = end
        return out

    merged: list[list] = []  # [frame, ms], equal neighbours joined
    for frame, ms in zip(frames, durations, strict=True):
        frame = frame.convert("RGBA")
        if merged and ImageChops.difference(frame, merged[-1][0]).getbbox(alpha_only=False) is None:
            merged[-1][1] += ms
        else:
            merged.append([frame, ms])
    w, h = merged[0][0].size
    body = chunk(b"VP8X", bytes([0x12, 0, 0, 0]) + u24(w - 1) + u24(h - 1))
    body += chunk(b"ANIM", struct.pack("<IH", 0, 0))
    previous: Image.Image | None = None
    for frame, ms in merged:
        box = (0, 0, w, h)
        if previous is not None:
            box = ImageChops.difference(frame, previous).getbbox(alpha_only=False)
            box = (box[0] & ~1, box[1] & ~1, box[2], box[3])  # offsets are stored halved
        head = u24(box[0] // 2) + u24(box[1] // 2) + u24(box[2] - box[0] - 1)
        head += u24(box[3] - box[1] - 1) + u24(ms) + bytes([0x02])  # replace, do not blend
        body += chunk(b"ANMF", head + still(frame.crop(box)))
        previous = frame
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body) + 4) + b"WEBP" + body)


def _seam_gif(
    path: Path, image, windows, tiles, box, pieces, floating: bool = False, card: bool = False
) -> None:
    """One continuous animation: the whole frame, two neighbouring tiles A (red) and B
    (dark red) filled in, a smooth zoom onto the car on their seam, what each tile sees, and the
    fusion of the two pieces. Same case as the hero figure. ``floating=True`` is the variant
    with no card frame, bottom bar or footer: the photo fills the frame and the title, the
    step bar and the label float over it. The photo credit is in the README caption."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFilter, ImageFont

    height, width = image.shape[:2]
    floating = floating or card  # the card shows the same scene, beside a step rail
    u = 2 if card else 1  # the card's scene is drawn at twice its size: no pixel snapping
    scene_w = 824 * u if card else 760 if floating else 560
    aspect = width / height if floating else 1.75  # floating: the photo fills the canvas
    scene_h = int(scene_w / aspect)
    pad = (
        0 if floating else int((width / aspect - height) / 2) + 1
    )  # letterbox the 4000 x 1824 frame to 1.75
    if pad == 0:
        padded = Image.fromarray(np.asarray(image))
    else:
        # no grey letterbox bars: above and below the photo is a smooth colour field taken from its
        # own first and last rows (blurred sideways, darkening away from the photo), and the photo's
        # edge rows fade into it, so there is no visible cut and no streaks
        photo_arr = np.asarray(image)
        edged = np.pad(photo_arr, ((pad, pad), (0, 0), (0, 0)), mode="edge")
        ext = Image.fromarray(np.ascontiguousarray(edged))

        def edge_colour(rows):
            line = Image.fromarray(rows.mean(axis=0, keepdims=True).astype(np.uint8))
            line = line.resize((max(1, width // 80), 1), Image.BOX).resize(
                (width, 1), Image.BICUBIC
            )
            return np.asarray(line, dtype=np.float32)[0]

        dark = 1.0 - 0.55 * np.linspace(0.0, 1.0, pad, dtype=np.float32)[:, None, None]
        top_band = edge_colour(photo_arr[:40])[None] * dark[::-1]
        bottom_band = edge_colour(photo_arr[-40:])[None] * dark
        middle = np.zeros(photo_arr.shape, dtype=np.float32)  # only its edge rows are ever visible
        middle[:90] = top_band[-1]
        middle[-90:] = bottom_band[0]
        field = np.concatenate([top_band, middle, bottom_band])
        blurred = Image.fromarray(np.clip(field, 0, 255).astype(np.uint8))
        fade = 90  # px of the photo, top and bottom, that blend into the colour field
        ramp = np.ones(ext.size[1], dtype=np.float32)
        ramp[:pad] = 0.0
        ramp[-pad:] = 0.0
        ramp[pad : pad + fade] = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        tail = ext.size[1] - pad
        ramp[tail - fade : tail] = np.linspace(1.0, 0.0, fade, dtype=np.float32)
        mask = Image.fromarray((np.tile(ramp[:, None], (1, width)) * 255).astype(np.uint8))
        padded = Image.composite(ext, blurred, mask)

    def shift(rect):  # image coordinates -> padded coordinates
        return (rect[0], rect[1] + pad, rect[2], rect[3] + pad)

    pieces = sorted((shift(p) for p in pieces), key=lambda item: item[0])
    fused = shift(box)
    tile_a, tile_b = (shift(rect) for rect, _, _ in tiles)
    colors = {"A": HERO_TILES[0], "B": HERO_TILES[1]}
    cols = sorted({(w.x1, w.x2) for w in windows})
    rows = sorted({(w.y1 + pad, w.y2 + pad) for w in windows})

    box_w, box_h = fused[2] - fused[0], fused[3] - fused[1]
    zoom_out = 1.7 if floating else 1.5
    car_w = max(box_w * zoom_out, box_h * zoom_out * aspect)
    car_h = car_w / aspect
    cx, cy = (fused[0] + fused[2]) / 2, (fused[1] + fused[3]) / 2
    car = (
        max(0.0, min(width - car_w, cx - car_w / 2)),
        max(
            0.0,
            min(height + 2 * pad - car_h, cy - car_h * (0.57 if floating and not card else 0.5)),
        ),  # room for the title
        car_w,
        car_h,
    )
    full = (0.0, 0.0, float(width), float(width / aspect))

    margin, header, footer = 24, 64, 78
    size = (scene_w, scene_h) if floating else (scene_w + 2 * margin, header + scene_h + footer)
    total_steps = 8
    overlap_px = int(round(tile_a[2] - tile_b[0]))  # real overlap of the two chosen tiles
    chip_styles = {
        "overlap": (f"Tiles overlap by {overlap_px} px", INK, LAVENDER),
        "a": ("Tile A: 1 piece of the car", HERO_TILES[0], TINT_TILE_A),
        "b": ("Tile B: the other piece", HERO_TILES[1], TINT_TILE_B),
        "both": (f"NMS keeps {len(pieces)} partial boxes", HERO_TWICE, LAVENDER),
        "fused": ("One box for one car", BLUE, TINT_BLUE),
    }
    fonts = {}

    def font(px: int, bold: bool = True):
        if (px, bold) not in fonts:
            fonts[(px, bold)] = _font(px, bold=bold)
        return fonts[(px, bold)]

    def smooth(target, rect, radius, fill):
        """A rounded rectangle with anti-aliased corners."""
        x1, y1, x2, y2 = (int(round(v)) for v in rect)
        w, h, k = x2 - x1, y2 - y1, 4
        mask = Image.new("L", (w * k, h * k), 0)
        ImageDraw.Draw(mask).rounded_rectangle([0, 0, w * k - 1, h * k - 1], radius * k, fill=255)
        target.paste(fill, (x1, y1, x2, y2), mask.resize((w, h), Image.LANCZOS))

    def ui(px: int):
        """The overlay font: Helvetica Neue where the system has it."""
        if ("ui", px) not in fonts:
            try:
                fonts[("ui", px)] = ImageFont.truetype(
                    "/System/Library/Fonts/HelveticaNeue.ttc", px, index=1
                )
            except OSError:
                fonts[("ui", px)] = _font(int(px * 0.86), bold=True)
        return fonts[("ui", px)]

    fade_h = 96
    falloff = 215 * np.linspace(1.0, 0.0, fade_h) ** 1.4
    top_fade = Image.fromarray(np.tile(falloff[:, None], (1, scene_w)).astype(np.uint8))

    rail_w, card_top = 112, 74
    view_w, view_h = scene_w // u, scene_h // u
    card_size = (24 + rail_w + 16 + view_w + 24, card_top + view_h + 24)
    rail_steps = ("Frame", "Tiles", "Zoom", "Seam", "Tile A", "Tile B", "NMS", "Fusion")
    k = 3  # the rail is drawn at three times its size: smooth circles and lines

    def step_rail(state):
        """The vertical step list. ``rail`` is the position of the highlight (it slides between
        rows), ``fill`` how much of the current step has played."""
        rail = Image.new("RGB", (rail_w * k, view_h * k), BG)
        draw = ImageDraw.Draw(rail)
        row = view_h / total_steps
        pos, now, x = state["rail"], state["step"] - 1, 21

        def centre(n):
            return (n + 0.5) * row

        half = row / 2 - 3
        mid = centre(pos)
        box = [0, (mid - half) * k, rail_w * k - 1, (mid + half) * k]
        draw.rounded_rectangle(box, 12 * k, fill=LAVENDER)
        first, last = centre(0), centre(total_steps - 1)
        draw.line([(x * k, first * k), (x * k, last * k)], fill="#dfe3ea", width=4 * k)
        reach = min(total_steps - 1, now + state["fill"])
        for y in range(int(first * k), int(centre(reach) * k)):  # played part
            draw.line([((x - 2) * k, y), ((x + 2) * k, y)], fill=BLUE)
        for n, label in enumerate(rail_steps):
            cy = centre(n)
            near = max(0.0, 1.0 - abs(n - pos))  # 1 on the current row, sliding to 0
            tone = BLUE
            played = n <= max(now, pos)
            if near > 0.5:  # a soft ring around the current step
                ring = 9 + 7 * near
                halo = _mix(LAVENDER, BLUE, 0.28)
                box = [(x - ring) * k, (cy - ring) * k, (x + ring) * k, (cy + ring) * k]
                draw.ellipse(box, fill=halo)
            rad = 9 + 3 * near
            box = [(x - rad) * k, (cy - rad) * k, (x + rad) * k, (cy + rad) * k]
            if played:
                draw.ellipse(box, fill=tone)
            else:
                draw.ellipse(box, fill="#ffffff", outline="#cfd5df", width=2 * k)
            if played and n < now:  # done: a tick
                tick = [(x - 4, cy), (x - 1, cy + 3.5), (x + 4.5, cy - 3.5)]
                draw.line([(a * k, b * k) for a, b in tick], fill="#ffffff", width=2 * k)
            else:
                ink = "#ffffff" if played else "#9aa3b2"
                xy = (x * k, cy * k)
                _text_mid(draw, xy, str(n + 1), ui(12 * k), ink, anchor="m")
            ink = _mix("#9aa3b2" if n > now else "#6b7280", INK, near)
            _text_mid(draw, (42 * k, cy * k), label, ui(16 * k), ink)
        return rail.resize((rail_w, view_h), Image.LANCZOS)

    big = Image.new("L", (view_w * 4, view_h * 4), 0)
    ImageDraw.Draw(big).rounded_rectangle([0, 0, *(v - 1 for v in big.size)], 56, fill=255)
    view_mask = big.resize((view_w, view_h), Image.LANCZOS)
    big = Image.new("L", (card_size[0] * 4, card_size[1] * 4), 0)
    ImageDraw.Draw(big).rounded_rectangle([0, 0, *(v - 1 for v in big.size)], 72, fill=255)
    card_mask = big.resize(card_size, Image.LANCZOS)

    def blended(canvas, alpha, paint):
        """Run ``paint(layer)`` on a copy of the canvas and blend it in by ``alpha``."""
        if alpha >= 0.999:
            paint(canvas)
        elif alpha > 0.001:
            layer = canvas.copy()
            paint(layer)
            canvas.paste(Image.blend(canvas, layer, alpha))

    margin = (14, 10, 30, 34)  # transparent room left, top, right, bottom for the shadow
    shadow_size = (card_size[0] + margin[0] + margin[2], card_size[1] + margin[1] + margin[3])
    shadow = Image.new("RGBA", shadow_size, (20, 30, 60, 0))
    glow = Image.new("L", shadow_size, 0)
    glow.paste(card_mask.point(lambda v: v * 34 // 100), (margin[0] + 7, margin[1] + 11))
    shadow.putalpha(glow.filter(ImageFilter.GaussianBlur(9)))

    def with_shadow(card_image):
        """The card over its soft shadow (down and to the right), on a transparent canvas."""
        out = shadow.copy()
        out.alpha_composite(card_image, (margin[0], margin[1]))
        return out

    # the "EASI" pill, drawn at four times its size and scaled down: the letters keep their
    # spacing (hinting at 16 px pushes the I against the S)
    pill_k, pill_w, pill_h = 4, 68, 30
    pill_big = Image.new("RGBA", (pill_w * pill_k, pill_h * pill_k), (0, 0, 0, 0))
    ImageDraw.Draw(pill_big).rounded_rectangle(
        [0, 0, pill_w * pill_k - 1, pill_h * pill_k - 1], 9 * pill_k, fill=COLORS["EASI"]
    )
    _text_mid(
        ImageDraw.Draw(pill_big), (pill_w * pill_k / 2, pill_h * pill_k / 2), "EASI",
        ui(16 * pill_k), "#ffffff", anchor="m",
    )  # fmt: skip
    pill_image = pill_big.resize((pill_w, pill_h), Image.LANCZOS)

    def step_card(scene, state):
        """The other figures' light card: pill and step title, the step rail, the photo."""
        canvas = Image.new("RGB", card_size, "#ffffff")
        smooth(canvas, [0, 0, *card_size], 18, BORDER)
        smooth(canvas, [1, 1, card_size[0] - 1, card_size[1] - 1], 17, BG)
        canvas.paste(pill_image, (24, 22), pill_image)
        px, py = 24 + rail_w + 16, card_top

        def title(text):
            return lambda c: _text_mid(ImageDraw.Draw(c), (92 + 16, 37), text, ui(24), INK)

        blended(canvas, state["title_out"], title(state["title_old"]))
        blended(canvas, state["title_in"], title(state["title"]))
        canvas.paste(step_rail(state), (24, card_top))
        canvas.paste(scene.resize((view_w, view_h), Image.LANCZOS), (px, py), view_mask)

        def legend(c):
            draw = ImageDraw.Draw(c)
            x = card_size[0] - 24
            for index, name in ((1, "Tile B"), (0, "Tile A")):
                x -= int(draw.textlength(name, font=ui(16)))
                _text_mid(draw, (x, 37), name, ui(16), MUTED)
                x -= 22
                smooth(c, [x, 30, x + 15, 45], 4, HERO_TILES[index])
                x -= 18

        blended(canvas, min(1.0, state["tiles"]), legend)

        def chip(name, drop):
            def paint(c):
                draw = ImageDraw.Draw(c)
                text, fg, bg = chip_styles[name]
                w = int(draw.textlength(text, font=ui(18))) + 36
                x1, y1 = px + (view_w - w) // 2, py + view_h - 52 + round(drop)
                smooth(c, [x1, y1, x1 + w, y1 + 36], 18, bg)
                _text_mid(draw, (x1 + 18, y1 + 18), text, ui(18), fg)

            return paint

        if state["chip_old"]:
            blended(canvas, state["chip_out"], chip(state["chip_old"], 0))
        if state["chip"]:
            blended(canvas, state["chip_in"], chip(state["chip"], 10 * (1 - state["chip_in"])))
        canvas.putalpha(card_mask)  # transparent corners, for dark pages
        return with_shadow(canvas)

    def floating_cards(scene, state):
        """The photo fills the frame; the text floats over it as separate cards."""
        canvas = scene.copy()
        draw = ImageDraw.Draw(canvas)
        edge, gap = 16, 6
        seg = (scene_w - 2 * edge - gap * (total_steps - 1)) / total_steps
        for i in range(total_steps):  # one segment per step, done and current ones lit
            x1 = edge + i * (seg + gap)
            tone = "#ffffff" if i < state["step"] else "#8b8f96"
            smooth(canvas, [x1, 13, x1 + seg, 17], 2, tone)
        _text_mid(draw, (edge, 39), state["title"], ui(20), "#ffffff")

        if state["tiles"] > 0.5 and state["quiet"] <= 0:  # which colour is which tile
            x = scene_w - edge
            for index, name in ((1, "Tile B"), (0, "Tile A")):
                x -= int(draw.textlength(name, font=ui(15)))
                _text_mid(draw, (x, 39), name, ui(15), "#ffffff")
                x -= 20
                smooth(canvas, [x, 33, x + 13, 46], 4, HERO_TILES[index])
                x -= 16

        if state["chip"]:  # the label, centred at the bottom
            text, fg, bg = chip_styles[state["chip"]]
            chip_w = int(draw.textlength(text, font=ui(17))) + 32
            x1, y1 = (scene_w - chip_w) // 2, scene_h - 48
            smooth(canvas, [x1, y1, x1 + chip_w, y1 + 34], 17, bg)
            _text_mid(draw, (x1 + 16, y1 + 17), text, ui(17), fg)
        return canvas

    def render(state) -> Image.Image:
        left, top, cam_w, cam_h = state["cam"]
        left = max(0.0, min(width - cam_w, left))  # keep the camera inside the padded frame
        top = max(0.0, min(padded.size[1] - cam_h, top))
        s = scene_w / cam_w
        scene = padded.resize(
            (scene_w, scene_h),
            Image.LANCZOS if card else Image.BILINEAR,
            box=(left, top, left + cam_w, top + cam_h),
        ).convert("RGBA")

        def pt(x, y):
            return ((x - left) * s, (y - top) * s)

        def rect_px(rect):
            return [*pt(rect[0], rect[1]), *pt(rect[2], rect[3])]

        shade = Image.new("RGBA", scene.size, (0, 0, 0, 0))
        pen = ImageDraw.Draw(shade)
        # dim everything outside the tile the detector is looking at
        for name, tile in (("A", tile_a), ("B", tile_b)):
            amount = state["focus_" + name.lower()]
            if amount > 0:
                dark = int(150 * amount)
                layer = Image.new("RGBA", scene.size, (0, 0, 0, dark))
                ImageDraw.Draw(layer).rectangle(rect_px(tile), fill=(0, 0, 0, 0))
                shade = Image.alpha_composite(shade, layer)
                pen = ImageDraw.Draw(shade)
        if state["dim"] > 0:  # at the end: keep only the car bright
            layer = Image.new("RGBA", scene.size, (0, 0, 0, int(130 * state["dim"])))
            ImageDraw.Draw(layer).rectangle(rect_px(fused), fill=(0, 0, 0, 0))
            shade = Image.alpha_composite(shade, layer)
            pen = ImageDraw.Draw(shade)
        if state["grid"] > 0:  # the other tiles of the grid, thin and pale
            alpha = state["grid"]
            line = (255, 255, 255, int(200 * alpha))
            for axis, spans in enumerate((cols, rows)):
                far = scene_h if axis == 0 else scene_w
                edges = sorted({v for span in spans for v in span})
                spots = {v: round(pt(v, v)[axis]) for v in edges}
                for (_, end), (start, _) in zip(spans, spans[1:], strict=False):
                    lo, hi = spots[start], spots[end]  # the overlap of two neighbours
                    band = [lo, 0, hi, far] if axis == 0 else [0, lo, far, hi]
                    pen.rectangle(band, fill=(255, 214, 0, int(50 * alpha)))
            for axis, spans in enumerate((cols, rows)):
                far = scene_h if axis == 0 else scene_w
                for v in sorted({v for span in spans for v in span}):
                    at = round(pt(v, v)[axis])
                    if 2 < at < (scene_w if axis == 0 else scene_h) - 3:
                        ends = [at, 0, at, far] if axis == 0 else [0, at, far, at]
                        pen.line(ends, fill=line, width=u)
        if state["tiles"] > 0:
            ta = state["tiles"]
            alpha_of = {
                "A": ta * (1 - 0.6 * state["focus_b"]) * (1 - 0.8 * state["quiet"]),
                "B": ta * (1 - 0.6 * state["focus_a"]) * (1 - 0.8 * state["quiet"]),
            }
            strip = (pt(tile_b[0], top)[0], pt(tile_a[2], top)[0])
            tints = []  # blended one over the other: drawing would overwrite the dimming below
            if state["edge"] > 0 and strip[1] > strip[0]:
                tints.append(
                    ([strip[0], 0, strip[1], scene_h], (255, 255, 255, int(55 * state["edge"])))
                )
            for tile, name in ((tile_a, "A"), (tile_b, "B")):
                tints.append((rect_px(tile), (*_rgb(colors[name]), int(52 * alpha_of[name]))))
            for area, tint in tints:
                layer = Image.new("RGBA", scene.size, (0, 0, 0, 0))
                ImageDraw.Draw(layer).rectangle(area, fill=tint)
                shade = Image.alpha_composite(shade, layer)
            below, shade = shade, Image.new("RGBA", scene.size, (0, 0, 0, 0))
            pen = ImageDraw.Draw(shade)
            # Outlines. The two tiles share one row, so their top and bottom edges coincide over
            # the overlap: draw each tile's own stretch in its colour and alternate the two
            # colours (dashes) over the shared stretch, so neither colour hides the other.
            lw = 4 * u
            ax1, ay1, ax2, ay2 = rect_px(tile_a)
            bx1, by1, bx2, by2 = rect_px(tile_b)
            col_a = (*_rgb(colors["A"]), int(255 * alpha_of["A"]))
            col_b = (*_rgb(colors["B"]), int(255 * alpha_of["B"]))
            for x1, x2, col in ((ax1, bx1, col_a), (ax2, bx2, col_b)):  # own, unshared stretch
                if x2 > x1:
                    for y in (ay1, ay2 - lw):
                        pen.rectangle([x1, y, x2, y + lw - 1], fill=col)
            dash = 12.0 * u
            x = bx1
            index = 0
            while x < ax2:  # shared stretch, alternating A, B, A, B ...
                x_end = min(x + dash, ax2)
                for y in (ay1, ay2 - lw):
                    pen.rectangle(
                        [x, y, x_end, y + lw - 1], fill=col_a if index % 2 == 0 else col_b
                    )
                x, index = x_end, index + 1
            for x1, x2, rect_col in (
                (ax1, ax1 + lw - 1, col_a),
                (ax2 - lw + 1, ax2, col_a),
                (bx1, bx1 + lw - 1, col_b),
                (bx2 - lw + 1, bx2, col_b),
            ):
                pen.rectangle([x1, ay1, x2, ay2], fill=rect_col)
            legend_alpha = float(ta > 0.5 and state["quiet"] <= 0)  # on or off, never half-faded
            if legend_alpha > 0 and not floating:  # which colour is which tile
                tag_ws = [int(pen.textlength(n, font=font(13))) + 18 for n in ("Tile A", "Tile B")]
                tag_x0 = scene_w - 10 - sum(tag_ws) - 8 if floating else 10
                for index, name in enumerate(("Tile A", "Tile B")):
                    tag_w = tag_ws[index]
                    tag_x = (
                        tag_x0 + sum(tag_ws[:index]) + 8 * index if floating else 10 + index * 86
                    )
                    smooth(
                        shade, [tag_x, 10, tag_x + tag_w, 36], 8, (*_rgb(HERO_TILES[index]), 255)
                    )
                    white = (255, 255, 255, 255)
                    _text_mid(pen, (tag_x + 9, 23), name, font(13), white)
        if state["tiles"] > 0:
            shade = Image.alpha_composite(below, shade)
        scene = Image.alpha_composite(scene, shade)
        if floating and not card:  # the photo darkens softly behind the title, under the boxes
            scene.paste((0, 0, 0, 255), (0, 0), top_fade)

        top_layer = Image.new("RGBA", scene.size, (0, 0, 0, 0))
        pen = ImageDraw.Draw(top_layer)
        morph = state["morph"]
        drawn = []  # (rect, colour, alpha, tag text, tag alpha)
        for index, piece in enumerate(pieces[:2]):
            alpha = state["p1"] if index == 0 else state["p2"]
            if alpha <= 0:
                continue
            rect = [piece[i] + (fused[i] - piece[i]) * morph for i in range(4)]
            color = _mix(HERO_PIECES_ANIM[index % 2], BLUE, morph)
            # tags switch on and off instead of fading: a half-faded tag is unreadable
            if morph < 0.2:
                tag, tag_alpha = f"Piece {index + 1}", float(alpha > 0.85)
            elif index == 0 and morph > 0.8:
                tag, tag_alpha = "One box", 1.0
            else:
                tag, tag_alpha = "", 0.0
            if card:  # keep each colour while the boxes slide, turn blue as they meet
                color = _mix(HERO_PIECES_ANIM[index % 2], BLUE, _ease(max(0.0, morph * 2 - 1)))
                if morph < 0.3:
                    tag = f"Piece {index + 1}"
                    tag_alpha = max(0.0, alpha * 2 - 1) * (1 - morph / 0.3)
                elif index == 0 and morph > 0.7:
                    tag, tag_alpha = "One box", (morph - 0.7) / 0.3
                else:
                    tag, tag_alpha = "", 0.0
            drawn.append((rect, color, alpha, tag, tag_alpha))
        for rect, color, alpha, _, _ in drawn:
            pen.rectangle(rect_px(rect), fill=(*color, int(46 * alpha)))
        for rect, color, alpha, text, tag_alpha in drawn:
            pen.rectangle(rect_px(rect), outline=(*color, int(255 * alpha)), width=5 * u)
            if not text or tag_alpha <= 0:
                continue
            x1, y1, x2, y2 = rect_px(rect)
            tag_w = int(pen.textlength(text, font=ui(16 * u))) + 20 * u
            right = text == "Piece 2"
            tag_x = max(x1, x2 - tag_w) if right else x1
            tag_y = y1 - 30 * u if y1 > 46 * u else y2 + 4 * u
            a = int(255 * max(0.0, min(1.0, tag_alpha)))
            tag_box = [tag_x, tag_y, tag_x + tag_w, tag_y + 26 * u]
            smooth(top_layer, tag_box, 8 * u, (*color, a))
            xy = (tag_x + 10 * u, tag_y + 13 * u)
            _text_mid(pen, xy, text, ui(16 * u), (255, 255, 255, a))
        scene = Image.alpha_composite(scene, top_layer).convert("RGB")

        if card:
            return step_card(scene, state)
        if floating:
            return floating_cards(scene, state)
        canvas = Image.new("RGB", size, BG)
        draw = ImageDraw.Draw(canvas)
        draw.rounded_rectangle(
            [1, 1, size[0] - 2, size[1] - 2], 18, outline=BORDER, width=2, fill=BG
        )
        step_label = f"Step {state['step']} of {total_steps}"
        _text_mid(draw, (margin, 22), step_label, font(13), COLORS["EASI"])
        _text_mid(draw, (margin, 44), state["title"], font(19), INK)
        _rounded_paste(canvas, scene, (margin, header), radius=12)
        if state["chip"]:
            text, fg, bg = chip_styles[state["chip"]]
            chip_w = int(draw.textlength(text, font=font(17))) + 28
            _chip(draw, margin + (scene_w - chip_w) // 2, header + scene_h - 52, text, fg, bg, 17)
        bar_y = header + scene_h + 20
        draw.rounded_rectangle([margin, bar_y, size[0] - margin, bar_y + 6], 3, fill=BORDER)
        done = int((size[0] - 2 * margin) * state["progress"])
        if done > 6:
            draw.rounded_rectangle(
                [margin, bar_y, margin + done, bar_y + 6], 3, fill=COLORS["EASI"]
            )
        centre = size[0] / 2
        notes = (
            "YOLO11n, 640 px tiles, 20% overlap.",
            CREDIT,
        )
        for row, note in enumerate(notes):
            xy = (centre, bar_y + 22 + 16 * row)
            _text_mid(draw, xy, note, font(11, bold=False), MUTED, anchor="m")
        return canvas

    # ---- the timeline: (state, milliseconds) ------------------------------------------------
    base = {
        "cam": full, "grid": 0.0, "tiles": 0.0, "focus_a": 0.0, "focus_b": 0.0, "dim": 0.0,
        "edge": 0.0, "quiet": 0.0,
        "p1": 0.0, "p2": 0.0, "morph": 0.0, "step": 1, "title": "", "sub": "", "chip": None,
        "progress": 0.0,
    }  # fmt: skip
    timeline: list[tuple[dict, int]] = []
    step_ms = 33 if card else 90  # the card runs at about 30 frames a second

    def add(duration: int, **changes):
        state = {**base, **changes}
        base.update(changes)
        timeline.append((state, duration))

    def ramp(count: int, make):
        count = round(count * 3) if card else count
        for i in range(1, count + 1):
            add(step_ms, **make(_ease(i / count), i / count))

    add(1100, title="The full frame", sub="A 4K photo: far bigger than the detector's input.",
        step=1, progress=0.0)  # fmt: skip
    ramp(10, lambda e, f: dict(
        title="Cut into overlapping tiles", step=2,
        sub="Each tile is 640 px. Two neighbours are filled in: tile A and tile B.",
        grid=e, tiles=e, progress=0.06 + 0.06 * f))  # fmt: skip
    add(1500, progress=0.12)

    zoom = 14

    def zoom_state(e, f):
        cam_w = full[2] * (car[2] / full[2]) ** e
        cam_h = cam_w / aspect
        # the camera's centre follows its width, so the zoom heads straight for the car
        rest = (cam_w - car[2]) / (full[2] - car[2])
        fcx = car[0] + car[2] / 2 + (full[0] + full[2] / 2 - car[0] - car[2] / 2) * rest
        fcy = car[1] + car[3] / 2 + (full[1] + full[3] / 2 - car[1] - car[3] / 2) * rest
        return dict(
            title="Zoom in on the overlap", step=3,
            sub=f"The blue and the orange tile share a {overlap_px} px strip.",
            cam=(fcx - cam_w / 2, fcy - cam_h / 2, cam_w, cam_h),
            grid=1 - _ease(f * 2), progress=0.12 + 0.2 * f)  # fmt: skip

    ramp(zoom, zoom_state)
    base["cam"] = car
    ramp(6, lambda e, f: dict(
        title="A car sits across the seam", step=4, edge=e, chip="overlap",
        sub="One car is cut by the edge of tile A and the edge of tile B.",
        progress=0.34 + 0.02 * f))  # fmt: skip
    add(1900, progress=0.36)
    add(200, chip=None)
    ramp(8, lambda e, f: dict(
        title="Tile A only sees the left part", step=5,
        sub="The detector works on one tile at a time: outside the tile it sees nothing.",
        focus_a=e, p1=e, chip="a", progress=0.34 + 0.12 * f))  # fmt: skip
    add(1700, progress=0.46)
    ramp(8, lambda e, f: dict(
        title="Tile B only sees the right part", step=6,
        sub="Its box stops at the tile edge too.",
        focus_a=1 - e, focus_b=e, p2=e, chip="b", progress=0.46 + 0.12 * f))  # fmt: skip
    add(1700, progress=0.58)
    ramp(6, lambda e, f: dict(
        title="Standard NMS keeps both pieces", step=7,
        sub="Two partial boxes for one car.",
        focus_b=1 - e, quiet=0.7 * e, chip="both", progress=0.58 + 0.1 * f))  # fmt: skip
    add(1700, progress=0.68)
    ramp(14, lambda e, f: dict(
        title="EASI fuses them across the seam", step=8,
        sub="A piece cut by a tile edge merges with the piece that continues past it.",
        morph=e, dim=e, edge=1 - e, quiet=0.7 + 0.3 * e,
        chip="fused" if e > 0.5 else "both",
        progress=0.68 + 0.32 * f))  # fmt: skip
    add(800 if card else 4000, progress=1.0)  # the card opens on this result again: no pause here

    if card:  # split the pauses, so the rail keeps moving, and time each step
        split = []
        for state, ms in timeline:
            parts = max(1, round(ms / 66)) if ms > 150 else 1
            split += [(state, ms // parts)] * parts
        total = {}
        for state, ms in split:
            total[state["step"]] = total.get(state["step"], 0) + ms
        timeline, clock, spent, current = [], 0, 0, 1
        shown = {"title": ["", "", -1000], "chip": [None, None, -1000]}  # now, before, since
        shown["title"][0] = split[0][0]["title"]
        for state, ms in split:
            if state["step"] != current:
                current, spent = state["step"], 0
            slide = _ease(min(1.0, (spent + ms) / 560)) if current > 1 else 1.0
            extra = {"rail": current - 2 + slide, "fill": spent / total[current]}
            for key, record in shown.items():
                if state[key] != record[0]:
                    record[:] = [state[key], record[0], clock]
                t = min(1.0, (clock - record[2] + ms) / 360)
                extra[key + "_old"] = record[1]
                extra[key + "_out"] = max(0.0, 1 - 2 * t)  # the old one leaves first
                extra[key + "_in"] = _ease(max(0.0, 2 * t - 1))
            timeline.append(({**state, **extra}, ms))
            spent, clock = spent + ms, clock + ms
    frames = [render(state) for state, _ in timeline]
    durations = [ms for _, ms in timeline]
    if card:
        # open on the finished result (one box), so the first seconds and a still of the first
        # frame show what the library is about. The story ends on that same frame, so the loop
        # is seamless there; the only cut is from the result back to the plain photo. No
        # cross-fades: a blend of two frames lays one caption over the other.
        frames = [frames[-1], *frames]
        durations = [1400, *durations]
    if card:
        # about 15 frames a second and a lower quality halve the file; the frame time is kept
        frames, durations = _join_short_frames(frames, durations)
        _save_webp(path, frames, durations, quality=60)
        print(
            f"wrote {path.relative_to(ROOT)} ({path.stat().st_size / 1024:.0f} KB, "
            f"{len(frames)} frames, {sum(durations) / 1000:.1f} s)"
        )
        return
    # one shared palette, so regions that do not change stay byte-identical between frames and
    # the GIF stores only what moves
    sample = [frames[0], frames[len(frames) // 4], frames[len(frames) // 2], frames[-1]]
    strip = Image.new("RGB", (size[0], size[1] * len(sample)))
    for index, item in enumerate(sample):
        strip.paste(item, (0, index * size[1]))
    photo = strip.quantize(colors=150, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    theme = [
        BG, CARD, INK, MUTED, GRID, BORDER, LAVENDER, TINT_BLUE, "#ffffff", BLUE, LIGHT_BLUE,
        HERO_TWICE, *HERO_TILES, TINT_TILE_A, TINT_TILE_B,
    ]  # fmt: skip
    palette_colors = [_rgb(item) for item in theme]
    for index in (0, 1):  # the pieces' colours on their way to the fused box's blue
        palette_colors += [_mix(HERO_PIECES_ANIM[index], BLUE, step / 5) for step in range(1, 5)]
    flat = list(photo.getpalette()[: 150 * 3])
    for colour in palette_colors[: 256 - 150]:
        flat += list(colour)
    shared = Image.new("P", (1, 1))
    shared.putpalette(flat)
    palettes = [item.quantize(palette=shared, dither=Image.Dither.NONE) for item in frames]
    palettes[0].save(
        path,
        save_all=True,
        append_images=palettes[1:],
        duration=durations,
        loop=0,
        optimize=True,
        disposal=1,
    )
    # the same animation in full colour: a GIF is limited to 256 colours, which posterises the
    # photo and roughens the small text; an animated WebP has neither limit
    webp = path.with_suffix(".webp")
    frames[0].save(
        webp,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        quality=97,
        method=6,
    )
    print(f"wrote {webp.relative_to(ROOT)} ({webp.stat().st_size / 1024:.0f} KB)")
    print(
        f"wrote {path.relative_to(ROOT)} ({path.stat().st_size / 1024:.0f} KB, "
        f"{len(frames)} frames, {sum(durations) / 1000:.1f} s)"
    )


# Fine-tuned yolo11s, VisDrone val (548 images), FP16, 640 px tiles. AP from the accuracy
# JSON files of the FP16 run on the release commit (bench_runs/fp16acc: acc/, multilabel/acc/
# and zoom/acc/). Method names in the JSON in brackets.
LADDER = [
    ("default", 0.3341),  # easi:seam_wbf
    ("+ flip TTA", 0.3447),  # easi:seam_wbf+flip
    ("+ multi-label", 0.3478),  # easi:seam_wbf+ml
    ("+ full-frame pass 1280", 0.3503),  # easi:seam_wbf+full1280
    ("+ zoom 1280", 0.3624),  # easi:seam_wbf+zoom1280
    ("zoom + full pass + multi-label", 0.3782),  # easi:seam_wbf+zoom1280+full1280+ml
]


def ladder_chart_svg() -> str:
    """Accuracy modes: each bar is the gain over the default, so the bars start at zero gain."""
    base, best = LADDER[0][1], max(value for _, value in LADDER)
    x0, top, row_h, full = 370, 124, 64, 560
    out = []
    for row, (name, value) in enumerate(LADDER):
        y = top + row * row_h
        combined, default = value == best, row == 0
        if combined:
            out.append(
                f'<rect x="20" y="{y}" width="1160" height="{row_h - 4}" rx="16" '
                f'fill="{LAVENDER}"/>'
            )
        label = name.removeprefix("+ ")
        label = label[:1].upper() + label[1:]
        out.append(
            f'<text x="36" y="{y + 37}" font-size="20" font-weight="{800 if combined else 600}" '
            f'fill="{INK}">{label}</text>'
        )
        length = full * (value - base) / (best - base)
        out.append(_bar(x0, y + 18, full, 24, "#dfe3ea", 0.55))
        if default:
            out.append(f'<circle cx="{x0 + 12}" cy="{y + 30}" r="12" fill="#9b9a95"/>')
        else:
            out.append(_bar(x0, y + 18, length, 24, BLUE if combined else LIGHT_BLUE))
            out.append(f'<circle cx="{x0 + length - 12:.1f}" cy="{y + 30}" r="7" fill="#ffffff"/>')
        color = BLUE
        gain = "baseline" if default else f"+{(value - base) * 100:.2f}"
        out.append(
            f'<text x="{x0 + full + 24}" y="{y + 38}" font-size="24" font-weight="800" '
            f'fill="{INK}">{value:.4f}</text>'
            f'<text x="1164" y="{y + 37}" font-size="{17 if default else 21}" '
            f'font-weight="700" fill="{MUTED if default else color}" '
            f'text-anchor="end">{gain}</text>'
        )
    out.append(
        f'<text x="{x0 + full + 24}" y="96" font-size="17" fill="{MUTED}">AP</text>'
        f'<text x="1164" y="96" font-size="17" fill="{MUTED}" text-anchor="end">Gain x100</text>'
    )
    foot = top + row_h * len(LADDER) + 14
    out.append(f'<path d="M36 {foot}H1164" stroke="{BORDER}"/>')
    ly = foot + 36
    out.append(f'<circle cx="46" cy="{ly}" r="10" fill="#9b9a95"/>')
    for x, text in ((68, "Default"), (220, "One mode added"), (446, "Modes combined")):
        out.append(
            f'<text x="{x}" y="{ly + 6}" font-size="17" font-weight="600" '
            f'fill="{INK}">{text}</text>'
        )
    for x, fill in ((164, LIGHT_BLUE), (390, BLUE)):
        out.append(_bar(x, ly - 9, 44, 18, fill))
        out.append(f'<circle cx="{x + 35}" cy="{ly}" r="5" fill="#ffffff"/>')
    out.append(
        f'<text x="1164" y="{ly + 6}" font-size="17" fill="{MUTED}" text-anchor="end">'
        "Bar length = gain over the default</text>"
    )
    facts = (
        ("Model", "Fine-tuned yolo11s"),
        ("Tiles", "640 px"),
        ("Precision", "FP16"),
        ("Data", "VisDrone val, 548 images"),
        ("Code", "v0.1 release"),
        ("Time cost", "See Tuning"),
    )
    y = ly + 34
    out.append(_fact_boxes(facts, 36, y, 1128))
    return _chart_svg(
        y + 62 + 30,
        "Accuracy modes",
        "VisDrone val AP, higher is better. Every mode is opt-in.",
        "VisDrone val AP: " + "; ".join(f"{name} {value:.4f}" for name, value in LADDER),
        "",
        "".join(out),
    )


# Precision-recall curves, VisDrone test-dev, fine-tuned yolo11s FP16: the points come from
# docs/benchmarks/pr-curves-test-dev.json, written by benchmarks/pr_curves.py from the detections
# of the Kaggle prpoints run (bench_runs/kaggle_prpoints). (method, label, colour, width, dash)
PR_CURVES = [
    ("supervision", "supervision / obss/sahi NMS-IoU", COLORS["supervision"], 3, ""),
    ("ultralytics-tile", "Ultralytics tile", COLORS["Ultralytics tile"], 3, ""),
    ("easi:seam_wbf", "EASI default", LIGHT_BLUE, 4.5, ""),
    ("easi:seam_wbf+zoom1280", "EASI + zoom 1280", BLUE, 4.5, ""),
    ("easi:seam_wbf+zoom1280+full1280+ml", "EASI zoom + full pass + multi-label", "#0b1f66", 3.5,
     "10 7"),
]  # fmt: skip
PR_JSON = ROOT / "docs" / "benchmarks" / "pr-curves-test-dev.json"


def pr_curve_svg() -> str | None:
    """Precision against recall over every confidence threshold; dots mark confidence 0.3."""
    import json

    if not PR_JSON.exists():
        return None
    data = json.loads(PR_JSON.read_text(encoding="utf-8"))
    curves = data["curves"]
    x_lo, x_hi, y_lo, y_hi = 0.40, 0.78, 0.30, 0.90  # every curve ends above precision 0.30
    left, right, top, bottom = 104, 1164, 140, 640

    def px(r: float) -> float:
        return left + (r - x_lo) / (x_hi - x_lo) * (right - left)

    def py(p: float) -> float:
        return bottom - (p - y_lo) / (y_hi - y_lo) * (bottom - top)

    out = []
    for i in range(8):  # recall grid 0.40 .. 0.75
        r = x_lo + 0.05 * i
        out.append(
            f'<path d="M{px(r):.1f} {top}V{bottom}" stroke="{GRID}"/>'
            f'<text x="{px(r):.1f}" y="{bottom + 30}" font-size="16" fill="{MUTED}" '
            f'text-anchor="middle">{r:.2f}</text>'
        )
    for i in range(7):  # precision grid 0.30 .. 0.90
        p = y_lo + 0.1 * i
        out.append(
            f'<path d="M{left} {py(p):.1f}H{right}" stroke="{GRID}"/>'
            f'<text x="{left - 12}" y="{py(p) + 6:.1f}" font-size="16" fill="{MUTED}" '
            f'text-anchor="end">{p:.2f}</text>'
        )
    out.append(
        f'<text x="{(left + right) / 2}" y="{bottom + 62}" font-size="18" font-weight="600" '
        f'fill="{INK}" text-anchor="middle">Recall (share of objects found)</text>'
        f'<text x="{left - 70}" y="{(top + bottom) / 2}" font-size="18" font-weight="600" '
        f'fill="{INK}" text-anchor="middle" transform="rotate(-90 {left - 70} '
        f'{(top + bottom) / 2})">Precision</text>'
    )
    # the default's recall at 0.3, and each EASI curve's precision there
    ref_r, ref_p = curves["easi:seam_wbf"]["at_conf"]

    zoom_p = curves["easi:seam_wbf+zoom1280"]["p_at_default_recall"]
    out.append(
        f'<path d="M{px(ref_r):.1f} {top}V{bottom}" stroke="{MUTED}" stroke-width="2" '
        f'stroke-dasharray="6 6"/>'
    )
    for method, _label, color, width, dash in PR_CURVES:
        pts = [(r, p) for r, p in curves[method]["points"] if x_lo <= r <= x_hi]
        path = "M" + "L".join(f"{px(r):.1f} {py(p):.1f}" for r, p in pts)
        dashed = f' stroke-dasharray="{dash}"' if dash else ""
        out.append(
            f'<path d="{path}" fill="none" stroke="{color}" stroke-width="{width}" '
            f'stroke-linejoin="round" stroke-linecap="round"{dashed}/>'
        )
    for method, _label, color, _width, _dash in PR_CURVES:  # dots on top of every line
        r, p = curves[method]["at_conf"]
        out.append(
            f'<circle cx="{px(r):.1f}" cy="{py(p):.1f}" r="8" fill="#ffffff" stroke="{color}" '
            f'stroke-width="4"/>'
        )
    for p, color in ((zoom_p, BLUE), (ref_p, LIGHT_BLUE)):
        out.append(f'<circle cx="{px(ref_r):.1f}" cy="{py(p):.1f}" r="6" fill="{color}"/>')
    # callout in the empty space above the curves, right of the dashed line
    cx, cy = px(ref_r) + 18, top + 8
    out.append(
        f'<rect x="{cx}" y="{cy}" width="360" height="112" rx="12" fill="{CARD}" '
        f'stroke="{BORDER}"/>'
        f'<text x="{cx + 18}" y="{cy + 30}" font-size="16" fill="{MUTED}">'
        f"At the default's recall at conf 0.3 ({ref_r:.3f})</text>"
        f'<text x="{cx + 18}" y="{cy + 62}" font-size="19" font-weight="800" fill="{BLUE}">'
        f"EASI + zoom 1280: precision {zoom_p:.3f}</text>"
        f'<text x="{cx + 18}" y="{cy + 92}" font-size="19" font-weight="700" fill="{INK}">'
        f"EASI default: precision {ref_p:.3f}</text>"
    )
    # legend, two columns
    ly = bottom + 100
    for i, (_method, label, color, width, dash) in enumerate(PR_CURVES):
        x, y = 36 + (i % 2) * 580, ly + (i // 2) * 34
        dashed = f' stroke-dasharray="{dash}"' if dash else ""
        out.append(
            f'<path d="M{x} {y}H{x + 44}" stroke="{color}" stroke-width="{max(width, 4)}" '
            f'stroke-linecap="round"{dashed}/>'
            f'<text x="{x + 58}" y="{y + 6}" font-size="17" font-weight="600" '
            f'fill="{INK}">{label}</text>'
        )
    y = ly + 34 * 2
    out.append(
        f'<circle cx="{616 + 22}" cy="{y}" r="8" fill="#ffffff" stroke="{MUTED}" '
        f'stroke-width="4"/><text x="{616 + 58}" y="{y + 6}" font-size="17" font-weight="600" '
        f'fill="{INK}">Confidence 0.3</text>'
    )
    facts = (
        ("Model", "Fine-tuned yolo11s"),
        ("Tiles", "640 px"),
        ("Precision", "FP16"),
        ("Data", "VisDrone test-dev, 1610 images"),
        ("Match", "IoU 0.5"),
        ("Code", "v0.1 release"),
    )
    y += 36
    out.append(_fact_boxes(facts, 36, y, 1128))
    return _chart_svg(
        y + 62 + 30,
        "Precision at the same recall",
        "Each curve sweeps the confidence threshold. Higher curve = fewer false boxes "
        "for the same objects found.",
        f"Precision-recall curves, VisDrone test-dev: at the default's recall {ref_r:.3f}, "
        f"EASI default precision {ref_p:.3f}, EASI + zoom 1280 {zoom_p:.3f}",
        "",
        "".join(out),
    )


# Median milliseconds per stage of EASI on one 4K frame: yolo11n, FP16, 640 px tiles, batch 16,
# RTX 3090 (the v0.1 release run, bench_runs/rc14_merged/speed/speed-cuda-2026-11-23T123035+0000
# .json, the run behind the headline rows). Stage medians need not add up to the frame median.
PIPELINE = [  # (name, what it does, ms with the frame in CPU memory, ms with it already on the GPU)
    ("Upload", ("Frame copied once", "from CPU memory", "to the GPU"), 4.85, None),
    ("Prepare", ("Tile grid computed", "on the device"), 0.19, 0.08),
    ("Slice", ("Tiles cropped from", "the frame tensor,", "in batches of 16"), 0.69, 0.62),
    ("Detect", ("One detector call", "per batch of tiles", "(FP16 on CUDA)"), 16.4, 16.3),
    ("Shift", ("Tile boxes moved to", "frame coordinates"), 0.77, 0.73),
    ("Fuse", ("Seam-aware merge,", "run where it is", "faster: CPU or GPU"), 0.39, 0.32),
]
PIPELINE_TOTALS = (23.0, 18.6)  # frame median: frame from CPU memory, frame already on the GPU


def pipeline_svg() -> str:
    """The GPU pipeline: six stage cards with their measured time, then the share of the frame
    time as a bar, with the frame in CPU memory and already on the GPU."""
    n, gap = len(PIPELINE), 19.2
    card_w = (1128 - gap * (n - 1)) / n
    top, card_h = 158, 178
    shades = ("#8ea9ee", "#b3bfd3", "#9aa9c2", BLUE, "#c8d0de", "#7e8fae")
    out = []

    def label(x1, x2, text):
        out.append(
            f'<path d="M{x1:.1f} {top - 14}H{x2:.1f}" stroke="{BORDER}" stroke-width="3" '
            f'stroke-linecap="round"/><text x="{(x1 + x2) / 2:.1f}" y="{top - 24}" '
            f'font-size="16" font-weight="600" fill="{MUTED}" text-anchor="middle">{text}</text>'
        )

    for i, (name, lines, host, _) in enumerate(PIPELINE):
        x = 36 + i * (card_w + gap)
        main = name == "Detect"
        out.append(
            f'<rect x="{x:.1f}" y="{top}" width="{card_w:.1f}" height="{card_h}" rx="16" '
            f'fill="{LAVENDER if main else CARD}" stroke="{"#c9d6f2" if main else BORDER}" '
            f'filter="url(#soft)"/>'
            f'<circle cx="{x + 28:.1f}" cy="{top + 30}" r="14" fill="{shades[i]}"/>'
            f'<text x="{x + 28:.1f}" y="{top + 36}" font-size="15" font-weight="800" '
            f'fill="#ffffff" text-anchor="middle">{i + 1}</text>'
            f'<text x="{x + 52:.1f}" y="{top + 36}" font-size="20" font-weight="800" '
            f'fill="{INK}">{name}</text>'
        )
        for k, text in enumerate(lines):
            out.append(
                f'<text x="{x + 18:.1f}" y="{top + 72 + 20 * k}" font-size="14.5" '
                f'fill="{MUTED}">{text}</text>'
            )
        out.append(
            f'<text x="{x + 18:.1f}" y="{top + card_h - 18}" font-size="32" font-weight="800" '
            f'fill="{BLUE if main else INK}">{host:.1f}<tspan dx="5" font-size="16" '
            f'font-weight="600" fill="{MUTED}">ms</tspan></text>'
        )
        if i < n - 1:
            ax = x + card_w + gap / 2
            out.append(
                f'<path d="M{ax - 3:.1f} {top + card_h / 2 - 7}l7 7l-7 7" fill="none" '
                f'stroke="{BLUE}" stroke-width="3.5" stroke-linecap="round" '
                f'stroke-linejoin="round"/>'
            )
    xs = [36 + i * (card_w + gap) for i in range(n)]
    label(xs[0], xs[0] + card_w, "CPU to GPU")
    label(xs[1], xs[4] + card_w, "On the GPU")
    label(xs[5], xs[5] + card_w, "Merge")

    # the time panel: a big number and a bar per case, on one pixel scale
    sums = [sum(row[2] for row in PIPELINE), sum(row[3] or 0 for row in PIPELINE)]
    bx, bw = 330.0, 800.0
    scale = bw / sums[0]
    py = top + card_h + 28
    panel_h = 232
    out.append(
        f'<rect x="36" y="{py}" width="1128" height="{panel_h}" rx="20" fill="#f3f6fc" '
        f'stroke="#dbe4f5" filter="url(#soft)"/>'
    )
    cases = (
        ("Frame in CPU memory", 2, PIPELINE_TOTALS[0]),
        ("Frame on the GPU", 3, PIPELINE_TOTALS[1]),
    )
    bar_y = []
    for case, (text, column, total) in enumerate(cases):
        y = py + 34 + case * 98
        bar_y.append(y)
        out.append(
            f'<text x="62" y="{y + 28}" font-size="38" font-weight="800" fill="{BLUE}">'
            f'{total:.1f}<tspan dx="6" font-size="18" font-weight="700" fill="{MUTED}">ms'
            f"</tspan></text>"
            f'<text x="62" y="{y + 54}" font-size="15" fill="{MUTED}">{text}, '
            f"{1000 / total:.0f} frames/s</text>"
        )
        clip = f"bar{case}"
        out.append(
            f'<clipPath id="{clip}"><rect x="{bx}" y="{y}" width="{sums[case] * scale:.1f}" '
            f'height="40" rx="20"/></clipPath><g clip-path="url(#{clip})">'
        )
        x, edges = bx, []
        for i, row in enumerate(PIPELINE):
            ms = row[column]
            if not ms:
                continue
            w = ms * scale
            out.append(
                f'<rect x="{x:.1f}" y="{y}" width="{w:.1f}" height="40" fill="{shades[i]}"/>'
            )
            if w > 110:
                ink = INK if i == 0 else "#ffffff"
                extra = f" ({ms / total * 100:.0f}%)" if i == 3 else ""
                out.append(
                    f'<text x="{x + w / 2:.1f}" y="{y + 26}" font-size="16" font-weight="700" '
                    f'fill="{ink}" text-anchor="middle">{row[0]} {ms:.1f} ms{extra}</text>'
                )
            edges.append((i, x, x + w, ms))
            if x > bx:
                out.append(f'<path d="M{x:.1f} {y}v40" stroke="#f3f6fc" stroke-width="2"/>')
            x += w
        out.append("</g>")
        # brackets under the thin stages: before and after the detector
        for group, names in (((1, 2), "Prepare + Slice"), ((4, 5), "Shift + Fuse")):
            parts = [e for e in edges if e[0] in group]
            if not parts:
                continue
            x1, x2 = parts[0][1], parts[-1][2]
            ms = sum(e[3] for e in parts)
            tx = x1 if group[0] == 1 else x2
            out.append(
                f'<path d="M{x1:.1f} {y + 48}v6h{x2 - x1:.1f}v-6" fill="none" stroke="#8fa0bd" '
                f'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>'
                f'<text x="{tx:.1f}" y="{y + 72}" font-size="14" fill="{MUTED}" '
                f'text-anchor="{"start" if group[0] == 1 else "end"}">{names} {ms:.1f} ms</text>'
            )
    # what the upload costs: the gap between the two bars' ends
    saved = PIPELINE_TOTALS[0] - PIPELINE_TOTALS[1]
    xa, xb = bx + sums[1] * scale, bx + sums[0] * scale
    out.append(
        f'<path d="M{xa:.1f} {bar_y[1] + 6}V{bar_y[0] + 46}" stroke="{BLUE}" stroke-width="2" '
        f'stroke-dasharray="4 4"/>'
        f'<text x="{(xa + xb) / 2:.1f}" y="{bar_y[1] + 25}" font-size="14" font-weight="700" '
        f'fill="{BLUE}" text-anchor="middle">No upload, {saved:.1f} ms less</text>'
    )
    key_y = py + panel_h
    facts = (
        ("Model", "yolo11n, FP16"),
        ("Frame", "4K, 3840 x 2160"),
        ("Tiles", "32 of 640 px, 20% overlap"),
        ("Batch", "16 tiles"),
        ("GPU", "RTX 3090"),
        ("Timing", "Median of 10, 2 warm-ups"),
    )
    fy = key_y + 24
    out.append(_fact_boxes(facts, 36, fy, 1128))
    return _chart_svg(
        fy + 62 + 30,
        "GPU pipeline",
        "Where one 4K frame spends its time. Stage times are medians and need not add up to the"
        " frame time.",
        "EASI stages per 4K frame: "
        + "; ".join(f"{row[0]} {row[2]:.1f} ms" for row in PIPELINE)
        + f". Frame time {PIPELINE_TOTALS[0]} ms from CPU memory, {PIPELINE_TOTALS[1]} ms "
        "already on the GPU",
        "",
        "".join(out),
    )


# obss/sahi's own durations_in_seconds on the same frame, run and file as PIPELINE (means, ms).
# supervision and Ultralytics tile report no stage timings.
SAHI_STAGES = {"slice": 0.12, "prediction": 111.96, "postprocess": 1.93}


def library_time_svg() -> str:
    """One 4K frame in each library on one time scale, split into stages where the run has them."""
    totals = _run_medians(*SPEED_RUNS["pytorch"], "4k")
    easi = {name: host for name, _, host, _ in PIPELINE}
    colours = ("#8ea9ee", BLUE, "#7e8fae", "#c9cdd6")  # before, detector, after, not split
    split = {  # library: (stage widths: before, detector, after), the numbers written out
        "EASI": (
            (
                easi["Upload"] + easi["Prepare"] + easi["Slice"],
                easi["Detect"],
                easi["Shift"] + easi["Fuse"],
            ),
            f"upload {easi['Upload']:.1f}  ·  prepare + slice "
            f"{easi['Prepare'] + easi['Slice']:.1f}  ·  detect {easi['Detect']:.1f}  ·  "
            f"shift + fuse {easi['Shift'] + easi['Fuse']:.1f} ms",
        ),
        "obss/sahi": (
            tuple(SAHI_STAGES.values()),
            "  ·  ".join(f"{k} {v:.1f}" for k, v in SAHI_STAGES.items()) + " ms",
        ),
    }
    order = sorted(totals, key=totals.get)
    longest = max(max(totals.values()), sum(SAHI_STAGES.values()))
    bx, bw, top, row_h = 300.0, 690.0, 166, 100
    out = []
    x = 36
    for colour, text in zip(
        colours,
        ("Before the detector", "Detector", "After the detector", "Total only, no stage timings"),
        strict=True,
    ):
        out.append(
            f'<rect x="{x}" y="122" width="18" height="18" rx="5" fill="{colour}"/>'
            f'<text x="{x + 26}" y="136" font-size="15" fill="{MUTED}">{text}</text>'
        )
        x += 26 + len(text) * 7.4 + 34
    for i, name in enumerate(order):
        y = top + i * row_h
        main_row = name == "EASI"
        total = totals[name]
        ratio = total / totals["EASI"]
        out.append(
            f'<rect x="36" y="{y}" width="1128" height="{row_h - 12}" rx="14" '
            f'fill="{"#edf1fa" if main_row else CARD}" '
            f'stroke="{"#c9d6f2" if main_row else BORDER}" filter="url(#soft)"/>'
            f'<text x="58" y="{y + 38}" font-size="20" font-weight="800" '
            f'fill="{BLUE if main_row else INK}">{name}</text>'
            f'<text x="58" y="{y + 63}" font-size="14.5" fill="{MUTED}">'
            + (
                f"{1000 / total:.0f} frames/s"
                if main_row
                else f"{1000 / total:.0f} frames/s  ·  {ratio:.1f}x EASI’s time"
            )
            + "</text>"
        )
        stages, words = split.get(name, ((), "No stage breakdown in this library’s result"))
        width = (sum(stages) if stages else total) / longest * bw
        out.append(
            f'<clipPath id="lib{i}"><rect x="{bx}" y="{y + 16}" width="{width:.1f}" height="32" '
            f'rx="10"/></clipPath><g clip-path="url(#lib{i})">'
        )
        if stages:
            x = bx
            for ms, colour in zip(stages, colours, strict=False):
                w = ms / longest * bw
                out.append(
                    f'<rect x="{x:.1f}" y="{y + 16}" width="{w:.1f}" height="32" fill="{colour}"/>'
                )
                x += w
        else:
            out.append(
                f'<rect x="{bx}" y="{y + 16}" width="{width:.1f}" height="32" fill="{colours[3]}"/>'
            )
        out.append(
            "</g>"
            f'<text x="{bx + width + 14:.1f}" y="{y + 40}" font-size="24" font-weight="800" '
            f'fill="{BLUE if main_row else INK}">{total:.1f}<tspan dx="5" font-size="14" '
            f'font-weight="600" fill="{MUTED}">ms</tspan></text>'
            f'<text x="{bx}" y="{y + 72}" font-size="14" fill="{MUTED}">{words}</text>'
        )
    fy = top + len(order) * row_h + 8
    facts = (
        ("Model", "yolo11n, FP16"),
        ("Frame", "4K, from CPU memory"),
        ("Tiles", "32 of 640 px, 20% overlap"),
        ("Batch", "16 tiles"),
        ("GPU", "RTX 3090"),
        ("Timing", "Median of 10, 2 warm-ups"),
    )
    out.append(_fact_boxes(facts, 36, fy, 1128))
    for k, line in enumerate(
        (
            "Same weights, tiles, thresholds and batch size. EASI stages are timed on separate "
            "runs; obss/sahi stages are its own timers (means), so",
            "stages need not add up to the total. obss/sahi’s “prediction” is one stage; it "
            "includes the tile upload.",
        )
    ):
        out.append(
            f'<text x="36" y="{fy + 92 + 21 * k}" font-size="14.5" fill="{MUTED}">{line}</text>'
        )
    return _chart_svg(
        fy + 92 + 21 + 28,
        "Where the time goes",
        "One 4K frame in each library, on one time scale: shorter is faster.",
        "Time per 4K frame: " + ", ".join(f"{name} {totals[name]:.1f} ms" for name in order),
        "",
        "".join(out),
    )


def _fps_text(fps: float) -> str:
    return f"{fps:.0f}" if fps >= 10 else f"{fps:.1f}"


def works_with_svg() -> str:
    """How a model is passed in and what comes back (README "Works with")."""
    o: list[str] = []

    def text(x, y, s, size=17, weight=400, fill=MUTED, anchor="start", mono=False):
        font = f' font-family="{_DT_MONO}"' if mono else ""
        o.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill}" '
            f'text-anchor="{anchor}"{font}>{s}</text>'
        )

    def card(x, y, w, h, fill=CARD, stroke=BORDER):
        o.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="14" fill="{fill}" '
            f'stroke="{stroke}" filter="url(#soft)"/>'
        )

    text(36, 142, "Pass as model", 16, 700)
    text(880, 142, "You get", 16, 700)
    rows = (
        ("Ultralytics YOLO / RT-DETR", '"yolo11n.pt"  "rtdetr-l.pt"  or an export'),
        ("torchvision", '"torchvision:fasterrcnn_resnet50_fpn_v2"'),
        ("Hugging Face Transformers", '"hf:PekingU/rtdetr_r50vd"'),
        ("Your own model", "any callable: [B, 3, h, w] batch in"),
    )
    for i, (name, how) in enumerate(rows):
        y = 160 + i * 96
        card(36, y, 460, 80)
        text(58, y + 33, name, 20, 800, INK)
        text(58, y + 60, how, 14.5, 400, MUTED, mono=True)
        o.append(
            f'<path d="M496 {y + 40}C540 {y + 40} 535 344 576 344" fill="none" '
            f'stroke="#8ea9ee" stroke-width="3"/>'
        )
    card(578, 276, 240, 136, BLUE, BLUE)
    text(698, 318, "EASI", 30, 800, "#ffffff", "middle")
    text(698, 354, "easi.predict(", 16, 600, "#ffffff", "middle", True)
    text(698, 378, "image, model)", 16, 600, "#ffffff", "middle", True)
    o.append(
        '<path d="M820 344H866" stroke="#1f4fd8" stroke-width="4"/>'
        '<path d="M862 334L878 344L862 354Z" fill="#1f4fd8"/>'
    )
    card(880, 160, 284, 368, LAVENDER)
    text(904, 200, "Detections", 22, 800, INK)
    for i, field in enumerate(("det.boxes", "det.scores", "det.labels", "det.names")):
        text(904, 240 + i * 32, field, 17, 600, INK, mono=True)
    o.append(f'<path d="M904 368H1140" stroke="{BORDER}"/>')
    text(904, 398, "Convert to", 15, 700)
    text(904, 428, ".to_supervision()", 16, 600, INK, mono=True)
    text(904, 458, ".to_coco(image_id=1)", 16, 600, INK, mono=True)
    return _chart_svg(
        586,
        "Works with your detector",
        "Four ways to pass a model, one call, the same result type.",
        "Works with Ultralytics YOLO and RT-DETR, torchvision, Hugging Face Transformers "
        "or your own callable; easi.predict returns Detections",
        "On NVIDIA, Ultralytics weights can also be exported with easi.export_tensorrt.",
        "\n".join(o),
    )


# (label, speed run file, model as results.md names it): FP16, batch 16, 640 px tiles
MODEL_GROUPS = (  # heading, ((label, run time stamp, model as recorded), ...)
    (
        "Ultralytics YOLO, nano",
        tuple(
            (n, t, f"{n}.pt")
            for n, t in (
                ("yolov5nu", "speed-cuda-2026-11-23T131730+0000.json"),
                ("yolov8n", "speed-cuda-2026-11-23T131730+0000.json"),
                ("yolov10n", "speed-cuda-2026-11-23T131730+0000.json"),
                ("yolo11n", "speed-cuda-2026-11-23T123035+0000.json"),
                ("yolo12n", "speed-cuda-2026-11-23T131730+0000.json"),
                ("yolo26n", "speed-cuda-2026-11-23T131730+0000.json"),
            )
        ),
    ),
    (
        "Ultralytics, larger",
        (
            ("yolo11s", "speed-cuda-2026-11-23T123035+0000.json", "yolo11s.pt"),
            ("yolo11m", "speed-cuda-2026-11-23T132940+0000.json", "yolo11m.pt"),
            ("yolo11x", "speed-cuda-2026-11-23T132940+0000.json", "yolo11x.pt"),
            ("rtdetr-l", "speed-cuda-2026-11-23T132940+0000.json", "rtdetr-l.pt"),
        ),
    ),
    (
        "torchvision and Hugging Face",
        tuple(
            (n, "speed-cuda-2026-11-23T132517+0000.json", k)
            for n, k in (
                ("Faster R-CNN R50", "fasterrcnn_resnet50_fpn_v2"),
                ("RetinaNet R50", "retinanet_resnet50_fpn_v2"),
                ("FCOS R50", "fcos_resnet50_fpn"),
                ("RT-DETR R50 (HF)", "rtdetr_r50vd"),
                ("DETR R50 (HF)", "detr-resnet-50@no_timm"),
            )
        ),
    ),
)


def models_speed_svg() -> str:
    """One 4K frame per detector: EASI's time as a share of the next fastest library's.

    840 px wide, about the width GitHub shows a README image, so the text is not scaled down.
    """
    width, x0, full = 840, 190, 300
    title = "EASI needs less time per 4K frame"
    o: list[str] = []
    values = []

    def text(x, y, s, size=16, weight=400, fill=INK, anchor="start"):
        o.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill}" '
            f'text-anchor="{anchor}">{s}</text>'
        )

    def key(x, fill, label):
        o.append(f'<rect x="{x}" y="97" width="12" height="12" rx="3" fill="{fill}"/>')
        text(x + 19, 108, label, 15, 600, MUTED)

    track = "#e6e8ee"
    text(28, 46, title, 25, 800)
    text(
        28,
        74,
        "Shorter blue bar = bigger saving. Each bar is scaled to that model’s next fastest "
        "library.",
        fill=MUTED,
    )
    key(28, BLUE, "EASI’s time")
    key(150, track, "Next fastest library’s time (full bar)")
    for x, s in ((580, "EASI ms"), (660, "Other ms"), (812, "EASI is faster")):
        text(x, 138, s, 13, 700, MUTED, "end")
    y = 150
    for heading, models in MODEL_GROUPS:
        o.append(f'<path d="M28 {y}H812" stroke="{BORDER}"/>')
        text(28, y + 24, heading, 15, 800)
        y += 36
        for label, run, model in models:
            ms = _run_medians(run, model, "4k")
            easi = ms.pop("EASI")
            other = min(ms.values())
            assert easi <= other, (label, easi, other)  # the title says so
            values.append(f"{label} {easi:.1f} vs {other:.1f} ms")
            text(28, y + 15, label, 16, 600)
            o.append(
                f'<rect x="{x0}" y="{y + 1}" width="{full}" height="18" rx="4" fill="{track}"/>'
            )
            # square at the baseline, rounded at the data end
            w = full * easi / other
            o.append(
                f'<path d="M{x0} {y + 1}h{w - 4:.1f}a4 4 0 0 1 4 4v10a4 4 0 0 1 -4 4'
                f'h-{w - 4:.1f}z" fill="{BLUE}"/>'
            )
            text(580, y + 15, f"{easi:.1f}", 16, 800, INK, "end")
            text(660, y + 15, f"{other:.1f}", 16, 400, MUTED, "end")
            text(812, y + 15, f"{other / easi:.2f}×", 17, 800, BLUE, "end")
            y += 29
        y += 6
    for i, line in enumerate(
        (
            "One 4K frame from CPU memory. RTX 3090, FP16, 640 px tiles, batch 16, same weights.",
            "Next fastest = best of obss/sahi, supervision and Ultralytics tile "
            "(Ultralytics models only).",
        )
    ):
        text(28, y + 22 + 19 * i, line, 13, 400, MUTED)
    height = y + 62
    body = "\n".join(o)
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" \
viewBox="0 0 {width} {height}" role="img" aria-label="{title}. {"; ".join(values)}">
<rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="14" fill="{BG}" \
stroke="{BORDER}"/>
<g font-family="{CHART_FONT}">
{body}
</g>
</svg>
"""


def fps_chart_svg() -> str:
    """Frames per second per library, one card each for 1080p, 4K and 8K (each card has its own
    scale); fps is the speed tables' own column (from the unrounded median)."""
    gap = 20
    card_w = (1128 - 2 * gap) / 3
    top, card_h = 128, 376
    data = {size: speed_values(size) for size in FRAME_SIZES}
    shown = {}
    out = []
    for index, (size, values) in enumerate(data.items()):
        x = 36 + index * (card_w + gap)
        label = {"1080p": "1080p", "4k": "4K", "8k": "8K"}[size]
        fps = _run_medians(*SPEED_RUNS["pytorch"], size, column=5)
        fps = {name: fps[name] for name in values}
        shown[size] = fps
        order = sorted(fps, key=lambda name: -fps[name])
        big = _fps_text(fps["EASI"])
        ours, next_best = fps["EASI"], max(v for n, v in fps.items() if n != "EASI")
        out.append(
            f'<rect x="{x:.1f}" y="{top}" width="{card_w:.1f}" height="{card_h}" rx="18" '
            f'fill="{CARD}" stroke="{BORDER}" filter="url(#soft)"/>'
            f'<text x="{x + 24:.1f}" y="{top + 42}" font-size="26" font-weight="800" '
            f'fill="{INK}">{label}<tspan dx="10" font-size="15" font-weight="500" '
            f'fill="{MUTED}">{FRAME_SIZES[size]}</tspan></text>'
            f'<text x="{x + 24:.1f}" y="{top + 112}" font-size="62" font-weight="800" '
            f'fill="{BLUE}">{big}<tspan dx="8" font-size="20" font-weight="700" '
            f'fill="{MUTED}">fps with EASI</tspan></text>'
            f'<rect x="{x + 24:.1f}" y="{top + 130}" width="{card_w - 48:.1f}" height="1.5" '
            f'fill="{BORDER}"/>'
        )
        bar_x, bar_w = x + 24 + 120, card_w - 48 - 120 - 66
        for row, name in enumerate(order):
            y, mine = top + 160 + row * 36, name == "EASI"
            w = max(bar_w * fps[name] / ours, 10)
            value = _fps_text(fps[name])
            out.append(
                f'<text x="{x + 24:.1f}" y="{y + 15}" font-size="{16 if mine else 15}" '
                f'font-weight="{800 if mine else 600}" fill="{INK}">{name}</text>'
                + _bar(bar_x, y + 1, bar_w, 18, "#e3e8f2", 1.0)
                + _bar(bar_x, y + 1, w, 18, BLUE if mine else "#8fa0bd")
            )
            if mine:
                out.append(f'<circle cx="{bar_x + w - 9:.1f}" cy="{y + 10}" r="5" fill="#ffffff"/>')
            out.append(
                f'<text x="{x + card_w - 24:.1f}" y="{y + 16}" font-size="{18 if mine else 16}" '
                f'font-weight="800" fill="{BLUE if mine else INK}" text-anchor="end">{value}</text>'
            )
        out.append(
            f'<rect x="{x + 24:.1f}" y="{top + card_h - 52}" width="{card_w - 48:.1f}" '
            f'height="34" rx="17" fill="{LAVENDER}"/>'
            f'<text x="{x + card_w / 2:.1f}" y="{top + card_h - 30}" font-size="16" '
            f'font-weight="700" fill="{BLUE}" text-anchor="middle">'
            f"{ours / next_best:.1f}x the next fastest library</text>"
        )
    facts = (
        ("GPU", "RTX 3090"),
        ("Model", "yolo11n, FP16"),
        ("Input", "Frame from CPU memory"),
        ("Tiles", "640 px, 20% overlap"),
        ("Batch", "16 tiles"),
        ("Timing", "Median of 10, 2 warm-ups"),
    )
    fy = top + card_h + 24
    out.append(_fact_boxes(facts, 36, fy, 1128))
    return _chart_svg(
        fy + 62 + 30,
        "How fast it runs",
        "Frames per second on one GPU, higher is better. Bars use each card's own scale.",
        "Frames per second at 1080p, 4K and 8K: "
        + "; ".join(
            f"{FRAME_SIZES[size]}: "
            + ", ".join(f"{n} {_fps_text(shown[size][n])}" for n in data[size])
            for size in data
        ),
        "",
        "".join(out),
    )


# ------------------------------------------------------------ pipeline detail figure
# The rules and thresholds below are the library defaults (slicing.py, postprocess.py,
# core.py); update them here when a default changes.

_DT_INK, _DT_MUTED, _DT_LINE = "#101828", "#475467", "#667085"
_DT_RED, _DT_GREEN, _DT_PURPLE, _DT_ORANGE = "#d92d20", "#067647", "#7a3fc9", "#dc6803"
_DT_GREY, _DT_SOFT, _DT_PINK = "#98a2b3", "#f2f5fe", "#fee4e2"
_DT_MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"


def _dt_text(x, y, text, size=13.5, fill=_DT_MUTED, weight=400, anchor="start", mono=False) -> str:
    family = _DT_MONO if mono else CHART_FONT
    return (
        f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" font-weight="{weight}" '
        f'text-anchor="{anchor}" font-family="{family}">{text}</text>'
    )


def _dt_rect(x, y, w, h, fill="none", stroke="none", width=1.5, rx=6, extra="") -> str:
    return (
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" '
        f'stroke="{stroke}" stroke-width="{width}" {extra}/>'
    )


def _dt_box(x, y, w, h, colour, width=2.0, fill="none", dashed=False) -> str:
    dash = 'stroke-dasharray="4 3"' if dashed else ""
    return _dt_rect(x, y, w, h, fill, colour, width, 4, dash)


def _dt_path(d, colour=_DT_LINE, width=1.5, head=False, dash="") -> str:
    marker = f'marker-end="url(#{"g" if colour == _DT_GREEN else "k"})"' if head else ""
    dashes = f'stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<path d="{d}" fill="none" stroke="{colour}" stroke-width="{width}" '
        f'stroke-linecap="round" stroke-linejoin="round" {marker} {dashes}/>'
    )


def _dt_card(x, y, w, h, accent="") -> str:
    shadow = 'filter="url(#sh)"'
    return _dt_rect(x, y, w, h, "#fff", accent or "#d0d5dd", 2 if accent else 1, 12, shadow)


def _dt_badge(x, y, number, colour=_DT_INK) -> str:
    return f'<circle cx="{x}" cy="{y}" r="12" fill="{colour}"/>' + _dt_text(
        x, y + 4.5, number, 13, "#fff", 700, "middle"
    )


def _dt_body(x, y, rows, size=13.5, step=21) -> str:
    """Text lines; a row is a string, or (string, "b" bold | "m" monospace)."""
    out = []
    for i, row in enumerate(rows):
        text, kind = row if isinstance(row, tuple) else (row, "")
        out.append(
            _dt_text(
                x,
                y + i * step,
                text,
                size - (1 if kind == "m" else 0),
                _DT_INK if kind else _DT_MUTED,
                600 if kind else 400,
                mono=kind == "m",
            )
        )
    return "".join(out)


def _dt_chevron(x, y) -> str:
    return _dt_path(f"M{x - 3} {y - 6}L{x + 3} {y}L{x - 3} {y + 6}", width=2)


def _dt_steps() -> list[str]:
    """The four cards of the steps that run on the frame's device."""
    top, height, width, gap = 120, 346, 269, 20
    xs = [32 + i * (width + gap) for i in range(4)]
    cards = (
        (
            "Frame → windows",
            "calculate_slice_grid",
            (
                ("step = 640 − 128 = 512 px", "b"),
                "The last row and column move",
                "back to the frame edge:",
                "8 × 4 = 32 tiles, no padding.",
            ),
        ),
        (
            "Tile batch",
            "yield_slice_batches",
            (
                ("[B, 3, 640, 640]", "m"),
                ("B = 8 (default) → 4 calls", "b"),
                "Cropped on the device.",
                "uint8 is converted per batch:",
                "no full-frame float copy.",
            ),
        ),
        (
            "Detect",
            "detector(batch)",
            (
                ("Any batched callable", "b"),
                "Returns, for each tile:",
                ("(boxes, scores, labels)", "m"),
                "with boxes in tile pixels.",
            ),
        ),
        (
            "Shift and flag",
            "to_canvas",
            (
                ("frame box = tile box + origin", "b"),
                "A side is flagged “cut” if the",
                "box is within 12.8 px (2%) of a",
                "tile side shared with a neighbour.",
            ),
        ),
    )
    out = []
    art = top + 72
    for i, (x, (name, code, rows)) in enumerate(zip(xs, cards, strict=True)):
        out.append(_dt_card(x, top, width, height))
        out.append(_dt_badge(x + 28, top + 30, i + 1))
        out.append(_dt_text(x + 48, top + 36, name, 17, _DT_INK, 700))
        out.append(_dt_text(x + 48, top + 56, code, 12.5, BLUE, 600, mono=True))
        out.append(_dt_rect(x + 12, art, width - 24, 136, _DT_SOFT, rx=8))
        out.append(_dt_path(f"M{x + 16} {top + 222}H{x + width - 16}", "#eaecf0", 1))
        out.append(_dt_body(x + 16, top + 248, rows))
        if i < 3:
            out.append(_dt_chevron(x + width + gap / 2, top + 140))

    # 1: the grid, tiles A (blue) and B (orange), the last tile pulled back to the edge
    k, gx, gy = 224 / FRAME_W, xs[0] + 22.5, art + 5.5
    cols, rows_ = _tile_starts(FRAME_W), _tile_starts(FRAME_H)
    out.append(_dt_rect(gx, gy, 224, 126, "#fff", BLUE, 1.5, 2))
    out += [_dt_path(f"M{gx + v * k:.1f} {gy}v126", "#b9c9f5", 1) for v in cols[1:]]
    out += [_dt_path(f"M{gx} {gy + v * k:.1f}h224", "#b9c9f5", 1) for v in rows_[1:]]
    side = TILE * k
    for col, colour in ((cols[2], BLUE), (cols[3], _DT_ORANGE)):
        out.append(
            _dt_rect(gx + col * k, gy + rows_[1] * k, side, side, f"{colour}22", colour, 2, 1)
        )
    out.append(
        _dt_rect(
            gx + cols[-1] * k,
            gy + rows_[-1] * k,
            side,
            side,
            "none",
            _DT_INK,
            1.5,
            1,
            'stroke-dasharray="4 3"',
        )
    )

    # 2: a stack of tiles
    for i, shade in enumerate(("#f6f8ff", "#edf2fe", "#e4ecfd", "#d7e2fc")):
        out.append(_dt_rect(xs[1] + 79 + i * 12, art + 17 + i * 12, 68, 68, shade, BLUE, 1.5, 5))

    # 3: the detector
    x, mid = xs[2], art + 68
    out.append(
        f'<path d="M{x + 70} {mid - 48}L{x + 199} {mid - 26}V{mid + 26}L{x + 70} {mid + 48}Z" '
        f'fill="{_DT_INK}" stroke="{_DT_INK}" stroke-width="6" stroke-linejoin="round"/>'
    )
    out.append(_dt_text(x + 130, mid + 5, "detector", 16, "#fff", 700, "middle"))

    # 4: the two pieces of one object, one in each tile (the pieces step 5 joins)
    left, ty = xs[3] + 30.5, art + 14.5
    right = left + 112
    out.append(_dt_rect(left, ty, 96, 90, "#fff", BLUE, 1.5, 3))
    out.append(_dt_rect(right, ty, 96, 90, "#fff", _DT_ORANGE, 1.5, 3))
    out.append(_dt_box(left + 52, ty + 31, 44, 28, _DT_RED, fill=_DT_PINK))
    out.append(_dt_box(right, ty + 31, 44, 28, _DT_PURPLE, fill="#f1e9fb"))
    out.append(
        _dt_text(xs[3] + width / 2, ty + 114, "cut on the shared side", 12, _DT_INK, 600, "middle")
    )
    return out


def _dt_glyph(x, y, kind) -> str:
    """Before → after drawing of fusion rule ``kind``. Red and purple are cut pieces."""
    if kind == 0:  # duplicates inside one tile: not cut, so grey
        parts = (
            _dt_box(x, y + 6, 56, 34, _DT_INK),
            _dt_box(x + 8, y + 12, 56, 34, _DT_GREY, 1.5, dashed=True),
            _dt_box(x + 112, y + 8, 56, 34, _DT_INK),
        )
    elif kind == 1:
        parts = (
            _dt_box(x, y + 8, 70, 32, _DT_INK),
            _dt_box(x + 40, y + 13, 30, 22, _DT_RED, 1.8, _DT_PINK, dashed=True),
            _dt_box(x + 108, y + 8, 68, 32, _DT_INK),
        )
    elif kind == 2:
        parts = (
            _dt_box(x, y + 8, 48, 32, _DT_RED),
            _dt_box(x + 24, y + 12, 48, 24, _DT_PURPLE),
            _dt_box(x + 106, y + 8, 70, 32, _DT_GREEN, 2.5, "#dcfae6"),
        )
    elif kind == 3:
        parts = (
            _dt_box(x, y + 6, 50, 34, _DT_GREY),
            _dt_box(x + 10, y + 14, 50, 34, _DT_GREY),
            _dt_box(x + 114, y + 10, 50, 34, _DT_INK),
        )
    else:
        parts = (
            _dt_box(x, y + 6, 62, 36, _DT_INK),
            _dt_box(x + 52, y + 14, 22, 20, _DT_RED, 1.8, _DT_PINK, dashed=True),
            _dt_box(x + 112, y + 6, 62, 36, _DT_INK),
        )
    return "".join(parts) + _dt_path(f"M{x + 80} {y + 22}H{x + 98}", head=True)


def _dt_fusion() -> list[str]:
    """The data handed over, the five rules of ``fuse`` in order, the result and the reason."""
    rules = (
        ("Tile NMS", (("Same tile and class,", "b"), ("IoU > 0.6", "b"), "Keep the higher score.")),
        (
            "Drop covered",
            (
                ("Cut box ≥ 50% inside", "b"),
                ("a whole box", "b"),
                "of its class, from another",
                "tile, that reaches past the",
                "cut side: drop the cut box.",
            ),
        ),
        (
            "Seam fuse",
            (
                ("Cut box + box that", "b"),
                ("continues past it", "b"),
                "Same class, other tile, edges",
                "agree within 10% in the",
                "overlap: union, max score.",
                "Scores &lt; 0.5 skip this.",
            ),
        ),
        (
            "WBF",
            (
                ("Same class,", "b"),
                ("IoU ≥ 0.6", "b"),
                "Score-weighted mean box,",
                "best score kept. Boxes under",
                "half that score: ignored.",
            ),
        ),
        (
            "Edge clean-up",
            (
                ("Leftover cut piece,", "b"),
                ("≥ 50% inside a box", "b"),
                "that runs well past the cut",
                "line: drop it (further tests",
                "on score and alignment).",
            ),
        ),
    )
    out = [_dt_path("M1033.5 492V514"), _dt_rect(300, 508, 600, 36, "#fff", "#b9c9f5", 1.2, 18)]
    out.append(
        _dt_text(
            600,
            531,
            "M raw boxes, each with its tile id and 4 cut flags",
            13,
            _DT_INK,
            600,
            "middle",
        )
    )
    out.append(_dt_path("M1033.5 504V516Q1033.5 526 1023.5 526H906", head=True))
    out.append(_dt_path("M300 526H150Q140 526 140 536V566", head=True))
    out.append(_dt_rect(20, 570, 1160, 304, "#f7f7f5", rx=16))
    out.append(_dt_badge(44, 598, 5))
    out.append(_dt_text(64, 604, "fuse()", 17, _DT_INK, 700, mono=True))
    out.append(_dt_text(134, 604, "five rules, in this order", 14))
    out.append(
        _dt_text(1164, 603, "on CPU or GPU, chosen by box count", 12.5, _DT_MUTED, 600, "end")
    )
    top = 620
    for i, (name, rows) in enumerate(rules):
        x = 32 + i * 230
        key = name == "Seam fuse"
        out.append(_dt_card(x, top, 216, 248, BLUE if key else ""))
        out.append(_dt_text(x + 108, top + 30, name, 15.5, BLUE if key else _DT_INK, 700, "middle"))
        out.append(_dt_rect(x + 10, top + 44, 196, 72, _DT_SOFT, rx=8))
        out.append(_dt_glyph(x + 20.5, top + 54.5, i))
        out.append(_dt_body(x + 15, top + 140, rows, 13, 19))
        if i < 4:
            out.append(_dt_chevron(x + 223, top + 80))

    green = "M1060 868V876Q1060 886 1050 886H202Q192 886 192 896V904"
    out.append(_dt_path(green, _DT_GREEN, 2, head=True))
    out.append(_dt_card(32, 908, 320, 76, _DT_GREEN))
    out.append(_dt_badge(58, 934, 6, _DT_GREEN))
    out.append(_dt_text(80, 940, "Detections", 17, _DT_INK, 700))
    out.append(_dt_text(46, 967, "boxes N×4 · scores N · labels N", 12.5, mono=True))
    out.append(_dt_rect(372, 908, 796, 76, "#fffaeb", "#fec84b", 1, 12))
    out.append(_dt_text(390, 934, "Why not plain NMS?", 15, _DT_INK, 700))
    out.append(_dt_box(390.5, 946.5, 96, 24, _DT_RED))
    out.append(_dt_box(431.5, 946.5, 96, 24, _DT_PURPLE))
    reason = (
        ("A 320 px object centred on a 128 px overlap gives two pieces", 400),
        ("with IoU = 128 / 320 = 0.40. That is below a 0.5 NMS threshold,", 400),
        ("so plain NMS keeps both. Seam fuse joins them if both score ≥ 0.5.", 600),
    )
    out += [
        _dt_text(550, 934 + 20 * i, line, 13.5, _DT_INK, weight)
        for i, (line, weight) in enumerate(reason)
    ]
    out.append(
        _dt_text(
            32,
            1004,
            "Optional, off by default: flip_tta, zoom_size and full_frame_size run extra "
            "detector passes before step 5.",
            12.5,
        )
    )
    return out


def pipeline_detail_svg() -> str:
    """One 4K frame from pixels to boxes: what each step does and the rule it applies."""
    markers = "".join(
        f'<marker id="{name}" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="8" '
        f'markerHeight="8" markerUnits="userSpaceOnUse" orient="auto">'
        f'<path d="M1 1L9 5L1 9z" fill="{colour}"/></marker>'
        for name, colour in (("k", _DT_LINE), ("g", _DT_GREEN))
    )
    shadow = (
        '<filter id="sh" x="-5%" y="-5%" width="110%" height="114%"><feDropShadow dx="0" '
        'dy="2" stdDeviation="3" flood-color="#101828" flood-opacity="0.08"/></filter>'
    )
    group = (
        _dt_text(32, 20, "ON THE DEVICE", 12, BLUE, 700),
        _dt_path("M140 16H1168", "#c7d4f7", 1),
    )
    # the step cards were laid out from y=120; they now start under the chart heading
    steps = (
        f'<g transform="translate(0,112)">{"".join(group)}</g>'
        f'<g transform="translate(0,24)">{"".join(_dt_steps())}'
        f'<g transform="translate(0,-26)">{"".join(_dt_fusion())}</g></g>'
    )
    return _chart_svg(
        1048,
        "From pixels to boxes",
        "One 3840 × 2160 frame, default settings: what each step does and the rule it applies.",
        "EASI from pixels to boxes: tile grid, tile batch, detector, shift and flag, five fusion "
        "rules, detections",
        "",
        f"<defs>{markers}{shadow}</defs>{steps}",
    )


# Wrong boxes for the same correct boxes: each setting at its own threshold that reaches the EASI
# default's recall at conf 0.3 (counts from docs/benchmarks/pr-curves-<split>.json).
WRONG_ROWS = [  # (method, label, colour)
    ("easi:seam_wbf", "EASI default", BLUE),
    ("easi:seam_wbf+zoom1280", "EASI + zoom 1280", BLUE),
    ("easi:seam_wbf+zoom1280+full1280+ml", "EASI zoom + full pass + multi-label", BLUE),
    ("ultralytics-tile:iou0.5", "Ultralytics tile, NMS IoU 0.5", COLORS["Ultralytics tile"]),
    ("ultralytics-tile", "Ultralytics tile", COLORS["Ultralytics tile"]),
    ("supervision", "supervision / obss/sahi NMS-IoU", COLORS["supervision"]),
]


def wrong_boxes_svg() -> str | None:
    """Wrong boxes per 100 correct ones at the default's recall, test-dev (thick bar) and val
    (thin bar), one scale from zero; the EASI default is the reference."""
    import json

    data = {}
    for split in ("test-dev", "val"):
        path = PR_JSON.with_name(f"pr-curves-{split}.json")
        if not path.exists():
            return None
        data[split] = json.loads(path.read_text(encoding="utf-8"))

    def per_100(split, method):
        at = data[split]["curves"].get(method, {}).get("at_default_recall")
        return None if not at else 100 * at["wrong"] / at["correct"]

    rows = [(m, label, colour, per_100("test-dev", m), per_100("val", m))
            for m, label, colour in WRONG_ROWS]  # fmt: skip
    ref = rows[0][3:]

    def change(value, base, first):
        if value is None:
            return "never reaches it"
        return "reference" if first else f"{100 * (value / base - 1):+.0f}%"

    x0, top, row_h, full = 430, 132, 86, 560
    scale = full / max(v for row in rows for v in row[3:] if v is not None)
    out = [
        f'<text x="1164" y="112" font-size="16" fill="{MUTED}" text-anchor="end">'
        "test-dev / val</text>"
    ]
    for k, (_method, label, colour, td, va) in enumerate(rows):
        y, ours = top + k * row_h, colour == BLUE
        if k == 1:
            out.append(
                f'<rect x="20" y="{y}" width="1160" height="{row_h - 6}" rx="16" '
                f'fill="{LAVENDER}"/>'
            )
        out.append(
            f'<text x="36" y="{y + 48}" font-size="{22 if k == 1 else 19}" '
            f'font-weight="{800 if k == 1 else 600}" fill="{INK}">{label}</text>'
        )
        for value, dy, h, opacity in ((td, 16, 28, 1.0), (va, 50, 14, 0.5)):
            out.append(_bar(x0, y + dy, full, h, "#dfe3ea", 0.55))
            if value is not None:
                out.append(_bar(x0, y + dy, value * scale, h, colour, opacity))

        out.append(
            f'<text x="1164" y="{y + 40}" font-size="{30 if k == 1 else 24}" font-weight="800" '
            f'fill="{BLUE if ours else INK}" text-anchor="end">'
            f'{td:.1f} <tspan font-size="17" font-weight="600" fill="{MUTED}">'
            f"{change(td, ref[0], k == 0)}</tspan></text>"
            f'<text x="1164" y="{y + 66}" font-size="17" fill="{MUTED}" text-anchor="end">'
            f"{'-' if va is None else f'{va:.1f}'} {change(va, ref[1], k == 0)}</text>"
        )
    foot = top + row_h * len(rows) + 14
    out.append(f'<path d="M36 {foot}H1164" stroke="{BORDER}"/>')
    legend_y = foot + 36
    td_at = data["test-dev"]["curves"][rows[0][0]]["at_default_recall"]
    out.append(
        _bar(36, legend_y - 9, 40, 18, "#8fa0bd")
        + f'<text x="88" y="{legend_y + 6}" font-size="17" font-weight="600" fill="{INK}">'
        "test-dev (thick bar)</text>"
        + _bar(268, legend_y - 5.5, 40, 11, "#8fa0bd", 0.5)
        + f'<text x="320" y="{legend_y + 6}" font-size="17" font-weight="600" fill="{INK}">'
        "val (thin bar)</text>"
        + f'<text x="1164" y="{legend_y + 6}" font-size="16" fill="{MUTED}" text-anchor="end">'
        f"Each setting at the threshold where it finds as many correct boxes as the default "
        f"(test-dev: {td_at['correct']:,})</text>"
    )
    facts = (
        ("Model", "Fine-tuned yolo11s"),
        ("Tiles", "640 px"),
        ("Precision", "FP16"),
        ("Data", "VisDrone test-dev + val"),
        ("Match", "IoU 0.5, wrong class = wrong"),
        ("Code", "v0.1 release"),
    )
    y = legend_y + 34
    out.append(_fact_boxes(facts, 36, y, 1128))
    return _chart_svg(
        y + 62 + 30,
        "Wrong boxes at the same recall",
        "Wrong boxes per 100 correct ones, lower is better.",
        "Wrong boxes per 100 correct ones at the EASI default's recall, test-dev and val: "
        + "; ".join(
            f"{label} {'-' if td is None else f'{td:.1f}'} and {'-' if va is None else f'{va:.1f}'}"
            for _m, label, _c, td, va in rows
        ),
        "",
        "".join(out),
    )


# AP against tile overlap for the fine-tuned yolo11s (docs/benchmarks/overlap-study/*.json,
# written by benchmarks/overlap_study.py): one line per merge, EASI is the default with the join.
OVERLAP_DIR = ROOT / "docs" / "benchmarks" / "overlap-study"
OVERLAP_LINES = [  # (variant, label, colour, stroke width)
    ("nms", "Tiled NMS", COLORS["supervision"], 2.5),
    ("ultralytics-merge@0.5", "Ultralytics merge_tiles", COLORS["Ultralytics tile"], 2.5),
    ("gate-nojoin", "EASI without the seam join", "#7c8aa5", 2.5),
    ("v0.1.1-default", "EASI", BLUE, 4.5),
]


def overlap_svg() -> str | None:
    """AP (x100) against tile overlap, VisDrone val and test-dev, one panel each."""
    import json

    runs: dict[tuple[str, float], dict] = {}
    for path in sorted(OVERLAP_DIR.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["model"] == "yolo11s-visdrone-tiles.pt" and data["dataset"] == "visdrone10":
            runs[(data["split"], round(data["overlap"], 2))] = data["metrics"]
    if not runs:
        return None
    steps = [0.2, 0.1, 0.05, 0.0]
    panels = []
    for split, title in (("val", "VisDrone val"), ("test-dev", "VisDrone test-dev")):
        have = [o for o in steps if (split, o) in runs]
        panels.append((split, title, have))
    body, px, pw, top, ph = [], (60, 660), 480, 150, 330

    def x_of(panel: int, overlap: float) -> float:
        return px[panel] + pw * steps.index(overlap) / (len(steps) - 1)

    for k, (split, title, have) in enumerate(panels):
        values = [runs[(split, o)][v]["AP"] * 100 for o in have for v, *_ in OVERLAP_LINES]
        lo, hi = math.floor(min(values) * 2) / 2 - 0.5, math.ceil(max(values) * 2) / 2 + 0.5

        def y_of(v: float, lo=lo, hi=hi) -> float:
            return top + ph * (1 - (v - lo) / (hi - lo))

        body.append(
            f'<text x="{px[k]}" y="{top - 24}" font-size="20" font-weight="800" '
            f'fill="{INK}">{title}</text>'
        )
        tick = lo
        while tick <= hi + 1e-9:
            y = y_of(tick)
            body.append(
                f'<path d="M{px[k]} {y:.1f}H{px[k] + pw}" stroke="{GRID}"/>'
                f'<text x="{px[k] - 10}" y="{y + 5:.1f}" font-size="15" fill="{MUTED}" '
                f'text-anchor="end">{tick:.1f}</text>'
            )
            tick += 1.0
        for o in have:
            body.append(
                f'<text x="{x_of(k, o):.1f}" y="{top + ph + 28}" font-size="16" fill="{MUTED}" '
                f'text-anchor="middle">{o * 100:g}%</text>'
            )
        ends = []
        for variant, _label, colour, width in OVERLAP_LINES:
            pts = [(x_of(k, o), y_of(runs[(split, o)][variant]["AP"] * 100)) for o in have]
            body.append(
                f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}" fill="none" '
                f'stroke="{colour}" stroke-width="{width}" stroke-linejoin="round"/>'
            )
            for x, y in pts:
                body.append(
                    f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{width + 1.5:.1f}" fill="{colour}"/>'
                )
            last_ap = runs[(split, have[-1])][variant]["AP"] * 100
            ends.append([pts[-1][1], pts[-1][0], colour, last_ap])
            if variant == "v0.1.1-default":
                for (x, y), o in zip(pts[:-1], have, strict=False):
                    value = runs[(split, o)][variant]["AP"] * 100
                    body.append(
                        f'<text x="{x:.1f}" y="{y - 14:.1f}" font-size="15" font-weight="700" '
                        f'fill="{colour}" text-anchor="middle">{value:.1f}</text>'
                    )
        ends.sort()
        for i in range(1, len(ends)):  # keep the end labels 17 px apart
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + 17)
        for y, x, colour, value in ends:
            body.append(
                f'<text x="{x + 12:.1f}" y="{y + 5:.1f}" font-size="15" font-weight="700" '
                f'fill="{colour}">{value:.1f}</text>'
            )
    legend_y = top + ph + 78
    x = 36
    for _v, label, colour, width in OVERLAP_LINES:
        body.append(
            f'<path d="M{x} {legend_y}h34" stroke="{colour}" stroke-width="{width}"/>'
            f'<text x="{x + 44}" y="{legend_y + 5}" font-size="16" font-weight="600" '
            f'fill="{INK}">{label}</text>'
        )
        x += 44 + 9 * len(label) + 34
    facts = (
        ("Model", "Fine-tuned yolo11s"),
        ("Tiles", "640 px"),
        ("Axis", "Tile overlap, equal steps"),
        ("Metric", "COCO AP x100"),
        ("Data", "VisDrone val 548, test-dev 1,610"),
    )
    y = legend_y + 28
    body.append(_fact_boxes(facts, 36, y, 1128))
    label = (
        "AP against tile overlap, fine-tuned yolo11s on VisDrone val: "
        + "; ".join(
            f"{lab} "
            + ", ".join(
                f"{runs[('val', o)][v]['AP'] * 100:.1f}" for o in steps if ("val", o) in runs
            )
            for v, lab, *_ in OVERLAP_LINES
        )
        + " at 20%, 10%, 5% and 0% overlap"
    )
    return _chart_svg(
        y + 62 + 30,
        "AP as the tile overlap shrinks",
        "Higher is better. Less overlap means fewer tiles to run.",
        label,
        "",
        "".join(body),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ASSETS, help="output directory")
    parser.add_argument("--table", action="store_true", help="print the six headline rows")
    parser.add_argument("--skip-hero", action="store_true", help="keep the committed hero JPEG")
    args = parser.parse_args()

    if args.table:
        print(table_markdown())
        return 0

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    _write_text(out / "how-it-works.svg", diagram_svg())
    _write_text(out / "how-it-works-cards.svg", diagram_cards_svg())
    if RESULTS.exists():
        for size in FRAME_SIZES:
            _write_text(out / f"speed-{size}.svg", speed_chart_svg(size))
        _write_text(out / "speed-fps.svg", fps_chart_svg())
        _write_text(out / "library-time.svg", library_time_svg())
        _write_text(out / "speed-models.svg", models_speed_svg())
    else:
        print(f"skipping speed chart: {RESULTS.relative_to(ROOT)} not found")
    _write_text(out / "accuracy-modes.svg", ladder_chart_svg())
    pr = pr_curve_svg()
    if pr is None:
        print(f"skipping PR curves: {PR_JSON.relative_to(ROOT)} not found")
    else:
        _write_text(out / "pr-curves.svg", pr)
    wrong = wrong_boxes_svg()
    if wrong is None:
        print("skipping wrong-boxes chart: docs/benchmarks/pr-curves-*.json not found")
    else:
        _write_text(out / "wrong-boxes.svg", wrong)
    overlap = overlap_svg()
    if overlap is None:
        print("skipping overlap chart: docs/benchmarks/overlap-study/*.json not found")
    else:
        _write_text(out / "overlap-ap.svg", overlap)
    _write_text(out / "gpu-pipeline.svg", pipeline_svg())
    _write_text(out / "pipeline-detail.svg", pipeline_detail_svg())
    _write_text(out / "works-with.svg", works_with_svg())
    social_preview(out / "social-preview.jpg")
    social_preview(out / "social-preview-dark.jpg", dark=True)
    if not args.skip_hero:
        hero_image(out / "seam-before-after.jpg")
        second_sample(out / "seam-fusion-floating-2.gif")
    return 0


if __name__ == "__main__":
    sys.exit(main())
