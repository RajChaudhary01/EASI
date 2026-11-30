"""Speed-test frames for selective zoom: VisDrone val images at their own scale.

    python benchmarks/zoom_frames.py --out bench_runs/zoom_frames

Selective zoom re-runs a tile only when its first pass finds at least ``zoom_min_boxes``
small boxes (longer side under ``EASI.ZOOM_SMALL_SIDE`` px). ``speed.py`` normally resizes one
photo to every resolution, which makes the objects of a 4K/8K frame larger than they are in
the data the trigger was chosen on, so no tile zooms there (0 of 32 tiles at
4K, 0 of 135 at 8K). These frames keep VisDrone's object scale at every size:

- ``960x540``, ``1360x765``, ``1080p``: one val image of that native size;
- ``4k`` (3840x2160): a 2x2 mosaic of 1920x1080 val images;
- ``8k`` (7680x4320): a 4x4 mosaic of 1920x1080 val images.

Images are drawn with a fixed seed (no look at what the model finds), so the share of tiles
that zoom is what random VisDrone footage gives; ``speed.py`` records it per row. Writes
``<out>/<name>.jpg`` (JPEG quality 95) and ``<out>/frames.json`` (the source images).
Use with ``speed.py --frame-dir <out>``.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from PIL import Image

# name: (width, height, mosaic side, source size)
FRAMES = {
    "960x540": (960, 540, 1, (960, 540)),
    "1360x765": (1360, 765, 1, (1360, 765)),
    "1080p": (1920, 1080, 1, (1920, 1080)),
    "4k": (3840, 2160, 2, (1920, 1080)),
    "8k": (7680, 4320, 4, (1920, 1080)),
}


def build(root: Path, out: Path, seed: int = 0) -> dict[str, list[str]]:
    """Write every frame; ``{name: [source image names]}``."""
    by_size: dict[tuple[int, int], list[Path]] = {}
    for path in sorted((root / "images").glob("*.jpg")):
        with Image.open(path) as im:
            by_size.setdefault(im.size, []).append(path)
    rng = random.Random(seed)
    out.mkdir(parents=True, exist_ok=True)
    sources: dict[str, list[str]] = {}
    for name, (width, height, side, size) in FRAMES.items():
        pool = by_size.get(size, [])
        if len(pool) < side * side:
            raise SystemExit(
                f"{name}: needs {side * side} images of {size}, {root} has {len(pool)}"
            )
        picked = rng.sample(pool, side * side)
        frame = Image.new("RGB", (width, height))
        for i, path in enumerate(picked):
            with Image.open(path) as im:
                frame.paste(im.convert("RGB"), ((i % side) * size[0], (i // side) * size[1]))
        frame.save(out / f"{name}.jpg", quality=95)
        sources[name] = [p.name for p in picked]
    (out / "frames.json").write_text(
        json.dumps({"root": str(root), "seed": seed, "frames": sources}, indent=1),
        encoding="utf-8",
    )
    return sources


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path("data/visdrone/VisDrone2019-DET-val"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    for name, names in build(args.root, args.out, args.seed).items():
        print(f"{name}: {', '.join(names)}")


if __name__ == "__main__":
    main()
