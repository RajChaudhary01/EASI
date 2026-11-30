"""Fine-tune an Ultralytics YOLO model on VisDrone (all 10 classes) for the fine-tuned track.

    python benchmarks/train_visdrone.py --model yolo11n.pt --epochs 50 --imgsz 1280 --device 0
    python benchmarks/train_visdrone.py --model yolo11n.pt --epochs 50 --tiles 640 --device 0
    python benchmarks/train_visdrone.py --model yolo11n.pt --epochs 1 --fraction 0.01 --imgsz 320 \\
        --device mps                                    # dry run

Converts the VisDrone annotations under ``data/visdrone`` to YOLO labels in a ``labels``
folder next to each split's ``images`` (where Ultralytics looks; the benchmark loaders read
``annotations`` and ignore it), trains with Ultralytics' defaults,
and copies the final (last-epoch) weights to ``bench_runs/assets/<model>-visdrone.pt`` (with
Ultralytics' ``args.yaml`` and ``results.csv`` as ``<name>.train_args.yaml`` and
``<name>.train_results.csv``, the record of how it was trained). The
last epoch, not Ultralytics' "best" one: "best" is picked on VisDrone val, which the benchmark
then reports, so it would favour the model on that split. Per-epoch validation is off.
Ignored regions (0) and "others" (11) are dropped, as in Ultralytics' VisDrone recipe.

Two training modes:

* Full images at ``--imgsz 1280``, close to VisDrone's native ~1360 px: sliced inference shows
  the detector 640 px tiles at native scale, so training at 640 would teach objects at about
  half the size the tiles show them.
* ``--tiles 640``: slicing-aided fine-tuning, as in the SAHI paper. Every train image is also
  cut into overlapping 640 px tiles (the inference grid, overlap ``--tile-overlap``), and the
  model trains at ``imgsz`` 640 on tiles plus the full images, so it sees objects at the scale
  sliced inference shows them. A box is kept in a tile when at least ``--min-area-ratio`` of
  it lies inside (sahi's ``slice_coco`` default, 0.1), clipped to the tile. Weights go to
  ``<model>-visdrone-tiles.pt``.
* ``--tiles 320 --train-imgsz 640``: small tiles shown to the network 2x enlarged, matching
  sliced inference with 320 px tiles at ``imgsz`` 640 (every library upscales them so).

In every tile mode the full train images are part of the training set too, shown at the
same ``imgsz`` (for 320 px tiles at 640 that mixes scales: tiles 2x enlarged, full images
shrunk to 640), as in the 640 px recipe.

``--model`` may be an already fine-tuned checkpoint, to continue training at a new tile scale
(e.g. ``--model bench_runs/assets/yolo11s-visdrone-tiles.pt --tiles 320 --train-imgsz 640
--epochs 10 --name yolo11s-visdrone-tiles320-e10cont``); ``--name`` sets the output file name.
"""

from __future__ import annotations

import argparse
import math
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import accuracy  # noqa: E402
import common  # noqa: E402

from easi.grid import calculate_slice_grid  # noqa: E402

NAMES = list(accuracy.VISDRONE10_CATEGORIES.values())  # class index i <-> VisDrone id i + 1


def objects(annotation: Path, width: int, height: int) -> list[tuple[int, int, int, int, int]]:
    """``(class index, x1, y1, x2, y2)`` of the 10 VisDrone classes, clipped to the image."""
    out = []
    for row in annotation.read_text().splitlines():
        fields = [int(v) for v in row.strip().rstrip(",").split(",")[:6]]
        if len(fields) < 6:
            continue
        x, y, w, h, _, category = fields
        if not 1 <= category <= 10 or w <= 0 or h <= 0:
            continue
        x1, y1, x2, y2 = max(x, 0), max(y, 0), min(x + w, width), min(y + h, height)
        if x2 > x1 and y2 > y1:
            out.append((category - 1, x1, y1, x2, y2))
    return out


def yolo_lines(boxes: list[tuple[int, int, int, int, int]], width: int, height: int) -> str:
    lines = [f"{c} {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
             f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}"
             for c, x1, y1, x2, y2 in boxes]  # fmt: skip
    return "\n".join(lines) + ("\n" if lines else "")


def convert(src_root: Path, split: str) -> Path:
    """YOLO labels for one split; returns the images directory Ultralytics should read."""
    src = accuracy.download_visdrone(src_root, split)
    (src / "labels").mkdir(parents=True, exist_ok=True)
    for path in sorted((src / "images").glob("*.jpg")):
        width, height = Image.open(path).size
        boxes = objects(src / "annotations" / f"{path.stem}.txt", width, height)
        (src / "labels" / f"{path.stem}.txt").write_text(yolo_lines(boxes, width, height))
    return src / "images"


def tile_image(job: tuple[Path, Path, Path, int, float, float]) -> int:
    """Cut one image into tiles with YOLO labels; returns the number of tiles written."""
    path, annotation, dst, size, overlap, min_area_ratio = job
    image = Image.open(path).convert("RGB")
    width, height = image.size
    boxes = objects(annotation, width, height)
    windows = calculate_slice_grid(width, height, size, size, overlap, overlap)
    for i, w in enumerate(windows):
        kept = []
        for c, x1, y1, x2, y2 in boxes:
            cx1, cy1 = max(x1, w.x1), max(y1, w.y1)
            cx2, cy2 = min(x2, w.x2), min(y2, w.y2)
            if cx2 <= cx1 or cy2 <= cy1:
                continue
            if (cx2 - cx1) * (cy2 - cy1) < min_area_ratio * (x2 - x1) * (y2 - y1):
                continue
            kept.append((c, cx1 - w.x1, cy1 - w.y1, cx2 - w.x1, cy2 - w.y1))
        name = f"{path.stem}_t{i:02d}"
        image.crop(w.as_tuple()).save(dst / "images" / f"{name}.jpg", quality=95)
        (dst / "labels" / f"{name}.txt").write_text(yolo_lines(kept, w.width, w.height))
    return len(windows)


def make_tiles(src_root: Path, size: int, overlap: float, min_area_ratio: float,
               fraction: float, workers: int) -> Path:  # fmt: skip
    """Tile the train split (the first ``fraction`` of images); returns the tiles' images dir.

    Reuses an existing tile set made with the same settings."""
    src = src_root / "VisDrone2019-DET-train"
    images = sorted((src / "images").glob("*.jpg"))
    images = images[: max(1, math.ceil(fraction * len(images)))]
    dst = src_root / f"VisDrone2019-DET-train-tiles{size}"
    stamp = dst / f".complete-{len(images)}-ov{overlap}-min{min_area_ratio}"
    if stamp.exists():
        print(f"tiles exist: {dst}", flush=True)
        return dst / "images"
    shutil.rmtree(dst, ignore_errors=True)
    (dst / "images").mkdir(parents=True)
    (dst / "labels").mkdir()
    jobs = [(p, src / "annotations" / f"{p.stem}.txt", dst, size, overlap, min_area_ratio)
            for p in images]  # fmt: skip
    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        count = sum(pool.map(tile_image, jobs, chunksize=16))
    stamp.touch()
    print(f"wrote {count} tiles from {len(images)} images to {dst}", flush=True)
    return dst / "images"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=1280, help="full-image mode only")
    parser.add_argument(
        "--tiles",
        type=int,
        default=0,
        help="slicing-aided fine-tuning: tile size (trains at this imgsz); 0 = off",
    )
    parser.add_argument("--train-imgsz", type=int, default=None,
                        help="tile mode: network input size (default: the tile size); "
                             "640 with --tiles 320 trains on 2x enlarged tiles")  # fmt: skip
    parser.add_argument(
        "--name", default=None, help="output weights stem (default: <model>-visdrone[-tiles])"
    )
    parser.add_argument("--tile-overlap", type=float, default=0.2)
    parser.add_argument("--min-area-ratio", type=float, default=0.1)
    parser.add_argument(
        "--batch",
        type=int,
        default=None,
        help="images per batch (default: 16 at imgsz <= 640, else 8; both fit a 12 GB "
        "RTX 3060); -1 lets Ultralytics pick, which chose 1-8 there",
    )
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--fraction", type=float, default=1.0, help="share of train images (dry runs)"
    )
    parser.add_argument("--data-root", type=Path, default=common.REPO / "data" / "visdrone")
    parser.add_argument("--project", type=Path, default=common.REPO / "bench_runs" / "train")
    parser.add_argument("--assets", type=Path, default=common.REPO / "bench_runs" / "assets")
    args = parser.parse_args()

    train = [convert(args.data_root, "train")]
    val_images = convert(args.data_root, "val")
    imgsz, suffix = args.imgsz, ""
    if args.tiles:
        train.append(make_tiles(args.data_root, args.tiles, args.tile_overlap,
                                args.min_area_ratio, args.fraction, args.workers))  # fmt: skip
        imgsz, suffix = args.train_imgsz or args.tiles, "-tiles"
    data = args.data_root / f"visdrone10{suffix}.yaml"
    data.write_text(
        "train:\n"
        + "".join(f"  - {t}\n" for t in train)
        + f"val: {val_images}\nnames:\n"
        + "".join(f"  {i}: {name}\n" for i, name in enumerate(NAMES))
    )
    print(f"labels written; data file {data}", flush=True)

    from ultralytics import YOLO

    batch = args.batch if args.batch is not None else (16 if imgsz <= 640 else 8)
    stem = Path(args.model).stem
    name = args.name or f"{stem}-visdrone{suffix}"
    run_name = f"{name}-{imgsz}"
    YOLO(args.model).train(
        data=str(data), epochs=args.epochs, imgsz=imgsz, batch=batch,
        device=args.device, workers=args.workers, fraction=args.fraction, val=False,
        project=str(args.project), name=run_name, exist_ok=True, plots=False, verbose=False,
    )  # fmt: skip
    last = args.project / run_name / "weights" / "last.pt"
    args.assets.mkdir(parents=True, exist_ok=True)
    target = args.assets / f"{name}.pt"
    shutil.copy(last, target)
    for record, ext in (("args.yaml", "train_args.yaml"), ("results.csv", "train_results.csv")):
        if (args.project / run_name / record).exists():
            shutil.copy(args.project / run_name / record, args.assets / f"{name}.{ext}")
    print(f"Wrote {target}", flush=True)


if __name__ == "__main__":
    main()
