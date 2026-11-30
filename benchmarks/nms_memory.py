"""Memory and time of the merge step vs boxes per frame: supervision's NMS vs easi's fusion.

    python benchmarks/nms_memory.py                               # 1k ... 70k boxes
    python benchmarks/nms_memory.py --boxes 1000 5000 10000 --max-gb 8
    python benchmarks/nms_memory.py --caches bench_runs/caches_dota/*.pt   # real box counts too

Huge aerial frames give tens of thousands of raw boxes after slicing (a 13k x 4k DOTA image:
up to ~70k at conf 0.05). This times the merge step alone on synthetic frames of N raw boxes:

* ``supervision``: ``sv.Detections.with_nms`` (what ``InferenceSlicer`` calls with its default
  ``overlap_filter``). Its ``box_non_max_suppression`` builds the full N x N IoU matrix in NumPy,
  so memory grows with N squared.
* ``easi`` (``fuse``, default ``seam_wbf`` and ``nms``), on the CPU: pairwise steps run in
  bounded chunks (``PAIR_CHUNK``).

Each (method, N) runs in a fresh process; peak memory is the growth of the process's peak RSS
during the call. A supervision size whose estimated memory (fitted on the smaller sizes)
exceeds ``--max-gb`` is skipped and reported with that estimate rather than run.

``--caches`` adds the real raw box counts per frame from detection caches
(``cache_detections.py``) at two confidence thresholds: 0.05 (accuracy runs) and 0.25 (typical
deployment).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    import resource
except ImportError:  # Windows has no POSIX resource module
    resource = None  # type: ignore[assignment]

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

CANVAS = (13000, 4000)  # a large DOTA frame
SLICE, OVERLAP = 640, 0.2


def _peak_rss_bytes() -> int:
    if resource is None:
        raise RuntimeError("benchmarks/nms_memory.py requires POSIX resource.getrusage")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024  # Linux reports KiB


def synthetic_frame(n: int, seed: int = 0) -> dict[str, np.ndarray]:
    """``n`` raw boxes as slicing produces them: objects seen by one or more overlapping tiles
    (the copies differ by a few pixels), 15 classes, scores in [0.05, 1)."""
    from easi.grid import calculate_slice_grid, windows_to_tensor

    rng = np.random.default_rng(seed)
    objects = max(1, n // 2)
    wh = rng.uniform(8, 60, (objects, 2))
    xy = rng.uniform(0, 1, (objects, 2)) * (np.array(CANVAS) - wh)
    copies = rng.integers(0, objects, n - objects)
    idx = np.concatenate([np.arange(objects), copies])
    xy1 = xy[idx] + rng.normal(0, 2, (n, 2))
    boxes = np.concatenate([xy1, xy1 + wh[idx] * rng.uniform(0.9, 1.1, (n, 1))], 1).astype(
        np.float32
    )
    windows = windows_to_tensor(
        calculate_slice_grid(*CANVAS, SLICE, SLICE, OVERLAP, OVERLAP)
    ).numpy()
    centre = (boxes[:, :2] + boxes[:, 2:]) / 2
    inside = (
        (centre[:, None, 0] >= windows[None, :, 0])
        & (centre[:, None, 0] < windows[None, :, 2])
        & (centre[:, None, 1] >= windows[None, :, 1])
        & (centre[:, None, 1] < windows[None, :, 3])
    )
    tile = inside.argmax(1)  # fmt: skip
    return {"boxes": boxes, "scores": rng.uniform(0.05, 1, n).astype(np.float32),
            "labels": rng.integers(0, 15, n), "tiles": tile, "windows": windows}  # fmt: skip


def _run(method: str, n: int, queue: mp.Queue) -> None:
    """Child process: build the frame, then time one merge and record its peak memory."""
    try:
        frame = synthetic_frame(n)
        if method == "supervision":
            import supervision as sv

            det = sv.Detections(xyxy=frame["boxes"], confidence=frame["scores"],
                                class_id=frame["labels"])  # fmt: skip
            base = _peak_rss_bytes()
            start = time.perf_counter()
            kept = len(det.with_nms(threshold=0.5, class_agnostic=False))
        else:
            import torch

            from easi.postprocess import fuse
            from easi.slicing import CanvasDetections, truncation_flags

            torch.set_num_threads(1)  # as EASI fuses on the CPU
            boxes = torch.from_numpy(frame["boxes"])
            tiles = torch.from_numpy(frame["tiles"]).long()
            win = torch.from_numpy(frame["windows"]).float()
            local = boxes - win[tiles][:, :2].repeat(1, 2)
            trunc = truncation_flags(local, win[tiles], CANVAS, 12.8)
            det = CanvasDetections(
                boxes,
                torch.from_numpy(frame["scores"]),
                torch.from_numpy(frame["labels"]).long(),
                tiles,
                trunc,
            )
            mode = method.split(":")[1]
            base = _peak_rss_bytes()
            start = time.perf_counter()
            kept = fuse(det, win, mode=mode, edge_tolerance=12.8)[0].shape[0]
        seconds = time.perf_counter() - start
        queue.put({"seconds": seconds, "peak_gb": (_peak_rss_bytes() - base) / 2**30, "kept": kept})
    except MemoryError:
        queue.put({"error": "MemoryError"})


def measure(method: str, n: int) -> dict[str, Any]:
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    proc = ctx.Process(target=_run, args=(method, n, queue))
    proc.start()
    proc.join()
    if proc.exitcode != 0 and queue.empty():
        return {"error": f"killed (exit {proc.exitcode}; out of memory?)"}
    return queue.get()


def cache_box_counts(paths: list[Path]) -> list[dict[str, Any]]:
    import torch

    rows = []
    for path in paths:
        cache = torch.load(path, weights_only=True)
        for conf in (0.05, 0.25):
            counts = np.array([int((r["scores"] >= conf).sum()) for r in cache["records"]])
            rows.append({"cache": path.name, "conf": conf, "images": len(counts),
                         "median": int(np.median(counts)), "p95": int(np.percentile(counts, 95)),
                         "max": int(counts.max())})  # fmt: skip
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--boxes", type=int, nargs="+", default=[1000, 5000, 10000, 20000, 40000, 70000]
    )
    parser.add_argument(
        "--methods", nargs="+", default=["supervision", "easi:seam_wbf", "easi:nms"]
    )
    total_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    parser.add_argument(
        "--max-gb",
        type=float,
        default=round(0.6 * total_gb, 1),
        help="skip supervision sizes estimated above this (default: 60%% of RAM)",
    )
    parser.add_argument("--caches", type=Path, nargs="*", default=[])
    parser.add_argument("--out", type=Path, default=common.REPO / "benchmarks" / "results")
    args = parser.parse_args()

    results: dict[str, list[dict[str, Any]]] = {}
    print("| method | boxes | seconds | peak memory GB | boxes kept |\n|---|---:|---:|---:|---:|")
    for method in args.methods:
        rows, per_n2 = [], []
        for n in sorted(args.boxes):
            if method == "supervision" and per_n2:
                estimate = max(per_n2) * n * n
                if estimate > args.max_gb:
                    rows.append({"boxes": n, "skipped": f"needs ~{estimate:.0f} GB (est.)"})
                    print(
                        f"| {method} | {n} | – | ~{estimate:.0f} (est., skipped) | – |", flush=True
                    )
                    continue
            row = {"boxes": n, **measure(method, n)}
            rows.append(row)
            if "error" in row:
                print(f"| {method} | {n} | {row['error']} | | |", flush=True)
                continue
            if method == "supervision" and n >= 2000:
                per_n2.append(row["peak_gb"] / (n * n))
            print(
                f"| {method} | {n} | {row['seconds']:.2f} | {row['peak_gb']:.2f} | {row['kept']} |",
                flush=True,
            )
        results[method] = rows

    counts = cache_box_counts(args.caches) if args.caches else []
    if counts:
        print("\nRaw boxes per frame in real caches\n| cache | conf | median | p95 | max |")
        print("|---|---:|---:|---:|---:|")
        for c in counts:
            print(f"| {c['cache']} | {c['conf']} | {c['median']} | {c['p95']} | {c['max']} |")

    report = {
        "benchmark": "nms_memory",
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": common.environment(__import__("torch").device("cpu")),
        "canvas": CANVAS,
        "max_gb": args.max_gb,
        "results": results,
        "cache_box_counts": counts,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"nms-memory-{report['timestamp'].replace(':', '')}.json"
    path.write_text(json.dumps(report, indent=2))
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
