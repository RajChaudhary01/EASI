"""Fusion ablation on cached tile detections: COCO AP per fusion variant, per model.

    python benchmarks/fusion_ablation.py bench_runs/cache/*-train.pt
    python benchmarks/fusion_ablation.py bench_runs/cache/*-val.pt --variants nms seam_wbf

Reads caches written by :mod:`cache_detections`, fuses each image on the CPU with every
variant and scores the result exactly as ``accuracy.py`` does, plus **seam AP**: AP counting
only the objects a tile edge cuts (:func:`accuracy.seam_ground_truth`), where fusion acts.
The variant list is fixed in advance (``VARIANTS``); choose on the train split, report on val.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import accuracy  # noqa: E402
import fusion_candidates  # noqa: E402

from easi.postprocess import fuse  # noqa: E402
from easi.slicing import CanvasDetections, truncation_flags  # noqa: E402

# name → keyword arguments for easi.postprocess.fuse
VARIANTS: dict[str, dict[str, Any]] = {
    "nms": {"mode": "nms"},
    "wbf": {"mode": "wbf"},
    "seam_wbf": {"mode": "seam_wbf"},  # the published default so far
    "seam_nms": {"mode": "seam_nms"},
    "wbf+max": {"mode": "wbf", "score_mode": "max"},
    "seam_wbf+max": {"mode": "seam_wbf", "score_mode": "max"},
    "seam_wbf+max+rel": {"mode": "seam_wbf", "score_mode": "max", "min_relative_score": 0.5},
    "tile_nms+wbf+max+rel": {"mode": "wbf", "per_tile_nms": True, "score_mode": "max",
                             "min_relative_score": 0.5},
    "tile_nms+seam_nms": {"mode": "seam_nms", "per_tile_nms": True},
    "tile_nms+seam_wbf": {"mode": "seam_wbf", "per_tile_nms": True},
    "tile_nms+seam_wbf+max": {"mode": "seam_wbf", "per_tile_nms": True, "score_mode": "max"},
    "tile_nms+seam_wbf+max+rel": {"mode": "seam_wbf", "per_tile_nms": True,
                                  "score_mode": "max", "min_relative_score": 0.5},
}  # fmt: skip
# Added after the first train ablation (FCOS/RetinaNet lose with seam fusion): only boxes
# above a score join seam fusion. Chosen on train; val untouched until the final choice.
_BEST = {"mode": "seam_wbf", "per_tile_nms": True, "score_mode": "max", "min_relative_score": 0.5}
for _t in (0.1, 0.25, 0.5):
    VARIANTS[f"tile_nms+seam_wbf+max+rel+seam>={_t}"] = {**_BEST, "seam_min_score": _t}
    VARIANTS[f"tile_nms+seam_nms+seam>={_t}"] = {"mode": "seam_nms", "per_tile_nms": True,
                                                 "seam_min_score": _t}  # fmt: skip
# The default's four fixed knobs, one at a time (chosen on train): the fusion IoU
# (per-tile NMS and WBF), the edge tolerance as a fraction of the slice, and the seam link's
# min_parallel_iou and max_edge_gap. "iou" and "edge_frac" are read by run_variant.
# Result on train (8 models, mean / worst model vs the default, x100): iou 0.6 +0.05 / -0.01
# AP, +0.10 / +0.02 seam AP; iou 0.4 -0.15 AP; edge 1% +0.02 / -0.09 AP, +0.16 / -0.21 seam
# AP; edge 3% -0.13 AP; max_edge_gap 0.2 +0.03 / -0.01 AP. min_parallel_iou only gates links
# between tiles that merely touch (no overlap), and max_edge_gap 0.05 is below the 2*tol floor
# on VisDrone's small objects: both exactly 0. No change clears the noise (bootstrap CI widths
# 0.1-1.0) on its own, but iou 0.6 was then confirmed on val (11/11 models, mean +0.08 AP,
# +0.13 seam AP) and the control below shows it hurts plain NMS (-0.04 AP on train, 0.7:
# -0.19), so 0.5 stays NMS's best and 0.6 becomes the seam modes' default ("v0.1-default").
_DEFAULT = {**_BEST, "seam_min_score": 0.5}
for _key, _values in (
    ("iou", (0.4, 0.6)),
    ("edge_frac", (0.01, 0.03)),
    ("min_parallel_iou", (0.4, 0.8)),
    ("max_edge_gap", (0.05, 0.2)),
):
    for _v in _values:
        VARIANTS[f"default+{_key}={_v:g}"] = {**_DEFAULT, _key: _v}
# Control for the iou result: does a higher IoU help plain NMS (supervision's merge) too?
for _v in (0.6, 0.7):
    VARIANTS[f"nms+iou={_v:g}"] = {"mode": "nms", "iou": _v}
# What fuse() does with no options, before the edge clean-up.
VARIANTS["v0.1-no-edge-cleanup"] = {**_DEFAULT, "iou": 0.6}
# The edge-piece clean-up is the last step of the default ("balanced", chosen
# on train, confirmed on val, test-dev, overlap 0.1, 320 px and DOTA; "aggressive" is opt-in).
VARIANTS["v0.1-default"] = {**_DEFAULT, "iou": 0.6, "edge_cleanup": "balanced"}
VARIANTS["v0.1-aggressive"] = {**_DEFAULT, "iou": 0.6, "edge_cleanup": "aggressive"}
# A two-level score gate (weak >= 0.2/0.3 joining around a strong box) and
# cross-class seam links with score x area voting were tried on train (8 models) and did
# not beat the default (mean AP -0.09 to +0.01, seam AP -0.86 to -0.06); removed.
# To close the 640 px gap to Ultralytics' tiling), prototypes in
# :mod:`fusion_candidates` ("impl": "candidate"), the v0.1-default pipeline plus a whole-view
# gate before seam fusion and/or a WBF box mode; and the TEST-ONLY reference merge
# ("impl": "reference", see that module's docstring). The library is untouched.
_CAND = {**VARIANTS["v0.1-default"], "impl": "candidate"}
VARIANTS["cand:default"] = dict(_CAND)  # must equal v0.1-default bit for bit
VARIANTS["gate"] = {**_CAND, "whole_view_gate_on": True}
VARIANTS["gate@0.8"] = {**_CAND, "whole_view_gate_on": True, "gate_min_inside": 0.8}
VARIANTS["gate+ratio1.5"] = {**_CAND, "whole_view_gate_on": True, "gate_max_ratio": 1.5}
VARIANTS["best"] = {**_CAND, "box_mode": "best"}
VARIANTS["whole"] = {**_CAND, "box_mode": "whole"}
VARIANTS["gate+best"] = {**_CAND, "whole_view_gate_on": True, "box_mode": "best"}
VARIANTS["gate+whole"] = {**_CAND, "whole_view_gate_on": True, "box_mode": "whole"}
VARIANTS["gate+whole+tol2"] = {**_CAND, "whole_view_gate_on": True, "box_mode": "whole",
                               "edge_frac": 0.0}  # fmt: skip
# Edge tolerance of the fusion steps (the cached truncation flags keep the engine's 2% of the
# slice): a fixed 2 px (edge_frac 0 -> max(2, 0)) or 1%, alone and with the gate / whole vote.
VARIANTS["tol2"] = {**_CAND, "edge_frac": 0.0}
VARIANTS["gate+tol2"] = {**_CAND, "whole_view_gate_on": True, "edge_frac": 0.0}
# Library-faithful: one tolerance for flags and fusion (to_canvas would flag at 2 px too).
VARIANTS["tol2+flags2"] = {**_CAND, "edge_frac": 0.0, "flag_frac": 0.0}
VARIANTS["gate+tol2+flags2"] = {**_CAND, "whole_view_gate_on": True, "edge_frac": 0.0,
                                "flag_frac": 0.0}  # fmt: skip
VARIANTS["cand:flags2%"] = {**_CAND, "flag_frac": 0.02}  # check: must equal cand:default
# More variants: class-agnostic gate, stricter gate, Soft-NMS on top.
_GTF = {**_CAND, "whole_view_gate_on": True, "edge_frac": 0.0, "flag_frac": 0.0}
VARIANTS["gate(agn)+tol2+flags2"] = {**_GTF, "gate_class_agnostic": True}
VARIANTS["gate@0.8+tol2+flags2"] = {**_GTF, "gate_min_inside": 0.8}
VARIANTS["gate+tol2+flags2+softnms0.5"] = {**_GTF, "post_softnms": 0.5}
VARIANTS["gate(agn)+tol2"] = {**_CAND, "whole_view_gate_on": True, "edge_frac": 0.0,
                             "gate_class_agnostic": True}  # fmt: skip
VARIANTS["whole+tol2"] = {**_CAND, "box_mode": "whole", "edge_frac": 0.0}
VARIANTS["gate+whole+tol1%"] = {**_CAND, "whole_view_gate_on": True, "box_mode": "whole",
                                "edge_frac": 0.01}  # fmt: skip
for _v in (0.7, 0.5):
    VARIANTS[f"ref:drop-nms-restore:iou{_v:g}"] = {"impl": "reference", "iou": _v}
# Re-tune with the gate on: the default's knobs were chosen before the gate
# existed. One knob at a time on top of gate+tol2; chosen on train, confirmed held-out.
_GT2 = {**_CAND, "whole_view_gate_on": True, "edge_frac": 0.0}
for _v in (0.55, 0.65, 0.7):
    VARIANTS[f"gate+tol2+iou{_v:g}"] = {**_GT2, "iou": _v}
for _v in (0.3, 0.7):
    VARIANTS[f"gate+tol2+seam>={_v:g}"] = {**_GT2, "seam_min_score": _v}
VARIANTS["gate+tol2+aggressive"] = {**_GT2, "edge_cleanup": "aggressive"}
VARIANTS["gate+tol2+no-cleanup"] = {**_GT2, "edge_cleanup": "off"}
VARIANTS["gate+tol2+rel0.3"] = {**_GT2, "min_relative_score": 0.3}
VARIANTS["gate@0.3+tol2"] = {**_GT2, "gate_min_inside": 0.3}


# Each variant states every option: fuse()'s defaults changed to the chosen variant, and
# the table must stay reproducible.
_LEGACY = {"per_tile_nms": False, "score_mode": "mean", "min_relative_score": 0.0,
           "seam_min_score": 0.0, "edge_cleanup": False, "whole_view_gate": "off"}  # fmt: skip
VARIANTS = {name: {**_LEGACY, **kwargs} for name, kwargs in VARIANTS.items()}
# v0.1.1 default: the library's fuse() with the whole-view gate and a fixed 2 px
# fusion tolerance; must equal the "gate+tol2" prototype bit for bit.
VARIANTS["v0.1.1-default"] = {**VARIANTS["v0.1-default"], "whole_view_gate": "class",
                              "edge_frac": 0.0}  # fmt: skip
VARIANTS["v0.1.1-default+any"] = {**VARIANTS["v0.1.1-default"], "whole_view_gate": "any"}
# Overlapping Box Suppression (Kos 2025, SegTrackDetect), the closest
# published box-level seam merge, as a baseline. Class-agnostic as published, at its command
# line default 0.7 and function default 0.6; "+class" (not in the original) is kinder to it.
# Overlap study (overlap_study.py): merges without the seam join, and Ultralytics' own merge.
VARIANTS["gate-nms"] = {"impl": "gate_only", "gate_mode": "nms", "iou": 0.5, "edge_frac": 0.0}
VARIANTS["gate-nojoin"] = {"impl": "gate_only", "gate_mode": "nojoin", "iou": 0.6, "edge_frac": 0.0}
VARIANTS["ultralytics-merge@0.7"] = {"impl": "ultralytics", "iou": 0.7}
VARIANTS["ultralytics-merge@0.5"] = {"impl": "ultralytics", "iou": 0.5}
VARIANTS["obs@0.7"] = {"impl": "obs", "th": 0.7}
VARIANTS["obs@0.6"] = {"impl": "obs", "th": 0.6}
VARIANTS["obs@0.7+class"] = {"impl": "obs", "th": 0.7, "class_aware": True}


def _reflag(det: CanvasDetections, windows: torch.Tensor, tol: float) -> CanvasDetections:
    """``det`` with truncation flags recomputed at ``tol`` px, as ``to_canvas`` would set them
    (the library uses one edge tolerance for the flags and the fusion steps)."""
    win = windows.to(det.boxes.device, torch.float32)[det.tile_ids.long()]
    local = det.boxes - torch.stack([win[:, 0], win[:, 1], win[:, 0], win[:, 1]], dim=1)
    size = (float(windows[:, 2].max()), float(windows[:, 3].max()))
    return det._replace(truncation=truncation_flags(local, win, size, tol))


def fuse_variant(
    det: CanvasDetections, windows: torch.Tensor, slice_size: int, kwargs: dict[str, Any]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One image fused with a ``VARIANTS`` entry: the library's :func:`fuse` or, by its
    ``"impl"`` key, a :mod:`fusion_candidates` prototype or the test-only reference merge."""
    kwargs = dict(kwargs)
    impl = kwargs.pop("impl", "fuse")
    iou = kwargs.pop("iou", 0.5)
    edge_tolerance = max(2.0, kwargs.pop("edge_frac", 0.02) * slice_size)  # EASI's default
    flag_frac = kwargs.pop("flag_frac", None)
    if flag_frac is not None:  # recompute the cached truncation flags at another tolerance
        det = _reflag(det, windows, max(2.0, flag_frac * slice_size))
    post_softnms = kwargs.pop("post_softnms", None)
    out = _fuse_impl(impl, det, windows, iou, edge_tolerance, kwargs)
    if post_softnms is not None:  # Gaussian Soft-NMS as a last step (candidate, not in the library)
        from phase2_fusion_probe import soft_nms  # lazy: that module imports this one

        out = soft_nms(*out, sigma=post_softnms)
    return out


def _fuse_impl(impl: str, det: CanvasDetections, windows: torch.Tensor, iou: float,
               edge_tolerance: float, kwargs: dict[str, Any]):  # fmt: skip
    if impl == "fuse":
        return fuse(det, windows, iou_threshold=iou, edge_tolerance=edge_tolerance, **kwargs)
    if impl == "obs":  # published baseline, see obs_baseline.py
        import obs_baseline

        return obs_baseline.obs_fuse(det, windows, **kwargs)
    if impl == "gate_only":  # the merge without the seam join
        import overlap_merges

        return overlap_merges.gate_only(det, windows, kwargs["gate_mode"], iou, edge_tolerance)
    if impl == "ultralytics":  # the real merge_tiles, optional import
        import overlap_merges

        return overlap_merges.ultralytics_merge(det, windows, iou, kwargs.get("max_det", 300))
    if impl == "reference":
        for key in _LEGACY:
            kwargs.pop(key, None)
        return fusion_candidates.reference_merge(det, windows, iou, edge_tolerance, **kwargs)
    assert impl == "candidate", impl
    assert kwargs.pop("whole_view_gate") == "off"  # the prototype has its own gate switch
    assert kwargs.pop("mode") == "seam_wbf" and kwargs.pop("per_tile_nms") is True
    return fusion_candidates.fuse_candidate(det, windows, iou, edge_tolerance, **kwargs)


def run_variant(cache: dict[str, Any], kwargs: dict[str, Any]) -> dict[str, float]:
    settings = cache["settings"]
    names = cache["names"]
    detections = []
    for image_id, record in enumerate(cache["records"], start=1):
        det = CanvasDetections(*(record[f] for f in CanvasDetections._fields))
        boxes, scores, labels = fuse_variant(det, record["windows"], settings["slice"], kwargs)
        detections += accuracy._rows_to_coco(
            image_id,
            boxes.tolist(),
            scores.tolist(),
            [names[i] for i in labels.tolist()],
            cache.get("name_to_eval"),
        )
    metrics = accuracy.evaluate(cache["gt"], detections)
    seam = accuracy.evaluate(cache["seam_gt"], detections)
    metrics.update(seamAP=seam["AP"], seamAP50=seam["AP50"], seam_objects=cache["seam_objects"])
    return metrics


_CACHES: dict[Path, dict[str, Any]] = {}


def _load(path: Path) -> dict[str, Any]:
    """The cache at ``path``; a worker keeps only its current cache in memory (DOTA caches
    are large, and holding every cache per worker exhausted a 30 GB container)."""
    if path not in _CACHES:
        _CACHES.clear()
        cache = torch.load(path, weights_only=True)
        windows = {i: r["windows"] for i, r in enumerate(cache["records"], start=1)}
        cache["seam_gt"], cache["seam_objects"] = accuracy.seam_ground_truth(cache["gt"], windows)
        _CACHES[path] = cache
    return _CACHES[path]


def _task(path: Path, name: str) -> tuple[dict[str, float], float]:
    """One (cache, variant) pair, in a worker process (single-threaded torch)."""
    torch.set_num_threads(1)
    start = time.perf_counter()
    return run_variant(_load(path), VARIANTS[name]), time.perf_counter() - start


def _label(cache: dict[str, Any]) -> str:
    data = cache.get("dataset", "visdrone")
    overlap = cache["settings"].get("overlap", 0.2)
    ov = "" if overlap == 0.2 else f", overlap {overlap:g}"
    slice_size, imgsz = cache["settings"].get("slice", 640), cache["settings"].get("imgsz", 640)
    sl = "" if slice_size == 640 else f", slice {slice_size}"
    im = "" if imgsz == 640 else f", imgsz {imgsz}"
    return (
        f"{Path(cache['model']).name} ({data} {cache['split']}{ov}{sl}{im}, "
        f"{len(cache['records'])} img)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("caches", type=Path, nargs="+")
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS))
    parser.add_argument("--out", type=Path, default=None, help="write all results as JSON")
    parser.add_argument("--jobs", type=int, default=os.cpu_count(), help="worker processes")
    args = parser.parse_args()

    labels = {path: _label(torch.load(path, weights_only=True)) for path in args.caches}
    pairs = [(path, name) for path in args.caches for name in args.variants]
    with ProcessPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futures = {pair: pool.submit(_task, *pair) for pair in pairs}
        done = {pair: f.result() for pair, f in futures.items()}

    results: dict[str, dict[str, dict[str, float]]] = {}
    for path in args.caches:
        label = labels[path]
        print(f"\n{label}\n| variant | AP | AP50 | AP_small | AR500 | seam AP | seam AP50 | s |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|")
        results[label] = {}
        for name in args.variants:
            m, seconds = done[(path, name)]
            results[label][name] = m
            print(
                f"| {name} | {m['AP']:.4f} | {m['AP50']:.4f} | {m['AP_small']:.4f} | "
                f"{m['AR500']:.4f} | {m['seamAP']:.4f} | {m['seamAP50']:.4f} | {seconds:.0f} |"
            )

    if len(results) > 1:
        counts = ", ".join(str(results[h][args.variants[0]]["seam_objects"]) for h in results)
        print(f"\nseam AP counts {counts} cut objects per model")
        print("\nAP minus nms, per model (×100), and mean over models")
        header = list(results)
        print("| variant | " + " | ".join(h.split(" (")[0] for h in header) + " | mean | min |")
        print("|---|" + "---:|" * (len(header) + 2))
        for name in args.variants:
            deltas = [100 * (results[h][name]["AP"] - results[h]["nms"]["AP"]) for h in header]
            print(f"| {name} | " + " | ".join(f"{d:+.2f}" for d in deltas)
                  + f" | {sum(deltas) / len(deltas):+.2f} | {min(deltas):+.2f} |")  # fmt: skip
    if args.out:
        args.out.write_text(json.dumps({
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "variants": {n: VARIANTS[n] for n in args.variants}, "results": results,
        }, indent=2))  # fmt: skip
        print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
