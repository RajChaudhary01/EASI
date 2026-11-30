"""Fusion probe on cached tile detections: techniques from the literature review
on top of the v0.1 default fusion.

    python benchmarks/phase2_fusion_probe.py --check bench_runs/caches/yolo11s.pt-train.pt
    python benchmarks/phase2_fusion_probe.py bench_runs/caches/*-train.pt --out probe-train.json

``src/easi`` is not changed: :func:`fuse_probe` repeats :func:`easi.postprocess.fuse`'s steps
for the seam_wbf default (valid boxes, per-tile NMS, seam fusion of boxes scoring >= 0.5,
WBF) using easi's own functions, with two hooks: a rescoring step after per-tile NMS and a
replaceable final merge. ``--check`` proves the copy is exact before any variant is trusted.

Variants (fixed before the first run):

* ``cons_b*`` / ``cons_p*``: overlap consensus. A box that lies whole (``edge_tolerance``
  inside every side) in another tile's window, and is not cut by its own tile, was seen in
  full by that tile too. If that tile has a same-class box with IoU >= 0.5, the score
  becomes ``1 - (1 - s) * prod(1 - beta * s_match)`` (``beta = 1`` is noisy-OR). If no tile
  that saw it confirms it, the score is multiplied by ``penalty``. The caches keep boxes
  down to 0.05, so "no match" means the other tile scored it below 0.05.
* ``diou@t``: the final WBF clusters with DIoU (IoU minus squared centre distance over the
  squared diagonal of the enclosing box) instead of IoU.
* ``nwd_small@t`` / ``nwd_scaled@t``: the final WBF clusters with NWD (Wang et al. 2021):
  ``exp(-W2 / C)``. ``small``: C = 12.8 px, only when both boxes are small (max side < 32 px),
  IoU otherwise. ``scaled``: C = mean of the two boxes' sqrt(area), for all boxes.
* ``softnms@sigma``: Gaussian Soft-NMS (Bodla et al. 2017) replaces the final WBF.

Selection rule (fixed in advance): on the VisDrone **train** caches (8 models) a variant
passes if its mean AP gain over ``v0.1-default`` is at least +0.05 (x100) and no model loses
more than 0.10. Only passing variants are then run on val (and DOTA val); val is not used
for choosing.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import accuracy  # noqa: E402
from fusion_ablation import _label, _load  # noqa: E402

from easi.postprocess import batched_nms, box_iou_ios, fuse, seam_fuse, tile_nms, wbf  # noqa: E402
from easi.slicing import CanvasDetections  # noqa: E402

# v0.1 default fusion settings (what fuse() does with no options; see fusion_ablation.py).
IOU = 0.6
SEAM_MIN_SCORE = 0.5
MIN_RELATIVE_SCORE = 0.5
MATCH_IOU = 0.5  # consensus: same object seen by two tiles
SMALL = 32.0  # COCO "small" side in px
NWD_C = 12.8  # AI-TOD mean object size (the NWD paper's constant)


# --- similarity metrics, each [N, M] -----------------------------------------------------


def sim_iou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return box_iou_ios(a, b)[0]


def sim_diou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    iou = sim_iou(a, b)
    ca = (a[:, :2] + a[:, 2:]) / 2
    cb = (b[:, :2] + b[:, 2:]) / 2
    rho2 = ((ca[:, None, :] - cb[None, :, :]) ** 2).sum(-1)
    lt = torch.minimum(a[:, None, :2], b[None, :, :2])
    rb = torch.maximum(a[:, None, 2:], b[None, :, 2:])
    c2 = ((rb - lt) ** 2).sum(-1).clamp(min=1e-7)
    return iou - rho2 / c2


def _w2(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Wasserstein-2 distance between the boxes' Gaussians, [N, M]."""
    ca = (a[:, :2] + a[:, 2:]) / 2
    cb = (b[:, :2] + b[:, 2:]) / 2
    wa = (a[:, 2:] - a[:, :2]).clamp(min=1e-3)
    wb = (b[:, 2:] - b[:, :2]).clamp(min=1e-3)
    d2 = ((ca[:, None, :] - cb[None, :, :]) ** 2).sum(-1)
    d2 = d2 + (((wa[:, None, :] - wb[None, :, :]) / 2) ** 2).sum(-1)
    return d2.clamp(min=0).sqrt()


def sim_nwd_small(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    small_a = (a[:, 2:] - a[:, :2]).max(dim=1).values < SMALL
    small_b = (b[:, 2:] - b[:, :2]).max(dim=1).values < SMALL
    both = small_a[:, None] & small_b[None, :]
    return torch.where(both, torch.exp(-_w2(a, b) / NWD_C), sim_iou(a, b))


def sim_nwd_scaled(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    sa = ((a[:, 2:] - a[:, :2]).clamp(min=1e-3).prod(dim=1)).sqrt()
    sb = ((b[:, 2:] - b[:, :2]).clamp(min=1e-3).prod(dim=1)).sqrt()
    c = ((sa[:, None] + sb[None, :]) / 2).clamp(min=1.0)
    return torch.exp(-_w2(a, b) / c)


# --- generic-metric NMS / WBF / Soft-NMS ---------------------------------------------------


def _groups_of(labels: torch.Tensor) -> list[torch.Tensor]:
    return [(labels == g).nonzero().squeeze(1) for g in labels.unique().tolist()]


def nms_metric(boxes, scores, labels, sim: Callable, thr: float) -> torch.Tensor:
    """Greedy class-aware NMS with any similarity; suppresses ``sim > thr`` like torchvision.
    Returns kept indices sorted by descending score."""
    keep = []
    for idx in _groups_of(labels):
        idx = idx[torch.argsort(scores[idx], descending=True, stable=True)]
        b = boxes[idx]
        alive = torch.ones(idx.shape[0], dtype=torch.bool)
        for i in range(idx.shape[0]):
            if alive[i]:
                keep.append(idx[i])
                # One row at a time: without per-tile NMS a class can have ~10k raw boxes.
                alive &= ~(sim(b[i : i + 1], b)[0] > thr)
                alive[i] = False
    if not keep:
        return torch.zeros(0, dtype=torch.int64)
    keep = torch.stack(keep)
    return keep[torch.argsort(scores[keep], descending=True, stable=True)]


def wbf_metric(boxes, scores, labels, sim: Callable, thr: float = IOU,
               min_relative_score: float = MIN_RELATIVE_SCORE):  # fmt: skip
    """easi's WBF (seeded by NMS, best-seed membership with ``sim >= thr``, score of the
    seed) with a pluggable similarity."""
    if boxes.shape[0] <= 1:
        return boxes, scores, labels
    seeds = nms_metric(boxes, scores, labels, sim, thr)
    s = sim(boxes, boxes[seeds]) * (labels[:, None] == labels[seeds][None, :])
    best, best_seed = s.max(dim=1)
    member = best >= thr
    member &= scores >= min_relative_score * scores[seeds][best_seed]
    w = scores * member.to(boxes.dtype)
    coord = torch.zeros((seeds.shape[0], 4), dtype=boxes.dtype)
    coord.index_add_(0, best_seed, boxes * w[:, None])
    wsum = torch.zeros(seeds.shape[0], dtype=boxes.dtype)
    wsum.index_add_(0, best_seed, w)
    return coord / wsum.clamp(min=1e-7)[:, None], scores[seeds], labels[seeds]


def soft_nms(boxes, scores, labels, sigma: float, floor: float = 1e-3):
    """Gaussian Soft-NMS per class; boxes whose score decays below ``floor`` are dropped."""
    out_b, out_s, out_l = [], [], []
    for idx in _groups_of(labels):
        b, s = boxes[idx], scores[idx].clone()
        done = torch.zeros(idx.shape[0], dtype=torch.bool)
        for _ in range(idx.shape[0]):
            cand = torch.where(done, torch.full_like(s, -1.0), s)
            i = int(cand.argmax())
            if cand[i] < floor:
                break
            done[i] = True
            # One IoU row at a time: DOTA images have up to ~18k boxes of one class.
            decay = torch.exp(-(sim_iou(b[i : i + 1], b)[0] ** 2) / sigma)
            s = torch.where(done, s, s * decay)
        sel = done
        out_b.append(b[sel])
        out_s.append(s[sel])
        out_l.append(labels[idx][sel])
    if not out_b:
        return boxes, scores, labels
    return torch.cat(out_b), torch.cat(out_s), torch.cat(out_l)


# --- overlap consensus -----------------------------------------------------------------------


def consensus(det: CanvasDetections, windows: torch.Tensor, tol: float,
              beta: float, penalty: float) -> CanvasDetections:  # fmt: skip
    boxes, scores, labels, tiles, trunc = det
    if boxes.shape[0] == 0:
        return det
    win = windows.to(boxes.dtype)
    inner = torch.cat([win[:, :2] + tol, win[:, 2:] - tol], dim=1)  # [T, 4]
    # visible[i, u]: box i lies whole inside tile u's window
    visible = (
        (boxes[:, None, 0] >= inner[None, :, 0]) & (boxes[:, None, 1] >= inner[None, :, 1])
        & (boxes[:, None, 2] <= inner[None, :, 2]) & (boxes[:, None, 3] <= inner[None, :, 3])
    )  # fmt: skip
    visible[torch.arange(boxes.shape[0]), tiles] = False
    visible &= ~trunc.any(dim=1)[:, None]
    seen = visible.sum(dim=1)
    keep_prod = torch.ones_like(scores)  # prod(1 - beta * s_match)
    matched = torch.zeros_like(seen)
    # Tile pairs whose windows overlap; for each, boxes of t seen whole by u vs boxes of u.
    lt = torch.maximum(win[:, None, :2], win[None, :, :2])
    rb = torch.minimum(win[:, None, 2:], win[None, :, 2:])
    pairs = (((rb - lt) > 0).all(-1)).nonzero().tolist()
    for t, u in pairs:
        if t == u:
            continue
        a = ((tiles == t) & visible[:, u]).nonzero().squeeze(1)
        if a.numel() == 0:
            continue
        b = (tiles == u).nonzero().squeeze(1)
        if b.numel() == 0:
            continue
        iou = sim_iou(boxes[a], boxes[b]) * (labels[a][:, None] == labels[b][None, :])
        best, j = iou.max(dim=1)
        hit = best >= MATCH_IOU
        keep_prod[a[hit]] *= 1 - beta * scores[b[j[hit]]]
        matched[a[hit]] += 1
    new = 1 - (1 - scores) * keep_prod
    new = torch.where((seen > 0) & (matched == 0), scores * penalty, new)
    return CanvasDetections(boxes, new, labels, tiles, trunc)


# --- the fusion pipeline -------------------------------------------------------------------


def fuse_probe(det: CanvasDetections, windows: torch.Tensor, edge_tolerance: float,
               rescore: Callable | None = None, final: Callable | None = None,
               plain: bool = False):  # fmt: skip
    """fuse(mode="seam_wbf", edge_cleanup=False) with v0.1 defaults, plus the hooks.
    ``plain``: no per-tile NMS and no seam fusion, every valid box goes to ``final`` (the
    sahi / supervision merge)."""
    b = det.boxes
    valid = (b[:, 2] > b[:, 0]) & (b[:, 3] > b[:, 1])
    det = CanvasDetections(*(f[valid.nonzero().squeeze(1)] for f in det))
    if plain:
        return final(*det[:3])
    det = tile_nms(det, windows, IOU, False)
    if rescore is not None:
        det = rescore(det, windows, edge_tolerance)
    weak_mask = (det.scores < SEAM_MIN_SCORE).to(torch.uint8)
    order = torch.argsort(weak_mask, stable=True)
    k = det.scores.shape[0] - int(weak_mask.sum())
    weak = tuple(f[order[k:]] for f in det[:3])
    det = CanvasDetections(*(f[order[:k]] for f in det))
    merged = seam_fuse(det, windows, edge_tolerance, 0.6, 0.1, False)
    merged = tuple(torch.cat([m, w]) for m, w in zip(merged, weak, strict=True))
    if final is None:
        return wbf(*merged, IOU, False, "max", MIN_RELATIVE_SCORE)
    return final(*merged)


def _cons(beta: float, penalty: float) -> Callable:
    return lambda d, w, tol: consensus(d, w, tol, beta, penalty)


VARIANTS: dict[str, dict[str, Any]] = {"v0.1-default": {}}
for _beta in (0.25, 0.5, 1.0):
    VARIANTS[f"cons_b{_beta:g}"] = {"rescore": _cons(_beta, 1.0)}
for _pen in (0.5, 0.8):
    VARIANTS[f"cons_p{_pen:g}"] = {"rescore": _cons(0.0, _pen)}
VARIANTS["cons_b0.5_p0.8"] = {"rescore": _cons(0.5, 0.8)}
for _t in (0.5, 0.6):
    VARIANTS[f"diou@{_t:g}"] = {"final": lambda b, s, lb, t=_t: wbf_metric(b, s, lb, sim_diou, t)}
for _t in (0.7, 0.8):
    VARIANTS[f"nwd_small@{_t:g}"] = {
        "final": lambda b, s, lb, t=_t: wbf_metric(b, s, lb, sim_nwd_small, t)
    }
    VARIANTS[f"nwd_scaled@{_t:g}"] = {
        "final": lambda b, s, lb, t=_t: wbf_metric(b, s, lb, sim_nwd_scaled, t)
    }
for _sigma in (0.3, 0.5):
    VARIANTS[f"softnms@{_sigma:g}"] = {"final": lambda b, s, lb, g=_sigma: soft_nms(b, s, lb, g)}


# Test A: the same techniques on top of plain merging, at the 0.5 IoU sahi and supervision use.
def _keep(fn: Callable) -> Callable:
    def run(b, s, lb):
        k = fn(b, s, lb)
        return b[k], s[k], lb[k]

    return run


VARIANTS["plain_nms@0.5"] = {"plain": True, "final": lambda b, s, lb: batched_nms(b, s, lb, 0.5)}
VARIANTS["plain_wbf@0.5"] = {
    "plain": True,
    "final": lambda b, s, lb: wbf(b, s, lb, 0.5, False, "mean", 0.0),
}
VARIANTS["plain_diou_nms@0.5"] = {
    "plain": True,
    "final": _keep(lambda b, s, lb: nms_metric(b, s, lb, sim_diou, 0.5)),
}
# Control: the generic NMS with plain IoU (differs from torchvision on score ties / rounding
# at the threshold on some FCOS images), so DIoU is judged against the same code path.
VARIANTS["plain_iou_nms_generic@0.5"] = {
    "plain": True,
    "final": _keep(lambda b, s, lb: nms_metric(b, s, lb, sim_iou, 0.5)),
}
VARIANTS["plain_softnms@0.5"] = {"plain": True, "final": lambda b, s, lb: soft_nms(b, s, lb, 0.5)}


def _records(cache: dict[str, Any]):
    tol = max(2.0, 0.02 * cache["settings"]["slice"])  # EASI's default edge tolerance
    for image_id, record in enumerate(cache["records"], start=1):
        det = CanvasDetections(*(record[f] for f in CanvasDetections._fields))
        yield image_id, det, record["windows"], tol


def run_variant(cache: dict[str, Any], name: str) -> dict[str, float]:
    names, detections = cache["names"], []
    for image_id, det, windows, tol in _records(cache):
        boxes, scores, labels = fuse_probe(det, windows, tol, **VARIANTS[name])
        detections += accuracy._rows_to_coco(
            image_id, boxes.tolist(), scores.tolist(),
            [names[i] for i in labels.tolist()], cache.get("name_to_eval"),
        )  # fmt: skip
    metrics = accuracy.evaluate(cache["gt"], detections)
    seam = accuracy.evaluate(cache["seam_gt"], detections)
    metrics.update(seamAP=seam["AP"], seamAP50=seam["AP50"], seam_objects=cache["seam_objects"])
    return metrics


def check(path: Path) -> None:
    """fuse_probe == easi fuse(edge_cleanup=False) bit for bit (the probe's base predates the
    edge clean-up), and wbf_metric(IoU) == easi wbf()."""
    cache = _load(path)
    n_fuse = n_wbf = 0
    for _, det, windows, tol in _records(cache):
        ref = fuse(det, windows, edge_tolerance=tol, edge_cleanup=False)
        got = fuse_probe(det, windows, tol)
        assert all(torch.equal(r, g) for r, g in zip(ref, got, strict=True)), "fuse copy differs"
        n_fuse += 1
        ref_w = fuse_probe(det, windows, tol)
        got_w = fuse_probe(det, windows, tol, final=lambda b, s, lb: wbf_metric(b, s, lb, sim_iou))
        order_r = torch.argsort(ref_w[1], descending=True, stable=True)
        order_g = torch.argsort(got_w[1], descending=True, stable=True)
        same = ref_w[0].shape == got_w[0].shape and torch.allclose(
            ref_w[0][order_r], got_w[0][order_g], atol=1e-3) and torch.equal(
            ref_w[2][order_r], got_w[2][order_g])  # fmt: skip
        n_wbf += int(same)
        for mode, name in (("nms", "plain_nms@0.5"), ("wbf", "plain_wbf@0.5")):
            ref_p = fuse(det, windows, mode=mode, edge_tolerance=tol)
            got_p = fuse_probe(det, windows, tol, **VARIANTS[name])
            assert all(torch.equal(r, g) for r, g in zip(ref_p, got_p, strict=True)), name
    print("plain_nms / plain_wbf exact vs fuse(mode='nms' / 'wbf')")
    print(f"fuse copy exact on {n_fuse} images; wbf_metric(IoU) == wbf on {n_wbf}/{n_fuse}")


def _task(path: Path, name: str) -> tuple[dict[str, float], float]:
    torch.set_num_threads(1)
    start = time.perf_counter()
    return run_variant(_load(path), name), time.perf_counter() - start


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("caches", type=Path, nargs="+")
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    parser.add_argument("--base", default="v0.1-default", help="variant the summary compares to")
    parser.add_argument("--check", action="store_true", help="verify the pipeline copy and exit")
    args = parser.parse_args()
    if args.check:
        for path in args.caches:
            check(path)
        return

    labels = {path: _label(torch.load(path, weights_only=True)) for path in args.caches}
    pairs = [(path, name) for path in args.caches for name in args.variants]
    with ProcessPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futures = {pair: pool.submit(_task, *pair) for pair in pairs}
        done = {pair: f.result() for pair, f in futures.items()}

    results: dict[str, dict[str, dict[str, float]]] = {}
    for path in args.caches:
        label = labels[path]
        results[label] = {name: done[(path, name)][0] for name in args.variants}
        print(f"\n{label}\n| variant | AP | AP50 | AP_small | seam AP | s |")
        print("|---|---:|---:|---:|---:|---:|")
        for name in args.variants:
            m, sec = done[(path, name)]
            print(f"| {name} | {m['AP']:.4f} | {m['AP50']:.4f} | {m['AP_small']:.4f} | "
                  f"{m['seamAP']:.4f} | {sec:.0f} |")  # fmt: skip

    base = args.base
    header = list(results)
    print(f"\nChange vs {base} (x100): mean / worst model for AP, mean AP_small, mean seam AP")
    print("| variant | " + " | ".join(h.split(" (")[0] for h in header)
          + " | mean AP | worst AP | AP_small | seam AP | pass |")  # fmt: skip
    print("|---|" + "---:|" * (len(header) + 5))
    for name in args.variants:
        d = [100 * (results[h][name]["AP"] - results[h][base]["AP"]) for h in header]
        ds = [100 * (results[h][name]["AP_small"] - results[h][base]["AP_small"]) for h in header]
        dz = [100 * (results[h][name]["seamAP"] - results[h][base]["seamAP"]) for h in header]
        mean = sum(d) / len(d)
        ok = name != base and mean >= 0.05 and min(d) >= -0.10
        print(f"| {name} | " + " | ".join(f"{x:+.2f}" for x in d)
              + f" | {mean:+.2f} | {min(d):+.2f} | {sum(ds) / len(ds):+.2f} | "
              f"{sum(dz) / len(dz):+.2f} | {'yes' if ok else ''} |")  # fmt: skip
    if args.out:
        args.out.write_text(json.dumps({
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "variants": list(args.variants), "results": results,
        }, indent=2))  # fmt: skip
        print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
