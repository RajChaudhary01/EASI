"""Prototypes of the hybrid merge on cached tile detections.

Nothing here is used by the library: ``easi.postprocess`` stayed as it was while
these candidates were measured. :func:`fuse_candidate` rebuilds the v0.1-default pipeline
step by step from the library's own functions (bit for bit, see ``tests`` in the sanity
check) and adds the options under test:

* ``whole_view_gate``: before seam fusion, a box a tile edge cut gives way to a same-class
  box from another tile that was *not* cut, holds at least ``gate_min_inside`` of the piece
  and continues past the cut line. A piece no whole view covers is kept and goes to seam
  fusion; two whole neighbours never lie inside each other, so they stay apart.
* ``box_mode`` of the final weighted boxes fusion: ``"mean"`` (today: score-weighted mean of
  all members), ``"whole"`` (score-weighted mean of the members no tile edge cut, falling back
  to all members when every member is cut), ``"best"`` (the seed's box).

The idea behind both: **a box a tile cut has no vote on the sides of an object another
window saw whole.**

:func:`reference_merge` is a TEST-ONLY diagnostic written from the plain-language
description of the drop / class NMS / restore / NMS rule (no third-party code read or
used). It tells
whether the remaining gap to Ultralytics' tiling sits in the merge rule or in the per-tile
inference. It is not EASI's design and is never shipped.
"""

from __future__ import annotations

from typing import Literal

import torch
import torchvision

from easi.postprocess import (
    _EPS,
    PAIR_CHUNK,
    BoxTuple,
    EdgeCleanup,
    _best_seed_by_strips,
    _drop_empty_boxes,
    box_iou_ios,
    drop_edge_pieces,
    seam_fuse,
    tile_nms,
)
from easi.slicing import CanvasDetections

BoxMode = Literal["mean", "whole", "best"]
# Smaller than the library's PAIR_CHUNK: the ablation runs one worker per core.
_CHUNK = 1 << 23


def _chunks(rows: int, cols: int) -> list[tuple[int, int]]:
    step = max(1, _CHUNK // max(1, cols))
    return [(s, min(rows, s + step)) for s in range(0, rows, step)]


def _area(b: torch.Tensor) -> torch.Tensor:
    return ((b[:, 2] - b[:, 0]).clamp(min=0) * (b[:, 3] - b[:, 1]).clamp(min=0)).clamp(min=_EPS)


def _box_keys(boxes: torch.Tensor) -> torch.Tensor:
    """One int64 per box from its coordinates (quarter-pixel grid), to find identical boxes."""
    q = (boxes * 4).round().to(torch.int64).clamp(min=0, max=(1 << 16) - 1)
    # Multiplications, not shifts: MPS has no ``<<`` for int64.
    return q[:, 0] + q[:, 1] * (1 << 16) + q[:, 2] * (1 << 32) + q[:, 3] * (1 << 48)


def whole_view_gate(
    det: CanvasDetections,
    edge_tolerance: float,
    min_inside: float = 0.5,
    max_ratio: float | None = None,
    class_agnostic: bool = False,
) -> CanvasDetections:
    """Drop boxes a tile edge cut that a whole-view box from another tile covers.

    A cut box (any truncation flag) is dropped when a box from another tile with no
    truncation flag, of the same class unless ``class_agnostic``, holds at least
    ``min_inside`` of its area and reaches more than ``edge_tolerance`` past one of its cut
    lines. ``max_ratio`` (optional) also requires piece score <= ``max_ratio`` x other score.
    """
    boxes, scores, labels, tile_ids, truncation = det
    cut = truncation.any(dim=1)
    rows = cut.nonzero().squeeze(1)
    cols = (~cut).nonzero().squeeze(1)
    if rows.numel() == 0 or cols.numel() == 0:
        return det
    c = boxes[cols]
    area_rows = _area(boxes[rows])
    drop = torch.zeros(rows.shape[0], dtype=torch.bool, device=boxes.device)
    for start, stop in _chunks(rows.shape[0], cols.shape[0]):
        r = rows[start:stop]
        b = boxes[r]
        lt = torch.maximum(b[:, None, :2], c[None, :, :2])
        rb = torch.minimum(b[:, None, 2:], c[None, :, 2:])
        wh = (rb - lt).clamp(min=0)
        inside = wh[..., 0] * wh[..., 1] / area_rows[start:stop, None]
        # How far the other box reaches past each side of the piece (x1, y1, x2, y2).
        beyond = torch.cat([b[:, None, :2] - c[None, :, :2], c[None, :, 2:] - b[:, None, 2:]], 2)
        past = (truncation[r][:, None, :] & (beyond > edge_tolerance)).any(dim=2)
        m = (inside >= min_inside) & past & (tile_ids[r][:, None] != tile_ids[cols][None, :])
        if not class_agnostic:
            m &= labels[r][:, None] == labels[cols][None, :]
        if max_ratio is not None:
            m &= scores[r][:, None] <= max_ratio * scores[cols][None, :]
        drop[start:stop] = m.any(dim=1)
    keep = torch.ones(boxes.shape[0], dtype=torch.bool, device=boxes.device)
    keep[rows[drop]] = False
    idx = keep.nonzero().squeeze(1)
    return CanvasDetections(*(f[idx] for f in det))


def wbf_modes(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    labels: torch.Tensor,
    cut: torch.Tensor,
    iou_threshold: float,
    score_mode: str = "max",
    min_relative_score: float = 0.5,
    box_mode: BoxMode = "mean",
    class_agnostic: bool = False,
) -> BoxTuple:
    """:func:`easi.postprocess.wbf` with a ``box_mode``; ``"mean"`` reproduces it bit for bit."""
    if boxes.shape[0] <= 1:
        return boxes, scores, labels
    groups = torch.zeros_like(labels) if class_agnostic else labels
    seeds = torchvision.ops.batched_nms(boxes, scores, groups, iou_threshold)
    num_seeds = seeds.shape[0]
    seed_boxes, seed_groups = boxes[seeds], groups[seeds]
    if boxes.shape[0] * num_seeds <= PAIR_CHUNK:
        iou, _ = box_iou_ios(boxes, seed_boxes)
        best_iou, best_seed = (iou * (groups[:, None] == seed_groups[None, :])).max(dim=1)
    else:
        best_iou, best_seed = _best_seed_by_strips(boxes, groups, seed_boxes, seed_groups)
    member = best_iou >= iou_threshold
    if min_relative_score > 0:
        member &= scores >= min_relative_score * scores[seeds][best_seed]
    member_f = member.to(boxes.dtype)
    weights = scores * member_f
    if box_mode == "whole":
        whole = member & ~cut
        has_whole = torch.zeros(num_seeds, device=boxes.device, dtype=boxes.dtype)
        has_whole.index_add_(0, best_seed, whole.to(boxes.dtype))
        weights = torch.where(has_whole[best_seed] > 0, weights * (~cut).to(boxes.dtype), weights)
    coord_sum = torch.zeros((num_seeds, 4), device=boxes.device, dtype=boxes.dtype)
    coord_sum.index_add_(0, best_seed, boxes * weights[:, None])
    weight_sum = torch.zeros(num_seeds, device=boxes.device, dtype=boxes.dtype)
    weight_sum.index_add_(0, best_seed, weights)
    # Scores follow the library: "max" = the seed's; "mean" = mean member score (all members).
    if score_mode == "max":
        fused_scores = scores[seeds]
    else:
        all_w = torch.zeros(num_seeds, device=boxes.device, dtype=boxes.dtype)
        all_w.index_add_(0, best_seed, scores * member_f)
        count = torch.zeros(num_seeds, device=boxes.device, dtype=boxes.dtype)
        count.index_add_(0, best_seed, member_f)
        fused_scores = all_w / count.clamp(min=1)
    if box_mode == "best":
        fused_boxes = seed_boxes
    else:
        fused_boxes = coord_sum / weight_sum.clamp(min=_EPS)[:, None]
    return fused_boxes, fused_scores, labels[seeds]


def fuse_candidate(
    det: CanvasDetections,
    windows: torch.Tensor,
    iou_threshold: float = 0.6,
    edge_tolerance: float = 2.0,
    *,
    whole_view_gate_on: bool = False,
    gate_min_inside: float = 0.5,
    gate_max_ratio: float | None = None,
    box_mode: BoxMode = "mean",
    score_mode: str = "max",
    min_relative_score: float = 0.5,
    seam_min_score: float = 0.5,
    edge_cleanup: EdgeCleanup | str = "balanced",
    min_parallel_iou: float = 0.6,
    max_edge_gap: float = 0.1,
    class_agnostic: bool = False,
    gate_class_agnostic: bool = False,
) -> BoxTuple:
    """The v0.1-default ``seam_wbf`` pipeline (per-tile NMS, score split, seam fusion, WBF,
    edge clean-up) with the candidate options; all options at their defaults reproduce
    ``fuse(..., mode="seam_wbf")`` bit for bit."""
    det = _drop_empty_boxes(det)
    det = tile_nms(det, windows, iou_threshold, class_agnostic)
    if whole_view_gate_on:
        det = whole_view_gate(
            det,
            edge_tolerance,
            gate_min_inside,
            gate_max_ratio,
            class_agnostic or gate_class_agnostic,
        )
    cut_all = det.truncation.any(dim=1)
    # Same split as the library's _split_by_score: a stable sort puts strong boxes first.
    weak_mask = (det.scores < seam_min_score).to(torch.uint8)
    order = torch.argsort(weak_mask, stable=True)
    num_strong = det.scores.shape[0] - int(weak_mask.sum())
    strong = CanvasDetections(*(f[order[:num_strong]] for f in det))
    weak = tuple(f[order[num_strong:]] for f in det[:3])
    weak_cut = cut_all[order[num_strong:]]

    m_boxes, m_scores, m_labels = seam_fuse(
        strong, windows, edge_tolerance, min_parallel_iou, max_edge_gap, class_agnostic
    )
    # A box seam fusion left untouched keeps its flag (found by identical coordinates); a
    # merged union of fragments counts as whole.
    strong_cut = strong.truncation.any(dim=1)
    m_cut = torch.isin(_box_keys(m_boxes), _box_keys(strong.boxes[strong_cut]))
    boxes = torch.cat([m_boxes, weak[0]])
    scores = torch.cat([m_scores, weak[1]])
    labels = torch.cat([m_labels, weak[2]])
    cut = torch.cat([m_cut, weak_cut])
    fused = wbf_modes(
        boxes, scores, labels, cut, iou_threshold, score_mode, min_relative_score, box_mode,
        class_agnostic,
    )  # fmt: skip
    if edge_cleanup in ("off", False):
        return fused
    return drop_edge_pieces(*fused, windows, edge_tolerance, edge_cleanup, class_agnostic)


# ----------------------------------------------------------------------------------------
# TEST-ONLY reference: the drop / class NMS / restore / NMS rule, from a written
# description. Not EASI's design, not shipped; here only to locate the gap (merge vs inference).
# ----------------------------------------------------------------------------------------


def reference_merge(
    det: CanvasDetections,
    windows: torch.Tensor,
    iou_threshold: float = 0.7,
    edge_tolerance: float = 2.0,
    class_agnostic: bool = False,
) -> BoxTuple:
    """1. a box cut by an inner edge of its tile is dropped when another window sees its area
    clear of that window's own inner edges (by ``edge_tolerance``); 2. class-aware NMS;
    3. a dropped box returns if no kept same-class box covers half of it; 4. NMS again."""
    det = _drop_empty_boxes(det)
    boxes, scores, labels, tile_ids, truncation = det
    n = boxes.shape[0]
    if n == 0:
        return boxes, scores, labels
    groups = torch.zeros_like(labels) if class_agnostic else labels
    win = windows.to(boxes)
    canvas = torch.cat([win[:, :2].amin(dim=0), win[:, 2:].amax(dim=0)])
    inner = torch.cat([win[:, :2] > canvas[:2], win[:, 2:] < canvas[2:]], dim=1)  # [T, 4]
    margin = torch.where(inner, edge_tolerance, 0.0).to(boxes)
    lo = win[:, :2] + margin[:, :2]
    hi = win[:, 2:] - margin[:, 2:]
    t_ids = torch.arange(win.shape[0], device=boxes.device)

    rows = truncation.any(dim=1).nonzero().squeeze(1)
    dropped = torch.zeros(n, dtype=torch.bool, device=boxes.device)
    for start, stop in _chunks(rows.shape[0], win.shape[0]):
        r = rows[start:stop]
        b = boxes[r]
        clear = (b[:, None, :2] >= lo[None]).all(dim=2) & (b[:, None, 2:] <= hi[None]).all(dim=2)
        other = tile_ids[r][:, None] != t_ids[None, :]
        dropped[r] = (clear & other).any(dim=1)

    kept_idx = (~dropped).nonzero().squeeze(1)
    k = torchvision.ops.batched_nms(
        boxes[kept_idx], scores[kept_idx], groups[kept_idx], iou_threshold
    )
    kept = kept_idx[k]
    d = dropped.nonzero().squeeze(1)
    if d.numel() and kept.numel():
        covered = torch.zeros(d.shape[0], dtype=torch.bool, device=boxes.device)
        area_d = _area(boxes[d])
        c = boxes[kept]
        for start, stop in _chunks(d.shape[0], kept.shape[0]):
            b = boxes[d[start:stop]]
            lt = torch.maximum(b[:, None, :2], c[None, :, :2])
            rb = torch.minimum(b[:, None, 2:], c[None, :, 2:])
            wh = (rb - lt).clamp(min=0)
            frac = wh[..., 0] * wh[..., 1] / area_d[start:stop, None]
            m = frac >= 0.5
            if not class_agnostic:
                m &= groups[d[start:stop]][:, None] == groups[kept][None, :]
            covered[start:stop] = m.any(dim=1)
        restored = d[~covered]
        kept = torch.cat([kept, restored])
    k = torchvision.ops.batched_nms(boxes[kept], scores[kept], groups[kept], iou_threshold)
    kept = kept[k]
    return boxes[kept], scores[kept], labels[kept]
