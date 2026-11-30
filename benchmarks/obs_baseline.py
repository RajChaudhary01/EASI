"""Overlapping Box Suppression (OBS) as a merge baseline for the fusion ablation.

OBS is the cross-window merge of SegTrackDetect (A. Kos, "Overlapping Box Suppression and
Merging Algorithms for Window-Based Object Detection", Foundations of Computing and Decision
Sciences 50(3), 2025; code https://github.com/deepdrivepl/SegTrackDetect ``detector/obs.py``,
MIT licence, Copyright (c) the SegTrackDetect authors). It is the closest published box-level
method to EASI's seam rule: each box is clipped to every *other* window, and a
detection of that window whose IoU with the clipped part exceeds ``th`` is deleted, the
pairs ranked by the mean of normalised IoU, (1 - confidence) and (1 - area).

This is a port of ``overlapping_box_suppression`` with the same arithmetic and order, with
three differences that do not change its result on non-degenerate input:

* the [M, U, M] IoU tensor is built one window at a time and, within a window, only for the
  boxes clipped to it, in row blocks of ``CHUNK_ELEMENTS`` (same values, bounded memory);
* ``normalize`` divides by zero when all values are equal (e.g. one candidate pair); the
  original then sorts NaNs, here they become 0 so the ranking falls back to the order of
  the remaining terms;
* boxes come from EASI's detection caches (canvas pixels, ``tile_ids`` into ``windows``)
  instead of SegTrackDetect's window tensors. Like the original, OBS ignores classes;
  ``class_aware=True`` (not in the original) only compares boxes of the same class.

SegTrackDetect runs it after the detector's own per-window NMS (its command line default
``--obs_iou_th 0.7``; the function default is 0.6). The caches hold the detector's
per-tile output after its own NMS, so OBS runs on them directly.

SegTrackDetect's licence, which covers the parts of this file ported from ``detector/obs.py``:

    MIT License

    Copyright (c) 2024 DeepDrivePL

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.
"""

from __future__ import annotations

import torch

# Elements of one [boxes a, boxes b] IoU block (about 128 MB of float32 per [a, b] tensor):
# images with tens of thousands of boxes would otherwise need several GB per window.
CHUNK_ELEMENTS = 1 << 25


def _box_iou(box1: torch.Tensor, box2: torch.Tensor) -> torch.Tensor:
    area1 = (box1[:, 2] - box1[:, 0]) * (box1[:, 3] - box1[:, 1])
    area2 = (box2[:, 2] - box2[:, 0]) * (box2[:, 3] - box2[:, 1])
    inter = (torch.min(box1[:, None, 2:], box2[:, 2:])
             - torch.max(box1[:, None, :2], box2[:, :2])).clamp(0).prod(2)  # fmt: skip
    return inter / (area1[:, None] + area2 - inter)


def _normalize(x: torch.Tensor) -> torch.Tensor:
    x = x - x.min(0, keepdim=True)[0]
    return torch.nan_to_num(x / x.max(0, keepdim=True)[0], nan=0.0)


def overlapping_box_suppression(
    windows: torch.Tensor,
    bboxes: torch.Tensor,
    th: float = 0.6,
    labels: torch.Tensor | None = None,
) -> torch.Tensor:
    """Keep mask ``[M]`` of OBS. ``windows`` ``[M, 4]`` is each box's own window (xyxy),
    ``bboxes`` ``[M, 5]`` is (x1, y1, x2, y2, confidence); ``labels`` makes it class-aware."""
    m = bboxes.shape[0]
    keep = torch.ones(m, dtype=torch.bool)
    if m == 0:
        return keep
    bboxes = bboxes.float()
    windows = windows.float()
    unique_windows = torch.unique(windows, dim=0)
    rows = []  # (box a, window u, box b, iou) with iou > th, in the original's nonzero order
    chunk = max(1, CHUNK_ELEMENTS // m)  # rows of the [a, b] IoU block held at once
    for u, win in enumerate(unique_windows):
        mins = torch.max(bboxes[:, :2], win[:2])
        maxs = torch.min(bboxes[:, 2:4], win[2:4])
        inter = torch.cat((mins, maxs), dim=1)  # box a clipped to window u
        empty = (inter[:, 2] - inter[:, 0] < 0) | (inter[:, 3] - inter[:, 1] < 0)
        own = (windows == win).all(dim=1)  # boxes from window u are not clipped to it
        # The original zeroes these rows: a zero box has IoU 0 (or NaN) with every b, never
        # > th, so only the other rows are computed, ``chunk`` at a time (same values).
        cand = (~(empty | own)).nonzero().flatten()
        for s in range(0, cand.numel(), chunk):
            ia = cand[s : s + chunk]
            ious = _box_iou(inter[ia], bboxes[:, :4])  # [a in ia, b]
            ious[torch.arange(ia.numel()), ia] = 0  # the original's diagonal
            if labels is not None:
                ious[labels[ia][:, None] != labels[None, :]] = 0
            r, b = torch.nonzero(ious > th, as_tuple=True)
            if r.numel():
                a = ia[r]
                rows.append(torch.stack((a.double(), torch.full_like(a, u, dtype=torch.float64),
                                         b.double(), ious[r, b].double()), dim=1))  # fmt: skip
    if not rows:
        return keep
    # The original's nonzero over [a, u, b] orders rows by a, then u, then b.
    rows = torch.cat(rows)
    rows = rows[torch.argsort(rows[:, 0] * (len(unique_windows) * m) + rows[:, 1] * m + rows[:, 2],
                              stable=True)]  # fmt: skip
    det = rows[:, 2].long()
    confs = 1 - _normalize(bboxes[det, 4])
    areas = 1 - _normalize((bboxes[det, 2] - bboxes[det, 0]) * (bboxes[det, 3] - bboxes[det, 1]))
    mean_vals = torch.stack([_normalize(rows[:, 3]), confs, areas]).mean(0)
    order = mean_vals.sort(descending=True)[1]
    deleted: set[int] = set()
    for a, b in zip(rows[order, 0].long().tolist(), det[order].tolist(), strict=True):
        if b in deleted or a in deleted:
            continue
        deleted.add(b)
        keep[b] = False
    return keep


def obs_fuse(det, windows: torch.Tensor, th: float = 0.7, class_aware: bool = False):
    """EASI cache record (:class:`easi.slicing.CanvasDetections`) → fused (boxes, scores,
    labels) by OBS alone, as SegTrackDetect merges windows."""
    boxes, scores, labels = det.boxes.float().cpu(), det.scores.float().cpu(), det.labels.cpu()
    own = windows.float().cpu()[det.tile_ids.cpu()]
    keep = overlapping_box_suppression(
        own, torch.cat((boxes, scores[:, None]), dim=1), th, labels if class_aware else None
    )
    return boxes[keep], scores[keep], labels[keep]
