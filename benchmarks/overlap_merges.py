"""Merge variants for the overlap study: where does the seam join matter?

``gate_only`` is EASI's merge with the seam join removed (the whole-view gate stays); it is
written from the published description of Ultralytics' tile merge, not from its code.
``ultralytics_merge`` calls the real ``ultralytics.utils.ops.merge_tiles`` (optional import,
ultralytics >= 8.4.204, AGPL: never imported by the library, never copied here) on cached tile
detections, so it is the reference comparator.
"""

from __future__ import annotations

import torch

from easi.postprocess import (
    SEAM_IOU_THRESHOLD,
    SEAM_MIN_RELATIVE_SCORE,
    _drop_empty_boxes,
    batched_nms,
    drop_covered_cut_boxes,
    drop_edge_pieces,
    tile_nms,
    wbf,
)
from easi.slicing import CanvasDetections


def gate_only(det, windows, mode, iou, edge_tolerance):
    """``"nms"``: whole-view gate then one NMS (what the Ultralytics description says).
    ``"nojoin"``: EASI's default (per-tile NMS, gate, WBF max, balanced edge clean-up) with
    ``seam_fuse`` skipped, so the only difference to the default is the join."""
    det = _drop_empty_boxes(det)
    if mode == "nms":
        det = drop_covered_cut_boxes(det, edge_tolerance)
        return batched_nms(det.boxes, det.scores, det.labels, iou)
    assert mode == "nojoin", mode
    det = tile_nms(det, windows, iou)
    det = drop_covered_cut_boxes(det, edge_tolerance)
    merged = wbf(det.boxes, det.scores, det.labels, iou, False, "max", SEAM_MIN_RELATIVE_SCORE)
    return drop_edge_pieces(*merged, windows, edge_tolerance, "balanced", False)


def ultralytics_merge(det: CanvasDetections, windows, iou, max_det=300):
    """Ultralytics' own merge of the cached per-tile detections (raises if not installed)."""
    from ultralytics.utils.ops import merge_tiles

    wins = [tuple(int(v) for v in w) for w in windows.tolist()]
    shape = (max(w[3] for w in wins), max(w[2] for w in wins))
    tile_ids = det.tile_ids.long()
    preds = []
    for k, w in enumerate(wins):
        m = tile_ids == k
        origin = torch.tensor([w[0], w[1], w[0], w[1]], dtype=torch.float32)
        preds.append({
            "bboxes": det.boxes[m].float() - origin,
            "conf": det.scores[m].float(),
            "cls": det.labels[m].float(),
        })  # fmt: skip
    out = merge_tiles(preds, wins, shape, iou, False, max_det)
    return out["bboxes"], out["conf"], out["cls"].long()


__all__ = ["gate_only", "ultralytics_merge", "SEAM_IOU_THRESHOLD"]
