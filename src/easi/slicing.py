"""In-memory tensor slicing and mapping of per-slice predictions back to the canvas."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import NamedTuple

import torch
import torch.nn.functional as F

from easi.grid import SliceWindow, windows_to_tensor

# Column order of the ``truncation`` flags.
LEFT, TOP, RIGHT, BOTTOM = 0, 1, 2, 3

SlicePrediction = tuple[torch.Tensor, torch.Tensor, torch.Tensor]
"""Per-slice detector output: ``(boxes [K, 4] xyxy in slice pixels, scores [K], labels [K])``."""

FlatPrediction = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
"""A batch's detector output in one piece: ``(boxes [M, 4] xyxy in tile pixels, scores [M],
labels [M], tile [M])``, ``tile`` being each box's index in the batch, boxes grouped by tile in
tile order (see ``UltralyticsAdapter.detect_flat``)."""


class SliceBatch(NamedTuple):
    images: torch.Tensor
    """``[B, C, slice_h, slice_w]`` patches; edge patches are zero-padded bottom/right."""
    windows: torch.Tensor
    """``[B, 4]`` int64 canvas windows ``(x1, y1, x2, y2)`` of the patches."""
    start: int
    """Index of the first patch in the full window list (its tile id)."""


class CanvasDetections(NamedTuple):
    boxes: torch.Tensor
    """``[M, 4]`` float32 xyxy in canvas pixels."""
    scores: torch.Tensor
    """``[M]`` float32."""
    labels: torch.Tensor
    """``[M]`` int64."""
    tile_ids: torch.Tensor
    """``[M]`` int64 index of the window each box came from."""
    truncation: torch.Tensor
    """``[M, 4]`` bool: box touches that (left, top, right, bottom) edge of its tile and the
    edge is interior to the canvas, i.e. the object may continue in a neighbouring tile."""


def yield_slice_batches(
    image: torch.Tensor,
    windows: Sequence[SliceWindow] | torch.Tensor,
    slice_size: tuple[int, int],
    batch_size: int = 8,
    dtype: torch.dtype | None = None,
    channels_last: bool = False,
) -> Iterator[SliceBatch]:
    """Crop ``image`` into mini-batches of patches without leaving its device.

    Only ``batch_size`` patches exist at a time, so peak memory stays bounded on 8K canvases.

    Args:
        image: ``[C, H, W]`` or ``[1, C, H, W]`` tensor on any device.
        windows: Windows from :func:`~easi.grid.calculate_slice_grid`.
        slice_size: ``(width, height)`` every patch is padded to.
        batch_size: Patches per yielded batch.
        dtype: Cast patches to this dtype; ``None`` keeps the image dtype.
        channels_last: Return batches in ``torch.channels_last`` memory format.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    image = _as_chw(image)
    win_t = windows if isinstance(windows, torch.Tensor) else windows_to_tensor(list(windows))
    # Python ints for slicing; the windows are small host-side metadata.
    win_list = win_t.cpu().tolist()

    for start in range(0, len(win_list), batch_size):
        chunk = win_list[start : start + batch_size]
        batch = torch.stack([_crop_padded(image, window, slice_size) for window in chunk])
        if dtype is not None:
            batch = batch.to(dtype)
        if channels_last:
            batch = batch.contiguous(memory_format=torch.channels_last)
        yield SliceBatch(batch, win_t[start : start + batch_size], start)


def _as_chw(image: torch.Tensor) -> torch.Tensor:
    """``image`` as ``[C, H, W]``; accepts ``[1, C, H, W]``."""
    if image.ndim == 4:
        if image.shape[0] != 1:
            raise ValueError(f"expected a single image, got batch dimension {image.shape[0]}")
        image = image[0]
    if image.ndim != 3:
        raise ValueError(f"expected [C, H, W] or [1, C, H, W], got shape {tuple(image.shape)}")
    return image


def _crop_padded(
    image: torch.Tensor, window: Sequence[int], slice_size: tuple[int, int]
) -> torch.Tensor:
    """Crop ``window`` (x1, y1, x2, y2) and zero-pad it bottom/right to ``slice_size``."""
    x1, y1, x2, y2 = window
    slice_w, slice_h = slice_size
    patch = image[:, y1:y2, x1:x2]
    pad_w, pad_h = slice_w - (x2 - x1), slice_h - (y2 - y1)
    if pad_w or pad_h:
        patch = F.pad(patch, (0, pad_w, 0, pad_h), value=0)
    return patch


def to_canvas(
    predictions: Sequence[SlicePrediction],
    windows: torch.Tensor,
    canvas_size: tuple[int, int],
    first_tile_id: int = 0,
    edge_tolerance: float = 2.0,
) -> CanvasDetections:
    """Shift per-slice predictions to canvas coordinates and flag truncated boxes.

    Boxes are clipped to their window, then shifted by the window origin. Boxes predicted
    entirely inside the zero padding become zero-area; :func:`~easi.postprocess.fuse`
    drops them, so this function adds no host sync.

    Args:
        predictions: One ``(boxes, scores, labels)`` tuple per window, in window order.
        windows: ``[B, 4]`` windows matching ``predictions``.
        canvas_size: ``(width, height)`` of the full image.
        first_tile_id: Tile id of ``predictions[0]``, for batches after the first.
        edge_tolerance: Pixels within which a box counts as touching a tile edge.
    """
    if len(predictions) != windows.shape[0]:
        raise ValueError(f"got {len(predictions)} predictions for {windows.shape[0]} windows")
    if not predictions:
        raise ValueError("predictions must not be empty")

    return flat_to_canvas(
        flatten_predictions(predictions), windows, canvas_size, first_tile_id, edge_tolerance
    )


def flat_to_canvas(
    prediction: FlatPrediction,
    windows: torch.Tensor,
    canvas_size: tuple[int, int],
    first_tile_id: int = 0,
    edge_tolerance: float = 2.0,
) -> CanvasDetections:
    """:func:`to_canvas` for a whole batch's detections in flat form: the same result, without
    splitting them per tile and joining them again (no host sync).

    Args:
        prediction: ``(boxes [M, 4], scores [M], labels [M], tile [M])`` with ``tile`` the
            index of each box's window within ``windows``, boxes in that tile's pixels.
        windows: ``[B, 4]`` windows of the batch.
        canvas_size: ``(width, height)`` of the full image.
        first_tile_id: Tile id of ``windows[0]``, for batches after the first.
        edge_tolerance: Pixels within which a box counts as touching a tile edge.
    """
    boxes, scores, labels, local_ids = prediction
    boxes = boxes.reshape(-1, 4).float()
    scores = scores.reshape(-1).float()
    labels = labels.reshape(-1).long()
    local_ids = local_ids.reshape(-1).long()
    win = windows.to(device=boxes.device, dtype=torch.float32)[local_ids]  # [M, 4]
    win_w = win[:, 2] - win[:, 0]
    win_h = win[:, 3] - win[:, 1]

    x1 = torch.minimum(boxes[:, 0].clamp(min=0), win_w)
    y1 = torch.minimum(boxes[:, 1].clamp(min=0), win_h)
    x2 = torch.minimum(boxes[:, 2].clamp(min=0), win_w)
    y2 = torch.minimum(boxes[:, 3].clamp(min=0), win_h)

    local = torch.stack([x1, y1, x2, y2], dim=1)
    truncation = truncation_flags(local, win, canvas_size, edge_tolerance)
    origin = torch.stack([win[:, 0], win[:, 1], win[:, 0], win[:, 1]], dim=1)
    return CanvasDetections(local + origin, scores, labels, local_ids + first_tile_id, truncation)


def truncation_flags(
    local_boxes: torch.Tensor,
    windows: torch.Tensor,
    canvas_size: tuple[int, int],
    edge_tolerance: float = 2.0,
) -> torch.Tensor:
    """``[M, 4]`` truncation flags for boxes in their own window's pixels.

    A side is flagged when the box comes within ``edge_tolerance`` of that window edge and
    the edge is interior to the canvas.

    Args:
        local_boxes: ``[M, 4]`` xyxy relative to each box's window, clipped to it.
        windows: ``[M, 4]`` float canvas window of each box.
        canvas_size: ``(width, height)`` of the full image.
        edge_tolerance: Pixels within which a box counts as touching a tile edge.
    """
    canvas_w, canvas_h = canvas_size
    win_w = windows[:, 2] - windows[:, 0]
    win_h = windows[:, 3] - windows[:, 1]
    return torch.stack(
        [
            (local_boxes[:, 0] <= edge_tolerance) & (windows[:, 0] > 0),
            (local_boxes[:, 1] <= edge_tolerance) & (windows[:, 1] > 0),
            (local_boxes[:, 2] >= win_w - edge_tolerance) & (windows[:, 2] < canvas_w),
            (local_boxes[:, 3] >= win_h - edge_tolerance) & (windows[:, 3] < canvas_h),
        ],
        dim=1,
    )


def flatten_predictions(
    predictions: Sequence[SlicePrediction], device: torch.device | None = None
) -> FlatPrediction:
    """Per-tile ``(boxes, scores, labels)`` tuples as one :data:`FlatPrediction`."""
    if not predictions:
        empty = torch.empty(0, device=device)
        return empty.reshape(0, 4), empty, empty.long(), empty.long()
    device = predictions[0][0].device
    counts = [p[0].shape[0] for p in predictions]
    total = sum(counts)
    if total == 0:  # repeat_interleave fails on an empty result on MPS
        tile = torch.empty(0, dtype=torch.int64, device=device)
    else:
        tile = torch.repeat_interleave(
            torch.arange(len(counts), device=device),
            torch.tensor(counts, device=device),
            output_size=total,
        )
    return (torch.cat([p[0].reshape(-1, 4) for p in predictions]),
            torch.cat([p[1].reshape(-1) for p in predictions]),
            torch.cat([p[2].reshape(-1) for p in predictions]), tile)  # fmt: skip


def concat_detections(parts: Sequence[CanvasDetections]) -> CanvasDetections:
    """Concatenate detections from several batches."""
    if not parts:
        raise ValueError("parts must not be empty")
    return CanvasDetections(*(torch.cat(field) for field in zip(*parts, strict=True)))
