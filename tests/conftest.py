from __future__ import annotations

import pytest
import torch

from easi import calculate_slice_grid, concat_detections, to_canvas, windows_to_tensor

DEVICES = ["cpu"]
if torch.backends.mps.is_available():
    DEVICES.append("mps")
if torch.cuda.is_available():
    DEVICES.append("cuda")


@pytest.fixture(params=DEVICES)
def device(request) -> torch.device:
    return torch.device(request.param)


def oracle_detections(
    objects: list[tuple[float, float, float, float, int]],
    canvas: tuple[int, int],
    slice_size: int = 512,
    overlap: float = 0.2,
    device: torch.device | str = "cpu",
    score: float = 0.9,
):
    """Simulate a perfect detector: each tile reports the visible part of every object.

    Returns ``(detections, windows)`` exactly as the real pipeline would produce them.
    """
    width, height = canvas
    windows = windows_to_tensor(
        calculate_slice_grid(width, height, slice_size, slice_size, overlap, overlap),
        device=device,
    )
    predictions = []
    for wx1, wy1, wx2, wy2 in windows.tolist():
        boxes, labels = [], []
        for x1, y1, x2, y2, label in objects:
            vx1, vy1 = max(x1, wx1), max(y1, wy1)
            vx2, vy2 = min(x2, wx2), min(y2, wy2)
            if vx2 > vx1 and vy2 > vy1:
                boxes.append([vx1 - wx1, vy1 - wy1, vx2 - wx1, vy2 - wy1])
                labels.append(label)
        predictions.append(
            (
                torch.tensor(boxes, dtype=torch.float32, device=device).reshape(-1, 4),
                torch.full((len(boxes),), score, device=device),
                torch.tensor(labels, dtype=torch.int64, device=device),
            )
        )
    detections = concat_detections([to_canvas(predictions, windows, canvas)])
    return detections, windows


def bright_region_detector(batch: torch.Tensor):
    """Toy detector: one box (label 0, score 1) around all bright pixels in each patch."""
    out = []
    for patch in batch:
        ys, xs = torch.nonzero(patch[0] > 0.5, as_tuple=True)
        if xs.numel():
            box = torch.stack([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]).float()[None]
        else:
            box = torch.empty((0, 4), device=patch.device)
        n = box.shape[0]
        scores = torch.ones(n, device=patch.device)
        out.append((box, scores, torch.zeros(n, dtype=torch.long, device=patch.device)))
    return out
