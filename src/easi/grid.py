"""Sliding-window grid generation for sliced inference."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SliceWindow:
    """A tile on the canvas, in pixel coordinates with exclusive ``x2``/``y2``."""

    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    def as_tuple(self) -> tuple[int, int, int, int]:
        return (self.x1, self.y1, self.x2, self.y2)


def _axis_starts(length: int, size: int, step: int) -> list[int]:
    starts = list(range(0, max(length - size, 0) + 1, step))
    # Clamp a final window to the far edge so the whole axis is covered.
    if starts[-1] + size < length:
        starts.append(length - size)
    return starts


def calculate_slice_grid(
    image_width: int,
    image_height: int,
    slice_width: int = 512,
    slice_height: int = 512,
    overlap_width_ratio: float = 0.2,
    overlap_height_ratio: float = 0.2,
) -> list[SliceWindow]:
    """Build row-major overlapping slice windows covering the canvas."""
    if slice_width <= 0 or slice_height <= 0:
        raise ValueError("slice_width and slice_height must be positive")
    for name, ratio in (
        ("overlap_width_ratio", overlap_width_ratio),
        ("overlap_height_ratio", overlap_height_ratio),
    ):
        if not 0.0 <= ratio < 1.0:
            raise ValueError(f"{name} must be in [0, 1), got {ratio}")
    if image_width <= 0 or image_height <= 0:
        return []

    step_x = max(1, int(slice_width * (1.0 - overlap_width_ratio)))
    step_y = max(1, int(slice_height * (1.0 - overlap_height_ratio)))
    xs = _axis_starts(image_width, slice_width, step_x)
    ys = _axis_starts(image_height, slice_height, step_y)

    return [
        SliceWindow(
            x1, y1, min(image_width, x1 + slice_width), min(image_height, y1 + slice_height)
        )
        for y1 in ys
        for x1 in xs
    ]


def windows_to_tensor(
    windows: list[SliceWindow], device: torch.device | str | None = None
) -> torch.Tensor:
    """Stack windows into an ``[N, 4]`` int64 tensor of ``(x1, y1, x2, y2)``."""
    if not windows:
        return torch.empty((0, 4), dtype=torch.int64, device=device)
    return torch.tensor([w.as_tuple() for w in windows], dtype=torch.int64, device=device)
