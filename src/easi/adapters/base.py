"""The detector protocol every adapter implements."""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from typing import Protocol, runtime_checkable

import torch

from easi.slicing import SlicePrediction


def half_precision(device: torch.device, enabled: bool) -> AbstractContextManager:
    """Use FP16 autocast on ``device`` when enabled, otherwise do nothing."""
    if not enabled:
        return nullcontext()
    try:
        return torch.autocast(device.type, dtype=torch.float16)
    except RuntimeError as exc:  # e.g. MPS autocast before PyTorch 2.5
        raise ValueError(
            f"half=True: this PyTorch has no FP16 autocast on {device.type!r}"
        ) from exc


@runtime_checkable
class TorchDetector(Protocol):
    """Callable that runs detection on a batch of tiles."""

    def __call__(self, batch: torch.Tensor) -> list[SlicePrediction]:
        """Detect objects in each tile.

        Args:
            batch: ``[B, 3, H, W]`` RGB float tensor in ``[0, 1]``, on the image's device.

        Returns:
            ``B`` tuples ``(boxes [K, 4] xyxy in tile pixels, scores [K], labels [K])``,
            ideally on the same device as ``batch``.
        """
        ...
