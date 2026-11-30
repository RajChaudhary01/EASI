"""Adapter for ``torchvision.models.detection`` models (Faster R-CNN, RetinaNet, FCOS, SSD)."""

from __future__ import annotations

import re

import torch

from easi.adapters.base import half_precision
from easi.slicing import SlicePrediction

# (major, minor) of the installed PyTorch, e.g. "2.5.0a0+git" -> (2, 5)
_TORCH_VERSION = tuple(int(x) for x in re.findall(r"\d+", str(torch.__version__))[:2])
CPU_HALF_ERROR = (
    "FP16 on the CPU needs torch 2.3 or newer (no FP16 upsampling kernel in torch <2.3); "
    "use half=False"
)


class TorchvisionAdapter:
    """Wrap a torchvision detection model.

    These models normalize and resize internally and return boxes in input pixels, so
    tiles are passed through unchanged.

    Args:
        model: e.g. ``torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights=...)``.
        score_threshold: Drop detections below this score.
        device: Move the model here; defaults to wherever it already is.
        names: Optional class id → name map, e.g. from ``weights.meta["categories"]``.
        half: Run the model under FP16 autocast (CUDA; MPS with PyTorch 2.5+): PyTorch's mixed
            precision, which keeps precision-sensitive ops (box decoding, softmax) in float32.
            Boxes and scores are returned as float32. On the CPU it needs PyTorch 2.3+: with
            an older PyTorch, ``half=True`` on the CPU raises a ``ValueError`` here.

    Raises:
        ValueError: ``half=True`` for a model on the CPU with PyTorch older than 2.3.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        score_threshold: float = 0.3,
        device: torch.device | str | None = None,
        names: dict[int, str] | None = None,
        half: bool = False,
    ) -> None:
        self.model = model.eval()
        if device is not None:
            self.model.to(device)
        param = next(self.model.parameters(), None)
        where = torch.device(device) if device is not None else getattr(param, "device", None)
        if half and (where is None or where.type == "cpu") and _TORCH_VERSION < (2, 3):
            raise ValueError(CPU_HALF_ERROR)
        self.score_threshold = score_threshold
        self.names = dict(names) if names is not None else {}
        self.half = half

    @torch.inference_mode()
    def __call__(self, batch: torch.Tensor) -> list[SlicePrediction]:
        with half_precision(batch.device, self.half):
            outputs = self.model(list(batch.float()))
        results = []
        for out in outputs:
            keep = out["scores"] >= self.score_threshold
            results.append((out["boxes"][keep].float(), out["scores"][keep].float(),
                            out["labels"][keep]))  # fmt: skip
        return results
