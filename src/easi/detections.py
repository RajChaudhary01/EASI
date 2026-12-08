"""Final per-image detection result."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch

from easi._optional import needs_extra


@dataclass(frozen=True)
class Detections:
    """Fused detections for one image. Tensors stay on the device they were computed on."""

    boxes: torch.Tensor
    """``[N, 4]`` float32 xyxy in image pixels."""
    scores: torch.Tensor
    """``[N]`` float32."""
    labels: torch.Tensor
    """``[N]`` int64 class ids as returned by the detector."""
    image_size: tuple[int, int]
    """``(width, height)`` of the source image."""
    names: Mapping[int, str] | None = None
    """Optional class id → name map (filled by :func:`easi.predict`)."""

    def __len__(self) -> int:
        return self.boxes.shape[0]

    def __getitem__(self, index: Any) -> Detections:
        """Select detections with an index, slice or boolean mask, e.g. ``d[d.scores > 0.5]``."""
        if isinstance(index, int):
            # Keep the dimension; ``or None`` makes index -1 select the last box.
            index = slice(index, index + 1 or None)
        return Detections(
            self.boxes[index], self.scores[index], self.labels[index], self.image_size, self.names
        )

    @property
    def device(self) -> torch.device:
        return self.boxes.device

    def to(self, device: torch.device | str) -> Detections:
        return Detections(
            self.boxes.to(device), self.scores.to(device), self.labels.to(device), self.image_size,
            self.names,
        )  # fmt: skip

    def cpu(self) -> Detections:
        return self.to("cpu")

    def to_coco(
        self, image_id: int = 0, category_ids: Mapping[int, int] | None = None
    ) -> list[dict[str, Any]]:
        """COCO-style results: ``{"image_id", "category_id", "bbox": [x, y, w, h], "score"}``.

        Args:
            image_id: Value for every entry's ``image_id``.
            category_ids: Optional map from detector label to COCO category id.
        """
        boxes = self.boxes.detach().cpu().tolist()
        scores = self.scores.detach().cpu().tolist()
        labels = self.labels.detach().cpu().tolist()
        return [
            {
                "image_id": image_id,
                "category_id": category_ids[label] if category_ids is not None else label,
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "score": score,
            }
            for (x1, y1, x2, y2), score, label in zip(boxes, scores, labels, strict=True)
        ]

    def to_supervision(self, class_names: Mapping[int, str] | None = None) -> Any:
        """Convert to ``supervision.Detections`` (requires ``pip install "easi-cv[supervision]"``);
        ``class_names`` defaults to :attr:`names`."""
        with needs_extra("supervision", "supervision"):
            import supervision as sv

        class_names = class_names if class_names is not None else self.names
        class_id = self.labels.detach().cpu().numpy()
        data: dict[str, Any] = {}
        if class_names is not None:
            import numpy as np

            data["class_name"] = np.array([class_names[int(c)] for c in class_id])
        return sv.Detections(
            xyxy=self.boxes.detach().float().cpu().numpy(),
            confidence=self.scores.detach().float().cpu().numpy(),
            class_id=class_id,
            data=data,
        )
