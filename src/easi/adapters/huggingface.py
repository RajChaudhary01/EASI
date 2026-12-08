"""Adapter for Hugging Face Transformers object detectors (DETR, RT-DETR, Deformable DETR, …)."""

from __future__ import annotations

from typing import Any, Literal

import torch
import torch.nn.functional as F

from easi._optional import needs_extra
from easi.adapters.base import half_precision
from easi.slicing import SlicePrediction

# Model classes whose logits are per-class sigmoids with no background class.
_SIGMOID_PREFIXES = ("RTDetr", "RfDetr", "ConditionalDetr", "DeformableDetr", "Deta", "DFine")


def load_detector(model_id: str, revision: str | None = None) -> Any:
    """Load a Hugging Face detection model, dropping null config fields if validation fails."""
    with needs_extra("transformers", "transformers"):
        from transformers import AutoConfig, AutoModelForObjectDetection, PretrainedConfig

    try:
        return AutoModelForObjectDetection.from_pretrained(model_id, revision=revision)
    except Exception as first_error:  # e.g. huggingface_hub StrictDataclassFieldValidationError
        config_dict, _ = PretrainedConfig.get_config_dict(model_id, revision=revision)
        nulls = [k for k, v in config_dict.items() if v is None]
        if not nulls:
            raise
        config = AutoConfig.for_model(**{k: v for k, v in config_dict.items() if v is not None})
        try:
            return AutoModelForObjectDetection.from_pretrained(
                model_id, revision=revision, config=config
            )
        except Exception:
            raise first_error from None


def is_sigmoid_model(model: Any) -> bool:
    """True for models whose logits are per-class sigmoids (RT-DETR family)."""
    return type(model).__name__.startswith(_SIGMOID_PREFIXES)


def decode_max(
    outputs: Any, sizes: list[tuple[int, int]], conf: float, sigmoid: bool
) -> list[SlicePrediction]:
    """Keep each query's top class above ``conf`` and scale boxes to ``(h, w)`` pixels."""
    logits = outputs.logits.float()  # [B, Q, C(+1)]; float32 even under FP16 autocast
    boxes = outputs.pred_boxes.float()  # [B, Q, 4] cxcywh
    if sigmoid:
        scores, labels = logits.sigmoid().max(dim=-1)
    else:
        scores, labels = logits.softmax(dim=-1)[..., :-1].max(dim=-1)
    cx, cy, bw, bh = boxes.unbind(-1)
    xyxy = torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], dim=-1)
    out = []
    for i, (h, w) in enumerate(sizes):
        keep = scores[i] >= conf
        scale = torch.tensor([w, h, w, h], device=xyxy.device, dtype=xyxy.dtype)
        out.append((xyxy[i][keep] * scale, scores[i][keep], labels[i][keep].long()))
    return out


class HuggingFaceAdapter:
    """Run a ``transformers`` object-detection model on tile batches, on the device.

    The image processor's resize and normalization are reproduced with tensor ops, so tiles
    never go through PIL or NumPy. Boxes come back in tile pixels.

    Args:
        model: A model id (``"PekingU/rtdetr_r50vd"``) or an ``AutoModelForObjectDetection``.
        processor: The matching image processor; loaded from ``model`` when it is an id.
        conf: Score threshold.
        decode: ``"processor"`` uses the processor's ``post_process_object_detection``
            (the model authors' decoding). ``"max"`` keeps each query's best class: a
            sigmoid for RT-DETR and RF-DETR-style models, a softmax without the no-object class for
            DETR-style models. That is how ``obss/sahi``'s ``HuggingfaceDetectionModel``
            decodes, which keeps head-to-head comparisons about slicing alone.
        revision: Model revision when loading by id (e.g. ``"no_timm"`` for
            ``facebook/detr-resnet-50`` without the ``timm`` dependency).
        half: Run the model under FP16 autocast (CUDA; MPS with PyTorch 2.5+); decoding
            stays float32.
    """

    def __init__(
        self,
        model: Any,
        processor: Any = None,
        conf: float = 0.3,
        decode: Literal["processor", "max"] = "processor",
        revision: str | None = None,
        half: bool = False,
    ) -> None:
        if isinstance(model, str):
            with needs_extra("transformers", "transformers"):
                from transformers import AutoImageProcessor

            processor = processor or AutoImageProcessor.from_pretrained(model, revision=revision)
            model = load_detector(model, revision)
        if processor is None:
            raise ValueError("processor is required when model is not a model id")
        if decode not in ("processor", "max"):
            raise ValueError(f"decode must be 'processor' or 'max', got {decode!r}")
        self.model = model.eval()
        self.processor = processor
        self.conf = conf
        self.decode = decode
        self.sigmoid = is_sigmoid_model(model)
        self.half = half

    @property
    def names(self) -> dict[int, str]:
        """Class id → name, from the model config."""
        return {int(k): v for k, v in self.model.config.id2label.items()}

    def preprocess(self, batch: torch.Tensor) -> torch.Tensor:
        """``[B, 3, h, w]`` in ``[0, 1]`` → the processor's ``pixel_values`` (no padding needed:
        every tile in a batch has the same size)."""
        p = self.processor
        h, w = batch.shape[-2:]
        if getattr(p, "do_resize", False):
            new_h, new_w = _resized_size(dict(p.size), h, w)
            if (new_h, new_w) != (h, w):
                batch = F.interpolate(
                    batch, size=(new_h, new_w), mode="bilinear", align_corners=False,
                    antialias=batch.device.type != "mps",
                )  # fmt: skip
        if getattr(p, "do_normalize", False):
            mean = torch.tensor(p.image_mean, device=batch.device, dtype=batch.dtype)
            std = torch.tensor(p.image_std, device=batch.device, dtype=batch.dtype)
            batch = (batch - mean[:, None, None]) / std[:, None, None]
        return batch

    @torch.inference_mode()
    def __call__(self, batch: torch.Tensor) -> list[SlicePrediction]:
        b, _, h, w = batch.shape
        param = next(self.model.parameters())
        pixels = self.preprocess(batch.to(param.dtype))
        with half_precision(batch.device, self.half):
            outputs = self.model(pixel_values=pixels)

        if self.decode == "processor":
            outputs.logits, outputs.pred_boxes = outputs.logits.float(), outputs.pred_boxes.float()
            results = self.processor.post_process_object_detection(
                outputs, threshold=self.conf, target_sizes=[(h, w)] * b
            )
            return [(r["boxes"], r["scores"], r["labels"].long()) for r in results]

        return decode_max(outputs, [(h, w)] * b, self.conf, self.sigmoid)


def _resized_size(size: dict[str, int], h: int, w: int) -> tuple[int, int]:
    """``(height, width)`` an image processor's ``size`` setting resizes an ``h x w`` tile to:
    a fixed ``height``/``width``, or a ``shortest_edge`` scale capped by ``longest_edge``."""
    if "height" in size and "width" in size:
        return size["height"], size["width"]
    shortest, longest = size.get("shortest_edge"), size.get("longest_edge")
    scale = shortest / min(h, w) if shortest else 1.0
    if longest:
        scale = min(scale, longest / max(h, w))
    return round(h * scale), round(w * scale)
