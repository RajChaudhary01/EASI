"""Adapter for Ultralytics YOLO detection models (YOLOv8, YOLO11, RT-DETR via Ultralytics)."""

from __future__ import annotations

import copy
import os
import sys
import warnings
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal, cast

import torch
import torch.nn.functional as F
import torchvision

from easi._optional import needs_extra
from easi.slicing import FlatPrediction, SlicePrediction, flatten_predictions

# Compiled output is accepted when at most this share of values differs from eager by more
# than the tolerance (relative and absolute).
_COMPILE_TOL = 1e-2
_COMPILE_MAX_MISMATCH = 1e-3
_DEFAULT_STRIDE = 32

# Process-wide speed switches for direct inference.
COMPILE_MODE = "reduce-overhead"
CUDNN_BENCHMARK: bool | None = None  # None = on for CUDA FP16 only

# OMP_NUM_THREADS as the user set it. Unknown (None) when Ultralytics was imported before this
# module: its import writes "1" there itself when the variable is unset.
_USER_OMP_THREADS = None if "ultralytics" in sys.modules else os.environ.get("OMP_NUM_THREADS")
_cpu_threads_checked = False


def _undo_one_thread_default() -> None:
    """Restore multi-thread CPU execution if Ultralytics defaulted it to 1."""
    global _cpu_threads_checked
    if _cpu_threads_checked:
        return
    _cpu_threads_checked = True
    if _USER_OMP_THREADS or os.environ.get("OMP_NUM_THREADS") != "1":
        return  # the user's own setting, or nothing set it to 1 through the environment
    if torch.get_num_threads() != 1 or "ultralytics" not in sys.modules:
        return
    from ultralytics.utils import NUM_THREADS

    torch.set_num_threads(NUM_THREADS)


@contextmanager
def _cudnn_autotune(enabled: bool):
    """``torch.backends.cudnn.benchmark = True`` for the block when ``enabled``."""
    if not enabled:
        yield
        return
    previous = torch.backends.cudnn.benchmark
    torch.backends.cudnn.benchmark = True
    try:
        yield
    finally:
        torch.backends.cudnn.benchmark = previous


class UltralyticsAdapter:
    """Feed tile batches to an Ultralytics model as tensors, skipping its NumPy path.

    Tiles are scaled on-device so the longer side equals ``imgsz``, zero-padded bottom/right to
    a stride multiple, and boxes are scaled back to tile pixels.

    Args:
        model: Weights path/name (``"yolo11n.pt"``), exported model (``.engine``, ``.onnx``),
            or an ``ultralytics.YOLO`` object (modified in place on device/precision moves).
        conf: Confidence threshold.
        iou: Per-tile NMS IoU threshold.
        max_det: Maximum detections per tile.
        classes: Keep only these class ids.
        multi_label: Keep all classes above ``conf`` per box (YOLO NMS heads with
            ``direct=True`` only).
        half: ``"auto"`` uses FP16 on CUDA for ``.pt`` models and FP32 elsewhere; ``True``
            forces FP16 on CUDA; ``False`` forces FP32.
        imgsz: Longer-side network input size, or ``None`` to run tiles at their own size.
        direct: Run the network and decoding directly instead of ``model.predict()``.
        channels_last: Use ``torch.channels_last`` memory format (``"auto"`` enables on CUDA
            FP16 for NVIDIA GPUs).
        compile: ``"auto"`` compiles the direct network with ``torch.compile`` on CUDA and
            falls back to eager on failure or output mismatch.
    """

    def __init__(
        self,
        model: Any,
        conf: float = 0.25,
        iou: float = 0.7,
        max_det: int = 300,
        classes: list[int] | None = None,
        multi_label: bool = False,
        half: bool | Literal["auto"] = "auto",
        imgsz: int | None = 640,
        direct: bool = True,
        channels_last: bool | Literal["auto"] = "auto",
        compile: bool | Literal["auto"] = "auto",
    ) -> None:
        if isinstance(model, str):
            with needs_extra("ultralytics", "ultralytics"):
                from ultralytics import RTDETR, YOLO

            # the same choice as easi.predict: RT-DETR weights are loaded as RTDETR
            model = (RTDETR if "rtdetr" in model.lower() else YOLO)(model)
        self.model = model
        self.conf = conf
        self.iou = iou
        self.max_det = max_det
        self.classes = classes
        self.multi_label = multi_label
        if half not in (True, False, "auto"):
            raise ValueError(f"half must be True, False or 'auto', got {half!r}")
        self.half = half
        self.imgsz = imgsz
        self.direct = direct
        if channels_last not in (True, False, "auto"):
            raise ValueError(f"channels_last must be True, False or 'auto', got {channels_last!r}")
        self.channels_last = channels_last
        self._autotune_allowed = True  # off for the varying shapes of at_input_size copies
        self.compile = compile
        self._net: torch.nn.Module | None = None
        self._compiled: Any = None  # compiled callable, or False once compiling has failed
        self._static_batch = 0
        self._verified = False  # first compiled output checked against eager
        # An exported model (TensorRT .engine, ONNX, ...) keeps its file path in .model
        self._exported = isinstance(getattr(model, "model", None), (str, Path))
        self._backend: Any = None
        self._backend_device: torch.device | None = None
        if self._exported and type(model).__name__ == "RTDETR":
            raise NotImplementedError("exported RT-DETR models are not supported yet; use the .pt")
        if multi_label:
            if not direct:
                raise ValueError("multi_label needs direct=True (predict() keeps one label)")
            if type(model).__name__ == "RTDETR" or getattr(
                getattr(model, "model", None), "end2end", False
            ):
                raise ValueError(
                    "multi_label applies to YOLO heads with NMS, not RT-DETR or NMS-free heads"
                )
        stride = getattr(getattr(model, "model", None), "stride", None)
        self.stride = int(stride.max()) if isinstance(stride, torch.Tensor) else _DEFAULT_STRIDE

    def at_input_size(self, size: int) -> UltralyticsAdapter:
        """This adapter at network input ``size`` (longer side), for EASI's
        ``full_frame_size`` pass. It shares the model and every setting except ``imgsz`` and
        runs eagerly: one image per call, whose shape changes with the frame's, so a compiled
        graph would recompile per shape (and pad the image to the tiles' batch); eager costs
        the same there (RTX 3090). Exported models run only at the size they were built
        for and raise."""
        if self._exported:
            raise ValueError(
                "an exported model (TensorRT, ONNX, ...) runs only at the input size it was "
                "built for; use the .pt weights for EASI(full_frame_size=...)"
            )
        other = copy.copy(self)
        other.imgsz = size
        other.compile = False
        # One image per call, its shape changing with the frame's: cuDNN would re-tune every
        # new shape, and this pass was never measured with it
        other._autotune_allowed = False
        other._compiled = None
        other._static_batch = 0
        other._verified = False
        return other

    @property
    def names(self) -> dict[int, str]:
        """Class id → name, from the model."""
        return dict(self.model.names)

    @torch.inference_mode()
    def __call__(self, batch: torch.Tensor) -> list[SlicePrediction]:
        batch, scale = self._fit_to_network(batch)
        predictions = self._direct(batch) if self.direct else self._predict(batch)
        return [(b / scale, s, c) for b, s, c in predictions]

    @torch.inference_mode()
    def detect_flat(self, batch: torch.Tensor) -> FlatPrediction:
        """The boxes of ``__call__`` in one piece, ``(boxes, scores, labels, tile)``, with
        ``tile`` each box's index in ``batch`` (same boxes, same order). EASI prefers this:
        YOLO's batched NMS already has every box's tile, so the per-tile split, its host sync
        and the join in :func:`~easi.slicing.to_canvas` are skipped (0.5 / 2.4 /
        9.7 ms less per 1080p / 4K / 8K frame, yolo11n on an RTX 3070). Other heads (RT-DETR,
        NMS-free, ``direct=False``) give their per-tile lists joined."""
        batch, scale = self._fit_to_network(batch)
        if self.direct:
            boxes, scores, labels, tile = self._direct(batch, flat=True)
        else:
            boxes, scores, labels, tile = flatten_predictions(self._predict(batch), batch.device)
        return boxes / scale, scores, labels, tile

    def _fit_to_network(self, batch: torch.Tensor) -> tuple[torch.Tensor, float]:
        """Resize tiles so the longer side is ``imgsz`` and pad bottom/right to the stride.
        Returns the network input and the scale factor applied."""
        h, w = batch.shape[-2:]
        scale = 1.0
        if self.imgsz is not None and max(h, w) != self.imgsz:
            scale = self.imgsz / max(h, w)
            h, w = round(h * scale), round(w * scale)
            batch = F.interpolate(batch, size=(h, w), mode="bilinear", align_corners=False)
            # Interpolation can overshoot 1.0 by a few ULPs; Ultralytics then assumes 0-255
            # input and divides the whole batch by 255.
            batch = batch.clamp_(0.0, 1.0)
        pad_h, pad_w = -h % self.stride, -w % self.stride
        if pad_h or pad_w:
            batch = F.pad(batch, (0, pad_w, 0, pad_h))
        return batch, scale

    def _predict(self, batch: torch.Tensor) -> list[SlicePrediction]:
        """Ultralytics' own ``model.predict()`` path (``direct=False``)."""
        # "half" is deprecated in ultralytics 8.4
        kwargs = {"half": True} if self._half_on(batch.device) else {}
        if getattr(getattr(self.model, "model", None), "end2end", False):
            # The predictor rebuilds the head in one-to-many mode unless told nms=False.
            kwargs["nms"] = False
        results = self.model.predict(
            batch,
            conf=self.conf,
            iou=self.iou,
            max_det=self.max_det,
            classes=self.classes,
            device=str(batch.device),
            verbose=False,
            **kwargs,
        )
        return [(r.boxes.xyxy, r.boxes.conf, r.boxes.cls.long()) for r in results]

    def _network(self, device: torch.device) -> torch.nn.Module:
        """The fused ``nn.Module`` on ``device`` in eval mode (FP16 if ``half``), built once."""
        net = self._net
        if net is None or next(net.parameters()).device != device:
            net = self.model.model.to(device).eval()
            if hasattr(net, "is_fused") and not net.is_fused():
                net = net.fuse()  # Ultralytics' predictor fuses conv+bn the same way
            # Both ways: the module is shared, so an earlier FP16 run on CUDA left it half.
            net = net.half() if self._half_on(device) else net.float()
            net = net.to(memory_format=torch.channels_last if self._channels_last_on(device)
                         else torch.contiguous_format)  # fmt: skip
            self._net = net
            self._compiled = None
            self._verified = False
        return net

    def _half_on(self, device: torch.device) -> bool:
        """FP16 on this device: only on CUDA, with ``half=True`` or ``"auto"``."""
        return self.half is not False and device.type == "cuda"

    def _a1_auto(self, device: torch.device) -> bool:
        """The ``"auto"`` default of channels_last + autotuning: where FP16 runs on an NVIDIA
        GPU. Not on AMD ROCm (also ``device.type == "cuda"``): 11.7% slower there for yolo11n
        at 4K on an RX 9070 XT."""
        return self._half_on(device) and torch.version.hip is None

    def _channels_last_on(self, device: torch.device) -> bool:
        """channels_last on this device: ``True``, or ``"auto"`` where FP16 runs on NVIDIA."""
        if self.channels_last == "auto":
            return self._a1_auto(device)
        return bool(self.channels_last)

    def _autotune_on(self, device: torch.device) -> bool:
        """cuDNN autotuning for this call: ``CUDNN_BENCHMARK``, or by default where FP16 runs
        on NVIDIA; never for an ``at_input_size`` copy unless forced."""
        if CUDNN_BENCHMARK is not None:
            return CUDNN_BENCHMARK
        return self._autotune_allowed and self._a1_auto(device)

    def _should_compile(self, device: torch.device) -> bool:
        if self._compiled is False or self.compile is False:
            return False
        return self.compile is True or device.type == "cuda"

    def _run_network(self, net: torch.nn.Module, batch: torch.Tensor) -> torch.Tensor:
        """Run the network on ``batch``, using ``torch.compile`` when enabled."""
        with _cudnn_autotune(self._autotune_on(batch.device)):
            return self._run_network_now(net, batch)

    def _run_network_now(self, net: torch.nn.Module, batch: torch.Tensor) -> torch.Tensor:
        n = batch.shape[0]
        if not self._should_compile(batch.device):
            return _main_output(net(batch))
        if self._compiled is None:
            self._compiled = torch.compile(net, mode=COMPILE_MODE, dynamic=False)
        self._static_batch = max(self._static_batch, n)
        padded = batch
        if n < self._static_batch:
            padded = torch.cat([batch, batch.new_zeros((self._static_batch - n, *batch.shape[1:]))])
        try:
            out = _main_output(self._compiled(padded))[:n].clone()
        except Exception as exc:  # compiler/toolchain problems must never break inference
            return self._fall_back(net, batch, f"{type(exc).__name__}: {exc}")
        if not self._verified:
            # Check the first compiled result against eager once: some PyTorch versions
            # (seen with 2.4 on Ultralytics models) trace these networks into wrong outputs.
            reference = _main_output(net(batch))
            bad = ~torch.isclose(
                out.float(), reference.float(), rtol=_COMPILE_TOL, atol=_COMPILE_TOL
            )
            share = bad.float().mean().item()
            if share > _COMPILE_MAX_MISMATCH:
                return self._fall_back(net, batch, f"compiled output differs from eager on "
                                       f"{share:.1%} of values", reference)  # fmt: skip
            self._verified = True
        return out

    def _fall_back(self, net, batch, reason: str, reference: torch.Tensor | None = None):
        warnings.warn(f"easi: compiled network unusable ({reason}); using eager mode "
                      f"(torch {torch.__version__})", RuntimeWarning, stacklevel=4)  # fmt: skip
        self._compiled = False
        return reference if reference is not None else _main_output(net(batch))

    def _direct_exported(self, batch: torch.Tensor, flat: bool = False):
        """Run an exported YOLO model (such as a TensorRT engine) via Ultralytics AutoBackend."""
        backend = self._exported_backend(batch.device)
        fixed = None if getattr(backend, "dynamic", False) else getattr(backend, "batch", None)
        outputs = []
        for chunk in batch.split(fixed) if fixed else (batch,):
            n = chunk.shape[0]
            if fixed and n < fixed:
                chunk = torch.cat([chunk, chunk.new_zeros((fixed - n, *chunk.shape[1:]))])
            y = _main_output(backend(chunk.float()))
            y = y if isinstance(y, torch.Tensor) else torch.as_tensor(y, device=batch.device)
            outputs.append(y[:n].float())
        preds = torch.cat(outputs)
        return self._yolo_nms(preds, batch, flat)

    def _yolo_nms(self, preds, batch: torch.Tensor, flat: bool):
        """Batched NMS, boxes clipped to the network input: per-tile list, or flat."""
        out = batched_yolo_nms(preds, self.conf, self.iou, self.classes, self.max_det,
                               self.multi_label, flat=flat)  # fmt: skip
        if flat:
            boxes, scores, labels, tile = cast(FlatPrediction, out)
            return _clip_boxes(boxes, batch), scores, labels, tile
        return _clip(out, batch)

    def _exported_backend(self, device: torch.device) -> Any:
        """Ultralytics' AutoBackend for the exported model on ``device``, loaded once."""
        from ultralytics.nn.autobackend import AutoBackend

        if self._backend is not None and self._backend_device == device:
            return self._backend
        weights = self.model.model
        try:
            # "auto" leaves an export's own precision alone (FP16 inputs break an FP32 ONNX)
            fp16 = self.half is True
            self._backend = AutoBackend(weights, device=device, fp16=fp16, fuse=False,
                                        verbose=False)  # fmt: skip
        except Exception as exc:
            if Path(weights).suffix != ".engine":
                raise
            # A deserialisation failure surfaces as a terse TensorRT/CUDA error
            raise RuntimeError(
                f"could not load the TensorRT engine {weights}. Engines only run on the GPU "
                "model, driver and TensorRT version they were built with; rebuild it on "
                'this machine with easi.export_tensorrt("<weights>.pt"), or pass the '
                ".pt weights instead."
            ) from exc
        self._backend_device = device
        return self._backend

    def _direct(self, batch: torch.Tensor, flat: bool = False):
        """Per-tile predictions, or with ``flat`` one :data:`FlatPrediction`."""
        if batch.device.type == "cpu":
            _undo_one_thread_default()
        if self._exported:
            return self._direct_exported(batch, flat)
        net = self._network(batch.device)
        batch = batch.half() if self._half_on(batch.device) else batch.float()
        if self._channels_last_on(batch.device):
            batch = batch.contiguous(memory_format=torch.channels_last)
        preds = self._run_network(net, batch)
        head = cast(Any, net).model[-1] if hasattr(net, "model") else None
        nms_free = type(head).__name__ == "RTDETRDecoder" or getattr(net, "end2end", False)
        if self.multi_label and nms_free:
            raise ValueError("multi_label applies to YOLO heads with NMS, not this model's head")
        if type(head).__name__ == "RTDETRDecoder":
            out = self._decode_rtdetr(preds, batch.shape[-2:])
        elif getattr(net, "end2end", False):  # NMS-free heads (e.g. YOLO26): Ultralytics' filter
            from ultralytics.utils.nms import non_max_suppression

            out = non_max_suppression(preds, self.conf, self.iou, self.classes,
                                      max_det=self.max_det, end2end=True)  # fmt: skip
            out = _clip([(d[:, :4].float(), d[:, 4].float(), d[:, 5].long()) for d in out], batch)
        else:
            return self._yolo_nms(preds, batch, flat)
        return flatten_predictions(out, batch.device) if flat else out

    def _decode_rtdetr(self, preds, size) -> list[SlicePrediction]:
        """RT-DETR's decoder already picks its top queries: filter by score and scale, as
        Ultralytics' ``RTDETRPredictor.postprocess`` does."""
        from ultralytics.utils import ops

        if isinstance(preds, (list, tuple)):
            preds = preds[0]
        h, w = size
        out = []
        for bbox, score, label in zip(*preds.split((4, 1, 1), dim=-1), strict=True):
            keep = score.squeeze(-1) > self.conf
            if self.classes is not None:
                keep &= (label == torch.tensor(self.classes, device=label.device)).any(1)
            boxes = ops.xywh2xyxy(bbox)[keep][: self.max_det].float()
            boxes = boxes * torch.tensor([w, h, w, h], device=boxes.device, dtype=boxes.dtype)
            out.append((boxes, score[keep][: self.max_det, 0].float(),
                        label[keep][: self.max_det, 0].long()))  # fmt: skip
        return out


def _clip(detections, batch: torch.Tensor):
    """Clip YOLO boxes to the network input, as Ultralytics' ``DetectionPredictor`` does
    (its RT-DETR predictor does not clip, so RT-DETR boxes are left alone)."""
    return [(_clip_boxes(b, batch), s, c) for b, s, c in detections]


def _clip_boxes(boxes: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
    limits = torch.tensor([batch.shape[-1], batch.shape[-2]] * 2, device=batch.device)
    return torch.minimum(boxes.clamp(min=0), limits)


def export_tensorrt(
    model: str = "yolo11n.pt",
    batch: int = 16,
    half: bool = True,
    imgsz: int = 640,
    device: int = 0,
    dynamic: bool = False,
) -> str:
    """Export an Ultralytics YOLO model to a TensorRT engine and return its file path."""
    with needs_extra("ultralytics", "ultralytics"):
        from ultralytics import YOLO

    return str(YOLO(model).export(format="engine", batch=batch, half=half, imgsz=imgsz,
                                  device=device, dynamic=dynamic))  # fmt: skip


def _main_output(preds: Any) -> torch.Tensor:
    """Ultralytics heads return ``(y, extras)`` in eval mode; ``y`` is what decoding needs."""
    return preds[0] if isinstance(preds, (list, tuple)) else preds


def batched_yolo_nms(
    preds,
    conf: float,
    iou: float,
    classes: list[int] | None = None,
    max_det: int = 300,
    multi_label: bool = False,
    flat: bool = False,
) -> list[SlicePrediction] | FlatPrediction:
    """Ultralytics' YOLO post-processing for a whole batch of tiles in one NMS call.

    Same semantics as ``ultralytics.utils.nms.non_max_suppression`` (best class per box,
    ``score > conf``, class-aware NMS, at most ``max_det`` boxes per tile, highest score first)
    but without its Python loop over tiles: tiles and classes become NMS groups, so boxes of
    different tiles never suppress each other. Two host syncs per batch (one with ``flat``).

    Args:
        preds: Raw head output ``[B, 4 + nc, anchors]`` (xywh, then class scores), or a tuple
            whose first element is that tensor.
        multi_label: Every (box, class) pair with ``score > conf`` is a candidate, not only
            each box's best class (``non_max_suppression(multi_label=True)``).
        flat: Return ``(boxes, scores, labels, tile)`` for the whole batch (grouped by tile,
            the same order) instead of one tuple per tile: no split, and one host sync less.
    """
    if isinstance(preds, (list, tuple)):
        preds = preds[0]
    batch, channels, _ = preds.shape
    nc = channels - 4
    p = preds.transpose(1, 2)  # [B, anchors, 4 + nc]
    if multi_label:
        cls = p[..., 4:]
        keep = cls > conf  # [B, anchors, nc]
        if classes is not None:
            allowed = torch.zeros(nc, dtype=torch.bool, device=cls.device)
            allowed[torch.tensor(classes, device=cls.device)] = True
            keep &= allowed
        tile, anchor, labels = keep.nonzero(as_tuple=True)
        scores = cls[tile, anchor, labels].float()
    else:
        scores, labels = p[..., 4:].max(-1)
        keep = scores > conf
        if classes is not None:
            keep &= torch.isin(labels, torch.tensor(classes, device=labels.device))
        tile, anchor = keep.nonzero(as_tuple=True)
        scores, labels = scores[tile, anchor].float(), labels[tile, anchor]
    xywh = p[tile, anchor, :4].float()
    boxes = torch.cat([xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2], dim=1)
    kept = torchvision.ops.batched_nms(boxes, scores, tile * nc + labels, iou)  # score-descending
    kept = kept[torch.argsort(tile[kept], stable=True)]  # group by tile, keep score order
    counts = torch.bincount(tile[kept], minlength=batch)
    start = torch.cumsum(counts, 0) - counts
    # Position within its tile (a gather, not repeat_interleave, which fails on MPS when empty)
    rank = torch.arange(kept.numel(), device=kept.device) - start[tile[kept]]
    kept = kept[rank < max_det]
    if flat:
        return boxes[kept], scores[kept], labels[kept].long(), tile[kept]
    sizes = counts.clamp(max=max_det).tolist()
    return list(zip(boxes[kept].split(sizes), scores[kept].split(sizes),
                    labels[kept].long().split(sizes), strict=True))  # fmt: skip
