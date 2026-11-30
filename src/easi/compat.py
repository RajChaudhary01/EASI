"""Drop-in replacement for ``sahi.predict.get_sliced_prediction``."""

from __future__ import annotations

import time
import warnings
from collections.abc import Callable
from typing import Any

import torch

from easi.adapters.ultralytics import UltralyticsAdapter
from easi.core import EASI
from easi.detections import Detections
from easi.grid import calculate_slice_grid
from easi.image import default_device, load_image
from easi.postprocess import EdgeCleanup, FusionMode

_FUSION_MODES: dict[str, FusionMode] = {
    "GREEDYNMM": "seam_wbf",
    "NMM": "seam_wbf",
    "NMS": "nms",
    "LSNMS": "nms",
}
_IGNORED_OPTIONS = {
    "merge_buffer_length": None,
    "auto_slice_resolution": True,
    "slice_export_prefix": None,
    "slice_dir": None,
    "progress_bar": False,
    "progress_callback": None,
    "force_postprocess_type": False,
}
_SAHI_DEFAULT_IMAGE_SIZE = 640
_DEFAULT_SLICE_SIZE = 512


class Category:
    def __init__(self, id: int, name: str) -> None:
        self.id = id
        self.name = name


class Score:
    def __init__(self, value: float) -> None:
        self.value = value


class BoundingBox:
    def __init__(self, box: list[float]) -> None:
        self.minx, self.miny, self.maxx, self.maxy = box

    def to_xyxy(self) -> list[float]:
        return [self.minx, self.miny, self.maxx, self.maxy]

    def to_xywh(self) -> list[float]:
        return [self.minx, self.miny, self.maxx - self.minx, self.maxy - self.miny]


class ObjectPrediction:
    """Minimal stand-in for ``sahi.prediction.ObjectPrediction`` (bbox, score, category)."""

    def __init__(self, box: list[float], score: float, category_id: int, category_name: str):
        self.bbox = BoundingBox(box)
        self.score = Score(score)
        self.category = Category(category_id, category_name)

    def __repr__(self) -> str:
        return (f"ObjectPrediction<bbox: {self.bbox.to_xyxy()}, score: {self.score.value:.3f}, "
                f"category: {self.category.name}>")  # fmt: skip


class PredictionResult:
    """Minimal stand-in for ``sahi.prediction.PredictionResult``, returned when sahi is not
    installed. ``detections`` holds the tensor result."""

    def __init__(
        self,
        object_prediction_list: list[ObjectPrediction],
        detections: Detections,
        durations_in_seconds: dict[str, float],
    ) -> None:
        self.object_prediction_list = object_prediction_list
        self.detections = detections
        self.image_width, self.image_height = detections.image_size
        self.durations_in_seconds = durations_in_seconds

    def to_coco_predictions(self, image_id: int | None = None) -> list[dict[str, Any]]:
        return [
            {
                "image_id": image_id,
                "bbox": p.bbox.to_xywh(),
                "score": p.score.value,
                "category_id": p.category.id,
                "category_name": p.category.name,
            }
            for p in self.object_prediction_list
        ]


def _is_sahi_model(model: Any) -> bool:
    return any(c.__module__.startswith("sahi.") for c in type(model).__mro__)


def _resolve_model(
    detection_model: Any, confidence_threshold: float | None, device: Any
) -> tuple[Callable, dict[int, str], torch.device]:
    """Return ``(detector, class names, device)`` for a callable or a sahi model."""
    if _is_sahi_model(detection_model):
        return _from_sahi_model(detection_model, confidence_threshold, device)
    if not callable(detection_model):
        raise TypeError("detection_model must be a TorchDetector callable or a sahi model")
    if confidence_threshold is not None:
        warnings.warn(
            "confidence_threshold is ignored for plain callables; set it on the adapter",
            stacklevel=3,
        )
    names = dict(getattr(detection_model, "names", None) or {})
    return detection_model, names, torch.device(device) if device else default_device()


def _from_sahi_model(
    model: Any, confidence_threshold: float | None, device: Any
) -> tuple[Callable, dict[int, str], torch.device]:
    """Wrap a sahi ``UltralyticsDetectionModel`` (plain detection weights only)."""
    if type(model).__name__ != "UltralyticsDetectionModel":
        raise TypeError(
            f"easi.compat does not support {type(model).__name__} yet; "
            "wrap the model in a easi.adapters.TorchDetector instead"
        )
    if getattr(model, "has_mask", False) or getattr(model, "is_obb", False):
        raise TypeError("segmentation and OBB Ultralytics models are not supported yet")
    conf = confidence_threshold if confidence_threshold is not None else model.confidence_threshold
    imgsz = getattr(model, "image_size", None) or _SAHI_DEFAULT_IMAGE_SIZE
    # FP32 like sahi itself, so the shim reproduces sahi's detections
    detector = UltralyticsAdapter(model.model, conf=conf, imgsz=imgsz, half=False)
    names = {int(k): v for k, v in (model.category_mapping or {}).items()}
    model_device = device if device is not None else model.device
    return detector, names, torch.device(model_device or default_device())


def get_sliced_prediction(
    image: Any,
    detection_model: Any,
    slice_height: int | None = None,
    slice_width: int | None = None,
    overlap_height_ratio: float = 0.2,
    overlap_width_ratio: float = 0.2,
    perform_standard_pred: bool = True,
    postprocess_type: str = "GREEDYNMM",
    postprocess_match_metric: str = "IOS",
    postprocess_match_threshold: float = 0.5,
    postprocess_class_agnostic: bool = False,
    verbose: int = 1,
    exclude_classes_by_name: list[str] | None = None,
    exclude_classes_by_id: list[int] | None = None,
    batch_size: int = 8,
    confidence_threshold: float | None = None,
    device: torch.device | str | None = None,
    edge_cleanup: EdgeCleanup | bool = "balanced",
    **ignored: Any,
) -> Any:
    """Sliced prediction with the ``sahi.predict.get_sliced_prediction`` signature.

    Args:
        image: File path, ``PIL.Image``, RGB ``HxWxC`` NumPy array, or ``[3, H, W]`` tensor.
        detection_model: A :class:`~easi.adapters.TorchDetector` or a sahi
            ``UltralyticsDetectionModel``.
        device: Where to run; defaults to the sahi model's device, else CUDA → MPS → CPU.
        edge_cleanup: Mode for removing cut fragment boxes at tile boundaries
            (``"balanced"``, ``"aggressive"``, or ``"off"``).

    Returns:
        ``sahi.prediction.PredictionResult`` if sahi is installed, otherwise
        :class:`PredictionResult` with the same ``object_prediction_list`` attributes.

    Other arguments match sahi; see the module docstring for differences.
    """
    _check_options(ignored, postprocess_type)
    del postprocess_match_metric  # both fusion modes match on IoU

    t0 = time.perf_counter()
    detector, names, run_device = _resolve_model(detection_model, confidence_threshold, device)
    tensor = load_image(image, run_device)

    engine = EASI(
        slice_size=(slice_width or _DEFAULT_SLICE_SIZE, slice_height or _DEFAULT_SLICE_SIZE),
        overlap_ratio=(overlap_width_ratio, overlap_height_ratio),
        batch_size=batch_size,
        fusion_mode=_FUSION_MODES[postprocess_type.upper()],
        iou_threshold=postprocess_match_threshold,
        class_agnostic=postprocess_class_agnostic,
        edge_cleanup=edge_cleanup,
        full_frame_pass=perform_standard_pred,
    )
    if verbose >= 1:
        print(f"Performing prediction on {_num_slices(engine, tensor)} slices.")
    detections = engine.predict(tensor, detector)
    detections = _exclude_classes(detections, names, exclude_classes_by_id, exclude_classes_by_name)
    durations = {"prediction": time.perf_counter() - t0}
    if verbose >= 2:
        print(f"Prediction performed in {durations['prediction']:.3f} seconds.")
    return _to_result(image, detections, names, durations)


def _check_options(ignored: dict[str, Any], postprocess_type: str) -> None:
    """Reject unknown keyword arguments and postprocess types; warn about ignored options
    set to a non-default value."""
    unknown = set(ignored) - set(_IGNORED_OPTIONS)
    if unknown:
        raise TypeError(f"get_sliced_prediction() got unexpected arguments: {sorted(unknown)}")
    changed = sorted(k for k, v in ignored.items() if v != _IGNORED_OPTIONS[k])
    if changed:
        warnings.warn(f"easi.compat ignores {changed}", stacklevel=3)
    if postprocess_type.upper() not in _FUSION_MODES:
        raise ValueError(f"postprocess_type must be one of {sorted(_FUSION_MODES)}")


def _num_slices(engine: EASI, image: torch.Tensor) -> int:
    return len(
        calculate_slice_grid(
            image.shape[2], image.shape[1], engine.slice_width, engine.slice_height,
            engine.overlap_width, engine.overlap_height,
        )
    )  # fmt: skip


def _exclude_classes(
    detections: Detections,
    names: dict[int, str],
    by_id: list[int] | None,
    by_name: list[str] | None,
) -> Detections:
    """Drop detections whose class id is in ``by_id`` or whose class name is in ``by_name``."""
    excluded = set(by_id or [])
    excluded |= {i for i, n in names.items() if n in set(by_name or [])}
    if not excluded:
        return detections
    excluded_ids = torch.tensor(sorted(excluded), device=detections.labels.device)
    return detections[~torch.isin(detections.labels, excluded_ids)]


def _to_result(
    image: Any, detections: Detections, names: dict[int, str], durations: dict[str, float]
) -> Any:
    boxes = detections.boxes.cpu().tolist()
    scores = detections.scores.cpu().tolist()
    labels = detections.labels.cpu().tolist()
    rows = list(zip(boxes, scores, labels, strict=True))

    try:
        from sahi.prediction import ObjectPrediction as SahiObjectPrediction
        from sahi.prediction import PredictionResult as SahiPredictionResult
    except ImportError:
        predictions = [ObjectPrediction(b, s, c, names.get(c, str(c))) for b, s, c in rows]
        return PredictionResult(predictions, detections, durations)

    import numpy as np

    width, height = detections.image_size
    sahi_predictions = [
        SahiObjectPrediction(
            bbox=b, category_id=c, category_name=names.get(c, str(c)), score=s,
            shift_amount=[0, 0], full_shape=[height, width],
        )
        for b, s, c in rows
    ]  # fmt: skip
    if isinstance(image, torch.Tensor):
        # sahi only reads the size from this; a broadcast view allocates nothing.
        image = np.broadcast_to(np.uint8(0), (height, width, 3))
    return SahiPredictionResult(sahi_predictions, image, durations)
