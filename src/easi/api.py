"""One call for sliced inference: ``easi.predict(image, "yolo11n.pt")``."""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any, Literal

import torch

from easi.adapters.base import TorchDetector
from easi.core import EASI
from easi.detections import Detections
from easi.image import _clear_staging, default_device, load_image

# Built detectors and engines, reused across calls (loading weights is the slow part).
_DETECTORS: dict[tuple, Any] = {}
_ENGINES: dict[tuple, EASI] = {}
_MAX_DETECTORS = 16
_MAX_ENGINES = 16
# Adapters ``predict`` built around a caller's Ultralytics object: a new one per call would redo
# its set-up and compiled-output check every frame. Bounded; each entry keeps its model alive.
_OBJECT_ADAPTERS: dict[tuple, Any] = {}
_MAX_OBJECT_ADAPTERS = 4
_CACHE_LOCK = threading.RLock()


def _cache_put(cache: dict[tuple, Any], key: tuple, value: Any, limit: int) -> None:
    """Insert ``key`` into ``cache``, evicting the oldest entries past ``limit``."""
    while len(cache) >= limit:
        del cache[next(iter(cache))]
    cache[key] = value


def _cached_get_or_build(
    cache: dict[tuple, Any], key: tuple, limit: int, builder: Callable[[], Any]
) -> Any:
    """Return ``cache[key]``, building outside ``_CACHE_LOCK`` on a miss."""
    with _CACHE_LOCK:
        value = cache.get(key)
    if value is not None:
        return value
    built = builder()
    with _CACHE_LOCK:
        existing = cache.get(key)
        if existing is not None:
            return existing
        _cache_put(cache, key, built, limit)
        return built


def clear_cache() -> None:
    """Clear cached detectors (max 16), engines (max 16), and this thread's staging buffer."""
    with _CACHE_LOCK:
        _DETECTORS.clear()
        _OBJECT_ADAPTERS.clear()
        _ENGINES.clear()
    _clear_staging()


def detector_from(
    model: Any,
    conf: float = 0.25,
    device: torch.device | str | None = None,
    half: bool | Literal["auto"] = "auto",
    multi_label: bool = False,
) -> TorchDetector:
    """Build (and cache for string ids) a detector adapter from a weights path, id, or model."""
    device = torch.device(device) if device is not None else default_device()
    if isinstance(model, str):
        key = (model, conf, str(device), half, multi_label)
        return _cached_get_or_build(
            _DETECTORS, key, _MAX_DETECTORS, lambda: _build(model, conf, device, half, multi_label)
        )
    if _is_ultralytics(model):
        from easi.adapters import UltralyticsAdapter

        return UltralyticsAdapter(model, conf=conf, half=half, multi_label=multi_label)
    if multi_label:
        raise ValueError("multi_label applies to Ultralytics YOLO models only")
    if _is_torchvision_detector(model):
        from easi.adapters import TorchvisionAdapter

        return TorchvisionAdapter(model, score_threshold=conf, device=device, half=half is True)
    if callable(model):
        return model
    raise TypeError(f"cannot build a detector from {type(model).__name__}")


def predict(
    image: Any,
    model: Any,
    conf: float = 0.25,
    slice_size: int | tuple[int, int] = 640,
    overlap_ratio: float | tuple[float, float] = 0.2,
    device: torch.device | str | None = None,
    half: bool | Literal["auto"] = "auto",
    multi_label: bool = False,
    **engine_kwargs: Any,
) -> Detections:
    """Sliced detection on one image in one call.

    Example::

        import easi

        det = easi.predict("aerial.jpg", "yolo11n.pt")
        det.boxes, det.scores, det.labels, det.names

    Args:
        image: File path, PIL image, NumPy ``HWC`` RGB array or tensor
            (see :func:`~easi.load_image`).
        model: Weights, model id or model object (see :func:`detector_from`).
        conf: Score threshold.
        slice_size: Tile size; 640 matches YOLO's input size.
        overlap_ratio: Tile overlap.
        device: Defaults to CUDA, then Apple MPS, then CPU.
        half: ``"auto"`` (default): FP16 on CUDA for Ultralytics models, FP32 otherwise.
            ``True``: FP16 on CUDA for every model (autocast for torchvision and Hugging
            Face). ``False``: FP32.
        multi_label: Ultralytics YOLO models only: also return a box's other likely classes
            as separate, lower-scored detections (Ultralytics ``val``'s decode). Raises AP
            and recall over all scores; adds little above a fixed threshold. Off by default.
        **engine_kwargs: Further :class:`~easi.EASI` options, e.g. ``batch_size``,
            ``fusion_mode``, ``full_frame_size`` (accuracy mode, e.g. ``1280``), ``zoom_size``
            (selective zoom, e.g. ``1280``), ``flip_tta``.

    Models and engines are reused between calls, so ``predict`` with a model name or an
    Ultralytics object is not thread-safe: for threads, give each its own adapter and
    :class:`~easi.EASI` (see ``docs/THREADS.md``).
    """
    device = torch.device(device) if device is not None else default_device()
    if _is_ultralytics(model):
        detector = _object_adapter(model, conf, device, half, multi_label)
    else:
        detector = detector_from(model, conf, device, half, multi_label)
    # lists become tuples so that they can be part of the engine's cache key
    slice_size, overlap_ratio = _hashable(slice_size), _hashable(overlap_ratio)
    engine_kwargs = {name: _hashable(value) for name, value in engine_kwargs.items()}
    key = (slice_size, overlap_ratio, tuple(sorted(engine_kwargs.items())))
    engine = _cached_get_or_build(
        _ENGINES,
        key,
        _MAX_ENGINES,
        lambda: EASI(slice_size=slice_size, overlap_ratio=overlap_ratio, **engine_kwargs),
    )
    det = engine.predict(load_image(image, device), detector)
    names = getattr(detector, "names", None)
    return Detections(
        det.boxes, det.scores, det.labels, det.image_size, dict(names) if names else None
    )


def _hashable(value: Any) -> Any:
    return tuple(_hashable(v) for v in value) if isinstance(value, list) else value


def _object_adapter(
    model: Any,
    conf: float,
    device: torch.device,
    half: bool | Literal["auto"],
    multi_label: bool,
) -> TorchDetector:
    # The adapter keeps the model alive, so its ids cannot be reused while it is cached; the
    # network's id rebuilds the adapter if the object loads new weights.
    network = getattr(model, "model", None)
    key = (id(model), id(network), conf, str(device), half, multi_label)
    return _cached_get_or_build(
        _OBJECT_ADAPTERS,
        key,
        _MAX_OBJECT_ADAPTERS,
        lambda: detector_from(model, conf, device, half, multi_label),
    )


def _build(
    model: str,
    conf: float,
    device: torch.device,
    half: bool | Literal["auto"],
    multi_label: bool = False,
) -> TorchDetector:
    """Build an adapter from a string reference: ``"<family>:<name>"`` or a weights path."""
    family, sep, name = model.partition(":")
    if multi_label and sep and family in ("torchvision", "hf", "huggingface"):
        raise ValueError("multi_label applies to Ultralytics YOLO models only")
    if sep and family == "torchvision":
        return _build_torchvision(name, conf, device, half is True)
    if sep and family in ("hf", "huggingface"):
        return _build_huggingface(name, conf, device, half is True)
    return _build_ultralytics(model, conf, half, multi_label)


def _build_torchvision(name: str, conf: float, device: torch.device, half: bool) -> TorchDetector:
    import torchvision

    from easi.adapters import TorchvisionAdapter

    allowed = torchvision.models.list_models(torchvision.models.detection)
    if name not in allowed:
        raise ValueError(f"unknown torchvision detection model {name!r}; expected one of {allowed}")
    builder = getattr(torchvision.models.detection, name)
    weights = torchvision.models.get_model_weights(builder).DEFAULT
    net = builder(weights=weights).eval()
    names = dict(enumerate(weights.meta["categories"]))
    return TorchvisionAdapter(net, score_threshold=conf, device=device, names=names, half=half)


def _build_huggingface(name: str, conf: float, device: torch.device, half: bool) -> TorchDetector:
    from easi.adapters import HuggingFaceAdapter

    model_id, _, revision = name.partition("@")
    adapter = HuggingFaceAdapter(model_id, revision=revision or None, conf=conf, half=half)
    adapter.model = adapter.model.to(device)
    return adapter


def _build_ultralytics(
    weights: str, conf: float, half: bool | Literal["auto"], multi_label: bool = False
) -> TorchDetector:
    from easi.adapters import UltralyticsAdapter

    return UltralyticsAdapter(weights, conf=conf, half=half, multi_label=multi_label)


def _is_ultralytics(model: Any) -> bool:
    return any(c.__module__.startswith("ultralytics.") for c in type(model).__mro__)


def _is_torchvision_detector(model: Any) -> bool:
    return isinstance(model, torch.nn.Module) and type(model).__module__.startswith(
        "torchvision.models.detection"
    )
