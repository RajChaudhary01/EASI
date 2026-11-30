"""The :class:`EASI` orchestrator: slice → detect → shift → fuse."""

from __future__ import annotations

import gc
import math
import weakref
from collections.abc import Callable
from contextlib import AbstractContextManager, contextmanager, nullcontext
from typing import Any, Literal

import torch
import torch.nn.functional as F

from easi.adapters.base import TorchDetector
from easi.detections import Detections
from easi.grid import calculate_slice_grid, windows_to_tensor
from easi.postprocess import (
    FUSION_EDGE_TOLERANCE,
    FUSION_MODES,
    EdgeCleanup,
    FusionMode,
    WholeViewGate,
    _edge_cleanup_mode,
    _whole_view_gate_mode,
    fuse,
    merge_views,
    prepare_numba_merge,
)
from easi.profiling import StageTimer
from easi.slicing import (
    CanvasDetections,
    SliceBatch,
    concat_detections,
    flat_to_canvas,
    to_canvas,
    yield_slice_batches,
)

Stage = Callable[[str], AbstractContextManager]


def _pair(value: int | float | tuple, name: str) -> tuple:
    if isinstance(value, tuple):
        if len(value) != 2:
            raise ValueError(f"{name} must be a number or a (width, height) pair")
        return value
    return (value, value)


def _require_int(value: Any, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an int >= {minimum}: {value!r}")
    return value


class EASI:
    """Sliced inference that keeps the image and every box on the image's device.

    Example::

        engine = EASI(slice_size=640, overlap_ratio=0.2, batch_size=8)
        detections = engine.predict(image_tensor, UltralyticsAdapter("yolo11n.pt"))
        detections.boxes, detections.scores, detections.labels

    Args:
        slice_size: Tile size, ``int`` or ``(width, height)``.
        overlap_ratio: Tile overlap fraction in ``[0, 1)``, scalar or ``(width, height)``.
        batch_size: Tiles per detector call, or ``"auto"`` (probed from free GPU memory,
            capped at ``AUTO_BATCH_MAX``). CUDA OOM batches split in half and retry.
        fusion_mode: ``"seam_wbf"`` (default), ``"seam_nms"``, ``"wbf"`` or ``"nms"``.
        iou_threshold: IoU threshold for clustering/NMS (default 0.6 seam, 0.5 plain).
        class_agnostic: Fuse boxes regardless of label.
        full_frame_pass: Also run the detector once on the whole image at ``slice_size``.
        full_frame_size: Whole-image pass input size (longer side; shorter side stride-aligned).
        zoom_size: Selective 2nd-pass input size for tiles with ``>= zoom_min_boxes`` small
            detections.
        zoom_min_boxes: Small-box count threshold for ``zoom_size`` (default 10).
        flip_tta: Also run left-right mirrored tiles and merge views via :func:`merge_views`.
        dtype: Cast tiles to this dtype before the detector; ``None`` keeps float32.
        channels_last: Pass tiles in ``torch.channels_last`` memory format.
        edge_tolerance: Pixels within which a box counts as cut by a tile edge (default 2% of
            the smaller slice side).
        fusion_edge_tolerance: Edge tolerance for fusion steps (default 2.0 px).
        postprocess_device: ``"auto"`` fuses on CPU up to ``CPU_FUSION_MAX_BOXES`` (or MPS),
            else on the image's device; results always return on the image's device.
        seam_min_score: Minimum score for boxes to join seam fusion (default 0.5).
        edge_cleanup: Drop cut fragments covered by fuller boxes (``"balanced"``,
            ``"aggressive"``, or ``"off"``).
        whole_view_gate: Drop cut boxes covered by a whole-tile box before seam fusion
            (``"class"``, ``"any"``, or ``"off"``).
    """

    CPU_FUSION_MAX_BOXES = 4096
    """``postprocess_device="auto"`` fuses frames with at most this many raw boxes on the CPU."""
    AUTO_BATCH_MEMORY_FRACTION = 0.5
    """``batch_size="auto"`` plans batches to use at most this share of free GPU memory."""
    AUTO_BATCH_MAX = 16
    """Largest batch ``batch_size="auto"`` picks."""
    AUTO_BATCH_WITHOUT_CUDA = 8
    """``batch_size="auto"`` without CUDA memory statistics."""
    EDGE_TOLERANCE_FRACTION = 0.02
    """Default ``edge_tolerance`` as a share of the smaller slice side (at least 2 px)."""
    ZOOM_SMALL_SIDE = 32
    """``zoom_size``: a box counts as small when its longer side is under this (image px)."""
    ZOOM_MIN_SCORE = 0.3
    """``zoom_size``: only boxes scoring at least this count towards ``zoom_min_boxes``."""

    def __init__(
        self,
        slice_size: int | tuple[int, int] = 640,
        overlap_ratio: float | tuple[float, float] = 0.2,
        batch_size: int | Literal["auto"] = 8,
        fusion_mode: FusionMode = "seam_wbf",
        iou_threshold: float | None = None,
        class_agnostic: bool = False,
        full_frame_pass: bool = False,
        full_frame_size: int | None = None,
        zoom_size: int | None = None,
        zoom_min_boxes: int = 10,
        flip_tta: bool = False,
        dtype: torch.dtype | None = None,
        channels_last: bool = False,
        edge_tolerance: float | None = None,
        postprocess_device: torch.device | str | None = "auto",
        seam_min_score: float = 0.5,
        edge_cleanup: EdgeCleanup | bool = "balanced",
        whole_view_gate: WholeViewGate | bool = "class",
        fusion_edge_tolerance: float = FUSION_EDGE_TOLERANCE,
    ) -> None:
        self.slice_width, self.slice_height = _pair(slice_size, "slice_size")
        self.overlap_width, self.overlap_height = _pair(overlap_ratio, "overlap_ratio")
        if batch_size != "auto" and (
            isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1
        ):
            raise ValueError(f"batch_size must be 'auto' or an int >= 1, got {batch_size!r}")
        if fusion_mode not in FUSION_MODES:
            raise ValueError(f"unknown fusion_mode {fusion_mode!r}")
        self.batch_size = batch_size
        self.fusion_mode = fusion_mode
        self.iou_threshold = iou_threshold
        self.class_agnostic = class_agnostic
        self.full_frame_pass = full_frame_pass
        self.full_frame_size = (
            None
            if full_frame_size is None
            else _require_int(full_frame_size, "full_frame_size", 32)
        )
        self.zoom_size = None if zoom_size is None else _require_int(zoom_size, "zoom_size", 32)
        self.zoom_min_boxes = _require_int(zoom_min_boxes, "zoom_min_boxes", 1)
        self._sized_detectors: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
        self.flip_tta = flip_tta
        self.dtype = dtype
        self.channels_last = channels_last
        if edge_tolerance is None:
            smaller_side = min(self.slice_width, self.slice_height)
            edge_tolerance = max(2.0, self.EDGE_TOLERANCE_FRACTION * smaller_side)
        self.edge_tolerance = edge_tolerance
        self.postprocess_device = postprocess_device
        self.seam_min_score = seam_min_score
        self.edge_cleanup = _edge_cleanup_mode(edge_cleanup)
        self.whole_view_gate = _whole_view_gate_mode(whole_view_gate)
        self.fusion_edge_tolerance = fusion_edge_tolerance
        self._auto_batch: dict[tuple, int] = {}
        self._oom_limit: int | None = None
        if postprocess_device == "auto" or (
            postprocess_device is not None and torch.device(postprocess_device).type == "cpu"
        ):
            # "auto" merges almost every frame on the CPU (any image device): load the Numba
            # merge now, next to model setup, instead of on the first frame.
            prepare_numba_merge()

    @torch.inference_mode()
    def predict(
        self, image: torch.Tensor, detector: TorchDetector, timer: StageTimer | None = None
    ) -> Detections:
        """Detect objects in one image.

        Args:
            image: ``[3, H, W]`` or ``[1, 3, H, W]`` RGB tensor, float in ``[0, 1]`` or uint8
                (converted on its device). Use :func:`easi.load_image` for files.
            detector: Callable mapping a ``[B, 3, h, w]`` batch to ``B`` tuples of
                ``(boxes [K, 4] xyxy, scores [K], labels [K])``; see :mod:`easi.adapters`.
            timer: Optional :class:`~easi.profiling.StageTimer` that accumulates time
                for the stages ``prepare``, ``slice``, ``detect``, ``shift``, ``merge_views``
                (with ``flip_tta``), ``zoom`` (with ``zoom_size``), ``full_frame`` and
                ``fuse``.
        """
        stage = _stage_of(timer)
        detections, windows, size = self.predict_raw(image, detector, timer)
        with stage("fuse"):
            boxes, scores, labels = self._on_postprocess_device(
                detections, windows,
                lambda dets, win: fuse(
                    dets, win, self.fusion_mode, self.iou_threshold, self.class_agnostic,
                    self.fusion_edge_tolerance, seam_min_score=self.seam_min_score,
                    edge_cleanup=self.edge_cleanup, whole_view_gate=self.whole_view_gate,
                ),
            )  # fmt: skip
        return Detections(boxes, scores, labels, size)

    @torch.inference_mode()
    def predict_raw(
        self, image: torch.Tensor, detector: TorchDetector, timer: StageTimer | None = None
    ) -> tuple[CanvasDetections, torch.Tensor, tuple[int, int]]:
        """Run slicing and detection without fusing, returning raw canvas detections and windows."""
        stage = _stage_of(timer)
        image = _single_image(image)
        _, height, width = image.shape
        with stage("prepare"):
            windows = windows_to_tensor(
                calculate_slice_grid(
                    width, height, self.slice_width, self.slice_height,
                    self.overlap_width, self.overlap_height,
                ),
                device=image.device,
            )  # fmt: skip

        parts = self._detect_tiles(image, detector, windows, stage)
        if self.flip_tta:
            with stage("merge_views"):
                parts = [self._merge_tta_views(concat_detections(parts), windows, (width, height))]
        if self.zoom_size is not None:
            with stage("zoom"):
                parts = [concat_detections(parts)]
                picked = self._zoom_tiles(parts[0], windows.shape[0])
            if picked.numel():
                zoomed = self._detect_tiles(
                    image, self._zoom_detector(detector), windows[picked], stage, flip=False
                )
                offset = windows.shape[0]  # zoomed tile i is window offset + i: its own id
                parts += [d._replace(tile_ids=d.tile_ids + offset) for d in zoomed]
                windows = torch.cat([windows, windows[picked]])
        if self.full_frame_size is not None or (self.full_frame_pass and windows.shape[0] > 1):
            with stage("full_frame"):
                parts.append(self._full_frame(image, detector))

        with stage("fuse"):
            detections = concat_detections(parts)
        return detections, windows, (width, height)

    def _detect_tiles(
        self,
        image: torch.Tensor,
        detector: TorchDetector,
        windows: torch.Tensor,
        stage: Stage,
        flip: bool | None = None,
    ) -> list[CanvasDetections]:
        """Run the detector on every tile (and, with ``flip_tta`` or ``flip``, its mirror image)
        and shift the boxes to image pixels: one :class:`CanvasDetections` per batch and view.
        Tile ids count from 0 over ``windows``."""
        flip = self.flip_tta if flip is None else flip
        _, height, width = image.shape
        # uint8 frames are converted per tile batch, not as a whole: no full-size float copy
        # (≈100 MB at 4K) and fewer bytes moved.
        to_unit = not image.is_floating_point()
        batches = yield_slice_batches(
            image, windows, (self.slice_width, self.slice_height),
            self._batch_size(image, detector, windows.shape[0]),
            None if to_unit else self.dtype, self.channels_last,
        )  # fmt: skip

        # Adapters with detect_flat (Ultralytics) hand over a batch's boxes in one piece
        flat = FLAT_DETECTIONS and callable(getattr(detector, "detect_flat", None))

        def shift(predictions, batch: SliceBatch) -> CanvasDetections:
            to = flat_to_canvas if flat else to_canvas
            return to(predictions, batch.windows, (width, height), batch.start,
                      self.edge_tolerance)  # fmt: skip

        def unmirror(predictions):
            if flat:
                boxes, scores, labels, tile = predictions
                return _unmirror(boxes, self.slice_width), scores, labels, tile
            return [(_unmirror(b, self.slice_width), s, lb) for b, s, lb in predictions]

        parts: list[CanvasDetections] = []
        while True:
            with stage("slice"):
                batch = next(batches, None)
                if batch is not None and to_unit:
                    batch = batch._replace(images=_to_unit(batch.images, self.dtype))
            if batch is None:
                return parts
            with stage("detect"):
                predictions = self._detect(detector, batch.images, flat)
                if flip:
                    mirrored = self._detect(detector, self._mirror(batch.images), flat)
            with stage("shift"):
                parts.append(shift(predictions, batch))
                if flip:
                    parts.append(shift(unmirror(mirrored), batch))

    def _merge_tta_views(
        self, tiles: CanvasDetections, windows: torch.Tensor, canvas_size: tuple[int, int]
    ) -> CanvasDetections:
        """Merge the plain and mirrored views of every tile (:func:`merge_views`)."""
        merged = self._on_postprocess_device(
            tiles, windows,
            lambda dets, win: merge_views(
                dets, win, canvas_size, class_agnostic=self.class_agnostic,
                edge_tolerance=self.edge_tolerance,
            ),
        )  # fmt: skip
        return CanvasDetections(*merged)

    def _on_postprocess_device(self, detections: CanvasDetections, windows: torch.Tensor, step):
        """Run ``step(detections, windows)`` on the postprocess device (single-threaded on
        the CPU) and return its tensors on the detections' device."""
        source = detections.boxes.device
        target = self._postprocess_device(source, detections.boxes.shape[0])
        if target != source:
            detections = CanvasDetections(*(field.to(target) for field in detections))
            windows = windows.to(target)
        with _single_thread() if target.type == "cpu" else nullcontext():
            result = step(detections, windows)
        if target != source:
            result = tuple(t.to(source) for t in result)
        return result

    def _batch_size(self, image: torch.Tensor, detector: TorchDetector, num_tiles: int) -> int:
        """Tiles per detector call, probing free CUDA memory once when ``batch_size == 'auto'``."""
        if self.batch_size != "auto":
            return _batch_for(num_tiles, self.batch_size)
        key = (id(detector), str(image.device), self.slice_width, self.slice_height, self.dtype)
        if key not in self._auto_batch:
            self._auto_batch[key] = self._probe_batch(image, detector)
        return _batch_for(num_tiles, self._auto_batch[key])

    def _probe_batch(self, image: torch.Tensor, detector: TorchDetector) -> int:
        if image.device.type != "cuda":
            return self.AUTO_BATCH_WITHOUT_CUDA
        dtype = self.dtype or torch.float32
        probe = torch.zeros((2, 3, self.slice_height, self.slice_width), dtype=dtype,
                            device=image.device)  # fmt: skip
        # Probe eagerly so compiling detectors don't trace throwaway 2-tile graphs.
        with _eager(detector):
            # Warm-up at the measured shape: lazy weight moves are not per-tile, and cuDNN
            # autotuning (UltralyticsAdapter on CUDA FP16) tries algorithms with large scratch
            # buffers on a shape's first call only
            _call_detector(detector, probe)
            torch.cuda.synchronize(image.device)
            base = torch.cuda.memory_allocated(image.device)
            torch.cuda.reset_peak_memory_stats(image.device)
            _call_detector(detector, probe)
            torch.cuda.synchronize(image.device)
        per_tile = max(1, (torch.cuda.max_memory_allocated(image.device) - base) // 2)
        free, _ = torch.cuda.mem_get_info(image.device)
        return int(max(1, min(self.AUTO_BATCH_MAX,
                              self.AUTO_BATCH_MEMORY_FRACTION * free // per_tile)))  # fmt: skip

    def _detect(self, detector: TorchDetector, batch: torch.Tensor, flat: bool = False):
        """Run the detector (``detect_flat`` with ``flat``). On CUDA out-of-memory, split the
        batch in half and retry; the smaller size then applies to every later batch (and to
        ``batch_size="auto"``)."""
        n = batch.shape[0]
        if self._oom_limit is not None and n > self._oom_limit:
            chunks = batch.split(self._oom_limit)
            parts = [self._detect(detector, chunk, flat) for chunk in chunks]
            if not flat:
                return [p for part in parts for p in part]
            first = [0]
            for chunk in chunks[:-1]:
                first.append(first[-1] + chunk.shape[0])
            tiles = torch.cat([p[3] + start for p, start in zip(parts, first, strict=True)])
            return (*(torch.cat(f) for f in zip(*(p[:3] for p in parts), strict=True)), tiles)
        try:
            return _call_flat(detector, batch) if flat else _call_detector(detector, batch)
        except torch.cuda.OutOfMemoryError:  # torch.OutOfMemoryError only from torch 2.5
            if n == 1:
                raise
        # Recover only after leaving the handler: while it runs, the exception's traceback keeps
        # the failed call's frames, and so its activations, allocated. A retry from inside it
        # ran on a still-full GPU and failed at every size (RTX 3060, Faster R-CNN at 8K).
        gc.collect()  # frames caught in reference cycles are freed now, not at some later GC
        torch.cuda.empty_cache()
        self._oom_limit = max(1, n // 2)
        for key, size in self._auto_batch.items():
            self._auto_batch[key] = min(size, self._oom_limit)
        return self._detect(detector, batch)

    def _postprocess_device(self, image_device: torch.device, num_boxes: int = 0) -> torch.device:
        if self.postprocess_device is None:
            return image_device
        if self.postprocess_device == "auto":
            if image_device.type == "mps" or num_boxes <= self.CPU_FUSION_MAX_BOXES:
                return torch.device("cpu")
            return image_device
        return torch.device(self.postprocess_device)

    def _mirror(self, tiles: torch.Tensor) -> torch.Tensor:
        mirrored = tiles.flip(-1)
        if self.channels_last:
            mirrored = mirrored.contiguous(memory_format=torch.channels_last)
        return mirrored

    def _full_frame(self, image: torch.Tensor, detector: TorchDetector) -> CanvasDetections:
        """Letterbox the whole image into one tile (or, with ``full_frame_size``, into a
        shape-keeping input of that longer side), detect, and scale boxes back."""
        _, height, width = image.shape
        if self.full_frame_size is None:
            small, scale = self._letterbox(image)
        else:
            stride = int(getattr(detector, "stride", 32) or 32)
            target = _shape_keeping_input(height, width, self.full_frame_size, stride)
            small, scale = self._letterbox(image, target)
            detector = self._sized_detector(detector, self.full_frame_size)
        # Eager, one image: a compiled detector would pad this call to the tiles' batch and run
        # it on that graph (RTX 3060: 26.6 vs ~11 ms at 4K, 37 vs 18 ms at 8K). The
        # pass's own graph measured about the same as eager, so eager costs nothing.
        with _eager(detector):
            ((boxes, scores, labels),) = _call_detector(detector, small)
        boxes = boxes.reshape(-1, 4).float() / scale
        limits = torch.tensor([width, height, width, height], device=boxes.device)
        boxes = torch.minimum(boxes.clamp(min=0), limits)
        n = boxes.shape[0]
        return CanvasDetections(
            boxes,
            scores.reshape(-1).float(),
            labels.reshape(-1).long(),
            torch.full((n,), -1, dtype=torch.int64, device=boxes.device),  # no source tile
            torch.zeros((n, 4), dtype=torch.bool, device=boxes.device),  # never truncated
        )

    def _sized_detector(
        self, detector: TorchDetector, size: int, upscale: bool = False
    ) -> TorchDetector:
        """``detector.at_input_size(size)`` when it has one, else (``upscale``) a wrapper that
        resizes the tiles to ``size`` itself, else ``detector``; built once per detector."""
        make = getattr(detector, "at_input_size", None)
        if make is None:
            if not upscale:
                return detector
            make = lambda s: _Upscaled(detector, s)  # noqa: E731
        try:
            sizes = self._sized_detectors.setdefault(detector, {})
        except TypeError:  # not weak-referenceable: build it every time
            return make(size)
        if size not in sizes:
            sizes[size] = make(size)
        return sizes[size]

    def _zoom_detector(self, detector: TorchDetector) -> TorchDetector:
        """The detector of the zoom pass, eager like the full-frame pass: compiled, the
        varying number of zoomed tiles would recompile it for each new batch size."""
        assert self.zoom_size is not None  # only reached with zoom on
        zoom = self._sized_detector(detector, self.zoom_size, upscale=True)
        try:
            sizes = self._sized_detectors.setdefault(detector, {})
        except TypeError:
            return _EagerCall(zoom)
        key = ("zoom", self.zoom_size)  # one wrapper per detector: auto batch probes it once
        if key not in sizes:
            sizes[key] = _EagerCall(zoom)
        return sizes[key]

    def _zoom_tiles(self, tiles: CanvasDetections, num_tiles: int) -> torch.Tensor:
        """Indices of the tiles whose first pass found at least ``zoom_min_boxes`` small
        boxes (longer side under ``ZOOM_SMALL_SIDE``, score at least ``ZOOM_MIN_SCORE``)."""
        sides = (tiles.boxes[:, 2:] - tiles.boxes[:, :2]).amax(1)
        small = (
            (tiles.scores >= self.ZOOM_MIN_SCORE) & (sides < self.ZOOM_SMALL_SIDE)
            & (tiles.tile_ids >= 0)
        )  # fmt: skip
        counts = torch.bincount(tiles.tile_ids[small], minlength=num_tiles)
        return (counts >= self.zoom_min_boxes).nonzero().flatten()

    def _letterbox(
        self, image: torch.Tensor, target: tuple[int, int] | None = None
    ) -> tuple[torch.Tensor, float]:
        """``([1, 3, h, w] input, scale)``: the image resized to fit one tile (or ``target``,
        ``(width, height)``), padded bottom/right."""
        _, height, width = image.shape
        if not image.is_floating_point():
            image = image.float().div_(255)
        out_w, out_h = target or (self.slice_width, self.slice_height)
        scale = min(out_w / width, out_h / height)
        new_h, new_w = max(1, round(height * scale)), max(1, round(width * scale))
        small = F.interpolate(
            image[None], size=(new_h, new_w), mode="bilinear", align_corners=False,
            antialias=image.device.type != "mps",
        )  # fmt: skip
        # Antialiased resizing overshoots slightly near sharp edges; keep the [0, 1] range that
        # detectors expect (Ultralytics treats anything above 1.0 as 0-255 input).
        small = small.clamp_(0.0, 1.0)
        small = F.pad(small, (0, out_w - new_w, 0, out_h - new_h))
        if self.dtype is not None:
            small = small.to(self.dtype)
        if self.channels_last:
            small = small.contiguous(memory_format=torch.channels_last)
        return small, scale


class _Upscaled:
    """A plain detector callable run on tiles upscaled so the longer side is ``size``
    (bilinear, as :class:`UltralyticsAdapter` resizes), boxes scaled back to tile pixels."""

    def __init__(self, detector: TorchDetector, size: int) -> None:
        self.detector, self.size = detector, size

    def __call__(self, batch: torch.Tensor):
        h, w = batch.shape[-2:]
        scale = self.size / max(h, w)
        if scale == 1:
            return _call_detector(self.detector, batch)
        up = F.interpolate(batch, size=(round(h * scale), round(w * scale)), mode="bilinear",
                           align_corners=False)  # fmt: skip
        return [(b.float() / scale, s, lb) for b, s, lb in _call_detector(self.detector, up)]


class _EagerCall:
    """Call ``detector`` with its ``compile`` option off (:func:`_eager`)."""

    def __init__(self, detector: TorchDetector) -> None:
        self.detector = detector

    def __call__(self, batch: torch.Tensor):
        with _eager(self.detector):
            return _call_detector(self.detector, batch)


def _shape_keeping_input(height: int, width: int, size: int, stride: int) -> tuple[int, int]:
    """``(width, height)`` of a whole-image input whose longer side is ``size`` and whose
    shorter side is scaled the same way, both rounded up to a multiple of ``stride``."""
    scale = size / max(height, width)

    def up(x: float) -> int:
        return max(stride, -(-round(x) // stride) * stride)

    return up(width * scale), up(height * scale)


# Split a frame's tiles into equal batches instead of full batches plus a short last one.
# None (default): only from a cap of EVEN_SPLIT_MIN_BATCH up (see EASI._batch_size); True or
# False forces it on or off at every cap (the benchmark harness sets it to compare the two).
EVEN_BATCH_SPLIT: bool | None = None
# Flat detections and the fused uint8 cast (bit-exact with the older paths). Internal: the
# benchmark harness turns both off (--easi-host-path old) to time the old host path against them.
FLAT_DETECTIONS = True  # use a detector's detect_flat
FUSED_UINT8_CAST = True  # one-kernel uint8 -> float tile cast on CUDA
EVEN_SPLIT_MIN_BATCH = 32


def _batch_for(num_tiles: int, cap: int) -> int:
    """Tiles per detector call for a frame of ``num_tiles`` at batch cap ``cap``."""
    even = cap >= EVEN_SPLIT_MIN_BATCH if EVEN_BATCH_SPLIT is None else EVEN_BATCH_SPLIT
    return even_batch_size(num_tiles, cap) if even else max(1, cap)


def even_batch_size(num_tiles: int, cap: int) -> int:
    """Batch size that splits ``num_tiles`` into the fewest batches of at most ``cap`` tiles,
    as equal as possible: ``n = ceil(num_tiles / cap)`` batches of ``ceil(num_tiles / n)``."""
    cap = max(1, cap)
    num_batches = max(1, math.ceil(num_tiles / cap))
    return max(1, math.ceil(num_tiles / num_batches))


def _single_image(image: torch.Tensor) -> torch.Tensor:
    """``image`` as ``[3, H, W]``; accepts ``[1, 3, H, W]``."""
    if image.ndim == 4:
        if image.shape[0] != 1:
            raise ValueError(f"predict() takes one image; got a batch of {image.shape[0]}")
        image = image[0]
    if image.ndim != 3 or image.shape[0] != 3:
        raise ValueError(f"expected [3, H, W] or [1, 3, H, W], got {tuple(image.shape)}")
    return image


@contextmanager
def _eager(detector: TorchDetector):
    """Turn off a detector's ``compile`` option (adapters that have one) for the block."""
    adapter: Any = detector
    previous = getattr(adapter, "compile", None)
    if previous is None or previous is False:
        yield
        return
    adapter.compile = False
    try:
        yield
    finally:
        adapter.compile = previous


@contextmanager
def _single_thread():
    """Temporarily run CPU PyTorch fusion ops on one thread to avoid pool wake-up overhead."""
    previous = torch.get_num_threads()
    if previous == 1:
        yield
        return
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def _to_unit(tiles: torch.Tensor, dtype: torch.dtype | None) -> torch.Tensor:
    """Convert uint8 tiles to ``dtype`` (default float32) in ``[0, 1]``."""
    dtype = dtype or torch.float32
    if not FUSED_UINT8_CAST or tiles.device.type != "cuda":
        return tiles.to(dtype).div_(255)
    return torch.div(tiles, 255, out=torch.empty_like(tiles, dtype=dtype))


def _unmirror(boxes: torch.Tensor, tile_width: int) -> torch.Tensor:
    """Map xyxy boxes found on a left-right mirrored tile back to the tile."""
    boxes = boxes.reshape(-1, 4)
    return torch.stack(
        [tile_width - boxes[:, 2], boxes[:, 1], tile_width - boxes[:, 0], boxes[:, 3]], dim=1
    )


def _stage_of(timer: StageTimer | None) -> Stage:
    """The timer's ``stage`` context, or a no-op one without a timer."""
    return timer.stage if timer is not None else _no_stage


def _no_stage(name: str) -> nullcontext:
    return nullcontext()


def _call_flat(detector, batch: torch.Tensor):
    """``detector.detect_flat(batch)``, checked like :func:`_call_detector`."""
    prediction = detector.detect_flat(batch)
    if len(prediction) != 4:
        raise ValueError("detect_flat must return (boxes, scores, labels, tile)")
    return prediction


def _call_detector(detector: TorchDetector, batch: torch.Tensor):
    predictions = detector(batch)
    if len(predictions) != batch.shape[0]:
        raise ValueError(
            f"detector returned {len(predictions)} results for a batch of {batch.shape[0]}"
        )
    return predictions
