"""Speed benchmark: easi vs obss/sahi vs supervision.InferenceSlicer.

    python benchmarks/speed.py --image frame.jpg --models yolo11n.pt rtdetr:rtdetr-l.pt \\
        torchvision:fasterrcnn_resnet50_fpn_v2 hf:PekingU/rtdetr_r50vd \\
        --resolutions 1080p 4k 8k --slice 640 --batch 8 --repeats 10

Model specs are described in ``benchmarks/common.py`` (Ultralytics YOLO and RT-DETR,
torchvision detection models, Hugging Face Transformers detectors).

For each model × resolution, the image is resized to that resolution (or, with ``--frame-dir``,
that resolution's own frame is used as is) and every method
runs the same weights, tiles (size, overlap), confidence threshold and network input
size, without a full-frame pass (``--full-frame`` adds one to easi and sahi; supervision
has none) and without test-time augmentation (``--flip-tta``, easi only). Methods:

* ``easi[vram]``: frame already on the device (e.g. decoded by NVDEC).
* ``easi[host]``: frame starts as a NumPy array; upload included.
* ``easi[pinned]`` (CUDA only, harness study): the frame already sits in page-locked host
  memory (as if the decoder wrote into it) and goes up with one asynchronous copy: the best
  case for host frames, which the library's own upload does not take today.
* ``easi[registered]`` (CUDA only): ``easi[host]`` with the frame's array page-locked once
  by ``easi.register_frame_buffer`` before the timing (register once: a video reader
  that decodes every frame into the same buffer); skipped with a note where CUDA refuses.
* ``sahi``: ``get_sliced_prediction`` with ``batch_size``; its postprocess backend is
  recorded in the environment block.
* ``supervision``: ``InferenceSlicer`` with a batched callback and NMS merging.
* ``ultralytics-tile``: Ultralytics' own tiled inference, ``predict(tile=...)`` (ultralytics
  >= 8.4.204; Ultralytics models at overlap 0.2 only, its fixed window overlap), from a NumPy
  frame like obss/sahi and supervision. Skipped (with a note) where it cannot run.

Reported per method: median / p95 latency (synchronized wall time), FPS = 1 / median, the
number of output boxes, peak CUDA memory, and a per-stage breakdown. easi stages come
from :class:`easi.StageTimer` on separate timed runs (CUDA events on CUDA); sahi stages
are its own ``durations_in_seconds``. Results go to ``--out`` as JSON and Markdown together
with the hardware and package versions, so a published number can be traced to its run.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

import easi.core as easi_core  # noqa: E402
import easi.image as easi_image  # noqa: E402
from easi import EASI, StageTimer, load_image  # noqa: E402
from easi.grid import calculate_slice_grid  # noqa: E402
from easi.image import default_device, register_frame_buffer  # noqa: E402
from easi.profiling import synchronize  # noqa: E402


def _measure(fn, device: torch.device, warmup: int, repeats: int) -> tuple[list[float], Any]:
    result = None
    for _ in range(warmup):
        result = fn()
    synchronize(device)
    # Peak memory is for the timed frames only: warm-up (cuDNN autotune, CUDA-graph capture,
    # first-call buffers) must not inflate any MB column. The reset keeps the resident
    # allocations as the new floor, so the peak still includes the model and frame.
    _peak_memory_reset(device)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = fn()
        synchronize(device)
        times.append((time.perf_counter() - start) * 1000)
    return times, result


def _summary(times_ms: list[float]) -> dict[str, float]:
    ordered = sorted(times_ms)
    p95 = ordered[min(len(ordered) - 1, round(0.95 * (len(ordered) - 1)))]
    median = statistics.median(ordered)
    return {"median_ms": median, "p95_ms": p95, "fps": 1000 / median}


def _peak_memory_reset(device: torch.device) -> None:
    if device.type == "cuda":
        # Resetting stats before anything has touched CUDA raises "Invalid device argument"
        # (e.g. a sahi-only run, whose model is moved to the GPU later).
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(device)


def _peak_memory_mb(device: torch.device) -> float | None:
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / 2**20
    return None


class FullPassEASI(EASI):
    """EASI whose full-frame pass runs at its own size, square or shape-keeping (timing study).

    The library's pass letterboxes the whole frame into one *tile* (``slice_size``). This runs
    it at ``size`` instead, either padded to a ``size`` x ``size`` square or keeping the frame's
    shape (longer side ``size``, shorter side rounded up to the stride, as
    ``fullpass_cache.py --rect`` does), on ``full_detector``: the tiles' own adapter (the
    library's way: a compiled network pads the 1-image pass to the tiles' batch), or a second
    adapter (its own compiled graph at batch 1, or eager). The letterbox is timed as its own
    ``full_letterbox`` stage inside ``full_frame``. Benchmark-only: the tiles, the merge and
    everything else are the library's.
    """

    def __init__(self, *args: Any, full_size: int, rect: bool, full_detector: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.full_size, self.rect, self.full_detector = full_size, rect, full_detector
        self._timer: StageTimer | None = None

    def predict_raw(self, image: torch.Tensor, detector: Any, timer: StageTimer | None = None):
        self._timer = timer
        try:
            return super().predict_raw(image, detector, timer)
        finally:
            self._timer = None

    def _letterbox(self, image: torch.Tensor) -> tuple[torch.Tensor, float]:
        if self._timer is None:
            return super()._letterbox(image)
        with self._timer.stage("full_letterbox"):
            return super()._letterbox(image)

    def _full_frame(self, image: torch.Tensor, detector: Any) -> Any:
        height, width = image.shape[-2:]
        size = (common.rect_input((height, width), self.full_size) if self.rect
                else (self.full_size, self.full_size))  # fmt: skip
        tile = (self.slice_width, self.slice_height)
        self.slice_width, self.slice_height = size  # only _letterbox reads them for this pass
        try:
            return super()._full_frame(image, self.full_detector)
        finally:
            self.slice_width, self.slice_height = tile


def apply_easi_switches(
    pinned_upload: bool | None = None,
    even_batches: bool | None = None,
    auto_batch_max: int | None = None,
    registered_upload: bool | None = None,
) -> None:
    """Set easi's internal speed switches for one harness process (A/B and batch steps).

    ``pinned_upload``: host frames go to CUDA through a pinned staging buffer
    (``easi.image.PINNED_UPLOAD``). ``even_batches``: a frame's tiles are split into equal
    batches instead of full batches plus a short last one, which a compiled network pads to
    the cap (``easi.core.EVEN_BATCH_SPLIT``). Both are off by default;
    ``None`` leaves the library's default. ``auto_batch_max``: the largest batch
    ``batch_size="auto"`` may pick (``EASI.AUTO_BATCH_MAX``). ``registered_upload``: host
    frames page-locked in place for the copy (``easi.image.REGISTERED_UPLOAD``; off
    by default). Process-wide; only easi uses them.
    """
    for module, name, value in ((easi_image, "PINNED_UPLOAD", pinned_upload),
                                (easi_core, "EVEN_BATCH_SPLIT", even_batches),
                                (easi_image, "REGISTERED_UPLOAD", registered_upload)):  # fmt: skip
        if value is None:
            continue
        if not hasattr(module, name):  # an older library: the switch would silently do nothing
            raise RuntimeError(f"{module.__name__}.{name} missing: this harness needs a newer easi")
        setattr(module, name, value)
    if auto_batch_max is not None:
        EASI.AUTO_BATCH_MAX = auto_batch_max


def easi_switch_states() -> dict[str, Any]:
    """The switches as this process runs them (stored in every report's config)."""
    return {"easi_pinned_upload": getattr(easi_image, "PINNED_UPLOAD", None),
            "easi_registered_upload": getattr(easi_image, "REGISTERED_UPLOAD", None),
            "easi_even_batch_split": getattr(easi_core, "EVEN_BATCH_SPLIT", None),
            "easi_auto_batch_max": EASI.AUTO_BATCH_MAX}  # fmt: skip


def _zoom_tiles(engine: EASI, image: torch.Tensor, adapter: Any) -> dict[str, int]:
    """With ``zoom_size``: ``{"tiles": grid tiles, "zoom_tiles": tiles zoomed}`` for one
    untimed run on the frame (selective zoom depends on what the first pass finds)."""
    if getattr(engine, "zoom_size", None) is None:
        return {}
    _, height, width = image.shape[-3:]
    grid = calculate_slice_grid(width, height, engine.slice_width, engine.slice_height,
                                engine.overlap_width, engine.overlap_height)  # fmt: skip
    _, windows, _ = engine.predict_raw(image, adapter)
    return {"tiles": len(grid), "zoom_tiles": windows.shape[0] - len(grid)}


def _batch_used(engine: EASI) -> int | None:
    """The batch cap the engine ran with: ``batch_size``, or what ``"auto"`` picked (largest
    over the tile sizes it probed), lowered by an out-of-memory fallback if one happened."""
    if engine.batch_size != "auto":
        cap: int | None = int(engine.batch_size)
    else:
        cap = max(engine._auto_batch.values(), default=None)
    if cap is not None and engine._oom_limit is not None:
        cap = min(cap, engine._oom_limit)
    return cap


def run_case(
    model: common.BenchModel,
    image_rgb: np.ndarray,
    device: torch.device,
    methods: list[str],
    slice_size: int,
    overlap: float,
    batch_size: int,
    conf: float,
    imgsz: int,
    warmup: int,
    repeats: int,
    easi_batch: int | str | None = None,
    full_frame: bool = False,
    flip_tta: bool = False,
    sv_threads: int = 0,
    full_pass: dict[str, Any] | None = None,
    full_frame_size: int | None = None,
    multi_label: bool = False,
    zoom_size: int | None = None,
) -> list[dict[str, Any]]:
    """Benchmark every method on one image; returns one row per method. ``sv_threads`` > 0
    adds a ``supervision[threads<N>]`` row: the same slicer with ``thread_workers=N``.
    ``full_pass`` (``{"size": int, "rect": bool, "mode": "shared" | "own" | "eager"}``, with
    ``full_frame``) sets easi's full-frame pass size, shape and network (``shared``: the
    tiles' adapter, as the library does; ``own``: a second adapter, compiled for its own
    shape; ``eager``: a second adapter, never compiled); the other libraries' passes stay at
    the tile size. ``full_frame_size`` is the library's own accuracy mode,
    ``EASI(full_frame_size=N)`` (shape-keeping pass, eager; the pass-size
    sweep). ``multi_label`` turns on the easi adapter's multi-label decode (Ultralytics YOLO).
    ``zoom_size`` is ``EASI(zoom_size=N)`` (selective zoom); easi rows then record
    ``zoom_tiles``, the tiles the last frame zoomed (out of ``tiles``).
    easi rows also record ``batch_used`` (the batch cap it ran with, after an
    out-of-memory fallback) and ``oom_limit`` (``None`` unless a batch ran out of memory)."""
    rows = []
    image_bgr = np.ascontiguousarray(image_rgb[..., ::-1])

    if any(m.startswith("easi") for m in methods):
        adapter = model.easi_detector(conf, imgsz)
        if multi_label:
            if not hasattr(adapter, "multi_label"):
                raise ValueError(f"{model.display}: no multi_label decode")
            adapter.multi_label = True
        settings = dict(
            slice_size=slice_size, overlap_ratio=overlap,
            batch_size=easi_batch if easi_batch is not None else batch_size,
            fusion_mode="seam_wbf", full_frame_pass=full_frame, flip_tta=flip_tta,
        )  # fmt: skip
        if full_frame_size is not None:
            settings["full_frame_size"] = full_frame_size
        if zoom_size is not None:
            settings["zoom_size"] = zoom_size
        if full_pass:
            mode = full_pass.get("mode", "own")
            if mode == "shared":
                if full_pass["size"] != slice_size or full_pass["rect"]:
                    raise ValueError("the shared full pass runs at the tile size, square")
                full_detector = adapter
            else:
                full_detector = model.easi_detector(conf, full_pass["size"])
                if mode == "eager":
                    if not hasattr(full_detector, "compile"):
                        raise ValueError(f"{model.display}: no compile option to turn off")
                    full_detector.compile = False
            engine = FullPassEASI(**settings, full_size=full_pass["size"], rect=full_pass["rect"],
                                  full_detector=full_detector)  # fmt: skip
        else:
            engine = EASI(**settings)
        vram_image = load_image(image_rgb, device)
        pinned_hwc = None
        if "easi[pinned]" in methods:
            if device.type == "cuda":
                pinned_hwc = torch.from_numpy(np.ascontiguousarray(image_rgb)).pin_memory()
            else:
                print(f"note: easi[pinned] skipped on {device.type}: CUDA only", flush=True)
        registration = None
        if "easi[registered]" in methods:
            reg_frame = np.ascontiguousarray(image_rgb).copy()  # the reader's reused buffer
            registration = register_frame_buffer(reg_frame, device)
            if not registration.registered:
                print(f"note: easi[registered] skipped: {registration.reason}", flush=True)
                registration = None
        for method in ("easi[vram]", "easi[host]", "easi[pinned]", "easi[registered]"):
            if method not in methods or (method == "easi[pinned]" and pinned_hwc is None):
                continue
            if method == "easi[registered]" and registration is None:
                continue
            if method == "easi[vram]":

                def fn(timer=None):
                    return engine.predict(vram_image, adapter, timer=timer)
            elif method == "easi[pinned]":
                # One asynchronous copy from the page-locked frame, then HWC -> CHW on the GPU
                # (what easi.load_image does after its upload): no staging copy on the host.
                def fn(timer=None):
                    if timer is None:
                        tensor = pinned_hwc.to(device, non_blocking=True).permute(2, 0, 1)
                        return engine.predict(tensor, adapter)
                    with timer.stage("upload"):
                        tensor = pinned_hwc.to(device, non_blocking=True).permute(2, 0, 1)
                    return engine.predict(tensor, adapter, timer=timer)
            else:
                host = reg_frame if method == "easi[registered]" else image_rgb

                def fn(timer=None, host=host):
                    if timer is None:
                        return engine.predict(load_image(host, device), adapter)
                    with timer.stage("upload"):
                        tensor = load_image(host, device)
                    return engine.predict(tensor, adapter, timer=timer)

            _peak_memory_reset(device)
            times, det = _measure(fn, device, warmup, repeats)
            timer = StageTimer(device)
            for _ in range(repeats):
                fn(timer)
            stages = {k: v / repeats for k, v in timer.totals_ms().items()}
            net = getattr(adapter, "_net", None) or getattr(adapter, "model", None)
            rows.append({"method": method, **_summary(times), "boxes": len(det),
                         "precision": common.run_precision(net, getattr(adapter, "half", False)
                                                           and model.family != "ultralytics"),
                         "peak_mem_mb": _peak_memory_mb(device), "stages_ms": stages,
                         "batch_used": _batch_used(engine),
                         "oom_limit": engine._oom_limit,
                         **_zoom_tiles(engine, vram_image, adapter)})  # fmt: skip
        if registration is not None:
            registration.unregister()

    if "sahi" in methods:
        from sahi.predict import get_sliced_prediction

        sahi_model = model.sahi_model(conf, device, imgsz)
        durations: list[dict[str, float]] = []

        def fn():
            result = get_sliced_prediction(
                image_rgb, sahi_model, slice_height=slice_size, slice_width=slice_size,
                overlap_height_ratio=overlap, overlap_width_ratio=overlap,
                perform_standard_pred=full_frame, batch_size=batch_size, verbose=0,
                force_postprocess_type=True,
            )  # fmt: skip
            durations.append(result.durations_in_seconds)
            return result

        _peak_memory_reset(device)
        times, result = _measure(fn, device, warmup, repeats)
        timed = durations[-repeats:]
        stages = {k: 1000 * statistics.mean(d[k] for d in timed) for k in timed[0]}
        rows.append({"method": "sahi", **_summary(times),
                     "precision": common.run_precision(sahi_model.model, model.half
                                                       and model.family != "ultralytics"),
                     "boxes": len(result.object_prediction_list),
                     "peak_mem_mb": _peak_memory_mb(device), "stages_ms": stages})  # fmt: skip

    if "supervision" in methods:
        for method, threads in [("supervision", 1),
                                *([(f"supervision[threads{sv_threads}]", sv_threads)]
                                  if sv_threads else [])]:  # fmt: skip
            slicer = common.supervision_slicer(
                model, conf, device, imgsz, slice_size, overlap, batch_size,
                thread_workers=threads,
            )  # fmt: skip
            _peak_memory_reset(device)
            times, det = _measure(lambda s=slicer: s(image_bgr), device, warmup, repeats)
            rows.append({"method": method, **_summary(times), "boxes": len(det),
                         "precision": common.run_precision(slicer.callback.model, model.half
                                                           and model.family != "ultralytics"),
                         "peak_mem_mb": _peak_memory_mb(device), "stages_ms": {}})  # fmt: skip
    if "ultralytics-tile" in methods:
        try:
            if overlap != 0.2:
                raise NotImplementedError(f"its windows overlap 20%, not {overlap}")
            tiled = model.tile_predictor(conf, device, imgsz, slice_size, batch_size)
            _peak_memory_reset(device)
            times, det = _measure(lambda: tiled(image_bgr), device, warmup, repeats)
            rows.append({"method": "ultralytics-tile", **_summary(times), "boxes": len(det[0]),
                         "precision": common.run_precision(tiled.model),
                         "peak_mem_mb": _peak_memory_mb(device), "stages_ms": {}})  # fmt: skip
        except NotImplementedError as exc:
            print(f"note: ultralytics-tile skipped for {model.display}: {exc}", flush=True)
        except Exception as exc:  # if one library fails, keep the other rows
            print(f"WARNING: ultralytics-tile failed for {model.display}: {exc!r}", flush=True)
    return rows


def to_markdown(results: list[dict[str, Any]]) -> str:
    lines = [
        "| model | resolution | method | median ms | p95 ms | FPS | speedup vs sahi | boxes "
        "| peak MB | stages (ms) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for case in results:
        sahi_ms = next((r["median_ms"] for r in case["rows"] if r["method"] == "sahi"), None)
        for r in case["rows"]:
            speedup = f"{sahi_ms / r['median_ms']:.2f}×" if sahi_ms else "–"
            mem = f"{r['peak_mem_mb']:.0f}" if r["peak_mem_mb"] is not None else "–"
            stages = ", ".join(f"{k} {v:.1f}" for k, v in r["stages_ms"].items()) or "–"
            lines.append(
                f"| {case['model']} | {case['resolution']} | {r['method']} | "
                f"{r['median_ms']:.1f} | {r['p95_ms']:.1f} | {r['fps']:.2f} | {speedup} | "
                f"{r['boxes']} | {mem} | {stages} |"
            )
    return "\n".join(lines)


def frame_for(folder: Path, name: str, width: int, height: int) -> np.ndarray:
    """``<folder>/<name>.jpg`` as RGB; it must be exactly ``width`` x ``height``."""
    path = folder / f"{name}.jpg"
    if not path.is_file():
        raise SystemExit(f"--frame-dir: {path} missing")
    with Image.open(path) as im:
        if im.size != (width, height):
            raise SystemExit(f"--frame-dir: {path} is {im.size[0]}x{im.size[1]}, "
                             f"not {width}x{height}")  # fmt: skip
        return np.asarray(im.convert("RGB"))


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    frames = parser.add_mutually_exclusive_group(required=True)
    frames.add_argument("--image", type=Path, help="one photo, resized to every resolution")
    frames.add_argument(
        "--frame-dir", type=Path,
        help="one frame per resolution, <dir>/<name>.jpg at exactly that size (no resize), "
        "e.g. from benchmarks/zoom_frames.py",
    )  # fmt: skip
    parser.add_argument("--models", nargs="+", default=["yolo11n.pt"])
    parser.add_argument("--resolutions", nargs="+", default=["1080p", "4k"])
    parser.add_argument(
        "--methods", nargs="+",
        default=["easi[vram]", "easi[host]", "sahi", "supervision", "ultralytics-tile"],
    )  # fmt: skip
    parser.add_argument("--slice", type=int, default=640)
    parser.add_argument("--overlap", type=float, default=0.2)
    parser.add_argument("--batch", type=int, default=8, help="tiles per call, every library")
    parser.add_argument(
        "--easi-batch",
        default=None,
        help="override for easi only: an int or 'auto' (default: --batch)",
    )
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640, help="Ultralytics models only")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--channels-last", nargs="?", const="on", default="auto", choices=["auto", "on", "off"],
        help="easi's Ultralytics adapter in channels_last memory format: auto (library default: "
        "on for CUDA FP16), on (also the bare flag) or off",
    )  # fmt: skip
    parser.add_argument(
        "--easi-compile",
        choices=["auto", "off"],
        default="auto",
        help="CUDA graphs for easi's Ultralytics adapter (default auto)",
    )
    parser.add_argument(
        "--cudnn-benchmark",
        action="store_true",
        help="torch.backends.cudnn.benchmark = True (process-wide: every library)",
    )
    parser.add_argument(
        "--full-frame",
        action="store_true",
        help="accuracy mode: whole-image pass in easi and sahi",
    )
    parser.add_argument(
        "--full-frame-size", type=int, default=None,
        help="easi's full-frame pass at this network input size (needs --full-frame; "
        "Ultralytics models; default: the tile size)",
    )  # fmt: skip
    parser.add_argument(
        "--full-frame-mode", choices=["shared", "own", "eager"], default=None,
        help="network of easi's full-frame pass (needs --full-frame): shared = the tiles' "
        "adapter, as the library does (a compiled network pads the pass to the tiles' batch); "
        "own = a second adapter compiled for its own shape; eager = a second adapter, never "
        "compiled. Default: the library's pass, or own with --full-frame-size / -rect",
    )  # fmt: skip
    parser.add_argument(
        "--easi-full-size", type=int, default=None,
        help="easi only: the library's accuracy mode EASI(full_frame_size=N), a shape-keeping "
        "whole-image pass at network input N (Ultralytics models). Not with --full-frame",
    )  # fmt: skip
    parser.add_argument(
        "--easi-multi-label", action="store_true",
        help="easi only: the adapter's multi_label decode (every class above conf per box; "
        "Ultralytics YOLO models)",
    )  # fmt: skip
    parser.add_argument(
        "--easi-zoom-size", type=int, default=None,
        help="easi only: selective zoom EASI(zoom_size=N): tiles whose first pass finds >= 10 "
        "small boxes run again at network input N",
    )  # fmt: skip
    parser.add_argument(
        "--gpu-mem-fraction", type=float, default=None,
        help="CUDA only: cap this process's GPU memory at this fraction "
        "(torch.cuda.set_per_process_memory_fraction), e.g. 0.5 on a 24 GB card to recheck "
        "easi's out-of-memory fallback as a 12 GB card would hit it",
    )  # fmt: skip
    parser.add_argument(
        "--easi-auto-max", type=int, default=None,
        help="largest batch easi's batch_size='auto' may pick (EASI.AUTO_BATCH_MAX; harness "
        "switch for the batch study)",
    )  # fmt: skip
    parser.add_argument(
        "--full-frame-rect", action="store_true",
        help="easi's full-frame pass keeps the frame's shape (longer side --full-frame-size) "
        "instead of padding to a square",
    )  # fmt: skip
    pinned = parser.add_mutually_exclusive_group()
    pinned.add_argument(
        "--pinned-upload", dest="pinned_upload", action="store_const", const=True, default=None,
        help="A/B: host frames go up through a pinned staging buffer (off by default)",
    )  # fmt: skip
    pinned.add_argument(
        "--no-pinned-upload", dest="pinned_upload", action="store_const", const=False,
        help="host frames take the plain copy to the GPU (the default)",
    )  # fmt: skip
    registered = parser.add_mutually_exclusive_group()
    registered.add_argument(
        "--registered-upload", dest="registered_upload", action="store_const", const=True,
        default=None, help="A/B: host frames page-locked in place for the copy",
    )  # fmt: skip
    registered.add_argument(
        "--no-registered-upload", dest="registered_upload", action="store_const", const=False,
        help="host frames take the plain copy (the default)",
    )  # fmt: skip
    split = parser.add_mutually_exclusive_group()
    split.add_argument(
        "--even-batch-split", dest="even_batch_split", action="store_const", const=True,
        default=None, help="A/B: a frame's tiles in equal batches",
    )  # fmt: skip
    split.add_argument(
        "--fixed-batch-split", dest="even_batch_split", action="store_const", const=False,
        help="tiles split at the batch cap, short last batch",
    )  # fmt: skip
    parser.add_argument(
        "--flip-tta",
        action="store_true",
        help="accuracy mode: easi flip test-time augmentation",
    )
    parser.add_argument(
        "--half",
        action="store_true",
        help="FP16 for every library (Ultralytics: half; torchvision/Hugging Face: FP16 autocast)",
    )
    parser.add_argument(
        "--sahi-backend", choices=["auto", "numpy", "numba", "torchvision"], default=None,
        help="sahi postprocess backend (default: sahi's own choice)",
    )  # fmt: skip
    parser.add_argument(
        "--sv-threads", type=int, default=0,
        help="also time supervision with thread_workers=N (an extra row; 0 = off)",
    )  # fmt: skip
    parser.add_argument(
        "--require-precision", default=None,
        help="fail unless every row ran in this dtype (e.g. float16): proves --half reached "
        "every library's own predict()",
    )  # fmt: skip
    parser.add_argument(
        "--tag", default=None,
        help="free label stored in the report's config (the runner's A/B and full-pass steps)",
    )  # fmt: skip
    common.add_network_switches(parser)
    parser.add_argument("--out", type=Path, default=common.REPO / "benchmarks" / "results")
    args = parser.parse_args(argv)
    torch.backends.cudnn.benchmark = args.cudnn_benchmark
    apply_easi_switches(args.pinned_upload, args.even_batch_split, args.easi_auto_max,
                        args.registered_upload)  # fmt: skip
    switches = {**easi_switch_states(), **common.apply_network_switches(args)}
    pass_options = args.full_frame_size or args.full_frame_rect or args.full_frame_mode
    if pass_options and not args.full_frame:
        raise SystemExit("--full-frame-size / -rect / -mode need --full-frame")
    if args.easi_full_size is not None and (args.full_frame or pass_options):
        raise SystemExit("--easi-full-size is the library's pass: not with --full-frame*")
    full_pass = None
    if pass_options:
        full_pass = {"size": args.full_frame_size or args.slice, "rect": args.full_frame_rect,
                     "mode": args.full_frame_mode or "own"}  # fmt: skip
    ts_batch = args.easi_batch
    if ts_batch is not None and ts_batch != "auto":
        ts_batch = int(ts_batch)

    device = torch.device(args.device) if args.device else default_device()
    if args.gpu_mem_fraction is not None:
        if device.type != "cuda":
            raise SystemExit("--gpu-mem-fraction: CUDA only")
        torch.cuda.set_per_process_memory_fraction(args.gpu_mem_fraction, device)
    if args.sahi_backend:
        from sahi.postprocess.backends import set_postprocess_backend

        set_postprocess_backend(args.sahi_backend)
    source = Image.open(args.image).convert("RGB") if args.image else None
    print("\n".join(to_markdown([]).splitlines()[:2]))
    results = []
    for model_name in args.models:
        model = common.load_model(model_name, device, half=args.half)
        if hasattr(model, "channels_last"):
            model.channels_last = common.CHANNELS_LAST[args.channels_last]
        if hasattr(model, "compile"):
            model.compile = False if args.easi_compile == "off" else "auto"
        no_size = not getattr(model, "uses_imgsz", False)
        if args.easi_full_size is not None and no_size:
            raise SystemExit(f"--easi-full-size: {model.display} has no network input size")
        if full_pass and full_pass["mode"] != "shared" and no_size:
            raise SystemExit(f"--full-frame-size / --full-frame-rect: {model.display} has no "
                             "network input size to set")  # fmt: skip
        for spec in args.resolutions:
            name, width, height = common.parse_resolution(spec)
            image = frame_for(args.frame_dir, name, width, height) if source is None else (
                np.asarray(source.resize((width, height), Image.Resampling.LANCZOS))
            )  # fmt: skip
            rows = run_case(
                model, image, device, args.methods, args.slice, args.overlap, args.batch,
                args.conf, args.imgsz, args.warmup, args.repeats, ts_batch,
                args.full_frame, args.flip_tta, args.sv_threads, full_pass, args.easi_full_size,
                args.easi_multi_label, args.easi_zoom_size,
            )  # fmt: skip
            results.append({"model": model.display, "family": model.family, "spec": model_name,
                            "resolution": name, "width": width, "height": height,
                            "rows": rows})  # fmt: skip
            print("\n".join(to_markdown(results[-1:]).splitlines()[2:]), flush=True)

    report = {
        "benchmark": "speed",
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": common.environment(device),
        "config": {
            **{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
            **switches,
        },
        "results": results,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"speed-{device.type}-{report['timestamp'].replace(':', '')}"
    (args.out / f"{stem}.json").write_text(json.dumps(report, indent=2))
    env = report["environment"]
    header = (
        f"Device: {env.get('gpu') or env['cpu']} ({env['device']}), torch {env['torch']}, "
        f"easi {env['easi_commit']}, sahi {env['sahi']} "
        f"(postprocess: {env['sahi_postprocess_backend']}), supervision {env['supervision']}, "
        f"ultralytics {env['ultralytics']}. Slice {args.slice}, overlap {args.overlap}, "
        f"batch {args.batch} (easi {ts_batch or args.batch}), conf {args.conf}, "
        f"imgsz {args.imgsz}, fp16 {args.half}, channels_last {args.channels_last}, "
        f"cudnn.benchmark {args.cudnn_benchmark}, easi compile {args.easi_compile}, "
        f"full-frame pass {args.full_frame}"
        + (
            f" ({'rect' if full_pass['rect'] else 'square'} {full_pass['size']})"
            if full_pass
            else ""
        )
        + (f", pass network {full_pass['mode']}" if full_pass else "")
        + (f", easi full_frame_size {args.easi_full_size}" if args.easi_full_size else "")
        + (", easi multi_label" if args.easi_multi_label else "")
        + (f", easi zoom_size {args.easi_zoom_size}" if args.easi_zoom_size else "")
        + (f", GPU memory capped at {args.gpu_mem_fraction:g}" if args.gpu_mem_fraction else "")
        + f", easi flip TTA {args.flip_tta}, "
        f"pinned upload {switches['easi_pinned_upload']}, "
        f"registered upload {switches['easi_registered_upload']}, "
        f"even batch split {switches['easi_even_batch_split']}, "
        + (f"auto batch cap {args.easi_auto_max}, " if args.easi_auto_max else "")
        + f"{args.repeats} timed runs after {args.warmup} warm-up.\n\n"
    )
    (args.out / f"{stem}.md").write_text(header + to_markdown(results) + "\n")
    print(f"\nWrote {args.out / stem}.json and .md")
    if args.require_precision:
        wrong = [f"{res['model']} {r['method']}: {r.get('precision')}" for res in results
                 for r in res["rows"] if r.get("precision") != args.require_precision]  # fmt: skip
        if wrong:
            raise SystemExit(f"not {args.require_precision}: {', '.join(wrong)}")
        print(f"precision: every row ran in {args.require_precision}")
    return report


if __name__ == "__main__":
    main()
