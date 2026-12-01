"""Shared helpers for the benchmark harnesses: environment capture and method setup.

Every method gets a deep copy of the *same* Ultralytics model object, so all of them run
identical weights (even for randomly initialised ``*.yaml`` models) at the same confidence
threshold, network input size, and device.
"""

from __future__ import annotations

import copy
import os
import platform
import subprocess
import urllib.request
import zipfile
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent

RESOLUTIONS = {"720p": (1280, 720), "1080p": (1920, 1080), "4k": (3840, 2160), "8k": (7680, 4320)}


def parse_resolution(text: str) -> tuple[str, int, int]:
    """``"4k"`` or ``"2048x1536"`` → ``(name, width, height)``."""
    key = text.lower()
    if key in RESOLUTIONS:
        return (key, *RESOLUTIONS[key])
    width, height = (int(v) for v in key.split("x"))
    return (key, width, height)


def rect_input(hw: tuple[int, int], size: int, stride: int = 32) -> tuple[int, int]:
    """``(width, height)`` of a shape-keeping full-pass input: longer side ``size``, shorter
    side scaled the same way and rounded up to ``stride``."""
    height, width = hw
    scale = size / max(height, width)

    def up(x: float) -> int:
        return -(-round(x) // stride) * stride

    return up(width * scale), up(height * scale)


def _version(package: str) -> str | None:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def _run(cmd: list[str]) -> str | None:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return None


def git_commit() -> str | None:
    commit = _run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"])
    if commit is None:
        return None
    dirty = _run(["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no"])
    return commit.strip() + ("-dirty" if dirty else "")


def _cpu_quota() -> float | None:
    """Effective CPUs from the cgroup quota (rented containers often get fewer than visible)."""
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]
        return None if quota == "max" else int(quota) / int(period)
    except (OSError, ValueError):
        pass
    try:
        quota = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
        period = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
        return None if quota <= 0 else quota / period
    except (OSError, ValueError):
        return None


def environment(device: torch.device) -> dict[str, Any]:
    """Hardware and software versions to store next to every result."""
    env: dict[str, Any] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu": platform.processor() or platform.machine(),
        "device": str(device),
        "torch": torch.__version__,
        "torchvision": _version("torchvision"),
        "numpy": np.__version__,
        "easi": _version("easi-cv"),
        "easi_commit": git_commit(),
        "ultralytics": _version("ultralytics"),
        "sahi": _version("sahi"),
        "supervision": _version("supervision"),
        "cpu_count": os.cpu_count(),
        "cpu_quota": _cpu_quota(),
        "vast_instance": os.environ.get("VAST_CONTAINERLABEL"),
    }
    if platform.system() == "Darwin":
        brand = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
        env["cpu"] = brand.strip() if brand else env["cpu"]
        if device.type == "mps":
            env["gpu"] = f"{env['cpu']} GPU (MPS)"
        # Battery power and Low Power Mode throttle Apple GPUs.
        batt = _run(["pmset", "-g", "batt"])
        env["power_source"] = batt.split("'")[1] if batt and "'" in batt else None
        settings = _run(["pmset", "-g"]) or ""
        env["low_power_mode"] = any(
            line.split()[:2] == ["lowpowermode", "1"] for line in settings.splitlines()
        )
    if device.type == "cuda":
        env["gpu"] = torch.cuda.get_device_name(device)
        env["gpu_memory_mb"] = torch.cuda.get_device_properties(device).total_memory / 2**20
        env["cuda"] = torch.version.cuda
        env["hip"] = getattr(torch.version, "hip", None)  # ROCm (AMD) builds
        env["cudnn"] = torch.backends.cudnn.version()
        fields = "driver_version,pcie.link.gen.current,pcie.link.width.current,power.limit"
        smi = _run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader"])
        values = [v.strip() for v in smi.splitlines()[0].split(",")] if smi else []
        env.update(zip(["driver", "pcie_gen", "pcie_width", "power_limit"], values, strict=False))
    try:
        from sahi.postprocess.backends import resolve_backend

        env["sahi_postprocess_backend"] = resolve_backend()
    except ImportError:
        env["sahi_postprocess_backend"] = None
    return env


# --------------------------------------------------------------------------- model families
#
# A model spec names the family and the weights:
#   yolo11n.pt | ultralytics:yolo11n.pt   Ultralytics YOLO (also *.yaml for random weights)
#   rtdetr:rtdetr-l.pt                    Ultralytics RT-DETR
#   torchvision:fasterrcnn_resnet50_fpn_v2 | retinanet_resnet50_fpn_v2 | fcos_resnet50_fpn
#   hf:PekingU/rtdetr_r50vd | hf:facebook/detr-resnet-50@no_timm   (Hugging Face; @revision)
#
# Each family builds the same weights for every library, at that library's documented way
# of running them: Ultralytics models at ``imgsz``; torchvision and Hugging Face models at
# their own preprocessing (torchvision's internal resize, the HF image processor). sahi's
# HF and torchvision wrappers are given ``image_size=None`` so they keep those defaults too.

# Candidate boxes are kept down to this score inside the models; each library then applies
# the benchmark's ``conf`` itself.
_MODEL_FLOOR = 0.01
_MAX_DET = 300
# Per-tile NMS IoU for every Ultralytics predict() call, = easi's UltralyticsAdapter default.
# Explicit because Ultralytics changed its own predict() default from 0.7 to 0.5 in 8.4.208;
# up to 8.4.207 (the final run's version) this equals the default, so numbers are unchanged.
_ULTRALYTICS_IOU = 0.7
# Ultralytics' tiled predict() applies max_det after merging the windows, to the whole image
# (the others cap each tile at 300 and never the image): 500 = the evaluation's own cap.
_TILE_MAX_DET = 500


class BenchModel:
    """One set of weights, buildable for easi, obss/sahi and supervision."""

    family: str
    spec: str
    names: dict[int, str]
    uses_imgsz: bool = False

    @property
    def display(self) -> str:
        return self.spec.split(":", 1)[-1].split("/")[-1]

    def easi_detector(self, conf: float, imgsz: int) -> Any:
        raise NotImplementedError

    def sahi_model(self, conf: float, device: torch.device, imgsz: int) -> Any:
        raise NotImplementedError

    def supervision_callback(self, conf: float, device: torch.device, imgsz: int) -> Any:
        """``fn(list of BGR uint8 arrays) -> list[sv.Detections]``."""
        raise NotImplementedError

    def predict_full(self, rgb: np.ndarray, conf: float, device: torch.device, imgsz: int):
        """Whole-image prediction: ``(boxes xyxy, scores, class names)`` lists."""
        raise NotImplementedError

    def tile_predictor(
        self, conf: float, device: torch.device, imgsz: int, tile: int, batch: int, iou: float = 0.7
    ) -> Any:
        """The detector library's own tiled inference, if it has one (Ultralytics only):
        ``fn(BGR uint8 array) -> (boxes xyxy, scores, class names)``; its model is ``fn.model``."""
        raise NotImplementedError(f"{self.family} models have no built-in tiled inference")

    def label_names(self, labels: list[int]) -> list[str]:
        return [self.names.get(int(c), str(int(c))) for c in labels]


def add_network_switches(parser: Any) -> None:
    """Speed switches shared by ``speed.py`` and ``accuracy.py`` (process-wide)."""
    parser.add_argument("--easi-compile-mode", default=None,
                        choices=["reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"],
                        help="torch.compile mode of easi's Ultralytics adapter (library default: "
                        "reduce-overhead)")  # fmt: skip
    parser.add_argument("--easi-cudnn-benchmark", nargs="?", const="on", default="auto",
                        choices=["auto", "on", "off"],
                        help="cuDNN autotuning around easi's Ultralytics network calls only "
                        "(easi.adapters.ultralytics.CUDNN_BENCHMARK): auto (library default: "
                        "on for CUDA FP16), on (also the bare flag) or off")  # fmt: skip
    parser.add_argument("--tf32", action="store_true",
                        help="TF32 matrix multiplies (torch.backends.cuda.matmul.allow_tf32; "
                        "process-wide, every library)")  # fmt: skip
    parser.add_argument("--easi-host-path", default="new", choices=["new", "old"],
                        help="old: easi without the flat detections and fused "
                        "uint8 cast (easi.core.FLAT_DETECTIONS / FUSED_UINT8_CAST), for A/B "
                        "timing")  # fmt: skip
    parser.add_argument("--easi-merge", default="auto", choices=["auto", "torch", "numba"],
                        help="easi's CPU merge (easi.postprocess.NUMBA_MERGE): auto = "
                        "Numba when installed")  # fmt: skip


# --channels-last value -> UltralyticsAdapter(channels_last=...)
CHANNELS_LAST = {"auto": "auto", "on": True, "off": False}


def apply_network_switches(args: Any) -> dict[str, Any]:
    """Set the switches of :func:`add_network_switches`; returns their states for the report."""
    import easi.adapters.ultralytics as ua

    if args.easi_compile_mode is not None:
        ua.COMPILE_MODE = args.easi_compile_mode
    ua.CUDNN_BENCHMARK = {"auto": None, "on": True, "off": False}[args.easi_cudnn_benchmark]
    torch.backends.cuda.matmul.allow_tf32 = bool(args.tf32)
    import easi.postprocess as pp

    pp.NUMBA_MERGE = {"auto": None, "torch": False, "numba": True}[args.easi_merge]
    import easi.core as core

    core.FLAT_DETECTIONS = core.FUSED_UINT8_CAST = args.easi_host_path == "new"
    return {"easi_compile_mode": ua.COMPILE_MODE, "easi_cudnn_benchmark": ua.CUDNN_BENCHMARK,
            "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "easi_merge": args.easi_merge, "easi_host_path": args.easi_host_path}  # fmt: skip


def disable_ultralytics_telemetry() -> None:
    """Turn off Ultralytics' analytics (``sync``) for this process, whatever method is timed.

    An SSL handshake from its event hooks showed up inside timed frames (~1 ms/frame).
    In-memory only: the user's settings file is not rewritten.
    """
    from ultralytics.utils import SETTINGS

    SETTINGS["sync"] = False


class UltralyticsModel(BenchModel):
    family = "ultralytics"
    uses_imgsz = True
    half = False
    channels_last: bool | str = "auto"
    compile: bool | str = "auto"

    def __init__(self, spec: str, weights: str, rtdetr: bool, device: torch.device) -> None:
        from ultralytics import RTDETR, YOLO

        disable_ultralytics_telemetry()
        self.spec = spec
        self.model = (RTDETR if rtdetr else YOLO)(weights)
        self.names = {int(k): v for k, v in self.model.names.items()}

    def easi_detector(self, conf, imgsz):
        from easi import UltralyticsAdapter

        return UltralyticsAdapter(copy.deepcopy(self.model), conf=conf, imgsz=imgsz,
                                  half=self.half, channels_last=self.channels_last,
                                  compile=self.compile)  # fmt: skip

    def sahi_model(self, conf, device, imgsz):
        # RTDetrDetectionModel only differs from UltralyticsDetectionModel in load_model().
        from sahi.models.ultralytics import UltralyticsDetectionModel

        return UltralyticsDetectionModel(model=copy.deepcopy(self.model), confidence_threshold=conf,
                                         device=str(device), image_size=imgsz)  # fmt: skip

    def supervision_callback(self, conf, device, imgsz):
        import supervision as sv

        model = copy.deepcopy(self.model)

        def callback(images):
            results = model.predict(images, conf=conf, iou=_ULTRALYTICS_IOU, imgsz=imgsz,
                                    device=str(device), verbose=False)  # fmt: skip
            return [sv.Detections.from_ultralytics(r) for r in results]

        callback.model = model  # for run_precision()
        return callback

    def predict_full(self, rgb, conf, device, imgsz):
        # A model that has run predict() holds a thread lock and can no longer be deep-copied,
        # so the shared self.model is only ever copied, never run.
        if not hasattr(self, "_full_model"):
            self._full_model = copy.deepcopy(self.model)
        r = self._full_model.predict(np.ascontiguousarray(rgb[..., ::-1]), conf=conf, imgsz=imgsz,
                                     iou=_ULTRALYTICS_IOU, device=str(device), max_det=_MAX_DET,
                                     verbose=False)[0]  # fmt: skip
        return r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), self.label_names(r.boxes.cls.tolist())

    def tile_predictor(self, conf, device, imgsz, tile, batch, iou=_ULTRALYTICS_IOU, overlap=0.2):
        """Ultralytics' own tiled inference, ``predict(tile=...)`` (ultralytics >= 8.4.204):
        ``tile`` px windows in source pixels, each letterboxed to ``imgsz``, ``batch`` windows
        per forward; cut fragments that another window sees whole are dropped, then one NMS at
        ``iou`` (also its per-window NMS) merges the windows. Versions without ``tile_overlap``
        (8.4.216 and older, so the published 8.4.207) overlap windows by a fixed 20%."""
        if not _has_tile_arg():
            raise NotImplementedError("this ultralytics has no predict(tile=...); needs 8.4.204+")
        overlap_args = _tile_overlap_args(tile, overlap)
        model = copy.deepcopy(self.model)

        def predict(bgr):
            r = model.predict(bgr, tile=tile, imgsz=imgsz, conf=conf, iou=iou, batch=batch,
                              max_det=_TILE_MAX_DET, device=str(device),
                              verbose=False, **overlap_args)[0]  # fmt: skip
            names = self.label_names(r.boxes.cls.tolist())
            return r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), names

        predict.model = model  # for run_precision()
        return predict


def _has_tile_arg() -> bool:
    from ultralytics.cfg import DEFAULT_CFG_DICT

    return "tile" in DEFAULT_CFG_DICT


def _tile_overlap_args(tile: int, overlap: float) -> dict[str, float]:
    """``predict`` arguments that give Ultralytics' windows the overlap of the other libraries,
    or ``NotImplementedError`` where it cannot have their grid."""
    from ultralytics.cfg import DEFAULT_CFG_DICT

    if "tile_overlap" not in DEFAULT_CFG_DICT:
        if overlap != 0.2:
            raise NotImplementedError(f"its tile windows overlap 20%, not {overlap}")
        return {}
    # Ultralytics rounds the window step, the common grid truncates it (0.33 at 640: 429 / 428)
    if round(tile * (1 - overlap)) != int(tile * (1.0 - overlap)):
        raise NotImplementedError(f"its tile step at overlap {overlap} differs by a pixel")
    return {"tile_overlap": overlap}


def _with_half(model: torch.nn.Module, enabled: bool) -> torch.nn.Module:
    """Run ``model``'s forward under the same FP16 autocast easi's adapters use, so
    obss/sahi and supervision (which call the model themselves) get identical precision.
    Outputs are cast back to float32 before the libraries decode them, as easi's
    adapters do. Patches the instance's ``forward``; attributes the libraries read stay
    untouched."""
    if not enabled:
        return model
    from easi.adapters.base import half_precision

    forward = model.forward

    def autocast_forward(*args, **kwargs):
        device = next(model.parameters()).device
        with half_precision(device, True):
            out = forward(*args, **kwargs)
        if isinstance(out, list):  # torchvision: one dict per image
            return [{k: v.float() if v.is_floating_point() else v for k, v in d.items()}
                    for d in out]  # fmt: skip
        for name in ("logits", "pred_boxes"):  # Transformers ModelOutput
            if getattr(out, name, None) is not None:
                setattr(out, name, getattr(out, name).float())
        return out

    model.forward = autocast_forward
    return model


class TorchvisionModel(BenchModel):
    family = "torchvision"
    half = False

    def __init__(self, spec: str, name: str, device: torch.device) -> None:
        import torchvision

        self.spec = spec
        builder = getattr(torchvision.models.detection, name)
        weights = torchvision.models.get_model_weights(builder).DEFAULT
        if name.startswith(("fasterrcnn", "maskrcnn", "keypointrcnn")):
            kwargs = {"box_score_thresh": _MODEL_FLOOR, "box_detections_per_img": _MAX_DET}
        else:  # retinanet, fcos, ssd, ssdlite
            kwargs = {"score_thresh": _MODEL_FLOOR, "detections_per_img": _MAX_DET}
        self.model = builder(weights=weights, **kwargs).eval().to(device)
        self.names = dict(enumerate(weights.meta["categories"]))

    def easi_detector(self, conf, imgsz):
        from easi import TorchvisionAdapter

        return TorchvisionAdapter(copy.deepcopy(self.model), score_threshold=conf, names=self.names,
                                  half=self.half)  # fmt: skip

    def sahi_model(self, conf, device, imgsz):
        from sahi.models.torchvision import TorchVisionDetectionModel

        mapping = {str(k): v for k, v in self.names.items()}
        return TorchVisionDetectionModel(model=_with_half(copy.deepcopy(self.model), self.half),
                                         confidence_threshold=conf,
                                         device=str(device), category_mapping=mapping,
                                         image_size=None)  # fmt: skip

    def _run(self, model, rgb_images, conf, device):
        tensors = [torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1).to(device).float()
                   / 255 for im in rgb_images]  # fmt: skip
        with torch.inference_mode():
            outputs = model(tensors)
        results = []
        for out in outputs:
            keep = out["scores"] >= conf
            results.append((out["boxes"][keep].float(), out["scores"][keep].float(),
                            out["labels"][keep]))  # fmt: skip
        return results

    def supervision_callback(self, conf, device, imgsz):
        import supervision as sv

        model = _with_half(copy.deepcopy(self.model), self.half)

        def callback(images):
            rgb = [im[..., ::-1] for im in images]
            return [
                sv.Detections(
                    xyxy=b.cpu().numpy(),
                    confidence=s.cpu().numpy(),
                    class_id=c.cpu().numpy().astype(int),
                )  # fmt: skip
                for b, s, c in self._run(model, rgb, conf, device)
            ]

        callback.model = model  # for run_precision()
        return callback

    def predict_full(self, rgb, conf, device, imgsz):
        if not hasattr(self, "_full_model"):
            self._full_model = _with_half(copy.deepcopy(self.model), self.half)
        ((b, s, c),) = self._run(self._full_model, [rgb], conf, device)
        return b.tolist(), s.tolist(), self.label_names(c.tolist())


class HuggingFaceModel(BenchModel):
    family = "huggingface"
    half = False

    def __init__(self, spec: str, model_id: str, device: torch.device) -> None:
        from transformers import AutoImageProcessor

        from easi.adapters.huggingface import load_detector

        self.spec = spec
        model_id, _, revision = model_id.partition("@")
        revision = revision or None
        self.processor = AutoImageProcessor.from_pretrained(model_id, revision=revision)
        self.model = load_detector(model_id, revision)
        self.model = self.model.eval().to(device)
        self.names = {int(k): v for k, v in self.model.config.id2label.items()}

    def easi_detector(self, conf, imgsz):
        from easi import HuggingFaceAdapter

        # decode="max" is how obss/sahi decodes, so the comparison is about slicing alone.
        return HuggingFaceAdapter(copy.deepcopy(self.model), self.processor, conf=conf,
                                  decode="max", half=self.half)  # fmt: skip

    def sahi_model(self, conf, device, imgsz):
        from sahi.models.huggingface import HuggingfaceDetectionModel

        return HuggingfaceDetectionModel(model=_with_half(copy.deepcopy(self.model), self.half),
                                         processor=self.processor,
                                         confidence_threshold=conf, device=str(device),
                                         image_size=None)  # fmt: skip

    def _run(self, model, rgb_images, conf, device):
        from easi.adapters.huggingface import decode_max, is_sigmoid_model

        inputs = self.processor(images=list(rgb_images), return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items() if hasattr(v, "to")}
        with torch.inference_mode():
            outputs = model(**inputs)
        sizes = [im.shape[:2] for im in rgb_images]
        return decode_max(outputs, sizes, conf, is_sigmoid_model(model))

    def supervision_callback(self, conf, device, imgsz):
        import supervision as sv

        model = _with_half(copy.deepcopy(self.model), self.half)

        def callback(images):
            rgb = [np.ascontiguousarray(im[..., ::-1]) for im in images]
            return [
                sv.Detections(
                    xyxy=b.cpu().numpy(),
                    confidence=s.cpu().numpy(),
                    class_id=c.cpu().numpy().astype(int),
                )  # fmt: skip
                for b, s, c in self._run(model, rgb, conf, device)
            ]

        callback.model = model  # for run_precision()
        return callback

    def predict_full(self, rgb, conf, device, imgsz):
        if not hasattr(self, "_full_model"):
            self._full_model = _with_half(copy.deepcopy(self.model), self.half)
        ((b, s, c),) = self._run(self._full_model, [rgb], conf, device)
        return b.tolist(), s.tolist(), self.label_names(c.tolist())


def run_precision(model: Any, autocast: bool = False) -> str:
    """The dtype a library's model copy actually ran in, read after it ran: an Ultralytics
    model's predictor network (``YOLO.predictor.model``), else the module itself. Proves that
    ``half=True`` reached obss/sahi's and supervision's ``predict()`` (they build their own
    predictor), instead of assuming it."""
    predictor = getattr(model, "predictor", None)
    net = getattr(predictor, "model", None) if predictor is not None else model
    # Ultralytics' AutoBackend registers no parameters itself; its network is ``.model``.
    for candidate in (getattr(net, "model", None), net):
        try:
            dtype = str(next(candidate.parameters()).dtype).replace("torch.", "")
            break
        except (AttributeError, StopIteration, TypeError):
            continue
    else:
        return "unknown"
    return dtype + (" + fp16 autocast" if autocast else "")


def load_model(spec: str, device: torch.device, half: bool = False) -> BenchModel:
    """Build a :class:`BenchModel` from a spec string (see the table above).

    ``half`` runs every library in FP16 alike. Ultralytics: ``quantize=16`` (``half`` before
    8.4) on the model's own ``overrides``, which each ``predict()`` call (obss/sahi's,
    supervision's, its own tiled one) picks up, and
    passed to easi's adapter. torchvision and Hugging Face: easi's adapter runs
    under FP16 autocast, and the model copies handed to obss/sahi and supervision run their
    forward under the same autocast.
    """
    family, sep, name = spec.partition(":")
    if not sep:
        family, name = "ultralytics", spec
    if family in ("ultralytics", "yolo", "rtdetr"):
        model = UltralyticsModel(spec, name, rtdetr=family == "rtdetr", device=device)
        if half:
            # Ultralytics >= 8.4 reads FP16 from "quantize"; a "half" left in overrides is ignored
            # (only predict()'s keyword arguments are translated), so obss/sahi and supervision
            # silently ran FP32 in "FP16" runs (seen with ultralytics 8.4.183 and 8.4.207).
            from ultralytics.cfg import DEFAULT_CFG_DICT

            key, value = ("quantize", 16) if "quantize" in DEFAULT_CFG_DICT else ("half", True)
            model.model.overrides[key] = value
            model.half = True
        return model
    if family == "torchvision":
        model = TorchvisionModel(spec, name, device)
    elif family in ("hf", "huggingface"):
        model = HuggingFaceModel(spec, name, device)
    else:
        raise ValueError(f"unknown model family {family!r} in {spec!r}")
    model.half = half
    return model


def supervision_slicer(
    model: BenchModel,
    conf: float,
    device: torch.device,
    imgsz: int,
    slice_size: int,
    overlap: float,
    batch_size: int,
    iou_threshold: float = 0.5,
    thread_workers: int = 1,
) -> Any:
    """``supervision.InferenceSlicer`` with a batched callback; takes BGR images.
    ``thread_workers``: supervision's own option (default 1, callbacks one at a time)."""
    import supervision as sv

    return sv.InferenceSlicer(
        callback=model.supervision_callback(conf, device, imgsz),
        slice_wh=slice_size,
        overlap_wh=int(slice_size * overlap),
        iou_threshold=iou_threshold,
        batch_size=batch_size,
        thread_workers=thread_workers,
    )


def download_and_extract_zip(url: str, archive: Path, dest: Path) -> None:
    """Download ``url`` to ``archive`` if missing and safely extract into ``dest``."""
    dest.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        print(f"Downloading {url} …", flush=True)
        urllib.request.urlretrieve(url, archive)
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            member = info.filename
            if (
                member.startswith(("/", "\\"))
                or Path(member).is_absolute()
                or ".." in Path(member).parts
            ):
                raise ValueError(f"unsafe path in archive: {member}")
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError(f"unsafe symlink in archive: {member}")
        zf.extractall(dest)
