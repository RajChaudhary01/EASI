from __future__ import annotations

import re

import pytest
import torch
import torchvision

from easi import EASI, TorchDetector, TorchvisionAdapter, UltralyticsAdapter

from conftest import bright_region_detector


def _check_output(out, batch_size, device):
    assert len(out) == batch_size
    for boxes, scores, labels in out:
        assert boxes.ndim == 2 and boxes.shape[1] == 4
        assert scores.shape == labels.shape == boxes.shape[:1]
        assert labels.dtype == torch.int64
        assert boxes.device.type == torch.device(device).type


def test_protocol_accepts_plain_functions():
    assert isinstance(bright_region_detector, TorchDetector)
    assert isinstance(TorchvisionAdapter.__new__(TorchvisionAdapter), TorchDetector)


# ---------------------------------------------------------------- torchvision


@pytest.fixture(scope="module")
def tv_model():
    torch.manual_seed(0)
    return torchvision.models.detection.fasterrcnn_mobilenet_v3_large_320_fpn(
        weights=None, weights_backbone=None, num_classes=5, box_score_thresh=0.0
    )


def test_torchvision_adapter_output_format(tv_model, device):
    adapter = TorchvisionAdapter(tv_model, score_threshold=0.0, device=device)
    out = adapter(torch.rand(2, 3, 256, 256, device=device))
    _check_output(out, 2, device)


def test_torchvision_adapter_threshold(tv_model):
    adapter = TorchvisionAdapter(tv_model, score_threshold=0.0, device="cpu")
    batch = torch.rand(1, 3, 256, 256)
    all_scores = adapter(batch)[0][1]
    adapter.score_threshold = float(all_scores.median()) if all_scores.numel() else 1.0
    kept = adapter(batch)[0][1]
    assert (kept >= adapter.score_threshold).all()


def test_torchvision_adapter_end_to_end(tv_model):
    adapter = TorchvisionAdapter(tv_model, score_threshold=0.05, device="cpu")
    det = EASI(slice_size=256, batch_size=4).predict(torch.rand(3, 400, 600), adapter)
    assert det.boxes.shape[1] == 4
    assert (det.boxes[:, 2] <= 600).all() and (det.boxes[:, 3] <= 400).all()


# ---------------------------------------------------------------- ultralytics


@pytest.fixture(scope="module")
def yolo():
    ultralytics = pytest.importorskip("ultralytics")
    torch.manual_seed(0)
    return ultralytics.YOLO("yolo11n.yaml")  # random weights, nothing downloaded


def test_ultralytics_adapter_matches_direct_predict(yolo, device):
    # The predict() path; random weights give near-identical scores, so tie order would make a
    # direct-vs-predict comparison meaningless here (see the real-weight test below).
    adapter = UltralyticsAdapter(yolo, conf=0.0, max_det=20, imgsz=None, direct=False)
    assert adapter.stride == 32
    assert len(adapter.names) == 80  # yaml-built models name classes "0".."79"
    batch = torch.rand(2, 3, 256, 256, device=device)
    out = adapter(batch)
    _check_output(out, 2, device)
    # iou explicit: Ultralytics' own predict() default changed from 0.7 to 0.5 in 8.4.2xx
    direct = yolo.predict(batch, conf=0.0, iou=adapter.iou, max_det=20, device=str(batch.device),
                          verbose=False)  # fmt: skip
    for (boxes, scores, labels), r in zip(out, direct, strict=True):
        torch.testing.assert_close(boxes, r.boxes.xyxy)
        torch.testing.assert_close(scores, r.boxes.conf)
        assert torch.equal(labels, r.boxes.cls.long())


def test_ultralytics_adapter_pads_to_stride(yolo, device):
    out = UltralyticsAdapter(yolo, conf=0.0, max_det=10)(torch.rand(1, 3, 250, 300, device=device))
    _check_output(out, 1, device)


def test_ultralytics_adapter_resizes_to_imgsz_and_scales_back(yolo, device):
    seen = []
    original = yolo.predict

    def spy(source, **kwargs):
        seen.append(tuple(source.shape))
        return original(source, **kwargs)

    adapter = UltralyticsAdapter(yolo, conf=0.0, max_det=50, imgsz=640, direct=False)
    adapter.model = type("M", (), {"predict": staticmethod(spy), "names": yolo.names})()
    out = adapter(torch.rand(2, 3, 256, 256, device=device))
    assert seen == [(2, 3, 640, 640)]
    boxes = torch.cat([b for b, _, _ in out])
    assert boxes.numel() and boxes.max() <= 256 + 1e-3 and boxes.min() >= -1e-3

    seen.clear()
    adapter(torch.rand(1, 3, 200, 300, device=device))  # longer side -> 640, then stride pad
    assert seen == [(1, 3, 448, 640)]


def test_ultralytics_end_to_end(yolo, device):
    adapter = UltralyticsAdapter(yolo, conf=0.0, max_det=10)
    image = torch.rand(3, 700, 1000, device=device)
    det = EASI(slice_size=320, batch_size=4, full_frame_pass=True).predict(image, adapter)
    assert len(det) > 0 and det.device.type == torch.device(device).type
    assert (det.boxes[:, 2] <= 1000).all() and (det.boxes[:, 3] <= 700).all()


def test_ultralytics_adapter_input_stays_in_unit_range(yolo):
    seen = []
    original = yolo.predict

    def spy(source, **kwargs):
        seen.append(float(source.max()))
        return original(source, **kwargs)

    adapter = UltralyticsAdapter(yolo, conf=0.0, max_det=5, imgsz=640, direct=False)
    adapter.model = type("M", (), {"predict": staticmethod(spy), "names": yolo.names})()
    batch = torch.ones(1, 3, 300, 300)  # saturated white
    adapter(batch)
    assert seen and max(seen) <= 1.0


@pytest.mark.parametrize(
    "weights",
    [
        "yolo11n.pt",
        "rtdetr-l.pt",
        "yolov8n.pt",
        "yolov5nu.pt",
        "yolov10n.pt",
        "yolo12n.pt",
        "yolo26n.pt",
    ],
)
def test_ultralytics_direct_path_matches_predict(weights):
    """The direct path (network + Ultralytics' own NMS / RT-DETR decoding) returns the same
    detections as model.predict(), without the predictor."""
    ultralytics = pytest.importorskip("ultralytics")
    import copy
    from pathlib import Path

    if not Path(weights).exists():
        pytest.skip(f"{weights} not downloaded")
    from easi.adapters import UltralyticsAdapter

    cls = ultralytics.RTDETR if weights.startswith("rtdetr") else ultralytics.YOLO
    model = cls(weights)
    torch.manual_seed(0)
    yy, xx = torch.meshgrid(torch.linspace(0, 1, 640), torch.linspace(0, 1, 640), indexing="ij")
    tiles = torch.stack([torch.stack([yy, xx, (yy * xx)]),
                         torch.rand(3, 640, 640)])  # fmt: skip
    # predict() sees the tiles as 8-bit images; give the direct path the same input, or
    # unstable boxes on the noise tile (YOLOv8, YOLO26) move by a few pixels.
    tiles = (tiles * 255).round() / 255
    ref = UltralyticsAdapter(copy.deepcopy(model), conf=0.05, direct=False)(tiles)
    out = UltralyticsAdapter(copy.deepcopy(model), conf=0.05, direct=True)(tiles)
    for (rb, rs, rl), (ob, os_, ol) in zip(ref, out, strict=True):
        assert rb.shape == ob.shape
        if not len(rb):
            continue
        # Match each box to its counterpart (same label, within 0.5 px): near-tied scores
        # (RT-DETR, ~1e-4 apart) sort differently on different CPUs (x86 vs ARM).
        dist = (rb[:, None] - ob[None]).abs().amax(-1)
        dist[rl[:, None] != ol[None]] = float("inf")
        match = dist.argmin(1)
        assert (dist.min(1).values <= 0.5).all() and len(set(match.tolist())) == len(match)
        torch.testing.assert_close(os_[match], rs, atol=1e-4, rtol=0)


def test_ultralytics_adapter_runs_fp32_on_a_model_an_earlier_run_left_in_fp16(yolo):
    """The adapter shares the user's module: after an FP16 run on CUDA it is half. A later CPU
    (or half=False) run must turn it back to FP32 instead of failing on mixed dtypes."""
    yolo.model.half()  # what an FP16 CUDA run leaves behind
    try:
        adapter = UltralyticsAdapter(yolo, conf=0.0, max_det=10, half=False)
        out = adapter(torch.rand(1, 3, 256, 256))
        assert next(yolo.model.parameters()).dtype == torch.float32
        assert out[0][0].dtype == torch.float32
    finally:
        yolo.model.float()


@pytest.mark.parametrize("end2end", [True, False])
@pytest.mark.parametrize("weights", ["yolov10n.pt", "yolo26n.pt"])
def test_ultralytics_nms_free_head_matches_predict_in_both_head_modes(weights, end2end):
    """NMS-free YOLO (YOLOv10, YOLO26) in both head modes, on both adapter paths (direct and
    the ``direct=False`` fallback): the one-to-one head (``end2end = True``, no NMS) matches
    ``predict(nms=False)``, and the one-to-many head (``end2end = False``, with NMS) matches
    ``predict(end2end=False)``. A real photo, and the test fails if it yields no boxes: on
    synthetic tiles YOLOv10n found nothing, so the comparison was empty."""
    ultralytics = pytest.importorskip("ultralytics")
    from pathlib import Path

    import numpy as np
    from PIL import Image
    from ultralytics.cfg import DEFAULT_CFG_DICT
    from ultralytics.utils import ASSETS

    if not Path(weights).exists():
        pytest.skip(f"{weights} not downloaded")
    if not (ASSETS / "bus.jpg").exists():
        pytest.skip("ultralytics without its bundled bus.jpg")
    if not end2end and "end2end" not in DEFAULT_CFG_DICT:
        pytest.skip("this ultralytics has no predict(end2end=...) to compare against")
    from easi.adapters import UltralyticsAdapter

    def with_head():
        model = ultralytics.YOLO(weights)
        model.model.model[-1].end2end = end2end
        return model

    photo = Image.open(ASSETS / "bus.jpg").convert("RGB").resize((640, 640))
    tile = torch.from_numpy(np.asarray(photo).copy()).permute(2, 0, 1).float() / 255
    tiles = torch.stack([tile, tile.flip(-1)])
    mode = {"nms": False} if end2end else {"end2end": False}
    ref = ultralytics.YOLO(weights).predict(tiles, conf=0.05, iou=0.7, max_det=300, device="cpu",
                                            verbose=False, **mode)  # fmt: skip
    assert all(len(r.boxes) for r in ref), "the reference found no boxes: nothing is compared"
    for direct in (True, False):
        out = UltralyticsAdapter(with_head(), conf=0.05, direct=direct, compile=False)(tiles)
        for r, (ob, os_, ol) in zip(ref, out, strict=True):
            assert ob.shape == r.boxes.xyxy.shape, (direct, end2end)
            assert torch.equal(ol.cpu(), r.boxes.cls.long().cpu())
            torch.testing.assert_close(os_.cpu(), r.boxes.conf.cpu(), atol=1e-4, rtol=0)
            torch.testing.assert_close(ob.cpu(), r.boxes.xyxy.cpu(), atol=0.5, rtol=0)


@pytest.mark.parametrize("multi_label", [False, True])
@pytest.mark.parametrize("classes", [None, [0, 2]])
@pytest.mark.parametrize("max_det", [300, 5])
def test_batched_yolo_nms_matches_ultralytics(classes, max_det, multi_label):
    # ultralytics.utils.nms is newer than the 8.3 floor in pyproject.toml
    non_max_suppression = pytest.importorskip("ultralytics.utils.nms").non_max_suppression

    from easi.adapters.ultralytics import batched_yolo_nms

    g = torch.Generator().manual_seed(0)
    batch, nc, anchors = 4, 5, 400
    xy = torch.rand(batch, 2, anchors, generator=g) * 600
    wh = torch.rand(batch, 2, anchors, generator=g) * 80 + 4
    cls = torch.rand(batch, nc, anchors, generator=g) ** 3  # mostly low scores
    cls[3] = 0  # an empty tile
    preds = torch.cat([xy, wh, cls], dim=1)
    # a copy: older Ultralytics releases convert the boxes of their input in place
    ref = non_max_suppression(
        preds.clone(), 0.2, 0.6, classes, max_det=max_det, multi_label=multi_label
    )
    out = batched_yolo_nms(preds, 0.2, 0.6, classes, max_det, multi_label)
    if multi_label and max_det == 300:  # the decode really changes (tiles at the cap: compare)
        single = batched_yolo_nms(preds, 0.2, 0.6, classes, max_det)
        assert any(not torch.equal(m[2], s[2]) for m, s in zip(out, single, strict=True))
    for r, (boxes, scores, labels) in zip(ref, out, strict=True):
        assert r.shape[0] == boxes.shape[0]
        torch.testing.assert_close(boxes, r[:, :4].float(), atol=1e-4, rtol=0)
        torch.testing.assert_close(scores, r[:, 4].float())
        assert torch.equal(labels, r[:, 5].long())


class _EchoNet(torch.nn.Module):
    """Returns (per-row mean, extras) like an Ultralytics head; records the batch sizes seen."""

    def __init__(self):
        super().__init__()
        self.seen = []

    def forward(self, x):
        self.seen.append(x.shape[0])
        return x.mean(dim=(1, 2, 3)), None


def _adapter_with(net, compile_mode):
    from easi.adapters.ultralytics import UltralyticsAdapter

    adapter = UltralyticsAdapter.__new__(UltralyticsAdapter)
    adapter.compile, adapter._compiled, adapter._static_batch = compile_mode, None, 0
    adapter._verified = False
    adapter.half, adapter._autotune_allowed = "auto", True
    return adapter


def test_compiled_network_pads_to_a_fixed_batch_and_returns_real_rows(monkeypatch):
    calls = []
    monkeypatch.setattr(torch, "compile", lambda net, **kw: calls.append(kw) or net)
    net = _EchoNet()
    adapter = _adapter_with(net, True)
    big = torch.arange(8 * 3 * 2 * 2, dtype=torch.float32).reshape(8, 3, 2, 2)
    out8 = adapter._run_network(net, big)
    out3 = adapter._run_network(net, big[:3])
    assert calls == [{"mode": "reduce-overhead", "dynamic": False}]  # compiled once
    assert net.seen == [8, 8, 8]  # compiled 8, the one-time eager check, then 3 padded to 8
    torch.testing.assert_close(out3, out8[:3])  # padding rows dropped, real rows unchanged
    assert out3.data_ptr() != out8.data_ptr()  # copied out of the (graph) output buffer


def test_compile_failure_falls_back_to_eager_once(monkeypatch):
    def broken(*_args, **_kw):
        raise RuntimeError("no compiler here")

    monkeypatch.setattr(torch, "compile", lambda net, **kw: broken)
    net = _EchoNet()
    adapter = _adapter_with(net, True)
    x = torch.rand(4, 3, 2, 2)
    with pytest.warns(RuntimeWarning, match="using eager mode"):
        out = adapter._run_network(net, x)
    torch.testing.assert_close(out, x.mean(dim=(1, 2, 3)))
    assert adapter._compiled is False
    adapter._run_network(net, x)  # no second warning, no second attempt
    assert net.seen == [4, 4]


def test_compiled_output_that_disagrees_with_eager_is_rejected(monkeypatch):
    class Wrong(torch.nn.Module):
        def forward(self, x):
            return x.mean(dim=(1, 2, 3)) + 100.0, None  # a mis-traced network

    monkeypatch.setattr(torch, "compile", lambda net, **kw: Wrong())
    net = _EchoNet()
    adapter = _adapter_with(net, True)
    x = torch.rand(4, 3, 2, 2)
    with pytest.warns(RuntimeWarning, match="differs from eager"):
        out = adapter._run_network(net, x)
    torch.testing.assert_close(out, x.mean(dim=(1, 2, 3)))  # the eager result, not the wrong one
    assert adapter._compiled is False


def test_compile_mode_switch(monkeypatch):
    import easi.adapters.ultralytics as ua

    calls = []
    monkeypatch.setattr(torch, "compile", lambda net, **kw: calls.append(kw) or net)
    monkeypatch.setattr(ua, "COMPILE_MODE", "max-autotune")
    net = _EchoNet()
    _adapter_with(net, True)._run_network(net, torch.rand(2, 3, 2, 2))
    assert calls == [{"mode": "max-autotune", "dynamic": False}]


@pytest.mark.parametrize("switch", [False, True])
def test_cudnn_autotune_only_around_the_network(monkeypatch, switch):
    import easi.adapters.ultralytics as ua

    seen = []

    class Probe(_EchoNet):
        def forward(self, x):
            seen.append(torch.backends.cudnn.benchmark)
            return super().forward(x)

    monkeypatch.setattr(ua, "CUDNN_BENCHMARK", switch)
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", False)
    net = Probe()
    _adapter_with(net, False)._run_network(net, torch.rand(2, 3, 2, 2))
    assert seen == [switch]
    assert torch.backends.cudnn.benchmark is False  # the caller's setting is back


def test_compile_auto_only_on_cuda():
    adapter = _adapter_with(_EchoNet(), "auto")
    assert adapter._should_compile(torch.device("cuda")) is True
    assert adapter._should_compile(torch.device("cpu")) is False
    assert adapter._should_compile(torch.device("mps")) is False
    adapter.compile = False
    assert adapter._should_compile(torch.device("cuda")) is False


def test_exported_model_matches_pytorch_with_fixed_batch(tmp_path):
    """An exported YOLO (here ONNX; TensorRT takes the same path) gives the PyTorch boxes, with
    batches split and padded to the export's fixed batch size."""
    ultralytics = pytest.importorskip("ultralytics")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    import shutil
    from pathlib import Path

    from easi.adapters import UltralyticsAdapter

    weights = Path("yolo11n.pt")
    if not weights.exists():
        pytest.skip("yolo11n.pt not downloaded")
    shutil.copy(weights, tmp_path / "yolo11n.pt")
    onnx = ultralytics.YOLO(str(tmp_path / "yolo11n.pt")).export(
        format="onnx", batch=4, imgsz=640, dynamic=False, simplify=True
    )
    yy, xx = torch.meshgrid(torch.linspace(0, 1, 640), torch.linspace(0, 1, 640), indexing="ij")
    torch.manual_seed(0)
    tiles = torch.stack([torch.stack([yy, xx, yy * xx])] * 3 + [torch.rand(3, 640, 640)] * 3)
    ref = UltralyticsAdapter(ultralytics.YOLO(str(weights)), conf=0.01, compile=False)(tiles)
    out = UltralyticsAdapter(onnx, conf=0.01)(tiles)  # 6 tiles: one batch of 4, one padded 2
    assert [len(s) for _, s, _ in ref] == [len(s) for _, s, _ in out]
    for (rb, rs, _), (ob, os_, _) in zip(ref, out, strict=True):
        torch.testing.assert_close(ob, rb, atol=0.05, rtol=0)
        torch.testing.assert_close(os_, rs, atol=1e-4, rtol=0)


def test_torchvision_half_on_cpu_follows_the_installed_torch(tv_model, monkeypatch):
    """torch < 2.3: a clear error when the adapter is built; 2.3+: runs under autocast."""
    import easi.adapters.torchvision as tv_mod

    if tv_mod._TORCH_VERSION < (2, 3):
        with pytest.raises(ValueError, match=re.escape(tv_mod.CPU_HALF_ERROR)):
            TorchvisionAdapter(tv_model, score_threshold=0.0, device="cpu", half=True)
        return
    seen = []
    real = tv_mod.half_precision

    def spy(device, enabled):
        seen.append((device.type, enabled))
        return real(device, enabled)

    monkeypatch.setattr(tv_mod, "half_precision", spy)
    out = TorchvisionAdapter(tv_model, score_threshold=0.0, device="cpu", half=True)(
        torch.rand(2, 3, 256, 256)
    )
    assert seen == [("cpu", True)]
    _check_output(out, 2, "cpu")
    for boxes, scores, _ in out:
        assert boxes.dtype == scores.dtype == torch.float32


def test_torchvision_half_on_cpu_error_with_old_torch(tv_model, monkeypatch):
    import easi.adapters.torchvision as tv_mod
    from easi import api

    monkeypatch.setattr(tv_mod, "_TORCH_VERSION", (2, 2))
    message = (
        "FP16 on the CPU needs torch 2.3 or newer (no FP16 upsampling kernel in torch <2.3); "
        "use half=False"
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        TorchvisionAdapter(tv_model, device="cpu", half=True)
    with pytest.raises(ValueError, match=re.escape(message)):
        TorchvisionAdapter(tv_model, half=True)  # model already on the CPU, no device given
    with pytest.raises(ValueError, match=re.escape(message)):
        api.detector_from(tv_model, device="cpu", half=True)
    TorchvisionAdapter(tv_model, device="cpu", half=False)  # FP32 is fine


def test_torchvision_half_auto_on_cpu_never_raises(tv_model, monkeypatch):
    import easi.adapters.torchvision as tv_mod
    from easi import api

    monkeypatch.setattr(tv_mod, "_TORCH_VERSION", (2, 2))
    adapter = api.detector_from(tv_model, device="cpu")  # half="auto": FP32 for torchvision
    assert adapter.half is False
    _check_output(adapter(torch.rand(1, 3, 256, 256)), 1, "cpu")


def test_half_precision_context():
    from easi.adapters.base import half_precision

    with half_precision(torch.device("cpu"), False):
        assert torch.mm(torch.rand(2, 2), torch.rand(2, 2)).dtype == torch.float32
    with half_precision(torch.device("cpu"), True):
        assert torch.mm(torch.rand(2, 2), torch.rand(2, 2)).dtype == torch.float16


@pytest.mark.parametrize(("suffix", "error"), [(".engine", RuntimeError), (".onnx", OSError)])
def test_unloadable_engine_gets_a_readable_error(monkeypatch, suffix, error):
    """A TensorRT engine built for another GPU/driver/TensorRT fails to deserialise with a
    terse error; say what to do instead. Other export formats keep their own error."""
    pytest.importorskip("ultralytics")
    from types import SimpleNamespace

    from easi.adapters.ultralytics import UltralyticsAdapter

    def fail(*_args, **_kw):
        raise OSError("deserializeCudaEngine failed")

    monkeypatch.setattr("ultralytics.nn.autobackend.AutoBackend", fail)
    adapter = UltralyticsAdapter.__new__(UltralyticsAdapter)
    adapter.model = SimpleNamespace(model=f"yolo11n{suffix}")
    adapter._backend, adapter.half = None, False
    with pytest.raises(error) as info:
        adapter._direct_exported(torch.rand(1, 3, 64, 64))
    if error is RuntimeError:
        assert "rebuild it on this machine" in str(info.value)
        assert isinstance(info.value.__cause__, OSError)


def test_ultralytics_half_defaults_to_auto_fp16_on_cuda_only():
    adapter = UltralyticsAdapter(object())  # any model object: nothing is loaded here
    assert adapter.half == "auto"
    assert adapter._half_on(torch.device("cuda")) is True
    assert adapter._half_on(torch.device("mps")) is False
    assert adapter._half_on(torch.device("cpu")) is False
    adapter.half = True  # explicit FP16 is still CUDA only
    assert adapter._half_on(torch.device("cuda")) is True
    assert adapter._half_on(torch.device("cpu")) is False
    adapter.half = False
    assert adapter._half_on(torch.device("cuda")) is False


def test_ultralytics_half_rejects_bad_values():
    with pytest.raises(ValueError, match="half"):
        UltralyticsAdapter(object(), half="fp16")


def test_ultralytics_adapter_at_input_size_shares_the_model_and_runs_eager(yolo, device):
    adapter = UltralyticsAdapter(yolo, conf=0.0, max_det=10, compile="auto")
    sized = adapter.at_input_size(1280)
    assert sized is not adapter and sized.model is adapter.model
    assert (sized.imgsz, sized.compile, adapter.imgsz, adapter.compile) == (
        1280,
        False,
        640,
        "auto",
    )
    image = torch.rand(3, 700, 1000, device=device)
    det = EASI(slice_size=320, batch_size=4, full_frame_size=640).predict(image, adapter)
    assert (det.boxes[:, 2] <= 1000).all() and (det.boxes[:, 3] <= 700).all()


def test_ultralytics_adapter_at_input_size_refuses_exported_models(yolo):
    adapter = UltralyticsAdapter(yolo)
    adapter._exported = True
    with pytest.raises(ValueError, match="exported"):
        adapter.at_input_size(1280)


def test_multi_label_is_refused_where_it_cannot_apply():
    pytest.importorskip("ultralytics")
    from easi.adapters import UltralyticsAdapter

    class RTDETR:  # only the type name matters for the check
        model = None
        names = {0: "a"}

    class FakeYOLO:
        model = None
        names = {0: "a"}

    with pytest.raises(ValueError, match="RT-DETR"):
        UltralyticsAdapter(RTDETR(), multi_label=True)
    with pytest.raises(ValueError, match="direct=True"):
        UltralyticsAdapter(FakeYOLO(), multi_label=True, direct=False)
    assert UltralyticsAdapter(FakeYOLO(), multi_label=True).multi_label is True


@pytest.mark.parametrize("multi_label", [False, True])
@pytest.mark.parametrize("max_det", [300, 5])
def test_batched_yolo_nms_flat_is_the_per_tile_output_joined(max_det, multi_label):
    from easi.adapters.ultralytics import batched_yolo_nms
    from easi.slicing import flatten_predictions

    g = torch.Generator().manual_seed(1)
    batch, nc, anchors = 5, 4, 300
    preds = torch.cat([torch.rand(batch, 2, anchors, generator=g) * 600,
                       torch.rand(batch, 2, anchors, generator=g) * 80 + 4,
                       torch.rand(batch, nc, anchors, generator=g) ** 3], dim=1)  # fmt: skip
    preds[2, 4:] = 0  # an empty tile in the middle
    per_tile = batched_yolo_nms(preds, 0.2, 0.6, None, max_det, multi_label)
    flat = batched_yolo_nms(preds, 0.2, 0.6, None, max_det, multi_label, flat=True)
    for a, b in zip(flat, flatten_predictions(per_tile), strict=True):
        assert torch.equal(a, b)


@pytest.mark.parametrize("weights", ["yolo11n.pt", "rtdetr-l.pt", "yolo26n.pt"])
@pytest.mark.parametrize("imgsz", [640, 512])
def test_ultralytics_detect_flat_matches_call(weights, imgsz):
    """detect_flat gives __call__'s boxes in one piece, bit for bit, on every head type."""
    ultralytics = pytest.importorskip("ultralytics")
    from pathlib import Path

    from easi.slicing import flatten_predictions

    if not Path(weights).exists():
        pytest.skip(f"{weights} not downloaded")
    cls = ultralytics.RTDETR if weights.startswith("rtdetr") else ultralytics.YOLO
    adapter = UltralyticsAdapter(cls(weights), conf=0.05, imgsz=imgsz)
    torch.manual_seed(0)
    tiles = torch.rand(3, 3, 640, 640)
    tiles[1] = 0  # likely empty
    for a, b in zip(adapter.detect_flat(tiles), flatten_predictions(adapter(tiles)), strict=True):
        assert torch.equal(a, b)


def test_channels_last_and_autotune_default_to_cuda_fp16_only(monkeypatch):
    import easi.adapters.ultralytics as ua

    monkeypatch.setattr(ua, "CUDNN_BENCHMARK", None)
    cuda, cpu, mps = (torch.device(d) for d in ("cuda", "cpu", "mps"))
    auto = _adapter_with(_EchoNet(), "auto")
    auto.channels_last = "auto"
    assert [auto._channels_last_on(d) for d in (cuda, cpu, mps)] == [True, False, False]
    assert [auto._autotune_on(d) for d in (cuda, cpu, mps)] == [True, False, False]
    auto.half = False  # FP32 on CUDA: neither (channels_last measured slower there)
    assert not auto._channels_last_on(cuda) and not auto._autotune_on(cuda)
    auto.half, auto.channels_last = "auto", False
    assert not auto._channels_last_on(cuda)
    auto.channels_last = True
    assert auto._channels_last_on(cpu)
    monkeypatch.setattr(ua, "CUDNN_BENCHMARK", False)
    assert not auto._autotune_on(cuda)
    monkeypatch.setattr(ua, "CUDNN_BENCHMARK", True)
    assert auto._autotune_on(cpu)


def test_channels_last_and_autotune_auto_off_on_amd_rocm(monkeypatch):
    """ROCm reports its GPU as "cuda" too; the auto default is NVIDIA-only."""
    import easi.adapters.ultralytics as ua

    monkeypatch.setattr(ua, "CUDNN_BENCHMARK", None)
    monkeypatch.setattr(torch.version, "hip", "7.1.0")
    cuda = torch.device("cuda")
    auto = _adapter_with(_EchoNet(), "auto")
    auto.channels_last = "auto"
    assert auto._half_on(cuda)  # FP16 still on: only channels_last / autotune are gated
    assert not auto._channels_last_on(cuda) and not auto._autotune_on(cuda)
    auto.channels_last = True  # an explicit choice is kept
    assert auto._channels_last_on(cuda)
    monkeypatch.setattr(ua, "CUDNN_BENCHMARK", True)
    assert auto._autotune_on(cuda)
    monkeypatch.setattr(torch.version, "hip", None)  # NVIDIA: unchanged
    monkeypatch.setattr(ua, "CUDNN_BENCHMARK", None)
    auto.channels_last = "auto"
    assert auto._channels_last_on(cuda) and auto._autotune_on(cuda)


def test_at_input_size_copy_is_not_autotuned(yolo, monkeypatch):
    import easi.adapters.ultralytics as ua

    monkeypatch.setattr(ua, "CUDNN_BENCHMARK", None)
    adapter = UltralyticsAdapter(yolo)
    assert adapter._autotune_on(torch.device("cuda"))
    assert not adapter.at_input_size(1280)._autotune_on(torch.device("cuda"))


def test_channels_last_rejects_bad_values(yolo):
    with pytest.raises(ValueError, match="channels_last"):
        UltralyticsAdapter(yolo, channels_last="yes")
