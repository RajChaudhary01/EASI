from __future__ import annotations

import importlib.util
import struct
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import torch

import easi
from easi import api

from conftest import bright_region_detector


def _image():
    image = torch.zeros(3, 600, 1000)
    image[:, 100:160, 600:700] = 1.0  # cut by the first 640 px tile's edge
    return image


def test_predict_with_a_callable_detector():
    det = easi.predict(_image(), bright_region_detector, device="cpu")
    assert det.boxes.tolist() == [[600, 100, 700, 160]]
    assert det.names is None


def test_string_models_are_built_once(monkeypatch):
    built = []
    monkeypatch.setattr(api, "_DETECTORS", {})
    monkeypatch.setattr(
        api, "_build", lambda m, c, d, h, ml: built.append(m) or bright_region_detector
    )
    for _ in range(3):
        easi.predict(_image(), "fake.pt", device="cpu")
    easi.predict(_image(), "fake.pt", conf=0.5, device="cpu")
    assert built == ["fake.pt", "fake.pt"]  # one per (model, conf, device, half)


def test_unknown_model_type_is_rejected():
    with pytest.raises(TypeError):
        api.detector_from(42, device="cpu")


def test_torchvision_model_object_gets_its_adapter():
    torchvision = pytest.importorskip("torchvision")
    net = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_320_fpn(
        weights=None, weights_backbone=None, num_classes=3
    )
    adapter = api.detector_from(net, conf=0.4, device="cpu")
    assert type(adapter).__name__ == "TorchvisionAdapter" and adapter.score_threshold == 0.4


@pytest.mark.parametrize(
    "weights, head", [("yolo11n.pt", "Detect"), ("rtdetr-l.pt", "RTDETRDecoder")]
)
def test_ultralytics_weights_by_name(weights, head, monkeypatch):
    pytest.importorskip("ultralytics")
    if not Path(weights).exists():
        pytest.skip(f"{weights} not downloaded")
    monkeypatch.setattr(api, "_DETECTORS", {})
    adapter = api.detector_from(weights, device="cpu")
    assert type(adapter.model.model.model[-1]).__name__ == head
    det = easi.predict(_image(), weights, device="cpu")
    assert det.names and det.names[0] == "person"
    if importlib.util.find_spec("supervision") is not None:
        assert det.to_supervision().data.get("class_name") is not None or len(det) == 0


def test_half_auto_is_fp16_for_ultralytics_only(monkeypatch):
    seen = {}
    monkeypatch.setattr(api, "_DETECTORS", {})
    for name in ("_build_torchvision", "_build_huggingface"):
        monkeypatch.setattr(api, name, lambda n, c, d, h, name=name: seen.setdefault(name, h) or n)
    monkeypatch.setattr(
        api, "_build_ultralytics", lambda w, c, h, ml: seen.setdefault("ul", h) or w
    )
    for model in ("torchvision:fcos_resnet50_fpn", "hf:PekingU/rtdetr_r50vd", "yolo11n.pt"):
        api.detector_from(model, device="cpu")  # half defaults to "auto"
    assert seen == {"_build_torchvision": False, "_build_huggingface": False, "ul": "auto"}
    seen.clear()
    monkeypatch.setattr(api, "_DETECTORS", {})
    api.detector_from("torchvision:fcos_resnet50_fpn", device="cpu", half=True)
    assert seen == {"_build_torchvision": True}


def test_multi_label_reaches_ultralytics_and_is_refused_elsewhere(monkeypatch):
    seen = []
    monkeypatch.setattr(api, "_DETECTORS", {})
    monkeypatch.setattr(api, "_build_ultralytics", lambda w, c, h, ml: seen.append(ml) or w)
    api.detector_from("yolo11n.pt", device="cpu")
    api.detector_from("yolo11n.pt", device="cpu", multi_label=True)  # its own cache entry
    assert seen == [False, True]
    with pytest.raises(ValueError, match="Ultralytics"):
        api.detector_from("torchvision:fcos_resnet50_fpn", device="cpu", multi_label=True)
    with pytest.raises(ValueError, match="Ultralytics"):
        api.detector_from(bright_region_detector, device="cpu", multi_label=True)


def test_predict_accepts_lists_for_sizes(monkeypatch):
    monkeypatch.setattr(api, "_ENGINES", {})
    image = torch.zeros((3, 128, 128), dtype=torch.uint8)
    for _ in range(2):
        easi.predict(
            image, bright_region_detector, slice_size=[64, 64], overlap_ratio=[0.2, 0.2],
            device="cpu",
        )  # fmt: skip
    assert len(api._ENGINES) == 1


def test_predict_reuses_the_adapter_of_a_model_object(monkeypatch):
    class Model:
        model = object()

    built = []
    monkeypatch.setattr(api, "_OBJECT_ADAPTERS", {})
    monkeypatch.setattr(api, "_is_ultralytics", lambda m: isinstance(m, Model))
    monkeypatch.setattr(
        api, "detector_from", lambda *args: built.append(args) or bright_region_detector
    )
    image = torch.zeros((3, 64, 64), dtype=torch.uint8)
    model = Model()
    for conf in (0.25, 0.25, 0.5):
        easi.predict(image, model, conf=conf, device="cpu")
    assert len(built) == 2
    model.model = object()  # new weights: a new adapter
    easi.predict(image, model, device="cpu")
    assert len(built) == 3
    for _ in range(10):
        easi.predict(image, Model(), device="cpu")
    assert len(api._OBJECT_ADAPTERS) == api._MAX_OBJECT_ADAPTERS


@pytest.mark.parametrize("channels", [2, 5])
def test_load_image_rejects_other_channel_counts(channels):
    with pytest.raises(ValueError, match="channels"):
        easi.load_image(torch.zeros((8, 8, channels), dtype=torch.uint8).numpy(), "cpu")


def test_load_image_drops_alpha():
    rgba = torch.zeros((8, 8, 4), dtype=torch.uint8).numpy()
    assert easi.load_image(rgba, "cpu").shape == (3, 8, 8)


@pytest.mark.parametrize("channels", [2, 5])
def test_load_image_rejects_other_tensor_channel_counts(channels):
    with pytest.raises(ValueError, match="channels"):
        easi.load_image(torch.zeros((channels, 8, 8), dtype=torch.uint8), "cpu")


def test_load_image_normalizes_tensor_channels():
    gray = torch.arange(64, dtype=torch.uint8).reshape(1, 8, 8)
    assert torch.equal(easi.load_image(gray, "cpu"), gray.expand(3, -1, -1))
    rgba = torch.arange(256, dtype=torch.uint8).reshape(4, 8, 8)
    assert torch.equal(easi.load_image(rgba, "cpu"), rgba[:3])


def test_clear_cache_forgets_models_and_engines(monkeypatch):
    built = []

    def build(*args):
        built.append(args[0])
        return lambda batch: [(torch.zeros(0, 4), torch.zeros(0), torch.zeros(0))] * len(batch)

    monkeypatch.setattr(api, "_build", build)
    easi.clear_cache()
    image = torch.zeros(3, 64, 64)
    easi.predict(image, "model.pt", device="cpu")
    easi.predict(image, "model.pt", device="cpu")
    assert built == ["model.pt"]
    easi.clear_cache()
    assert not api._DETECTORS and not api._ENGINES and not api._OBJECT_ADAPTERS
    easi.predict(image, "model.pt", device="cpu")
    assert built == ["model.pt", "model.pt"]
    easi.clear_cache()


def test_torchvision_rejects_non_model_attribute():
    pytest.importorskip("torchvision")
    with pytest.raises(ValueError, match="unknown torchvision detection model"):
        api.detector_from("torchvision:__builtins__", device="cpu")
    with pytest.raises(ValueError, match="unknown torchvision detection model"):
        api.detector_from("torchvision:nonexistent_model_xyz", device="cpu")


def test_string_caches_are_bounded_and_thread_safe(monkeypatch):
    monkeypatch.setattr(api, "_DETECTORS", {})
    monkeypatch.setattr(api, "_ENGINES", {})
    monkeypatch.setattr(api, "_MAX_DETECTORS", 3)
    monkeypatch.setattr(api, "_MAX_ENGINES", 3)
    monkeypatch.setattr(api, "_build", lambda m, c, d, h, ml: bright_region_detector)

    for i in range(5):
        api.detector_from(f"m{i}.pt", device="cpu")
    assert len(api._DETECTORS) == 3

    image = torch.zeros((3, 64, 64), dtype=torch.uint8)
    image[:, 10:20, 10:20] = 255
    barrier = threading.Barrier(4)

    def run_one(i):
        barrier.wait(timeout=5)
        return easi.predict(image, "shared.pt", slice_size=32 + (i % 4), device="cpu")

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(run_one, range(12)))
    assert len(results) == 12
    assert all(r.boxes.tolist() == [[10, 10, 20, 20]] for r in results)
    assert len(api._ENGINES) == 3
    easi.clear_cache()


def test_slow_build_does_not_block_cache_lookups(monkeypatch):
    started = threading.Event()
    release = threading.Event()
    monkeypatch.setattr(api, "_DETECTORS", {})

    def slow_build(m, c, d, h, ml):
        if m == "slow.pt":
            started.set()
            assert release.wait(timeout=5)
        return bright_region_detector

    monkeypatch.setattr(api, "_build", slow_build)
    assert api.detector_from("fast.pt", device="cpu") is bright_region_detector

    with ThreadPoolExecutor(max_workers=2) as pool:
        slow_fut = pool.submit(api.detector_from, "slow.pt", device="cpu")
        assert started.wait(timeout=5)
        # Cache hit on another key must not block while slow.pt is building.
        fast_fut = pool.submit(api.detector_from, "fast.pt", device="cpu")
        assert fast_fut.result(timeout=2) is bright_region_detector
        release.set()
        assert slow_fut.result(timeout=5) is bright_region_detector
    easi.clear_cache()


def test_load_image_enforces_max_pixels_after_decode(tmp_path, monkeypatch):
    pil_image = pytest.importorskip("PIL.Image")
    import easi.image as img_mod

    # As for a format whose header the pre-check cannot read. A PNG, since torchvision 0.17
    # decodes only JPEG and PNG.
    path = tmp_path / "small.png"
    pil_image.new("RGB", (8, 8)).save(path)
    monkeypatch.setattr(img_mod, "_peek_image_size", lambda data: None)
    monkeypatch.setattr(img_mod, "MAX_IMAGE_PIXELS", 10)
    with pytest.raises(ValueError, match="MAX_IMAGE_PIXELS"):
        easi.load_image(path, "cpu")


def test_load_image_rejects_oversized_png_header(tmp_path):
    bomb = tmp_path / "bomb.png"
    ihdr = struct.pack(">I4sII", 13, b"IHDR", 40_000, 40_000) + b"\x08\x02\x00\x00\x00"
    bomb.write_bytes(b"\x89PNG\r\n\x1a\n" + ihdr)
    with pytest.raises(ValueError, match="MAX_IMAGE_PIXELS"):
        easi.load_image(bomb, "cpu")


def test_load_image_rejects_oversized_jpeg_header(tmp_path):
    bomb = tmp_path / "bomb.jpg"
    # Minimal JPEG SOI + >200 KB of APP1 metadata + SOF0 segment claiming 40000 x 40000.
    app1_payload = b"\x00" * 60_000
    app1 = b"\xff\xe1" + struct.pack(">H", len(app1_payload) + 2) + app1_payload
    sof0 = struct.pack(">BHHB", 0x08, 40_000, 40_000, 3)
    seg = b"\xff\xc0" + struct.pack(">H", len(sof0) + 2) + sof0
    bomb.write_bytes(b"\xff\xd8" + app1 * 4 + seg + b"\xff\xd9")
    with pytest.raises(ValueError, match="MAX_IMAGE_PIXELS"):
        easi.load_image(bomb, "cpu")


def test_load_image_rejects_oversized_jpeg_with_stray_bytes(tmp_path):
    bomb = tmp_path / "stray.jpg"
    # Junk between segments, which libjpeg skips with a warning, must not hide the size.
    app1 = b"\xff\xe1" + struct.pack(">H", 4) + b"\x00\x00"
    sof0 = struct.pack(">BHHB", 0x08, 40_000, 40_000, 3)
    seg = b"\xff\xc0" + struct.pack(">H", len(sof0) + 2) + sof0
    bomb.write_bytes(b"\xff\xd8" + app1 + b"\x00\x12" + seg + b"\xff\xd9")
    with pytest.raises(ValueError, match="MAX_IMAGE_PIXELS"):
        easi.load_image(bomb, "cpu")


def test_image_size_peek_needs_no_numpy_bridge(tmp_path, monkeypatch):
    from easi.image import _peek_image_size

    def no_numpy(self, *args, **kwargs):
        raise RuntimeError("Numpy is not available")

    monkeypatch.setattr(torch.Tensor, "numpy", no_numpy)
    monkeypatch.setattr(torch.Tensor, "tolist", no_numpy)
    header = b"\x89PNG\r\n\x1a\n" + struct.pack(">I4sII", 13, b"IHDR", 300, 200)
    data = torch.frombuffer(bytearray(header), dtype=torch.uint8)
    assert _peek_image_size(data) == (300, 200)
    assert _peek_image_size(data[:0]) is None


def test_load_image_missing_and_corrupt_files(tmp_path):
    with pytest.raises((FileNotFoundError, RuntimeError), match="No such file"):
        easi.load_image(tmp_path / "does_not_exist.png", "cpu")
    bad = tmp_path / "corrupt.png"
    bad.write_bytes(b"not an image at all")
    with pytest.raises((ValueError, RuntimeError)):
        easi.load_image(bad, "cpu")


@pytest.mark.parametrize(
    "kind", ["str_png", "path_jpg", "pil", "numpy_hwc", "numpy_fortran", "gray", "rgba", "4d"]
)
def test_predict_accepts_all_user_input_types(kind, tmp_path):
    import numpy as np
    import torchvision

    base = (_image() * 255).to(torch.uint8)  # [3, 600, 1000]
    hwc = base.permute(1, 2, 0).numpy().copy()
    tol = 0.0
    if kind == "str_png":
        path = tmp_path / "sample.png"
        torchvision.io.write_png(base, str(path))
        inp = str(path)
    elif kind == "path_jpg":
        path = tmp_path / "sample.jpg"
        torchvision.io.write_jpeg(base, str(path), quality=98)
        inp = path
        tol = 4.0  # lossy JPEG edge
    elif kind == "pil":
        inp = pytest.importorskip("PIL.Image").fromarray(hwc)
    elif kind == "numpy_hwc":
        inp = hwc
    elif kind == "numpy_fortran":
        inp = np.asfortranarray(hwc)
    elif kind == "gray":
        inp = hwc[..., 0]
    elif kind == "rgba":
        alpha = np.full((600, 1000, 1), 128, dtype=np.uint8)
        inp = np.concatenate([hwc, alpha], axis=2)
    else:
        inp = _image()[None]

    det = easi.predict(inp, bright_region_detector, device="cpu")
    assert det.image_size == (1000, 600)
    assert len(det) == 1
    torch.testing.assert_close(
        det.boxes, torch.tensor([[600.0, 100.0, 700.0, 160.0]]), atol=tol, rtol=0
    )


def test_detector_from_real_adapters_without_mocks():
    torchvision = pytest.importorskip("torchvision")
    tv_net = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_320_fpn(
        weights=None, weights_backbone=None, num_classes=3
    )
    with pytest.raises(ValueError, match="Ultralytics"):
        api.detector_from(tv_net, device="cpu", multi_label=True)
    det = easi.predict(_image(), tv_net, conf=0.9, device="cpu")
    assert det.image_size == (1000, 600) and det.device.type == "cpu"

    ultralytics = pytest.importorskip("ultralytics")
    yolo = ultralytics.YOLO("yolo11n.yaml")
    adapter = api.detector_from(yolo, conf=0.5, device="cpu", multi_label=True)
    assert adapter.multi_label is True and len(adapter.names) == 80
    easi.clear_cache()


def test_predict_rejects_invalid_device():
    with pytest.raises((RuntimeError, ValueError)):
        easi.predict(_image(), bright_region_detector, device="not_a_device")
