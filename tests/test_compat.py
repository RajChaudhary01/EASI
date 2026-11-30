from __future__ import annotations

import sys

import numpy as np
import pytest
import torch
import torchvision

from easi import compat, load_image
from easi.compat import get_sliced_prediction

from conftest import bright_region_detector

OBJECT = [480, 100, 544, 160]


def _numpy_image():
    image = np.zeros((600, 1024, 3), dtype=np.uint8)
    x1, y1, x2, y2 = OBJECT
    image[y1:y2, x1:x2] = 255
    return image


def _boxes(result):
    return [[round(v) for v in p.bbox.to_xyxy()] for p in result.object_prediction_list]


@pytest.fixture
def no_sahi(monkeypatch):
    """Hide sahi so the built-in result type is used."""
    monkeypatch.setitem(sys.modules, "sahi", None)
    monkeypatch.setitem(sys.modules, "sahi.prediction", None)


def test_numpy_input_without_sahi(no_sahi, device):
    result = get_sliced_prediction(
        _numpy_image(), bright_region_detector, 512, 512, perform_standard_pred=False,
        verbose=0, device=device,
    )  # fmt: skip
    assert isinstance(result, compat.PredictionResult)
    assert _boxes(result) == [OBJECT]
    p = result.object_prediction_list[0]
    assert p.category.id == 0 and p.category.name == "0" and p.score.value == pytest.approx(1)
    assert (result.image_width, result.image_height) == (1024, 600)
    assert result.to_coco_predictions(image_id=3)[0]["bbox"] == [480, 100, 64, 60]
    assert "prediction" in result.durations_in_seconds


@pytest.mark.parametrize("kind", ["path", "pil", "tensor"])
def test_other_input_types(no_sahi, kind, tmp_path):
    image = _numpy_image()
    if kind == "path":
        path = tmp_path / "img.png"
        torchvision.io.write_png(torch.from_numpy(image).permute(2, 0, 1).contiguous(), str(path))
        image = str(path)
    elif kind == "pil":
        image = pytest.importorskip("PIL.Image").fromarray(image)
    else:
        image = torch.from_numpy(image).permute(2, 0, 1)
    result = get_sliced_prediction(image, bright_region_detector, verbose=0, device="cpu",
                                   perform_standard_pred=False)  # fmt: skip
    assert _boxes(result) == [OBJECT]


def test_exclude_classes_and_names(no_sahi):
    def detector(batch):
        out = bright_region_detector(batch)
        return [(b, s, torch.full_like(c, 3)) for b, s, c in out]

    detector.names = {3: "car"}
    args = dict(verbose=0, device="cpu", perform_standard_pred=False)
    result = get_sliced_prediction(_numpy_image(), detector, **args)
    assert result.object_prediction_list[0].category.name == "car"
    assert get_sliced_prediction(_numpy_image(), detector, exclude_classes_by_id=[3], **args) \
        .object_prediction_list == []  # fmt: skip
    assert get_sliced_prediction(_numpy_image(), detector, exclude_classes_by_name=["car"],
                                 **args).object_prediction_list == []  # fmt: skip


def test_verbose_prints_slice_count(no_sahi, capsys):
    get_sliced_prediction(_numpy_image(), bright_region_detector, device="cpu")
    assert "Performing prediction on 6 slices." in capsys.readouterr().out


def test_argument_validation(no_sahi):
    with pytest.raises(TypeError, match="unexpected"):
        get_sliced_prediction(_numpy_image(), bright_region_detector, not_an_option=1)
    with pytest.raises(ValueError):
        get_sliced_prediction(_numpy_image(), bright_region_detector, postprocess_type="X")
    with pytest.raises(TypeError):
        get_sliced_prediction(_numpy_image(), object())
    with pytest.warns(UserWarning, match="ignores"):
        get_sliced_prediction(_numpy_image(), bright_region_detector, slice_dir="out",
                              verbose=0, device="cpu")  # fmt: skip
    with pytest.warns(UserWarning, match="confidence_threshold"):
        get_sliced_prediction(_numpy_image(), bright_region_detector, confidence_threshold=0.5,
                              verbose=0, device="cpu")  # fmt: skip


@pytest.mark.parametrize("postprocess_type", ["GREEDYNMM", "NMM", "NMS", "LSNMS"])
def test_postprocess_types(no_sahi, postprocess_type):
    result = get_sliced_prediction(_numpy_image(), bright_region_detector, verbose=0,
                                   device="cpu", postprocess_type=postprocess_type,
                                   perform_standard_pred=False)  # fmt: skip
    if postprocess_type in ("GREEDYNMM", "NMM"):
        assert _boxes(result) == [OBJECT]
    else:
        # Plain NMS does not fuse the two 32 px fragments (IoU = 0.50 <= 0.50) with the whole box.
        assert set(map(tuple, _boxes(result))) == {
            (480, 100, 512, 160),
            (512, 100, 544, 160),
            tuple(OBJECT),
        }


@pytest.mark.parametrize("edge_cleanup", ["balanced", "aggressive", "off", True, False])
def test_edge_cleanup_option(no_sahi, edge_cleanup):
    result = get_sliced_prediction(
        _numpy_image(), bright_region_detector, verbose=0, device="cpu",
        edge_cleanup=edge_cleanup, perform_standard_pred=False,
    )  # fmt: skip
    assert _boxes(result) == [OBJECT]


def test_compat_empty_image_returns_empty_predictions(no_sahi):
    blank = np.zeros((600, 1024, 3), dtype=np.uint8)
    result = get_sliced_prediction(
        blank, bright_region_detector, verbose=0, device="cpu", perform_standard_pred=False
    )
    assert result.object_prediction_list == []
    assert result.to_coco_predictions(image_id=1) == []


# ---------------------------------------------------------------- with sahi installed


def test_returns_sahi_result_when_installed():
    prediction = pytest.importorskip("sahi.prediction")
    result = get_sliced_prediction(_numpy_image(), bright_region_detector, verbose=0,
                                   device="cpu", perform_standard_pred=False)  # fmt: skip
    assert isinstance(result, prediction.PredictionResult)
    assert isinstance(result.object_prediction_list[0], prediction.ObjectPrediction)
    assert _boxes(result) == [OBJECT]
    assert result.to_coco_predictions(image_id=1)[0]["bbox"] == [480, 100, 64, 60]


def test_tensor_image_with_sahi_result():
    pytest.importorskip("sahi.prediction")
    image = torch.from_numpy(_numpy_image()).permute(2, 0, 1)
    result = get_sliced_prediction(image, bright_region_detector, verbose=0, device="cpu")
    assert (result.image_width, result.image_height) == (1024, 600)


def test_sahi_ultralytics_model(device):
    pytest.importorskip("ultralytics")
    sahi_ultra = pytest.importorskip("sahi.models.ultralytics")
    from ultralytics import YOLO

    torch.manual_seed(0)
    model = sahi_ultra.UltralyticsDetectionModel(
        model=YOLO("yolo11n.yaml"), confidence_threshold=0.0, device=str(device)
    )
    image = (np.random.default_rng(0).random((640, 960, 3)) * 255).astype(np.uint8)
    result = get_sliced_prediction(image, model, slice_height=320, slice_width=320, verbose=0)
    assert len(result.object_prediction_list) > 0
    names = set(model.category_mapping.values())
    assert {p.category.name for p in result.object_prediction_list} <= names


def test_unsupported_sahi_model_type():
    pytest.importorskip("sahi")
    from sahi.models.base import DetectionModel

    class OtherModel(DetectionModel):
        def __init__(self):
            pass

    with pytest.raises(TypeError, match="does not support OtherModel"):
        get_sliced_prediction(_numpy_image(), OtherModel(), verbose=0)


# ---------------------------------------------------------------- image loading


def test_load_image_variants(tmp_path):
    rgb = np.zeros((4, 6, 3), dtype=np.uint8)
    rgb[..., 0] = 255
    assert load_image(rgb, "cpu").shape == (3, 4, 6)
    assert load_image(rgb[..., 0], "cpu").shape == (3, 4, 6)  # grayscale
    rgba = np.concatenate([rgb, np.full((4, 6, 1), 7, np.uint8)], axis=2)
    assert load_image(rgba, "cpu")[0].eq(255).all() and load_image(rgba, "cpu").shape[0] == 3
    assert load_image(torch.zeros(1, 3, 4, 6), "cpu").shape == (3, 4, 6)
    with pytest.raises(TypeError):
        load_image(42, "cpu")
    with pytest.raises(ValueError):
        load_image(torch.zeros(4, 6), "cpu")
    with pytest.raises(ValueError):
        load_image(np.zeros((2, 2, 2, 2)), "cpu")
