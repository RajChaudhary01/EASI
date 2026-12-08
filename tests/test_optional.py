"""A missing optional package says which extra to install."""

import sys

import pytest
import torch

from easi import Detections
from easi._optional import needs_extra
from easi.adapters import HuggingFaceAdapter, UltralyticsAdapter, export_tensorrt
from easi.adapters.huggingface import load_detector


def _to_supervision():
    empty = torch.zeros(0)
    return Detections(torch.zeros(0, 4), empty, empty.long(), (64, 64)).to_supervision()


@pytest.mark.parametrize(
    ("package", "call"),
    [
        ("ultralytics", lambda: UltralyticsAdapter("yolo11n.pt")),
        ("ultralytics", lambda: export_tensorrt("yolo11n.pt")),
        ("transformers", lambda: HuggingFaceAdapter("PekingU/rtdetr_r50vd")),
        ("transformers", lambda: load_detector("PekingU/rtdetr_r50vd")),
        ("supervision", _to_supervision),
    ],
)
def test_missing_package_names_the_extra(monkeypatch, package, call):
    monkeypatch.setitem(sys.modules, package, None)  # makes the import fail
    with pytest.raises(ModuleNotFoundError) as caught:
        call()
    assert f'pip install "easi-cv[{package}]"' in str(caught.value)
    assert caught.value.name == package


def test_other_missing_modules_pass_unchanged():
    original = ModuleNotFoundError("No module named 'lap'", name="lap")
    with pytest.raises(ModuleNotFoundError) as caught, needs_extra("ultralytics", "ultralytics"):
        raise original
    assert caught.value is original
