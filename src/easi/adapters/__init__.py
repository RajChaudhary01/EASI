"""Detector adapters that wrap common models into :class:`TorchDetector` callables."""

from easi.adapters.base import TorchDetector
from easi.adapters.huggingface import HuggingFaceAdapter
from easi.adapters.torchvision import TorchvisionAdapter
from easi.adapters.ultralytics import UltralyticsAdapter, export_tensorrt

__all__ = [
    "HuggingFaceAdapter",
    "TorchDetector",
    "TorchvisionAdapter",
    "UltralyticsAdapter",
    "export_tensorrt",
]
