"""GPU-native sliced inference for high-resolution object detection."""

from easi.adapters import (
    HuggingFaceAdapter,
    TorchDetector,
    TorchvisionAdapter,
    UltralyticsAdapter,
    export_tensorrt,
)
from easi.api import clear_cache, detector_from, predict
from easi.compat import get_sliced_prediction
from easi.core import EASI
from easi.detections import Detections
from easi.grid import SliceWindow, calculate_slice_grid, windows_to_tensor
from easi.image import FrameBufferRegistration, load_image, register_frame_buffer
from easi.postprocess import (
    batched_nms,
    box_iou_ios,
    drop_covered_cut_boxes,
    drop_edge_pieces,
    fuse,
    merge_views,
    seam_fuse,
    wbf,
)
from easi.profiling import StageTimer
from easi.slicing import (
    CanvasDetections,
    SliceBatch,
    concat_detections,
    to_canvas,
    yield_slice_batches,
)

__version__ = "0.1.1"

__all__ = [
    "Detections",
    "HuggingFaceAdapter",
    "TorchDetector",
    "EASI",
    "TorchvisionAdapter",
    "UltralyticsAdapter",
    "clear_cache",
    "detector_from",
    "export_tensorrt",
    "get_sliced_prediction",
    "predict",
    "load_image",
    "register_frame_buffer",
    "FrameBufferRegistration",
    "CanvasDetections",
    "SliceBatch",
    "SliceWindow",
    "StageTimer",
    "batched_nms",
    "box_iou_ios",
    "calculate_slice_grid",
    "concat_detections",
    "drop_covered_cut_boxes",
    "drop_edge_pieces",
    "fuse",
    "merge_views",
    "seam_fuse",
    "to_canvas",
    "wbf",
    "windows_to_tensor",
    "yield_slice_batches",
]
