"""Sliced YOLO inference on one image with easi.

    pip install "easi-cv[ultralytics]"
    python examples/quickstart.py path/to/large_image.jpg

Downloads yolo11n.pt on first run (via Ultralytics).
"""

from __future__ import annotations

import sys
import time

import torch

from easi import EASI, UltralyticsAdapter, load_image


def main(path: str) -> None:
    image = load_image(path)  # [3, H, W] uint8 on CUDA → MPS → CPU
    detector = UltralyticsAdapter("yolo11n.pt", conf=0.25)
    engine = EASI(slice_size=640, overlap_ratio=0.2, batch_size=8)  # the defaults

    engine.predict(image, detector)  # warm-up
    if image.device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    detections = engine.predict(image, detector)
    if image.device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    _, height, width = image.shape
    print(f"{width}x{height} on {image.device}: {len(detections)} objects in {elapsed:.3f}s")
    names = detector.names
    for box, score, label in zip(
        detections.boxes.tolist(), detections.scores.tolist(), detections.labels.tolist(),
        strict=True,
    ):  # fmt: skip
        print(f"  {names[label]:>12s} {score:.2f} {[round(v) for v in box]}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
