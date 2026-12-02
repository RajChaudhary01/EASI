---
title: API reference
description: "API reference for EASI (easi-cv): easi.predict, the EASI engine, detector adapters, Detections and post-processing."
---

# API reference

Everything below is importable from the top-level `easi` package.

| Name | What it is |
|---|---|
| [`easi.predict`](predict.md) | One call: image and model in, `Detections` out |
| [`EASI`](engine.md) | The engine: tiling, batching, fusion and every option |
| [Adapters](adapters.md) | `UltralyticsAdapter`, `TorchvisionAdapter`, `HuggingFaceAdapter`, `TorchDetector` |
| [`Detections`](detections.md) | The result: boxes, scores, labels, conversions |
| [Post-processing](postprocess.md) | `fuse`, `seam_fuse`, `wbf`, `batched_nms` and friends |
| [Utilities](utilities.md) | Image loading, frame buffers, tile grids, timing, SAHI compatibility |

The reference is generated from the docstrings in `src/easi`.
