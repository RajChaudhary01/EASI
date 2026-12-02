# Adapters

An adapter wraps a model so the engine can call it on a batch of tiles. Any callable that maps a
`[B, 3, h, w]` batch to `B` tuples of `(boxes, scores, labels)` works as well.

::: easi.TorchDetector

::: easi.UltralyticsAdapter

::: easi.TorchvisionAdapter

::: easi.HuggingFaceAdapter

::: easi.export_tensorrt
