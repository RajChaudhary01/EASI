---
title: "EASI (easi-cv): sliced inference for small object detection"
description: "EASI (easi-cv) is a GPU-native sliced inference library for small object detection in 4K and 8K images: tiles cut on the GPU, one box for objects cut by a tile edge. pip install easi-cv."
hide:
  - navigation
  - toc
---

<div class="hero" markdown>

<span class="eyebrow">v0.1.1 · CPU · Apple MPS · CUDA · ROCm</span>

# Sliced inference that stays on the GPU

Run any detector on 4K and 8K drone, aerial, satellite and CCTV frames without shrinking them.
EASI cuts the frame on the GPU, detects overlapping tiles in batches, and merges objects cut by
a tile edge back into one box.

`pip install easi-cv`

[Get started](installation.md){ .md-button .md-button--primary }
[API reference](api/index.md){ .md-button }
[Benchmarks](benchmarks/results.md){ .md-button }
[:simple-googlecolab: Try on Colab](https://colab.research.google.com/github/RajChaudhary01/EASI/blob/main/examples/quickstart.ipynb){ .md-button .colab }
[Run VisDrone on Kaggle T4](https://www.kaggle.com/code/rajchaudhary01/easi-4-3x-fps-yolo11-v8-0-07-ap-vs-sahi){ .md-button }

</div>

<div class="stats" markdown>
<div markdown><strong>43 FPS</strong><span>on 4K, yolo11n, RTX 3090</span></div>
<div markdown><strong>up to 2.3x</strong><span>faster than Ultralytics' tiling</span></div>
<div markdown><strong>up to 5x</strong><span>faster than SAHI</span></div>
</div>

![Animation: first the result, two partial boxes for one car and then one fused box; then how it happens: the frame cut into overlapping tiles, two neighbouring tiles A (red) and B (dark red), a zoom onto the car on their overlap, what each tile sees, and the two pieces fused into one box](assets/seam-fusion-card.webp){ .home-figure }

*Same frame, same detector. The car is wider than the tile overlap, so two tiles each see a part of
it: standard tiling and NMS keep two partial boxes, EASI merges them into one.*

## The problem it solves

A 4K frame holds 8.3 million pixels. Resized for a 640 px detector, about 230 thousand are left, and
a 30 px car shrinks to 5 px. Sliced inference ([SAHI](https://github.com/obss/sahi), Akyon et al.,
ICIP 2022) wins those pixels back by running the detector on overlapping tiles. It brings two
problems of its own: dozens of tiles take time, and anything lying on a tile edge comes out in
pieces. EASI addresses both.

![One car cut by a tile seam: tiled NMS keeps two partial boxes, one per tile; EASI fuses them into one box. YOLO11n, 640 px tiles with 20% overlap, other detections hidden](assets/seam-before-after.jpg){ .home-figure }

*The same car in both panels. Photo: [Tyrone Madera](https://commons.wikimedia.org/wiki/File:Dodger_Stadium_Parking_Lot_%28Full%29.jpg), Wikimedia Commons, CC BY-SA 4.0; cropped, tiles and boxes added.*


<div class="grid cards" markdown>

-   :material-memory:{ .lg .middle } **Cut on the GPU, stay on the GPU**

    ---

    Tiles are cropped from the frame tensor in batches and stay on the device until detection is
    done: 23.0 ms for a 4K frame (yolo11n, FP16, RTX 3090).

-   :material-vector-union:{ .lg .middle } **One car, one box**

    ---

    A piece cut by a tile edge merges only with a box from another tile that continues past the
    cut, so two cars parked bumper-to-bumper on a seam stay two cars.

-   :material-puzzle-outline:{ .lg .middle } **Bring your own detector**

    ---

    Ultralytics (YOLO, RT-DETR, TensorRT/ONNX exports), torchvision, Hugging Face Transformers,
    or any callable.

</div>

## How it compares

| | **EASI** | obss/sahi | supervision | Ultralytics tile |
|---|:---:|:---:|:---:|:---:|
| Tiled inference on a frame already on the GPU | ![yes](assets/icon-yes.svg) | ![no](assets/icon-no.svg) | ![no](assets/icon-no.svg) | ![no](assets/icon-no.svg) |
| Tiles in batches | ![yes](assets/icon-yes.svg) | ![yes](assets/icon-yes.svg) | ![yes](assets/icon-yes.svg) | ![yes](assets/icon-yes.svg) |
| Seam-aware handling of cut objects | ![yes](assets/icon-yes.svg) | ![no](assets/icon-no.svg) | ![no](assets/icon-no.svg) | ![partial](assets/icon-partial.svg) |
| Plug in any detector as a plain callable | ![yes](assets/icon-yes.svg) | ![partial](assets/icon-partial.svg) | ![yes](assets/icon-yes.svg) | ![no](assets/icon-no.svg) |

What "partial" means and which versions were checked: [methods](benchmarks/METHODS.md#feature-comparison).

Frames per second (higher is better) at three frame sizes, and the time for one 4K frame
(lower is better). yolo11n, same weights, tiles and batch size in every library.

=== "1080p"

    <div class="bars">
      <div class="bar-row"><span class="bar-label">EASI</span><span class="bar-track"><span class="bar-fill easi" style="width:100.0%"></span></span><span class="bar-value">155 fps</span></div>
      <div class="bar-row"><span class="bar-label">supervision</span><span class="bar-track"><span class="bar-fill" style="width:38.1%"></span></span><span class="bar-value">59 fps</span></div>
      <div class="bar-row"><span class="bar-label">Ultralytics tile</span><span class="bar-track"><span class="bar-fill" style="width:38.1%"></span></span><span class="bar-value">59 fps</span></div>
      <div class="bar-row"><span class="bar-label">obss/sahi</span><span class="bar-track"><span class="bar-fill" style="width:20.0%"></span></span><span class="bar-value">31 fps</span></div>
    </div>

=== "4K"

    <div class="bars">
      <div class="bar-row"><span class="bar-label">EASI</span><span class="bar-track"><span class="bar-fill easi" style="width:100.0%"></span></span><span class="bar-value">43 fps</span></div>
      <div class="bar-row"><span class="bar-label">Ultralytics tile</span><span class="bar-track"><span class="bar-fill" style="width:44.2%"></span></span><span class="bar-value">19 fps</span></div>
      <div class="bar-row"><span class="bar-label">supervision</span><span class="bar-track"><span class="bar-fill" style="width:41.9%"></span></span><span class="bar-value">18 fps</span></div>
      <div class="bar-row"><span class="bar-label">obss/sahi</span><span class="bar-track"><span class="bar-fill" style="width:20.5%"></span></span><span class="bar-value">8.8 fps</span></div>
    </div>

=== "8K"

    <div class="bars">
      <div class="bar-row"><span class="bar-label">EASI</span><span class="bar-track"><span class="bar-fill easi" style="width:100.0%"></span></span><span class="bar-value">9.5 fps</span></div>
      <div class="bar-row"><span class="bar-label">Ultralytics tile</span><span class="bar-track"><span class="bar-fill" style="width:52.6%"></span></span><span class="bar-value">5.0 fps</span></div>
      <div class="bar-row"><span class="bar-label">supervision</span><span class="bar-track"><span class="bar-fill" style="width:48.4%"></span></span><span class="bar-value">4.6 fps</span></div>
      <div class="bar-row"><span class="bar-label">obss/sahi</span><span class="bar-track"><span class="bar-fill" style="width:23.2%"></span></span><span class="bar-value">2.2 fps</span></div>
    </div>

=== "One 4K frame (ms)"

    <div class="bars">
      <div class="bar-row"><span class="bar-label">EASI</span><span class="bar-track"><span class="bar-fill easi" style="width:20.2%"></span></span><span class="bar-value">23.0 ms</span></div>
      <div class="bar-row"><span class="bar-label">Ultralytics tile</span><span class="bar-track"><span class="bar-fill" style="width:45.7%"></span></span><span class="bar-value">51.9 ms</span></div>
      <div class="bar-row"><span class="bar-label">supervision</span><span class="bar-track"><span class="bar-fill" style="width:48.1%"></span></span><span class="bar-value">54.6 ms</span></div>
      <div class="bar-row"><span class="bar-label">obss/sahi</span><span class="bar-track"><span class="bar-fill" style="width:100.0%"></span></span><span class="bar-value">113.6 ms</span></div>
    </div>

Setup and full tables under [Benchmarks](benchmarks/results.md).

## Runs on the GPU you have

| Platform | GPU | One 4K frame, yolo11n | Compared with |
|---|---|---|---|
| NVIDIA CUDA | RTX 3090 | 23.0 ms (FP16) | 51.9 ms for Ultralytics tiling |
| AMD ROCm | Radeon RX 9070 XT | 41.8 ms (FP16) | 64.4 ms for Ultralytics tiling |
| Apple MPS | M3 Pro | 169 ms (FP32) | 210 ms for Ultralytics tiling |

Setup and full tables: [AMD](benchmarks/2026-11-16-amd-rx9070xt.md),
[Apple](benchmarks/2026-11-27-apple-m3-pro.md), [all results](benchmarks/results.md).

On smaller cards (yolo11s, FP16) EASI runs 61 fps at 1080p on an RTX 4060 Ti 8 GB and 30 fps on a free Kaggle T4, 1.3-1.5x the next fastest library: [low-end GPUs](benchmarks/2026-12-03-low-end-t4-4060ti.md).

## Two calls to a result

=== "One call"

    ```python
    import easi

    det = easi.predict("drone_4k.jpg", "yolo11n.pt")  # CUDA → MPS → CPU
    det.boxes, det.scores, det.labels, det.names
    det.to_supervision()  # or det.to_coco(image_id=1)
    ```

=== "A video stream"

    ```python
    from easi import EASI, UltralyticsAdapter, load_image

    detector = UltralyticsAdapter("yolo11n.pt", conf=0.25)  # FP16 on CUDA by default
    engine = EASI(slice_size=640, overlap_ratio=0.2, batch_size=8)  # the defaults
    det = engine.predict(load_image("frame.jpg", "cuda"), detector)
    ```

=== "From SAHI"

    ```python
    # from sahi.predict import get_sliced_prediction
    from easi.compat import get_sliced_prediction

    result = get_sliced_prediction("image.jpg", detection_model, slice_height=640, slice_width=640)
    ```

## Works with

| Backend | Pass as `model` |
|---|---|
| Ultralytics YOLO / RT-DETR | `"yolo11n.pt"`, `"rtdetr-l.pt"`, or an export such as `"yolo11n.engine"` |
| torchvision | `"torchvision:fasterrcnn_resnet50_fpn_v2"` |
| Hugging Face Transformers | `"hf:PekingU/rtdetr_r50vd"` |
| Your own model | any callable: `[B, 3, h, w]` in, `B` tuples of `(boxes, scores, labels)` out |

## Where to go next

<div class="grid cards" markdown>

-   :material-rocket-launch-outline:{ .lg .middle } **Installation**

    ---

    `pip install easi-cv`, the extras, and the setup the benchmarks ran with.

    [:octicons-arrow-right-24: Install](installation.md)

-   :material-tune-variant:{ .lg .middle } **Options and evidence**

    ---

    Every option measured for v0.1.0, with the numbers behind it.

    [:octicons-arrow-right-24: Options](OPTIONS.md)

-   :material-code-braces:{ .lg .middle } **API reference**

    ---

    `easi.predict`, the `EASI` engine, adapters, detections and post-processing.

    [:octicons-arrow-right-24: Reference](api/index.md)

-   :material-swap-horizontal:{ .lg .middle } **Migrate from SAHI or supervision**

    ---

    Only the slicing and merging step changes; drop-in snippets.

    [:octicons-arrow-right-24: Migrate](MIGRATION.md)

-   :material-chart-line:{ .lg .middle } **Benchmarks**

    ---

    Speed and accuracy against obss/sahi, supervision and Ultralytics tiling.

    [:octicons-arrow-right-24: Results](benchmarks/results.md)

-   :material-source-branch:{ .lg .middle } **Threads and streams**

    ---

    What is safe to share between threads, and one engine per video stream.

    [:octicons-arrow-right-24: Threads](THREADS.md)

</div>
