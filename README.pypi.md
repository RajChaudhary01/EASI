<div align="center">

# EASI: Edge-Aware Sliced Inference

[![CI](https://github.com/RajChaudhary01/EASI/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/RajChaudhary01/EASI/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/easi-cv.svg)](https://pypi.org/project/easi-cv/)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-3776AB)](https://github.com/RajChaudhary01/EASI/blob/main/pyproject.toml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://github.com/RajChaudhary01/EASI/blob/main/LICENSE)
[![Platforms](https://img.shields.io/badge/platforms-CPU%20%7C%20Apple%20MPS%20%7C%20CUDA%20%7C%20ROCm-1f4fd8)](https://github.com/RajChaudhary01/EASI/blob/main/docs/benchmarks/results.md)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Docs](https://img.shields.io/badge/docs-easi.rajchaudhary.in-1f4fd8)](https://easi.rajchaudhary.in)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RajChaudhary01/EASI/blob/main/examples/quickstart.ipynb)
[![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/rajchaudhary01/easi-4-3x-fps-yolo11-v8-0-07-ap-vs-sahi)

**GPU-native sliced inference for high-resolution object detection, in pure PyTorch.**<br>
**43 FPS on 4K** · **2.3x faster than Ultralytics' tiling** · **up to 5x faster than SAHI**

*Status: v0.1.1, tested on CPU, Apple MPS (M3 Pro), NVIDIA CUDA and AMD ROCm (Radeon RX 9070 XT). The CUDA and ROCm checks and every benchmark number are from v0.1.0; 0.1.1 changes none of them.*

Run any detector on 4K and 8K drone, aerial, satellite and CCTV images without shrinking them: EASI
slices the frame on the GPU, detects overlapping tiles in batches, and merges objects cut by a tile
edge back into one box. It is an alternative to SAHI for sliced (tiled) inference and small object
detection.

</div>

![Animation: first the result, two partial boxes for one car and then one fused box; then how it happens: the frame cut into overlapping tiles, two neighbouring tiles A (blue) and B (orange), a zoom onto the car on their overlap, what each tile sees, and the two pieces fused into one box](https://raw.githubusercontent.com/RajChaudhary01/EASI/main/docs/assets/seam-fusion-card.webp)

*Same frame, same detector. The car is wider than the tile overlap, so two tiles each see a part
of it: standard tiling and NMS keep **two partial boxes**, EASI merges them into **one**.*

<sub>Crop from the benchmark photo. Photo: [Tyrone
Madera](https://commons.wikimedia.org/wiki/File:Dodger_Stadium_Parking_Lot_%28Full%29.jpg), Wikimedia
Commons, CC BY-SA 4.0; cropped, tiles and boxes added (the figure is CC BY-SA 4.0, the code is
Apache-2.0).</sub>

## Why

![One car cut by a tile seam: tiled NMS keeps two partial boxes, one per tile; EASI fuses them into one box. YOLO11n, 640 px tiles with 20% overlap, other detections hidden](https://raw.githubusercontent.com/RajChaudhary01/EASI/main/docs/assets/seam-before-after.jpg)

A 4K frame holds 8.3 million pixels. Resized for a 640 px detector, about 230 thousand are left, and
a 30 px car shrinks to 5 px. That is how small objects vanish from drone, satellite and 4K/8K imagery.

Sliced inference ([SAHI](https://github.com/obss/sahi), Akyon et al., ICIP 2022) wins those pixels
back by running the detector on overlapping tiles. It brings two problems of its own: dozens of
tiles take time, and anything lying on a tile edge comes out in pieces. EASI addresses both.

- **Cut on the GPU, stay on the GPU.** Tiles are cropped from the frame tensor in batches and stay
  on the device until detection is done: **23.0 ms for a 4K frame** (yolo11n, FP16, RTX 3090), with
  the frame starting in CPU memory.
- **One car, one box.** A piece cut by a tile edge merges only with a box from another tile that
  continues past the cut, so two cars parked bumper-to-bumper on a seam stay two cars. The small
  merge runs wherever it is faster: CPU for most frames, GPU for very crowded ones.
- **Bring your own detector.** Ultralytics (YOLO, RT-DETR, TensorRT/ONNX exports), torchvision,
  Hugging Face Transformers, or any callable.
- **AMD GPUs too.** On an **AMD Radeon RX 9070 XT** (ROCm, native Windows), EASI was the fastest
  of the four libraries in every measured row: **41.8 ms for a 4K frame** with yolo11n (FP16),
  against 64.4 ms for Ultralytics tiling. One pass on an earlier build:
  [AMD results and setup](https://github.com/RajChaudhary01/EASI/blob/main/docs/benchmarks/2026-11-16-amd-rx9070xt.md).
- **Apple Silicon too.** On an **Apple M3 Pro** GPU (MPS), EASI was the fastest of the four
  libraries in every measured row: **169 ms for a 4K frame** with yolo11n (FP32), against
  210 ms for Ultralytics tiling: [Apple results and setup](https://github.com/RajChaudhary01/EASI/blob/main/docs/benchmarks/2026-11-27-apple-m3-pro.md).

## How it compares

| | **EASI** | obss/sahi | supervision | Ultralytics tile |
|---|:---:|:---:|:---:|:---:|
| Tiled inference on a frame already on the GPU | ![yes](https://raw.githubusercontent.com/RajChaudhary01/EASI/main/docs/assets/icon-yes.svg) | ![no](https://raw.githubusercontent.com/RajChaudhary01/EASI/main/docs/assets/icon-no.svg) | ![no](https://raw.githubusercontent.com/RajChaudhary01/EASI/main/docs/assets/icon-no.svg) | ![no](https://raw.githubusercontent.com/RajChaudhary01/EASI/main/docs/assets/icon-no.svg) |
| Tiles in batches | ![yes](https://raw.githubusercontent.com/RajChaudhary01/EASI/main/docs/assets/icon-yes.svg) | ![yes](https://raw.githubusercontent.com/RajChaudhary01/EASI/main/docs/assets/icon-yes.svg) | ![yes](https://raw.githubusercontent.com/RajChaudhary01/EASI/main/docs/assets/icon-yes.svg) | ![yes](https://raw.githubusercontent.com/RajChaudhary01/EASI/main/docs/assets/icon-yes.svg) |
| Seam-aware handling of cut objects | ![yes](https://raw.githubusercontent.com/RajChaudhary01/EASI/main/docs/assets/icon-yes.svg) | ![no](https://raw.githubusercontent.com/RajChaudhary01/EASI/main/docs/assets/icon-no.svg) | ![no](https://raw.githubusercontent.com/RajChaudhary01/EASI/main/docs/assets/icon-no.svg) | ![partial](https://raw.githubusercontent.com/RajChaudhary01/EASI/main/docs/assets/icon-partial.svg) |
| Plug in any detector as a plain callable | ![yes](https://raw.githubusercontent.com/RajChaudhary01/EASI/main/docs/assets/icon-yes.svg) | ![partial](https://raw.githubusercontent.com/RajChaudhary01/EASI/main/docs/assets/icon-partial.svg) | ![yes](https://raw.githubusercontent.com/RajChaudhary01/EASI/main/docs/assets/icon-yes.svg) | ![no](https://raw.githubusercontent.com/RajChaudhary01/EASI/main/docs/assets/icon-no.svg) |

What "Partial" means and which versions were checked:
[methods](https://github.com/RajChaudhary01/EASI/blob/main/docs/benchmarks/METHODS.md#feature-comparison).

Frames per second at 1080p, 4K and 8K, with the same weights, tiles and batch size (setup under
[Benchmarks](https://github.com/RajChaudhary01/EASI#benchmarks); click for the full tables):

[![Frames per second at 1080p, 4K and 8K: EASI 155, 43 and 9.5 fps, the next fastest library 59, 19 and 5.0 fps](https://raw.githubusercontent.com/RajChaudhary01/EASI/main/docs/assets/speed-fps.svg)](https://github.com/RajChaudhary01/EASI/blob/main/docs/benchmarks/results.md#speed-at-other-frame-sizes)

On smaller GPUs the lead holds: with yolo11s in FP16, EASI runs 61, 16 and 3.6 fps at 1080p, 4K and 8K on an
RTX 4060 Ti 8 GB (1.4-1.5x the next fastest library) and 30, 7.4 and 1.6 fps on a free Kaggle T4 (1.3-1.5x).
Both hosts had about 4 CPU cores, and the 4060 Ti is faster than a laptop RTX 4050:
[setup and caveats](https://github.com/RajChaudhary01/EASI#on-a-low-end-gpu).

The same 4K frame in each library, on one time scale:

![One 4K frame per library: EASI 23.0 ms, Ultralytics tile 51.9, supervision 54.6, obss/sahi 113.6; stage split for EASI and obss/sahi, total only for the other two](https://raw.githubusercontent.com/RajChaudhary01/EASI/main/docs/assets/library-time.svg)

## Install

```bash
# core: torch and torchvision, torchvision models and your own callables
pip install easi-cv

# for the Quickstart: YOLO / RT-DETR weights and the compiled merge
pip install "easi-cv[ultralytics,fast]"
```

The second command is **the setup the benchmarks ran with**. Extras add the rest:

| Extra | Adds |
|---|---|
| `ultralytics` | YOLO and RT-DETR weights and exports |
| `transformers` | Hugging Face detectors (`"hf:..."`) |
| `supervision` | `det.to_supervision()` |
| `sahi` | the obss/sahi package, for using it alongside `easi.compat` |
| `fast` | Numba, for the compiled CPU merge: same boxes, less time; one compile of several seconds on first use. NumPy 2.5 needs Numba 0.67 or newer (`pip install -U numba`) |
| `all` | everything above |

Or [try it in the browser first](https://colab.research.google.com/github/RajChaudhary01/EASI/blob/main/examples/quickstart.ipynb), on Colab's free T4 GPU.
The [notebook](https://github.com/RajChaudhary01/EASI/blob/main/examples/quickstart.ipynb)
runs plain YOLO, obss/sahi, supervision and EASI on a VisDrone image, checks every box against
the labels as correct, wrong or missed, and times each method.
There is also a [Kaggle version](https://github.com/RajChaudhary01/EASI/blob/main/examples/quickstart_kaggle.ipynb)
of it, plus a live [548-image VisDrone benchmark on Kaggle T4](https://www.kaggle.com/code/rajchaudhary01/easi-4-3x-fps-yolo11-v8-0-07-ap-vs-sahi)
comparing `plain YOLO`, `obss/sahi`, `supervision`, `Ultralytics (tile=640)`, and `EASI` across `yolo11s` and `yolov8x`.
Download and import either notebook (*File → Import Notebook*) with a **GPU T4 x2** session and Internet on.

## Quickstart

```python
import easi

det = easi.predict("drone_4k.jpg", "yolo11n.pt")  # CUDA → MPS → CPU
det.boxes, det.scores, det.labels, det.names
det.to_supervision()  # or det.to_coco(image_id=1)
```

`model` can be Ultralytics weights or exports (`"yolo11n.pt"`, `"rtdetr-l.pt"`,
`"yolo11n.engine"`), `"torchvision:fasterrcnn_resnet50_fpn_v2"`, `"hf:PekingU/rtdetr_r50vd"`,
a model object, or any callable mapping a `[B, 3, h, w]` batch to `B` tuples of
`(boxes, scores, labels)`.

Reuse one engine for a video stream:

```python
from easi import EASI, UltralyticsAdapter, load_image

detector = UltralyticsAdapter("yolo11n.pt", conf=0.25)  # FP16 on CUDA by default
engine = EASI(slice_size=640, overlap_ratio=0.2, batch_size=8)  # the defaults
det = engine.predict(load_image("frame.jpg", "cuda"), detector)
```

Frames that are already GPU tensors (a GPU video decoder, a camera pipeline) go in **with no copy
to the CPU**: pass a `[3, H, W]` RGB tensor, uint8 or float in `[0, 1]`.

```python
for frame in gpu_frames:  # torch.Tensor on "cuda", [3, H, W] RGB
    det = engine.predict(frame, detector)
```

NumPy arrays must be **RGB**. OpenCV reads BGR, so convert first (`frame[..., ::-1]`): BGR input
runs without error but **detects worse**.

**FP16 is the default on CUDA** for Ultralytics models (FP32 on Apple MPS and the CPU;
`half=False` for FP32). In the v0.1 release run at the default batch of 8, yolo11n at 4K on an
RTX 3090 took **18.0 ms in FP16** against 35.6 ms in FP32 with the frame already on the GPU, and
23.5 against 41.2 ms from CPU memory. The Benchmarks table below uses batch 16, so its
times differ slightly.

Input formats, pinned buffers and mixed precision: [Quickstart: inputs and precision](https://github.com/RajChaudhary01/EASI/blob/main/docs/QUICKSTART.md).

## How it works

![EASI pipeline: frame, tiles on the GPU, detector batch, seam-aware fusion](https://raw.githubusercontent.com/RajChaudhary01/EASI/main/docs/assets/how-it-works-cards.svg)

1. **Slice on the device.** Tiles are cropped from the frame tensor in batches, with a
   configurable overlap, and **never leave the device**.
2. **Detect in batches.** One detector call per batch of tiles, on the same GPU.
3. **Fuse across seams.** Boxes from neighbouring tiles are compared along the seam; a piece cut
   by an edge merges only with the piece that continues past it. A final clean-up drops leftover
   edge pieces that a fuller box covers (`edge_cleanup="aggressive"` removes more, `"off"` keeps
   them all).

<details>
<summary><b>Technical detail:</b> every step with its rule</summary>

![One 3840x2160 frame from pixels to boxes: an 8 by 4 grid of 32 tiles, batches of 8, the detector, shifting boxes to frame coordinates with cut-side flags, then five fusion rules (tile NMS, drop covered, seam fuse, weighted box fusion, edge clean-up) and the final detections](https://raw.githubusercontent.com/RajChaudhary01/EASI/main/docs/assets/pipeline-detail.svg)

</details>

Where one 4K frame spends its time (yolo11n, FP16, RTX 3090): **the detector takes 71%** of the time (16.4 of 23.0 ms).

![GPU pipeline: upload 4.8 ms, prepare 0.2, slice 0.7, detect 16.4, shift 0.8, fuse 0.4; 23.0 ms per 4K frame from CPU memory, 18.6 ms with the frame already on the GPU](https://raw.githubusercontent.com/RajChaudhary01/EASI/main/docs/assets/gpu-pipeline.svg)

## Tuning

The defaults are the fastest general choice; **most jobs need nothing here**. One line per goal,
with the measurements behind each in [Options and the evidence](https://github.com/RajChaudhary01/EASI/blob/main/docs/OPTIONS.md).

| Goal | Setting | What changes |
|---|---|---|
| More speed at 4K/8K on a 24 GB GPU | `batch_size=32` | **6-16% less time than the default batch of 8** at 4K/8K, more GPU memory; no gain at 1080p |
| Let EASI pick the batch size | `batch_size="auto"` | up to 16 tiles per call; avoids out-of-memory on small GPUs, can be slower there |
| Most accuracy for the time | `full_frame_size=1280` | one more pass over the whole image at 1280 px: VisDrone val AP **0.3503 vs 0.3341** (fine-tuned yolo11s, FP16; separate FP16 accuracy run, not on the results page), 6-10 ms more per frame |
| Small, crowded objects | `zoom_size=1280` | VisDrone val AP **0.3624 vs 0.3341** (+2.83); +50-70% time at 1080p-8K, about 2.5x per image on VisDrone val's smaller frames (fine-tuned yolo11s, FP16) |
| Higher AP over all scores | `multi_label=True` | AP **+1.13 to +1.49** (fine-tuned yolo11s/n, FP16, VisDrone val and test-dev; separate multi-label runs, not on the results page), longer fusion; for ranking metrics, not a fixed threshold |
| Fewer wrong boxes at tile edges | `edge_cleanup="aggressive"` | removes more edge pieces and loses fewer real objects than the first rule |
| More accuracy, slower | `flip_tta=True` | **+0.02 to +0.77 AP** on all 13 COCO-trained models tested (VisDrone val; the fine-tuned model in the figure below gains +1.06); about **2x the time** with YOLO models |
| Fewer tiles | `overlap_ratio=0.1` | **12.5% fewer tiles** at 4K, 17% at 8K, none at 1080p; loses 0.26 AP or less against 20% overlap on the 10 VisDrone caches tested (chart below) |
| No warm-up on the first frames | `UltralyticsAdapter(..., compile=False)` | skips the CUDA graph the default builds on the first call per batch size (**tens of seconds**, once) |

The full-pass, zoom and multi-label numbers, and the figure below, come from one set of FP16 accuracy runs of the same fine-tuned weights, so they share the 0.3341 baseline. Of these studies the results page prints only the zoom row. The evidence for each is described in [Options and the evidence](https://github.com/RajChaudhary01/EASI/blob/main/docs/OPTIONS.md).

![Accuracy modes: VisDrone val AP for default, flip TTA, multi-label, full-frame pass, zoom and the combination](https://raw.githubusercontent.com/RajChaudhary01/EASI/main/docs/assets/accuracy-modes.svg)

The opt-in modes add low-score boxes, so at one fixed confidence (0.3) they show lower precision than the default. That is the threshold, not more mistakes: cut each setting where it finds as many correct boxes as the default, and zoom makes 13% fewer wrong boxes on test-dev and 17% fewer on val ([Precision at matched recall](https://github.com/RajChaudhary01/EASI/blob/main/docs/benchmarks/results.md#precision-at-matched-recall-yolo11s-visdrone-tiles-640-px-tiles-fp16)).

![Wrong boxes per 100 correct ones at the default's recall, VisDrone test-dev and val, fine-tuned yolo11s FP16: zoom 1280 makes 13% fewer on test-dev and 17% fewer on val](https://raw.githubusercontent.com/RajChaudhary01/EASI/main/docs/assets/wrong-boxes.svg)

Seam fusion is what makes low overlap affordable. Cutting the overlap from 20% to 10% costs the fine-tuned yolo11s 0.13 AP on VisDrone val and 0.15 on test-dev, and the join's gain over the same merge without it grows as the overlap shrinks: +0.11 AP at 20%, +0.32 at 10% and +1.12 at 0% on val (paired 95% intervals exclude 0). EASI also beats tiled NMS and Ultralytics' `merge_tiles` at every overlap tested. All models, overlaps and the false-box check are on the [results page](https://github.com/RajChaudhary01/EASI/blob/main/docs/benchmarks/results.md#tile-overlap-and-the-seam-join).

![AP against tile overlap, fine-tuned yolo11s on VisDrone val and test-dev: EASI loses the least as the overlap shrinks](https://raw.githubusercontent.com/RajChaudhary01/EASI/main/docs/assets/overlap-ap.svg)

## Benchmarks

- **Speed:** yolo11n on a 3840 x 2160 frame, 640 px tiles at 20% overlap, batch 16, median of
  10 timed calls after 2 warm-ups.
- **Accuracy:** fine-tuned yolo11s on VisDrone test-dev, FP16.
- **Fair comparison:** **the same weights, tiles, thresholds and batch size** for every library.

Every number below comes from the generated
[results page](https://github.com/RajChaudhary01/EASI/blob/main/docs/benchmarks/results.md).
EASI's column is in bold.

<!-- results:start -->
|  | EASI | supervision | obss/sahi | Ultralytics tile |
|---|---:|---:|---:|---:|
| Speed, yolo11n 4K FP16, frame from CPU (ms/frame) | **23.0** | 54.6 | 113.6 | 51.9 |
| Speed, yolo11n 4K FP16, frame already on GPU (ms/frame) | **18.6** |  |  |  |
| Speed, TensorRT yolo11n 4K, frame from CPU (ms/frame) | **19.2** | 46.0 | 105.4 | 43.1 |
| Speed, TensorRT yolo11n 4K, frame already on GPU (ms/frame) | **13.9** |  |  |  |
| Accuracy, yolo11s-visdrone-tiles at 640 px tiles, VisDrone test-dev, FP16 (AP / AP50) | **0.262 / 0.438** | 0.251 / 0.425 | 0.251 / 0.425 | 0.262 / 0.435 |
| Seam AP gain over NMS, x100 [95% CI] | **+1.84 [+1.63, +2.09]** |  |  |  |
<!-- results:end -->

obss/sahi is shown as it runs at this confidence threshold (0.05): below 0.1 it switches from
its GreedyNMM merge to NMS on IoU by itself. With GreedyNMM forced it scores 0.220 / 0.384
(AP / AP50).

**The fine-tuned model.** `yolo11s-visdrone-tiles` is yolo11s fine-tuned from its COCO weights on
VisDrone train (all 10 classes) for 30 epochs, on full images plus 640 px tiles, with input size 640
and batch 16. Every library in the comparison uses the same weights.
`yolo11s-visdrone-tiles320` follows the same recipe with 320 px tiles enlarged to 640. Both are
on Hugging Face: [RajChaudhary01/easi-visdrone-yolo11](https://huggingface.co/RajChaudhary01/easi-visdrone-yolo11).
They carry VisDrone's non-commercial research terms. To train your own, run this from a clone of this repository after
`pip install -e ".[benchmarks]"` (it downloads VisDrone, about 1.4 GB, into `data/visdrone`):

```bash
python benchmarks/train_visdrone.py --model yolo11s.pt --tiles 640 --epochs 30 --batch 16 --device 0
```

**Held-out check on SODA-D**, street scenes that played no part in choosing the defaults (1,004
val images, every fifth; COCO yolo11s, 640 px tiles, FP32, Apple M3 Pro): EASI scored **0.184**
AP, against 0.172 for supervision and 0.120 for obss/sahi with its GreedyNMM merge forced (its
NMS merge and Ultralytics tiling were not run there). EASI's merge beat NMS on the same tiles in all 500 bootstrap resamples: +1.21 AP
x100, 95% CI [+0.69, +1.70].

On an AMD RX 9070 XT (native Windows, ROCm 7.14 preview, one pass, earlier build), yolo11n at 4K
took 41.8 ms with EASI, against 64.4 ms for Ultralytics tiling, 78.5 ms for supervision and
130.0 ms for obss/sahi: [AMD results and setup](https://github.com/RajChaudhary01/EASI/blob/main/docs/benchmarks/2026-11-16-amd-rx9070xt.md).

On an Apple M3 Pro GPU (MPS, FP32), the same 4K frame took 169 ms with EASI, against
210 ms for Ultralytics tiling, 214 ms for supervision and 253 ms for obss/sahi; on the CPU
alone the four are close: [Apple results and setup](https://github.com/RajChaudhary01/EASI/blob/main/docs/benchmarks/2026-11-27-apple-m3-pro.md).

- **Frame from CPU** is the **like-for-like row**: every library starts from a NumPy frame in CPU
  memory.
- **Frame already on GPU** is EASI given a frame that is already a GPU tensor (from a GPU
  video decoder, say), which the other three libraries' tiled inference does not accept.

The speed run had Numba installed (`easi-cv[fast]`).

What each time includes, and how the accuracy is scored: [methods](https://github.com/RajChaudhary01/EASI/blob/main/docs/benchmarks/METHODS.md).

![yolo11n 4K frame time: EASI 23.0 ms, Ultralytics tile 51.9, supervision 54.6, obss/sahi 113.6, with TensorRT bars](https://raw.githubusercontent.com/RajChaudhary01/EASI/main/docs/assets/speed-4k.svg)

The same chart at 1080p and 8K, and the speed vs accuracy charts at 1080p, are on the
[results page](https://github.com/RajChaudhary01/EASI/blob/main/docs/benchmarks/results.md#speed-at-other-frame-sizes).

### On a low-end GPU

yolo11s in FP16, 640 px tiles at 20% overlap, batch 8, frame from CPU memory, the same weights, tiles and
confidence for every library, median of 10 frames. Frames per second, higher is better.

![Frames per second at 1080p, 4K and 8K on an RTX 4060 Ti 8 GB: EASI 61, 16 and 3.6 fps, the next fastest library 40, 11 and 2.5 fps](https://raw.githubusercontent.com/RajChaudhary01/EASI/main/docs/assets/speed-low-end-4060ti.svg)

![Frames per second at 1080p, 4K and 8K on a Kaggle T4: EASI 30, 7.4 and 1.6 fps, the next fastest library 21, 5.4 and 1.3 fps](https://raw.githubusercontent.com/RajChaudhary01/EASI/main/docs/assets/speed-low-end-t4.svg)

- **What these are.** A free Kaggle T4 with 4 vCPUs, and a rented RTX 4060 Ti 8 GB on an i7-7700K with a
  3.84-core CPU quota. Neither is a laptop RTX 4050: the 4060 Ti is faster, and the CPU slice is smaller than a
  typical gaming laptop's, so read the numbers as a rough floor.
- **Smaller model, bigger lead.** With yolo11n the lead is 1.6-2.0x on both cards, and with TensorRT engines EASI stays ahead by a smaller margin.
- **Memory.** EASI uses more GPU memory than the others because it runs tiles in batches: 1.4-1.8 GiB against
  about 0.55-0.6 GiB at the driver. It fits in 8 GB, and every run with PyTorch's allocator capped at 4 and 6 GiB
  finished.
- **Few cores.** supervision's threaded mode collapses on 4 cores (0.5 fps at 4K on the 4060 Ti).

Every library, the batch sweep, TensorRT, memory and run-to-run drift:
[low-end results page](https://github.com/RajChaudhary01/EASI/blob/main/docs/benchmarks/2026-12-03-low-end-t4-4060ti.md).

4K frame time and AP per library, side by side (VisDrone10 in a chart: all 10 VisDrone classes,
for fine-tuned models):

![4K frame time and AP per library, yolo11s COCO weights, VisDrone val: EASI has the shortest time, its full-frame 1280 variant the highest AP](https://raw.githubusercontent.com/RajChaudhary01/EASI/main/docs/benchmarks/results-speed-vs-ap-coco.svg)

![4K frame time and AP per library, fine-tuned yolo11s-visdrone-tiles, VisDrone val: EASI has the shortest time, its zoom 1280 variant (timed in a separate run) the highest AP](https://raw.githubusercontent.com/RajChaudhary01/EASI/main/docs/benchmarks/results-speed-vs-ap-finetuned.svg)

<details>
<summary>The same comparison at FP32, and with 320 px tiles</summary>

FP32, fine-tuned yolo11s, 640 px tiles:

![4K frame time and AP per library at FP32, fine-tuned yolo11s-visdrone-tiles, VisDrone val: EASI has the shortest time and the highest AP](https://raw.githubusercontent.com/RajChaudhary01/EASI/main/docs/benchmarks/results-speed-vs-ap-finetuned-fp32.svg)

FP16, COCO yolo11s, 320 px tiles (obss/sahi with its GreedyNMM merge forced; no NMS run at
320 px):

![4K frame time and AP per library with 320 px tiles, yolo11s COCO weights, VisDrone val: EASI has the shortest time, its full-frame 1280 variant the highest AP](https://raw.githubusercontent.com/RajChaudhary01/EASI/main/docs/benchmarks/results-speed-vs-ap-coco-320.svg)

FP16, yolo11s-visdrone-tiles320 (trained on 320 px tiles), 320 px tiles (obss/sahi with
GreedyNMM forced, as above):

![4K frame time and AP per library with 320 px tiles, yolo11s-visdrone-tiles320, VisDrone10 val: EASI has the shortest time and the highest AP](https://raw.githubusercontent.com/RajChaudhary01/EASI/main/docs/benchmarks/results-speed-vs-ap-finetuned-320.svg)

</details>

Per-model rows, 1080p and 8K, batch and overlap sweeps, every accuracy mode and the paired
bootstrap: [full results](https://github.com/RajChaudhary01/EASI/blob/main/docs/benchmarks/results.md).

## Works with

![Four ways to pass a model (Ultralytics YOLO or RT-DETR, torchvision, Hugging Face Transformers, your own callable), one easi.predict call, and the Detections you get back](https://raw.githubusercontent.com/RajChaudhary01/EASI/main/docs/assets/works-with.svg)

| Backend | Pass as `model` |
|---|---|
| Ultralytics YOLO / RT-DETR | `"yolo11n.pt"`, `"rtdetr-l.pt"`, or an export such as `"yolo11n.engine"` |
| torchvision | `"torchvision:fasterrcnn_resnet50_fpn_v2"` |
| Hugging Face Transformers | `"hf:PekingU/rtdetr_r50vd"` |
| Your own model | any callable: `[B, 3, h, w]` in, `B` tuples of `(boxes, scores, labels)` out |

On NVIDIA, `easi.export_tensorrt("yolo11n.pt")` builds an engine for the current GPU, driver and
TensorRT version; engines do not move between machines with a different stack.

RF-DETR loads through Hugging Face, with a Transformers version that includes it (tried with
5.24.1). Set `slice_size` to the model's input size, 384 px for the nano model:

```python
det = easi.predict("aerial.jpg", "hf:Roboflow/rf-detr-nano", slice_size=384)
```

On VisDrone val, RF-DETR nano scored clearly higher with 384 px tiles than with the 640 px
default; smaller tiles mean more of them, so each image takes longer.

Speed on one 4K frame across 15 detectors (FP16, batch 16, RTX 3090). EASI is 1.1x to 2.3x faster
than the next fastest library, and about 2x or more on the nano YOLO models:

![One 4K frame per detector: EASI is the fastest on all 15, from 2.26x on yolo11n to 1.10x on torchvision Faster R-CNN, against the next fastest library](https://raw.githubusercontent.com/RajChaudhary01/EASI/main/docs/assets/speed-models.svg)

Benchmarked for sliced inference on 4K frames: YOLOv5, YOLOv8, YOLOv10, YOLO11, YOLO12, YOLO26,
RT-DETR, Faster R-CNN, RetinaNet, FCOS and DETR.

<details>
<summary>The same numbers as a table</summary>

| Model | EASI, ms per 4K frame | Next fastest library, ms | EASI is faster by |
|---|---:|---:|---:|
| YOLOv5nu | 22.5 | 49.4 (Ultralytics tile) | 2.20x |
| YOLOv8n | 23.3 | 50.2 (Ultralytics tile) | 2.15x |
| YOLOv10n | 23.3 | 48.7 (Ultralytics tile) | 2.09x |
| YOLO11n | 23.0 | 51.9 (Ultralytics tile) | 2.26x |
| YOLO12n | 26.2 | 57.1 (Ultralytics tile) | 2.18x |
| YOLO26n | 24.0 | 48.7 (Ultralytics tile) | 2.03x |
| YOLO11s | 36.9 | 66.2 (Ultralytics tile) | 1.79x |
| YOLO11m | 76.0 | 110.5 (Ultralytics tile) | 1.45x |
| YOLO11x | 173.3 | 227.5 (Ultralytics tile) | 1.31x |
| RT-DETR-L | 139.9 | 165.0 (Ultralytics tile) | 1.18x |
| Faster R-CNN R50 (torchvision) | 552.0 | 606.5 (supervision) | 1.10x |
| RetinaNet R50 (torchvision) | 415.6 | 474.2 (supervision) | 1.14x |
| FCOS R50 (torchvision) | 519.7 | 596.1 (supervision) | 1.15x |
| RT-DETR R50 (Hugging Face) | 265.7 | 372.9 (obss/sahi) | 1.40x |
| DETR R50 (Hugging Face) | 294.6 | 658.8 (obss/sahi) | 2.24x |

</details>

## Coming from SAHI or supervision

```python
# from sahi.predict import get_sliced_prediction
from easi.compat import get_sliced_prediction

result = get_sliced_prediction("image.jpg", detection_model, slice_height=640, slice_width=640)
result.object_prediction_list
```

For supervision's `InferenceSlicer`, replace the slicer and its callback with
`easi.predict(image, model)` and convert back with `det.to_supervision()`. Details, including the
differences from sahi: [Migrating](https://github.com/RajChaudhary01/EASI/blob/main/docs/MIGRATION.md).

## Threads and streams

**One detector and one `EASI` per thread.** Never share an `UltralyticsAdapter` (it holds the
network and a replayed CUDA graph); sharing one `EASI` with a stateless detector is safe.

`batch_size="auto"` measures device-wide memory, so keep a fixed batch size with threads.
The reasoning and the thread-count caveat: [Threads and streams](https://github.com/RajChaudhary01/EASI/blob/main/docs/THREADS.md).

## Limits and caveats

- **Merge memory at extreme box counts.** Pairwise fusion runs in chunks. On a synthetic
  13k x 4k frame the merge peaked at about 4.5 GB with 40,000-70,000 raw boxes (CPU, earlier
  build, 2026-11-11), where supervision's NMS needed about 20 GB at 20,000 boxes and grows with
  their square. At that size the merge is slow: 56 s at 70,000 boxes.
- **Fusion is mostly CPU work.** The merge is Python-bound; threads do not speed it up. For throughput,
  run one process per stream.
- **TensorRT engines are tied to the stack.** Build them on the machine that will run them.
- **Small GPUs.** `batch_size=32` and `batch_size="auto"` were slower than the default 8 on a
  12 GB RTX 3060 for some models; the default stays 8.
- **GPU memory on small cards.** EASI batches tiles, so it needs about 1.4-1.8 GiB at the driver for yolo11s
  FP16 against about 0.55-0.6 GiB for the others. It ran on a 4060 Ti 8 GB and, with PyTorch's allocator capped
  at 4 and 6 GiB, on a T4; the cap does not shrink the CUDA context, so that is a hint, not proof, for a 6 GB card.
- **320 px tiles need a model trained for them.** A model trained on 640 px tiles can lose AP at
  320 px, and 320 px tiles cost 2.5-4x the time (RTX 3090, FP16, 1080p-8K).
- **Large-image pixel limit.** `easi.load_image` rejects images larger than
  `easi.image.MAX_IMAGE_PIXELS` (512M pixels by default). Set `easi.image.MAX_IMAGE_PIXELS = None`
  to load larger orthomosaics or satellite frames.

## Related work

- **[SAHI](https://github.com/obss/sahi)** (Akyon et al., ICIP 2022) introduced slicing-aided
  inference for small objects. EASI follows the same idea, but runs the tiles on the GPU in
  batches and joins objects cut by a tile seam instead of keeping their pieces.
- **OBS, Overlapping Box Suppression** (Kos, *Foundations of Computing and Decision Sciences*
  50(3), 2025; code in [SegTrackDetect](https://github.com/deepdrivepl/SegTrackDetect)) is the
  closest published box-level merge. It clips each box to the other tiles and deletes
  overlapping detections there, where EASI joins the pieces into one box. On cached detections
  of 17 detectors (42 detector and dataset combinations: VisDrone val and test-dev, DOTA val),
  EASI's default merge gained **+0.90** AP x100 over NMS on average, against +0.61 for OBS with
  class matching and +0.08 for OBS as published. In a paired bootstrap, EASI scored higher than
  OBS as published on all 42, and higher than OBS with class matching on 40, with 2 ties. Our
  port of OBS is
  [`benchmarks/obs_baseline.py`](https://github.com/RajChaudhary01/EASI/blob/main/benchmarks/obs_baseline.py).
- **SCAHI** (Becker et al., "When Does Sliced Inference Pay Off?",
  [arXiv 2611.12657](https://arxiv.org/abs/2611.12657), 2026) fuses the detector's raw outputs
  before NMS, giving less weight near tile borders. It needs those raw outputs, while EASI works
  on the final boxes of any detector, including query-based ones such as RT-DETR. We have not
  compared the two yet.

## Roadmap

v0.1 ships the fast default and the measured accuracy modes. Planned next, in the order the
measurements point to:

- **Accuracy:** choose the default full-frame pass size from the time-vs-AP sweep, and take a
  "second look" at objects that no tile saw whole.
- **Time:** larger batches by default on big GPUs, a cheaper fusion step, upload of the next
  video frame during detection, selective flip TTA.
- **Formats and hardware:** TensorRT for torchvision and Hugging Face models, INT8/FP8, masks
  and rotated boxes, video in, Jetson and data-center GPU tables.
- **To research, not promised:** GeoTIFF input for images too large to load into memory at once.
- **Training:** slice-aware fine-tuning tools and a head that predicts "cut by the tile edge".

The evidence behind each line, the numbers, and what was tried and dropped:
[Roadmap notes](https://github.com/RajChaudhary01/EASI/blob/main/docs/ROADMAP_NOTES.md).

## FAQ

### Is EASI more accurate than SAHI?

<details>
<summary>Yes on VisDrone: 0.262 AP against 0.251 for obss/sahi.</summary>

With a fine-tuned yolo11s on VisDrone test-dev (640 px tiles, FP16), EASI scored **0.262** AP.
obss/sahi and supervision both scored 0.251. For obss/sahi that is its NMS merge, which it
switches to by itself at this confidence threshold; with its GreedyNMM merge forced it scored
0.220. Ultralytics tiling also reached 0.262, so EASI and Ultralytics tie on AP at default
settings. EASI's opt-in flip pass reached 0.272, at about twice EASI's time per image.

</details>

### Can I keep my SAHI code?

<details>
<summary><code>easi.compat</code> offers <code>get_sliced_prediction</code>; check the differences first.</summary>

`easi.compat` offers `get_sliced_prediction` under the same name. Check the
[differences from sahi](https://github.com/RajChaudhary01/EASI/blob/main/docs/MIGRATION.md) first.

</details>

### Do I need an NVIDIA GPU, or does EASI work on AMD and Mac?

<details>
<summary>No NVIDIA GPU needed: tested on CPU, Apple MPS, NVIDIA CUDA and AMD ROCm.</summary>

No NVIDIA GPU is needed. EASI is tested on CPU, Apple MPS, NVIDIA CUDA and AMD ROCm. On a Mac it
uses the Apple GPU on its own: [Apple results and setup](https://github.com/RajChaudhary01/EASI/blob/main/docs/benchmarks/2026-11-27-apple-m3-pro.md). On AMD it was
tested on a Radeon RX 9070 XT under native Windows; Linux uses PyTorch's ROCm wheels but has not
been run on an AMD card. The speed figures in this README come from an RTX 3090 unless they name
another device: see [AMD results and setup](https://github.com/RajChaudhary01/EASI/blob/main/docs/benchmarks/2026-11-16-amd-rx9070xt.md).

</details>

### Does EASI run well on a low-end or budget GPU?

<details>
<summary>Yes: 61 fps at 1080p on an RTX 4060 Ti 8 GB and 30 fps on a free Kaggle T4, yolo11s FP16.</summary>

With the same weights, tiles and confidence, EASI was 1.4-1.5x the next fastest library on an RTX 4060 Ti 8 GB
(61, 16 and 3.6 fps at 1080p, 4K and 8K) and 1.3-1.5x on a free Kaggle T4 (30, 7.4 and 1.6 fps). Both
hosts had about 4 CPU cores, and neither is a laptop RTX 4050, so treat the numbers as a rough floor. EASI uses
more GPU memory than the others (1.4-1.8 GiB against 0.55-0.6 GiB), which fits in 8 GB. See
[On a low-end GPU](https://github.com/RajChaudhary01/EASI#on-a-low-end-gpu) and the [full results page](https://github.com/RajChaudhary01/EASI/blob/main/docs/benchmarks/2026-12-03-low-end-t4-4060ti.md).

</details>

### Does EASI support segmentation masks, keypoints or rotated boxes (OBB)?

<details>
<summary>Not yet: EASI returns axis-aligned boxes only.</summary>

Not yet: EASI returns axis-aligned boxes only, and its DOTA scores use axis-aligned boxes too.
Masks and rotated boxes are on the [roadmap](https://github.com/RajChaudhary01/EASI#roadmap); keypoints are not.

</details>

### Is EASI's sliced inference speed just torch.compile?

<details>
<summary>No: with compile off it is still about twice as fast as Ultralytics tiling (4K, RTX 3090).</summary>

No. With compile off, one 4K frame with yolo11n (batch 16, FP16, RTX 3090, frame from CPU memory)
took **24.3 ms**, against 50.4 ms for Ultralytics tiling. On CUDA, compile is on by default and the
first call at each batch size takes tens of seconds; `UltralyticsAdapter(compile=False)` turns it
off.

</details>

### What is a faster alternative to SAHI?

<details>
<summary>EASI: 23.0 ms per 4K frame against 113.6 ms for obss/sahi (RTX 3090, yolo11n).</summary>

EASI. On one 4K frame with yolo11n (FP16, RTX 3090, frame from CPU memory, batch 16) it took
**23.0 ms**, against 113.6 ms for obss/sahi, 54.6 ms for supervision and 51.9 ms for Ultralytics
tiling. Other GPUs and detectors give other times: see [Benchmarks](https://github.com/RajChaudhary01/EASI#benchmarks).

</details>

### How do I detect small objects in 4K images with YOLO?

<details>
<summary>Run the model on overlapping tiles instead of a downscaled frame.</summary>

Run the model on overlapping tiles instead of a downscaled frame:

```python
# pip install "easi-cv[ultralytics,fast]"
import easi

det = easi.predict("drone_4k.jpg", "yolo11n.pt")
```

For small, crowded objects, `zoom_size=1280` runs busy tiles a second time at twice the size. It
costs more time: see [Tuning](https://github.com/RajChaudhary01/EASI#tuning).

</details>

### Why are YOLO tiles benchmarked at batch 16 when the default is 8?

<details>
<summary>Every library gets the same batch of 16; 8 is the safer default.</summary>

The speed table gives every library the same batch of 16. The default stays 8 because larger
batches were slower on a 12 GB RTX 3060 for some models. At batch 8 on the RTX 3090 (yolo11n, 4K,
FP16, frame from CPU memory), EASI took **23.5 ms**, against 57.3 ms for Ultralytics tiling,
61.4 ms for supervision and 119.8 ms for obss/sahi.

</details>

### Why does a GPU library merge boxes on the CPU?

<details>
<summary>Merging a few hundred boxes is faster on the CPU.</summary>

Merging is hundreds of tiny tensor operations on a few kilobytes of boxes, and on a GPU each one
costs a kernel launch. An RTX 3090 took 6-10 ms for 40-170 boxes, a laptop CPU 0.7-1.9 ms for
190-680. By default, frames with up to 4,096 raw boxes are merged on the CPU and more crowded ones
on the GPU; `postprocess_device` overrides this. `easi-cv[fast]` adds the compiled CPU merge.

</details>

### Can I run sliced inference on several video streams or threads?

<details>
<summary>Yes, with one detector and one <code>EASI</code> per thread.</summary>

Yes, with one detector and one `EASI` per thread; never share an `UltralyticsAdapter`.
`easi.predict` reuses the same adapter for the same model and settings, so don't call it from
several threads with an Ultralytics model. Threads don't speed up the merge: for throughput, run
one process per stream. See
[Threads and streams](https://github.com/RajChaudhary01/EASI/blob/main/docs/THREADS.md).

</details>

### Can I use EASI on CCTV or security camera video?

<details>
<summary>Yes, frame by frame; it has not been benchmarked on CCTV footage.</summary>

Yes. You decode the video (OpenCV, a GPU decoder), pass each frame to one reused engine, and
convert OpenCV's BGR to RGB first. Slicing helps when people or objects are small in a
high-resolution frame. Your detector still needs the classes you want: COCO weights have no
helmet or glove class, so safety-gear detection needs weights trained for it. The frame times
here exclude video decoding, accuracy has not been measured on CCTV data, and slicing does not
fix motion blur or poor light.

</details>

### Does EASI change my Ultralytics YOLO model, and does TensorRT work?

<details>
<summary>A <code>YOLO</code> object may be changed in place; TensorRT works through <code>easi.export_tensorrt</code>.</summary>

A `YOLO` object you pass is not copied: EASI may move its network to the device, fuse it and change
its precision in place. Pass the weights path instead to give EASI its own copy.

TensorRT engines work through `easi.export_tensorrt`. An engine runs only on the GPU model, driver
and TensorRT version it was built with, `full_frame_size` and `zoom_size` don't work with exported
models, and exported RT-DETR is not supported yet.

</details>

## Documentation

- **[Documentation site](https://easi.rajchaudhary.in)**: guides, API reference and benchmark results.
- [Documentation index](https://github.com/RajChaudhary01/EASI/blob/main/docs/README.md): the same pages as files in this repository.
- [Options and the evidence](https://github.com/RajChaudhary01/EASI/blob/main/docs/OPTIONS.md) ·
  [Quickstart: inputs and precision](https://github.com/RajChaudhary01/EASI/blob/main/docs/QUICKSTART.md) ·
  [Threads](https://github.com/RajChaudhary01/EASI/blob/main/docs/THREADS.md) ·
  [Migration](https://github.com/RajChaudhary01/EASI/blob/main/docs/MIGRATION.md)
- [Benchmark results](https://github.com/RajChaudhary01/EASI/blob/main/docs/benchmarks/results.md) ·
  [Methods](https://github.com/RajChaudhary01/EASI/blob/main/docs/benchmarks/METHODS.md) ·
  [Roadmap](https://github.com/RajChaudhary01/EASI/blob/main/docs/ROADMAP_NOTES.md)

## Development

```bash
pip install -e ".[all,dev]"
pytest
ruff check . && ruff format --check .
```

Run the benchmarks yourself:

```bash
pip install -e ".[benchmarks]"
python3 benchmarks/speed.py --image frame.jpg --models yolo11n.pt --resolutions 1080p 4k --batch 16
python3 benchmarks/accuracy.py --download --root data/visdrone --model yolo11n.pt --limit 100
```

The main scripts are `benchmarks/speed.py`, `benchmarks/accuracy.py`,
`benchmarks/fusion_ablation.py` (including the seam AP), `benchmarks/paired_bootstrap.py`
(confidence intervals), `benchmarks/nms_memory.py` (merge memory against boxes per frame).

The figures above come from `scripts/make_readme_assets.py`, which reads the generated results
page and the benchmark photo; the two time-and-AP charts come from `scripts/make_results.py`.

[Contributing](https://github.com/RajChaudhary01/EASI/blob/main/CONTRIBUTING.md) ·
[Changelog](https://github.com/RajChaudhary01/EASI/blob/main/CHANGELOG.md)

## License

Apache-2.0. Optional dependencies keep their own licenses: Ultralytics (YOLO, RT-DETR) is
AGPL-3.0, so using YOLO models through EASI's Ultralytics adapter is subject to Ultralytics'
terms, exactly as without EASI; torchvision and Hugging Face models carry theirs. The benchmark
datasets (VisDrone, DOTA, SODA-D) are for non-commercial research use.

The README figure
`seam-before-after.jpg` and the `seam-fusion*` animations are derivatives of CC BY-SA 4.0 photos and carry that licence (see
[image credits](https://github.com/RajChaudhary01/EASI/blob/main/docs/assets/CREDITS.md)).

## Citation

If you use EASI in a paper or report:

```bibtex
@software{easi2026,
  title  = {EASI: Edge-Aware Sliced Inference},
  author = {Chaudhary, Raj},
  year   = {2026},
  url    = {https://github.com/RajChaudhary01/EASI},
  note   = {GPU-native sliced inference for high-resolution object detection}
}
```

EASI is built on the idea of SAHI: F. C. Akyon, S. O. Altinuc, A. Temizel, "Slicing Aided
Hyper Inference and Fine-tuning for Small Object Detection", ICIP 2022.
