# Changelog

All notable changes to this project are documented here.

## Unreleased

- A missing `ultralytics`, `transformers` or `supervision` package now gives an error that names
  the extra to install, for example `pip install "easi-cv[ultralytics]"`. It is still a
  `ModuleNotFoundError`.

## 0.1.1 (2026-12-04)

Small fixes, the documentation site and new benchmarks. The 0.1.0 results table is unchanged. One
interval is recomputed with the released merge: the seam gain over NMS, from +0.61 to +1.84 AP x100.

- `HuggingFaceAdapter(..., decode="max")` scores RF-DETR with a sigmoid, not a softmax. The
  default `decode="processor"` was already correct.
- A Numba that is installed but cannot be imported (for example one older than the installed
  NumPy) now gives one warning; before, the slower torch merge was used silently.
- README: an RF-DETR example with 384 px tiles, the Numba version needed with NumPy 2.5, and
  CCTV video (intro and FAQ).
- Benchmarks: Ultralytics' own tiling gets the other libraries' overlap where the installed
  version has `tile_overlap`. The published results are unchanged.
- README and results: the seam-gain interval over NMS is recomputed with the released merge
  (+1.84 AP x100, 95% CI [+1.63, +2.09]; the 0.1.0 row measured the merge before the whole-view
  gate and showed +0.61). Added: low-end GPU results (RTX 4060 Ti 8 GB, Kaggle T4), precision at
  matched recall, the SODA-D held-out check, how the fine-tuned model was trained, and obss/sahi's
  behaviour below confidence 0.1.
- Documentation site at https://easi.rajchaudhary.in with link previews, a sitemap, `robots.txt`
  and `llms.txt`; the PyPI `Documentation` link now points to it.
- Results and README: a tile-overlap study (20%, 10%, 5%, 0%) on 9 models and the fine-tuned yolo11s. The seam join's AP gain over the same merge without it grows as the overlap shrinks (fine-tuned yolo11s, VisDrone val: +0.11 at 20%, +0.32 at 10%, +1.12 at 0%), EASI beats tiled NMS and Ultralytics' `merge_tiles` at every overlap tested, and 10% overlap costs 0.26 AP or less against 20%. No library change.
- A Kaggle version of the quickstart notebook (`examples/quickstart_kaggle.ipynb`).
- Package metadata: new keywords (`easi`, `easi-cv`, `edge-aware-sliced-inference`, `cctv`,
  `video-analytics`).

## 0.1.0 (2026-11-30)

- Status from `README.md`: implemented and tested on CPU, Apple MPS, CUDA and AMD ROCm.
- The headline results table comes from the final benchmark run on the frozen release commit;
  full tables are in `docs/benchmarks/results.md`.
- CPU with Ultralytics models: `UltralyticsAdapter` no longer stays on the one thread that
  importing Ultralytics leaves PyTorch on (2.4x slower at 1080p on an Apple M3 Pro). Before its
  first CPU call it sets Ultralytics' own thread count, as `model.predict()` does; a count you
  chose through `OMP_NUM_THREADS` (set before the imports) or any count but 1 is kept.
- Thread-safe, bounded string caches (`16` entries max for detectors and engines) and
  `easi.clear_cache()` to forget cached models, engines, and the calling thread's host
  staging buffer.
- `easi.load_image` checks image dimensions against `MAX_IMAGE_PIXELS` (`512M` default; before
  decode for PNG and JPEG, and after decode for other formats), `EASI(batch_size=...)` rejects
  boolean values (`True`/`False`), and `fuse`/`merge_views` validate input shapes and tile ids.
- `easi.predict` accepts lists for `slice_size`, `overlap_ratio` and other options, and reuses
  the adapter of an Ultralytics model object between calls.
- `easi.load_image` rejects arrays and tensors that do not have 1, 3 or 4 channels; a 1-channel
  tensor is repeated to RGB and a 4th (alpha) channel is dropped, as for arrays.
- `EASI.predict` and `EASI.predict_raw` reject images that do not have 3 channels.
- `UltralyticsAdapter("rtdetr-l.pt")` loads the weights as `RTDETR`, as `easi.predict` does.
- The internal `easi.postprocess.tile_nms` no longer accepts the IoU threshold in the place of
  `windows`.
- The source distribution ships the user guides, examples, benchmarks and scripts, and no longer
  the design notes.
