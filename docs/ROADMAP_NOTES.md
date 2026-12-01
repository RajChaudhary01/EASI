# Roadmap notes: what comes after v0.1.0

The long version of the README's four roadmap bullets, written for the v0.1.0 release. Nothing here is a promise: each line says what the
measurements point to next.

v0.1 ships the fast default and the measured accuracy modes. Planned next, in the order the
measurements point to:

- **Accuracy mode, next steps:** `full_frame_size` is in v0.1 at 1280. A larger pass gained
  more on VisDrone (1600: fine-tuned yolo11s 0.3584, COCO yolo11s 0.2091) for the same added
  time at 4K and 8K; the GPU sweep of time against AP at 1080p-8K is in
  `benchmarks/results.md`, the default size is chosen from it next. Zoom or
  320 px tiles with the pass reach 0.367 AP (fine-tuned yolo11s, VisDrone val; the gain is
  mostly small objects), for about 4-5x the work. Selective
  zoom (`zoom_size`, opt-in in v0.1, see [Options](OPTIONS.md)) gave +1.37 AP on VisDrone
  test-dev for about 1.5x the time, more than flip TTA at 2x.
- **Seam fusion:** done for 640 px tiles: the default merge now keeps the box of a tile that
  saw the object whole (`whole_view_gate`; fine-tuned yolo11s, VisDrone val: 0.3344 vs 0.3324
  for Ultralytics' own tiling in the v0.1 release run, `benchmarks/results.md`).
  Next, a "second look" at objects no tile saw whole, for 320 px tiles. Other merge settings and
  formulas were measured and give nothing more.
- **Time:** larger batches at 4K and above (batch 32 was 6-16% faster than the default 8 at 4K
  and 8K on an RTX 3090, batch 64 up to 20% at 8K, same speed at 1080p; slower or out of
  memory on a 12 GB RTX 3060, so the default stays 8 until a GPU-aware default is measured), a
  cheaper fusion step (a third of a 1080p frame), uploading the next video frame while the
  current one is detected (pinned-memory upload on its own, and equal tile batches, were
  measured on a GPU and gave nothing: both are off), and selective flip TTA.
- **Formats and hardware:** TensorRT for torchvision and Hugging Face models, INT8/FP8, masks and
  rotated boxes, video (NVDEC in, tiles re-run only where the frame changed), Jetson and
  data-center GPU tables.
- **GeoTIFF (to research, not promised):** reading a large raster window by window, with
  `rasterio` as an optional extra. First to measure: whether memory or merge time is the real
  limit on one large image.
- **Training:** slice-aware fine-tuning tools and a detection head that predicts "cut by the
  tile edge".
