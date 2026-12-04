# Documentation index

Start here:

- [Options and the evidence behind them](OPTIONS.md): the long version of the README's tuning
  table.
- [Quickstart: inputs, buffers and precision](QUICKSTART.md): everything after the first four
  lines.
- [Threads and streams](THREADS.md): what is safe to share between threads.
- [Migrating from SAHI or supervision](MIGRATION.md): drop-in snippets.
- [Roadmap notes](ROADMAP_NOTES.md): the long form of the README's four roadmap bullets.
- [Benchmark results](benchmarks/results.md): every measured number, generated from the v0.1
  release run. Do not edit it by hand.
- [How the benchmarks are measured](benchmarks/METHODS.md): the fixed methods text.
- [Contributing](../CONTRIBUTING.md), the [changelog](../CHANGELOG.md) and
  [image/asset credits](assets/CREDITS.md).

## Benchmark pages

- [results.md](benchmarks/results.md): the generated results page (headline, speed, accuracy,
  bootstrap). *Generated; do not hand-edit.*
- [METHODS.md](benchmarks/METHODS.md): what each number includes and how it is timed.
  *Fixed text.*
- [Ultralytics val cross-check](benchmarks/ULTRALYTICS_VAL_CROSSCHECK.md): our accuracy
  numbers against Ultralytics' own validation.
- [Apple M3 Pro page](benchmarks/2026-11-27-apple-m3-pro.md): Apple GPU and CPU timings, and
  how to run on a Mac.
- [Fusion ablation](benchmarks/2026-10-20-fusion-ablation.md): the first merge-rule study.
- [AMD RX 9070 XT page](benchmarks/2026-11-16-amd-rx9070xt.md): AMD timings and accuracy, and
  how to run on Linux and Windows.
- [Low-end GPUs page](benchmarks/2026-12-03-low-end-t4-4060ti.md): Kaggle T4 and RTX 4060 Ti 8 GB
  speed, batch size, TensorRT and memory.
- [Batch sweep chart](benchmarks/2026-11-12-batch-sweep-rtx3090.png): batch size against time.
- [Speed vs AP, COCO weights](benchmarks/results-speed-vs-ap-coco.svg) and [speed vs AP,
  fine-tuned](benchmarks/results-speed-vs-ap-finetuned.svg), the same at
  [FP32](benchmarks/results-speed-vs-ap-finetuned-fp32.svg) and with
  [320 px tiles](benchmarks/results-speed-vs-ap-coco-320.svg) (also with the
  [320 px-trained model](benchmarks/results-speed-vs-ap-finetuned-320.svg)): the README charts. *Generated.*
- [Numba merge run](benchmarks/2026-11-16-numba-merge/): the compiled-merge measurements.
- The same speed vs AP charts timed at 1080p:
  [COCO](benchmarks/results-speed-vs-ap-coco-1080p.svg),
  [COCO, 320 px](benchmarks/results-speed-vs-ap-coco-320-1080p.svg),
  [fine-tuned](benchmarks/results-speed-vs-ap-finetuned-1080p.svg),
  [fine-tuned, FP32](benchmarks/results-speed-vs-ap-finetuned-fp32-1080p.svg),
  [fine-tuned, 320 px](benchmarks/results-speed-vs-ap-finetuned-320-1080p.svg). *Generated.*
