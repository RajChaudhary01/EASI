# Benchmark scripts

The tools behind the numbers in the README and on the
[results page](../docs/benchmarks/results.md). How the runs were made is on the
[methods page](../docs/benchmarks/METHODS.md). Install what they need with
`pip install -e ".[benchmarks]"`.

| Script | What it does |
|---|---|
| `speed.py` | time per frame: EASI, obss/sahi, supervision and Ultralytics tiling |
| `accuracy.py` | COCO AP on VisDrone for each slicing method |
| `paired_bootstrap.py` | confidence intervals for AP differences |
| `cache_detections.py` | save raw tile detections once per model |
| `fusion_ablation.py` | score merge rules on those saved detections, including seam AP |
| `nms_memory.py` | merge memory against boxes per frame |
| `fusion_equivalence.py` | check that two versions of the merge give the same boxes |
| `soda_download.py` | fetch one split of the SODA-D dataset |
| `train_visdrone.py` | train the VisDrone models used in the results |
| `ultralytics_val_check.py` | cross-check the harness against Ultralytics' own validation |

The main entry scripts above include usage examples in their docstrings; `accuracy.py`,
`fusion_ablation.py`, and `paired_bootstrap.py` require local datasets or detection caches from
`cache_detections.py`. Other files in this directory are shared helpers (such as `common.py`) or
standalone study probes.
