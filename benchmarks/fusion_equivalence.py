"""Fusion output of the working tree against an older ``easi.postprocess``, on cached detections.

    git show <older-commit>:src/easi/postprocess.py > /tmp/ref_postprocess.py
    python benchmarks/fusion_equivalence.py /tmp/ref_postprocess.py bench_runs/caches/*-val.pt

For every image, :func:`fuse` with the balanced and the aggressive edge clean-up must give the
same boxes, scores and labels bit for bit; also prints the median fusion time of both (one CPU
thread). Used for speed-only rewrites of the fusion code.
"""

import importlib.util
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import easi.postprocess as new  # noqa: E402

spec = importlib.util.spec_from_file_location("ref_pp", sys.argv[1])
ref = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)
from easi.slicing import CanvasDetections  # noqa: E402

torch.set_num_threads(1)
for path in sys.argv[2:]:
    cache = torch.load(path, weights_only=True)
    tol = max(2.0, 0.02 * cache["settings"]["slice"])
    bad = 0
    t_ref = []
    t_new = []
    for r in cache["records"]:
        det = CanvasDetections(*(r[f] for f in CanvasDetections._fields))
        win = r["windows"]
        for mode in ("balanced", "aggressive"):
            t = time.perf_counter()
            a = ref.fuse(det, win, edge_tolerance=tol, edge_cleanup=mode)
            t_ref.append(time.perf_counter() - t)
            t = time.perf_counter()
            b = new.fuse(det, win, edge_tolerance=tol, edge_cleanup=mode)
            t_new.append(time.perf_counter() - t)
            if not all(torch.equal(x, y) for x, y in zip(a, b, strict=True)):
                bad += 1
    print(
        f"{path.split('/')[-1]:50s} images {len(cache['records'])}: mismatches {bad}; "
        f"fuse median ref {1e3 * statistics.median(t_ref):.2f} ms "
        f"new {1e3 * statistics.median(t_new):.2f} ms "
        f"(total {sum(t_ref):.1f}s -> {sum(t_new):.1f}s)",
        flush=True,
    )
