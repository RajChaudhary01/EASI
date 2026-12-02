"""Paired bootstrap confidence interval for the AP difference between two fusion variants.

    python benchmarks/paired_bootstrap.py bench_runs/caches/*-val.pt --resamples 200

Both variants fuse the same cached detections, so only the fusion differs: images are
resampled with replacement (the same resample for both variants) and AP is recomputed for
each, giving a distribution of AP(b) − AP(a). Reports the observed difference, the 95%
percentile interval and the fraction of resamples where b beats a. ``--seam`` scores seam AP
instead (only objects a tile edge cuts count; see :func:`accuracy.seam_ground_truth`).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import accuracy  # noqa: E402
import fusion_ablation  # noqa: E402

from easi.slicing import CanvasDetections  # noqa: E402


def per_image(cache: dict[str, Any], kwargs: dict[str, Any]) -> list[list[dict[str, Any]]]:
    """COCO detections per image (image_id 1..N) for one variant."""
    out = []
    for i, r in enumerate(cache["records"], start=1):
        det = CanvasDetections(*(r[f] for f in CanvasDetections._fields))
        b, s, lab = fusion_ablation.fuse_variant(
            det, r["windows"], cache["settings"]["slice"], kwargs
        )
        out.append(accuracy._rows_to_coco(i, b.tolist(), s.tolist(),
                                          [cache["names"][x] for x in lab.tolist()],
                                          cache.get("name_to_eval")))  # fmt: skip
    return out


def resampled_ap(gt: dict[str, Any], dets: list[list[dict]], idx: np.ndarray) -> float:
    """AP on the images ``idx`` (0-based, with repeats), each copy a new image id."""
    images = {im["id"]: im for im in gt["images"]}
    anns_by = {}
    for a in gt["annotations"]:
        anns_by.setdefault(a["image_id"], []).append(a)
    new_gt = {"categories": gt["categories"], "images": [], "annotations": []}
    new_dets, ann_id = [], 1
    for new_id, k in enumerate(idx, start=1):
        old = int(k) + 1
        new_gt["images"].append({**images[old], "id": new_id})
        for a in anns_by.get(old, []):
            new_gt["annotations"].append({**a, "id": ann_id, "image_id": new_id})
            ann_id += 1
        new_dets += [{**d, "image_id": new_id} for d in dets[int(k)]]
    return accuracy.evaluate(new_gt, new_dets)["AP"]


class Resampler:
    """COCO AP on bootstrap resamples of images, matching each image once.

    COCO matches detections to ground truth per image and category, independently of the
    other images; only the final accumulation pools images. So ``evaluate()`` runs once on
    the full set and each resample re-runs ``accumulate()`` on the per-image results,
    repeated as sampled: the same AP as evaluating the resampled set from scratch
    (``resampled_ap``), about 10x faster.
    """

    def __init__(self, gt: dict[str, Any], dets: list[list[dict]]) -> None:
        import contextlib
        import copy
        import io

        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval

        flat = [d for per in dets for d in per]
        with contextlib.redirect_stdout(io.StringIO()):
            coco_gt = COCO()
            coco_gt.dataset = gt
            coco_gt.createIndex()
            coco_dt = coco_gt.loadRes(flat) if flat else COCO()
            ev = COCOeval(coco_gt, coco_dt, "bbox")
            ev.params.maxDets = [1, 100, 500]
            ev.evaluate()
        self._ev, self._copy = ev, copy
        self._k, self._a = len(ev.params.catIds), len(ev.params.areaRng)
        self._n = len(ev.params.imgIds)
        self._pos = {img: i for i, img in enumerate(ev.params.imgIds)}

    def ap(self, idx: np.ndarray) -> float:
        """AP over images ``idx`` (0-based positions in ``gt['images']``, repeats allowed)."""
        import contextlib
        import io

        ev, n_new = self._ev, len(idx)
        order = [self._pos[i + 1] for i in idx]  # image ids are 1..N in the loaders
        evals = ev.evalImgs
        new = [evals[k * self._a * self._n + a * self._n + j]
               for k in range(self._k) for a in range(self._a) for j in order]  # fmt: skip
        sub = self._copy.copy(ev)
        sub.evalImgs = new
        sub.params = self._copy.deepcopy(ev.params)
        sub.params.imgIds = list(range(n_new))
        sub._paramsEval = self._copy.deepcopy(sub.params)
        with contextlib.redirect_stdout(io.StringIO()):
            sub.accumulate()
        # The AP that COCOeval.summarize() reports (and accuracy.evaluate() returns): all areas,
        # maxDets 100, even when the params list 500 as well.
        precision = sub.eval["precision"][:, :, :, 0, sub.params.maxDets.index(100)]
        valid = precision[precision > -1]
        return float(valid.mean()) if valid.size else 0.0


def bootstrap_cache(
    path: Path, a: str, b: str, resamples: int, seed: int = 0, seam: bool = False
) -> dict[str, Any]:
    """Observed AP(b) - AP(a) and its paired bootstrap distribution (x100) for one cache."""
    torch.set_num_threads(1)
    cache = torch.load(path, weights_only=True)
    n = len(cache["records"])
    gt = cache["gt"]
    if seam:
        windows = {i: r["windows"] for i, r in enumerate(cache["records"], start=1)}
        gt, _ = accuracy.seam_ground_truth(gt, windows)
    ra = Resampler(gt, per_image(cache, fusion_ablation.VARIANTS[a]))
    rb = Resampler(gt, per_image(cache, fusion_ablation.VARIANTS[b]))
    full = np.arange(n)
    observed = (rb.ap(full) - ra.ap(full)) * 100
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(resamples):
        idx = rng.integers(0, n, n)
        diffs.append((rb.ap(idx) - ra.ap(idx)) * 100)
    diffs_arr = np.array(diffs)
    lo, hi = np.percentile(diffs_arr, [2.5, 97.5])
    name = f"{Path(cache['model']).name} ({cache.get('dataset', 'visdrone')} {cache['split']})"
    return {"name": name, "observed": float(observed), "ci95": [float(lo), float(hi)],
            "p_b_better": float((diffs_arr > 0).mean()), "diffs": diffs_arr.tolist()}  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("caches", type=Path, nargs="+")
    parser.add_argument("--a", default="nms")
    parser.add_argument("--b", default="v0.1.1-default", help="the library's fuse() default")
    parser.add_argument("--resamples", type=int, default=200)
    parser.add_argument("--jobs", type=int, default=os.cpu_count(), help="caches in parallel")
    parser.add_argument("--seam", action="store_true", help="seam AP instead of AP")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    print(
        f"{'seam ' if args.seam else ''}AP({args.b}) − AP({args.a}), ×100, "
        "paired bootstrap over images, "
        f"{args.resamples} resamples"
    )
    print("| model | observed | 95% CI | P(b > a) |\n|---|---:|---:|---:|", flush=True)
    with ProcessPoolExecutor(max_workers=max(1, min(args.jobs, len(args.caches)))) as pool:
        futures = [pool.submit(bootstrap_cache, p, args.a, args.b, args.resamples, seam=args.seam)
                   for p in args.caches]  # fmt: skip
        results = [f.result() for f in futures]
    report = {}
    for r in results:
        lo, hi = r["ci95"]
        print(f"| {r['name']} | {r['observed']:+.2f} | [{lo:+.2f}, {hi:+.2f}] | "
              f"{r['p_b_better']:.3f} |")  # fmt: skip
        report[r.pop("name")] = r
    if args.out:
        args.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
