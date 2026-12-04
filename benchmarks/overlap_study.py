"""Overlap study: does the seam join beat a gate-only merge, and does it add
false positives?  Cache-only, CPU-only; one JSON per cache, so a stopped run resumes.

    python benchmarks/overlap_study.py CACHE.pt [CACHE.pt ...] --out-dir results --resamples 100
    python benchmarks/overlap_study.py --summarize results > results/summary.md

Per cache and variant: AP, seam AP, precision / recall / F1 at conf 0.3, boxes at 0.3.
Paired bootstrap (the same resample for every variant) of default minus ``gate-nojoin`` (the
join alone), minus Ultralytics' own ``merge_tiles`` and minus plain NMS, for AP and seam AP.
False-positive audit: boxes (conf >= 0.3) the default has and another merge lacks (and the
reverse), and how many of them hit a ground-truth object (IoU >= 0.5, same class).
Ultralytics' merge needs the optional ``ultralytics`` package; without it those rows are skipped.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import accuracy  # noqa: E402
import fusion_ablation  # noqa: E402
import paired_bootstrap as pb  # noqa: E402

DEFAULT = "v0.1.1-default"
ULT = "ultralytics-merge@0.5"
ALL = ["nms", "gate-nms", ULT, "ultralytics-merge@0.7", "gate-nojoin", DEFAULT]
PAIRS = ["gate-nojoin", ULT, "nms"]  # DEFAULT minus each
CONF = 0.3


def _ultralytics_ok() -> bool:
    try:
        from ultralytics.utils.ops import merge_tiles  # noqa: F401
    except Exception:
        return False
    return True


def _audit(gt: dict, dets_a: list[list[dict]], dets_b: list[list[dict]]) -> dict:
    """Boxes (conf >= CONF) in ``a`` with no IoU > 0.9 same-class partner in ``b``, and the
    reverse, each split by whether the box hits a ground-truth object (IoU >= 0.5, same class)."""
    from torchvision.ops import box_iou

    anns: dict[int, list] = {}
    for a in gt["annotations"]:
        anns.setdefault(a["image_id"], []).append(a)

    def tensor(rows):
        if not rows:
            return torch.zeros(0, 4), torch.zeros(0, dtype=torch.long)
        b = torch.tensor([[r["bbox"][0], r["bbox"][1], r["bbox"][0] + r["bbox"][2],
                           r["bbox"][1] + r["bbox"][3]] for r in rows])  # fmt: skip
        return b, torch.tensor([r["category_id"] for r in rows])

    out = {k: 0 for k in ("only_a", "only_a_hit", "only_b", "only_b_hit", "a", "b")}
    for i, (ra, rb) in enumerate(zip(dets_a, dets_b, strict=True), start=1):
        ra = [d for d in ra if d["score"] >= CONF]
        rb = [d for d in rb if d["score"] >= CONF]
        ba, ca = tensor(ra)
        bb, cb = tensor(rb)
        g = anns.get(i, [])
        bg, cg = tensor([{"bbox": a["bbox"], "category_id": a["category_id"]} for a in g])
        out["a"] += len(ra)
        out["b"] += len(rb)
        for tag, b1, c1, b2, c2 in (("a", ba, ca, bb, cb), ("b", bb, cb, ba, ca)):
            if b1.shape[0] == 0:
                continue
            if b2.shape[0]:
                same = (box_iou(b1, b2) * (c1[:, None] == c2[None, :])).amax(1) > 0.9
            else:
                same = torch.zeros(b1.shape[0], dtype=torch.bool)
            lone = ~same
            out[f"only_{tag}"] += int(lone.sum())
            if bg.shape[0] and lone.any():
                hit = (box_iou(b1[lone], bg) * (c1[lone][:, None] == cg[None, :])).amax(1) >= 0.5
                out[f"only_{tag}_hit"] += int(hit.sum())
    return out


def analyse(path: Path, out_dir: Path, resamples: int, variants: list[str]) -> str:
    """One cache -> ``out_dir/<stem>.json`` (skipped if it exists). Returns a status line."""
    torch.set_num_threads(1)
    dest = out_dir / f"{path.stem}.json"
    if dest.exists():
        return f"skip {path.name} (done)"
    t0 = time.time()
    cache = torch.load(path, weights_only=True)
    ult = _ultralytics_ok()
    names = [v for v in variants if ult or not v.startswith("ultralytics")]
    gt = cache["gt"]
    windows = {i: r["windows"] for i, r in enumerate(cache["records"], start=1)}
    seam_gt, seam_objects = accuracy.seam_ground_truth(gt, windows)
    dets, metrics = {}, {}
    for v in names:
        dets[v] = pb.per_image(cache, fusion_ablation.VARIANTS[v])
        flat = [d for per in dets[v] for d in per]
        m = accuracy.evaluate(gt, flat)
        m["seamAP"] = accuracy.evaluate(seam_gt, flat)["AP"]
        m["boxes@0.3"] = sum(1 for d in flat if d["score"] >= CONF)
        metrics[v] = {k: float(m[k]) for k in ("AP", "AP50", "seamAP", "P@0.3", "R@0.3", "F1@0.3",
                                               "AP_small", "AR500", "boxes@0.3")}  # fmt: skip
    n = len(cache["records"])
    boot = {}
    pairs = [p for p in PAIRS if p in names]
    if resamples and DEFAULT in names and pairs:
        rng = np.random.default_rng(0)
        draws = [rng.integers(0, n, n) for _ in range(resamples)]
        full = np.arange(n)
        for which, g in (("AP", gt), ("seamAP", seam_gt)):
            res = {v: pb.Resampler(g, dets[v]) for v in [DEFAULT, *pairs]}
            obs = {v: res[v].ap(full) for v in res}
            draw_ap = {v: np.array([res[v].ap(i) for i in draws]) for v in res}  # once per variant
            for p in pairs:
                diffs = (draw_ap[DEFAULT] - draw_ap[p]) * 100
                lo, hi = np.percentile(diffs, [2.5, 97.5])
                boot[f"{DEFAULT} - {p} | {which}"] = {
                    "observed": float((obs[DEFAULT] - obs[p]) * 100),
                    "ci95": [float(lo), float(hi)],
                    "p_better": float((diffs > 0).mean()),
                }  # fmt: skip
    audit = {
        p: _audit(gt, dets[DEFAULT], dets[p]) for p in names if p != DEFAULT and DEFAULT in names
    }
    label = pb.fusion_ablation._label(cache)
    result = {
        "cache": path.name, "label": label, "images": n, "seam_objects": seam_objects,
        "overlap": cache["settings"].get("overlap", 0.2),
        "dataset": cache.get("dataset", "visdrone"),
        "model": Path(cache["model"]).name, "split": cache["split"], "resamples": resamples,
        "ultralytics_merge": ult, "metrics": metrics, "bootstrap": boot, "audit": audit,
        "seconds": time.time() - t0,
    }  # fmt: skip
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=1))
    os.replace(tmp, dest)
    return f"ok   {path.name} ({time.time() - t0:.0f}s, {n} images)"


def summarize(out_dir: Path) -> str:
    rows = [json.loads(p.read_text()) for p in sorted(out_dir.glob("*.json"))
            if not p.name.startswith("summary")]  # fmt: skip
    rows.sort(key=lambda r: (r["dataset"], r["model"], r["split"], -r["overlap"]))
    L = ["# Overlap study results", "",
         f"{len(rows)} caches. AP and seam AP x100; P/R at conf 0.3.", ""]  # fmt: skip
    L += ["## Accuracy per cache", "",
          "| cache | overlap | variant | AP | seam AP | P@0.3 | R@0.3 | boxes@0.3 |",
          "|---|---:|---|---:|---:|---:|---:|---:|"]  # fmt: skip
    for r in rows:
        for v, m in r["metrics"].items():
            L.append(f"| {r['label']} | {r['overlap']:g} | {v} | {100 * m['AP']:.2f} | "
                     f"{100 * m['seamAP']:.2f} | {m['P@0.3']:.3f} | {m['R@0.3']:.3f} | "
                     f"{int(m['boxes@0.3'])} |")  # fmt: skip
    L += ["", f"## Paired bootstrap, {DEFAULT} minus other merge (x100, 95% interval)", "",
          "| cache | overlap | vs | metric | observed | 95% CI | P(better) |",
          "|---|---:|---|---|---:|---|---:|"]  # fmt: skip
    for r in rows:
        for k, b in r["bootstrap"].items():
            other, which = k.split(" - ")[1].split(" | ")
            lo, hi = b["ci95"]
            L.append(f"| {r['label']} | {r['overlap']:g} | {other} | {which} | "
                     f"{b['observed']:+.2f} | "
                     f"[{lo:+.2f}, {hi:+.2f}] | {b['p_better']:.3f} |")  # fmt: skip
    L += ["", "## False-positive audit (boxes at conf >= 0.3)", "",
          "Boxes the default has and the other merge lacks (IoU > 0.9, same class), and the "
          "reverse; 'hit' = matches a ground-truth object (IoU >= 0.5, same class).", "",
          "| cache | overlap | other merge | only default | hit | only other | hit |",
          "|---|---:|---|---:|---:|---:|---:|"]  # fmt: skip
    for r in rows:
        for p, a in r["audit"].items():
            L.append(f"| {r['label']} | {r['overlap']:g} | {p} | {a['only_a']} | "
                     f"{a['only_a_hit']} | "
                     f"{a['only_b']} | {a['only_b_hit']} |")  # fmt: skip
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("caches", type=Path, nargs="*")
    ap.add_argument("--out-dir", type=Path, default=Path("overlap_study"))
    ap.add_argument("--resamples", type=int, default=100)
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--variants", nargs="+", default=ALL)
    ap.add_argument(
        "--summarize", type=Path, default=None, help="print the tables of a results dir"
    )
    args = ap.parse_args()
    if args.summarize:
        print(summarize(args.summarize))
        return
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if not _ultralytics_ok():
        print("NOTE: ultralytics merge_tiles not importable: its rows are skipped", flush=True)
    if (
        args.jobs == 1 or len(args.caches) == 1
    ):  # in this process (a supervisor watches its CPU time)
        for c in args.caches:
            print(analyse(c, args.out_dir, args.resamples, args.variants), flush=True)
        return
    with ProcessPoolExecutor(max_workers=max(1, min(args.jobs, len(args.caches)))) as pool:
        futures = {c: pool.submit(analyse, c, args.out_dir, args.resamples, args.variants)
                   for c in args.caches}  # fmt: skip
        for f in futures.values():
            print(f.result(), flush=True)


if __name__ == "__main__":
    main()
