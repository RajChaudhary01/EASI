"""Cache every tile's raw detections (before fusion) for a VisDrone split, once per model.

    python benchmarks/cache_detections.py --model yolo11n.pt --split val
    python benchmarks/cache_detections.py --model hf:PekingU/rtdetr_r50vd --split train \\
        --every 13 --limit 500

The cache holds, per image, what :meth:`EASI.predict_raw` returns (boxes in image
pixels, scores, labels, tile ids, truncation flags, tile windows) plus the ground truth and
the label → class-name map, so :mod:`fusion_ablation` can try fusion settings in seconds
without running the detector again. Settings match ``accuracy.py`` (slice 640, overlap 0.2,
conf 0.05, imgsz 640, max 300 detections per tile).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import accuracy  # noqa: E402
import common  # noqa: E402

from easi import EASI, load_image  # noqa: E402
from easi.image import default_device  # noqa: E402


def cache_name(display: str, split: str, dataset: str = "visdrone", overlap: float = 0.2) -> str:
    tag = "".join(c if c.isalnum() or c in "-_." else "_" for c in display)
    prefix = "" if dataset == "visdrone" else f"{dataset}-"  # VisDrone names predate datasets
    suffix = "" if overlap == 0.2 else f"-ov{round(overlap * 100):02d}"  # 0.2 names predate this
    return f"{prefix}{tag}-{split}{suffix}.pt"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", choices=list(accuracy.DATASETS), default="visdrone")
    parser.add_argument("--root", type=Path, default=None, help="default: data/<dataset>")
    parser.add_argument("--split", default="val")
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--every", type=int, default=1, help="keep every n-th image")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--slice", type=int, default=640)
    parser.add_argument("--overlap", type=float, default=0.2)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--conf", type=float, default=0.05)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument(
        "--multi-label",
        action="store_true",
        help="the adapter's multi_label decode (accuracy.py's +ml)",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", type=Path, default=common.REPO / "bench_runs" / "cache")
    args = parser.parse_args()

    device = torch.device(args.device) if args.device else default_device()
    images, gt, name_to_eval = accuracy.load_dataset(
        args.dataset, args.root, args.split, args.limit, args.every
    )
    model = common.load_model(args.model, device)
    adapter = model.easi_detector(args.conf, args.imgsz)
    if hasattr(adapter, "max_det"):
        adapter.max_det = args.max_det
    if args.multi_label:  # as accuracy.py does for its "+ml" rows
        if not hasattr(adapter, "multi_label"):
            raise SystemExit(f"{args.model}: this detector has no multi_label decode")
        adapter.multi_label = True
    engine = EASI(slice_size=args.slice, overlap_ratio=args.overlap, batch_size=args.batch)

    records, labels_seen = [], set()
    start = time.perf_counter()
    for i, path in enumerate(images, start=1):
        det, windows, size = engine.predict_raw(load_image(path, device), adapter)
        record = {name: t.cpu() for name, t in det._asdict().items()}
        record.update(windows=windows.cpu(), size=size, file_name=path.name)
        records.append(record)
        labels_seen.update(record["labels"].tolist())
        if i % 50 == 0 or i == len(images):
            rate = (time.perf_counter() - start) / i
            print(f"{i}/{len(images)} images, {rate:.2f} s/img, "
                  f"eta {rate * (len(images) - i) / 60:.1f} min", flush=True)  # fmt: skip

    labels = sorted(labels_seen)
    names = dict(zip(labels, model.label_names(labels), strict=True))
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / cache_name(model.display, args.split, args.dataset, args.overlap)
    torch.save({
        "model": args.model, "dataset": args.dataset, "split": args.split,
        "name_to_eval": name_to_eval, "device": str(device), "gt": gt,
        "names": names, "records": records,
        "settings": {k: getattr(args, k) for k in
                     ("slice", "overlap", "batch", "conf", "imgsz", "max_det", "every", "limit",
                      "multi_label")},
    }, out)  # fmt: skip
    print(f"Wrote {out} ({len(records)} images)", flush=True)


if __name__ == "__main__":
    main()
