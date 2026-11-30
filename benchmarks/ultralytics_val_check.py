"""Cross-check of the accuracy harness against Ultralytics' own tiled validation.

    PYTHONPATH=<ultralytics >= 8.4.204> python benchmarks/ultralytics_val_check.py \\
        --model bench_runs/assets/yolo11s-visdrone-tiles.pt --data data/visdrone/visdrone10.yaml \\
        --out bench_runs/ultralytics_val_check

Runs ``model.val(tile=..., save_json=True)`` (Ultralytics tiles each image, merges the windows
and scores the merged boxes against the original labels) at the harness's settings (640 px
tiles, conf 0.05, NMS IoU 0.7, 500 boxes per image), then scores the same predictions with the
harness's COCO evaluation (:func:`accuracy.evaluate`, VisDrone ignored regions as crowd).

Read the result as two gaps:

* Ultralytics' mAP vs the harness's AP **on the same predictions**: the metric definitions
  (Ultralytics' own AP integration and its labels without ignored regions vs pycocotools);
* the harness's AP on these predictions vs its ``ultralytics-tile`` row: the prediction path
  (``predict(tile=...)`` per image vs ``val(tile=...)``; Mac vs GPU numerics).

Ultralytics' detection validator runs its NMS with ``multi_label=True`` (one box may keep several
classes), while ``predict()`` keeps one class per box; ``--single-label`` makes the validator do
the same, so its predictions are what ``predict(tile=...)`` users get. ``--nms-time-limit``
raises the NMS time limit (Ultralytics stops NMS on a batch after ``2 + 0.05 * batch`` seconds and
drops the rest, which a busy or slow machine hits).

The image folder is linked into ``--out`` so Ultralytics writes its label cache there, not
into the shared dataset folder.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import accuracy
import yaml


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", type=Path, required=True, help="Ultralytics dataset yaml")
    parser.add_argument("--dataset", default="visdrone10", choices=list(accuracy.DATASETS))
    parser.add_argument("--split", default="val")
    parser.add_argument("--tile", type=int, default=640)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.05)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--max-det", type=int, default=500)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--single-label", action="store_true", help="NMS as predict() does it")
    parser.add_argument("--nms-time-limit", type=float, default=None, help="seconds per image")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    import ultralytics
    from ultralytics import YOLO
    from ultralytics.utils import nms

    if args.single_label or args.nms_time_limit:
        original = nms.non_max_suppression

        def patched(*a, **kw):
            if args.single_label:
                kw["multi_label"] = False
            if args.nms_time_limit:
                kw["max_time_img"] = args.nms_time_limit
            return original(*a, **kw)

        nms.non_max_suppression = patched

    # A private copy of the split: images linked, labels copied (Ultralytics caches next to them).
    data = yaml.safe_load(args.data.read_text())
    src_images = Path(data[args.split])
    work = (args.out / "data").resolve()
    (work / "images").parent.mkdir(parents=True, exist_ok=True)
    if not (work / "images").exists():
        (work / "images").symlink_to(src_images, target_is_directory=True)
    if not (work / "labels").exists():
        shutil.copytree(src_images.parent / "labels", work / "labels",
                        ignore=shutil.ignore_patterns("*.cache"))  # fmt: skip
    local_yaml = work / "data.yaml"
    local_yaml.write_text(
        yaml.safe_dump(
            {"train": str(work / "images"), "val": str(work / "images"), "names": data["names"]}
        )
    )

    metrics = YOLO(args.model).val(
        data=str(local_yaml), split="val", tile=args.tile, imgsz=args.imgsz, conf=args.conf,
        iou=args.iou, max_det=args.max_det, batch=args.batch, device=args.device,
        save_json=True, plots=False, project=str(args.out.resolve()),
        name="val_single" if args.single_label else "val", exist_ok=True,
    )  # fmt: skip
    save_dir = Path(metrics.save_dir)
    preds = json.loads((save_dir / "predictions.json").read_text())

    _, gt, name_to_eval = accuracy.load_dataset(args.dataset, None, args.split, None, 1,
                                                download=False)  # fmt: skip
    ids = {Path(im["file_name"]).stem: im["id"] for im in gt["images"]}
    names = data["names"]
    dets, by_image = [], {}
    for p in preds:
        x, y, w, h = p["bbox"]
        row = by_image.setdefault(ids[str(p["image_id"])], ([], [], []))
        row[0].append([x, y, x + w, y + h])
        row[1].append(p["score"])
        row[2].append(names[p["category_id"] - 1])
    for image_id, (b, s, n) in by_image.items():
        dets += accuracy._rows_to_coco(image_id, b, s, n, name_to_eval)
    ours = accuracy.evaluate(gt, dets)

    result = {
        "ultralytics": ultralytics.__version__,
        "settings": {k: v for k, v in vars(args).items() if k not in ("out", "data")},
        "ultralytics_val": {"mAP50-95": float(metrics.box.map), "mAP50": float(metrics.box.map50)},
        "harness_eval_of_val_predictions": {k: ours[k] for k in ("AP", "AP50", "AP_small",
                                                                 "AP_large", "AR500")},
        "boxes": len(preds),
    }  # fmt: skip
    tag = "_single" if args.single_label else ""
    (args.out / f"result{tag}.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1), flush=True)


if __name__ == "__main__":
    main()
