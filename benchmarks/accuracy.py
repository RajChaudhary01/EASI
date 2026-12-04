"""Accuracy benchmark on VisDrone2019-DET val: COCO mAP for each slicing method.

    python benchmarks/accuracy.py --download --root data/visdrone --model yolo11n.pt
    python benchmarks/accuracy.py --root data/visdrone --model yolo11n.pt --limit 100
    python benchmarks/accuracy.py --model torchvision:fasterrcnn_resnet50_fpn_v2
    python benchmarks/accuracy.py --model hf:PekingU/rtdetr_r50vd

Every method runs the same weights, tile size, overlap, confidence threshold and network
input size, so differences come from slicing and merging alone. Methods:

* ``full-image``: no slicing; the whole image at ``--imgsz`` (the baseline SAHI improves on).
* ``sahi``: ``get_sliced_prediction`` (GREEDYNMM, IOS 0.5) with/without the standard pass.
* ``sahi:nms-iou`` / ``sahi:nmm-iou``: obss/sahi with NMS or NMM merging on IoU 0.5
  (opt in with ``--methods``; not in the default list the published runs used).
* ``ultralytics-tile`` / ``ultralytics-tile:iou0.5``: Ultralytics' own tiled inference
  (``predict(tile=...)``, ultralytics >= 8.4.204; Ultralytics models only; overlap 0.2 only
  without ``tile_overlap``, which 8.4.216 and older lack) at NMS IoU 0.7 (every library's
  per-tile NMS) or 0.5 (its newer default and the merge threshold of obss/sahi and
  supervision). Opt in.
* ``easi:<mode>``: ``seam_wbf``, ``wbf`` and ``nms``. Accuracy mode (opt-in, slower)
  adds suffixes: ``+full`` (``full_frame_pass``), ``+full<N>`` (``full_frame_size=N``, e.g.
  ``+full1280``) and ``+flip`` (``flip_tta``), e.g. ``easi:seam_wbf+full1280+flip``;
  ``+ml`` turns on the adapter's ``multi_label`` decode (Ultralytics YOLO only);
  ``+zoom<N>`` selective zoom (``zoom_size=N``, e.g. ``+zoom1280``);
  ``+nogate`` turns the whole-view gate off (``whole_view_gate=False``), ``+ecoff`` /
  ``+ecaggressive`` set ``edge_cleanup``, ``+iou<x>`` the adapter's per-tile NMS IoU
  (e.g. ``+iou0.5``; Ultralytics adapters).
* ``supervision``: ``InferenceSlicer`` with NMS merging (no full-image pass).

Class mapping. A COCO-trained detector is evaluated on the VisDrone classes it can name:
person ← pedestrian + people, car ← car + van, bicycle, motor ← motor, bus, truck.
Tricycles, "others" and VisDrone's ignored regions become crowd (ignore) annotations, so
detections on them count neither as hits nor as false positives. VisDrone is evaluated
with up to 500 detections per image, as in the official toolkit.

VisDrone is licensed for non-commercial research use; see http://aiskyeye.com.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

from easi import EASI, load_image  # noqa: E402
from easi.grid import calculate_slice_grid  # noqa: E402
from easi.image import default_device  # noqa: E402
from easi.profiling import synchronize  # noqa: E402

VISDRONE_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/{name}.zip"
VISDRONE_VAL_URL = VISDRONE_URL.format(name="VisDrone2019-DET-val")

CATEGORIES = {1: "person", 2: "bicycle", 3: "car", 4: "motor", 5: "bus", 6: "truck"}
# VisDrone category id → evaluation category id
VISDRONE_TO_EVAL = {1: 1, 2: 1, 3: 2, 4: 3, 5: 3, 6: 6, 9: 5, 10: 4}
# VisDrone ids treated as ignore regions → evaluation categories they are ignored for
VISDRONE_IGNORE = {0: list(CATEGORIES), 11: list(CATEGORIES), 7: [2, 4], 8: [2, 4]}
# COCO class name → evaluation category id (names are the same in every model family)
NAME_TO_EVAL = {"person": 1, "bicycle": 2, "car": 3, "motorcycle": 4, "motorbike": 4,
                "bus": 5, "truck": 6}  # fmt: skip

ALL_METHODS = [
    "full-image",
    "sahi",
    "sahi+full",
    "easi:seam_wbf",
    "easi:seam_wbf+full",
    "easi:wbf",
    "easi:nms",
    "supervision",
]
# obss/sahi merging: its defaults, plus the settings closest to easi's and
# supervision's NMS, so a gain over "sahi" is not just a gain over its default merger.
SAHI_POSTPROCESS = {
    "sahi": {},  # GREEDYNMM, IOS, 0.5
    "sahi:nms-iou": {"postprocess_type": "NMS", "postprocess_match_metric": "IOU"},
    "sahi:nmm-iou": {"postprocess_type": "NMM", "postprocess_match_metric": "IOU"},
}
TUNED_SAHI_METHODS = ["sahi:nms-iou", "sahi:nmm-iou"]
ULTRALYTICS_TILE = {"ultralytics-tile": 0.7, "ultralytics-tile:iou0.5": 0.5}


def download_visdrone_val(root: Path) -> Path:
    """Download and extract VisDrone2019-DET-val into ``root`` (≈82 MB)."""
    return download_visdrone(root, "val")


def download_visdrone(root: Path, split: str = "val") -> Path:
    """Download and extract VisDrone2019-DET-<split> into ``root`` (val ≈82 MB, train ≈1.4 GB)."""
    name = f"VisDrone2019-DET-{split}"
    target = root / name
    if (target / "images").is_dir():
        return target
    common.download_and_extract_zip(VISDRONE_URL.format(name=name), root / f"{name}.zip", root)
    return target


# All 10 VisDrone classes, for detectors fine-tuned on VisDrone (the SAHI paper's setting).
VISDRONE10_CATEGORIES = {
    1: "pedestrian",
    2: "people",
    3: "bicycle",
    4: "car",
    5: "van",
    6: "truck",
    7: "tricycle",
    8: "awning-tricycle",
    9: "bus",
    10: "motor",
}
VISDRONE10_NAME_TO_EVAL = {v: k for k, v in VISDRONE10_CATEGORIES.items()}


def load_visdrone(
    split_dir: Path, limit: int | None = None, every: int = 1, all_classes: bool = False
) -> tuple[list[Path], dict[str, Any]]:
    """Image paths and a COCO-format ground-truth dict with the evaluation classes.

    ``every`` keeps every n-th image (sorted by name) before ``limit``; VisDrone images come
    in runs from the same video, so a stride gives a more varied subset. ``all_classes``
    keeps VisDrone's own 10 classes (for fine-tuned detectors) instead of the 6 COCO-nameable
    ones; ignored regions (0) and "others" (11) are ignore areas either way.
    """
    categories = VISDRONE10_CATEGORIES if all_classes else CATEGORIES
    to_eval = {k: k for k in VISDRONE10_CATEGORIES} if all_classes else VISDRONE_TO_EVAL
    ignore = ({0: list(categories), 11: list(categories)} if all_classes
              else VISDRONE_IGNORE)  # fmt: skip
    images = sorted((split_dir / "images").glob("*.jpg"))[::every][: limit or None]
    coco: dict[str, Any] = {
        "images": [],
        "annotations": [],
        "categories": [{"id": k, "name": v} for k, v in categories.items()],
    }
    ann_id = 1
    for image_id, path in enumerate(images, start=1):
        width, height = Image.open(path).size
        coco["images"].append(
            {"id": image_id, "file_name": path.name, "width": width, "height": height}
        )
        for line in (split_dir / "annotations" / f"{path.stem}.txt").read_text().splitlines():
            fields = [int(v) for v in line.strip().rstrip(",").split(",")[:6]]
            if len(fields) < 6:
                continue
            x, y, w, h, _, category = fields
            if w <= 0 or h <= 0:
                continue
            targets = (
                [(to_eval[category], 0)]
                if category in to_eval
                else [(c, 1) for c in ignore.get(category, [])]
            )
            for cat_id, crowd in targets:
                coco["annotations"].append({
                    "id": ann_id, "image_id": image_id, "category_id": cat_id,
                    "bbox": [x, y, w, h], "area": w * h, "iscrowd": crowd,
                })  # fmt: skip
                ann_id += 1
    return images, coco


DOTA_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/DOTAv1.zip"
# DOTA v1 class index (Ultralytics DOTAv1.yaml order) → evaluation category id
DOTA_CATEGORIES = {1: "plane", 2: "ship", 3: "small-vehicle", 4: "large-vehicle"}
DOTA_TO_EVAL = {"plane": 1, "ship": 2, "small-vehicle": 3, "large-vehicle": 4}
DOTA_IGNORE = {"helicopter": [1]}  # COCO models call helicopters airplanes: neither hit nor miss
DOTA_NAME_TO_EVAL = {"airplane": 1, "boat": 2, "car": 3, "truck": 4, "bus": 4}


def download_dota(root: Path) -> Path:
    """Download and extract Ultralytics' DOTAv1 (≈2 GB, YOLO-OBB labels) into ``root``.

    DOTA is licensed for academic research use; see https://captain-whu.github.io/DOTA/.
    """
    target = root / "DOTAv1"
    if (target / "images").is_dir():
        return target
    common.download_and_extract_zip(DOTA_URL, root / "DOTAv1.zip", root)
    return target


def load_dota(
    dataset_dir: Path, split: str = "val", limit: int | None = None, every: int = 1
) -> tuple[list[Path], dict[str, Any]]:
    """DOTA v1 images and COCO ground truth for the classes COCO detectors can name.

    Reads the original DOTA labels (``labels/<split>_original``: pixel corner points, class
    name, difficult flag). Oriented boxes become their axis-aligned bounding boxes; objects
    marked difficult become ignore regions, as in the official DOTA evaluation.
    """
    images = sorted(p for p in (dataset_dir / "images" / split).iterdir()
                    if p.suffix.lower() in (".jpg", ".png"))[::every][: limit or None]  # fmt: skip
    coco: dict[str, Any] = {
        "images": [], "annotations": [],
        "categories": [{"id": k, "name": v} for k, v in DOTA_CATEGORIES.items()],
    }  # fmt: skip
    ann_id = 1
    for image_id, path in enumerate(images, start=1):
        width, height = Image.open(path).size
        coco["images"].append(
            {"id": image_id, "file_name": path.name, "width": width, "height": height}
        )
        label = dataset_dir / "labels" / f"{split}_original" / f"{path.stem}.txt"
        for line in label.read_text().splitlines() if label.exists() else []:
            parts = line.split()
            if len(parts) < 10:  # "imagesource:..." / "gsd:..." header lines
                continue
            xs, ys = [float(v) for v in parts[0:8:2]], [float(v) for v in parts[1:8:2]]
            name, difficult = parts[8], parts[9] == "1"
            x, y = max(0.0, min(xs)), max(0.0, min(ys))
            w, h = min(float(width), max(xs)) - x, min(float(height), max(ys)) - y
            if w <= 0 or h <= 0:
                continue
            if name in DOTA_TO_EVAL:
                targets = [(DOTA_TO_EVAL[name], int(difficult))]
            else:
                targets = [(c, 1) for c in DOTA_IGNORE.get(name, [])]
            for cat_id, crowd in targets:
                coco["annotations"].append({
                    "id": ann_id, "image_id": image_id, "category_id": cat_id,
                    "bbox": [x, y, w, h], "area": w * h, "iscrowd": crowd,
                })  # fmt: skip
                ann_id += 1
    return images, coco


# SODA-D (driving scenes, about 3400 x 2470 px, every labelled object <= 2000 px area; larger
# and unrecognisable objects are its "ignore" class). Class id → evaluation category id; the
# classes COCO cannot name (traffic-sign, traffic-camera, warning-cone) are left out, and so
# are the detections of a COCO class outside the map, so they count neither way.
SODA_CATEGORIES = {1: "person", 2: "bicycle", 3: "motorcycle", 4: "vehicle", 5: "traffic light"}
SODA_TO_EVAL = {1: 1, 2: 1, 3: 2, 4: 3, 5: 4, 7: 5}  # people, rider → person; motor; vehicle
SODA_IGNORE_ID = 10
SODA_NAME_TO_EVAL = {"person": 1, "bicycle": 2, "motorcycle": 3, "motorbike": 3,
                     "car": 4, "truck": 4, "bus": 4, "traffic light": 5}  # fmt: skip


def load_soda(
    dataset_dir: Path, split: str = "val", limit: int | None = None, every: int = 1
) -> tuple[list[Path], dict[str, Any]]:
    """SODA-D images and COCO ground truth for the classes COCO detectors can name.

    Reads the official ``<split>.json`` (COCO style, ``ignore`` flag). Images are taken in
    file-name order from ``Images/``. The ignore class becomes an ignore region for every
    evaluation category, as in the official evaluation. SODA-D is licensed CC BY-NC 4.0
    (academic use); see https://shaunyuan22.github.io/SODA. It is not downloaded
    automatically: ``benchmarks/soda_download.py`` fetches one split out of the Images.zip.
    """
    source = json.loads((dataset_dir / f"{split}.json").read_text())
    picked = sorted(source["images"], key=lambda im: im["file_name"])[::every][: limit or None]
    coco: dict[str, Any] = {
        "images": [], "annotations": [],
        "categories": [{"id": k, "name": v} for k, v in SODA_CATEGORIES.items()],
    }  # fmt: skip
    new_id = {}
    for image_id, im in enumerate(picked, start=1):
        new_id[im["id"]] = image_id
        coco["images"].append({"id": image_id, "file_name": im["file_name"],
                               "width": im["width"], "height": im["height"]})  # fmt: skip
    ann_id = 1
    for a in source["annotations"]:
        image_id = new_id.get(a["image_id"])
        x, y, w, h = (float(v) for v in a["bbox"])
        if image_id is None or w <= 0 or h <= 0:
            continue
        if a["category_id"] == SODA_IGNORE_ID or a.get("ignore"):
            targets = [(c, 1) for c in SODA_CATEGORIES]
        elif a["category_id"] in SODA_TO_EVAL:
            targets = [(SODA_TO_EVAL[a["category_id"]], 0)]
        else:
            continue
        for cat_id, crowd in targets:
            coco["annotations"].append({
                "id": ann_id, "image_id": image_id, "category_id": cat_id,
                "bbox": [x, y, w, h], "area": w * h, "iscrowd": crowd,
            })  # fmt: skip
            ann_id += 1
    images = [dataset_dir / "Images" / im["file_name"] for im in picked]
    missing = [p.name for p in images if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} SODA-D images missing from "
                                f"{dataset_dir / 'Images'} (first: {missing[0]})")  # fmt: skip
    return images, coco


DATASETS = {
    "visdrone": ("val", "train", "test-dev"),  # 6 COCO-nameable classes, COCO detectors
    "visdrone10": ("val", "train", "test-dev"),  # all 10 classes, VisDrone-fine-tuned detectors
    "dota": ("val", "train"),
    "soda": ("val", "test", "train"),  # SODA-D, 5 COCO-nameable classes, held-out check
}


def load_dataset(
    name: str,
    root: Path | None = None,
    split: str = "val",
    limit: int | None = None,
    every: int = 1,
    download: bool = True,
) -> tuple[list[Path], dict[str, Any], dict[str, int]]:
    """``(image paths, COCO ground truth, COCO class name → evaluation id)`` for a dataset."""
    if split not in DATASETS[name]:
        raise ValueError(f"{name} has splits {DATASETS[name]}, not {split!r}")
    if name in ("visdrone", "visdrone10"):
        root = root or common.REPO / "data" / "visdrone"
        split_dir = (
            download_visdrone(root, split) if download else root / f"VisDrone2019-DET-{split}"
        )
        if name == "visdrone10":
            return (*load_visdrone(split_dir, limit, every, all_classes=True),
                    VISDRONE10_NAME_TO_EVAL)  # fmt: skip
        return (*load_visdrone(split_dir, limit, every), NAME_TO_EVAL)
    if name == "soda":
        dataset_dir = root or common.REPO / "data" / "SODA-D"
        return (*load_soda(dataset_dir, split, limit, every), SODA_NAME_TO_EVAL)
    root = root or common.REPO / "data" / name
    dataset_dir = download_dota(root) if download else root / "DOTAv1"
    return (*load_dota(dataset_dir, split, limit, every), DOTA_NAME_TO_EVAL)


def _rows_to_coco(
    image_id: int, boxes, scores, names, name_to_eval: dict[str, int] | None = None
) -> list[dict[str, Any]]:
    """Detections → COCO results for the evaluation classes, matched by class *name* (model
    families number COCO classes differently: Ultralytics 0–79, torchvision 1–90)."""
    out = []
    for (x1, y1, x2, y2), score, name in zip(boxes, scores, names, strict=True):
        cat = (name_to_eval or NAME_TO_EVAL).get(str(name).lower())
        if cat is not None:
            out.append({"image_id": image_id, "category_id": cat,
                        "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(score)})  # fmt: skip
    return out


def make_predictor(
    method: str, model: common.BenchModel, args: argparse.Namespace, device: torch.device
):
    """Return ``fn(path) -> (boxes, scores, class names)`` lists in image pixels. Each function
    also has ``fn.precision()``: the dtype its network ran in (:func:`common.run_precision`),
    read after it ran, as the speed rows record it."""
    autocast = bool(model.half) and model.family != "ultralytics"
    if method == "full-image":

        def predict(path: Path):
            rgb = np.asarray(Image.open(path).convert("RGB"))
            return model.predict_full(rgb, args.conf, device, args.imgsz)

        predict.precision = lambda: common.run_precision(getattr(model, "_full_model", None),
                                                         autocast)  # fmt: skip
        return predict

    if method.startswith("sahi"):
        from sahi.predict import get_sliced_prediction

        sahi_model = model.sahi_model(args.conf, device, args.imgsz)
        standard = method.endswith("+full")
        postprocess = SAHI_POSTPROCESS[method.removesuffix("+full")]

        def predict(path: Path):
            rgb = np.asarray(Image.open(path).convert("RGB"))
            result = get_sliced_prediction(
                rgb, sahi_model, slice_height=args.slice, slice_width=args.slice,
                overlap_height_ratio=args.overlap, overlap_width_ratio=args.overlap,
                perform_standard_pred=standard, batch_size=args.batch, verbose=0,
                force_postprocess_type=True, **postprocess,
            )  # fmt: skip
            preds = result.object_prediction_list
            return ([p.bbox.to_xyxy() for p in preds], [p.score.value for p in preds],
                    [p.category.name for p in preds])  # fmt: skip

        predict.precision = lambda: common.run_precision(sahi_model.model, autocast)
        return predict

    if method.startswith("easi:"):
        mode, *options = method.split(":", 1)[1].split("+")
        sizes = [int(o[4:]) for o in options if o.startswith("full") and o[4:].isdigit()]
        ious = [float(o[3:]) for o in options if o.startswith("iou")]
        zooms = [int(o[4:]) for o in options if o.startswith("zoom") and o[4:].isdigit()]
        known = {"full", "flip", "nogate", "ecoff", "ecaggressive", "ml"}
        known |= {f"full{n}" for n in sizes} | {f"zoom{n}" for n in zooms}
        if set(options) - known - {f"iou{x:g}" for x in ious}:
            raise ValueError(f"unknown easi option in {method!r}")
        adapter = model.easi_detector(args.conf, args.imgsz)
        if hasattr(adapter, "max_det"):
            adapter.max_det = args.max_det
        if "ml" in options:
            if not hasattr(adapter, "multi_label"):
                raise ValueError(f"{method!r}: this detector has no multi_label decode")
            adapter.multi_label = True
        if ious:
            if not hasattr(adapter, "iou"):
                raise ValueError(f"{method!r}: this detector has no per-tile NMS IoU")
            adapter.iou = ious[0]
        cleanup = {"ecoff": "off", "ecaggressive": "aggressive"}
        modes = [cleanup[o] for o in options if o in cleanup]
        extra = {"edge_cleanup": modes[0]} if modes else {}
        engine = EASI(
            slice_size=args.slice, overlap_ratio=args.overlap, batch_size=args.batch,
            fusion_mode=mode, full_frame_pass="full" in options, flip_tta="flip" in options,
            full_frame_size=sizes[0] if sizes else None, zoom_size=zooms[0] if zooms else None,
            **({"whole_view_gate": False} if "nogate" in options else {}), **extra,
        )  # fmt: skip

        def predict(path: Path):
            det = engine.predict(load_image(path, device), adapter)
            return det.boxes.tolist(), det.scores.tolist(), model.label_names(det.labels.tolist())

        def precision():
            net = getattr(adapter, "_net", None) or getattr(adapter, "model", None)
            return common.run_precision(net, getattr(adapter, "half", False) is True and autocast)

        predict.precision = precision
        return predict

    if method in ULTRALYTICS_TILE:
        tiled = model.tile_predictor(args.conf, device, args.imgsz, args.slice, args.batch,
                                     iou=ULTRALYTICS_TILE[method],
                                     overlap=args.overlap)  # fmt: skip

        def predict(path: Path):
            rgb = np.asarray(Image.open(path).convert("RGB"))
            return tiled(np.ascontiguousarray(rgb[..., ::-1]))

        predict.precision = lambda: common.run_precision(tiled.model)
        return predict

    if method == "supervision":
        slicer = common.supervision_slicer(
            model, args.conf, device, args.imgsz, args.slice, args.overlap, args.batch
        )

        def predict(path: Path):
            bgr = np.ascontiguousarray(np.asarray(Image.open(path).convert("RGB"))[..., ::-1])
            det = slicer(bgr)
            return (
                det.xyxy.tolist(),
                det.confidence.tolist(),
                model.label_names(det.class_id.tolist()),
            )

        predict.precision = lambda: common.run_precision(slicer.callback.model, autocast)
        return predict

    raise ValueError(f"unknown method {method!r}")


def seam_ground_truth(gt: dict[str, Any], windows: dict[int, Any]) -> tuple[dict[str, Any], int]:
    """Ground truth for **seam AP**: only objects a tile edge cuts count.

    An object counts when some tile sees part of it but not all of it (``windows`` maps image
    id → its ``[T, 4]`` tile windows). Every other object becomes a crowd annotation, so
    detections on it are ignored (COCOeval matches them to the crowd box), while detections
    elsewhere still count as false positives for every method alike. Returns the new ground
    truth and the number of objects that count.
    """
    annotations, kept = [], 0
    for a in gt["annotations"]:
        a = dict(a)
        if not a.get("iscrowd"):
            x1, y1, w, h = a["bbox"]
            x2, y2 = x1 + w, y1 + h
            cut = False
            for wx1, wy1, wx2, wy2 in np.asarray(windows[a["image_id"]]).tolist():
                sees = wx1 < x2 and wx2 > x1 and wy1 < y2 and wy2 > y1
                whole = wx1 <= x1 and wx2 >= x2 and wy1 <= y1 and wy2 >= y2
                if sees and not whole:
                    cut = True
                    break
            kept += cut
            a["iscrowd"] = 0 if cut else 1
        annotations.append(a)
    return {**gt, "annotations": annotations}, kept


def _safe_name(text: str) -> str:
    return "".join(c if c.isalnum() or c in "-_.+" else "_" for c in text)


def save_detections(path: Path, detections: list[dict[str, Any]]) -> None:
    """Write COCO detections as gzipped JSON rows ``[image_id, category_id, x, y, w, h,
    score]`` (``load_detections`` reads them back)."""
    import gzip

    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [[int(d["image_id"]), int(d["category_id"]), *(float(v) for v in d["bbox"]),
             float(d["score"])] for d in detections]  # fmt: skip
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(rows, f)


def load_detections(path: Path) -> list[dict[str, Any]]:
    """Read detections written by ``save_detections``."""
    import gzip

    with gzip.open(path, "rt", encoding="utf-8") as f:
        rows = json.load(f)
    return [{"image_id": int(r[0]), "category_id": int(r[1]), "bbox": [float(v) for v in r[2:6]],
             "score": float(r[6])} for r in rows]  # fmt: skip


DEPLOY_CONF = 0.3
"""Operating point for the deployment metrics: obss/sahi's default confidence threshold."""


def operating_point(ev: Any, conf: float = DEPLOY_CONF) -> dict[str, float]:
    """Precision, recall and F1 at IoU 0.5 counting only detections scoring >= ``conf``, as a
    user running at that threshold sees them. Uses COCOeval's own matching (greedy by score,
    so a box above the threshold is matched exactly as in the AP computation); detections
    matched to ignored ground truth (crowd regions) count neither way."""
    tp = fp = positives = 0
    for e in ev.evalImgs:
        if e is None or e["aRng"] != ev.params.areaRng[0]:  # "all" areas only
            continue
        scores = np.asarray(e["dtScores"])
        kept = scores >= conf
        matched = np.asarray(e["dtMatches"][0]) > 0  # first IoU threshold: 0.5
        ignored = np.asarray(e["dtIgnore"][0], dtype=bool)
        tp += int((kept & matched & ~ignored).sum())
        fp += int((kept & ~matched & ~ignored).sum())
        positives += int((~np.asarray(e["gtIgnore"], dtype=bool)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / positives if positives else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {f"P@{conf}": precision, f"R@{conf}": recall, f"F1@{conf}": f1}


# SODA size bands (Cheng et al., "Towards Large-Scale Small Object Detection: Survey and
# Benchmarks", TPAMI 2023): COCO's "small" (area < 32^2) split into extremely / relatively /
# generally small. Same convention as COCO's ranges: by ground-truth "area", both ends inclusive.
SIZE_BANDS = (("eS", 0, 12**2), ("rS", 12**2, 20**2), ("gS", 20**2, 32**2))
BAND_METRICS = (*(f"AP_{b}" for b, _, _ in SIZE_BANDS), *(f"AR_{b}" for b, _, _ in SIZE_BANDS))


def evaluate(gt: dict[str, Any], detections: list[dict[str, Any]]) -> dict[str, float]:
    """COCO metrics with maxDets (1, 100, 500), plus precision / recall / F1 at
    ``DEPLOY_CONF`` (see :func:`operating_point`) and AP / AR per SODA size band
    (``SIZE_BANDS``; maxDets 100 like AP_small / AR_small, -1 when a band has no ground
    truth)."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO()
        coco_gt.dataset = gt
        coco_gt.createIndex()
        if not detections:
            return dict.fromkeys(
                (
                    "AP",
                    "AP50",
                    "AP75",
                    "AP_small",
                    "AP_medium",
                    "AP_large",
                    "AR500",
                    "AP@500",
                    "AP50@500",
                    f"P@{DEPLOY_CONF}",
                    f"R@{DEPLOY_CONF}",
                    f"F1@{DEPLOY_CONF}",
                    *BAND_METRICS,
                ),
                0.0,
            )
        coco_dt = coco_gt.loadRes(detections)
        ev = COCOeval(coco_gt, coco_dt, "bbox")
        ev.params.maxDets = [1, 100, 500]
        # Extra ranges after COCO's four: summarize() finds ranges by label and
        # operating_point() / AP@500 use index 0 ("all"), so the standard metrics are unchanged.
        ev.params.areaRng = [*ev.params.areaRng, *([lo, hi] for _, lo, hi in SIZE_BANDS)]
        ev.params.areaRngLbl = [*ev.params.areaRngLbl, *(b for b, _, _ in SIZE_BANDS)]
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    names = ["AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large",
             "AR1", "AR100", "AR500", "AR_small", "AR_medium", "AR_large"]  # fmt: skip
    metrics = {n: float(v) for n, v in zip(names, ev.stats, strict=True)}
    # COCOeval's summary AP uses maxDets 100; VisDrone's toolkit (and the SAHI paper) use 500.
    precision = ev.eval["precision"][:, :, :, 0, ev.params.maxDets.index(500)]  # [T, R, K]
    for key, sel in (("AP@500", precision), ("AP50@500", precision[:1])):
        valid = sel[sel > -1]
        metrics[key] = float(valid.mean()) if valid.size else 0.0
    m100 = ev.params.maxDets.index(100)
    for band, _, _ in SIZE_BANDS:
        a = ev.params.areaRngLbl.index(band)
        for key, arr in ((f"AP_{band}", ev.eval["precision"][:, :, :, a, m100]),  # [T, R, K]
                         (f"AR_{band}", ev.eval["recall"][:, :, a, m100])):  # [T, K]  # fmt: skip
            valid = arr[arr > -1]
            metrics[key] = float(valid.mean()) if valid.size else -1.0
    metrics.update(operating_point(ev))
    return metrics


def band_table_header() -> str:
    """Header of the size-band table (AP_small / AR_small and the SODA bands under them)."""
    cols = ["AP_small", *(f"AP_{b}" for b, _, _ in SIZE_BANDS),
            "AR_small", *(f"AR_{b}" for b, _, _ in SIZE_BANDS)]  # fmt: skip
    note = ", ".join(f"{b} {lo**0.5:g}-{hi**0.5:g} px" for b, lo, hi in SIZE_BANDS)
    return (
        f"Small objects by size band (SODA; box side {note}):\n\n| method | "
        + " | ".join(cols)
        + " |\n|---|"
        + "---:|" * len(cols)
    )


def band_table_row(label: str, r: dict[str, Any]) -> str:
    keys = ["AP_small", *(f"AP_{b}" for b, _, _ in SIZE_BANDS),
            "AR_small", *(f"AR_{b}" for b, _, _ in SIZE_BANDS)]  # fmt: skip
    cell = lambda v: "—" if v is None or v < 0 else f"{v:.4f}"  # noqa: E731
    return f"| {label} | " + " | ".join(cell(r.get(k)) for k in keys) + " |"


# --by-frame-size: images grouped by their longer side (image-size groups)
FRAME_SIZE_BINS = ((0, 1280, "<1280"), (1280, 2000, "1280-1999"), (2000, 4000, "2000-3999"),
                   (4000, 1 << 30, ">=4000"))  # fmt: skip


def frame_size_group(width: int, height: int) -> str:
    long_side = max(width, height)
    return next(label for lo, hi, label in FRAME_SIZE_BINS if lo <= long_side < hi)


def evaluate_by_frame_size(
    gt: dict[str, Any], detections: list[dict[str, Any]]
) -> dict[str, dict[str, float]]:
    """COCO metrics per frame-size group (``FRAME_SIZE_BINS``), groups with images only."""
    groups: dict[str, set[int]] = {}
    for im in gt["images"]:
        groups.setdefault(frame_size_group(im["width"], im["height"]), set()).add(im["id"])
    out = {}
    for _, _, label in FRAME_SIZE_BINS:
        ids = groups.get(label)
        if not ids:
            continue
        sub = {**gt, "images": [im for im in gt["images"] if im["id"] in ids],
               "annotations": [a for a in gt["annotations"] if a["image_id"] in ids]}  # fmt: skip
        m = evaluate(sub, [d for d in detections if d["image_id"] in ids])
        out[label] = {"images": len(ids), **{k: m[k] for k in
                      ("AP", "AP50", "AP_small", "AP_medium", "AP_large", "AR500")}}  # fmt: skip
    return out


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", choices=list(DATASETS), default="visdrone")
    parser.add_argument("--split", default="val")
    parser.add_argument("--root", type=Path, default=None, help="default: data/<dataset>")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--methods", nargs="+", default=ALL_METHODS)
    parser.add_argument("--limit", type=int, default=None, help="first N images only")
    parser.add_argument("--slice", type=int, default=640)
    parser.add_argument("--overlap", type=float, default=0.2)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--conf", type=float, default=0.05)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--max-det", type=int, default=300, help="per tile / per image")
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--half",
        action="store_true",
        help="FP16 for every library (Ultralytics: half; torchvision/Hugging Face: FP16 autocast)",
    )
    parser.add_argument(
        "--by-frame-size", action="store_true",
        help="also report AP per frame-size group (longer side <1280, 1280-1999, 2000-3999, "
        ">=4000 px) in each row's 'by_frame_size'",
    )  # fmt: skip
    parser.add_argument(
        "--channels-last", nargs="?", const="on", default="auto", choices=["auto", "on", "off"],
        help="easi's Ultralytics adapter in channels_last memory format: auto (library default: "
        "on for CUDA FP16), on (also the bare flag) or off",
    )  # fmt: skip
    common.add_network_switches(parser)
    parser.add_argument("--out", type=Path, default=common.REPO / "benchmarks" / "results")
    parser.add_argument(
        "--save-detections", type=Path, default=None, metavar="DIR",
        help="also write each method's COCO detections to DIR/<method>.json.gz, so the run can "
        "be re-scored (benchmarks/operating_points.py) without running the models again",
    )  # fmt: skip
    args = parser.parse_args(argv)
    switches = common.apply_network_switches(args)

    device = torch.device(args.device) if args.device else default_device()
    images, gt, name_to_eval = load_dataset(
        args.dataset, args.root, args.split, args.limit, download=args.download
    )
    if not images:
        raise SystemExit(f"no {args.dataset} {args.split} images found; use --download")
    model = common.load_model(args.model, device, half=args.half)
    if hasattr(model, "channels_last"):
        model.channels_last = common.CHANNELS_LAST[args.channels_last]
    print(f"{len(images)} images, {len(gt['annotations'])} GT boxes (incl. ignore), "
          f"{args.model} on {device}")  # fmt: skip
    if args.conf > DEPLOY_CONF:
        print(f"note: conf {args.conf} > {DEPLOY_CONF}: the P/R/F1@{DEPLOY_CONF} columns only see "
              f"boxes above {args.conf}")  # fmt: skip
    # Seam AP for every method: objects the run's own tile grid cuts (see seam_ground_truth).
    windows = {
        info["id"]: [[w.x1, w.y1, w.x2, w.y2] for w in calculate_slice_grid(
            info["width"], info["height"], args.slice, args.slice, args.overlap, args.overlap)]
        for info in gt["images"]
    }  # fmt: skip
    seam_gt, seam_objects = seam_ground_truth(gt, windows)
    print(
        f"| method | AP | AP50 | AP_small | seam AP | AR500 | AP50@500 | P@{DEPLOY_CONF} | "
        f"R@{DEPLOY_CONF} | F1@{DEPLOY_CONF} | s/img |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )

    sizes: dict[tuple[int, int], Path] = {}
    for info, path in zip(gt["images"], images, strict=True):
        sizes.setdefault((info["width"], info["height"]), path)
    warmup_images = list(sizes.values())

    results = []
    for method in args.methods:
        try:
            predict = make_predictor(method, model, args, device)
        except NotImplementedError as exc:  # e.g. ultralytics-tile on a torchvision model
            print(f"note: {method} skipped for {args.model}: {exc}", flush=True)
            continue
        try:
            for path in warmup_images:  # one per image size: MPS/cuDNN compile per new shape
                predict(path)
        except Exception as exc:
            if method not in ULTRALYTICS_TILE:
                raise
            print(f"WARNING: {method} failed on {path.name}: {exc!r}", flush=True)
            continue
        detections: list[dict[str, Any]] = []
        start = time.perf_counter()
        try:
            for image_id, path in enumerate(images, start=1):
                detections += _rows_to_coco(image_id, *predict(path), name_to_eval)
        except Exception as exc:  # if one library fails, keep the other rows
            if method not in ULTRALYTICS_TILE:
                raise
            print(f"WARNING: {method} failed on {path.name}: {exc!r}", flush=True)
            continue
        synchronize(device)
        seconds = (time.perf_counter() - start) / len(images)
        if args.save_detections is not None:
            save_detections(args.save_detections / f"{_safe_name(method)}.json.gz", detections)
        metrics = evaluate(gt, detections)
        metrics["seamAP"] = evaluate(seam_gt, detections)["AP"]
        if args.by_frame_size:
            metrics["by_frame_size"] = evaluate_by_frame_size(gt, detections)
        precision = predict.precision() if hasattr(predict, "precision") else "unknown"
        results.append({"method": method, "seconds_per_image": seconds,
                        "detections": len(detections), "precision": precision,
                        **metrics})  # fmt: skip
        print(f"| {method} | {metrics['AP']:.4f} | {metrics['AP50']:.4f} | "
              f"{metrics['AP_small']:.4f} | {metrics['seamAP']:.4f} | "
              f"{metrics.get('AR500', 0):.4f} | "
              f"{metrics.get('AP50@500', 0):.4f} | {metrics[f'P@{DEPLOY_CONF}']:.4f} | "
              f"{metrics[f'R@{DEPLOY_CONF}']:.4f} | {metrics[f'F1@{DEPLOY_CONF}']:.4f} | "
              f"{seconds:.3f} |", flush=True)  # fmt: skip

    report = {
        "benchmark": "accuracy",
        "dataset": f"{args.dataset}-{args.split}",
        "model": {"spec": args.model, "family": model.family, "name": model.display},
        "images": len(images),
        "seam_objects": seam_objects,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": common.environment(device),
        "config": {
            **{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
            **switches,
        },
        "results": results,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    tag = "".join(c if c.isalnum() or c in "-_." else "_" for c in model.display)
    data = args.dataset if args.split == "val" else f"{args.dataset}-{args.split}"
    stem = f"accuracy-{data}-{tag}-{device.type}-{report['timestamp'].replace(':', '')}"
    (args.out / f"{stem}.json").write_text(json.dumps(report, indent=2))
    lines = [
        f"{args.dataset} {args.split}, {len(images)} images, {args.model}, slice {args.slice}, "
        f"overlap {args.overlap}, conf {args.conf}, imgsz {args.imgsz}, on "
        f"{report['environment'].get('gpu') or report['environment']['cpu']}, "
        f"easi {report['environment']['easi_commit']}, sahi "
        f"{report['environment']['sahi']}, supervision {report['environment']['supervision']}.",
        "",
        "| method | AP | AP50 | AP75 | AP_small | AP_medium | AP_large | seam AP | AR500 | "
        f"AP@500 | AP50@500 | P@{DEPLOY_CONF} | R@{DEPLOY_CONF} | F1@{DEPLOY_CONF} | s/img |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| {r['method']} | {r['AP']:.4f} | {r['AP50']:.4f} | {r['AP75']:.4f} | "
            f"{r['AP_small']:.4f} | {r['AP_medium']:.4f} | {r['AP_large']:.4f} | "
            f"{r['seamAP']:.4f} | {r.get('AR500', 0):.4f} | {r.get('AP@500', 0):.4f} | "
            f"{r.get('AP50@500', 0):.4f} | "
            f"{r[f'P@{DEPLOY_CONF}']:.4f} | {r[f'R@{DEPLOY_CONF}']:.4f} | "
            f"{r[f'F1@{DEPLOY_CONF}']:.4f} | {r['seconds_per_image']:.3f} |"
        )
    if results and "AP_eS" in results[0]:
        lines += ["", band_table_header(), *(band_table_row(r["method"], r) for r in results)]
    if args.by_frame_size and results:
        groups = list(results[0]["by_frame_size"])
        lines += ["", "AP by frame size (longer side; images per group: "
                  + ", ".join(f"{g} {results[0]['by_frame_size'][g]['images']}" for g in groups)
                  + ")", "", "| method | " + " | ".join(groups) + " |",
                  "|---|" + "---:|" * len(groups)]  # fmt: skip
        for r in results:
            lines.append(
                f"| {r['method']} | "
                + " | ".join(f"{r['by_frame_size'][g]['AP']:.4f}" for g in groups)
                + " |"
            )
    (args.out / f"{stem}.md").write_text("\n".join(lines) + "\n")
    print(f"\nWrote {args.out / stem}.json and .md")
    return report


if __name__ == "__main__":
    main()
