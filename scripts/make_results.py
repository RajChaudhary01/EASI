#!/usr/bin/env python3
"""Build the results page and the README results table from one benchmark run's files.

    python3 scripts/make_results.py bench_runs/main bench_runs/extras \\
        --page docs/benchmarks/results.md --readme README.md

Every number is copied from the run's JSON files (speed, accuracy, bootstrap, nms-memory);
nothing is typed by hand. The run must come from one commit: files from different
``easi_commit`` values are refused (``--allow-mixed`` only for dry runs). Which results
the README headline shows is fixed below (``HEADLINE``), not chosen after seeing the numbers.

A later run may redo only part of an earlier one (``--base``): the other libraries' accuracy
rows do not depend on EASI's code, so they can stay from the earlier run.

    python3 scripts/make_results.py bench_runs/new --base bench_runs/earlier \\
        --page docs/benchmarks/results.md --readme README.md

Each folder must still come from one commit. Speed is taken from the new run only (every
ratio is same-run). An accuracy table keeps the new run's EASI rows and adds the base run's
other rows (supervision, obss/sahi, Ultralytics tile), each row labelled with its commit.
Everything else (bootstrap, ablation, overlap, memory) comes from the new run, or from the
base run where the new one has none.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

# README headline: (row label, how to find it). Fixed before the final run.
HEADLINE = {
    "speed_model": "yolo11n.pt",
    "trt_model": "yolo11n.engine",
    "resolution": "4k",
    # the pure 320 px-trained model was not trained for v0.1 so the
    # headline accuracy row is the fine-tuned 640 px model on 640 px tiles
    "acc_model": "yolo11s-visdrone-tiles",
    "acc_slice": 640,
    "acc_split": "test-dev",
    "acc_half": True,  # AP at the precision of the speed rows
}
PRECISION = "FP16" if HEADLINE["acc_half"] else "FP32"
# all start from a CPU NumPy frame; Ultralytics' own tiling needs ultralytics >= 8.4.204
SPEED_METHODS = ("easi[host]", "supervision", "sahi", "ultralytics-tile")
SPEED_ON_GPU = "easi[vram]"  # only EASI accepts a frame already on the GPU
ACC_METHODS = ("easi:seam_wbf", "supervision", "sahi", "ultralytics-tile")
HEADER = ["EASI", "supervision", "obss/sahi", "Ultralytics tile"]  # the columns of the above
METHODS = Path(__file__).resolve().parent.parent / "docs" / "benchmarks" / "METHODS.md"
README_START, README_END = "<!-- results:start -->", "<!-- results:end -->"


def _old_names(text: str) -> str:
    """Files from before the rename say torch-sahi; read them with the new names."""
    for old, new in (("torch-sahi[", "easi["), ("torch-sahi:", "easi:"), ("torch_sahi", "easi")):
        text = text.replace(old, new)
    return text


def load(dirs: list[Path]) -> dict[str, list[tuple[Path, Any]]]:
    found: dict[str, list[tuple[Path, Any]]] = {}
    for d in dirs:
        for path in sorted(d.rglob("*.json")):
            # studies with their own reports (A/B, batch sweeps, the pass-size sweep): their
            # tagged speed runs would duplicate the headline settings
            if any(
                p
                in (
                    "caches",
                    "caches_overlap",
                    "check",
                    "ft_assets",
                    "rerun",
                    "batch",
                    "batch_sweep",
                    "passsize",
                    "multilabel",
                    "zoom",
                    "release_cuda",
                )
                for p in path.relative_to(d).parts
            ):
                continue
            data = json.loads(_old_names(path.read_text(encoding="utf-8")))
            kind = data.get("benchmark") if isinstance(data, dict) else None
            # the run's start checks (speed-check, speed-check-fp16: one call, no warm-up) prove
            # every library runs; their times include one-time compile and are not results
            if kind == "speed" and data.get("config", {}).get("warmup") == 0:
                continue
            if kind is None and path.name.startswith("bootstrap"):
                kind = path.stem  # bootstrap, bootstrap-seam, bootstrap-dota
            if kind is None and path.name in ("ablation.json", "overlap.json"):
                kind = path.stem
            if kind:
                found.setdefault(kind, []).append((path, data))
    return found


def commits(found: dict[str, list[tuple[Path, Any]]]) -> dict[str, list[str]]:
    seen: dict[str, list[str]] = {}
    for items in found.values():
        for path, data in items:
            env = data.get("environment") if isinstance(data, dict) else None
            if env:
                seen.setdefault(str(env.get("easi_commit")), []).append(path.name)
    return seen


def machines_section(found: dict[str, list[tuple[Path, Any]]]) -> list[str]:
    """One line per machine the run's files came from, with the kinds of results it made. A
    run split over two machines times on one GPU and measures AP on another: AP does not depend
    on the GPU, but the accuracy tables' ``s/img`` is then the accuracy machine's time."""
    kinds: dict[tuple[str, ...], set[str]] = {}
    for kind, items in found.items():
        for _, data in items:
            env = data.get("environment") if isinstance(data, dict) else None
            if env:
                key = tuple(str(env.get(k)) for k in ("gpu", "device", "cpu", "platform",
                                                        "torch", "torchvision"))  # fmt: skip
                kinds.setdefault(key, set()).add(kind)
    lines = []
    for (gpu, device, cpu, platform, torch_v, tv), names in kinds.items():
        what = f" ({', '.join(sorted(names))})" if len(kinds) > 1 else ""
        lines.append(f"- Device{what}: {gpu if gpu != 'None' else device}, CPU: {cpu}, "
                     f"{platform}, torch {torch_v}, torchvision {tv}")  # fmt: skip
    timed = [k for k, names in kinds.items() if names & {"speed"}]
    measured = [k for k, names in kinds.items() if names & {"accuracy"}]
    if timed and measured and set(timed) != set(measured):
        lines.append("- AP does not depend on the GPU (an RX 9070 XT matched an RTX 3090 "
                     "to 0.0005 AP on the same settings); the accuracy tables' s/img is the "
                     "accuracy machine's time, not comparable with the speed tables")  # fmt: skip
    return lines


def _commit_of(data: Any) -> str:
    env = data.get("environment") if isinstance(data, dict) else None
    return str((env or {}).get("easi_commit"))


def _tagged(data: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    """A copy of an accuracy file's data holding ``rows``, each labelled with its commit."""
    commit = _commit_of(data)
    return {**data, "results": [{**r, "commit": commit} for r in rows]}


def merge_base(
    found: dict[str, list[tuple[Path, Any]]], base: dict[str, list[tuple[Path, Any]]]
) -> dict[str, list[tuple[Path, Any]]]:
    """Combine a run with the earlier run it only partly redid (module docstring).

    Speed: new run only. Accuracy: per (dataset, split, tile, overlap, precision, model) the new
    run's rows, plus the base run's rows that are not EASI's and that the new run lacks, each row
    carrying its commit. Other kinds: the new run's, else the base run's."""
    merged = {kind: list(items) for kind, items in found.items()}
    new_acc = found.get("accuracy", [])
    new_methods: dict[tuple, set[str]] = {}
    tagged = []
    for path, data in new_acc:
        key = (acc_key(data), data["model"]["name"])
        new_methods.setdefault(key, set()).update(r["method"] for r in data["results"])
        tagged.append((path, _tagged(data, data["results"])))
    for path, data in base.get("accuracy", []):
        key = (acc_key(data), data["model"]["name"])
        have = new_methods.get(key)
        rows = data["results"]
        if have is not None:  # the new run redid this table: keep only what it did not measure
            rows = [
                r for r in rows if not r["method"].startswith("easi") and r["method"] not in have
            ]
        if rows:
            tagged.append((path, _tagged(data, rows)))
    if tagged:
        merged["accuracy"] = tagged
    for kind, items in base.items():
        if kind not in ("accuracy", "speed") and kind not in merged:
            merged[kind] = list(items)
    if "speed" not in merged and "speed" in base:
        merged["speed"] = list(base["speed"])
    return merged


def fmt(x: float | None, digits: int = 1) -> str:
    return "—" if x is None else f"{x:.{digits}f}"


def _channels_last(value: Any) -> str:
    """A run's ``channels_last`` setting: "default" (False at first, when that was the
    library default, or "auto" after), "on" or "off"."""
    if value in (None, False, "auto", "default"):
        return "default"
    return "on" if value in (True, "on") else "off"


def _speed_setting(cfg: dict[str, Any], key: str) -> Any:
    """``cfg[key]`` as compared with ``DEFAULT_SPEED`` (channels_last normalised)."""
    value = cfg.get(key, DEFAULT_SPEED.get(key))
    return _channels_last(value) if key == "channels_last" else value


def speed_title(cfg: dict[str, Any]) -> str:
    flags = [
        f"batch {cfg['batch']}",
        "FP16" if cfg.get("half") else "FP32",
        f"slice {cfg['slice']}",
        f"overlap {cfg['overlap']:g}",
    ]
    flags += [f for f in ("full_frame", "flip_tta", "cudnn_benchmark") if cfg.get(f)]
    cl = _channels_last(cfg.get("channels_last"))
    if cl != "default":
        flags.append(f"channels_last {cl}")
    if cfg.get("easi_compile", "auto") != "auto":
        flags.append(f"compile {cfg['easi_compile']}")
    return ", ".join(flags)


def speed_section(items: list[tuple[Path, Any]]) -> list[str]:
    out = [
        "## Speed",
        "",
        "Median ms per frame (lower is better); x = supervision's time / this method's time.",
        "",
    ]
    for path, data in items:
        out += [
            f"### {speed_title(data['config'])}",
            "",
            f"`{path.name}`",
            "",
            "| model | resolution | method | precision | median ms | fps | peak MB | x |",
            "|---|---|---|---|---:|---:|---:|---:|",
        ]
        for res in data["results"]:
            sv = next((r["median_ms"] for r in res["rows"] if r["method"] == "supervision"), None)
            for r in res["rows"]:
                ms = r.get("median_ms")
                ratio = f"{sv / ms:.2f}" if sv and ms else "—"
                out.append(
                    f"| {res['model']} | {res['resolution']} | {r['method']} | "
                    f"{r.get('precision', '—')} | {fmt(ms)} | {fmt(r.get('fps'), 2)} | "
                    f"{fmt(r.get('peak_mem_mb'), 0)} | {ratio} |"
                )
        out.append("")
    return out


def acc_key(data: dict[str, Any]) -> tuple:
    c = data["config"]
    return (c["dataset"], c["split"], c["slice"], c.get("overlap"), bool(c.get("half")))


# accuracy tables by the weights' training data: (heading, datasets); () takes the rest
ACC_GROUPS = [
    ("COCO-trained models", ("visdrone", "dota")),
    ("Fine-tuned on VisDrone", ("visdrone10",)),
    ("Other datasets", ()),
]


def accuracy_section(items: list[tuple[Path, Any]]) -> list[str]:
    out = [
        "## Accuracy",
        "",
        "COCO AP at conf 0.05 (max 500 detections); P/R/F1 at conf 0.3 (obss/sahi's default).",
        "",
    ]
    labelled = any("commit" in r for _, d in items for r in d["results"])
    groups: dict[tuple, list[dict[str, Any]]] = {}
    for _, data in items:
        groups.setdefault(acc_key(data), []).append(data)
    named = {d for _, datasets in ACC_GROUPS for d in datasets}
    for heading, datasets in ACC_GROUPS:
        keys = [k for k in sorted(groups, key=str) if k[0] in datasets or
                (not datasets and k[0] not in named)]  # fmt: skip
        if keys:
            out += [f"### {heading}", ""]
        for key in keys:
            out += _accuracy_table(key, groups[key], labelled)
    return out


# Size-band columns benchmarks/accuracy.py writes (SIZE_BANDS there): SODA's split of "small".
BAND_COLUMNS = ("AP_small", "AP_eS", "AP_rS", "AP_gS", "AR_small", "AR_eS", "AR_rS", "AR_gS")


def _accuracy_table(key: tuple, runs: list[dict[str, Any]], labelled: bool) -> list[str]:
    dataset, split, slice_, overlap, half = key
    out = [
        f"#### {dataset} {split}, slice {slice_}, overlap {overlap:g}, "
        f"{'FP16' if half else 'FP32'}",
        "",
        "| model | method | AP | AP50 | AP75 | AP_small | AP_medium | AP_large | seam AP | "
        "AR500 | P@0.3 | R@0.3 | F1@0.3 | s/img |" + (" commit |" if labelled else ""),
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
        + ("---|" if labelled else ""),
    ]
    for data in sorted(runs, key=lambda d: d["model"]["name"]):
        for r in data["results"]:
            out.append(
                f"| {data['model']['name']} | {r['method']} | {fmt(r['AP'], 4)} | "
                f"{fmt(r['AP50'], 4)} | {fmt(r.get('AP75'), 4)} | {fmt(r['AP_small'], 4)} | "
                f"{fmt(r.get('AP_medium'), 4)} | {fmt(r.get('AP_large'), 4)} | "
                f"{fmt(r.get('seamAP'), 4)} | {fmt(r.get('AR500'), 4)} | "
                f"{fmt(r.get('P@0.3'), 3)} | {fmt(r.get('R@0.3'), 3)} | "
                f"{fmt(r.get('F1@0.3'), 3)} | {fmt(r['seconds_per_image'], 3)} |"
                + (f" `{r.get('commit')}` |" if labelled else "")
            )
    banded = [(d, r) for d in sorted(runs, key=lambda d: d["model"]["name"])
              for r in d["results"] if "AP_eS" in r]  # fmt: skip
    if banded:  # runs from before the size bands have none: no table
        cell = lambda v: "—" if v is None or v < 0 else f"{v:.4f}"  # noqa: E731
        out += ["", "Small objects by size band (SODA; box side eS < 12 px, rS 12-20 px, "
                "gS 20-32 px):", "", "| model | method | " + " | ".join(BAND_COLUMNS) + " |",
                "|---|---|" + "---:|" * len(BAND_COLUMNS)]  # fmt: skip
        out += [
            f"| {d['model']['name']} | {r['method']} | "
            + " | ".join(cell(r.get(k)) for k in BAND_COLUMNS)
            + " |"
            for d, r in banded
        ]
    return [*out, ""]


LIBRARIES = {"EASI": "easi:", "obss/sahi": "sahi", "supervision": "supervision",
             "Ultralytics tile": "ultralytics-tile"}  # fmt: skip


def best_settings_section(items: list[tuple[Path, Any]]) -> list[str]:
    """Each library's most accurate measured setting (highest AP) for the headline model,
    tile size and split, next to EASI's default: the rule is fixed, not chosen per result."""
    name = HEADLINE["acc_model"] + ".pt"
    runs = [
        d
        for _, d in items
        if d["model"]["name"] == name
        and d["config"]["slice"] == HEADLINE["acc_slice"]
        and d["config"]["split"] == HEADLINE["acc_split"]
        and bool(d["config"].get("half")) == HEADLINE["acc_half"]
    ]
    rows = [r for d in runs for r in d["results"]]
    if not rows:
        return []
    out = [
        f"## Most accurate setting per library ({HEADLINE['acc_model']}, "
        f"{HEADLINE['acc_slice']} px tiles, VisDrone {HEADLINE['acc_split']}, {PRECISION})",
        "",
        "Each library's highest-AP setting among those measured, plus EASI's default.",
        "",
        "| library | setting | AP | AP_small | seam AP | s/img |",
        "|---|---|---:|---:|---:|---:|",
    ]
    picks = [("EASI (default)", next((r for r in rows if r["method"] == "easi:seam_wbf"), None))]
    for label, prefix in LIBRARIES.items():
        mine = [r for r in rows if r["method"].startswith(prefix)]
        picks.append((label, max(mine, key=lambda r: r["AP"]) if mine else None))
    for label, r in picks:
        if r is not None:
            out.append(
                f"| {label} | {r['method']} | {fmt(r['AP'], 4)} | "
                f"{fmt(r['AP_small'], 4)} | {fmt(r.get('seamAP'), 4)} | "
                f"{fmt(r['seconds_per_image'], 3)} |"
            )
    return [*out, ""]


# Speed and accuracy side by side, same weights (COCO yolo11s, FP16, 640 px tiles, overlap
# 0.2): (label, accuracy method, speed method, speed run flags that must be set). Fixed rule.
SHOWCASE_MODEL = "yolo11s.pt"
SHOWCASE = [
    ("EASI (default)", "easi:seam_wbf", "easi[host]", {}),
    ("EASI, + full-frame 640", "easi:seam_wbf+full", "easi[host]", {"full_frame": True}),
    ("EASI, + flip TTA", "easi:seam_wbf+flip", "easi[host]", {"flip_tta": True}),
    ("supervision", "supervision", "supervision", {}),
    ("obss/sahi (default)", "sahi", "sahi", {}),
    ("Ultralytics tile", "ultralytics-tile", "ultralytics-tile", {}),
]


def _showcase_speed(
    items, flags: dict[str, bool], method: str, half: bool = True, tile: int = 640
) -> float | None:
    """ms/frame of ``method`` for SHOWCASE_MODEL at 4K, batch 16 (FP16 and 640 px tiles unless
    told otherwise), the default settings except ``flags`` (full_frame / flip_tta). None if not
    measured."""
    want = {**DEFAULT_SPEED, "full_frame": False, "flip_tta": False, "slice": tile, **flags}
    for _, data in items:
        c = data["config"]
        wrong = any(_speed_setting(c, k) != v for k, v in want.items())
        if wrong or bool(c.get("half")) != half:
            continue
        for res in data["results"]:
            if res["model"] == SHOWCASE_MODEL and res["resolution"] == CHART_RES["key"]:
                for r in res["rows"]:
                    if r["method"] == method:
                        return r["median_ms"]
    return None


def _default_rows(accs: list[dict[str, Any]]) -> dict[str, Any]:
    """Accuracy rows by method, with ``sahi`` as obss/sahi itself runs below conf 0.1: it
    switches to NMS on IoU there. The harness's ``sahi`` method forces its GreedyNMM merge
    (``force_postprocess_type``), so the NMS run stands in for it where there is one."""
    rows = {r["method"]: r for d in accs for r in d["results"]}
    if "sahi:nms-iou" in rows and all(d["config"]["conf"] < 0.1 for d in accs):
        rows["sahi"] = rows["sahi:nms-iou"]
    return rows


def showcase_section(found: dict[str, list[tuple[Path, Any]]]) -> list[str]:
    accs = [d for _, d in found.get("accuracy", [])
            if d["model"]["name"] == SHOWCASE_MODEL and d["config"]["slice"] == 640
            and d["config"]["split"] == "val" and d["config"].get("half")
            and d["config"]["dataset"] == "visdrone"]  # fmt: skip
    rows = _default_rows(accs)
    if not rows:
        return []
    out = [
        f"## Speed and accuracy, same weights ({SHOWCASE_MODEL} COCO, FP16, 640 px tiles)",
        "",
        "4K frame from CPU memory, batch 16 (ms, lower is better); VisDrone val COCO AP at conf "
        "0.05, P/R/F1 at 0.3. Every library runs the same weights, tiles and conf.",
        "",
        "| library, setting | 4K ms | AP | AP50 | AP_small | seam AP | P@0.3 | R@0.3 | F1@0.3 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, acc_method, speed_method, flags in SHOWCASE:
        r = rows.get(acc_method)
        ms = _showcase_speed(found.get("speed", []), flags, speed_method)
        if r is None and ms is None:
            continue
        r = r or {}
        out.append(
            f"| {label} | {fmt(ms)} | {fmt(r.get('AP'), 4)} | {fmt(r.get('AP50'), 4)} | "
            f"{fmt(r.get('AP_small'), 4)} | {fmt(r.get('seamAP'), 4)} | {fmt(r.get('P@0.3'), 3)} | "
            f"{fmt(r.get('R@0.3'), 3)} | {fmt(r.get('F1@0.3'), 3)} |"
        )
    return [*out, ""]


# Speed vs AP charts: the SHOWCASE rows, speed always from the COCO yolo11s speed runs.
# (file suffix, title, accuracy model, dataset, FP16, tile px) -- all VisDrone val; time and AP
# always at the same precision and tile size.
CHARTS = [
    ("coco", "yolo11s COCO weights, VisDrone val, 640 px tiles; AP and time at FP16",
     SHOWCASE_MODEL, "visdrone", True, 640),
    ("finetuned", "yolo11s-visdrone-tiles (fine-tuned), VisDrone10 val, 640 px tiles; AP at FP16, "
     "time at FP16 (COCO weights)",
     "yolo11s-visdrone-tiles.pt", "visdrone10", True, 640),
    ("finetuned-fp32", "yolo11s-visdrone-tiles (fine-tuned), VisDrone10 val, 640 px tiles; AP at "
     "FP32, time at FP32 (COCO weights)",
     "yolo11s-visdrone-tiles.pt", "visdrone10", False, 640),
    ("coco-320", "yolo11s COCO weights, VisDrone val, 320 px tiles; AP and time at FP16",
     SHOWCASE_MODEL, "visdrone", True, 320),
    ("finetuned-320", "yolo11s-visdrone-tiles320 (trained on 320 px tiles), VisDrone10 val, 320 px "
     "tiles; AP at FP16, time at FP16 (COCO weights)",
     "yolo11s-visdrone-tiles320.pt", "visdrone10", True, 320),
]  # fmt: skip
# the boxes under each chart: (key, value); {zoom} marks where the zoom row's weights differ
CHART_FACTS = {
    "coco": (("Model", "yolo11s, COCO weights"), ("AP on", "VisDrone val"),
             ("Precision", "FP16, time and AP"), ("Tiles", "640 px"),
             ("Timed on", "RTX 3090, {res} frame, batch 16")),
    "finetuned": (("Fine-tuned model", "yolo11s-visdrone-tiles"), ("AP on", "VisDrone10 val"),
                  ("Precision", "FP16, time and AP"), ("Tiles", "640 px"),
                  ("Timed on", "RTX 3090, {res}, COCO weights{zoom}")),
    "finetuned-fp32": (("Fine-tuned model", "yolo11s-visdrone-tiles"), ("AP on", "VisDrone10 val"),
                       ("Precision", "FP32, time and AP"), ("Tiles", "640 px"),
                       ("Timed on", "RTX 3090, {res}, COCO weights")),
    "finetuned-320": (("320 px-trained model", "yolo11s-visdrone-tiles320"),
                      ("AP on", "VisDrone10 val"), ("Precision", "FP16, time and AP"),
                      ("Tiles", "320 px"), ("Timed on", "RTX 3090, {res}, COCO weights")),
    "coco-320": (("Model", "yolo11s, COCO weights"), ("AP on", "VisDrone val"),
                 ("Precision", "FP16, time and AP"), ("Tiles", "320 px"),
                 ("Timed on", "RTX 3090, {res} frame, batch 16")),
}  # fmt: skip
# frame size the speed-vs-AP charts are timed on (``--resolution``); the headline stays at 4K
CHART_RES = {"key": HEADLINE["resolution"], "label": "4K"}
CHART_BG, CHART_INK, CHART_MUTED = "#fcfcfb", "#0b0b0b", "#52514e"
CHART_BLUE, CHART_TINT, CHART_GREY = "#1f4fd8", "#edf1fa", "#a3b0c6"  # EASI, its row, the rest


def _library(acc_method: str) -> str:
    return next(lib for lib, prefix in LIBRARIES.items() if acc_method.startswith(prefix))


def _setting(label: str) -> str:
    """'EASI, + flip TTA' -> '+ flip TTA', 'obss/sahi (default)' -> 'default'."""
    if ", " in label:
        return label.split(", ", 1)[1]
    return label.split("(", 1)[1].rstrip(")") if "(" in label else "default"


def chart_points(
    found, model: str, dataset: str, half: bool, tile: int = 640
) -> list[tuple[str, str, float, float]]:
    """(library, setting, 4K ms, AP) for each SHOWCASE row with both numbers: accuracy of
    ``model`` on ``dataset`` val at ``tile`` px tiles, speed from the SHOWCASE (COCO yolo11s)
    runs."""
    accs = [d for _, d in found.get("accuracy", [])
            if d["model"]["name"] == model and d["config"]["slice"] == tile
            and d["config"]["split"] == "val" and bool(d["config"].get("half")) == half
            and d["config"]["dataset"] == dataset]  # fmt: skip
    rows = _default_rows(accs)
    points = []
    for label, acc_method, speed_method, flags in SHOWCASE:
        ms = _showcase_speed(found.get("speed", []), flags, speed_method, half, tile)
        ap = rows.get(acc_method, {}).get("AP")
        if ms is not None and ap is not None:
            points.append((_library(acc_method), _setting(label), ms, ap))
    return points


def pass_point(
    dirs: list[Path], model: str, dataset: str, half: bool, tile: int = 640
) -> tuple[float, float, float] | None:
    """(4K ms with the 1280 px full-frame pass, 4K ms without, AP with it) of ``model`` from the
    run's pass-size sweep (``<run>/passsize``, FP16), host frames, mean over its
    passes. The sweep times the chart's own frame. Timed with
    ``model``, or at 320 px tiles with the COCO weights, as the chart's other rows are (unlike
    zoom, the pass costs the same whatever the weights detect)."""
    if not half:  # the sweep was timed at FP16 only
        return None
    end = "" if tile == 640 else str(tile)
    ms: dict[bool, list[float]] = {True: [], False: []}
    ap = None
    timed = model if tile == 640 else SHOWCASE_MODEL
    for sub, kind in (("speed", "speed"), ("acc", "accuracy")):
        folders = [d / "passsize" / (sub + end) for d in dirs]
        for path in (f for folder in folders for f in sorted(folder.rglob("*.json"))):
            data = json.loads(_old_names(path.read_text(encoding="utf-8")))
            if not isinstance(data, dict) or data.get("benchmark") != kind:
                continue
            c = data["config"]
            if kind == "speed":
                want = {**DEFAULT_SPEED, "slice": tile, "tag": c.get("tag"), "easi_full_size": None}
                got = {k: _speed_setting(c, k) for k in want}
                size = got.pop("easi_full_size")
                want.pop("easi_full_size")
                if not c.get("half") or got != want or size not in (None, 1280):
                    continue
                if c.get("easi_multi_label"):  # another mode, with its own AP row
                    continue
                ms[size == 1280] += [
                    row["median_ms"] for res in data["results"]
                    if res["model"] == timed and res["resolution"] == CHART_RES["key"]
                    for row in res["rows"] if row["method"] == "easi[host]"]  # fmt: skip
            elif (data["model"]["name"] == model and c["slice"] == tile and c["split"] == "val"
                  and c["dataset"] == dataset and bool(c.get("half")) == half):  # fmt: skip
                rows = {row["method"]: row for row in data["results"]}
                ap = rows.get("easi:seam_wbf+full1280", {}).get("AP", ap)
    if not ms[True] or not ms[False] or ap is None:
        return None
    return sum(ms[True]) / len(ms[True]), sum(ms[False]) / len(ms[False]), ap


def zoom_point(
    dirs: list[Path], model: str, dataset: str, half: bool, tile: int = 640
) -> tuple[float, float, float, float | None] | None:
    """(4K ms with zoom 1280, 4K ms with zoom off, AP with zoom 1280,
    time per val image over the default's or None) of ``model`` from the
    run's zoom timings (``<run>/zoom``), host frames, mean over its repeated passes. None
    unless the same weights were timed: the tiles zoomed depend on what the weights detect."""
    if not half or tile != 640:  # the study was timed at FP16 on 640 px tiles only
        return None
    ms: dict[bool, list[float]] = {True: [], False: []}
    ap = ratio = None
    for path in (f for d in dirs for f in sorted((d / "zoom").rglob("*.json"))):
        data = json.loads(_old_names(path.read_text(encoding="utf-8")))
        kind = data.get("benchmark") if isinstance(data, dict) else None
        c = data["config"] if kind in ("speed", "accuracy") else {}
        if kind == "speed" and c.get("half") and c.get("batch") == 16 and c.get("slice") == 640:
            if c.get("easi_zoom_size") not in (None, 1280):
                continue
            ms[c.get("easi_zoom_size") == 1280] += [
                row["median_ms"] for res in data["results"]
                if res["model"] == model and res["resolution"] == CHART_RES["key"]
                for row in res["rows"] if row["method"] == "easi[host]"]  # fmt: skip
        elif (kind == "accuracy" and data["model"]["name"] == model and c["slice"] == 640
              and c["split"] == "val" and c["dataset"] == dataset
              and bool(c.get("half")) == half):  # fmt: skip
            rows = {row["method"]: row for row in data["results"]}
            on, off = (rows.get(m, {}) for m in ("easi:seam_wbf+zoom1280", "easi:seam_wbf"))
            ap = on.get("AP", ap)
            if on.get("seconds_per_image") and off.get("seconds_per_image"):
                ratio = on["seconds_per_image"] / off["seconds_per_image"]
    if not ms[True] or not ms[False] or ap is None:
        return None
    return sum(ms[True]) / len(ms[True]), sum(ms[False]) / len(ms[False]), ap, ratio


def _chart_svg(title: str, points, facts=()) -> str:
    """Speed and AP as mirrored bars, fastest first: time to the left, AP to the right, the
    names between them. EASI rows are blue, the plain EASI row on a tint. Both scales are cut so
    the close rows stay apart, with break marks on the cut bars and the cut named in the legend:
    time starts at zero and stops a little past the slowest row within 2x of the fastest; AP
    starts just below the lowest row.
    ``facts``: (key, value) boxes under the legend."""
    ink, muted = CHART_INK, CHART_MUTED
    rows = sorted(points, key=lambda p: p[2])
    top, row_h, left, right, track, bar = 146, 56, 440, 760, 300, 22
    max_ms, max_ap = max(p[2] for p in rows), max(p[3] for p in rows)
    near = max(p[2] for p in rows if p[2] <= 2 * rows[0][2])
    scale_ms = min(max_ms, 10 * math.ceil(1.15 * near / 10))
    if sum(p[2] > scale_ms for p in rows) > 2:  # the cut would make most rows look the same
        scale_ms = max_ms
    min_ap = min(p[3] for p in rows)
    # AP starts below the lowest row, far enough that its bar (at least a fifth of the track)
    # reaches past the break marks near the base, which would otherwise chop its end
    base_ap = max(0.0, math.floor(100 * (min_ap - 0.25 * (max_ap - min_ap))) / 100)
    cuts = [f"time past {scale_ms:.0f} ms"] if scale_ms < max_ms else []
    cuts += [f"AP below {base_ap:.2f}"] if base_ap > 0 else []
    foot = top + row_h * len(rows) + 12
    height = foot + (162 if facts else 72)
    out = []

    def rect(x, y, w, fill, opacity=1.0):
        out.append(f'<rect x="{x:.1f}" y="{y}" width="{w:.1f}" height="{bar}" rx="{bar / 2}" '
                   f'fill="{fill}" fill-opacity="{opacity}"/>')  # fmt: skip

    def text(x, y, value, size, weight, fill, anchor):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'fill="{fill}" text-anchor="{anchor}">{value}</text>')  # fmt: skip

    text(36, 128, f"Time per {CHART_RES['label']} frame, ms", 17, 600, muted, "start")
    text(1164, 128, "AP", 17, 600, muted, "end")
    for i, (lib, setting, ms, ap) in enumerate(rows):
        y, ours = top + i * row_h, lib == "EASI"
        tinted = ours and setting == "default"  # one highlighted row: EASI as it ships
        mid = y + row_h / 2 - 2
        if tinted:
            out.append(f'<rect x="20" y="{y}" width="1160" height="{row_h - 4}" rx="14" '
                       f'fill="{CHART_TINT}"/>')  # fmt: skip
        w_ms = track * min(ms / scale_ms, 1)
        w_ap = track * (ap - base_ap) / ((max_ap - base_ap) or 1)
        bar_y = mid - bar / 2
        rect(left - track, bar_y, track, "#dfe3ea", 0.55)
        rect(right, bar_y, track, "#dfe3ea", 0.55)
        rect(left - w_ms, bar_y, w_ms, CHART_BLUE if ours else CHART_GREY)
        rect(right, bar_y, w_ap, CHART_BLUE if ours else CHART_GREY)
        # break marks: two slanted gaps at the cut end (time: far end, AP: base)
        breaks = [right + 26] if base_ap > 0 else []
        breaks += [left - track + 26] if ms > scale_ms else []
        gap = CHART_TINT if tinted else CHART_BG
        for x in (x + dx for x in breaks for dx in (0, 6)):
            out.append(f'<path d="M{x - 4} {bar_y + bar + 1}L{x + 4} {bar_y - 1}" '
                       f'stroke="{gap}" stroke-width="2"/>')  # fmt: skip
        name = lib if setting == "default" else f"{lib} {setting}"
        text(600, mid + 7, name, 19, 800 if ours else 600, ink, "middle")
        size, weight = (23, 800) if ours else (20, 600)
        text(36, mid + 8, f"{ms:.1f}", size, 800 if ms == rows[0][2] else weight,
             CHART_BLUE if ours else ink, "start")  # fmt: skip
        text(1164, mid + 8, f"{ap:.4f}", size, weight, CHART_BLUE if ours else ink, "end")
    # legend: whose bars are whose, the break marks (the columns are named above the bars)
    mid = foot + 36
    out.append(f'<path d="M36 {foot}H1164M284 {mid - 14}v28" stroke="#dcdbd6"/>')
    for x, fill, label, lx in (
        (36, CHART_BLUE, "EASI", 64),
        (136, CHART_GREY, "Other libraries", 164),
    ):
        out.append(f'<rect x="{x}" y="{mid - 9}" width="18" height="18" rx="5" fill="{fill}"/>')
        text(lx, mid + 6, label, 17, 400, muted, "start")
    if cuts:
        out.append(
            f'<rect x="308" y="{mid - 9}" width="46" height="18" rx="9" fill="{CHART_GREY}"/>'
        )
        out.extend(f'<path d="M{x - 4} {mid + 10}L{x + 4} {mid - 10}" stroke="{CHART_BG}" '
                   f'stroke-width="2"/>' for x in (324, 330))  # fmt: skip
        text(366, mid + 6, f"Cut scale: {', '.join(cuts)}", 17, 400, muted, "start")
    if facts:
        weights = [len(value) + 5 for _, value in facts]
        room = 1128 - 12 * (len(facts) - 1)
        x, y = 36.0, mid + 34
        for (key, value), weight in zip(facts, weights, strict=True):
            w = room * weight / sum(weights)
            out.append(f'<rect x="{x:.1f}" y="{y}" width="{w:.1f}" height="62" rx="12" '
                       f'fill="#ffffff" stroke="#dcdbd6" filter="url(#soft)"/>')  # fmt: skip
            text(f"{x + 16:.1f}", y + 25, key, 14, 400, muted, "start")
            text(f"{x + 16:.1f}", y + 47, value, 16, 700, ink, "start")
            x += w + 12
    body = "".join(out)
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="1256" height="{height + 56}" \
viewBox="-20 -10 1256 {height + 56}" role="img" aria-label="Speed and AP: {title}">
<defs>
<filter id="lift" x="-4%" y="-6%" width="112%" height="120%">\
<feDropShadow dx="7" dy="11" stdDeviation="9" flood-color="#14224a" flood-opacity="0.32"/>\
</filter>
<filter id="soft" x="-8%" y="-15%" width="120%" height="160%">\
<feDropShadow dx="3" dy="5" stdDeviation="4" flood-color="#14224a" flood-opacity="0.30"/>\
</filter>
</defs>
<rect x="0.5" y="0.5" width="1199" height="{height - 1}" rx="18" fill="{CHART_BG}" \
stroke="#dcdbd6" filter="url(#lift)"/>
<g font-family="system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif">
<rect x="36" y="32" width="74" height="32" rx="9" fill="{CHART_BLUE}"/>
<text x="73" y="54" font-size="17" font-weight="800" fill="#ffffff" text-anchor="middle">EASI</text>
<text x="128" y="58" font-size="28" font-weight="800" fill="{ink}">Speed and accuracy</text>
<text x="36" y="94" font-size="18" fill="{muted}">\
A shorter time bar and a longer AP bar are better.</text>
{body}
</g>
</svg>
"""


# Scatter plots: (setting, accuracy method suffix, pass-size speed run?, multi-label, pass size)
SCATTER_MODES = (
    ("+ multi-label", "+ml", False, True, None),
    ("+ full-frame 1280", "+full1280", True, False, 1280),
    ("+ full-frame 1280 + multi-label", "+full1280+ml", True, True, 1280),
)


def _runs(dirs: list[Path], pattern: str, kind: str):
    for path in (f for d in dirs for f in sorted(d.glob(pattern))):
        data = json.loads(_old_names(path.read_text(encoding="utf-8")))
        if isinstance(data, dict) and data.get("benchmark") == kind:
            yield data


def mode_ap(dirs: list[Path], model: str, dataset: str, half: bool, tile: int) -> dict[str, float]:
    """{accuracy method suffix: val AP} of EASI's opt-in modes, from every run under ``dirs``."""
    out = {}
    for data in _runs(dirs, "**/accuracy-*.json", "accuracy"):
        c = data["config"]
        if (data["model"]["name"] == model and c["slice"] == tile and c["split"] == "val"
                and c["dataset"] == dataset and bool(c.get("half")) == half):  # fmt: skip
            for row in data["results"]:
                if row["method"].startswith("easi:seam_wbf+"):
                    out[row["method"].removeprefix("easi:seam_wbf")] = row["AP"]
    return out


def mode_ms(dirs: list[Path], sized: bool, multi_label: bool, size: int | None, tile: int):
    """Mean of the median frame times (FP16, batch 16, frame from CPU memory, COCO yolo11s) of a
    mode, from the pass-size or multi-label speed runs. None when it was not timed."""
    folder = (
        ("passsize/speed" + ("" if tile == 640 else str(tile))) if sized else "multilabel/speed"
    )
    ms: list[float] = []
    for data in _runs(dirs, f"{folder}/**/*.json", "speed"):
        c = data["config"]
        if not (c.get("half") and c.get("batch") == 16 and c.get("slice") == tile
                and bool(c.get("easi_multi_label")) == multi_label
                and c.get("easi_full_size") == size and not c.get("easi_zoom_size")
                and not c.get("full_frame") and not c.get("flip_tta")):  # fmt: skip
            continue
        ms += [
            row["median_ms"] for res in data["results"]
            if res["model"] == SHOWCASE_MODEL and res["resolution"] == CHART_RES["key"]
            for row in res["rows"] if row["method"] == "easi[host]"]  # fmt: skip
    return sum(ms) / len(ms) if ms else None


def scatter_modes(dirs: list[Path], chart: tuple, shown_settings: set[str], default_ms: float):
    """[(library, setting + " †", ms, AP)] added to a chart's own points.
    A mode is added only when its run's own default is within 5% of ``default_ms``, the
    chart's: otherwise a dot could look faster than the default only because its run was."""
    _, _, model, dataset, half, tile = chart
    aps = mode_ap(dirs, model, dataset, half, tile)
    extra = []
    for setting, suffix, sized, multi_label, size in SCATTER_MODES:
        if not half or suffix not in aps or setting in shown_settings:
            continue
        ms = mode_ms(dirs, sized, multi_label, size, tile)
        own = mode_ms(dirs, sized, False, None, tile)
        if ms is not None and own is not None and abs(own / default_ms - 1) <= 0.05:
            extra.append(("EASI", f"{setting} †", ms, aps[suffix]))
    return extra


def _scatter_svg(title: str, points, facts=()) -> str:
    """AP (up) against frame time (right), one dot per row of the chart's table. EASI is blue;
    defaults are filled, opt-in modes are rings. Only settings with a measured time are drawn."""
    ink, muted, blue = CHART_INK, CHART_MUTED, CHART_BLUE
    x0, x1, y0, y1 = 100, 1160, 150, 830
    top_ms = max(p[2] for p in points) * 1.12
    step_ms = next(s for s in (5, 10, 25, 50, 100, 200) if top_ms / s <= 8)
    max_ms = step_ms * math.ceil(top_ms / step_ms)
    aps = [p[3] for p in points]
    low, high = min(aps), max(aps)
    step_ap = next(s for s in (0.005, 0.01, 0.02, 0.05, 0.1) if (high - low) / s <= 7)
    base = step_ap * math.floor((low - 0.3 * step_ap) / step_ap)
    ceil = step_ap * math.ceil((high + 0.8 * step_ap) / step_ap)
    out: list[str] = []

    def px(ms):
        return x0 + (x1 - x0) * ms / max_ms

    def py(ap):
        return y1 - (y1 - y0) * (ap - base) / (ceil - base)

    def text(x, y, value, size, weight, fill, anchor="start"):
        out.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" '
                   f'fill="{fill}" text-anchor="{anchor}">{value}</text>')  # fmt: skip

    text(36, 126, "AP &#8593; higher is better", 16, 600, muted)
    for i in range(round((ceil - base) / step_ap) + 1):
        ap = base + i * step_ap
        out.append(f'<path d="M{x0} {py(ap):.1f}H{x1}" stroke="#e4e3df"/>')
        text(x0 - 12, py(ap) + 6, f"{ap:.3f}" if step_ap < 0.01 else f"{ap:.2f}", 15, 400,
             muted, "end")  # fmt: skip
    for ms in range(0, max_ms + 1, step_ms):
        out.append(f'<path d="M{px(ms):.1f} {y0}V{y1}" stroke="#e4e3df"/>')
        text(px(ms), y1 + 26, str(ms), 15, 400, muted, "middle")
    axis = f"ms per {CHART_RES['label']} frame &#8592; lower is faster"
    text((x0 + x1) / 2, y1 + 54, axis, 16, 600, muted, "middle")

    # boxes already taken (left, top, right, bottom): labels go where they overlap least
    taken = []
    dots = []
    for lib, setting, ms, ap in points:
        ours, default = lib == "EASI", setting == "default"
        radius = (14 if ours else 11) if default else 8
        dots.append((lib, setting, ms, ap, px(ms), py(ap), radius, ours, default))
        taken.append((px(ms) - radius, py(ap) - radius, px(ms) + radius, py(ap) + radius))

    def overlap(box):
        area = sum(
            max(0, min(box[2], b[2]) - max(box[0], b[0]))
            * max(0, min(box[3], b[3]) - max(box[1], b[1]))
            for b in taken
        )
        outside = box[0] < x0 or box[2] > x1 + 30 or box[1] < y0 - 20 or box[3] > y1
        return area + (1e9 if outside else 0)

    for *_, x, y, radius, ours, default in dots:
        fill = (blue if ours else CHART_GREY) if default else "#ffffff"
        stroke = "#ffffff" if default else (blue if ours else CHART_GREY)
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{radius}" fill="{fill}" '
                   f'stroke="{stroke}" stroke-width="3"/>')  # fmt: skip
    # the defaults are labelled first, so they get the places next to their dots
    for lib, setting, ms, ap, x, y, radius, ours, default in sorted(dots, key=lambda d: not d[8]):
        name = lib if default else setting if ours else f"{lib} {setting}"
        value = f"{ms:.1f} ms · {ap:.4f}"
        size = 18 if default else 14
        width = max(len(name) * size * 0.58, len(value) * 7.0)
        places = []  # (left edge, top edge), nearest first
        for gap in (6, 22, 44, 70):
            d = radius + gap
            places += [
                (x + d, y - 18), (x - d - width, y - 18), (x - width / 2, y - d - 36),
                (x - width / 2, y + d), (x + d - 6, y - d - 30), (x + d - 6, y + d - 6),
                (x - d + 6 - width, y - d - 30), (x - d + 6 - width, y + d - 6),
            ]  # fmt: skip
        boxes = [(left, top, left + width, top + 36) for left, top in places]
        box = min(boxes, key=overlap)
        taken.append(box)
        side = "end" if box[2] <= x else "start" if box[0] >= x else "middle"
        tx = {"end": box[2], "start": box[0], "middle": (box[0] + box[2]) / 2}[side]
        text(tx, box[1] + 16, name, size, 800 if default else 600, blue if ours else ink, side)
        text(tx, box[1] + 33, value, 13, 400, muted, side)

    mid = y1 + 90
    lx = 36
    for default, color, label in (
        (True, blue, "EASI default"),
        (True, CHART_GREY, "Others, default"),
        (False, blue, "EASI opt-in mode"),
        (False, CHART_GREY, "Others, opt-in mode"),
    ):
        if not any((p[1] == "default") == default and (p[0] == "EASI") == (color == blue)
                   for p in points):  # fmt: skip
            continue
        out.append(f'<circle cx="{lx + 9}" cy="{mid}" r="8" stroke="{color}" stroke-width="3" '
                   f'fill="{color if default else "#ffffff"}"/>')  # fmt: skip
        text(lx + 26, mid + 6, label, 16, 600, ink)
        lx += 220
    text(1164, mid + 6, "AP axis does not start at zero", 16, 400, muted, "end")
    if any("*" in p[1] or "†" in p[1] for p in points):
        text(36, mid + 34, "* †: timed in a separate run; see the notes under the table.", 15, 400,
             muted)  # fmt: skip
    height = mid + 52
    if facts:
        weights = [len(value) + 5 for _, value in facts]
        room = 1128 - 12 * (len(facts) - 1)
        x = 36.0
        for (key, value), weight in zip(facts, weights, strict=True):
            w = room * weight / sum(weights)
            out.append(f'<rect x="{x:.1f}" y="{height}" width="{w:.1f}" height="62" rx="12" '
                       f'fill="#ffffff" stroke="#dcdbd6" filter="url(#soft)"/>')  # fmt: skip
            text(x + 16, height + 25, key, 14, 400, muted)
            text(x + 16, height + 47, value, 16, 700, ink)
            x += w + 12
        height += 86
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="1256" height="{height + 56}" \
viewBox="-20 -10 1256 {height + 56}" role="img" aria-label="Speed against AP: {title}">
<defs>
<filter id="lift" x="-4%" y="-6%" width="112%" height="120%">\
<feDropShadow dx="7" dy="11" stdDeviation="9" flood-color="#14224a" flood-opacity="0.32"/>\
</filter>
<filter id="soft" x="-8%" y="-15%" width="120%" height="160%">\
<feDropShadow dx="3" dy="5" stdDeviation="4" flood-color="#14224a" flood-opacity="0.30"/>\
</filter>
</defs>
<rect x="0.5" y="0.5" width="1199" height="{height - 1}" rx="18" fill="{CHART_BG}" \
stroke="#dcdbd6" filter="url(#lift)"/>
<g font-family="system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif">
<rect x="36" y="32" width="74" height="32" rx="9" fill="{blue}"/>
<text x="73" y="54" font-size="17" font-weight="800" fill="#ffffff" text-anchor="middle">EASI</text>
<text x="128" y="58" font-size="28" font-weight="800" fill="{ink}">Speed against accuracy</text>
<text x="36" y="94" font-size="18" fill="{muted}">Up and to the left is better.</text>
{"".join(out)}
</g>
</svg>
"""


def speed_vs_ap_section(
    found: dict[str, list[tuple[Path, Any]]],
    page: Path,
    dirs: Sequence[Path] = (),
    heading: str = "## Speed vs accuracy",
    file_tag: str = "",
) -> list[str]:
    """Charts written next to ``page`` (``<stem>-speed-vs-ap-<suffix>.svg``) plus their points
    as tables. In the chart, zoom 1280 (where the zoom runs timed the same weights), else the
    1280 px full-frame pass, takes flip TTA's place; the table keeps both. Never fails the page."""
    charts = [(c, chart_points(found, *c[2:])) for c in CHARTS]
    # a comparison needs another library too
    charts = [(c, pts) for c, pts in charts if any(p[0] != "EASI" for p in pts)]
    if not charts:
        return []
    out = [
        heading,
        "",
        f"{CHART_RES['label']} frame from CPU memory, batch 16 (ms, lower is faster) against "
        "COCO AP on VisDrone val (higher is better); the settings of the table above. Each "
        "chart names its precision and tile size. Settings not measured at both are left out. "
        "With `--base`, EASI's AP comes from the new run and the other libraries' from the "
        "base run (their code is the same in both); the accuracy tables label each row's "
        "commit. Speed is always the new run's.",
        "",
    ]
    for chart, points in charts:
        suffix, title, model = chart[:3]
        out += [f"### {title}", ""]
        if model != SHOWCASE_MODEL:
            out += [
                f"Accuracy from {model}; speed measured with the COCO yolo11s weights "
                "(same architecture).",
                "",
            ]
        path = page.parent / f"{page.stem}-speed-vs-ap-{suffix}{file_tag}.svg"
        path.parent.mkdir(parents=True, exist_ok=True)
        note, shown = "", points
        zoom = zoom_point(list(dirs), *chart[2:])
        full = None if zoom else pass_point(list(dirs), *chart[2:])
        if zoom or full:  # one opt-in mode takes flip TTA's place in the chart
            ms, off_ms, ap = (zoom or full)[:3]
            if zoom:
                cost = f"about {zoom[3]:.1f}x per val image" if zoom[3] else "more on dense frames"
                note = (
                    f"* Separate run: fine-tuned weights, {CHART_RES['label']} frame built from "
                    f"VisDrone val, default {off_ms:.1f} ms. Zoom time depends on the image: "
                    f"{cost}."
                )
            else:
                note = (
                    f"* From the pass-size runs: same GPU and frame, EASI's default took "
                    f"{off_ms:.1f} ms there. The pass costs relatively more on small images."
                )
            row = ("EASI", "+ zoom 1280 *" if zoom else "+ full-frame 1280 *", ms, ap)
            shown = [p for p in points if p[:2] != ("EASI", "+ flip TTA")]
            shown.append((row[0], row[1].removesuffix(" *"), *row[2:]))  # the note is in the page
            points = [*points, row]
        head = (
            title.replace("(COCO weights)", "(COCO weights; zoom: fine-tuned)") if zoom else title
        )
        facts = [
            (
                key,
                value.replace("{zoom}", " (zoom: fine-tuned)" if zoom else "").replace(
                    "{res}", CHART_RES["label"]
                ),
            )
            for key, value in CHART_FACTS[suffix]
        ]
        path.write_text(_chart_svg(head, shown, facts), encoding="utf-8", newline="\n")
        out += [f"![Speed vs AP, {title}]({path.name})", ""]
        default_ms = next(p[2] for p in points if p[:2] == ("EASI", "default"))
        shown_settings = {p[1].removesuffix(" *") for p in points}
        extra = scatter_modes(list(dirs), chart, shown_settings, default_ms)
        points = [*points, *extra]
        scatter = path.with_name(path.name.replace("-speed-vs-ap-", "-scatter-"))
        scatter.write_text(_scatter_svg(head, points, facts), encoding="utf-8", newline="\n")
        out += [f"![Speed against AP as a scatter plot, {title}]({scatter.name})", ""]
        out += [f"| library | setting | {CHART_RES['label']} ms | AP |", "|---|---|---:|---:|"]
        out += [f"| {lib} | {s} | {fmt(ms)} | {fmt(ap, 4)} |" for lib, s, ms, ap in points]
        notes = [note] if note else []
        if extra:
            notes.append(
                "† Timed in their own runs (multi-label or 1280 px pass), with the COCO yolo11s "
                "weights on the same GPU and frame, and listed only where that run's default "
                "was within 5% of this one; AP from the accuracy runs. Not in the bar chart."
            )
        for text_line in notes:
            out += ["", text_line]
        out.append("")
    return out


SIZE_FIGURES = (  # (file in docs/assets, what it shows), linked from the README
    ("speed-fps.svg", "Frames per second at 1080p, 4K and 8K"),
    ("speed-1080p.svg", "Time per 1080p frame"),
    ("speed-8k.svg", "Time per 8K frame"),
)


def other_sizes_sections(
    found: dict[str, list[tuple[Path, Any]]], page: Path, dirs: Sequence[Path]
) -> list[str]:
    """The speed figures for the other frame sizes (when their files exist next to the page's
    repository) and the speed-vs-AP charts timed on 1080p frames."""
    root = Path(__file__).resolve().parent.parent
    assets = root / "docs" / "assets"
    # only a page inside the repository can link to its figures (a page in a temp folder, on
    # Windows possibly on another drive, has no relative path to them)
    inside = page.resolve().parent.is_relative_to(root)
    figures = [(f, text) for f, text in SIZE_FIGURES if inside and (assets / f).exists()]
    out = []
    if figures:
        rel = Path(os.path.relpath(assets, page.resolve().parent)).as_posix()
        out += ["## Speed at other frame sizes", ""]
        for name, text in figures:
            out += [f"![{text}, yolo11n FP16, RTX 3090]({rel}/{name})", ""]
    CHART_RES.update(key="1080p", label="1080p")
    return [
        *out,
        *speed_vs_ap_section(
            found, page, dirs, heading="## Speed vs accuracy at 1080p", file_tag="-1080p"
        ),
    ]


def bootstrap_section(kind: str, data: dict[str, Any]) -> list[str]:
    metric = "seam AP (objects cut by a tile edge)" if "seam" in kind else "AP"
    out = [
        f"### {kind}: default fusion minus NMS, {metric}, x100",
        "",
        "| model | observed | 95% CI | P(default > NMS) |",
        "|---|---:|---:|---:|",
    ]
    for label, r in data.items():
        lo, hi = r["ci95"]
        out.append(
            f"| {label} | {r['observed']:+.2f} | [{lo:+.2f}, {hi:+.2f}] | {r['p_b_better']:.3f} |"
        )
    return [*out, ""]


# Rows of the matched-recall tables, in this order (method names as accuracy.py writes them).
POINT_ROWS = (
    "easi:seam_wbf",
    "easi:seam_wbf+zoom1280",
    "easi:seam_wbf+zoom1280+ml",
    "easi:seam_wbf+zoom1280+full1280",
    "easi:seam_wbf+zoom1280+full1280+ml",
    "easi:seam_wbf+full1280",
    "easi:seam_wbf+full1280+ml",
    "easi:seam_wbf+ml",
    "easi:seam_wbf+flip",
    "easi:seam_wbf+full",
    "easi:seam_wbf+full+flip",
    "easi:nms",
    "ultralytics-tile",
    "ultralytics-tile:iou0.5",
    "supervision",
    "sahi:nms-iou",
    "sahi",
    "sahi+full",
    "full-image",
)


def _safe(method: str) -> str:  # benchmarks/accuracy.py _safe_name
    return "".join(c if c.isalnum() or c in "-_.+" else "_" for c in method)


def operating_points_section(folder: Path) -> list[str]:
    """Precision at the default's recall, from ``benchmarks/operating_points.py`` output.

    ``folder`` is an unpacked Kaggle prpoints package (``bench_runs/kaggle_prpoints``) with the
    scorer's ``points-<split>.json`` next to it; AP comes from the package's accuracy JSONs.
    """
    out = [
        "## Precision at matched recall (yolo11s-visdrone-tiles, 640 px tiles, FP16)",
        "",
        "Precision and recall at one fixed confidence (0.3, the tables above) favour settings that "
        "output fewer low-score boxes. The opt-in modes add boxes at low scores, so at 0.3 they "
        'show higher recall and lower precision than the default, which reads as "less precise". '
        "Compared at the same recall, they are more precise. Below, each setting is cut at the "
        "threshold where it finds as many correct boxes as the default does at 0.3, and the "
        "chart counts the wrong boxes it makes on the way.",
        "",
        "![Wrong boxes per 100 correct ones at the default's recall, VisDrone test-dev and val, "
        "yolo11s-visdrone-tiles FP16: zoom 1280 makes 13% fewer on test-dev and 17% fewer on "
        "val](../assets/wrong-boxes.svg)",
        "",
        "The full precision-recall curves on test-dev: each curve sweeps the confidence "
        "threshold, the dots are confidence 0.3 and the dashed line is the default's recall.",
        "",
        "![Precision-recall curves, VisDrone test-dev, yolo11s-visdrone-tiles FP16: the zoom "
        "curves lie above the default and the other libraries](../assets/pr-curves.svg)",
        "",
        "- *P at default's R*: the highest precision a setting reaches at any threshold that keeps "
        "at least the recall of `easi:seam_wbf` at 0.3; *R at default's P*: the highest recall "
        "that keeps at least its precision. The threshold that gives it is in brackets.",
        "- *Best F1*: over all thresholds. *Max R*: recall with every box kept (conf 0.05).",
        "- Matching as in the accuracy tables (COCOeval, IoU 0.5, ignore regions count neither "
        "way). Script: `benchmarks/operating_points.py` on detections saved by "
        "`benchmarks/accuracy.py --save-detections`, Kaggle T4, release commit plus that option "
        "only (results report `1bb7840-dirty`).",
        "- –: the setting never reaches the default's recall.",
        "",
    ]
    for split in ("test-dev", "val"):
        path = folder / f"points-{split}.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        ref, rows = data["reference"], data["rows"]
        ap = {}
        for f in sorted((folder / "prpoints" / "runs").glob(f"{split}-*/accuracy-*.json")):
            run = json.loads(f.read_text(encoding="utf-8"))
            images = run["images"]
            ap.update({r["method"]: r["AP"] for r in run["results"]})

        def cell(value: float, conf: float) -> str:
            return "–" if math.isnan(value) else f"{value:.3f} ({conf:.2f})"

        out += [
            f"### VisDrone2019 {split}, {images} images",
            "",
            f"Reference: `{ref['method']}` at conf {ref['conf']}: recall {ref['recall']:.3f}, "
            f"precision {ref['precision']:.3f}.",
            "",
            "| method | AP | P@0.3 | R@0.3 | P at default's R | R at default's P | best F1 (conf) "
            "| max R |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for method in POINT_ROWS:
            r = rows.get(_safe(method))
            if r is None:
                continue
            out.append(
                f"| {method} | {ap[method]:.4f} | {r['P@0.3']:.3f} | {r['R@0.3']:.3f} | "
                f"{cell(r['P_at_ref_R'], r['P_at_ref_R_conf'])} | "
                f"{cell(r['R_at_ref_P'], r['R_at_ref_P_conf'])} | "
                f"{r['best_F1']:.3f} ({r['best_F1_conf']:.2f}) | {r['max_recall']:.3f} |"
            )
        out.append("")
    return out


OVERLAP_TUNED = ("visdrone10", "yolo11s-visdrone-tiles.pt")
OVERLAP_COLUMNS = (
    ("nms", "tiled NMS"),
    ("ultralytics-merge@0.5", "Ultralytics merge_tiles@0.5"),
    ("gate-nojoin", "EASI without the seam join"),
    ("v0.1.1-default", "**EASI**"),
)


def _signed(observed: float, ci: list[float]) -> str:
    return f"{observed:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]"


def overlap_section(folder: Path) -> list[str]:
    """Tile overlap against accuracy, from the ``benchmarks/overlap_study.py`` JSON files.

    ``folder`` holds one JSON per cached detections file (``docs/benchmarks/overlap-study``).
    Every number is read from those files; nothing here is typed by hand.
    """
    runs = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(folder.glob("*.json"))]
    if not runs:
        return []
    resamples = sorted({r["resamples"] for r in runs})
    out = [
        "## Tile overlap and the seam join",
        "",
        "The default tile overlap is 20%, and 10% needs 12.5% fewer tiles at 4K. This study asks "
        "whether EASI's seam join, the step that fuses an object cut by a tile edge into one box, "
        "keeps accuracy when the overlap is cut, and whether it adds wrong boxes. The same saved "
        "detections are merged four ways at overlaps of 20%, 10%, 5% and 0%, so only the merge "
        "differs: tiled NMS, Ultralytics `merge_tiles` (IoU 0.5), EASI with the seam join switched "
        "off (the covered-box gate stays) and EASI.",
        "",
        "![AP against tile overlap, fine-tuned yolo11s on VisDrone val and test-dev: EASI loses "
        "the least as the overlap shrinks](../assets/overlap-ap.svg)",
        "",
    ]
    tuned = {}
    for r in runs:
        if (r["dataset"], r["model"]) == OVERLAP_TUNED:
            tuned[(r["split"], r["overlap"])] = r
    for split in ("val", "test-dev"):
        have = sorted((o for (sp, o) in tuned if sp == split), reverse=True)
        if not have:
            continue
        images = tuned[(split, have[0])]["images"]
        out += [
            f"### Fine-tuned yolo11s, VisDrone {split}, {images} images (AP x100)",
            "",
            "| overlap | "
            + " | ".join(label for _, label in OVERLAP_COLUMNS)
            + " | EASI minus no join [95% CI] |",
            "|---|" + "---:|" * (len(OVERLAP_COLUMNS) + 1),
        ]
        for o in have:
            r = tuned[(split, o)]
            cells = [f"{r['metrics'][v]['AP'] * 100:.2f}" for v, _ in OVERLAP_COLUMNS]
            gain = r["bootstrap"]["v0.1.1-default - gate-nojoin | AP"]
            out.append(
                f"| {o * 100:g}% | "
                + " | ".join(cells[:-1])
                + f" | **{cells[-1]}** | "
                + _signed(gain["observed"], gain["ci95"])
                + " |"
            )
        out.append("")
    out += [
        "### EASI minus the same merge without the seam join, every model",
        "",
        "AP x100 with the 95% interval of a paired bootstrap over images (the same resample for "
        "both merges). A positive interval that excludes 0 means the join helps. Blank cells were "
        "not run.",
        "",
        "| model, data | 20% | 10% | 5% | 0% |",
        "|---|---:|---:|---:|---:|",
    ]
    by_cache: dict[tuple, dict[float, dict]] = {}
    for r in runs:
        by_cache.setdefault((r["dataset"], r["model"], r["split"], r["images"]), {})[
            r["overlap"]
        ] = r
    gain_key = "v0.1.1-default - gate-nojoin | AP"
    for (dataset, model, split, images), by_o in sorted(by_cache.items()):
        if not any(gain_key in r["bootstrap"] for r in by_o.values()):
            continue
        cells = []
        for o in (0.2, 0.1, 0.05, 0.0):
            g = by_o.get(o, {}).get("bootstrap", {}).get(gain_key)
            cells.append("" if g is None else _signed(g["observed"], g["ci95"]))
        out.append(f"| {model} ({dataset} {split}, {images} images) | " + " | ".join(cells) + " |")
    out += [
        "",
        "### EASI against tiled NMS and Ultralytics merge_tiles, every model and overlap",
        "",
        "AP x100, EASI minus the other merge, with the 95% paired-bootstrap interval. DOTA "
        "(4 of 15 classes) has no join-off run, so it appears here only.",
        "",
        "| model, data | overlap | vs tiled NMS | vs Ultralytics merge_tiles@0.5 |",
        "|---|---:|---:|---:|",
    ]
    for (dataset, model, split, images), by_o in sorted(by_cache.items()):
        for o in (0.2, 0.1, 0.05, 0.0):
            r = by_o.get(o)
            if r is None:
                continue
            b = r["bootstrap"]
            nms = b.get("v0.1.1-default - nms | AP")
            ult = b.get("v0.1.1-default - ultralytics-merge@0.5 | AP")
            out.append(
                f"| {model} ({dataset} {split}, {images} images) | {o * 100:g}% | "
                + ("" if nms is None else _signed(nms["observed"], nms["ci95"]))
                + " | "
                + ("" if ult is None else _signed(ult["observed"], ult["ci95"]))
                + " |"
            )
    only_a = hit_a = only_b = hit_b = rows = 0
    for r in runs:
        a = r["audit"].get("gate-nojoin")
        if a:
            only_a, hit_a, only_b, hit_b, rows = (
                only_a + a["only_a"], hit_a + a["only_a_hit"],
                only_b + a["only_b"], hit_b + a["only_b_hit"], rows + 1,
            )  # fmt: skip
    if rows:
        out += [
            "",
            "### Does the join add wrong boxes?",
            "",
            f"Boxes at confidence 0.3 that only one of the two merges outputs (IoU above 0.9 with "
            f"no box of the same class in the other), over {rows} model and overlap pairs: EASI "
            f"outputs {only_a:,} that the no-join merge lacks, {100 * hit_a / only_a:.1f}% of them "
            f"matching a ground-truth object (IoU 0.5, same class); the no-join merge outputs "
            f"{only_b:,} that EASI lacks, {100 * hit_b / only_b:.1f}% matching. The join replaces "
            "pieces and duplicates, which are mostly wrong, with whole boxes, which are mostly "
            "right.",
        ]
    out += [
        "",
        "- Detections: one cached detector pass per model, tile size 640 px, overlaps 0.2 / 0.1 / "
        "0.05 / 0 (test-dev: 0.2 / 0.1 / 0 only). The 0% and 5% rows exist for the models listed "
        "in the tables; empty cells were not run.",
        "- AP is COCOeval AP over IoU 0.5 to 0.95. *Seam AP* (in the JSON files) scores only "
        "objects that touch a tile edge.",
        "- Paired bootstrap over images: "
        + ", ".join(
            f"{sum(r['resamples'] == n for r in runs)} caches with {n} resamples" for n in resamples
        )
        + " (the slow detectors and DOTA ran with fewer; their intervals are rougher).",
        "- Models other than the fine-tuned yolo11s are COCO-trained and applied to VisDrone, so "
        "their absolute AP is low; the paired differences are the result.",
        "- Scripts: `benchmarks/overlap_study.py` (analysis), `benchmarks/overlap_merges.py` (the "
        "merge variants); `benchmarks/fusion_ablation.py` builds the detection caches.",
        "",
    ]
    return out


def nms_memory_section(data: dict[str, Any]) -> list[str]:
    out = [
        "## Merge-step memory vs raw boxes per frame",
        "",
        "| method | boxes | seconds | peak GB |",
        "|---|---:|---:|---:|",
    ]
    for method, rows in data["results"].items():
        for r in rows:
            if "skipped" in r or "error" in r:
                out.append(
                    f"| {method} | {r['boxes']} | {r.get('error', '—')} | {r.get('skipped', '')} |"
                )
            else:
                out.append(f"| {method} | {r['boxes']} | {r['seconds']:.2f} | {r['peak_gb']:.2f} |")
    return [*out, ""]


# the default settings a headline speed run must have, exactly
DEFAULT_SPEED = {
    "batch": 16,
    "slice": 640,
    "overlap": 0.2,
    "full_frame": False,
    "flip_tta": False,
    "channels_last": "default",
    "cudnn_benchmark": False,
    "easi_compile": "auto",
    "easi_batch": None,  # the speed-batch-* steps set it; they are not headline runs
    "easi_full_size": None,  # pass-size sweep (EASI(full_frame_size=N))
    "gpu_mem_fraction": None,
    "tag": None,  # A/B, batch and pass-size steps are tagged; headline steps are not
}


def _speed_row(items, model: str, half: bool | None) -> dict[str, float] | None:
    """The one run with the default settings that measured ``model`` at the headline
    resolution; ``half=None`` for TensorRT engines (FP16 is inside the engine). More than one
    match is an error: the headline is never picked by file order."""
    hits = []
    for path, data in items:
        c = data["config"]
        if any(_speed_setting(c, k) != v for k, v in DEFAULT_SPEED.items()):
            continue
        if half is not None and bool(c.get("half")) != half:
            continue
        for res in data["results"]:
            if res["model"] == model and res["resolution"] == HEADLINE["resolution"]:
                hits.append((path.name, {r["method"]: r["median_ms"] for r in res["rows"]}))
    if len(hits) > 1:
        raise SystemExit(f"{len(hits)} runs match the {model} headline: {[h[0] for h in hits]}")
    return hits[0][1] if hits else None


def bold_ours(table: list[str]) -> list[str]:
    """The README copy of a markdown table with EASI's column (the first one after the row
    labels) in bold; the results page keeps plain numbers."""
    out = []
    for line in table:
        cells = line.strip().strip("|").split("|")
        body = line.startswith("|") and len(cells) > 1 and not set(cells[1].strip()) <= set("-:")
        if body and out and cells[1].strip() and cells[1].strip() != "EASI":
            cells[1] = f" **{cells[1].strip()}** "
            line = "|" + "|".join(cells) + "|"
        out.append(line)
    return out


def headline(found: dict[str, list[tuple[Path, Any]]]) -> list[str]:
    speed = found.get("speed", [])
    rows = []
    for label, model in (
        ("Speed, yolo11n 4K FP16", HEADLINE["speed_model"]),
        ("Speed, TensorRT yolo11n 4K", HEADLINE["trt_model"]),
    ):
        r = _speed_row(speed, model, half=None if model.endswith(".engine") else True) or {}
        # like for like first: every library starts from a NumPy frame in CPU memory
        cells = [fmt(r.get(m)) for m in SPEED_METHODS]
        rows.append(f"| {label}, frame from CPU (ms/frame) | " + " | ".join(cells) + " |")
        on_gpu = fmt(r.get(SPEED_ON_GPU))
        rows.append(f"| {label}, frame already on GPU (ms/frame) | {on_gpu} | | | |")
    name = HEADLINE["acc_model"] + ".pt"  # exact: "...-tiles" must not match "...-tiles320"
    accs = [
        d
        for _, d in found.get("accuracy", [])
        if d["model"]["name"] == name
        and d["config"]["slice"] == HEADLINE["acc_slice"]
        and d["config"]["split"] == HEADLINE["acc_split"]
        and bool(d["config"].get("half")) == HEADLINE["acc_half"]
    ]
    methods = [r["method"] for d in accs for r in d["results"]]
    if len(accs) > 1 and len(methods) != len(set(methods)):  # two runs of the same method
        raise SystemExit(f"{len(accs)} accuracy runs match the headline model {name}")
    rows_by_method = _default_rows(accs)
    cells = []
    for m in ACC_METHODS:
        r = rows_by_method.get(m)
        cells.append(f"{r['AP']:.3f} / {r['AP50']:.3f}" if r else "—")
    rows.append(
        f"| Accuracy, {HEADLINE['acc_model']} at {HEADLINE['acc_slice']} px tiles, "
        f"VisDrone {HEADLINE['acc_split']}, {PRECISION} (AP / AP50) | " + " | ".join(cells) + " |"
    )
    seam = dict(found.get("bootstrap-seam", [(None, {})])[0][1])
    key = next((k for k in seam if k.startswith(f"{name} (") and HEADLINE["acc_split"] in k), None)
    gain = "—"
    if key:
        lo, hi = seam[key]["ci95"]
        gain = f"{seam[key]['observed']:+.2f} [{lo:+.2f}, {hi:+.2f}]"
    rows.append(f"| Seam AP gain over NMS, x100 [95% CI] | {gain} | | | |")
    return ["| | " + " | ".join(HEADER) + " |", "|---" + "|---:" * len(HEADER) + "|", *rows]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dirs", type=Path, nargs="+", help="run folder and its _extras folder")
    parser.add_argument("--page", type=Path, required=True, help="results page to write")
    parser.add_argument("--readme", type=Path, default=None, help="README to update in place")
    parser.add_argument(
        "--resolution",
        default=HEADLINE["resolution"],
        choices=("1080p", "4k", "8k"),
        help="frame size the speed-vs-AP charts are timed on (default 4k)",
    )
    parser.add_argument("--allow-mixed", action="store_true", help="dry runs only")
    parser.add_argument("--base", type=Path, action="append", default=[], metavar="DIR",
                        help="earlier run (folder, repeatable) whose other-library accuracy rows "
                        "stay; the new run redid only EASI's")  # fmt: skip
    parser.add_argument("--operating-points", type=Path, default=None, metavar="DIR",
                        help="unpacked Kaggle prpoints package with points-<split>.json "
                        "(operating_points.py): adds the matched-recall section")  # fmt: skip
    parser.add_argument("--overlap-study", type=Path, default=None, metavar="DIR",
                        help="folder of overlap_study.py JSON files (docs/benchmarks/"
                        "overlap-study): adds the tile-overlap section")  # fmt: skip
    args = parser.parse_args()

    found = load(args.dirs)
    seen = commits(found)
    machine_lines = machines_section(found)
    base_seen: dict[str, list[str]] = {}
    if args.base:
        base = load(args.base)
        base_seen = commits(base)
        found = merge_base(found, base)
    for label, runs in (("", seen), ("base ", base_seen)):
        if (label == "" or args.base) and len(runs) != 1 and not args.allow_mixed:
            for c, names in runs.items():
                print(f"{label}commit {c}: {len(names)} files, e.g. {names[0]}", file=sys.stderr)
            raise SystemExit(f"the {label}run comes from {len(runs)} commits; refusing to publish")
    env = next(
        d["environment"]
        for items in found.values()
        for _, d in items
        if isinstance(d, dict) and "environment" in d
    )

    base_note = ""
    if base_seen:
        base_note = (
            f" (EASI rows and all speed); other libraries' accuracy rows from "
            f"`{', '.join(base_seen)}` in {', '.join(map(str, args.base))}, labelled per row"
        )
    page = [
        "# EASI v0.1 benchmark results",
        "",
        f"Generated by `scripts/make_results.py` from {', '.join(map(str, args.dirs))}.",
        "",
        f"- Commit: `{', '.join(seen)}`" + base_note,
        *machine_lines,
        f"- ultralytics {env.get('ultralytics')}, sahi {env.get('sahi')}, supervision "
        f"{env.get('supervision')}",
        "",
        "## Headline",
        "",
        *headline(found),
        "",
        METHODS.read_text(encoding="utf-8").rstrip(),
        "",
    ]
    page += showcase_section(found)
    CHART_RES.update(
        key=args.resolution, label={"4k": "4K", "8k": "8K"}.get(args.resolution, args.resolution)
    )
    page += speed_vs_ap_section(found, args.page, args.dirs)
    if args.resolution == HEADLINE["resolution"]:
        page += other_sizes_sections(found, args.page, args.dirs)
        CHART_RES.update(key=HEADLINE["resolution"], label="4K")
    page += speed_section(found.get("speed", []))
    page += best_settings_section(found.get("accuracy", []))
    page += accuracy_section(found.get("accuracy", []))
    if args.operating_points:
        page += operating_points_section(args.operating_points)
    if args.overlap_study:
        page += overlap_section(args.overlap_study)
    boots = [k for k in ("bootstrap", "bootstrap-seam", "bootstrap-dota") if k in found]
    if boots:
        page += ["## Paired bootstrap (200 resamples of images)", ""]
        for k in boots:
            page += bootstrap_section(k, found[k][0][1])
    for _, data in found.get("nms_memory", []):
        page += nms_memory_section(data)
    args.page.parent.mkdir(parents=True, exist_ok=True)
    args.page.write_text("\n".join(page), encoding="utf-8")
    print(f"Wrote {args.page}")

    if args.readme:
        text = args.readme.read_text(encoding="utf-8")
        if README_START not in text or README_END not in text:
            raise SystemExit(f"{args.readme} has no {README_START} ... {README_END} block")
        block = "\n".join([README_START, *bold_ours(headline(found)), README_END])
        pattern = re.escape(README_START) + ".*?" + re.escape(README_END)
        args.readme.write_text(re.sub(pattern, lambda _: block, text, flags=re.S), encoding="utf-8")
        print(f"Updated {args.readme}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
