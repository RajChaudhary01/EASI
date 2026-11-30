"""Tests for the OBS merge baseline (benchmarks/obs_baseline.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

BENCHMARKS = Path(__file__).resolve().parent.parent / "benchmarks"
if not BENCHMARKS.is_dir():  # e.g. tests run from the PyPI source archive
    pytest.skip("benchmarks/ is not in this checkout", allow_module_level=True)
sys.path.insert(0, str(BENCHMARKS))
import obs_baseline  # noqa: E402


def _published_obs(windows, bboxes, th):
    """The published algorithm as one [M, U, M] tensor (SegTrackDetect detector/obs.py,
    MIT), transcribed for this test; NaN-safe normalisation as in the port."""
    uw = torch.unique(windows, dim=0)
    mx = torch.min(bboxes[:, None, 2:4], uw[:, 2:4])
    mn = torch.max(bboxes[:, None, :2], uw[:, :2])
    inter = torch.cat((mn, mx), dim=2)
    inter[(inter[:, :, 2] - inter[:, :, 0] < 0) | (inter[:, :, 3] - inter[:, :, 1] < 0)] = 0
    match = (windows[:, None] == uw).all(dim=-1)
    i0, i1 = torch.nonzero(match, as_tuple=True)
    inter[i0, i1, :] = 0
    ious = torch.stack([obs_baseline._box_iou(inter[:, i, :], bboxes[:, :4])
                        for i in range(inter.shape[1])], dim=1)  # fmt: skip
    ious.diagonal(dim1=0, dim2=2).zero_()
    to_del = torch.nonzero(ious > th)
    vals = ious[ious > th]
    keep = torch.ones(len(bboxes), dtype=torch.bool)
    if not vals.numel():
        return keep
    d = bboxes[to_del[:, 2]]
    mean = torch.stack([obs_baseline._normalize(vals), 1 - obs_baseline._normalize(d[:, 4]),
                        1 - obs_baseline._normalize((d[:, 2] - d[:, 0]) * (d[:, 3] - d[:, 1]))]
                       ).mean(0)  # fmt: skip
    deleted = set()
    for row in to_del[mean.sort(descending=True)[1]].tolist():
        if row[2] in deleted or row[0] in deleted:
            continue
        deleted.add(row[2])
        keep[row[2]] = False
    return keep


def _random_case(g):
    grid = torch.tensor([[0, 0, 640, 640], [512, 0, 1152, 640], [0, 512, 640, 1152],
                         [512, 512, 1152, 1152]], dtype=torch.float32)  # fmt: skip
    m = int(torch.randint(2, 50, (1,), generator=g))
    win = grid[torch.randint(0, 4, (m,), generator=g)]
    xy = win[:, :2] + torch.rand(m, 2, generator=g) * 600
    box = torch.cat((xy, torch.min(xy + 5 + torch.rand(m, 2, generator=g) * 150, win[:, 2:])), 1)
    # a copy of some boxes as seen (clipped) by another window: the cross-window duplicates
    k = m // 3
    other = grid[torch.randint(0, 4, (k,), generator=g)]
    lo, hi = torch.max(box[:k, :2], other[:, :2]), torch.min(box[:k, 2:], other[:, 2:])
    copy = torch.cat((lo, hi), 1)
    ok = (copy[:, 2] > copy[:, 0] + 1) & (copy[:, 3] > copy[:, 1] + 1)
    boxes = torch.cat((box, copy[ok]))
    windows = torch.cat((win, other[ok]))
    conf = torch.rand(len(boxes), 1, generator=g)
    return windows, torch.cat((boxes, conf), 1)


@pytest.mark.parametrize("th", [0.6, 0.7])
def test_port_matches_the_published_algorithm(th):
    g = torch.Generator().manual_seed(0)
    removed = 0
    for _ in range(200):
        windows, bboxes = _random_case(g)
        ref = _published_obs(windows, bboxes, th)
        keep = obs_baseline.overlapping_box_suppression(windows, bboxes, th)
        assert torch.equal(keep, ref)
        removed += int((~keep).sum())
    assert removed > 50  # the cases exercise deletions, not only empty results


def test_cross_window_duplicate_is_removed_same_window_kept():
    # box 0 is window A's piece of an object A cuts at x=100; box 1 is window B's whole
    # view. Each matches the other clipped to its window; OBS ranks deleting the smaller,
    # higher-scoring piece first (IoU 1.0 vs 0.64), so the cut piece goes
    windows = torch.tensor([[0, 0, 100, 100], [80, 0, 180, 100]], dtype=torch.float32)
    boxes = torch.tensor([[82, 10, 100, 40, 0.9], [82, 10, 110, 40, 0.5]])
    assert obs_baseline.overlapping_box_suppression(windows, boxes, 0.5).tolist() == [False, True]
    # the same two boxes from one window are never compared
    same = torch.tensor([[0, 0, 200, 100], [0, 0, 200, 100]], dtype=torch.float32)
    assert obs_baseline.overlapping_box_suppression(same, boxes, 0.5).all()


def test_class_aware_only_compares_the_same_class():
    windows = torch.tensor([[0, 0, 100, 100], [80, 0, 180, 100]], dtype=torch.float32)
    boxes = torch.tensor([[70, 10, 99, 40, 0.9], [80, 10, 99, 40, 0.5]])
    assert obs_baseline.overlapping_box_suppression(windows, boxes, 0.6).tolist() == [True, False]
    labels = torch.tensor([0, 1])
    assert obs_baseline.overlapping_box_suppression(windows, boxes, 0.6, labels).all()


@pytest.mark.parametrize("class_aware", [False, True])
def test_chunked_iou_gives_the_same_result(monkeypatch, class_aware):
    # row blocks of 1-3 boxes (memory bound for images with tens of thousands of boxes)
    g = torch.Generator().manual_seed(1)
    for _ in range(50):
        windows, bboxes = _random_case(g)
        labels = torch.randint(0, 2, (len(bboxes),), generator=g) if class_aware else None
        ref = obs_baseline.overlapping_box_suppression(windows, bboxes, 0.6, labels)
        for elements in (len(bboxes), 2 * len(bboxes) + 1, 3 * len(bboxes)):
            monkeypatch.setattr(obs_baseline, "CHUNK_ELEMENTS", elements)
            got = obs_baseline.overlapping_box_suppression(windows, bboxes, 0.6, labels)
            assert torch.equal(got, ref)
