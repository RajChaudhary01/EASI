from __future__ import annotations

import pytest
import torch

from easi import SliceWindow, calculate_slice_grid, windows_to_tensor

SIZES = [(1, 1), (100, 80), (511, 513), (512, 512), (1000, 400), (1920, 1080), (3840, 2160)]


@pytest.mark.parametrize("width,height", SIZES)
@pytest.mark.parametrize("overlap", [0.0, 0.2, 0.5])
def test_grid_covers_canvas_and_stays_inside(width, height, overlap):
    windows = calculate_slice_grid(width, height, 512, 512, overlap, overlap)
    covered = torch.zeros(height, width, dtype=torch.bool)
    for w in windows:
        assert 0 <= w.x1 < w.x2 <= width
        assert 0 <= w.y1 < w.y2 <= height
        assert w.width <= 512 and w.height <= 512
        covered[w.y1 : w.y2, w.x1 : w.x2] = True
    assert covered.all()


def test_grid_windows_are_full_size_when_canvas_is_larger():
    for w in calculate_slice_grid(1920, 1080, 512, 512, 0.2, 0.2):
        assert (w.width, w.height) == (512, 512)


def test_grid_has_no_duplicates_and_is_row_major():
    windows = calculate_slice_grid(1024, 1024, 512, 512, 0.0, 0.0)
    assert windows == [
        SliceWindow(0, 0, 512, 512),
        SliceWindow(512, 0, 1024, 512),
        SliceWindow(0, 512, 512, 1024),
        SliceWindow(512, 512, 1024, 1024),
    ]


def test_grid_clamps_last_window_to_edge():
    xs = [w.x1 for w in calculate_slice_grid(1024, 100, 512, 512, 0.2, 0.2)]
    assert xs == [0, 409, 512]


def test_small_canvas_gives_single_window():
    assert calculate_slice_grid(300, 200, 512, 512) == [SliceWindow(0, 0, 300, 200)]


def test_empty_canvas():
    assert calculate_slice_grid(0, 100) == []


@pytest.mark.parametrize("overlap", [-0.1, 1.0])
def test_invalid_overlap_raises(overlap):
    with pytest.raises(ValueError):
        calculate_slice_grid(1000, 1000, overlap_width_ratio=overlap)


def test_invalid_slice_size_raises():
    with pytest.raises(ValueError):
        calculate_slice_grid(1000, 1000, slice_width=0)


def test_windows_to_tensor():
    t = windows_to_tensor(calculate_slice_grid(1024, 512, 512, 512, 0.0, 0.0))
    assert t.dtype == torch.int64
    assert t.tolist() == [[0, 0, 512, 512], [512, 0, 1024, 512]]
    assert windows_to_tensor([]).shape == (0, 4)
