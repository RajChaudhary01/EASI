from __future__ import annotations

import pytest
import torch

from easi import (
    calculate_slice_grid,
    concat_detections,
    to_canvas,
    windows_to_tensor,
    yield_slice_batches,
)
from easi.slicing import BOTTOM, LEFT, RIGHT, TOP


def test_batches_match_source_crops_and_pad(device):
    image = torch.rand(3, 700, 1000, device=device)
    windows = calculate_slice_grid(1000, 700, 512, 512, 0.2, 0.2)
    seen = 0
    for batch in yield_slice_batches(image, windows, (512, 512), batch_size=3):
        assert batch.images.shape[1:] == (3, 512, 512)
        assert batch.images.device == image.device
        assert batch.start == seen
        for patch, (x1, y1, x2, y2) in zip(batch.images, batch.windows.tolist(), strict=True):
            h, w = y2 - y1, x2 - x1
            assert torch.equal(patch[:, :h, :w], image[:, y1:y2, x1:x2])
            assert not patch[:, h:, :].any() and not patch[:, :, w:].any()
        seen += batch.images.shape[0]
    assert seen == len(windows)


def test_small_image_is_padded(device):
    image = torch.ones(3, 100, 200, device=device)
    (batch,) = yield_slice_batches(image, calculate_slice_grid(200, 100), (512, 512))
    assert batch.images.shape == (1, 3, 512, 512)
    assert batch.images[0, :, :100, :200].all()
    assert batch.images.sum() == 3 * 100 * 200


def test_dtype_layout_and_4d_input(device):
    image = torch.rand(1, 3, 600, 600, device=device)
    windows = windows_to_tensor(calculate_slice_grid(600, 600))
    (batch,) = yield_slice_batches(
        image, windows, (512, 512), batch_size=8, dtype=torch.float16, channels_last=True
    )
    assert batch.images.dtype == torch.float16
    assert batch.images.is_contiguous(memory_format=torch.channels_last)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        next(yield_slice_batches(torch.rand(2, 3, 64, 64), [], (64, 64)))
    with pytest.raises(ValueError):
        next(yield_slice_batches(torch.rand(64, 64), [], (64, 64)))
    with pytest.raises(ValueError):
        next(yield_slice_batches(torch.rand(3, 64, 64), [], (64, 64), batch_size=0))


def _pred(boxes, device, labels=None):
    b = torch.tensor(boxes, dtype=torch.float32, device=device).reshape(-1, 4)
    n = b.shape[0]
    lab = torch.tensor(labels or [0] * n, dtype=torch.int64, device=device)
    return b, torch.full((n,), 0.8, device=device), lab


def test_to_canvas_shifts_clips_and_flags(device):
    # Canvas 1024x1024, 2x2 tiles of 512 with no overlap.
    windows = windows_to_tensor(calculate_slice_grid(1024, 1024, 512, 512, 0, 0), device=device)
    preds = [
        _pred([[500, 10, 530, 40]], device),  # tile 0, crosses right edge -> clipped, cut right
        _pred(
            [[0, 0, 20, 20], [100, 100, 120, 120]], device
        ),  # tile 1: cut left+top? top is canvas
        _pred([], device),
        _pred([[490, 490, 512, 512]], device),  # tile 3: bottom-right corner of canvas
    ]
    det = to_canvas(preds, windows, (1024, 1024))
    # Not exact: torch 2.4 on MPS caches clamp(min=c) kernels without c, so after the whole-view
    # gate's clamp(min=1e-7) a clamp(min=0) of the same shape returns 1e-7 instead of 0.
    expected = [[500, 10, 512, 40], [512, 0, 532, 20], [612, 100, 632, 120],
                [1002, 1002, 1024, 1024]]  # fmt: skip
    torch.testing.assert_close(det.boxes.cpu(), torch.tensor(expected, dtype=torch.float32),
                               rtol=0, atol=1e-6)  # fmt: skip
    assert det.tile_ids.tolist() == [0, 1, 1, 3]
    flags = det.truncation.tolist()
    assert flags[0] == [False, False, True, False]  # right edge of tile 0 is interior
    assert flags[1] == [True, False, False, False]  # top edge of tile 1 is the canvas border
    assert flags[2] == [False, False, False, False]
    assert flags[3] == [False, False, False, False]  # canvas corner, nothing beyond
    assert det.truncation[:, [LEFT, TOP, RIGHT, BOTTOM]].shape == (4, 4)


def test_to_canvas_degenerate_box_in_padding(device):
    windows = windows_to_tensor(calculate_slice_grid(300, 300), device=device)
    det = to_canvas([_pred([[400, 400, 450, 450]], device)], windows, (300, 300))
    b = det.boxes[0]
    assert b[2] <= b[0] and b[3] <= b[1]  # zero-area, removed later by fuse()


def test_to_canvas_first_tile_id_and_concat(device):
    windows = windows_to_tensor(calculate_slice_grid(1024, 512, 512, 512, 0, 0), device=device)
    a = to_canvas([_pred([[1, 1, 5, 5]], device)], windows[:1], (1024, 512))
    b = to_canvas([_pred([[1, 1, 5, 5]], device)], windows[1:], (1024, 512), first_tile_id=1)
    det = concat_detections([a, b])
    assert det.tile_ids.tolist() == [0, 1]
    assert det.boxes[:, 0].tolist() == [1, 513]


def test_to_canvas_length_mismatch():
    windows = windows_to_tensor(calculate_slice_grid(1024, 512, 512, 512, 0, 0))
    with pytest.raises(ValueError):
        to_canvas([_pred([], "cpu")], windows, (1024, 512))


def test_flat_to_canvas_equals_to_canvas_and_flatten_keeps_tile_order():
    from easi.slicing import flat_to_canvas, flatten_predictions

    g = torch.Generator().manual_seed(3)
    windows = windows_to_tensor(calculate_slice_grid(1500, 900, 512, 512, 0.2, 0.2))[:5]
    preds = []
    for n in (3, 0, 4, 1, 0):  # empty tiles in the middle and at the end
        xy = torch.rand(n, 2, generator=g) * 560 - 20  # some outside the tile
        boxes = torch.cat([xy, xy + torch.rand(n, 2, generator=g) * 80], 1)
        preds.append((boxes, torch.rand(n, generator=g), torch.randint(0, 3, (n,), generator=g)))
    flat = flatten_predictions(preds)
    assert flat[3].tolist() == [0, 0, 0, 2, 2, 2, 2, 3]
    a = to_canvas(preds, windows, (1500, 900), 7, 4.0)
    b = flat_to_canvas(flat, windows, (1500, 900), 7, 4.0)
    for x, y in zip(a, b, strict=True):
        assert torch.equal(x, y)
    empty = flatten_predictions([], torch.device("cpu"))
    assert empty[0].shape == (0, 4) and empty[3].dtype == torch.int64
