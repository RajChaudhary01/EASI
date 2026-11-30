"""Host-sync budget: fusion must not sync once per box or per tile (CUDA only)."""

from __future__ import annotations

import warnings

import pytest
import torch

from easi import fuse

from conftest import oracle_detections

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _count_syncs(fn) -> int:
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("warn")
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fn()
    finally:
        torch.cuda.set_sync_debug_mode("default")
    return sum("synchroniz" in str(w.message) for w in caught)


def _scene(width: int):
    # Objects cut by every vertical seam plus untouched ones, on a canvas of `width`.
    objects = [(x - 20, 100, x + 20, 160, 1) for x in range(512, width - 64, 409)]
    objects += [(x + 100, 300, x + 140, 340, 2) for x in range(0, width - 200, 300)]
    return oracle_detections(objects, (width, 512), device="cuda")


def test_fuse_sync_count_does_not_grow_with_tiles():
    small = _scene(1500)
    large = _scene(12000)
    assert large[0].boxes.shape[0] > 5 * small[0].boxes.shape[0]
    # Fusion itself: the edge clean-up is measured on its own below.
    n_small = _count_syncs(lambda: fuse(*small, edge_cleanup="off"))
    n_large = _count_syncs(lambda: fuse(*large, edge_cleanup="off"))
    assert n_large <= n_small + 2  # allow label propagation to take a step or two more
    # The seam defaults (per-tile NMS, the strong/weak split) add a few
    # syncs per frame; 28 were measured on an RTX 3090 before the split was cut to one sync.
    assert n_large <= 24


def test_edge_cleanup_syncs_grow_slowly():
    """The edge clean-up works in memory-bounded bands, a few syncs each (RTX 3090: +8 at 14
    boxes, +12 at 115). Bound it, so a per-box sync would still fail."""
    small, large = _scene(1500), _scene(12000)
    extra = []
    for scene in (small, large):
        on = _count_syncs(lambda s=scene: fuse(*s))
        off = _count_syncs(lambda s=scene: fuse(*s, edge_cleanup="off"))
        extra.append(on - off)
    assert extra[1] <= 2 * extra[0] + 2
    assert extra[1] < large[0].boxes.shape[0] / 4
