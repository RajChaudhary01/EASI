from __future__ import annotations

import builtins
import sys
import warnings

import pytest
import torch
import torchvision

from easi import (
    CanvasDetections,
    batched_nms,
    box_iou_ios,
    calculate_slice_grid,
    concat_detections,
    fuse,
    merge_views,
    seam_fuse,
    to_canvas,
    wbf,
    windows_to_tensor,
    yield_slice_batches,
)

from conftest import bright_region_detector, oracle_detections


def _need_numba() -> None:
    """Skip without a working numba: missing, or installed but not importable (e.g. a numba
    built for an older NumPy; pytest's importorskip only skips a missing module)."""
    try:
        import numba  # noqa: F401
    except Exception as error:  # noqa: BLE001
        pytest.skip(f"numba not usable: {error}")


@pytest.fixture(autouse=True, params=["torch", "numba"])
def merge_path(request, monkeypatch) -> str:
    """Every test runs on the torch merge and on the Numba merge (CPU only; skipped without
    numba). The two must agree bit for bit, so the same assertions hold for both."""
    import easi.postprocess as pp

    if request.param == "numba":
        if request.node.get_closest_marker("torch_merge_only"):
            pytest.skip("spies on the torch merge's internals")
        _need_numba()
        if "device" in request.fixturenames and request.getfixturevalue("device").type != "cpu":
            pytest.skip("the Numba merge runs on CPU tensors only")
    monkeypatch.setattr(pp, "NUMBA_MERGE", request.param == "numba")
    return request.param


def _sorted(boxes: torch.Tensor) -> list[list[float]]:
    return sorted([round(v, 3) for v in b] for b in boxes.cpu().tolist())


# ---------------------------------------------------------------- metrics, NMS, WBF


def test_box_iou_ios_matches_torchvision(device):
    g = torch.Generator().manual_seed(0)
    xy = torch.rand(20, 2, generator=g) * 100
    wh = torch.rand(20, 2, generator=g) * 50 + 1
    boxes = torch.cat([xy, xy + wh], dim=1).to(device)
    iou, ios = box_iou_ios(boxes, boxes[:7])
    expected = torchvision.ops.box_iou(boxes.cpu(), boxes[:7].cpu())
    torch.testing.assert_close(iou.cpu(), expected, rtol=1e-5, atol=1e-6)
    assert (ios >= iou - 1e-6).all() and (ios <= 1 + 1e-6).all()


def test_ios_of_nested_box_is_one(device):
    outer = torch.tensor([[0.0, 0, 100, 100]], device=device)
    inner = torch.tensor([[10.0, 10, 20, 20]], device=device)
    _, ios = box_iou_ios(inner, outer)
    assert ios.item() == pytest.approx(1.0)


def test_batched_nms_is_class_aware(device):
    boxes = torch.tensor([[0.0, 0, 10, 10], [1, 1, 10, 10], [0, 0, 10, 10]], device=device)
    scores = torch.tensor([0.9, 0.8, 0.7], device=device)
    labels = torch.tensor([0, 0, 1], device=device)
    b, s, lab = batched_nms(boxes, scores, labels, 0.5)
    assert sorted(lab.tolist()) == [0, 1] and s.max().item() == pytest.approx(0.9)
    b, s, lab = batched_nms(boxes, scores, labels, 0.5, class_agnostic=True)
    assert b.shape[0] == 1


def test_wbf_weighted_mean_and_mean_score(device):
    boxes = torch.tensor([[0.0, 0, 10, 10], [2, 0, 12, 10]], device=device)
    scores = torch.tensor([0.9, 0.3], device=device)
    labels = torch.tensor([3, 3], device=device)
    b, s, lab = wbf(boxes, scores, labels, iou_threshold=0.5)
    assert b.shape == (1, 4)
    torch.testing.assert_close(b[0].cpu(), torch.tensor([0.5, 0, 10.5, 10]))
    assert s.item() == pytest.approx(0.6)
    assert lab.item() == 3


def test_wbf_keeps_classes_and_far_boxes_apart(device):
    boxes = torch.tensor([[0.0, 0, 10, 10], [0, 0, 10, 10], [50, 50, 60, 60]], device=device)
    scores = torch.tensor([0.9, 0.8, 0.7], device=device)
    labels = torch.tensor([0, 1, 0], device=device)
    assert wbf(boxes, scores, labels)[0].shape[0] == 3
    assert wbf(boxes, scores, labels, class_agnostic=True)[0].shape[0] == 2


def test_empty_inputs(device):
    empty = torch.empty((0, 4), device=device)
    s, lab = torch.empty(0, device=device), torch.empty(0, dtype=torch.int64, device=device)
    assert wbf(empty, s, lab)[0].shape == (0, 4)
    assert batched_nms(empty, s, lab)[0].shape == (0, 4)
    det, windows = oracle_detections([], (1024, 512), device=device)
    for mode in ("seam_wbf", "wbf", "nms"):
        assert fuse(det, windows, mode=mode)[0].shape == (0, 4)


# ---------------------------------------------------------------- seam fusion: tests A/B/C


@pytest.mark.parametrize("overlap", [0.2, 0.0])
def test_a_object_cut_by_tile_edge_becomes_one_box(device, overlap):
    car = (480, 100, 544, 160, 2)
    det, windows = oracle_detections([car], (1024, 400), overlap=overlap, device=device)
    assert det.boxes.shape[0] >= 2  # really was cut
    boxes, _, labels = fuse(det, windows)
    assert _sorted(boxes) == [[480, 100, 544, 160]]
    assert labels.tolist() == [2]


def test_b_two_touching_objects_stay_separate(device):
    cars = [(450, 100, 512, 160, 2), (512, 100, 574, 160, 2)]
    det, windows = oracle_detections(cars, (1024, 400), overlap=0.2, device=device)
    boxes, _, _ = fuse(det, windows)
    assert _sorted(boxes) == [[450, 100, 512, 160], [512, 100, 574, 160]]


@pytest.mark.parametrize("class_agnostic", [False, True])
def test_c_nested_object_is_not_absorbed(device, class_agnostic):
    pedestrian = (500, 120, 520, 160, 0)
    truck = (450, 80, 580, 170, 7)
    det, windows = oracle_detections([pedestrian, truck], (1024, 400), device=device)
    boxes, _, _ = fuse(det, windows, class_agnostic=class_agnostic)
    assert _sorted(boxes) == [[450, 80, 580, 170], [500, 120, 520, 160]]


# ---------------------------------------------------------------- seam fusion: harder cases


def test_object_wider_than_tile_overlap(device):
    bus = (380, 100, 620, 160, 5)  # no single tile sees all of it
    det, windows = oracle_detections([bus], (1024, 400), overlap=0.2, device=device)
    assert _sorted(fuse(det, windows)[0]) == [[380, 100, 620, 160]]


def test_object_spanning_three_tiles_chains(device):
    train = (400, 100, 1100, 160, 1)
    det, windows = oracle_detections([train], (1536, 400), overlap=0.0, device=device)
    assert det.boxes.shape[0] == 3
    assert _sorted(fuse(det, windows)[0]) == [[400, 100, 1100, 160]]


@pytest.mark.parametrize("overlap", [0.2, 0.0])
def test_object_at_four_tile_corner(device, overlap):
    car = (480, 480, 544, 544, 2)
    det, windows = oracle_detections([car], (1024, 1024), overlap=overlap, device=device)
    assert _sorted(fuse(det, windows)[0]) == [[480, 480, 544, 544]]


def test_dense_scene_keeps_every_object(device):
    # A row of touching cars across all seams, plus a cut object and a nested one.
    objects = [(x, 200, x + 62, 260, 2) for x in range(326, 760, 62)]
    objects += [(480, 40, 544, 100, 2), (500, 300, 520, 340, 0), (450, 280, 580, 350, 7)]
    det, windows = oracle_detections(objects, (1024, 400), overlap=0.2, device=device)
    boxes, _, _ = fuse(det, windows)
    assert _sorted(boxes) == _sorted(torch.tensor([o[:4] for o in objects], dtype=torch.float32))


def test_seam_fuse_without_truncation_is_identity(device):
    det, windows = oracle_detections([(10, 10, 50, 50, 0)], (1024, 400), device=device)
    boxes, scores, labels = seam_fuse(det, windows)
    assert torch.equal(boxes, det.boxes) and torch.equal(labels, det.labels)


def test_seam_fuse_keeps_highest_score_label_when_class_agnostic(device):
    det, windows = oracle_detections([(480, 100, 544, 160, 4)], (1024, 400), device=device)
    labels = det.labels.clone()
    labels[0] = 9  # one tile disagrees about the class, with a lower score
    scores = det.scores.clone()
    scores[0] = 0.1
    det = det._replace(labels=labels, scores=scores)
    boxes, s, lab = seam_fuse(det, windows, class_agnostic=True)
    assert boxes.shape[0] == 1 and lab.tolist() == [4] and s.item() == pytest.approx(0.9)


# ---------------------------------------------------------------- fuse() modes, end to end


def test_fuse_modes(device):
    det, windows = oracle_detections([(480, 100, 544, 160, 2)], (1024, 400), device=device)
    assert fuse(det, windows, mode="nms")[0].shape[0] >= 1
    assert fuse(det, windows, mode="wbf")[0].shape[0] >= 1
    with pytest.raises(ValueError):
        fuse(det, windows, mode="bogus")


def test_fuse_drops_zero_area_boxes(device):
    windows = windows_to_tensor(calculate_slice_grid(300, 300), device=device)
    pred = (
        torch.tensor([[400.0, 400, 450, 450], [10, 10, 20, 20]], device=device),
        torch.tensor([0.9, 0.8], device=device),
        torch.tensor([0, 0], device=device),
    )
    boxes, _, _ = fuse(to_canvas([pred], windows, (300, 300)), windows)
    assert _sorted(boxes) == [[10, 10, 20, 20]]


def test_end_to_end_pixels_through_pipeline(device):
    width, height = 1024, 600
    image = torch.zeros(3, height, width, device=device)
    image[:, 100:160, 480:544] = 1.0  # object straddling tile edges
    windows = windows_to_tensor(
        calculate_slice_grid(width, height, 512, 512, 0.2, 0.2), device=device
    )
    parts = [
        to_canvas(
            bright_region_detector(b.images), b.windows, (width, height), first_tile_id=b.start
        )
        for b in yield_slice_batches(image, windows, (512, 512), batch_size=4)
    ]
    boxes, scores, labels = fuse(concat_detections(parts), windows)
    assert _sorted(boxes) == [[480, 100, 544, 160]]


def test_occluding_objects_larger_than_tiles_are_not_chained(device):
    # Regression from a real 4000px street photo: foreground cars wider than a tile that
    # overlap each other (occlusion) were chained into one giant box.
    suv = (0, 500, 1100, 1024, 2)
    sedan = (600, 600, 1800, 1024, 2)
    det, windows = oracle_detections([suv, sedan], (2048, 1024), overlap=0.2, device=device)
    boxes, _, _ = fuse(det, windows)
    assert _sorted(boxes) == [[0, 500, 1100, 1024], [600, 600, 1800, 1024]]


def test_full_frame_box_absorbs_fragments(device):
    det, windows = oracle_detections([(300, 100, 1500, 400, 2)], (2048, 512), device=device)
    full = det._replace(
        boxes=torch.tensor([[302.0, 98, 1497, 401]], device=device),
        scores=torch.tensor([0.95], device=device),
        labels=torch.tensor([2], device=device),
        tile_ids=torch.tensor([-1], device=device),
        truncation=torch.zeros((1, 4), dtype=torch.bool, device=device),
    )
    from easi import concat_detections

    boxes, _, _ = fuse(concat_detections([det, full]), windows)
    assert boxes.shape[0] == 1


def test_overlapping_objects_taller_than_tiles_stay_separate(device):
    # Each covers whole overlap strips, so a strip alone proves nothing; their visible tops
    # differ, as for real overlapping cars.
    suv = (100, 100, 1100, 900, 2)
    sedan = (600, 250, 1800, 950, 2)
    det, windows = oracle_detections([suv, sedan], (2048, 1024), overlap=0.2, device=device)
    boxes, _, _ = fuse(det, windows, edge_tolerance=8.0)
    assert _sorted(boxes) == [[100, 100, 1100, 900], [600, 250, 1800, 950]]


# ------------------------------------------- fusion defaults chosen by the VisDrone ablation


def _canvas(boxes, scores, tile_ids, device, truncation=None):
    from easi.slicing import CanvasDetections

    n = len(boxes)
    return CanvasDetections(
        torch.tensor(boxes, dtype=torch.float32, device=device),
        torch.tensor(scores, dtype=torch.float32, device=device),
        torch.zeros(n, dtype=torch.int64, device=device),
        torch.tensor(tile_ids, dtype=torch.int64, device=device),
        torch.tensor(truncation or [[False] * 4] * n, dtype=torch.bool, device=device),
    )


def test_own_tile_duplicates_do_not_drag_down_a_confident_box(device):
    # Dense and DETR-style detectors emit weak near-duplicates of a strong box. The old
    # mean-score WBF fused them into one box scored ~0.22; the default keeps the strong box.
    boxes = [[100, 100, 160, 160], [102, 101, 161, 162], [98, 99, 158, 159],
             [101, 103, 163, 160], [99, 100, 160, 163]]  # fmt: skip
    det = _canvas(boxes, [0.9, 0.05, 0.05, 0.05, 0.05], [0] * 5, device)
    windows = torch.tensor([[0, 0, 640, 640]], dtype=torch.float32, device=device)
    out_boxes, out_scores, _ = fuse(det, windows)
    assert _sorted(out_boxes) == [[100, 100, 160, 160]]
    assert out_scores.tolist() == pytest.approx([0.9])
    legacy = fuse(det, windows, per_tile_nms=False, score_mode="mean", min_relative_score=0.0)
    assert legacy[1].item() < 0.3  # the regression this guards against


@pytest.mark.torch_merge_only
def test_only_confident_boxes_enter_seam_fusion(device, monkeypatch):
    import easi.postprocess as pp

    seen = []
    real = pp.seam_fuse

    def spy(detections, *args, **kwargs):
        seen.append(detections.scores.tolist())
        return real(detections, *args, **kwargs)

    monkeypatch.setattr(pp, "seam_fuse", spy)
    boxes = [[100, 100, 160, 160], [300, 300, 340, 340], [500, 100, 640, 160]]
    det = _canvas(boxes, [0.9, 0.2, 0.6], [0, 0, 0], device,
                  truncation=[[False] * 4, [False] * 4, [False, False, True, False]])  # fmt: skip
    windows = torch.tensor([[0, 0, 640, 640]], dtype=torch.float32, device=device)
    out_boxes, out_scores, _ = pp.fuse(det, windows)
    assert sorted(seen[0]) == pytest.approx([0.6, 0.9])  # the 0.2 box skipped seam fusion
    assert sorted(out_scores.tolist()) == pytest.approx([0.2, 0.6, 0.9])  # but is kept


def test_chunked_fusion_matches_unchunked(monkeypatch, device):
    """Huge frames run the pairwise steps in row chunks; results must not depend on it."""
    import easi.postprocess as pp
    from easi.slicing import CanvasDetections

    g = torch.Generator().manual_seed(1)
    windows = torch.tensor(
        [[x, y, x + 640, y + 640] for y in (0, 512, 1024) for x in (0, 512, 1024)],
        dtype=torch.float32,
    )
    n = 900
    tile = torch.randint(0, 9, (n,), generator=g)
    xy = windows[tile, :2] + torch.rand(n, 2, generator=g) * 600
    wh = torch.rand(n, 2, generator=g) * 70 + 6
    boxes = torch.minimum(torch.cat([xy, xy + wh], dim=1), windows[tile, 2:].repeat(1, 2))
    trunc = torch.cat(
        [boxes[:, :2] <= windows[tile, :2] + 2, boxes[:, 2:] >= windows[tile, 2:] - 2], 1
    )
    det = CanvasDetections(boxes.to(device), torch.rand(n, generator=g).to(device),
                           torch.randint(0, 3, (n,), generator=g).to(device), tile.to(device),
                           trunc.to(device))  # fmt: skip
    win = windows.to(device)
    for mode in ("seam_wbf", "seam_nms", "wbf"):
        reference = fuse(det, win, mode=mode, edge_tolerance=12.8)
        monkeypatch.setattr(pp, "PAIR_CHUNK", 257)  # forces many chunks
        chunked = fuse(det, win, mode=mode, edge_tolerance=12.8)
        monkeypatch.setattr(pp, "PAIR_CHUNK", 1 << 25)
        for a, b in zip(reference, chunked, strict=True):
            assert torch.equal(a.cpu(), b.cpu()), mode


def test_merge_views_averages_boxes_keeps_best_score_and_recomputes_truncation():
    from easi.postprocess import merge_views
    from easi.slicing import CanvasDetections

    windows = torch.tensor([[0, 0, 512, 512], [400, 0, 912, 512]])
    det = CanvasDetections(
        torch.tensor(
            [
                [100.0, 10, 200, 50],
                [104.0, 14, 204, 54],  # tile 0, two views
                [480.0, 10, 512, 50],
            ]
        ),  # tile 1, one view only
        torch.tensor([0.8, 0.4, 0.6]),
        torch.tensor([0, 0, 0]),
        torch.tensor([0, 0, 1]),
        torch.zeros(3, 4, dtype=torch.bool),
    )
    out = merge_views(det, windows, (912, 512))
    order = out.tile_ids.argsort()
    boxes, scores = out.boxes[order], out.scores[order]
    # score-weighted mean: (0.8*100 + 0.4*104) / 1.2 = 101.33
    torch.testing.assert_close(boxes[0], torch.tensor([101.3333, 11.3333, 201.3333, 51.3333]),
                               atol=1e-3, rtol=0)  # fmt: skip
    torch.testing.assert_close(scores, torch.tensor([0.8, 0.6]))  # best member's score
    assert out.tile_ids[order].tolist() == [0, 1]
    assert not out.truncation.any()


def test_merge_views_flags_box_touching_interior_edge():
    from easi.postprocess import merge_views
    from easi.slicing import CanvasDetections

    windows = torch.tensor([[0, 0, 512, 512], [400, 0, 912, 512]])
    det = CanvasDetections(
        torch.tensor([[450.0, 10, 512, 50], [452.0, 10, 512, 50]]), torch.tensor([0.9, 0.9]),
        torch.tensor([0, 0]), torch.tensor([0, 0]), torch.zeros(2, 4, dtype=torch.bool),
    )  # fmt: skip
    out = merge_views(det, windows, (912, 512))
    assert out.truncation.tolist() == [[False, False, True, False]]  # right edge, interior


def test_strip_matching_with_one_very_wide_box(monkeypatch, device):
    """The strip bounds use the widest seed: an image-wide box must still collect members."""
    import easi.postprocess as pp

    g = torch.Generator().manual_seed(2)
    xy = torch.rand(400, 2, generator=g) * 3000
    boxes = torch.cat([xy, xy + 20 + torch.rand(400, 2, generator=g) * 40], dim=1)
    wide = torch.tensor([[5.0, 100, 3050, 400], [10.0, 105, 3040, 395]])  # two views, one object
    boxes = torch.cat([boxes, wide]).to(device)
    scores = torch.cat([torch.rand(400, generator=g), torch.tensor([0.95, 0.9])]).to(device)
    labels = torch.cat([torch.randint(0, 2, (400,), generator=g), torch.tensor([1, 1])]).to(device)
    reference = pp.wbf(boxes, scores, labels)
    monkeypatch.setattr(pp, "PAIR_CHUNK", 300)
    stripped = pp.wbf(boxes, scores, labels)
    for a, b in zip(reference, stripped, strict=True):
        assert torch.equal(a.cpu(), b.cpu())


def test_fusion_iou_default_is_per_mode(device):
    # IoU of these two boxes from different tiles is 100/182 = 0.55: one object at the NMS
    # default (0.5), two at the seam default (0.6, chosen on VisDrone train, confirmed on val).
    det = _canvas([[200, 200, 300, 300], [200, 200, 300, 382]], [0.9, 0.8], [0, 1], device)
    windows = torch.tensor([[0, 0, 640, 640], [100, 0, 740, 640]], dtype=torch.float32,
                           device=device)  # fmt: skip
    assert fuse(det, windows, mode="nms")[0].shape[0] == 1
    assert fuse(det, windows, mode="wbf")[0].shape[0] == 1
    assert fuse(det, windows)[0].shape[0] == 2
    assert fuse(det, windows, iou_threshold=0.5)[0].shape[0] == 1


# ---------------------------------------------------------------- edge-piece clean-up

# Two tiles side by side: inner edges at x = 640 (tile 0's right) and x = 512 (tile 1's left).
_EDGE_WINDOWS = [[0, 0, 640, 640], [512, 0, 1152, 640]]


def _edge_case(boxes, scores, labels, device, **kwargs):
    from easi import drop_edge_pieces

    out = drop_edge_pieces(
        torch.tensor(boxes, dtype=torch.float32, device=device),
        torch.tensor(scores, dtype=torch.float32, device=device),
        torch.tensor(labels, dtype=torch.int64, device=device),
        torch.tensor(_EDGE_WINDOWS, dtype=torch.float32, device=device),
        edge_tolerance=12.8,
        **kwargs,
    )
    return _sorted(out[0])


def test_edge_piece_inside_a_higher_scoring_box_is_dropped(device):
    # Tile 0 cut a car at x = 640; the full car (from tile 1) covers the piece.
    piece, full = [600, 100, 638, 140], [560, 90, 700, 150]
    assert _edge_case([piece, full], [0.4, 0.9], [0, 0], device) == [full]


def test_edge_cleanup_keeps_whole_objects_side_by_side_on_a_seam(device):
    left, right = [600, 100, 640, 140], [640, 100, 680, 140]
    assert _edge_case([left, right], [0.4, 0.9], [0, 0], device) == [left, right]


def test_edge_cleanup_keeps_pieces_not_on_an_inner_edge(device):
    inner = ([300, 100, 340, 140], [280, 90, 400, 150])  # far from any tile edge
    border = ([0, 100, 40, 140], [0, 90, 100, 150])  # on the canvas border, not a cut
    for piece, full in (inner, border):
        assert _edge_case([piece, full], [0.4, 0.9], [0, 0], device) == sorted([piece, full])


def test_edge_cleanup_is_class_aware_and_needs_a_higher_score(device):
    piece, full = [600, 100, 638, 140], [560, 90, 700, 150]
    both = [full, piece]
    assert _edge_case([piece, full], [0.4, 0.9], [0, 1], device) == both  # other class
    assert _edge_case([piece, full], [0.9, 0.4], [0, 0], device) == both  # container weaker
    assert _edge_case([piece, full], [0.4, 0.9], [0, 1], device, class_agnostic=True) == [full]
    mostly_out = [600, 100, 638, 250]  # only 50/150 of its height inside the full box
    assert _edge_case([mostly_out, full], [0.4, 0.9], [0, 0], device) == [full, mostly_out]


# The piece below was cut at x = 640 (tile 0's right edge): 38 x 40 px, uncut sides x1, y1, y2.
_PIECE = [600, 100, 638, 140]


@pytest.mark.parametrize("mode", ["balanced", "aggressive"])
def test_edge_cleanup_needs_the_container_to_continue_past_the_cut(device, mode):
    barely = [560, 90, 655, 150]  # 15 px past the cut: 0.4 piece lengths, below 0.5
    assert _edge_case([_PIECE, barely], [0.4, 0.9], [0, 0], device, mode=mode) == [barely, _PIECE]
    half_inside = [600, 100, 638, 180]  # 50% inside a box reaching 1.6 lengths past the cut
    full = [560, 90, 700, 150]
    assert _edge_case([half_inside, full], [0.4, 0.9], [0, 0], device, mode=mode) == [full]


@pytest.mark.parametrize("mode", ["balanced", "aggressive"])
def test_edge_cleanup_other_class_only_when_aligned(device, mode):
    aligned = [598, 98, 700, 142]  # uncut sides within 2 px (0.05 lengths) of the piece's
    loose = [560, 90, 700, 150]  # left side 40 px off (1.05 lengths)
    assert _edge_case([_PIECE, aligned], [0.4, 0.9], [0, 1], device, mode=mode) == [aligned]
    assert _edge_case([_PIECE, loose], [0.4, 0.9], [0, 1], device, mode=mode) == [loose, _PIECE]


def test_edge_cleanup_lower_scoring_container_balanced_vs_aggressive(device):
    # A fragment can outscore the full box (piece 0.4, box 0.3: ratio 1.33 <= 1.5).
    aligned = [590, 95, 700, 145]  # misaligned by at most 0.26 lengths
    loose = [570, 90, 700, 150]  # left side 0.79 lengths off
    other_class = [598, 98, 700, 142]
    for mode in ("balanced", "aggressive"):
        assert _edge_case([_PIECE, aligned], [0.4, 0.3], [0, 0], device, mode=mode) == [aligned]
        far = [600, 100, 638, 140], [560, 90, 700, 150]  # ratio 0.4 / 0.2 = 2: kept
        assert _edge_case(list(far), [0.4, 0.2], [0, 0], device, mode=mode) == sorted(far)
    assert _edge_case([_PIECE, loose], [0.4, 0.3], [0, 0], device) == [loose, _PIECE]
    assert _edge_case([_PIECE, loose], [0.4, 0.3], [0, 0], device, mode="aggressive") == [loose]
    assert _edge_case([_PIECE, other_class], [0.4, 0.3], [0, 1], device) == [other_class, _PIECE]
    assert _edge_case([_PIECE, other_class], [0.4, 0.3], [0, 1], device,
                      mode="aggressive") == [other_class]  # fmt: skip


def test_edge_cleanup_modes_are_validated(device):
    det, win = _random_frame(50, device)
    for bad in ("bogus", "on", None):
        with pytest.raises(ValueError, match="edge_cleanup"):
            fuse(det, win, edge_tolerance=12.8, edge_cleanup=bad)
    with pytest.raises(ValueError, match="edge clean-up mode"):
        _edge_case([_PIECE], [0.4], [0], device, mode="off")
    for flag, mode in ((True, "balanced"), (False, "off")):
        a = fuse(det, win, edge_tolerance=12.8, edge_cleanup=flag)
        b = fuse(det, win, edge_tolerance=12.8, edge_cleanup=mode)
        assert all(torch.equal(x, y) for x, y in zip(a, b, strict=True))


def _random_frame(n: int, device, seed: int = 0):
    from easi.slicing import CanvasDetections

    g = torch.Generator().manual_seed(seed)
    windows = torch.tensor(
        [[x, y, x + 640, y + 640] for y in (0, 512, 1024) for x in (0, 512, 1024)],
        dtype=torch.float32,
    )
    tile = torch.randint(0, 9, (n,), generator=g)
    xy = windows[tile, :2] + torch.rand(n, 2, generator=g) * 600
    wh = torch.rand(n, 2, generator=g) * 70 + 6
    boxes = torch.minimum(torch.cat([xy, xy + wh], dim=1), windows[tile, 2:].repeat(1, 2))
    trunc = torch.cat(
        [boxes[:, :2] <= windows[tile, :2] + 2, boxes[:, 2:] >= windows[tile, 2:] - 2], 1
    )
    det = CanvasDetections(boxes.to(device), torch.rand(n, generator=g).to(device),
                           torch.randint(0, 3, (n,), generator=g).to(device), tile.to(device),
                           trunc.to(device))  # fmt: skip
    return det, windows.to(device)


@pytest.mark.torch_merge_only
def test_edge_cleanup_off_switch_reproduces_the_pipeline_without_it(monkeypatch, device):
    import easi.postprocess as pp

    det, win = _random_frame(900, device)
    for mode in ("seam_wbf", "seam_nms"):
        off = fuse(det, win, mode=mode, edge_tolerance=12.8, edge_cleanup=False)
        on = fuse(det, win, mode=mode, edge_tolerance=12.8)
        assert on[0].shape[0] < off[0].shape[0], mode  # the clean-up does drop pieces here
        with monkeypatch.context() as m:
            m.setattr(pp, "drop_edge_pieces", lambda *a, **k: a[:3])
            without_step = fuse(det, win, mode=mode, edge_tolerance=12.8)
        for a, b in zip(off, without_step, strict=True):
            assert torch.equal(a.cpu(), b.cpu()), mode
    for mode in ("wbf", "nms"):  # plain modes never run it
        a = fuse(det, win, mode=mode, edge_tolerance=12.8)
        b = fuse(det, win, mode=mode, edge_tolerance=12.8, edge_cleanup=False)
        assert all(torch.equal(x, y) for x, y in zip(a, b, strict=True))


@pytest.mark.parametrize("mode", ["balanced", "aggressive"])
def test_edge_cleanup_chunked_matches_one_chunk(monkeypatch, device, mode):
    import easi.postprocess as pp

    det, win = _random_frame(900, device, seed=3)
    reference = fuse(det, win, edge_tolerance=12.8, edge_cleanup=mode)
    # The direct path (all pairs at once) and the banded path must agree bit for bit.
    for direct_pairs in (0, 1 << 30):
        monkeypatch.setattr(pp, "_EDGE_DIRECT_PAIRS", direct_pairs)
        got = fuse(det, win, edge_tolerance=12.8, edge_cleanup=mode)
        for a, b in zip(reference, got, strict=True):
            assert torch.equal(a.cpu(), b.cpu()), direct_pairs
    monkeypatch.setattr(pp, "_EDGE_DIRECT_PAIRS", 0)  # banded from here on
    for band_rows in (1, 7, 1 << 20):  # 1 << 20: one band, every piece against every box
        monkeypatch.setattr(pp, "_EDGE_BAND_ROWS", band_rows)
        got = fuse(det, win, edge_tolerance=12.8, edge_cleanup=mode)
        for a, b in zip(reference, got, strict=True):
            assert torch.equal(a.cpu(), b.cpu()), band_rows
    monkeypatch.setattr(pp, "PAIR_CHUNK", 257)
    chunked = fuse(det, win, edge_tolerance=12.8, edge_cleanup=mode)
    for a, b in zip(reference, chunked, strict=True):
        assert torch.equal(a.cpu(), b.cpu())


def test_aggressive_drops_a_superset_of_balanced(device):
    det, win = _random_frame(900, device, seed=5)
    off = _sorted(fuse(det, win, edge_tolerance=12.8, edge_cleanup="off")[0])
    balanced = _sorted(fuse(det, win, edge_tolerance=12.8)[0])
    aggressive = _sorted(fuse(det, win, edge_tolerance=12.8, edge_cleanup="aggressive")[0])
    assert len(aggressive) <= len(balanced) < len(off)
    assert all(b in balanced for b in aggressive)


@pytest.mark.skipif(
    sys.platform == "win32", reason="peak memory is measured with the POSIX resource module"
)
def test_edge_cleanup_memory_is_bounded_on_a_70k_box_frame():
    """A 13k x 4k DOTA-like frame with 70,000 boxes: an N x N table would need ~20 GB per
    float tensor; the chunked step must stay far below that (measured in a fresh process)."""
    import subprocess
    import sys

    code = """
import resource, sys, torch
from easi.postprocess import drop_edge_pieces
from easi import calculate_slice_grid, windows_to_tensor
torch.manual_seed(0)
win = windows_to_tensor(calculate_slice_grid(13000, 4000, 640, 640, 0.2, 0.2))
n = 70_000
xy = torch.rand(n, 2) * torch.tensor([12950.0, 3950.0])
boxes = torch.cat([xy, xy + 6 + torch.rand(n, 2) * 40], dim=1)
before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
out = drop_edge_pieces(boxes, torch.rand(n), torch.randint(0, 3, (n,)), win, 12.8,
                       mode=sys.argv[1])
after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
scale = 1 if sys.platform == "darwin" else 1024  # bytes on macOS, KiB on Linux
print((after - before) * scale, n - out[0].shape[0])
"""
    for mode in ("balanced", "aggressive"):
        result = subprocess.run([sys.executable, "-c", code, mode], capture_output=True,
                                text=True, check=True, timeout=300)  # fmt: skip
        grown, dropped = (int(v) for v in result.stdout.split())
        assert dropped > 0, mode
        assert grown < 3 * 2**30, f"{mode}: peak memory grew by {grown / 2**30:.2f} GB"


def test_merge_views_matches_per_group_reference_on_large_canvas():
    """Grouped NMS runs in float64: with tile x class groups on an 8K canvas the coordinate-
    offset trick of ``batched_nms`` leaves float32's precision and changed the kept set on a
    few boxes per frame (seen in ``merge_views`` and ``tile_nms``)."""
    from easi.postprocess import merge_views
    from easi.slicing import CanvasDetections

    g = torch.Generator().manual_seed(7)
    windows = windows_to_tensor(calculate_slice_grid(7680, 4320, 640, 640, 0.2, 0.2))
    # Under 1,000 boxes on the CPU (5,000 on CUDA) torchvision uses the coordinate-offset
    # trick; above that it loops over the groups and is exact anyway.
    num_tiles, num_classes, per_tile = windows.shape[0], 80, 3
    tile_ids = torch.arange(num_tiles).repeat_interleave(per_tile)
    win = windows[tile_ids].float()
    xy = win[:, :2] + torch.rand(len(tile_ids), 2, generator=g) * 560
    wh = 10 + torch.rand(len(tile_ids), 2, generator=g) * 60
    boxes = torch.cat([xy, xy + wh], dim=1)
    # Every box has a second, jittered view (as flip TTA gives) so IoUs sit near the threshold.
    boxes = torch.cat([boxes, boxes + torch.randn(len(tile_ids), 4, generator=g) * 4])
    boxes = torch.minimum(boxes.clamp(min=0), torch.tensor([7680.0, 4320, 7680, 4320]))
    tile_ids = torch.cat([tile_ids, tile_ids])
    labels = torch.randint(0, num_classes, (len(tile_ids) // 2,), generator=g).repeat(2)
    scores = torch.rand(len(tile_ids), generator=g)
    det = CanvasDetections(
        boxes, scores, labels, tile_ids, torch.zeros(len(tile_ids), 4, dtype=torch.bool)
    )

    out = merge_views(det, windows, (7680, 4320), iou_threshold=0.55)

    # Reference: NMS seeds per (tile, class) group, one group at a time, in that tile's own
    # coordinates; the same seeds (and so the same scores) must come out of merge_views.
    expected = []
    for t in tile_ids.unique().tolist():
        for c in labels[tile_ids == t].unique().tolist():
            idx = ((tile_ids == t) & (labels == c)).nonzero().squeeze(1)
            keep = torchvision.ops.nms(boxes[idx] - win[idx[0], :2].repeat(2), scores[idx], 0.55)
            expected.append(scores[idx[keep]])
    expected = torch.cat(expected).sort().values
    torch.testing.assert_close(out.scores.sort().values, expected)


@pytest.mark.parametrize("pinned", [False, True])
def test_upload_matches_plain_copy_and_reuses_the_pinned_buffer(monkeypatch, pinned):
    """Host frames reach the device unchanged, with the default plain copy and with the
    internal PINNED_UPLOAD switch on; with it on, large CUDA frames go through one reused
    pinned buffer (frames of different sizes, the second smaller than the first)."""
    import numpy as np

    import easi.image
    from easi import load_image
    from easi.image import PINNED_UPLOAD_MIN_BYTES, _staging

    assert easi.image.PINNED_UPLOAD is False  # off by default (measured slower)
    monkeypatch.setattr(easi.image, "PINNED_UPLOAD", pinned)
    if hasattr(_staging, "buffer"):
        monkeypatch.setattr(_staging, "buffer", None)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(0)
    big = rng.integers(0, 256, (1200, 1800, 3), dtype=np.uint8)  # 6.5 MB: staged on CUDA
    small = rng.integers(0, 256, (1100, 1500, 3), dtype=np.uint8)
    assert big.nbytes >= PINNED_UPLOAD_MIN_BYTES
    for frame in (big, small, big):
        got = load_image(frame, device)
        expected = torch.from_numpy(frame).permute(2, 0, 1)
        assert torch.equal(got.cpu(), expected)
    if device == "cuda" and pinned:
        assert _staging.buffer.is_pinned() and _staging.buffer.numel() == big.nbytes
    elif device == "cuda":
        assert getattr(_staging, "buffer", None) is None  # the default never pins


# --- whole-view gate ----------------------------------------------------------------------

_RIGHT_CUT = [False, False, True, False]  # x2 flagged: cut by tile 0's right edge (x = 640)
_NONE = [False] * 4


def _gate_case(device, piece, whole, *, whole_tile=1, whole_cut=_NONE, whole_label=0, **kw):
    """A piece from tile 0 cut at x = 640 and a box from ``whole_tile``; returns kept boxes."""
    from easi import drop_covered_cut_boxes
    from easi.slicing import CanvasDetections

    det = CanvasDetections(
        torch.tensor([piece, whole], dtype=torch.float32, device=device),
        torch.tensor([0.9, 0.6], device=device),
        torch.tensor([0, whole_label], device=device),
        torch.tensor([0, whole_tile], device=device),
        torch.tensor([_RIGHT_CUT, whole_cut], device=device),
    )
    return _sorted(drop_covered_cut_boxes(det, **kw).boxes)


def test_gate_drops_a_cut_piece_another_tile_saw_whole(device):
    # Dropped even though the piece scores higher: the whole view decides its sides.
    assert _gate_case(device, [600, 100, 640, 160], [598, 100, 700, 162]) == [[598, 100, 700, 162]]


@pytest.mark.parametrize(
    "case",
    [
        dict(whole_cut=[True, False, False, False]),  # the covering box is cut too
        dict(whole_tile=0),  # same tile: not another view
        dict(whole_label=1),  # another class
    ],
)
def test_gate_keeps_the_piece_without_a_whole_view_of_the_same_class(device, case):
    assert len(_gate_case(device, [600, 100, 640, 160], [598, 100, 700, 162], **case)) == 2


def test_gate_any_class_drops_a_differently_labelled_piece(device):
    kept = _gate_case(device, [600, 100, 640, 160], [598, 100, 700, 162], whole_label=1,
                      class_agnostic=True)  # fmt: skip
    assert kept == [[598, 100, 700, 162]]


def test_gate_needs_half_the_piece_inside_and_the_box_to_continue_past_the_cut(device):
    # Less than half of the piece inside the whole box.
    assert len(_gate_case(device, [600, 100, 640, 160], [598, 135, 700, 200])) == 2
    # Whole box ends at the cut line (within the 2 px tolerance): no evidence past the cut.
    assert len(_gate_case(device, [600, 100, 640, 160], [590, 100, 641, 162])) == 2
    # It continues past the cut by more than the tolerance only with a smaller tolerance.
    assert len(_gate_case(device, [600, 100, 640, 160], [590, 100, 652, 162])) == 1
    assert len(_gate_case(device, [600, 100, 640, 160], [590, 100, 652, 162],
                          edge_tolerance=12.8)) == 2  # fmt: skip


def test_gate_keeps_whole_neighbours_on_a_seam_and_lone_pieces(device):
    from easi import drop_covered_cut_boxes

    det = _canvas(
        [[560, 100, 630, 160], [645, 100, 700, 160], [600, 300, 640, 360]],
        [0.9, 0.9, 0.8], [0, 1, 0], device,
        truncation=[_NONE, _NONE, _RIGHT_CUT],
    )  # fmt: skip
    out = drop_covered_cut_boxes(det)
    assert out.boxes.shape[0] == 3


def test_fuse_gate_turns_a_cut_piece_and_whole_box_into_the_whole_box(device):
    windows = torch.tensor([[0, 0, 640, 640], [512, 0, 1152, 640]], dtype=torch.float32,
                           device=device)  # fmt: skip
    det = _canvas([[600, 100, 640, 160], [598, 100, 700, 162]], [0.9, 0.85], [0, 1], device,
                  truncation=[_RIGHT_CUT, _NONE])  # fmt: skip
    on = fuse(det, windows)
    assert _sorted(on[0]) == [[598, 100, 700, 162]]


@pytest.mark.torch_merge_only
def test_whole_view_gate_off_reproduces_the_pipeline_without_it(monkeypatch, device):
    import easi.postprocess as pp

    det, win = _random_frame(900, device)
    for mode in ("seam_wbf", "seam_nms"):
        off = fuse(det, win, mode=mode, whole_view_gate="off")
        assert all(
            torch.equal(a, b)
            for a, b in zip(off, fuse(det, win, mode=mode, whole_view_gate=False), strict=True)
        )
        on = fuse(det, win, mode=mode)
        assert on[0].shape[0] < off[0].shape[0], mode  # the gate does drop pieces here
        with monkeypatch.context() as m:
            m.setattr(pp, "drop_covered_cut_boxes", lambda d, *a, **k: d)
            without_step = fuse(det, win, mode=mode)
        for a, b in zip(off, without_step, strict=True):
            assert torch.equal(a.cpu(), b.cpu()), mode
    for mode in ("wbf", "nms"):  # plain modes never run it
        a = fuse(det, win, mode=mode)
        b = fuse(det, win, mode=mode, whole_view_gate="off")
        assert all(torch.equal(x, y) for x, y in zip(a, b, strict=True))


def test_whole_view_gate_any_drops_a_superset_of_class(device):
    from easi import drop_covered_cut_boxes

    det, _ = _random_frame(900, device)
    same = drop_covered_cut_boxes(det)
    anyc = drop_covered_cut_boxes(det, class_agnostic=True)
    key = lambda d: {tuple(b) for b in d.boxes.tolist()}  # noqa: E731
    assert key(anyc) < key(same) < key(det)


def test_whole_view_gate_chunked_matches_one_chunk(monkeypatch, device):
    import easi.postprocess as pp

    det, _ = _random_frame(900, device)
    one = pp.drop_covered_cut_boxes(det)
    monkeypatch.setattr(pp, "PAIR_CHUNK", 5000)
    assert len(pp._row_chunks(400, 500)) > 1
    chunked = pp.drop_covered_cut_boxes(det)
    assert all(torch.equal(a, b) for a, b in zip(one, chunked, strict=True))


def test_whole_view_gate_modes_are_validated(device):
    det, win = _random_frame(20, device)
    with pytest.raises(ValueError, match="whole_view_gate"):
        fuse(det, win, whole_view_gate="maybe")


# ---------------------------------------------------------------- Numba merge


def _both_paths(monkeypatch, fn):
    import easi.postprocess as pp

    monkeypatch.setattr(pp, "NUMBA_MERGE", False)
    reference = fn()
    monkeypatch.setattr(pp, "NUMBA_MERGE", True)
    return reference, fn()


@pytest.mark.torch_merge_only
@pytest.mark.parametrize("n", [2, 60, 900, 1500])
def test_numba_merge_matches_torch_bit_for_bit(monkeypatch, n):
    """Every mode and option on random frames; 1,500 boxes takes torchvision's per-group NMS
    (unstable sort of the kept boxes), and scores rounded to 1/64 make many exact ties."""
    _need_numba()
    from easi.slicing import CanvasDetections

    det, win = _random_frame(n, "cpu", seed=n)
    det = CanvasDetections(det.boxes, (det.scores * 64).round() / 64, *det[2:])
    settings = [
        {}, {"edge_cleanup": "aggressive", "whole_view_gate": "any"},
        {"edge_cleanup": "off", "whole_view_gate": "off", "class_agnostic": True},
        {"seam_min_score": 0.0, "class_agnostic": True}, {"mode": "seam_nms"},
        {"mode": "wbf"}, {"mode": "wbf", "class_agnostic": True, "per_tile_nms": True},
        {"mode": "nms"}, {"mode": "nms", "class_agnostic": True},
    ]  # fmt: skip
    for kwargs in settings:
        a, b = _both_paths(monkeypatch, lambda kw=kwargs: fuse(det, win, edge_tolerance=12.8, **kw))
        for x, y in zip(a, b, strict=True):
            assert x.dtype == y.dtype and torch.equal(x, y), kwargs
    for agnostic in (False, True):
        a, b = _both_paths(
            monkeypatch, lambda ag=agnostic: merge_views(det, win, (1664, 1664), class_agnostic=ag)
        )
        for x, y in zip(a, b, strict=True):
            assert torch.equal(x, y), agnostic


@pytest.mark.torch_merge_only
def test_merge_uses_torch_without_numba(monkeypatch):
    import easi.postprocess as pp

    det, win = _random_frame(50, "cpu")
    monkeypatch.setattr(pp, "NUMBA_MERGE", False)
    reference = fuse(det, win)
    monkeypatch.setattr(pp, "_numba_state", {"module": None})  # as if numba failed to import
    monkeypatch.setattr(pp, "NUMBA_MERGE", None)
    assert all(torch.equal(a, b) for a, b in zip(reference, fuse(det, win), strict=True))
    monkeypatch.setattr(pp, "NUMBA_MERGE", True)
    with pytest.raises(ImportError):
        fuse(det, win)


@pytest.mark.torch_merge_only
@pytest.mark.parametrize(
    ("error", "warns"),
    [
        (ModuleNotFoundError("No module named 'numba'", name="numba"), False),
        (ImportError("Numba needs NumPy 2.0 or less. Got NumPy 2.5."), True),
        (ModuleNotFoundError("No module named 'llvmlite'", name="llvmlite"), True),
    ],
)
def test_numba_import_failure_warns_only_when_installed(monkeypatch, error, warns):
    import easi.postprocess as pp

    real_import = builtins.__import__

    def failing_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "easi" and "_numba_merge" in (fromlist or ()):
            raise error
        return real_import(name, globals, locals, fromlist, level)

    det, win = _random_frame(50, "cpu")
    monkeypatch.setattr(builtins, "__import__", failing_import)
    monkeypatch.setattr(pp, "NUMBA_MERGE", None)
    monkeypatch.setattr(pp, "_numba_state", {})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fuse(det, win)
        fuse(det, win)
    messages = [str(w.message) for w in caught if "Numba" in str(w.message)]
    assert len(messages) == (1 if warns else 0)
    assert all(str(error) in m and "pip install -U numba" in m for m in messages)
    monkeypatch.setattr(pp, "NUMBA_MERGE", True)
    with pytest.raises(ImportError) as raised:
        fuse(det, win)
    assert raised.value.__cause__ is error


@pytest.mark.torch_merge_only
def test_merge_falls_back_to_torch_when_the_first_numba_call_fails(monkeypatch):
    import types

    import easi.postprocess as pp

    def broken(*args, **kwargs):
        raise RuntimeError("compilation failed")

    det, win = _random_frame(50, "cpu")
    monkeypatch.setattr(pp, "NUMBA_MERGE", False)
    reference = fuse(det, win)
    state = {"module": types.SimpleNamespace(fuse=broken)}
    monkeypatch.setattr(pp, "_numba_state", state)
    monkeypatch.setattr(pp, "NUMBA_MERGE", None)
    with pytest.warns(UserWarning, match="Numba merge failed"):
        out = fuse(det, win)
    assert all(torch.equal(a, b) for a, b in zip(reference, out, strict=True))
    assert state["module"] is None  # torch from now on


@pytest.mark.torch_merge_only
def test_prepare_numba_merge_loads_the_kernels_once(monkeypatch):
    import easi.postprocess as pp

    monkeypatch.setattr(pp, "_numba_state", {})
    monkeypatch.setattr(pp, "NUMBA_MERGE", False)
    assert pp.prepare_numba_merge() is False
    assert pp._numba_state == {}  # switched off: numba is not even imported
    _need_numba()
    monkeypatch.setattr(pp, "NUMBA_MERGE", None)
    assert pp.prepare_numba_merge() is True
    assert pp._numba_state["checked"]
    assert pp.prepare_numba_merge() is True  # second call: nothing left to do


@pytest.mark.torch_merge_only
def test_prepare_numba_merge_falls_back_to_torch(monkeypatch):
    import types

    import easi.postprocess as pp

    def broken(*args, **kwargs):
        raise RuntimeError("compilation failed")

    monkeypatch.setattr(pp, "_numba_state", {"module": None})  # numba missing
    monkeypatch.setattr(pp, "NUMBA_MERGE", None)
    assert pp.prepare_numba_merge() is False
    state = {"module": types.SimpleNamespace(fuse=broken)}
    monkeypatch.setattr(pp, "_numba_state", state)
    with pytest.warns(UserWarning, match="Numba merge failed"):
        assert pp.prepare_numba_merge() is False
    assert state["module"] is None


@pytest.mark.torch_merge_only
@pytest.mark.parametrize(
    ("postprocess_device", "prepares"),
    [("auto", True), ("cpu", True), (torch.device("cpu"), True), (None, False), ("meta", False)],
)
def test_easi_prepares_the_numba_merge_for_cpu_fusion(monkeypatch, postprocess_device, prepares):
    import easi.core

    calls = []
    monkeypatch.setattr(easi.core, "prepare_numba_merge", lambda: calls.append(1))
    easi.core.EASI(postprocess_device=postprocess_device)
    assert bool(calls) is prepares


class _FakeCudart:
    def __init__(self, register_error=0, unregister_error=0):
        self.register_error, self.unregister_error = register_error, unregister_error
        self.calls = []

    def cudaHostRegister(self, ptr, size, flags):  # noqa: N802 (CUDA's name)
        self.calls.append(("register", ptr, size))
        return self.register_error

    def cudaHostUnregister(self, ptr):  # noqa: N802
        self.calls.append(("unregister", ptr))
        return self.unregister_error


@pytest.mark.parametrize("register_error", [0, 712])
def test_registered_upload_unlocks_the_frame_and_falls_back_on_any_failure(
    monkeypatch, register_error
):
    """Every registration is undone (also when the copy fails) and any failure
    returns None, so _upload takes the plain copy; a refused registration is never undone."""
    import numpy as np

    import easi.image

    fake = _FakeCudart(register_error)
    monkeypatch.setattr(torch.cuda, "cudart", lambda: fake)
    cleared = []
    monkeypatch.setattr(easi.image, "_clear_cuda_error", cleared.append)
    frame = torch.from_numpy(np.zeros((40, 50, 3), dtype=np.uint8))

    def no_device(*args, **kwargs):
        raise RuntimeError("the copy fails after a successful registration")

    monkeypatch.setattr(torch, "empty", no_device)
    assert easi.image._upload_registered(frame, torch.device("cuda")) is None
    if register_error:
        assert fake.calls == [("register", frame.data_ptr(), frame.nbytes)]
        assert len(cleared) == 1
    else:
        assert fake.calls == [("register", frame.data_ptr(), frame.nbytes),
                              ("unregister", frame.data_ptr())]  # fmt: skip
        assert not cleared
    assert easi.image._register_lock.acquire(blocking=False)  # released
    easi.image._register_lock.release()


def test_registered_upload_is_off_by_default_and_never_taken_off_cuda(monkeypatch):
    import numpy as np

    import easi.image
    from easi import load_image

    assert easi.image.REGISTERED_UPLOAD is False  # until a run measures it end to end
    monkeypatch.setattr(easi.image, "REGISTERED_UPLOAD", True)
    monkeypatch.setattr(easi.image, "REGISTERED_UPLOAD_MIN_BYTES", 0)
    monkeypatch.setattr(easi.image, "_upload_registered",
                        lambda *a: pytest.fail("registered off CUDA"))  # fmt: skip
    frame = np.arange(60, dtype=np.uint8).reshape(4, 5, 3)
    assert torch.equal(load_image(frame, "cpu"), torch.from_numpy(frame).permute(2, 0, 1))


def test_fuse_empty_detections_with_empty_windows(device):
    det, _ = oracle_detections([], (512, 512), device=device)
    empty_win = torch.empty((0, 4), dtype=torch.int64, device=device)
    for mode in ("seam_wbf", "seam_nms", "wbf", "nms"):
        boxes, scores, labels = fuse(det, empty_win, mode=mode)
        assert boxes.shape == (0, 4) and scores.shape == (0,) and labels.shape == (0,)
    with pytest.raises(ValueError, match="edge_cleanup"):
        fuse(det, empty_win, edge_cleanup="bogus")
    with pytest.raises(ValueError, match="whole_view_gate"):
        fuse(det, empty_win, whole_view_gate="bogus")


def test_fuse_rejects_out_of_range_tile_ids_on_cpu():
    win = torch.tensor([[0, 0, 100, 100]], dtype=torch.int64)
    for bad_tile in (-2, 1):
        det = CanvasDetections(
            torch.tensor([[10.0, 10.0, 50.0, 50.0]]),
            torch.tensor([0.9]),
            torch.tensor([0]),
            torch.tensor([bad_tile]),
            torch.tensor([[False, False, False, False]]),
        )
        with pytest.raises(ValueError, match="tile_ids"):
            fuse(det, win)
    with pytest.raises(ValueError, match="windows must not be empty"):
        fuse(
            CanvasDetections(
                torch.tensor([[10.0, 10.0, 50.0, 50.0]]),
                torch.tensor([0.9]),
                torch.tensor([0]),
                torch.tensor([0]),
                torch.tensor([[False, False, False, False]]),
            ),
            torch.empty((0, 4), dtype=torch.int64),
        )


@pytest.mark.parametrize("mode", ["seam_wbf", "seam_nms", "wbf", "nms"])
def test_fuse_invariants_across_all_modes(device, mode):
    g = torch.Generator().manual_seed(42)
    windows = windows_to_tensor(calculate_slice_grid(1024, 600, 512, 512, 0.2, 0.2), device=device)
    preds = []
    for _ in range(windows.shape[0]):
        n = 15
        xy = torch.rand(n, 2, generator=g).to(device) * 450
        wh = torch.rand(n, 2, generator=g).to(device) * 60 + 2
        boxes = torch.cat([xy, xy + wh], dim=1)
        scores = torch.rand(n, generator=g).to(device) * 0.9 + 0.1
        labels = torch.randint(0, 4, (n,), generator=g).to(device)
        preds.append((boxes, scores, labels))
    det = to_canvas(preds, windows, (1024, 600))
    boxes, scores, labels = fuse(det, windows, mode=mode)
    assert torch.isfinite(boxes).all() and torch.isfinite(scores).all()
    assert (boxes[:, 2] > boxes[:, 0]).all() and (boxes[:, 3] > boxes[:, 1]).all()
    assert (boxes[:, 0] >= -1e-4).all() and (boxes[:, 1] >= -1e-4).all()
    assert (boxes[:, 2] <= 1024 + 1e-4).all() and (boxes[:, 3] <= 600 + 1e-4).all()
    assert (scores >= 0).all() and (scores <= 1.0 + 1e-5).all()
    assert labels.dtype == torch.int64

    # Permuting input detections preserves count and sorted box set.
    perm = torch.randperm(det.boxes.shape[0], generator=g).to(device)
    p_det = CanvasDetections(*(f[perm] for f in det))
    p_boxes, p_scores, _ = fuse(p_det, windows, mode=mode)
    assert p_boxes.shape == boxes.shape
    torch.testing.assert_close(
        boxes.cpu()[boxes[:, 0].cpu().argsort()],
        p_boxes.cpu()[p_boxes[:, 0].cpu().argsort()],
        atol=1e-4,
        rtol=1e-4,
    )
