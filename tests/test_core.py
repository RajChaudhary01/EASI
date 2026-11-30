from __future__ import annotations

import math

import pytest
import torch

from easi import EASI, Detections

from conftest import bright_region_detector


def _image(width, height, box, device, dtype=torch.float32):
    image = torch.zeros(3, height, width, device=device)
    x1, y1, x2, y2 = box
    image[:, y1:y2, x1:x2] = 1.0
    if dtype == torch.uint8:
        image = (image * 255).to(torch.uint8)
    return image


@pytest.mark.parametrize("dtype", [torch.float32, torch.uint8])
def test_predict_merges_object_cut_by_tiles(device, dtype):
    image = _image(1024, 600, (480, 100, 544, 160), device, dtype)
    det = EASI(slice_size=512, overlap_ratio=0.2, batch_size=4).predict(
        image, bright_region_detector
    )
    assert isinstance(det, Detections)
    assert det.image_size == (1024, 600)
    assert det.device.type == torch.device(device).type
    assert det.boxes.cpu().tolist() == [[480, 100, 544, 160]]


def test_predict_accepts_batched_single_image(device):
    image = _image(800, 800, (10, 10, 50, 50), device)[None]
    det = EASI(slice_size=512).predict(image, bright_region_detector)
    assert det.boxes.cpu().tolist() == [[10, 10, 50, 50]]


@pytest.mark.parametrize("channels", [1, 4])
def test_predict_rejects_other_channel_counts(channels):
    with pytest.raises(ValueError, match="expected"):
        EASI(slice_size=512).predict(torch.zeros(channels, 64, 64), bright_region_detector)


def test_rectangular_slices_and_overlap(device):
    image = _image(1200, 500, (590, 200, 650, 260), device)
    sahi = EASI(slice_size=(320, 256), overlap_ratio=(0.25, 0.1))
    assert (sahi.slice_width, sahi.slice_height) == (320, 256)
    assert sahi.predict(image, bright_region_detector).boxes.cpu().tolist() == [
        [590, 200, 650, 260]
    ]


def test_large_object_spanning_many_tiles(device):
    image = _image(2000, 1100, (100, 100, 1900, 1000), device)
    det = EASI(slice_size=512, overlap_ratio=0.2).predict(image, bright_region_detector)
    assert det.boxes.cpu().tolist() == [[100, 100, 1900, 1000]]


def test_full_frame_pass_box_is_scaled_back(device):
    image = _image(2048, 1024, (200, 100, 1800, 900), device)
    sahi = EASI(slice_size=512, full_frame_pass=True)
    full = sahi._full_frame(image, bright_region_detector)
    assert full.tile_ids.tolist() == [-1]
    assert not full.truncation.any()
    torch.testing.assert_close(
        full.boxes.cpu(), torch.tensor([[200.0, 100, 1800, 900]]), atol=8, rtol=0
    )
    det = sahi.predict(image, bright_region_detector)
    assert len(det) == 1
    torch.testing.assert_close(
        det.boxes.cpu(), torch.tensor([[200.0, 100, 1800, 900]]), atol=8, rtol=0
    )


def test_full_frame_pass_runs_eagerly_not_on_the_tiles_compiled_graph(device):
    class Adapter:
        compile = "auto"

        def __init__(self):
            self.seen = []  # (batch size, compile option during the call)

        def __call__(self, batch):
            self.seen.append((batch.shape[0], self.compile))
            return bright_region_detector(batch)

    adapter = Adapter()
    image = _image(2048, 1024, (200, 100, 1800, 900), device)
    EASI(slice_size=512, batch_size=8, full_frame_pass=True).predict(image, adapter)
    tiles = [option for n, option in adapter.seen[:-1]]
    assert tiles and all(option == "auto" for option in tiles)  # tiles keep the graph
    assert adapter.seen[-1] == (1, False)  # the full pass: one image, eager
    assert adapter.compile == "auto"


def test_full_frame_pass_skipped_for_single_tile(device):
    calls = []

    def detector(batch):
        calls.append(batch.shape)
        return bright_region_detector(batch)

    EASI(slice_size=512, full_frame_pass=True).predict(
        _image(300, 300, (1, 1, 9, 9), device), detector
    )
    assert len(calls) == 1


def test_detector_sees_float_tiles_in_requested_layout(device):
    seen = {}

    def detector(batch):
        seen["dtype"] = batch.dtype
        seen["channels_last"] = batch.is_contiguous(memory_format=torch.channels_last)
        seen["max"] = float(batch.max())
        return bright_region_detector(batch.float())

    image = _image(600, 600, (1, 1, 9, 9), device, torch.uint8)
    EASI(dtype=torch.float16, channels_last=True).predict(image, detector)
    assert seen == {"dtype": torch.float16, "channels_last": True, "max": 1.0}


def test_no_detections(device):
    det = EASI().predict(torch.zeros(3, 900, 900, device=device), bright_region_detector)
    assert len(det) == 0 and det.boxes.shape == (0, 4)


def test_wrong_detector_output_length_raises(device):
    with pytest.raises(ValueError, match="results for a batch"):
        EASI().predict(torch.zeros(3, 900, 900, device=device), lambda batch: [])


@pytest.mark.parametrize(
    "kwargs",
    [{"batch_size": 0}, {"fusion_mode": "bogus"}, {"slice_size": (1, 2, 3)}],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        EASI(**kwargs)


def test_invalid_image_shape():
    with pytest.raises(ValueError):
        EASI().predict(torch.zeros(2, 3, 64, 64), bright_region_detector)
    with pytest.raises(ValueError):
        EASI().predict(torch.zeros(64, 64), bright_region_detector)


def test_stage_timer_records_every_stage(device):
    from easi import StageTimer

    timer = StageTimer(device)
    image = _image(1024, 600, (480, 100, 544, 160), device)
    sahi = EASI(slice_size=512, batch_size=2, full_frame_pass=True)
    det = sahi.predict(image, bright_region_detector, timer=timer)
    totals = timer.totals_ms()
    assert list(totals) == ["prepare", "slice", "detect", "shift", "full_frame", "fuse"]
    assert all(v >= 0 for v in totals.values()) and totals["detect"] > 0
    assert len(det) == 1
    sahi.predict(image, bright_region_detector, timer=timer)  # accumulates
    assert timer.totals_ms()["detect"] > totals["detect"]
    timer.reset()
    assert timer.totals_ms() == {}


@pytest.mark.parametrize("postprocess_device", ["auto", None, "cpu"])
def test_postprocess_device_returns_on_image_device(device, postprocess_device):
    image = _image(1024, 600, (480, 100, 544, 160), device, torch.uint8)
    sahi = EASI(slice_size=512, postprocess_device=postprocess_device)
    det = sahi.predict(image, bright_region_detector)
    assert det.device.type == torch.device(device).type
    assert det.boxes.cpu().tolist() == [[480, 100, 544, 160]]
    dev = torch.device(device)
    if postprocess_device is None:
        expected_small = expected_large = dev.type
    elif postprocess_device == "cpu":
        expected_small = expected_large = "cpu"
    else:  # auto: CPU for few boxes (launch-bound on a GPU), device for crowded frames
        expected_small = "cpu"
        expected_large = "cpu" if dev.type == "mps" else dev.type
    many = EASI.CPU_FUSION_MAX_BOXES + 1
    assert sahi._postprocess_device(dev, 10).type == expected_small
    assert sahi._postprocess_device(dev, many).type == expected_large


def test_uint8_frame_is_not_converted_whole(device):
    seen = []

    def detector(batch):
        seen.append(batch.dtype)
        return bright_region_detector(batch)

    image = _image(1024, 600, (10, 10, 50, 50), device, torch.uint8)
    EASI(slice_size=512, full_frame_pass=True).predict(image, detector)
    assert image.dtype == torch.uint8  # caller's tensor untouched
    assert set(seen) == {torch.float32}


def test_full_frame_input_stays_in_unit_range():
    # Antialiased downscaling of saturated white areas overshoots 1.0 by a few float32 ULPs
    # on CPU/CUDA; the detector must still receive values in [0, 1].
    seen = []

    def detector(batch):
        seen.append(float(batch.max()))
        return bright_region_detector(batch)

    image = torch.zeros(3, 1824, 4000)
    image[:, :900, :] = 1.0  # saturated sky
    EASI(slice_size=640, full_frame_pass=True).predict(image, detector)
    assert max(seen) <= 1.0


def test_default_slice_size_is_640():
    sahi = EASI()
    assert (sahi.slice_width, sahi.slice_height) == (640, 640)


@pytest.mark.parametrize(
    ("tiles", "cap", "expected"),
    [(134, 16, 15), (134, 64, 45), (8, 16, 8), (16, 16, 16), (17, 16, 9), (40, 16, 14),
     (1, 16, 1), (5, 1, 1), (0, 16, 1)],
)  # fmt: skip
def test_even_batch_size_splits_tiles_into_equal_batches(tiles, cap, expected):
    from easi.core import even_batch_size

    size = even_batch_size(tiles, cap)
    assert size == expected
    assert size <= max(1, cap)
    if tiles:  # as few batches as the cap allows
        assert math.ceil(tiles / size) == math.ceil(tiles / cap)


def test_auto_batch_without_cuda_runs_full_batches_with_cap_8():
    from easi.grid import calculate_slice_grid

    sahi = EASI(slice_size=256, batch_size="auto")
    calls = []

    def detector(batch):
        calls.append(batch.shape[0])
        return bright_region_detector(batch)

    n = len(calculate_slice_grid(1100, 600, 256, 256, 0.2, 0.2))
    size = EASI.AUTO_BATCH_WITHOUT_CUDA
    sahi.predict(torch.zeros(3, 600, 1100), detector)
    assert calls == [size] * (n // size) + ([n % size] if n % size else [])  # short last batch
    sahi.predict(torch.zeros(3, 256, 256), detector)  # one tile
    assert calls[-1] == 1


def test_batching_never_changes_detections():
    image = _image(1920, 1080, (600, 300, 700, 380), "cpu", torch.uint8)
    image[:, 500:530, 1270:1300] = 255  # a second object
    results, calls = {}, {}
    for batch_size in (1, 8, "auto"):
        seen = calls[batch_size] = []

        def detector(batch, seen=seen):
            seen.append(batch.shape[0])
            return bright_region_detector(batch)

        det = EASI(slice_size=384, batch_size=batch_size).predict(image, detector)
        results[batch_size] = (det.boxes, det.scores, det.labels)
    # 28 tiles: a cap of 8 runs as 3 x 8 + 4, as "auto" does without CUDA; batch 1 is the
    # reference.
    assert calls[1] == [1] * 28
    assert calls[8] == calls["auto"] == [8, 8, 8, 4]
    assert len(results[1][0]) == 2
    for size in (8, "auto"):
        for a, b in zip(results[1], results[size], strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_eager_context_turns_compile_off_and_restores_it():
    from easi.core import _eager

    class Adapter:
        compile = "auto"

    adapter = Adapter()
    with _eager(adapter):
        assert adapter.compile is False
    assert adapter.compile == "auto"
    with _eager(lambda batch: batch):  # detectors without the option are left alone
        pass


def test_out_of_memory_batch_is_split_and_auto_size_remembered():
    from easi.grid import calculate_slice_grid

    sahi = EASI(slice_size=256, batch_size="auto")
    sizes = []

    def detector(batch):
        sizes.append(batch.shape[0])
        if batch.shape[0] > 2:
            raise torch.cuda.OutOfMemoryError("fake")
        return bright_region_detector(batch)

    image = _image(1100, 600, (480, 100, 544, 160), "cpu", torch.uint8)
    det = sahi.predict(image, detector)
    assert det.boxes.tolist() == [[480, 100, 544, 160]]
    first = min(8, len(calculate_slice_grid(1100, 600, 256, 256, 0.2, 0.2)))
    halvings = [first]
    while halvings[-1] > 2:
        halvings.append(halvings[-1] // 2)
    assert sizes[: len(halvings)] == halvings  # halved until a batch fits
    fits = halvings[-1]
    assert max(sizes[len(halvings) :]) <= fits  # later batches go straight to the size that fits
    assert set(sahi._auto_batch.values()) == {fits}


def test_out_of_memory_retry_runs_after_the_failed_call_is_released():
    """A failed call's tensors (its activations) live in its stack frames, which the exception's
    traceback keeps alive while the ``except`` block runs. A retry started inside the handler
    would run with them still allocated, so on a full GPU every smaller retry failed too (RTX
    3060, Faster R-CNN at 8K: six halvings, 11.6 GB still in use). The retry must
    only start once the failed attempt's memory is free."""
    import weakref

    class Activations:  # stands in for the GPU tensors of the failed forward pass
        pass

    failed: list[weakref.ref] = []
    alive_at_retry: list[bool] = []
    sahi = EASI(slice_size=256, batch_size=8)

    def detector(batch):
        alive_at_retry.append(any(ref() is not None for ref in failed))
        if batch.shape[0] > 2:
            activations = Activations()
            failed.append(weakref.ref(activations))
            raise torch.cuda.OutOfMemoryError("fake")
        return bright_region_detector(batch)

    image = _image(1100, 600, (480, 100, 544, 160), "cpu", torch.uint8)
    det = sahi.predict(image, detector)
    assert det.boxes.tolist() == [[480, 100, 544, 160]]
    assert len(failed) >= 2  # 8 -> 4 -> 2: two failed attempts before a batch fits
    assert not any(alive_at_retry), alive_at_retry


def test_batch_size_rejects_bad_values():
    for bad in (0, -1, "big", 2.5):
        with pytest.raises(ValueError):
            EASI(batch_size=bad)


def test_cpu_fusion_runs_single_threaded_and_restores_threads():
    import easi.postprocess as pp

    seen = []
    real = pp.fuse

    def spy(*args, **kwargs):
        seen.append(torch.get_num_threads())
        return real(*args, **kwargs)

    before = torch.get_num_threads()
    torch.set_num_threads(max(2, before))
    try:
        import easi.core as core

        original = core.fuse
        core.fuse = spy
        try:
            EASI(slice_size=256, postprocess_device="cpu").predict(
                _image(600, 400, (100, 100, 160, 160), "cpu"), bright_region_detector
            )
        finally:
            core.fuse = original
        assert seen == [1]
        assert torch.get_num_threads() == max(2, before)
    finally:
        torch.set_num_threads(before)


def _left_half_detector(batch: torch.Tensor):
    """Asymmetric toy detector: finds bright regions only in the left half of a tile."""
    half = batch.clone()
    half[..., batch.shape[-1] // 2 :] = 0
    return bright_region_detector(half)


def test_flip_tta_matches_plain_run_for_symmetric_detector(device):
    image = _image(1024, 600, (480, 100, 544, 160), device)
    plain = EASI(slice_size=512, batch_size=4).predict(image, bright_region_detector)
    tta = EASI(slice_size=512, batch_size=4, flip_tta=True).predict(image, bright_region_detector)
    assert tta.boxes.cpu().tolist() == plain.boxes.cpu().tolist()
    assert tta.scores.cpu().tolist() == plain.scores.cpu().tolist()


def test_flip_tta_maps_mirrored_boxes_back(device):
    # One tile; the object sits in the right half, so only the mirrored view sees it.
    image = _image(512, 512, (400, 50, 450, 90), device)
    plain = EASI(slice_size=512).predict(image, _left_half_detector)
    assert len(plain) == 0
    det = EASI(slice_size=512, flip_tta=True).predict(image, _left_half_detector)
    assert det.boxes.cpu().tolist() == [[400, 50, 450, 90]]
    assert det.scores.cpu().tolist() == [1.0]  # found by one view: keeps that view's score


def test_flip_tta_on_padded_edge_tile(device):
    # 700 px wide: the second tile is padded on the right; mirroring puts the pad on the left.
    image = _image(700, 300, (620, 40, 690, 80), device)
    det = EASI(slice_size=512, overlap_ratio=0.2, flip_tta=True).predict(
        image, bright_region_detector
    )
    assert det.boxes.cpu().tolist() == [[620, 40, 690, 80]]


def test_flip_tta_doubles_detector_calls_and_keeps_batch_shape(device):
    shapes = []

    def detector(batch):
        shapes.append(tuple(batch.shape))
        return bright_region_detector(batch)

    image = _image(1024, 600, (480, 100, 544, 160), device)
    EASI(slice_size=512, batch_size=4).predict(image, detector)
    plain, shapes[:] = list(shapes), []
    EASI(slice_size=512, batch_size=4, flip_tta=True).predict(image, detector)
    assert shapes == [s for s in plain for _ in range(2)]  # each batch, then its mirror


def test_import_loads_no_optional_dependency():
    """``import easi`` must not import Ultralytics (AGPL-3.0) or any other optional
    backend: users who never pick that adapter never load its code."""
    import subprocess
    import sys

    code = (
        "import sys, easi; "
        "loaded = [m for m in ('ultralytics', 'transformers', 'sahi', 'supervision') "
        "if m in sys.modules]; print(loaded); assert not loaded"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    ("edge_cleanup", "mode"),
    [(None, "balanced"), (True, "balanced"), (False, "off"), ("aggressive", "aggressive")],
)
def test_edge_cleanup_switch_reaches_fusion(monkeypatch, edge_cleanup, mode):
    import easi.core
    from easi.postprocess import fuse

    seen = {}

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return fuse(*args, **kwargs)

    monkeypatch.setattr(easi.core, "fuse", spy)
    image = _image(1024, 600, (480, 100, 544, 160), "cpu")
    kwargs = {} if edge_cleanup is None else {"edge_cleanup": edge_cleanup}
    EASI(slice_size=512, **kwargs).predict(image, bright_region_detector)
    assert seen["edge_cleanup"] == mode


def test_edge_cleanup_mode_is_checked_at_construction():
    with pytest.raises(ValueError, match="edge_cleanup"):
        EASI(edge_cleanup="bogus")


@pytest.mark.parametrize(
    ("kwargs", "gate", "fusion_tol"),
    [({}, "class", 2.0), ({"whole_view_gate": "any"}, "any", 2.0),
     ({"whole_view_gate": False}, "off", 2.0), ({"fusion_edge_tolerance": 5.0}, "class", 5.0)],
)  # fmt: skip
def test_whole_view_gate_and_fusion_tolerance_reach_fusion(monkeypatch, kwargs, gate, fusion_tol):
    import easi.core
    import easi.slicing
    from easi.postprocess import fuse

    seen, flags = {}, []
    real_to_canvas = easi.core.to_canvas

    def spy(*args, **kw):
        seen.update(kw, edge_tolerance=args[5])
        return fuse(*args, **kw)

    def spy_canvas(*args, **kw):
        flags.append(args[4] if len(args) > 4 else kw["edge_tolerance"])
        return real_to_canvas(*args, **kw)

    monkeypatch.setattr(easi.core, "fuse", spy)
    monkeypatch.setattr(easi.core, "to_canvas", spy_canvas)
    image = _image(1024, 600, (480, 100, 544, 160), "cpu")
    EASI(slice_size=512, **kwargs).predict(image, bright_region_detector)
    assert seen["whole_view_gate"] == gate
    assert seen["edge_tolerance"] == fusion_tol  # fusion steps
    assert set(flags) == {max(2.0, 0.02 * 512)}  # truncation flags keep 2% of the slice


def test_whole_view_gate_mode_is_checked_at_construction():
    with pytest.raises(ValueError, match="whole_view_gate"):
        EASI(whole_view_gate="bogus")


def test_even_batch_split_switch_gives_equal_batches(monkeypatch):
    """EVEN_BATCH_SPLIT forced off or on gives full or equal batches at any cap."""
    import easi.core

    image = _image(1920, 1080, (600, 300, 700, 380), "cpu", torch.uint8)
    calls = {}
    for even in (False, True):
        monkeypatch.setattr(easi.core, "EVEN_BATCH_SPLIT", even)
        seen = calls[even] = []

        def detector(batch, seen=seen):
            seen.append(batch.shape[0])
            return bright_region_detector(batch)

        EASI(slice_size=384, batch_size=8).predict(image, detector)
    assert calls[False] == [8, 8, 8, 4]
    assert calls[True] == [7] * 4


@pytest.mark.parametrize(
    ("batch_size", "expected"),
    [(8, [8, 8, 8, 4]), (16, [16, 12]), (32, [28]), (20, [20, 8])],
)
def test_even_split_is_on_by_default_only_from_batch_32(monkeypatch, batch_size, expected):
    """Default (EVEN_BATCH_SPLIT None): full batches below 32, equal batches from 32 up.
    A 1080p frame at 384 px tiles has 28 tiles; a cap of 32 with 135 tiles gives 5 x 27."""
    import easi.core

    assert easi.core.EVEN_BATCH_SPLIT is None
    image = _image(1920, 1080, (600, 300, 700, 380), "cpu", torch.uint8)
    seen = []

    def detector(batch):
        seen.append(batch.shape[0])
        return bright_region_detector(batch)

    EASI(slice_size=384, batch_size=batch_size).predict(image, detector)
    assert seen == expected
    assert easi.core._batch_for(135, 32) == 27  # 8K: 5 x 27 instead of 4 x 32 + 7
    assert easi.core._batch_for(135, 16) == 16
    monkeypatch.setattr(easi.core, "EVEN_BATCH_SPLIT", False)  # forced off (harness)
    assert easi.core._batch_for(135, 32) == 32


# --- full_frame_size: the accuracy-mode whole-image pass at its own size --------------------


@pytest.mark.parametrize(
    ("hw", "size", "stride", "expected"),
    [((1080, 1920), 1280, 32, (1280, 736)), ((600, 1000), 1280, 32, (1280, 768)),
     ((2000, 1500), 1280, 32, (960, 1280)), ((100, 4000), 1280, 32, (1280, 32)),
     ((1080, 1920), 1000, 32, (1024, 576))],
)  # fmt: skip
def test_shape_keeping_input(hw, size, stride, expected):
    from easi.core import _shape_keeping_input

    assert _shape_keeping_input(*hw, size, stride) == expected


@pytest.mark.parametrize("bad", [0, 16, True, 1.5, "1280"])
def test_full_frame_size_rejects_bad_values(bad):
    with pytest.raises(ValueError):
        EASI(full_frame_size=bad)


def test_full_frame_size_runs_a_shape_keeping_pass_and_scales_back(device):
    calls = []

    def detector(batch):
        calls.append(tuple(batch.shape))
        return bright_region_detector(batch)

    image = _image(1920, 1080, (200, 100, 1800, 900), device)
    det = EASI(slice_size=640, full_frame_size=1280).predict(image, detector)
    assert calls[-1] == (1, 3, 736, 1280)  # frame shape kept: longer side 1280, 720 -> 736
    assert all(shape[-2:] == (640, 640) for shape in calls[:-1])
    full = EASI(slice_size=640, full_frame_size=1280)._full_frame(image, bright_region_detector)
    assert full.tile_ids.tolist() == [-1] and not full.truncation.any()
    torch.testing.assert_close(
        full.boxes.cpu(), torch.tensor([[200.0, 100, 1800, 900]]), atol=3, rtol=0
    )
    assert len(det) == 1


def test_full_frame_size_also_runs_for_a_single_tile(device):
    calls = []

    def detector(batch):
        calls.append(tuple(batch.shape))
        return bright_region_detector(batch)

    EASI(slice_size=512, full_frame_size=1024).predict(
        _image(400, 300, (1, 1, 9, 9), device), detector
    )
    assert calls == [(1, 3, 512, 512), (1, 3, 768, 1024)]  # the tile, then the 2x pass


def test_full_frame_size_uses_and_reuses_the_detectors_sized_copy(device):
    made = []

    class Sized:
        stride = 64

        def __init__(self, size=None):
            self.size = size

        def __call__(self, batch):
            if self.size is not None:
                assert max(batch.shape[-2:]) == self.size
            return bright_region_detector(batch)

        def at_input_size(self, size):
            made.append(size)
            return Sized(size)

    detector = Sized()
    engine = EASI(slice_size=512, full_frame_size=1024)
    image = _image(1000, 700, (100, 100, 300, 300), device)
    for _ in range(3):
        engine.predict(image, detector)
    assert made == [1024]  # built once per detector and size


# --- zoom_size: selective zoom, crowded tiles run again at a larger input ----------------------


def _dots_detector(n=10, side=10.0, score=0.9, calls=None):
    """``n`` small boxes (``side`` px, in the input's pixels) in every patch with bright pixels."""

    def detector(batch):
        if calls is not None:
            calls.append(tuple(batch.shape))
        out = []
        for patch in batch:
            k = n if (patch[0] > 0.5).any() else 0
            x = torch.arange(k, device=batch.device, dtype=torch.float32) * 2 * side
            boxes = torch.stack([x, x, x + side, x + side], 1).reshape(-1, 4)
            out.append((boxes, torch.full((k,), score, device=batch.device),
                        torch.zeros(k, dtype=torch.long, device=batch.device)))  # fmt: skip
        return out

    return detector


@pytest.mark.parametrize(("arg", "bad"), [("zoom_size", 0), ("zoom_size", 16),
                                          ("zoom_size", True), ("zoom_size", 1280.0),
                                          ("zoom_min_boxes", 0), ("zoom_min_boxes", True),
                                          ("zoom_min_boxes", 2.5)])  # fmt: skip
def test_zoom_rejects_bad_values(arg, bad):
    with pytest.raises(ValueError):
        EASI(**{arg: bad})


def test_zoom_reruns_only_crowded_tiles_with_their_own_tile_ids(device):
    calls = []
    image = _image(1280, 640, (100, 100, 200, 200), device)  # bright only in the left tile
    engine = EASI(slice_size=640, overlap_ratio=0, zoom_size=1280)
    det, windows, _ = engine.predict_raw(image, _dots_detector(calls=calls))
    assert calls == [(2, 3, 640, 640), (1, 3, 1280, 1280)]  # plain callable: tile upscaled
    assert windows.shape[0] == 3 and torch.equal(windows[2], windows[0])
    zoomed = det.tile_ids == 2
    assert zoomed.sum() == 10 and (det.tile_ids[~zoomed] == 0).all()
    # 10 px boxes at the 2x input are 5 px in the image
    sides = det.boxes[zoomed, 2:] - det.boxes[zoomed, :2]
    torch.testing.assert_close(sides.cpu(), torch.full((10, 2), 5.0))
    assert len(engine.predict(image, _dots_detector())) > 0


@pytest.mark.parametrize(
    ("detector", "min_boxes"),
    [(_dots_detector(n=10), 11), (_dots_detector(n=10, score=0.29), 10),
     (_dots_detector(n=10, side=32.0), 10)],
)  # fmt: skip
def test_zoom_skips_tiles_without_enough_small_confident_boxes(device, detector, min_boxes):
    calls = []

    def counting(batch):
        calls.append(tuple(batch.shape))
        return detector(batch)

    image = _image(1280, 640, (100, 100, 200, 200), device)
    engine = EASI(slice_size=640, overlap_ratio=0, zoom_size=1280, zoom_min_boxes=min_boxes)
    det, windows, _ = engine.predict_raw(image, counting)
    plain, plain_windows, _ = EASI(slice_size=640, overlap_ratio=0).predict_raw(image, detector)
    assert calls == [(2, 3, 640, 640)]
    assert torch.equal(windows, plain_windows) and torch.equal(det.boxes, plain.boxes)


def test_zoom_uses_the_detectors_sized_copy_eagerly_and_once(device):
    made, compile_seen = [], []

    class Sized:
        def __init__(self, size=640):
            self.size, self.compile = size, True
            self.inner = _dots_detector()

        def __call__(self, batch):
            assert batch.shape[-1] == 640  # the adapter resizes itself: tiles stay 640
            if self.size != 640:
                compile_seen.append(self.compile)
            return self.inner(batch)

        def at_input_size(self, size):
            made.append(size)
            return Sized(size)

    detector = Sized()
    engine = EASI(slice_size=640, overlap_ratio=0, zoom_size=1280)
    image = _image(1280, 640, (100, 100, 200, 200), device)
    for _ in range(3):
        engine.predict(image, detector)
    assert made == [1280] and compile_seen == [False] * 3
    sized = engine._sized_detectors[detector][1280]
    assert sized.compile is True  # restored after each zoom call


def test_zoom_with_full_frame_size_and_flip_tta(device):
    calls = []
    image = _image(1280, 640, (100, 100, 200, 200), device)
    engine = EASI(slice_size=640, overlap_ratio=0, zoom_size=1280, full_frame_size=1280,
                  flip_tta=True)  # fmt: skip
    det, windows, _ = engine.predict_raw(image, _dots_detector(calls=calls))
    # tiles + mirrored tiles, the zoom pass (not mirrored), then the whole-image pass
    assert calls == [(2, 3, 640, 640), (2, 3, 640, 640), (1, 3, 1280, 1280), (1, 3, 640, 1280)]
    assert windows.shape[0] == 3 and (det.tile_ids == -1).any() and (det.tile_ids == 2).any()


class _FlatDetector:
    """bright_region_detector with a detect_flat that joins its per-tile output; counts
    which entry point EASI used."""

    def __init__(self):
        self.calls = {"call": 0, "flat": 0}

    def __call__(self, batch):
        self.calls["call"] += 1
        return bright_region_detector(batch)

    def detect_flat(self, batch):
        from easi.slicing import flatten_predictions

        self.calls["flat"] += 1
        return flatten_predictions(bright_region_detector(batch), batch.device)


@pytest.mark.parametrize("flip_tta", [False, True])
@pytest.mark.parametrize("oom_limit", [None, 3])
def test_flat_detector_output_gives_the_same_raw_and_fused_boxes(device, flip_tta, oom_limit):
    """A detector's detect_flat replaces __call__ + to_canvas, bit for bit,
    also with flip TTA and with batches split after an out-of-memory error."""
    image = torch.zeros(3, 900, 1500, device=device)
    image[:, 100:300, 450:560] = 1.0  # cut by a vertical seam
    image[:, 600:700, 50:120] = 1.0
    image[:, 380:620, 900:1100] = 1.0
    sahi = EASI(slice_size=512, batch_size=8, flip_tta=flip_tta)
    flat = _FlatDetector()
    plain = sahi.predict_raw(image, bright_region_detector)
    sahi._oom_limit = oom_limit
    got = sahi.predict_raw(image, flat)
    assert flat.calls["call"] == 0 and flat.calls["flat"] > 0
    for a, b in zip(plain[0], got[0], strict=True):
        assert torch.equal(a, b)
    fused = sahi.predict(image, flat)
    ref = sahi.predict(image, bright_region_detector)
    assert torch.equal(fused.boxes, ref.boxes) and torch.equal(fused.scores, ref.scores)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.bfloat16])
@pytest.mark.parametrize("channels_last", [False, True])
def test_fused_uint8_cast_is_bit_exact_and_keeps_the_layout(dtype, channels_last):
    """The CUDA branch's one-kernel cast (run here on the CPU) equals the two-step one."""
    from easi.core import _to_unit

    tiles = torch.arange(256, dtype=torch.uint8).repeat(2, 3, 4, 1)  # every value
    if channels_last:
        tiles = tiles.contiguous(memory_format=torch.channels_last)
    fused = torch.div(tiles, 255, out=torch.empty_like(tiles, dtype=dtype))
    assert torch.equal(fused, tiles.to(dtype).div_(255))
    assert fused.is_contiguous(memory_format=torch.channels_last) == channels_last
    assert torch.equal(_to_unit(tiles, dtype), fused)  # CPU: the two-step cast, same values


def _band_detector(batch):
    """Detect one box per separated horizontal band of bright pixels in each tile."""
    out = []
    for tile in batch:
        mask = tile[0] > 0.5
        row_on = mask.any(dim=1)
        boxes = []
        y = 0
        h = row_on.shape[0]
        while y < h:
            if row_on[y]:
                y2 = y + 1
                while y2 < h and row_on[y2]:
                    y2 += 1
                cols = mask[y:y2].any(dim=0).nonzero().squeeze(1)
                boxes.append([float(cols[0]), float(y), float(cols[-1] + 1), float(y2)])
                y = y2
            else:
                y += 1
        n = len(boxes)
        out.append((
            torch.tensor(boxes, dtype=torch.float32, device=batch.device).reshape(n, 4),
            torch.ones(n, dtype=torch.float32, device=batch.device),
            torch.zeros(n, dtype=torch.int64, device=batch.device),
        ))  # fmt: skip
    return out


@pytest.mark.parametrize("fusion_mode", ["seam_wbf", "seam_nms", "wbf", "nms"])
def test_multi_object_scene_across_fusion_modes(device, fusion_mode):
    expected = [
        [100.0, 20.0, 150.0, 70.0],
        [180.0, 120.0, 230.0, 180.0],
        [480.0, 240.0, 544.0, 300.0],
        [920.0, 500.0, 990.0, 570.0],
    ]
    image = torch.zeros(3, 600, 1024, device=device)
    for x1, y1, x2, y2 in expected:
        image[:, int(y1) : int(y2), int(x1) : int(x2)] = 1.0
    det = EASI(slice_size=512, overlap_ratio=0.2, fusion_mode=fusion_mode).predict(
        image, _band_detector
    )
    got = sorted(det.boxes.cpu().tolist())
    if fusion_mode in ("seam_wbf", "seam_nms"):
        assert got == sorted(expected)
    else:
        assert len(got) >= len(expected)
        for box in expected:
            assert box in got


@pytest.mark.parametrize("hw", [(1, 1), (37, 53)])
def test_tiny_and_1x1_images(device, hw):
    h, w = hw
    det = EASI(slice_size=640).predict(torch.zeros(3, h, w, device=device), bright_region_detector)
    assert len(det) == 0 and det.image_size == (w, h)
    assert det.boxes.shape == (0, 4) and det.device.type == torch.device(device).type


def test_bool_config_values_rejected():
    for kwargs in (
        {"batch_size": True},
        {"full_frame_size": True},
        {"zoom_size": True},
        {"zoom_min_boxes": True},
    ):
        with pytest.raises(ValueError):
            EASI(**kwargs)


def test_malformed_detector_outputs_are_rejected():
    image = torch.zeros(3, 128, 128)

    def bad_box_shape(batch):
        return [(torch.zeros((1, 3)), torch.ones(1), torch.zeros(1, dtype=torch.int64))] * len(
            batch
        )

    def mismatched_lengths(batch):
        return [(torch.zeros((2, 4)), torch.ones(1), torch.zeros(2, dtype=torch.int64))] * len(
            batch
        )

    with pytest.raises((ValueError, RuntimeError, IndexError)):
        EASI(slice_size=128).predict(image, bad_box_shape)
    with pytest.raises((ValueError, RuntimeError, IndexError)):
        EASI(slice_size=128).predict(image, mismatched_lengths)
