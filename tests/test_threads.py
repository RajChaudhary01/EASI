"""Several threads calling EASI at once (the claims in README "Threads and streams")."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from easi import EASI

from conftest import bright_region_detector

BOXES = [(480, 100, 544, 160), (100, 300, 700, 360), (30, 40, 90, 100), (900, 500, 990, 580)]


def _frame(box) -> torch.Tensor:
    image = torch.zeros(3, 640, 1024)
    x1, y1, x2, y2 = box
    image[:, y1:y2, x1:x2] = 1.0
    return image


def _run(easi: EASI, frames: list[torch.Tensor]) -> list[list[list[float]]]:
    return [easi.predict(f, bright_region_detector).boxes.tolist() for f in frames]


@pytest.fixture
def frames() -> list[torch.Tensor]:
    return [_frame(b) for b in BOXES] * 5


@pytest.fixture
def four_torch_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(4)  # fusion drops to one thread while it runs: the race to exercise
    yield
    torch.set_num_threads(previous)


def _make() -> EASI:
    return EASI(slice_size=512, overlap_ratio=0.2, batch_size=4)


def test_one_easi_per_thread_matches_sequential(frames, four_torch_threads):
    expected = _run(_make(), frames)
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda _: _run(_make(), frames), range(4)))
    assert all(r == expected for r in results)
    assert torch.get_num_threads() == 4  # the caller's thread setting survives


def test_one_shared_easi_with_a_stateless_detector(frames, four_torch_threads):
    expected = _run(_make(), frames)
    shared = _make()
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda _: _run(shared, frames), range(4)))
    assert all(r == expected for r in results)
    assert torch.get_num_threads() == 4


def test_concurrent_predict_and_clear_cache(frames):
    import threading

    import easi

    expected = [b for b in BOXES]
    errors = []
    barrier = threading.Barrier(5)

    def worker(idx):
        try:
            barrier.wait(timeout=5)
            for k in range(4):
                frame = frames[(idx + k) % len(BOXES)]
                det = easi.predict(frame, bright_region_detector, slice_size=512, device="cpu")
                assert det.boxes.tolist() == [list(expected[(idx + k) % len(BOXES)])]
        except Exception as exc:  # pragma: no cover - test failure diagnostic
            errors.append(exc)

    def clearer():
        try:
            barrier.wait(timeout=5)
            for _ in range(10):
                easi.clear_cache()
        except Exception as exc:  # pragma: no cover - test failure diagnostic
            errors.append(exc)

    with ThreadPoolExecutor(5) as pool:
        futs = [pool.submit(worker, i) for i in range(4)]
        futs.append(pool.submit(clearer))
        for f in futs:
            f.result()
    assert not errors
    easi.clear_cache()
