"""The direct CPU path undoes Ultralytics' one-thread default, and only that."""

import sys
import types

import pytest
import torch

from easi.adapters import ultralytics as adapter


@pytest.fixture
def one_thread(monkeypatch):
    """A fresh process as Ultralytics' import leaves it (a fake Ultralytics, so no extra needed)."""
    utils = types.SimpleNamespace(NUM_THREADS=3)
    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(utils=utils))
    monkeypatch.setitem(sys.modules, "ultralytics.utils", utils)
    monkeypatch.setattr(adapter, "_cpu_threads_checked", False)
    monkeypatch.setattr(adapter, "_USER_OMP_THREADS", None)
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield monkeypatch
    torch.set_num_threads(previous)


def test_raises_the_default_to_ultralytics_count(one_thread):
    adapter._undo_one_thread_default()
    assert torch.get_num_threads() == 3


def test_only_once_so_a_later_choice_stays(one_thread):
    adapter._undo_one_thread_default()
    torch.set_num_threads(1)
    adapter._undo_one_thread_default()
    assert torch.get_num_threads() == 1


def test_keeps_omp_num_threads_the_user_set(one_thread):
    one_thread.setattr(adapter, "_USER_OMP_THREADS", "1")
    adapter._undo_one_thread_default()
    assert torch.get_num_threads() == 1


def test_keeps_any_other_count(one_thread):
    torch.set_num_threads(2)
    adapter._undo_one_thread_default()
    assert torch.get_num_threads() == 2


def test_keeps_one_thread_not_set_through_the_environment(one_thread):
    one_thread.delenv("OMP_NUM_THREADS")
    adapter._undo_one_thread_default()
    assert torch.get_num_threads() == 1


@pytest.mark.parametrize("device, calls", [("cpu", 1), ("meta", 0)])
def test_only_the_cpu_path_asks(monkeypatch, device, calls):
    asked = []
    monkeypatch.setattr(adapter, "_undo_one_thread_default", lambda: asked.append(True))

    def stop(*args):
        raise RuntimeError("stop before the network")

    fake = types.SimpleNamespace(_exported=False, _network=stop)
    with pytest.raises(RuntimeError, match="stop"):
        adapter.UltralyticsAdapter._direct(fake, torch.empty(1, 3, 32, 32, device=device))
    assert len(asked) == calls
