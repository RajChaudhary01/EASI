"""Per-stage timing for :meth:`EASI.predict`."""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager

import torch


def synchronize(device: torch.device) -> None:
    """Wait for all queued work on ``device``."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


class StageTimer:
    """Accumulates time per named stage across one or more ``predict`` calls.

    On CUDA, stages are bracketed with CUDA events. That adds no host syncs, so the
    measured run behaves like an untimed one; :meth:`totals_ms` syncs once at the end.
    Elsewhere, each stage synchronizes the device before and after and uses wall time,
    which serializes the pipeline slightly.

    Example::

        timer = StageTimer(image.device)
        engine.predict(image, detector, timer=timer)
        timer.totals_ms()  # {"slice": 1.2, "detect": 30.5, "shift": 0.4, "fuse": 2.1}
    """

    def __init__(self, device: torch.device | str) -> None:
        self.device = torch.device(device)
        self._events: dict[str, list[tuple[torch.cuda.Event, torch.cuda.Event]]] = defaultdict(list)
        self._seconds: dict[str, float] = defaultdict(float)

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        if self.device.type == "cuda":
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            yield
            end.record()
            self._events[name].append((start, end))
        else:
            synchronize(self.device)
            begin = time.perf_counter()
            yield
            synchronize(self.device)
            self._seconds[name] += time.perf_counter() - begin

    def totals_ms(self) -> dict[str, float]:
        """Milliseconds per stage, in first-seen order."""
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            return {
                name: sum(s.elapsed_time(e) for s, e in pairs)
                for name, pairs in self._events.items()
            }
        return {name: seconds * 1000 for name, seconds in self._seconds.items()}

    def reset(self) -> None:
        self._events.clear()
        self._seconds.clear()
