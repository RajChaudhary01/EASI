"""The register-once upload, ``easi.register_frame_buffer``.

Runs without CUDA: the runtime is faked and the device copy replaced by a recorder. The real
copy only runs on a CUDA device."""

from __future__ import annotations

import contextlib

import pytest
import torch


class _FakeCudart:
    def __init__(self, register_error=0):
        self.register_error = register_error
        self.calls = []

    def cudaHostRegister(self, ptr, size, flags):  # noqa: N802 (CUDA's name)
        assert flags == 1  # cudaHostRegisterPortable
        self.calls.append(("register", ptr, size))
        return self.register_error

    def cudaHostUnregister(self, ptr):  # noqa: N802
        self.calls.append(("unregister", ptr))
        return 0


@pytest.fixture
def fake_cuda(monkeypatch):
    """CUDA 'available' with a fake runtime; uploads from a registered buffer are recorded
    instead of copied (no CUDA device needed)."""
    import easi.image

    fake = _FakeCudart()
    monkeypatch.setattr(torch.cuda, "cudart", lambda: fake)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device", lambda d: contextlib.nullcontext())
    cleared = []
    monkeypatch.setattr(easi.image, "_clear_cuda_error", cleared.append)
    uploads = []

    def upload(self, tensor, device):
        uploads.append((self, tensor.data_ptr(), tuple(tensor.shape)))
        return tensor.clone()  # stands in for the device copy

    monkeypatch.setattr(easi.image.FrameBufferRegistration, "_upload", upload)
    monkeypatch.setattr(easi.image, "_frame_buffers", {})
    fake.cleared, fake.uploads = cleared, uploads
    return fake


def test_register_frame_buffer_routes_uploads_from_the_buffer_until_unregistered(fake_cuda):
    """Register once: one registration (portable flag), every upload from inside the
    buffer (the whole frame or a contiguous part) takes it, others do not; unregister once."""
    import numpy as np

    import easi.image
    from easi import load_image, register_frame_buffer

    frame = np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3)
    reg = register_frame_buffer(frame)
    assert reg.registered and reg.reason is None
    assert fake_cuda.calls == [("register", frame.ctypes.data, frame.nbytes)]
    assert easi.image._frame_buffers == {frame.ctypes.data: reg}
    got = load_image(frame, "cuda")
    assert torch.equal(got, torch.from_numpy(frame).permute(2, 0, 1))
    load_image(frame[1:3], "cuda")  # rows 1-2: contiguous, inside the buffer
    other = torch.from_numpy(frame.copy())  # another array: not in the buffer
    assert easi.image._registration_for(other, other.nbytes) is None
    assert easi.image._registration_for(torch.from_numpy(frame)[:, ::2], 1) is None  # strided
    assert [(u[0], u[2]) for u in fake_cuda.uploads] == [(reg, (4, 5, 3)), (reg, (2, 5, 3))]
    reg.unregister()
    reg.unregister()  # idempotent
    assert fake_cuda.calls[1:] == [("unregister", frame.ctypes.data)]
    assert not reg.registered and easi.image._frame_buffers == {}
    assert reg._buffer is None  # the buffer is no longer kept alive


def test_register_frame_buffer_context_manager_and_refusals(fake_cuda):
    import numpy as np

    import easi.image
    from easi import register_frame_buffer

    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    with register_frame_buffer(frame) as reg:
        assert reg.registered
        part = register_frame_buffer(frame[2:])  # overlaps: refused before CUDA is asked
        assert not part.registered and "overlaps" in part.reason
        assert len(fake_cuda.calls) == 1
    assert fake_cuda.calls[-1] == ("unregister", frame.ctypes.data) and not reg.registered
    assert easi.image._frame_buffers == {}

    assert "contiguous" in register_frame_buffer(frame[:, ::2]).reason
    readonly = frame.copy()
    readonly.flags.writeable = False
    assert "read-only" in register_frame_buffer(readonly).reason
    assert "empty" in register_frame_buffer(np.zeros((0, 3), np.uint8)).reason
    assert "not CUDA" in register_frame_buffer(frame, "cpu").reason
    with pytest.raises(TypeError):
        register_frame_buffer([1, 2, 3])
    assert len(fake_cuda.calls) == 2  # none of these reached CUDA

    fake_cuda.register_error = 712  # e.g. already registered by someone else
    refused = register_frame_buffer(frame)
    assert not refused.registered and "712" in refused.reason
    assert len(fake_cuda.cleared) == 1 and easi.image._frame_buffers == {}
    refused.unregister()  # nothing to undo
    assert fake_cuda.calls[-1][0] == "register"


def test_register_frame_buffer_is_a_no_op_without_cuda(monkeypatch):
    import numpy as np

    import easi.image
    from easi import load_image, register_frame_buffer

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "cudart", lambda: pytest.fail("CUDA asked"))
    frame = np.arange(60, dtype=np.uint8).reshape(4, 5, 3)
    with register_frame_buffer(frame) as reg:
        assert not reg.registered and "not available" in reg.reason
        assert easi.image._frame_buffers == {}
        assert torch.equal(load_image(frame, "cpu"), torch.from_numpy(frame).permute(2, 0, 1))
    assert "not registered" in repr(reg)


def test_registered_buffer_upload_waits_and_falls_back_on_failure(monkeypatch):
    """A failed copy from a registered buffer returns None (plain copy) and frees the lock."""
    import numpy as np

    import easi.image

    frame = torch.from_numpy(np.zeros((4, 5, 3), dtype=np.uint8))
    reg = easi.image.FrameBufferRegistration(frame, frame, None)

    def no_device(*args, **kwargs):
        raise RuntimeError("no CUDA device")

    monkeypatch.setattr(torch, "empty", no_device)
    assert reg._upload(frame, torch.device("cuda")) is None
    assert reg._lock.acquire(blocking=False)
    reg._lock.release()
    reg.registered = False
    assert reg._upload(frame, torch.device("cuda")) is None  # unregistered: never copies


def test_clear_cache_releases_staging_buffer():
    import easi
    import easi.image

    easi.image._staging.buffer = torch.zeros(16, dtype=torch.uint8)
    easi.image._staging.event = object()
    easi.clear_cache()
    assert easi.image._staging.buffer is None
    assert easi.image._staging.event is None
