"""Load images from paths, PIL, NumPy or tensors into a ``[3, H, W]`` tensor on a device."""

from __future__ import annotations

import contextlib
import ctypes
import struct
import threading
from pathlib import Path
from typing import Any

import torch
import torchvision.io as tvio

_JPEG_MAGIC = [0xFF, 0xD8]  # first two bytes of every JPEG file
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
# Ceiling on decoded image pixels from file paths to prevent decompression-bomb OOMs
# (~1.5 GB uint8 RGB; 15x larger than 8K). Set to None to disable.
MAX_IMAGE_PIXELS: int | None = 512_000_000
# Internal pinned/registered staging switches (off by default; slower without async prefetch).
PINNED_UPLOAD = False
PINNED_UPLOAD_MIN_BYTES = 4 << 20
_staging = threading.local()
REGISTERED_UPLOAD = False
REGISTERED_UPLOAD_MIN_BYTES = 16 << 20
_register_lock = threading.Lock()
_frame_buffers: dict[int, FrameBufferRegistration] = {}
_CUDA_HOST_REGISTER_PORTABLE = 1


def default_device() -> torch.device:
    """CUDA if available, else Apple MPS, else CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _normalize_channels(tensor: torch.Tensor, channel_dim: int) -> torch.Tensor:
    channels = tensor.shape[channel_dim]
    if channels == 1:
        sizes = [-1] * tensor.ndim
        sizes[channel_dim] = 3
        return tensor.expand(*sizes)
    if channels in (3, 4):
        return tensor.narrow(channel_dim, 0, 3)
    raise ValueError(f"expected 1, 3 or 4 channels, got shape {tuple(tensor.shape)}")


def _from_hwc(array: torch.Tensor) -> torch.Tensor:
    if array.ndim == 2:
        array = array[..., None]
    elif array.ndim != 3:
        raise ValueError(f"expected an HxW or HxWxC image, got shape {tuple(array.shape)}")
    return _normalize_channels(array, 2).permute(2, 0, 1)


def load_image(image: Any, device: torch.device | str | None = None) -> torch.Tensor:
    """Load a file path, PIL image, HWC NumPy array, or tensor as an RGB ``[3, H, W]`` tensor."""
    device = torch.device(device) if device is not None else default_device()
    if isinstance(image, torch.Tensor):
        return _from_tensor(image, device)
    if isinstance(image, (str, Path)):
        return _from_file(image, device)
    if type(image).__module__.startswith("PIL."):
        import numpy as np

        image = np.array(image.convert("RGB"))
    if type(image).__module__ == "numpy":
        return _from_numpy(image, device)
    raise TypeError(f"unsupported image type {type(image).__name__}")


def _upload(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Move ``tensor`` to ``device``, using pinned/registered host memory when enabled."""
    nbytes = tensor.numel() * tensor.element_size()
    if _frame_buffers and device.type == "cuda" and tensor.device.type == "cpu":
        registration = _registration_for(tensor, nbytes)
        if registration is not None:
            out = registration._upload(tensor, device)
            if out is not None:
                return out
    if (
        REGISTERED_UPLOAD
        and device.type == "cuda"
        and tensor.device.type == "cpu"
        and nbytes >= REGISTERED_UPLOAD_MIN_BYTES
        and tensor.is_contiguous()
    ):
        out = _upload_registered(tensor, device)
        if out is not None:
            return out
    if (
        not PINNED_UPLOAD
        or device.type != "cuda"
        or tensor.device.type != "cpu"
        or nbytes < PINNED_UPLOAD_MIN_BYTES
        or not tensor.is_contiguous()
    ):
        return tensor.to(device)
    try:
        buffer = getattr(_staging, "buffer", None)
        if buffer is None or buffer.numel() < nbytes:
            _staging.buffer = buffer = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
            _staging.event = None
        if _staging.event is not None:
            _staging.event.synchronize()  # the last copy out of the buffer has finished
        staged = buffer[:nbytes].view(tensor.dtype).view(tensor.shape)
        staged.copy_(tensor)
        out = torch.empty(tensor.shape, dtype=tensor.dtype, device=device)
        out.copy_(staged, non_blocking=True)
        _staging.event = torch.cuda.Event()
        _staging.event.record(torch.cuda.current_stream(device))
        return out
    except RuntimeError:  # pinning can fail (e.g. memory limits); the plain copy always works
        _staging.buffer = None
        return tensor.to(device)


def _upload_registered(tensor: torch.Tensor, device: torch.device) -> torch.Tensor | None:
    """``tensor`` (contiguous, on the CPU) copied to CUDA ``device`` from its own memory,
    page-locked for the copy (``REGISTERED_UPLOAD``). Returns when the copy has finished, so
    the caller may reuse the array at once, as after ``.to()``. ``None`` (take the plain copy)
    when another thread is registering, the memory is already pinned, or CUDA refuses."""
    if not _register_lock.acquire(blocking=False):
        return None
    try:
        cudart = torch.cuda.cudart()
        ptr = tensor.data_ptr()
        if int(cudart.cudaHostRegister(ptr, tensor.numel() * tensor.element_size(), 0)) != 0:
            _clear_cuda_error(device)  # e.g. already pinned or registered elsewhere
            return None
        try:
            out = torch.empty(tensor.shape, dtype=tensor.dtype, device=device)
            out.copy_(tensor, non_blocking=True)
            # The memory is unlocked below and the caller may overwrite it: wait for the DMA
            torch.cuda.current_stream(device).synchronize()
            return out
        except RuntimeError:
            return None
        finally:
            if int(cudart.cudaHostUnregister(ptr)) != 0:
                _clear_cuda_error(device)
    except (RuntimeError, AttributeError):  # no usable CUDA runtime: the plain copy reports it
        return None
    finally:
        _register_lock.release()


class FrameBufferRegistration:
    """Handle for a host buffer page-locked by :func:`register_frame_buffer`."""

    def __init__(self, buffer: Any, tensor: torch.Tensor | None, reason: str | None) -> None:
        self._buffer = buffer  # keeps the memory alive while it is registered
        self._tensor = tensor
        self._lock = threading.Lock()  # an upload in flight finishes before unregister
        self.registered = reason is None
        self.reason = reason
        self.start = tensor.data_ptr() if tensor is not None else 0
        self.nbytes = tensor.numel() * tensor.element_size() if tensor is not None else 0
        self.device: torch.device | None = None

    def __repr__(self) -> str:
        state = "registered" if self.registered else f"not registered: {self.reason}"
        return f"FrameBufferRegistration({self.nbytes} bytes, {state})"

    def __enter__(self) -> FrameBufferRegistration:
        return self

    def __exit__(self, *exc: object) -> None:
        self.unregister()

    def unregister(self) -> None:
        """Unlock the buffer (idempotent). Uploads from it take the plain copy afterwards."""
        with self._lock:
            if not self.registered:
                return
            self.registered = False
            self.reason = "unregistered"
            with _register_lock:
                _frame_buffers.pop(self.start, None)
            try:
                if int(torch.cuda.cudart().cudaHostUnregister(self.start)) != 0:
                    _clear_cuda_error(self.device or torch.device("cuda"))
            except (RuntimeError, AttributeError):
                pass
            self._buffer = self._tensor = None

    def _upload(self, tensor: torch.Tensor, device: torch.device) -> torch.Tensor | None:
        """``tensor`` (inside this buffer) copied to ``device`` by DMA; returns once the copy
        has finished, so the caller may overwrite the buffer at once. ``None`` on failure."""
        with self._lock:
            if not self.registered:
                return None
            try:
                out = torch.empty(tensor.shape, dtype=tensor.dtype, device=device)
                out.copy_(tensor, non_blocking=True)
                done = torch.cuda.Event()
                done.record(torch.cuda.current_stream(device))
                done.synchronize()
                return out
            except RuntimeError:
                return None


def _clear_staging() -> None:
    """Release any thread-local pinned staging buffer held by the current thread."""
    _staging.buffer = None
    _staging.event = None


def _registration_for(tensor: torch.Tensor, nbytes: int) -> FrameBufferRegistration | None:
    """The registration whose buffer holds all of ``tensor``'s bytes (contiguous only)."""
    if not tensor.is_contiguous() or nbytes == 0:
        return None
    start = tensor.data_ptr()
    with _register_lock:
        registrations = list(_frame_buffers.values())
    for registration in registrations:
        if (
            registration.start <= start
            and start + nbytes <= registration.start + registration.nbytes
        ):
            return registration
    return None


def register_frame_buffer(
    buffer: Any, device: torch.device | str | None = None
) -> FrameBufferRegistration:
    """Page-lock a contiguous writeable NumPy array or CPU tensor for faster CUDA uploads."""
    if isinstance(buffer, torch.Tensor):
        tensor = buffer
        if tensor.device.type != "cpu":
            return FrameBufferRegistration(None, None, f"not a host buffer ({tensor.device})")
    elif type(buffer).__module__ == "numpy":
        if not buffer.flags.c_contiguous:
            return FrameBufferRegistration(None, None, "not C-contiguous")
        if not buffer.flags.writeable:  # load_image copies read-only arrays: never used
            return FrameBufferRegistration(None, None, "read-only (load_image copies it)")
        tensor = torch.from_numpy(buffer)
    else:
        raise TypeError(f"expected a NumPy array or a CPU tensor, got {type(buffer).__name__}")
    if not tensor.is_contiguous():
        return FrameBufferRegistration(None, None, "not contiguous")
    if tensor.numel() == 0:
        return FrameBufferRegistration(None, None, "empty")
    if not torch.cuda.is_available():
        return FrameBufferRegistration(None, None, "CUDA is not available")
    if tensor.is_pinned():
        return FrameBufferRegistration(None, None, "already page-locked")
    target = torch.device(device) if device is not None else torch.device("cuda")
    if target.type != "cuda":
        return FrameBufferRegistration(None, None, f"device {target} is not CUDA")
    registration = FrameBufferRegistration(buffer, tensor, None)
    start, end = registration.start, registration.start + registration.nbytes
    with _register_lock:
        for other in _frame_buffers.values():
            if start < other.start + other.nbytes and other.start < end:
                return FrameBufferRegistration(None, None, "overlaps a registered buffer")
        try:
            with torch.cuda.device(target):
                error = int(torch.cuda.cudart().cudaHostRegister(
                    start, registration.nbytes, _CUDA_HOST_REGISTER_PORTABLE))  # fmt: skip
        except (RuntimeError, AttributeError) as exc:  # no usable runtime binding (e.g. ROCm)
            return FrameBufferRegistration(None, None, f"CUDA refused: {exc}")
        if error != 0:
            _clear_cuda_error(target)
            return FrameBufferRegistration(None, None, f"CUDA refused (error {error})")
        registration.device = target
        _frame_buffers[start] = registration
    return registration


def _clear_cuda_error(device: torch.device) -> None:
    """Consume CUDA's last-error state after a failed cudart call. The runtime keeps it until
    someone reads it, and PyTorch reads it after its next kernel launch, which would then
    raise for this unrelated failure: launch a tiny kernel here and drop its error."""
    with contextlib.suppress(RuntimeError):
        torch.zeros(1, device=device)


def _from_tensor(image: torch.Tensor, device: torch.device) -> torch.Tensor:
    if image.ndim == 4 and image.shape[0] == 1:
        image = image[0]
    if image.ndim != 3:
        raise ValueError(f"expected a [C, H, W] tensor, got shape {tuple(image.shape)}")
    return _upload(_normalize_channels(image, 0), device)


def _peek_image_size(data: torch.Tensor) -> tuple[int, int] | None:
    """Return ``(width, height)`` from a PNG or JPEG header without decoding pixel data."""
    if data.numel() == 0:
        return None
    # A view of the file's bytes without a copy and without PyTorch's NumPy bridge, which is
    # missing in some installs. Valid while ``data`` is alive.
    raw = (ctypes.c_ubyte * data.numel()).from_address(data.data_ptr())
    head = memoryview(raw).cast("B")
    if len(head) >= 24 and head[:8] == _PNG_MAGIC:
        w, h = struct.unpack_from(">II", head, 16)
        return w, h
    if len(head) >= 4 and head[0] == 0xFF and head[1] == 0xD8:
        i = 2
        while i < len(head):
            # libjpeg skips stray bytes up to the next marker, so do the same
            while i < len(head) and head[i] != 0xFF:
                i += 1
            while i < len(head) and head[i] == 0xFF:
                i += 1
            if i >= len(head):
                break
            marker = head[i]
            i += 1
            if marker in (0x00, 0x01) or 0xD0 <= marker <= 0xD8:
                continue
            if marker in (0xD9, 0xDA) or i + 2 > len(head):
                break
            seg_len = struct.unpack_from(">H", head, i)[0]
            if seg_len < 2 or i + seg_len > len(head):
                break
            if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB,
                          0xCD, 0xCE, 0xCF) and seg_len >= 7:  # fmt: skip
                h, w = struct.unpack_from(">HH", head, i + 3)
                return w, h
            i += seg_len
    return None


def _check_pixel_limit(width: int, height: int) -> None:
    if MAX_IMAGE_PIXELS is not None and width * height > MAX_IMAGE_PIXELS:
        raise ValueError(
            f"image dimensions {width}x{height} ({width * height} pixels) exceed "
            f"MAX_IMAGE_PIXELS ({MAX_IMAGE_PIXELS}); set easi.image.MAX_IMAGE_PIXELS = None "
            "to disable"
        )


def _from_file(path: str | Path, device: torch.device) -> torch.Tensor:
    """Decode an image file; JPEGs on the GPU when ``device`` is CUDA."""
    data = tvio.read_file(str(path))
    if MAX_IMAGE_PIXELS is not None:
        size = _peek_image_size(data)
        if size is not None:
            _check_pixel_limit(*size)
    if device.type == "cuda" and data[:2].tolist() == _JPEG_MAGIC:
        try:
            decoded = tvio.decode_jpeg(data, mode=tvio.ImageReadMode.RGB, device=device)
            _check_pixel_limit(decoded.shape[2], decoded.shape[1])
            return decoded
        except RuntimeError:
            pass  # e.g. progressive or CMYK JPEG; fall back to CPU decode
    decoded = tvio.decode_image(data, mode=tvio.ImageReadMode.RGB)
    _check_pixel_limit(decoded.shape[2], decoded.shape[1])
    return _upload(decoded, device)


def _from_numpy(array: Any, device: torch.device) -> torch.Tensor:
    import numpy as np

    if not array.flags.writeable:
        array = array.copy()  # torch cannot wrap read-only memory
    # Upload the array as it is (HWC, contiguous) and reorder to CHW on the device: views only.
    return _from_hwc(_upload(torch.from_numpy(np.ascontiguousarray(array)), device))
