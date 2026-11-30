# Threads and streams

The simple rule is **one detector and one `EASI` per thread.** The rest of this page explains
why, and what is safe to share.

```python
import threading

from easi import EASI, UltralyticsAdapter


def worker(frames):
    detector = UltralyticsAdapter("yolo11n.pt", conf=0.25)  # this thread's own network
    engine = EASI(slice_size=640, overlap_ratio=0.2)
    for frame in frames:
        det = engine.predict(frame, detector)


threads = [threading.Thread(target=worker, args=(s,)) for s in streams]
```

- **Never share an `UltralyticsAdapter` between threads.** An adapter holds its network and, on
  CUDA, a replayed CUDA graph with fixed input buffers, so two threads must not call the same
  adapter at once (Ultralytics' own thread-safe inference guide says the same for its models).
  This follows from the code; it was not stress-tested on a GPU.
- **`easi.predict` reuses models.** The same model name (or Ultralytics object) gets the same
  adapter in every call, from any thread, so do not call it from several threads with an
  Ultralytics model: build one adapter and one `EASI` per thread instead. `easi.clear_cache()`
  forgets the kept models, for example between runs that try many `conf` values.
- **Sharing one `EASI` also works** with a stateless detector: `tests/test_threads.py` runs four
  threads, with one `EASI` each and with one shared `EASI`, and gets the same boxes as a
  sequential run.
- **Keep a fixed `batch_size` with threads** (the default, 8). `batch_size="auto"` measures GPU
  memory on the first call per detector and tile size, and that measurement is device-wide:
  other threads' work on the same GPU skews it, shared `EASI` or not.
- **CPU thread count.** While it fuses on the CPU, `EASI` sets PyTorch's thread count to 1 and
  restores it afterwards (the test checks it comes back). The setting is process-wide: during a
  fusion, other threads' CPU PyTorch work also runs on one thread, and a fusion that starts
  while another thread holds the setting at 1 may run on the restored, larger count. That costs
  speed, never results. Do not call `torch.set_num_threads` from another thread while `EASI`
  runs.
- **CPU inference with Ultralytics models.** Importing Ultralytics leaves PyTorch on one thread.
  Before its first CPU call, `UltralyticsAdapter` raises a count of 1 to Ultralytics' own default
  (at most 8), as `model.predict()` does. To run on one thread, set `OMP_NUM_THREADS=1` before
  starting Python and import `easi` before `ultralytics`, or call `torch.set_num_threads(1)`
  after the first frame.
- **Frame upload** is a plain copy per call, with no shared buffer between threads (a buffer
  registered with `easi.register_frame_buffer` is copied by DMA; writing to it while another
  thread uploads from it is the caller's race, as with any shared array).
- **Threads do not speed up the CPU part.** The merge is Python-bound: on cached detections (Mac)
  two threads took 152% and four 263% of the sequential time. For more throughput on one GPU, run
  one process per stream, or give each thread its own CUDA stream (`torch.cuda.stream`; not
  benchmarked here).
