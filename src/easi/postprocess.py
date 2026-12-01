"""Tensor-only postprocessing: pairwise metrics, NMS, WBF, and seam fusion."""

from __future__ import annotations

import warnings
from typing import Literal, NamedTuple

import torch
import torchvision

from easi.slicing import BOTTOM, LEFT, RIGHT, TOP, CanvasDetections, truncation_flags

BoxTuple = tuple[torch.Tensor, torch.Tensor, torch.Tensor]
"""``(boxes [N, 4] xyxy, scores [N], labels [N])``; see :class:`easi.Detections` for the
user-facing result."""
FusionMode = Literal["seam_wbf", "seam_nms", "wbf", "nms"]
ScoreMode = Literal["mean", "max"]

FUSION_MODES: tuple[FusionMode, ...] = ("seam_wbf", "seam_nms", "wbf", "nms")
_SEAM_MODES = ("seam_wbf", "seam_nms")
_NMS_MODES = ("nms", "seam_nms")

# Defaults of :func:`fuse`, chosen by the VisDrone fusion ablation (see its docstring).
SEAM_IOU_THRESHOLD = 0.6
PLAIN_IOU_THRESHOLD = 0.5
SEAM_MIN_RELATIVE_SCORE = 0.5
# Edge-piece tiers: (min_inside, max_score_ratio_or_None, min_ext, max_misalign, any_class).
_EdgeTier = tuple[float, float | None, float, float | None, bool]
_EDGE_NESTED = (0.8, None, 0.5, None, False)
_EDGE_OTHER_CLASS = (0.8, None, 1.0, 0.3, True)
_EDGE_HALF_INSIDE = (0.5, None, 1.0, None, False)
EDGE_CLEANUP_TIERS: dict[str, tuple[_EdgeTier, ...]] = {
    "balanced": (_EDGE_NESTED, _EDGE_OTHER_CLASS, _EDGE_HALF_INSIDE, (0.5, 1.5, 1.0, 0.5, False)),
    "aggressive": (
        _EDGE_NESTED, _EDGE_OTHER_CLASS, _EDGE_HALF_INSIDE,
        (0.5, 1.5, 1.0, None, False), (0.8, 1.5, 1.0, 0.3, True),
    ),
}  # fmt: skip
EdgeCleanup = Literal["balanced", "aggressive", "off"]
EDGE_CLEANUP_MODES: tuple[EdgeCleanup, ...] = ("balanced", "aggressive", "off")
# Whole-view gate (seam modes), see :func:`drop_covered_cut_boxes`: ``"class"`` (default)
# drops a cut box covered by a whole box of the same class, ``"any"`` of any class.
WholeViewGate = Literal["class", "any", "off"]
WHOLE_VIEW_GATE_MODES: tuple[WholeViewGate, ...] = ("class", "any", "off")
WHOLE_VIEW_MIN_INSIDE = 0.5
# Edge tolerance of the fusion steps; truncation flags keep the engine's larger default
# (2% of the slice side), see :class:`easi.EASI`.
FUSION_EDGE_TOLERANCE = 2.0

_EPS = 1e-7
# Pairwise steps work on row chunks with at most this many (row, column) pairs at a time, so
# memory stays bounded on huge frames (a 13k x 4k DOTA image gave ~69k raw boxes). Normal
# frames fit in one chunk, so their cost and host-sync count are unchanged.
PAIR_CHUNK = 1 << 25
# Most boxes per band in :func:`_best_seed_by_strips`.
_STRIP_ROWS = 1024
# Edge pieces per band in :func:`drop_edge_pieces`.
_EDGE_BAND_ROWS = 64
# Up to this many (piece, box) pairs, :func:`drop_edge_pieces` compares all pairs at once.
_EDGE_DIRECT_PAIRS = 1 << 16


# Compiled CPU merge (easi-cv[fast]): None = auto, True = require, False = force torch.
NUMBA_MERGE: bool | None = None
_numba_state: dict = {}


def _numba_merge_for(boxes: torch.Tensor, *tensors: torch.Tensor):
    """Return the Numba merge module if this CPU float32 input can use it, else None."""
    if NUMBA_MERGE is False:
        return None
    if "module" not in _numba_state:
        try:
            from easi import _numba_merge
        except Exception as error:  # noqa: BLE001 - numba missing or broken: torch merge
            _numba_state["module"] = None
            _numba_state["error"] = error
            # not installed is the normal case; installed but unusable would go unnoticed
            missing = isinstance(error, ModuleNotFoundError) and error.name == "numba"
            if not missing and not NUMBA_MERGE:
                warnings.warn(
                    f"Numba is installed but cannot be used ({error}); using the torch "
                    "merge, which gives the same boxes more slowly. Upgrading usually "
                    "fixes it: pip install -U numba",
                    stacklevel=2,
                )
        else:
            _numba_state["module"] = _numba_merge
    module = _numba_state["module"]
    if module is None:
        if NUMBA_MERGE:
            cause = _numba_state.get("error")
            raise ImportError(
                f"NUMBA_MERGE is True but numba cannot be imported (easi-cv[fast]): {cause}"
            ) from cause
        return None
    n = boxes.shape[0]
    if n * n > PAIR_CHUNK or boxes.dtype != torch.float32:
        return None
    if any(t.device.type != "cpu" for t in (boxes, *tensors)):
        return None
    return module


def _numba_call(fn, *args):
    """Run a Numba merge; if the very first call fails (compilation), switch the merge back to
    torch for the rest of the process (or raise when ``NUMBA_MERGE`` is True)."""
    if _numba_state.get("checked") or NUMBA_MERGE:
        result = fn(*args)
        _numba_state["checked"] = True
        return result
    try:
        result = fn(*args)
    except Exception as error:  # noqa: BLE001 - compile failure: keep working on torch
        warnings.warn(f"Numba merge failed ({error!r}); using the torch merge", stacklevel=3)
        _numba_state["module"] = None
        return None
    _numba_state["checked"] = True
    return result


def prepare_numba_merge() -> bool:
    """Warm up and cache the Numba CPU merge; returns True if Numba will be used."""
    if NUMBA_MERGE is False:
        return False
    if _numba_state.get("checked"):
        return _numba_state.get("module") is not None
    windows = torch.tensor([[0, 0, 64, 64], [32, 0, 96, 64]], dtype=torch.float32)
    detections = CanvasDetections(
        torch.tensor([[30.0, 10.0, 64.0, 30.0], [32.0, 10.0, 60.0, 30.0]]),
        torch.tensor([0.9, 0.8]),
        torch.tensor([0, 0]),
        torch.tensor([0, 1]),
        torch.tensor([[False, True, False, False], [True, False, False, False]]),
    )
    if _numba_merge_for(detections.boxes) is None:
        return False
    fuse(detections, windows)
    if _numba_state.get("module") is not None:
        merge_views(detections, windows, (96, 64))
    return _numba_state.get("module") is not None


def _row_chunks(rows: int, cols: int):
    """``(start, stop)`` row ranges with at most ``PAIR_CHUNK`` pairs each."""
    step = max(1, PAIR_CHUNK // max(1, cols))
    return [(start, min(rows, start + step)) for start in range(0, rows, step)]


def box_iou_ios(boxes1: torch.Tensor, boxes2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pairwise IoU and intersection-over-smaller, each ``[N, M]``."""
    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0)
    lt = torch.max(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = torch.min(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    iou = inter / (area1[:, None] + area2[None, :] - inter).clamp(min=_EPS)
    ios = inter / torch.minimum(area1[:, None], area2[None, :]).clamp(min=_EPS)
    return iou, ios


def _grouped_nms(
    boxes: torch.Tensor, scores: torch.Tensor, groups: torch.Tensor, iou_threshold: float
) -> torch.Tensor:
    """Run ``torchvision.ops.batched_nms`` in float64 (where supported) to avoid offset rounding."""
    if boxes.device.type == "mps":  # no float64 on MPS; fusion normally runs on the CPU there
        return torchvision.ops.batched_nms(boxes, scores, groups, iou_threshold)
    return torchvision.ops.batched_nms(boxes.double(), scores.double(), groups, iou_threshold)


def batched_nms(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    labels: torch.Tensor,
    iou_threshold: float = 0.5,
    class_agnostic: bool = False,
) -> BoxTuple:
    """Class-aware (or agnostic) NMS via :func:`torchvision.ops.batched_nms`."""
    if boxes.shape[0] == 0:
        return boxes, scores, labels
    groups = torch.zeros_like(labels) if class_agnostic else labels
    keep = _grouped_nms(boxes, scores, groups, iou_threshold)
    return boxes[keep], scores[keep], labels[keep]


def wbf(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    labels: torch.Tensor,
    iou_threshold: float = 0.5,
    class_agnostic: bool = False,
    score_mode: ScoreMode = "mean",
    min_relative_score: float = 0.0,
) -> BoxTuple:
    """Weighted boxes fusion seeded by NMS.

    NMS picks one seed per cluster; every box joins its best-overlapping seed of the same
    class. The fused box is the score-weighted mean of its members.

    Args:
        score_mode: Fused score: ``"mean"`` member score, or ``"max"`` (the seed's score),
            which a strong box keeps however many weak duplicates surround it.
        min_relative_score: Members scoring below this fraction of their seed's score are
            dropped from the cluster instead of pulling the box and score towards them.
    """
    if boxes.shape[0] <= 1:
        return boxes, scores, labels
    groups = torch.zeros_like(labels) if class_agnostic else labels
    fused_boxes, weight_sum, count, seeds = _wbf_clusters(
        boxes, scores, groups, iou_threshold, min_relative_score
    )
    fused_scores = scores[seeds] if score_mode == "max" else weight_sum / count.clamp(min=1)
    return fused_boxes, fused_scores, labels[seeds]


def _wbf_clusters(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    groups: torch.Tensor,
    iou_threshold: float,
    min_relative_score: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """WBF clustering within ``groups``: ``(fused boxes, member score sum, member count,
    seed indices)``, one row per cluster."""
    seeds = _grouped_nms(boxes, scores, groups, iou_threshold)
    num_seeds = seeds.shape[0]

    seed_boxes, seed_groups = boxes[seeds], groups[seeds]
    if boxes.shape[0] * num_seeds <= PAIR_CHUNK:
        iou, _ = box_iou_ios(boxes, seed_boxes)  # [N, S]
        best_iou, best_seed = (iou * (groups[:, None] == seed_groups[None, :])).max(dim=1)
    else:
        best_iou, best_seed = _best_seed_by_strips(boxes, groups, seed_boxes, seed_groups)
    # Mask with multiplication rather than boolean indexing to avoid a host sync.
    member = best_iou >= iou_threshold
    if min_relative_score > 0:
        member &= scores >= min_relative_score * scores[seeds][best_seed]
    member = member.to(boxes.dtype)
    weights = scores * member

    coord_sum = torch.zeros((num_seeds, 4), device=boxes.device, dtype=boxes.dtype)
    coord_sum.index_add_(0, best_seed, boxes * weights[:, None])
    weight_sum = torch.zeros(num_seeds, device=boxes.device, dtype=boxes.dtype)
    weight_sum.index_add_(0, best_seed, weights)
    count = torch.zeros(num_seeds, device=boxes.device, dtype=boxes.dtype)
    count.index_add_(0, best_seed, member)
    return coord_sum / weight_sum.clamp(min=_EPS)[:, None], weight_sum, count, seeds


def _best_seed_by_strips(
    boxes: torch.Tensor, groups: torch.Tensor, seed_boxes: torch.Tensor, seed_groups: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Find each box's best same-group IoU with a seed using x-sorted strips for large frames."""
    n, num_seeds = boxes.shape[0], seed_boxes.shape[0]
    seed_order = torch.argsort(seed_boxes[:, 0])
    sorted_seeds, sorted_groups = seed_boxes[seed_order], seed_groups[seed_order]
    seed_x1 = sorted_seeds[:, 0].contiguous()
    widest = (sorted_seeds[:, 2] - sorted_seeds[:, 0]).max()

    order = torch.argsort(boxes[:, 0])
    band_rows = min(_STRIP_ROWS, max(1, PAIR_CHUNK // num_seeds))
    starts = torch.arange(0, n, band_rows, device=boxes.device)
    x2 = boxes[order, 2]
    pad = starts.shape[0] * band_rows - n
    band_x2 = torch.cat([x2, x2[-1:].expand(pad)]).reshape(-1, band_rows).max(dim=1).values
    first_seed = torch.searchsorted(seed_x1, boxes[order[starts], 0] - widest, right=True)
    end_seed = torch.searchsorted(seed_x1, band_x2)

    best_iou = torch.zeros(n, device=boxes.device, dtype=boxes.dtype)
    best_seed = torch.zeros(n, device=boxes.device, dtype=torch.int64)
    bands = torch.stack([starts, first_seed, end_seed], dim=1).tolist()  # 1 sync
    for start, a, b in bands:
        if b <= a:
            continue
        band = order[start : start + band_rows]
        iou, _ = box_iou_ios(boxes[band], sorted_seeds[a:b])
        iou = iou * (groups[band, None] == sorted_groups[None, a:b])
        band_iou, band_seed = iou.max(dim=1)
        best_iou[band] = band_iou
        best_seed[band] = seed_order[band_seed + a]
    return best_iou, best_seed


def _validate_canvas_inputs(detections: CanvasDetections, windows: torch.Tensor) -> None:
    """Verify shapes and (on CPU) tile-id bounds before dispatching to Numba kernels."""
    boxes, scores, labels, tile_ids, trunc = detections
    n = boxes.shape[0]
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError(f"boxes must have shape [N, 4], got {tuple(boxes.shape)}")
    if (
        scores.shape != (n,)
        or labels.shape != (n,)
        or tile_ids.shape != (n,)
        or trunc.shape != (n, 4)
    ):
        raise ValueError("detections fields must share the same leading count N")
    if windows.ndim != 2 or windows.shape[1] != 4:
        raise ValueError(f"windows must have shape [T, 4], got {tuple(windows.shape)}")
    if n > 0 and boxes.device.type == "cpu" and tile_ids.device.type == "cpu":
        if windows.shape[0] == 0:
            raise ValueError("windows must not be empty when detections are non-empty")
        if int(tile_ids.min()) < -1 or int(tile_ids.max()) >= windows.shape[0]:
            raise ValueError(f"tile_ids must be in [-1, {windows.shape[0] - 1}]")


def merge_views(
    detections: CanvasDetections,
    windows: torch.Tensor,
    canvas_size: tuple[int, int],
    iou_threshold: float = 0.55,
    class_agnostic: bool = False,
    edge_tolerance: float = 2.0,
) -> CanvasDetections:
    """Merge augmented views of the same tiles using WBF and recompute truncation flags."""
    _validate_canvas_inputs(detections, windows)
    boxes, scores, labels, tile_ids = detections[:4]
    if boxes.shape[0] == 0:
        return detections
    fast = _numba_merge_for(boxes, scores, labels, tile_ids)
    out = None
    if (
        fast is not None
        and scores.dtype == torch.float32
        and labels.dtype == tile_ids.dtype == torch.int64
    ):
        out = _numba_call(
            fast.merge_view_clusters, boxes, scores, labels, tile_ids, iou_threshold,
            class_agnostic,
        )  # fmt: skip
    if out is not None:
        fused, seeds = out
    else:
        groups = _tile_class_groups(tile_ids, labels, class_agnostic)
        fused, _, _, seeds = _wbf_clusters(boxes, scores, groups, iou_threshold)
    fused_tiles = tile_ids[seeds]
    win = windows.to(device=boxes.device, dtype=torch.float32)[fused_tiles]
    origin = win[:, :2].repeat(1, 2)
    truncation = truncation_flags(fused - origin, win, canvas_size, edge_tolerance)
    return CanvasDetections(fused, scores[seeds], labels[seeds], fused_tiles, truncation)


def tile_nms(
    detections: CanvasDetections,
    windows: torch.Tensor | None = None,
    iou_threshold: float = 0.5,
    class_agnostic: bool = False,
) -> CanvasDetections:
    """NMS within each tile only: removes a detector's own duplicate boxes before boxes from
    different tiles are fused, so fusion only ever combines views from different tiles."""
    boxes, scores, labels = detections.boxes, detections.scores, detections.labels
    if boxes.shape[0] <= 1:
        return detections
    # Shift tile ids by one so full-frame boxes (tile id -1) get a group of their own.
    groups = _tile_class_groups(detections.tile_ids + 1, labels, class_agnostic)
    if windows is not None:
        # Subtract tile origins to keep coordinates tile-local during batched_nms,
        # preventing float32 precision loss from large coordinate offsets on mega-canvases.
        pad = torch.zeros((1, 4), dtype=windows.dtype, device=windows.device)
        padded = torch.cat([windows, pad], dim=0)  # index -1 maps to [0, 0, 0, 0]
        padded = padded.to(device=boxes.device, dtype=boxes.dtype)
        origins = padded[detections.tile_ids, :2].repeat(1, 2)
        keep = _grouped_nms(boxes - origins, scores, groups, iou_threshold)
    else:
        keep = _grouped_nms(boxes, scores, groups, iou_threshold)
    return CanvasDetections(*(field[keep] for field in detections))


def _tile_class_groups(
    tile_ids: torch.Tensor, labels: torch.Tensor, class_agnostic: bool
) -> torch.Tensor:
    """One group id per (tile, class) pair, or per tile when ``class_agnostic``."""
    classes = torch.zeros_like(labels) if class_agnostic else labels - labels.min()
    return tile_ids * (classes.max() + 1) + classes


class _Extent(NamedTuple):
    """Box extents ``[lo, hi]`` along one axis and a truncation flag, broadcastable to
    ``[R, N]`` (``[R, 1]`` for boxes ``i``, ``[1, N]`` for boxes ``j``)."""

    lo: torch.Tensor
    hi: torch.Tensor
    cut: torch.Tensor


def _directional_links(
    cut_i: _Extent,
    cut_j: _Extent,
    parallel_i: _Extent,
    parallel_j: _Extent,
    tol: float,
    min_parallel_iou: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Find ``(crosses, mutual)`` links for boxes cut on their high side along one axis."""
    crosses = cut_i.cut & (cut_j.hi > cut_i.hi + tol) & (cut_j.lo < cut_i.hi + tol)

    # Parallel extents must agree. IoU stops a short box nested in a tall one from
    # qualifying; if either box is itself cut on the parallel axis, its extent is partial,
    # so fall back to intersection-over-smaller.
    inter = (
        torch.minimum(parallel_i.hi, parallel_j.hi) - torch.maximum(parallel_i.lo, parallel_j.lo)
    ).clamp(min=0)
    len_i = (parallel_i.hi - parallel_i.lo).clamp(min=0)
    len_j = (parallel_j.hi - parallel_j.lo).clamp(min=0)
    iou = inter / (len_i + len_j - inter).clamp(min=_EPS)
    ios = inter / torch.minimum(len_i, len_j).clamp(min=_EPS)
    parallel_ok = torch.where(parallel_i.cut | parallel_j.cut, ios, iou) >= min_parallel_iou

    mutual = crosses & parallel_ok & cut_j.cut & (cut_j.lo > cut_i.lo)
    return crosses, mutual


def _shared_region_agreement(
    boxes_i: torch.Tensor,
    windows_i: torch.Tensor,
    trunc_i: torch.Tensor,
    boxes_j: torch.Tensor,
    windows_j: torch.Tensor,
    trunc_j: torch.Tensor,
    max_edge_gap: float,
    tol: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Check if tile pairs overlap and whether both boxes agree inside that shared region."""
    lt = torch.maximum(windows_i[:, None, :2], windows_j[None, :, :2])
    rb = torch.minimum(windows_i[:, None, 2:], windows_j[None, :, 2:])
    has_region = ((rb - lt) > tol).all(dim=-1)

    def clip(b: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [torch.minimum(torch.maximum(b[..., :2], lt), rb),
             torch.minimum(torch.maximum(b[..., 2:], lt), rb)], dim=-1,
        )  # fmt: skip

    clipped_i = clip(boxes_i[:, None, :])
    clipped_j = clip(boxes_j[None, :, :])
    size_i = clipped_i[..., 2:] - clipped_i[..., :2]
    size_j = clipped_j[..., 2:] - clipped_j[..., :2]
    non_empty = ((size_i > tol) & (size_j > tol)).all(dim=-1)
    extent = torch.maximum(size_i, size_j).repeat(1, 1, 2)  # (w, h, w, h)
    allowed = torch.clamp(extent * max_edge_gap, min=2 * tol)

    # Evidence: an edge both boxes really observe: strictly inside the region (an edge on its
    # boundary is a tile cut or the image border, which says nothing about the object) and
    # not flagged as cut by the box's own tile. Two big boxes that each cover the whole
    # strip "agree" trivially and prove nothing.
    def observed(b: torch.Tensor, trunc: torch.Tensor) -> torch.Tensor:
        inside = torch.cat([b[..., :2] > lt + tol, b[..., 2:] < rb - tol], dim=-1)
        return inside & ~trunc

    evidence = (
        observed(boxes_i[:, None, :], trunc_i[:, None, :])
        & observed(boxes_j[None, :, :], trunc_j[None, :, :])
    ).any(dim=-1)
    edges_match = ((clipped_i - clipped_j).abs() <= allowed).all(dim=-1)
    agree = has_region & non_empty & evidence & edges_match
    return agree, has_region


def _seam_seen_by_a_window(
    boxes_i: torch.Tensor, boxes_j: torch.Tensor, windows: torch.Tensor, tol: float
) -> torch.Tensor:
    """Return True for pairs whose seam lies inside another window that could see across it."""
    lt = torch.maximum(boxes_i[:, :2], boxes_j[:, :2])
    rb = torch.minimum(boxes_i[:, 2:], boxes_j[:, 2:])
    size = (rb - lt).abs()
    cut_x = size[:, 0] <= size[:, 1]
    on_cut_axis = torch.stack([cut_x, ~cut_x], dim=1)[:, None, :]  # [P, 1, 2]
    lo = torch.minimum(lt, rb)[:, None, :]
    hi = torch.maximum(lt, rb)[:, None, :]
    win_lo, win_hi = windows[None, :, :2], windows[None, :, 2:]
    inside_lo = torch.where(on_cut_axis, win_lo < lo - tol, win_lo <= lo)
    inside_hi = torch.where(on_cut_axis, win_hi > hi + tol, win_hi >= hi)
    return (inside_lo & inside_hi).all(-1).any(dim=1)


def _connected_components(adjacency: torch.Tensor) -> torch.Tensor:
    """Component id (smallest member index) per node of a symmetric ``[m, m]`` bool graph."""
    m = adjacency.shape[0]
    component = torch.arange(m, device=adjacency.device)
    for _ in range(m):
        neighbour_min = torch.where(adjacency, component[None, :], m).amin(dim=1)
        new = torch.minimum(component, neighbour_min)
        new = new[new]  # pointer jumping speeds up long chains
        if torch.equal(new, component):
            break
        component = new
    return component


# The four tile edges a box can be cut at. Truncation flags (left, top, right, bottom) share
# column indices with box coordinates (x1, y1, x2, y2). Per edge: the cut-axis coordinates,
# the parallel-axis coordinates, the side box ``i`` is cut on, the side box ``j`` must be cut
# on to face it, and whether to mirror the axis (low-side cuts reuse the high-side test).
_SEAM_EDGES = (
    (0, 2, 1, 3, RIGHT, LEFT, False),
    (0, 2, 1, 3, LEFT, RIGHT, True),
    (1, 3, 0, 2, BOTTOM, TOP, False),
    (1, 3, 0, 2, TOP, BOTTOM, True),
)


def _column(t: torch.Tensor, k: int) -> torch.Tensor:
    """Column ``k`` of ``t`` as ``[R, 1]``, for the boxes ``i`` side of a pairwise test."""
    return t[:, k : k + 1]


def _row(t: torch.Tensor, k: int) -> torch.Tensor:
    """Column ``k`` of ``t`` as ``[1, N]``, for the boxes ``j`` side of a pairwise test."""
    return t[:, k][None, :]


def _seam_links(
    boxes, labels, tile_ids, truncation, box_windows, windows, rows, edge_tolerance,
    min_parallel_iou, max_edge_gap, class_agnostic,
):  # fmt: skip
    """Return overlapping and touching seam links from truncated ``rows`` to all boxes."""
    boxes_i, trunc_i = boxes[rows], truncation[rows]
    boxes_j, trunc_j = boxes, truncation
    candidate = tile_ids[rows][:, None] != tile_ids[None, :]
    if not class_agnostic:
        candidate &= labels[rows][:, None] == labels[None, :]

    crosses = torch.zeros_like(candidate)
    mutual = torch.zeros_like(candidate)
    for lo, hi, par_lo, par_hi, cut_side, facing_side, mirrored in _SEAM_EDGES:
        lo_i, hi_i = _column(boxes_i, lo), _column(boxes_i, hi)
        lo_j, hi_j = _row(boxes_j, lo), _row(boxes_j, hi)
        if mirrored:
            lo_i, hi_i, lo_j, hi_j = -hi_i, -lo_i, -hi_j, -lo_j
        edge_crosses, edge_mutual = _directional_links(
            _Extent(lo_i, hi_i, _column(trunc_i, cut_side)),
            _Extent(lo_j, hi_j, _row(trunc_j, facing_side)),
            _Extent(_column(boxes_i, par_lo), _column(boxes_i, par_hi),
                    _column(trunc_i, par_lo) | _column(trunc_i, par_hi)),
            _Extent(_row(boxes_j, par_lo), _row(boxes_j, par_hi),
                    _row(trunc_j, par_lo) | _row(trunc_j, par_hi)),
            edge_tolerance, min_parallel_iou,
        )  # fmt: skip
        crosses |= edge_crosses
        mutual |= edge_mutual

    agree, has_region = _shared_region_agreement(
        boxes_i, box_windows[rows], trunc_i, boxes_j, box_windows, trunc_j,
        max_edge_gap, edge_tolerance,
    )  # fmt: skip
    overlap = crosses & candidate & agree
    # Where tiles overlap the shared region decides; the facing-cut rule is only for tiles
    # that merely touch.
    touch = mutual & candidate & ~has_region

    overlap_r, overlap_j = overlap.nonzero(as_tuple=True)
    touch_r, touch_j = touch.nonzero(as_tuple=True)
    if touch_r.numel():
        seen = _seam_seen_by_a_window(boxes[rows[touch_r]], boxes[touch_j], windows, edge_tolerance)
        unseen = (~seen).nonzero().squeeze(1)
        touch_r, touch_j = touch_r[unseen], touch_j[unseen]
    return overlap_r, overlap_j, touch_r, touch_j


def _all_seam_links(
    boxes, labels, tile_ids, truncation, box_windows, windows, rows, edge_tolerance,
    min_parallel_iou, max_edge_gap, class_agnostic,
):  # fmt: skip
    """``(src, dst)`` box indices of every seam link, computed in memory-bounded chunks of
    ``rows``."""
    overlap_links, touch_links = [], []
    for start, stop in _row_chunks(rows.shape[0], boxes.shape[0]):
        overlap_r, overlap_j, touch_r, touch_j = _seam_links(
            boxes, labels, tile_ids, truncation, box_windows, windows, rows[start:stop],
            edge_tolerance, min_parallel_iou, max_edge_gap, class_agnostic,
        )  # fmt: skip
        overlap_links.append((overlap_r + start, overlap_j))
        touch_links.append((touch_r + start, touch_j))
    overlap_r, overlap_j = (torch.cat(t) for t in zip(*overlap_links, strict=True))
    touch_r, touch_j = (torch.cat(t) for t in zip(*touch_links, strict=True))
    return torch.cat([rows[overlap_r], rows[touch_r]]), torch.cat([overlap_j, touch_j])


def _union_linked_boxes(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    labels: torch.Tensor,
    src: torch.Tensor,
    dst: torch.Tensor,
) -> tuple[torch.Tensor, BoxTuple]:
    """Group linked boxes into connected components and merge each component into its union box."""
    n = boxes.shape[0]
    involved_mask = torch.zeros(n, dtype=torch.bool, device=boxes.device)
    involved_mask[src] = True
    involved_mask[dst] = True
    involved = involved_mask.nonzero().squeeze(1)
    m = involved.shape[0]
    local = torch.full((n,), -1, dtype=torch.long, device=boxes.device)
    local[involved] = torch.arange(m, device=boxes.device)
    adjacency = torch.zeros((m, m), dtype=torch.bool, device=boxes.device)
    adjacency[local[src], local[dst]] = True
    adjacency[local[dst], local[src]] = True

    component = _connected_components(adjacency)
    roots = (component == torch.arange(m, device=boxes.device)).nonzero().squeeze(1)
    member = component[None, :] == roots[:, None]  # [k, m]

    sub_boxes = boxes[involved]
    inf = torch.tensor(float("inf"), device=boxes.device, dtype=boxes.dtype)
    lt = torch.where(member[..., None], sub_boxes[None, :, :2], inf).amin(dim=1)
    rb = torch.where(member[..., None], sub_boxes[None, :, 2:], -inf).amax(dim=1)
    best_score, best = torch.where(member, scores[involved][None, :], -inf).max(dim=1)
    return involved_mask, (torch.cat([lt, rb], dim=1), best_score, labels[involved][best])


def seam_fuse(
    detections: CanvasDetections,
    windows: torch.Tensor,
    edge_tolerance: float = 2.0,
    min_parallel_iou: float = 0.6,
    max_edge_gap: float = 0.1,
    class_agnostic: bool = False,
) -> BoxTuple:
    """Merge fragments of objects cut by tile edges into one box per object.

    Links a truncated box to an overlapping or facing-edge box from another tile when their
    observed edges agree, groups linked boxes into connected components, and replaces each
    component with its union (max score and winning label).

    Args:
        detections: Output of :func:`~easi.slicing.to_canvas`.
        windows: ``[T, 4]`` tile windows; tile id ``-1`` (full-frame) spans the whole canvas.
    """
    boxes, scores, labels, tile_ids, truncation = detections
    rows = truncation.any(dim=1).nonzero().squeeze(1)
    if boxes.shape[0] < 2 or rows.numel() == 0:
        return boxes, scores, labels

    # Window per box; tile id -1 (full-frame pass) sees the whole canvas.
    win = windows.to(boxes)
    canvas = torch.cat([win[:, :2].amin(dim=0), win[:, 2:].amax(dim=0)])
    win_ext = torch.cat([win, canvas[None]])
    box_windows = win_ext[torch.where(tile_ids < 0, win.shape[0], tile_ids)]

    src, dst = _all_seam_links(
        boxes, labels, tile_ids, truncation, box_windows, win, rows,
        edge_tolerance, min_parallel_iou, max_edge_gap, class_agnostic,
    )  # fmt: skip
    # Boxes that cover their whole window carry no edges of their own (full-frame boxes
    # excluded: their "window" is the canvas).
    whole_tile = ((boxes - box_windows).abs() <= edge_tolerance).all(dim=1) & (tile_ids >= 0)
    if src.numel() == 0:
        return _absorb_whole_tile_boxes(boxes, scores, labels, whole_tile, class_agnostic)

    # Only boxes with at least one link change; the rest pass through untouched.
    involved, (merged_boxes, merged_scores, merged_labels) = _union_linked_boxes(
        boxes, scores, labels, src, dst
    )
    keep = ~involved
    return _absorb_whole_tile_boxes(
        torch.cat([boxes[keep], merged_boxes]),
        torch.cat([scores[keep], merged_scores]),
        torch.cat([labels[keep], merged_labels]),
        torch.cat([whole_tile[keep], torch.zeros_like(merged_labels, dtype=torch.bool)]),
        class_agnostic,
    )


def _absorb_whole_tile_boxes(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    labels: torch.Tensor,
    whole_tile: torch.Tensor,
    class_agnostic: bool,
    min_containment: float = 0.9,
) -> BoxTuple:
    """Drop boxes covering their entire tile when a larger non-whole-tile box contains them."""
    if not bool(whole_tile.any()):
        return boxes, scores, labels
    rows = whole_tile.nonzero().squeeze(1)  # only whole-tile boxes can be absorbed
    absorbed = torch.zeros(rows.shape[0], dtype=torch.bool, device=boxes.device)
    for start, stop in _row_chunks(rows.shape[0], boxes.shape[0]):
        r = rows[start:stop]
        _, ios = box_iou_ios(boxes[r], boxes)  # row inside column when ios ~ 1
        container = ~whole_tile[None, :] & (ios >= min_containment)
        if not class_agnostic:
            container &= labels[r][:, None] == labels[None, :]
        absorbed[start:stop] = container.any(dim=1)
    drop = torch.zeros_like(whole_tile)
    drop[rows] = absorbed
    keep = (~drop).nonzero().squeeze(1)
    return boxes[keep], scores[keep], labels[keep]


def _cut_sides(
    boxes: torch.Tensor, windows: torch.Tensor, edge_tolerance: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Find boxes touching an inner tile edge: ``(rows, cut_mask, cut_coords)``."""
    win = windows.to(boxes)
    canvas = torch.cat([win[:, :2].amin(dim=0), win[:, 2:].amax(dim=0)])
    # Which sides of each window are inner edges (not the canvas border).
    inner = torch.cat([win[:, :2] > canvas[:2], win[:, 2:] < canvas[2:]], dim=1)  # [T, 4]
    cut_parts, coord_parts = [], []
    for start, stop in _row_chunks(boxes.shape[0], 4 * win.shape[0]):
        b = boxes[start:stop, None, :]  # [R, 1, 4] against [1, T, 4]
        inside = (b[..., :2] >= win[None, :, :2] - edge_tolerance).all(dim=2) & (
            b[..., 2:] <= win[None, :, 2:] + edge_tolerance
        ).all(dim=2)
        hit = inside[..., None] & ((b - win[None]).abs() <= edge_tolerance) & inner[None]
        cut_parts.append(hit.any(dim=1))
        coord_parts.append(torch.where(hit, win[None].expand_as(hit), torch.nan).nanmean(dim=1))
    cut = torch.cat(cut_parts) if cut_parts else boxes.new_zeros((0, 4), dtype=torch.bool)
    coord = torch.cat(coord_parts) if coord_parts else boxes.new_zeros((0, 4))
    rows = cut.any(dim=1).nonzero().squeeze(1)
    return rows, cut[rows], coord[rows]


def drop_edge_pieces(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    labels: torch.Tensor,
    windows: torch.Tensor,
    edge_tolerance: float = 2.0,
    mode: Literal["balanced", "aggressive"] = "balanced",
    class_agnostic: bool = False,
) -> BoxTuple:
    """Drop cut edge fragments that are already covered by a fuller box."""
    if mode not in EDGE_CLEANUP_TIERS:
        raise ValueError(f"unknown edge clean-up mode {mode!r}; expected 'balanced', 'aggressive'")
    tiers = EDGE_CLEANUP_TIERS[mode]
    n = boxes.shape[0]
    if n < 2:
        return boxes, scores, labels
    rows, cut, coord = _cut_sides(boxes, windows, edge_tolerance)
    if rows.numel() == 0:
        return boxes, scores, labels
    area = ((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])).clamp(min=1e-9)
    length = torch.stack([boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]] * 2, dim=1)
    if rows.shape[0] * n <= _EDGE_DIRECT_PAIRS:
        # Normal frames: every piece against every box at once. Same comparisons as the
        # banded path below (which only skips boxes that cannot reach a band), without its
        # sorting and bookkeeping ops. Above this size banding is faster (it skips far boxes).
        covered = _covered_pieces(
            boxes, scores, labels, rows, cut, coord, torch.arange(n, device=boxes.device),
            boxes, area, length, edge_tolerance, tiers, class_agnostic,
        )  # fmt: skip
        keep = (~torch.zeros(n, dtype=torch.bool, device=boxes.device).index_fill_(
            0, rows[covered], True
        )).nonzero().squeeze(1)  # fmt: skip
        return boxes[keep], scores[keep], labels[keep]
    # Pieces sorted by left edge, in bands; a band is compared only with the boxes whose
    # x-range can reach it (left edge between the band's leftmost edge minus the widest box
    # and its rightmost edge). Every tier needs an overlap of >= 50%, so the result is the
    # all-pairs one.
    order = torch.argsort(boxes[rows, 0])
    rows, cut, coord = rows[order], cut[order], coord[order]
    col_order = torch.argsort(boxes[:, 0])
    cols = boxes[col_order]
    col_x1 = cols[:, 0].contiguous()
    widest = (cols[:, 2] - cols[:, 0]).max()
    band_rows = min(_EDGE_BAND_ROWS, max(1, PAIR_CHUNK // (4 * n)))
    starts = torch.arange(0, rows.shape[0], band_rows, device=boxes.device)
    x2 = boxes[rows, 2]
    pad = starts.shape[0] * band_rows - rows.shape[0]
    band_x2 = torch.cat([x2, x2[-1:].expand(pad)]).reshape(-1, band_rows).max(dim=1).values
    first = torch.searchsorted(col_x1, boxes[rows[starts], 0] - widest, right=True)
    end = torch.searchsorted(col_x1, band_x2)
    covered = torch.zeros(rows.shape[0], dtype=torch.bool, device=boxes.device)
    bands = torch.stack([starts, first, end], dim=1).tolist()  # 1 sync
    for start, a, e in bands:
        if e <= a:
            continue
        stop = start + band_rows
        covered[start:stop] = _covered_pieces(
            boxes, scores, labels, rows[start:stop], cut[start:stop], coord[start:stop],
            col_order[a:e], cols[a:e], area, length, edge_tolerance, tiers, class_agnostic,
        )  # fmt: skip
    drop = torch.zeros(n, dtype=torch.bool, device=boxes.device)
    drop[rows] = covered
    keep = (~drop).nonzero().squeeze(1)
    return boxes[keep], scores[keep], labels[keep]


def _covered_pieces(
    boxes, scores, labels, r, r_cut, r_coord, c_idx, c, area, length, edge_tolerance, tiers,
    class_agnostic,
):  # fmt: skip
    """``[R]`` bool: piece ``r`` (with its cut sides and cut lines) matches some tier of
    :func:`drop_edge_pieces` against one of the candidate boxes ``c`` (indices ``c_idx``)."""
    b, r_len = boxes[r], length[r]
    x1 = torch.maximum(b[:, None, 0], c[None, :, 0])
    y1 = torch.maximum(b[:, None, 1], c[None, :, 1])
    x2 = torch.minimum(b[:, None, 2], c[None, :, 2])
    y2 = torch.minimum(b[:, None, 3], c[None, :, 3])
    inside = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0) / area[r][:, None]
    # How far the other box reaches past each cut line (-inf for uncut sides).
    lo = r_coord[:, None, :2] - c[None, :, :2]  # x1, y1 cuts: other box's left / top
    hi = c[None, :, 2:] - r_coord[:, None, 2:]  # x2, y2 cuts: other box's right / bottom
    beyond = torch.cat([lo, hi], dim=2)
    beyond = torch.where(r_cut[:, None, :], beyond, -torch.inf)
    past = (beyond > edge_tolerance).any(dim=2)
    extension = (beyond / r_len[:, None, :]).amax(dim=2)
    offset = (b[:, None, :] - c[None, :, :]).abs() / r_len[:, None, :]
    misalign = torch.where(r_cut[:, None, :], 0.0, offset).amax(dim=2)
    other = r[:, None] != c_idx[None, :]
    same_class = labels[c_idx][None, :] == labels[r][:, None]
    higher = scores[c_idx][None, :] > scores[r][:, None]
    ratio = scores[r][:, None] / scores[c_idx][None, :].clamp(min=1e-9)
    hit = torch.zeros(r.shape[0], dtype=torch.bool, device=boxes.device)
    for min_inside, max_ratio, min_extension, max_misalign, any_class in tiers:
        m = other & (inside >= min_inside) & past & (extension >= min_extension)
        m &= higher if max_ratio is None else ratio <= max_ratio
        if not (any_class or class_agnostic):
            m &= same_class
        if max_misalign is not None:
            m &= misalign <= max_misalign
        hit |= m.any(dim=1)
    return hit


def drop_covered_cut_boxes(
    detections: CanvasDetections,
    edge_tolerance: float = FUSION_EDGE_TOLERANCE,
    min_inside: float = WHOLE_VIEW_MIN_INSIDE,
    class_agnostic: bool = False,
) -> CanvasDetections:
    """Drop cut boxes when another tile saw the whole object covering them."""
    boxes, scores, labels, tile_ids, truncation = detections
    cut = truncation.any(dim=1)
    rows = cut.nonzero().squeeze(1)
    cols = (~cut).nonzero().squeeze(1)
    if rows.numel() == 0 or cols.numel() == 0:
        return detections
    whole = boxes[cols]
    whole_tiles, whole_labels = tile_ids[cols], labels[cols]
    piece_area = (boxes[rows, 2:] - boxes[rows, :2]).clamp(min=0).prod(dim=1).clamp(min=_EPS)
    drop = torch.zeros(rows.shape[0], dtype=torch.bool, device=boxes.device)
    for start, stop in _row_chunks(rows.shape[0], cols.shape[0]):
        r = rows[start:stop]
        piece = boxes[r]
        lt = torch.maximum(piece[:, None, :2], whole[None, :, :2])
        rb = torch.minimum(piece[:, None, 2:], whole[None, :, 2:])
        overlap = (rb - lt).clamp(min=0).prod(dim=2)
        inside = overlap / piece_area[start:stop, None]
        # How far the whole box reaches past each side of the piece (x1, y1, x2, y2).
        beyond = torch.cat(
            [piece[:, None, :2] - whole[None, :, :2], whole[None, :, 2:] - piece[:, None, 2:]], 2
        )
        past = (truncation[r][:, None, :] & (beyond > edge_tolerance)).any(dim=2)
        covered = (inside >= min_inside) & past & (tile_ids[r][:, None] != whole_tiles[None, :])
        if not class_agnostic:
            covered &= labels[r][:, None] == whole_labels[None, :]
        drop[start:stop] = covered.any(dim=1)
    keep = torch.ones(boxes.shape[0], dtype=torch.bool, device=boxes.device)
    keep[rows[drop]] = False
    keep_idx = keep.nonzero().squeeze(1)
    return CanvasDetections(*(field[keep_idx] for field in detections))


def _drop_empty_boxes(detections: CanvasDetections) -> CanvasDetections:
    """Remove zero-area boxes (e.g. predicted inside a tile's padding)."""
    boxes = detections.boxes
    valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    keep = valid.nonzero().squeeze(1)  # one sync, instead of one per boolean-indexed field
    return CanvasDetections(*(field[keep] for field in detections))


def _split_by_score(
    detections: CanvasDetections, min_score: float
) -> tuple[CanvasDetections, BoxTuple]:
    """``(strong, weak)``: detections scoring at least ``min_score``, in their original order,
    and the ``(boxes, scores, labels)`` of the rest. One host sync: a stable sort puts strong
    boxes first."""
    weak_mask = (detections.scores < min_score).to(torch.uint8)
    order = torch.argsort(weak_mask, stable=True)
    num_strong = detections.scores.shape[0] - int(weak_mask.sum())
    rest = order[num_strong:]
    weak = (detections.boxes[rest], detections.scores[rest], detections.labels[rest])
    strong = CanvasDetections(*(field[order[:num_strong]] for field in detections))
    return strong, weak


def _edge_cleanup_mode(edge_cleanup: EdgeCleanup | bool) -> EdgeCleanup:
    """``True`` -> ``"balanced"``, ``False`` -> ``"off"``; other values must be a mode name."""
    if edge_cleanup is True:
        return "balanced"
    if edge_cleanup is False:
        return "off"
    if edge_cleanup not in EDGE_CLEANUP_MODES:
        raise ValueError(
            f"unknown edge_cleanup {edge_cleanup!r}; expected 'balanced', 'aggressive' or 'off'"
        )
    return edge_cleanup


def _whole_view_gate_mode(whole_view_gate: WholeViewGate | bool) -> WholeViewGate:
    """``True`` -> ``"class"``, ``False`` -> ``"off"``; other values must be a mode name."""
    if whole_view_gate is True:
        return "class"
    if whole_view_gate is False:
        return "off"
    if whole_view_gate not in WHOLE_VIEW_GATE_MODES:
        raise ValueError(
            f"unknown whole_view_gate {whole_view_gate!r}; expected 'class', 'any' or 'off'"
        )
    return whole_view_gate


def _fusion_defaults(
    seam: bool,
    iou_threshold: float | None,
    per_tile_nms: bool | None,
    score_mode: ScoreMode | None,
    min_relative_score: float | None,
) -> tuple[float, bool, ScoreMode, float]:
    """Fill the ``None`` options of :func:`fuse` with the defaults of a seam or plain mode."""
    if iou_threshold is None:
        iou_threshold = SEAM_IOU_THRESHOLD if seam else PLAIN_IOU_THRESHOLD
    if per_tile_nms is None:
        per_tile_nms = seam
    if score_mode is None:
        score_mode = "max" if seam else "mean"
    if min_relative_score is None:
        min_relative_score = SEAM_MIN_RELATIVE_SCORE if seam else 0.0
    return iou_threshold, per_tile_nms, score_mode, min_relative_score


def fuse(
    detections: CanvasDetections,
    windows: torch.Tensor,
    mode: FusionMode = "seam_wbf",
    iou_threshold: float | None = None,
    class_agnostic: bool = False,
    edge_tolerance: float = FUSION_EDGE_TOLERANCE,
    min_parallel_iou: float = 0.6,
    max_edge_gap: float = 0.1,
    per_tile_nms: bool | None = None,
    score_mode: ScoreMode | None = None,
    min_relative_score: float | None = None,
    seam_min_score: float = 0.5,
    edge_cleanup: EdgeCleanup | bool = "balanced",
    whole_view_gate: WholeViewGate | bool = "class",
) -> BoxTuple:
    """Merge raw per-tile detections into final boxes using the selected fusion mode."""
    if mode not in FUSION_MODES:
        raise ValueError(
            f"unknown fusion mode {mode!r}; expected 'seam_wbf', 'seam_nms', 'wbf' or 'nms'"
        )
    _validate_canvas_inputs(detections, windows)
    edge_cleanup = _edge_cleanup_mode(edge_cleanup)
    whole_view_gate = _whole_view_gate_mode(whole_view_gate)
    if detections.boxes.shape[0] == 0:
        return detections.boxes, detections.scores, detections.labels
    seam = mode in _SEAM_MODES
    iou_threshold, per_tile_nms, score_mode, min_relative_score = _fusion_defaults(
        seam, iou_threshold, per_tile_nms, score_mode, min_relative_score
    )

    fast = _numba_merge_for(detections.boxes, *detections[1:], windows)
    if fast is not None and _numba_dtypes_ok(detections):
        out = _numba_call(
            fast.fuse, detections, windows, seam, mode in _NMS_MODES, iou_threshold,
            class_agnostic, edge_tolerance, min_parallel_iou, max_edge_gap, per_tile_nms,
            score_mode == "max", min_relative_score, seam_min_score, whole_view_gate,
            WHOLE_VIEW_MIN_INSIDE, EDGE_CLEANUP_TIERS.get(edge_cleanup, ()),
        )  # fmt: skip
        if out is not None:
            return out

    detections = _drop_empty_boxes(detections)
    if per_tile_nms:
        detections = tile_nms(detections, windows, iou_threshold, class_agnostic)

    def final(merged: BoxTuple) -> BoxTuple:
        if mode in _NMS_MODES:
            return batched_nms(*merged, iou_threshold, class_agnostic)
        return wbf(*merged, iou_threshold, class_agnostic, score_mode, min_relative_score)

    if not seam:
        return final((detections.boxes, detections.scores, detections.labels))
    if whole_view_gate != "off":
        detections = drop_covered_cut_boxes(
            detections, edge_tolerance, class_agnostic=class_agnostic or whole_view_gate == "any"
        )
    weak = None
    if seam_min_score > 0:
        detections, weak = _split_by_score(detections, seam_min_score)
    merged = seam_fuse(
        detections, windows, edge_tolerance, min_parallel_iou, max_edge_gap, class_agnostic
    )
    if weak is not None:
        boxes, scores, labels = (torch.cat([m, w]) for m, w in zip(merged, weak, strict=True))
        merged = (boxes, scores, labels)
    fused = final(merged)
    if edge_cleanup == "off":
        return fused
    return drop_edge_pieces(*fused, windows, edge_tolerance, edge_cleanup, class_agnostic)


def _numba_dtypes_ok(detections: CanvasDetections) -> bool:
    return (
        detections.scores.dtype == torch.float32
        and detections.labels.dtype == torch.int64
        and detections.tile_ids.dtype == torch.int64
        and detections.truncation.dtype == torch.bool
    )
