"""Optional Numba CPU kernels matching :func:`easi.postprocess.fuse` and ``merge_views``."""

from __future__ import annotations

import warnings

import numba
import numpy as np
import torch

# The one object-mode block (torch's sort above 1,000 boxes) makes Numba warn that it blocks
# parallel execution under nogil; it only runs on such frames and holds the GIL briefly.
warnings.filterwarnings(
    "ignore", message=".*Code running in object mode", category=numba.NumbaWarning
)

# torchvision.ops.batched_nms switches from the coordinate trick to per-group NMS above this
# many box coordinates on the CPU.
_TV_TRICK_MAX_NUMEL = 4000


def _jit(fn):
    """``njit(nogil=True)`` with an on-disk cache when the install has a writable cache
    location; a read-only install (no ``__pycache__`` and no user cache dir) compiles in
    memory instead."""
    try:
        return numba.njit(nogil=True, cache=True, error_model="numpy")(fn)
    except Exception:  # noqa: BLE001 - numba raises RuntimeError when no cache locator works
        return numba.njit(nogil=True, error_model="numpy")(fn)


def _torch_descending_order(values: np.ndarray) -> np.ndarray:
    """``values.sort(descending=True)`` indices exactly as torch computes them (its CPU sort is
    not stable, so ties come out in torch's own order)."""
    return torch.from_numpy(values).sort(descending=True)[1].numpy()


# ------------------------------------------------------------------------------ small helpers


@_jit
def _clamp0(x):
    zero = np.float32(0.0)
    return zero if x < zero else x


@_jit
def _area(b, i):
    """``(x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)`` of row ``i``."""
    return _clamp0(b[i, 2] - b[i, 0]) * _clamp0(b[i, 3] - b[i, 1])


@_jit
def _inter(a, i, b, j):
    """Intersection area of ``a[i]`` and ``b[j]`` as :func:`box_iou_ios` computes it."""
    w = _clamp0(min(a[i, 2], b[j, 2]) - max(a[i, 0], b[j, 0]))
    h = _clamp0(min(a[i, 3], b[j, 3]) - max(a[i, 1], b[j, 1]))
    return w * h


@_jit
def _amax_nan(a, b):
    """One step of ``torch.amax``: NaN propagates."""
    if a != a or b != b:
        return np.float32(np.nan)
    return a if a >= b else b


@_jit
def _canvas(win):
    c = np.empty(4, np.float32)
    c[0] = win[0, 0]
    c[1] = win[0, 1]
    c[2] = win[0, 2]
    c[3] = win[0, 3]
    for t in range(1, win.shape[0]):
        c[0] = min(c[0], win[t, 0])
        c[1] = min(c[1], win[t, 1])
        c[2] = max(c[2], win[t, 2])
        c[3] = max(c[3], win[t, 3])
    return c


@_jit
def _where(mask):
    n = 0
    for i in range(mask.shape[0]):
        if mask[i]:
            n += 1
    out = np.empty(n, np.int64)
    k = 0
    for i in range(mask.shape[0]):
        if mask[i]:
            out[k] = i
            k += 1
    return out


# ------------------------------------------------------------------------------------ NMS


@_jit
def _nms_core(b, s, groups, threshold, check_groups):
    """torchvision's CPU ``nms`` kernel on float64 boxes ``b``: kept indices in stable
    descending score order. ``check_groups`` restricts suppression to equal groups (the
    per-group loop of ``_batched_nms_vanilla``)."""
    n = b.shape[0]
    order = np.argsort(-s, kind="mergesort")
    areas = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    suppressed = np.zeros(n, np.bool_)
    keep = np.empty(n, np.int64)
    num = 0
    zero = 0.0
    for _i in range(n):
        i = order[_i]
        if suppressed[i]:
            continue
        keep[num] = i
        num += 1
        ix1, iy1, ix2, iy2, iarea = b[i, 0], b[i, 1], b[i, 2], b[i, 3], areas[i]
        for _j in range(_i + 1, n):
            j = order[_j]
            if suppressed[j] or (check_groups and groups[i] != groups[j]):
                continue
            xx1 = b[j, 0] if ix1 < b[j, 0] else ix1
            yy1 = b[j, 1] if iy1 < b[j, 1] else iy1
            xx2 = b[j, 2] if b[j, 2] < ix2 else ix2
            yy2 = b[j, 3] if b[j, 3] < iy2 else iy2
            w = xx2 - xx1
            h = yy2 - yy1
            w = w if zero < w else zero
            h = h if zero < h else zero
            inter = w * h
            ovr = inter / (iarea + areas[j] - inter)
            if ovr > threshold:
                suppressed[j] = True
    return keep[:num]


@_jit
def _grouped_nms(boxes, scores, groups, threshold):
    """``easi.postprocess._grouped_nms`` (``torchvision.ops.batched_nms`` in float64)."""
    n = boxes.shape[0]
    if n == 0:
        return np.empty(0, np.int64)
    b = boxes.astype(np.float64)
    s = scores.astype(np.float64)
    if 4 * n > _TV_TRICK_MAX_NUMEL:
        keep = np.sort(_nms_core(b, s, groups, threshold, True))
        values = s[keep]
        with numba.objmode(order="int64[:]"):
            order = _torch_descending_order(values)
        return keep[order]
    offset = b.max() + 1.0
    shifted = np.empty_like(b)
    for i in range(n):
        o = np.float64(groups[i]) * offset
        for k in range(4):
            shifted[i, k] = b[i, k] + o
    return _nms_core(shifted, s, groups, threshold, False)


@_jit
def _class_groups(labels, class_agnostic):
    if class_agnostic:
        return np.zeros_like(labels)
    return labels.copy()


@_jit
def _tile_class_groups(tile_ids, labels, class_agnostic):
    """One group id per (tile, class) pair, or per tile when ``class_agnostic``."""
    n = labels.shape[0]
    classes = np.zeros_like(labels)
    if n == 0:
        return classes
    if not class_agnostic:
        classes = labels - labels.min()
    return tile_ids * (classes.max() + 1) + classes


@_jit
def _tile_nms_keep(boxes, scores, labels, tile_ids, win, threshold, class_agnostic):
    """``easi.postprocess.tile_nms`` with windows: kept indices in NMS order."""
    n = boxes.shape[0]
    if n <= 1:
        return np.arange(n)
    groups = _tile_class_groups(tile_ids + 1, labels, class_agnostic)
    t_count = win.shape[0]
    local = np.empty_like(boxes)
    for i in range(n):
        t = tile_ids[i]
        if t < 0:
            t += t_count + 1  # the zero row appended after the windows
        if t == t_count:
            ox = np.float32(0.0)
            oy = np.float32(0.0)
        else:
            ox = win[t, 0]
            oy = win[t, 1]
        local[i, 0] = boxes[i, 0] - ox
        local[i, 1] = boxes[i, 1] - oy
        local[i, 2] = boxes[i, 2] - ox
        local[i, 3] = boxes[i, 3] - oy
    return _grouped_nms(local, scores, groups, threshold)


# ------------------------------------------------------------------------------------ WBF


@_jit
def _wbf_clusters(boxes, scores, groups, threshold, threshold32, min_relative_score):
    """``easi.postprocess._wbf_clusters`` (dense seed matching):
    ``(fused boxes, member score sum, member count, seeds)``."""
    eps = np.float32(1e-7)
    seeds = _grouped_nms(boxes, scores, groups, threshold)
    n = boxes.shape[0]
    num_seeds = seeds.shape[0]
    seed_area = np.empty(num_seeds, np.float32)
    for s in range(num_seeds):
        seed_area[s] = _area(boxes, seeds[s])
    coord_sum = np.zeros((num_seeds, 4), np.float32)
    weight_sum = np.zeros(num_seeds, np.float32)
    count = np.zeros(num_seeds, np.float32)
    zero = np.float32(0.0)
    one = np.float32(1.0)
    for i in range(n):
        area_i = _area(boxes, i)
        best_iou = zero
        best = 0
        for s in range(num_seeds):
            k = seeds[s]
            iou = zero
            if groups[i] == groups[k]:
                inter = _inter(boxes, i, boxes, k)
                iou = inter / max(area_i + seed_area[s] - inter, eps)
            if s == 0 or iou > best_iou:
                best_iou = iou
                best = s
        member = best_iou >= threshold32
        if min_relative_score > zero:
            member = member and scores[i] >= min_relative_score * scores[seeds[best]]
        m = one if member else zero
        w = scores[i] * m
        for c in range(4):
            coord_sum[best, c] += boxes[i, c] * w
        weight_sum[best] += w
        count[best] += m
    fused = np.empty((num_seeds, 4), np.float32)
    for s in range(num_seeds):
        d = max(weight_sum[s], eps)
        for c in range(4):
            fused[s, c] = coord_sum[s, c] / d
    return fused, weight_sum, count, seeds


@_jit
def _wbf(boxes, scores, labels, threshold, threshold32, class_agnostic, score_max, mrs):
    if boxes.shape[0] <= 1:
        return boxes, scores, labels
    groups = _class_groups(labels, class_agnostic)
    fused, weight_sum, count, seeds = _wbf_clusters(
        boxes, scores, groups, threshold, threshold32, mrs
    )
    if score_max:
        fused_scores = scores[seeds]
    else:
        fused_scores = np.empty(seeds.shape[0], np.float32)
        one = np.float32(1.0)
        for s in range(seeds.shape[0]):
            fused_scores[s] = weight_sum[s] / max(count[s], one)
    return fused, fused_scores, labels[seeds]


@_jit
def _batched_nms(boxes, scores, labels, threshold, class_agnostic):
    if boxes.shape[0] == 0:
        return boxes, scores, labels
    keep = _grouped_nms(boxes, scores, _class_groups(labels, class_agnostic), threshold)
    return boxes[keep], scores[keep], labels[keep]


# ------------------------------------------------------------------------ whole-view gate


@_jit
def _gate_keep(boxes, labels, tile_ids, trunc, tol, min_inside, class_agnostic):
    """``easi.postprocess.drop_covered_cut_boxes``: indices kept."""
    n = boxes.shape[0]
    eps = np.float32(1e-7)
    cut = np.zeros(n, np.bool_)
    num_cut = 0
    for i in range(n):
        cut[i] = trunc[i, 0] or trunc[i, 1] or trunc[i, 2] or trunc[i, 3]
        if cut[i]:
            num_cut += 1
    if num_cut == 0 or num_cut == n:
        return np.arange(n)
    keep = np.ones(n, np.bool_)
    for r in range(n):
        if not cut[r]:
            continue
        piece_area = max(_area(boxes, r), eps)
        for c in range(n):
            if cut[c] or tile_ids[r] == tile_ids[c]:
                continue
            if not class_agnostic and labels[r] != labels[c]:
                continue
            if not _inter(boxes, r, boxes, c) / piece_area >= min_inside:
                continue
            past = (
                (trunc[r, 0] and boxes[r, 0] - boxes[c, 0] > tol)
                or (trunc[r, 1] and boxes[r, 1] - boxes[c, 1] > tol)
                or (trunc[r, 2] and boxes[c, 2] - boxes[r, 2] > tol)
                or (trunc[r, 3] and boxes[c, 3] - boxes[r, 3] > tol)
            )
            if past:
                keep[r] = False
                break
    return _where(keep)


# ----------------------------------------------------------------------------- seam fusion


@_jit
def _edge_links(boxes, trunc, i, j, tol, min_parallel_iou):
    """``_directional_links`` over the four tile edges for one pair: ``(crosses, mutual)``."""
    eps = np.float32(1e-7)
    crosses = False
    mutual = False
    for e in range(4):
        if e < 2:
            lo, hi, par_lo, par_hi = 0, 2, 1, 3
        else:
            lo, hi, par_lo, par_hi = 1, 3, 0, 2
        if e == 0:
            cut_side, facing = 2, 0  # RIGHT, LEFT
        elif e == 1:
            cut_side, facing = 0, 2  # LEFT, RIGHT (mirrored)
        elif e == 2:
            cut_side, facing = 3, 1  # BOTTOM, TOP
        else:
            cut_side, facing = 1, 3  # TOP, BOTTOM (mirrored)
        lo_i, hi_i, lo_j, hi_j = boxes[i, lo], boxes[i, hi], boxes[j, lo], boxes[j, hi]
        if e % 2 == 1:
            lo_i, hi_i, lo_j, hi_j = -hi_i, -lo_i, -hi_j, -lo_j
        limit = hi_i + tol
        if not (trunc[i, cut_side] and hi_j > limit and lo_j < limit):
            continue
        crosses = True
        if mutual or not (trunc[j, facing] and lo_j > lo_i):
            continue
        pi_lo, pi_hi = boxes[i, par_lo], boxes[i, par_hi]
        pj_lo, pj_hi = boxes[j, par_lo], boxes[j, par_hi]
        inter = _clamp0(min(pi_hi, pj_hi) - max(pi_lo, pj_lo))
        len_i = _clamp0(pi_hi - pi_lo)
        len_j = _clamp0(pj_hi - pj_lo)
        if trunc[i, par_lo] or trunc[i, par_hi] or trunc[j, par_lo] or trunc[j, par_hi]:
            agreement = inter / max(min(len_i, len_j), eps)
        else:
            agreement = inter / max(len_i + len_j - inter, eps)
        if agreement >= min_parallel_iou:
            mutual = True
    return crosses, mutual


@_jit
def _shared_region(boxes, box_windows, trunc, i, j, tol, two_tol, max_edge_gap):
    """``_shared_region_agreement`` for one pair: ``(agree, has_region)``."""
    lt = np.empty(2, np.float32)
    rb = np.empty(2, np.float32)
    for a in range(2):
        lt[a] = max(box_windows[i, a], box_windows[j, a])
        rb[a] = min(box_windows[i, a + 2], box_windows[j, a + 2])
    has_region = rb[0] - lt[0] > tol and rb[1] - lt[1] > tol
    if not has_region:
        return False, False
    ci = np.empty(4, np.float32)
    cj = np.empty(4, np.float32)
    for k in range(4):
        a = k % 2
        ci[k] = min(max(boxes[i, k], lt[a]), rb[a])
        cj[k] = min(max(boxes[j, k], lt[a]), rb[a])
    evidence = False
    for k in range(4):
        a = k % 2
        if k < 2:
            seen_i = boxes[i, k] > lt[a] + tol
            seen_j = boxes[j, k] > lt[a] + tol
        else:
            seen_i = boxes[i, k] < rb[a] - tol
            seen_j = boxes[j, k] < rb[a] - tol
        if seen_i and not trunc[i, k] and seen_j and not trunc[j, k]:
            evidence = True
    if not evidence:
        return False, True
    for a in range(2):
        size_i = ci[a + 2] - ci[a]
        size_j = cj[a + 2] - cj[a]
        if not (size_i > tol and size_j > tol):
            return False, True
        allowed = max(max(size_i, size_j) * max_edge_gap, two_tol)
        if not (abs(ci[a] - cj[a]) <= allowed and abs(ci[a + 2] - cj[a + 2]) <= allowed):
            return False, True
    return True, True


@_jit
def _seen_by_a_window(boxes, i, j, win, tol):
    """``_seam_seen_by_a_window`` for one pair."""
    lt_x = max(boxes[i, 0], boxes[j, 0])
    lt_y = max(boxes[i, 1], boxes[j, 1])
    rb_x = min(boxes[i, 2], boxes[j, 2])
    rb_y = min(boxes[i, 3], boxes[j, 3])
    cut_x = abs(rb_x - lt_x) <= abs(rb_y - lt_y)
    lo_x, hi_x = min(lt_x, rb_x), max(lt_x, rb_x)
    lo_y, hi_y = min(lt_y, rb_y), max(lt_y, rb_y)
    for t in range(win.shape[0]):
        if cut_x:
            ok_x = win[t, 0] < lo_x - tol and win[t, 2] > hi_x + tol
            ok_y = win[t, 1] <= lo_y and win[t, 3] >= hi_y
        else:
            ok_x = win[t, 0] <= lo_x and win[t, 2] >= hi_x
            ok_y = win[t, 1] < lo_y - tol and win[t, 3] > hi_y + tol
        if ok_x and ok_y:
            return True
    return False


@_jit
def _find(parent, i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


@_jit
def _absorb_whole_tile_boxes(boxes, scores, labels, whole_tile, class_agnostic):
    """``easi.postprocess._absorb_whole_tile_boxes``."""
    n = boxes.shape[0]
    eps = np.float32(1e-7)
    min_containment = np.float32(0.9)
    any_whole = False
    for i in range(n):
        any_whole = any_whole or whole_tile[i]
    if not any_whole:
        return boxes, scores, labels
    area = np.empty(n, np.float32)
    for i in range(n):
        area[i] = _area(boxes, i)
    keep = np.ones(n, np.bool_)
    for r in range(n):
        if not whole_tile[r]:
            continue
        for c in range(n):
            if whole_tile[c] or (not class_agnostic and labels[r] != labels[c]):
                continue
            if _inter(boxes, r, boxes, c) / max(min(area[r], area[c]), eps) >= min_containment:
                keep[r] = False
                break
    idx = _where(keep)
    return boxes[idx], scores[idx], labels[idx]


@_jit
def _seam_fuse(boxes, scores, labels, tile_ids, trunc, win, tol, two_tol, mpi, gap, ca):
    """``easi.postprocess.seam_fuse``."""
    n = boxes.shape[0]
    cut = np.zeros(n, np.bool_)
    any_cut = False
    for i in range(n):
        cut[i] = trunc[i, 0] or trunc[i, 1] or trunc[i, 2] or trunc[i, 3]
        any_cut = any_cut or cut[i]
    if n < 2 or not any_cut:
        return boxes, scores, labels

    canvas = _canvas(win)
    box_windows = np.empty((n, 4), np.float32)
    whole_tile = np.zeros(n, np.bool_)
    for i in range(n):
        t = tile_ids[i]
        for k in range(4):
            box_windows[i, k] = canvas[k] if t < 0 else win[t, k]
        whole_tile[i] = t >= 0
        for k in range(4):
            if not abs(boxes[i, k] - box_windows[i, k]) <= tol:
                whole_tile[i] = False

    parent = np.arange(n)
    involved = np.zeros(n, np.bool_)
    for r in range(n):
        if not cut[r]:
            continue
        for j in range(n):
            if tile_ids[r] == tile_ids[j] or (not ca and labels[r] != labels[j]):
                continue
            crosses, mutual = _edge_links(boxes, trunc, r, j, tol, mpi)
            if not (crosses or mutual):
                continue
            agree, has_region = _shared_region(boxes, box_windows, trunc, r, j, tol, two_tol, gap)
            link = crosses and agree
            if not link and mutual and not has_region:
                link = not _seen_by_a_window(boxes, r, j, win, tol)
            if link:
                involved[r] = True
                involved[j] = True
                a = _find(parent, r)
                b = _find(parent, j)
                if a < b:
                    parent[b] = a
                elif b < a:
                    parent[a] = b

    num_involved = 0
    for i in range(n):
        if involved[i]:
            num_involved += 1
    if num_involved == 0:
        return _absorb_whole_tile_boxes(boxes, scores, labels, whole_tile, ca)

    # One merged box per component (root = smallest member index, in ascending order).
    slot = np.full(n, -1, np.int64)
    num_roots = 0
    for i in range(n):
        if involved[i] and _find(parent, i) == i:
            slot[i] = num_roots
            num_roots += 1
    num_keep = n - num_involved
    total = num_keep + num_roots
    out_boxes = np.empty((total, 4), np.float32)
    out_scores = np.empty(total, np.float32)
    out_labels = np.empty(total, labels.dtype)
    out_whole = np.zeros(total, np.bool_)
    filled = np.zeros(num_roots, np.bool_)
    k = 0
    for i in range(n):
        if not involved[i]:
            out_boxes[k] = boxes[i]
            out_scores[k] = scores[i]
            out_labels[k] = labels[i]
            out_whole[k] = whole_tile[i]
            k += 1
            continue
        s = num_keep + slot[_find(parent, i)]
        if not filled[s - num_keep]:
            filled[s - num_keep] = True
            out_boxes[s] = boxes[i]
            out_scores[s] = scores[i]
            out_labels[s] = labels[i]
            continue
        out_boxes[s, 0] = min(out_boxes[s, 0], boxes[i, 0])
        out_boxes[s, 1] = min(out_boxes[s, 1], boxes[i, 1])
        out_boxes[s, 2] = max(out_boxes[s, 2], boxes[i, 2])
        out_boxes[s, 3] = max(out_boxes[s, 3], boxes[i, 3])
        if scores[i] > out_scores[s]:
            out_scores[s] = scores[i]
            out_labels[s] = labels[i]
    return _absorb_whole_tile_boxes(out_boxes, out_scores, out_labels, out_whole, ca)


# ------------------------------------------------------------------------ edge clean-up


@_jit
def _drop_edge_pieces(boxes, scores, labels, win, tol, tiers, class_agnostic):
    """``easi.postprocess.drop_edge_pieces``. ``tiers`` is ``[K, 5]`` float32: min inside,
    max ratio (NaN: "the other scores higher"), min extension, max misalignment (NaN: none),
    any class (1/0)."""
    n = boxes.shape[0]
    if n < 2:
        return boxes, scores, labels
    t_count = win.shape[0]
    canvas = _canvas(win)
    inner = np.empty((t_count, 4), np.bool_)
    for t in range(t_count):
        inner[t, 0] = win[t, 0] > canvas[0]
        inner[t, 1] = win[t, 1] > canvas[1]
        inner[t, 2] = win[t, 2] < canvas[2]
        inner[t, 3] = win[t, 3] < canvas[3]
    # _cut_sides: which sides a containing window may have cut, and the mean cut line.
    cut = np.zeros((n, 4), np.bool_)
    coord = np.empty((n, 4), np.float32)
    is_piece = np.zeros(n, np.bool_)
    for i in range(n):
        total = np.zeros(4, np.float32)
        hits = np.zeros(4, np.int64)
        for t in range(t_count):
            inside = (
                boxes[i, 0] >= win[t, 0] - tol
                and boxes[i, 1] >= win[t, 1] - tol
                and boxes[i, 2] <= win[t, 2] + tol
                and boxes[i, 3] <= win[t, 3] + tol
            )
            if not inside:
                continue
            for k in range(4):
                if inner[t, k] and abs(boxes[i, k] - win[t, k]) <= tol:
                    total[k] += win[t, k]
                    hits[k] += 1
        for k in range(4):
            if hits[k]:
                cut[i, k] = True
                is_piece[i] = True
                coord[i, k] = total[k] / np.float32(hits[k])
            else:
                coord[i, k] = np.float32(np.nan)
    if not is_piece.any():
        return boxes, scores, labels

    tiny = np.float32(1e-9)
    zero = np.float32(0.0)
    neg_inf = np.float32(-np.inf)
    area = np.empty(n, np.float32)
    length = np.empty((n, 4), np.float32)
    for i in range(n):
        area[i] = max((boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1]), tiny)
        length[i, 0] = boxes[i, 2] - boxes[i, 0]
        length[i, 1] = boxes[i, 3] - boxes[i, 1]
        length[i, 2] = length[i, 0]
        length[i, 3] = length[i, 1]
    num_tiers = tiers.shape[0]
    keep = np.ones(n, np.bool_)
    beyond = np.empty(4, np.float32)
    for r in range(n):
        if not is_piece[r]:
            continue
        for c in range(n):
            if r == c:
                continue
            inside = _inter(boxes, r, boxes, c) / area[r]
            beyond[0] = coord[r, 0] - boxes[c, 0]
            beyond[1] = coord[r, 1] - boxes[c, 1]
            beyond[2] = boxes[c, 2] - coord[r, 2]
            beyond[3] = boxes[c, 3] - coord[r, 3]
            past = False
            extension = neg_inf
            misalign = neg_inf
            for k in range(4):
                if cut[r, k]:
                    past = past or beyond[k] > tol
                    extension = _amax_nan(extension, beyond[k] / length[r, k])
                    misalign = _amax_nan(misalign, zero)
                else:
                    extension = _amax_nan(extension, neg_inf / length[r, k])
                    offset = abs(boxes[r, k] - boxes[c, k]) / length[r, k]
                    misalign = _amax_nan(misalign, offset)
            if not past:
                continue
            same_class = labels[c] == labels[r]
            higher = scores[c] > scores[r]
            ratio = scores[r] / max(scores[c], tiny)
            for q in range(num_tiers):
                if not (inside >= tiers[q, 0] and extension >= tiers[q, 2]):
                    continue
                max_ratio = tiers[q, 1]
                if max_ratio != max_ratio:
                    if not higher:
                        continue
                elif not ratio <= max_ratio:
                    continue
                if not (tiers[q, 4] > zero or class_agnostic or same_class):
                    continue
                max_misalign = tiers[q, 3]
                if max_misalign == max_misalign and not misalign <= max_misalign:
                    continue
                keep[r] = False
                break
            if not keep[r]:
                break
    idx = _where(keep)
    return boxes[idx], scores[idx], labels[idx]


# ---------------------------------------------------------------------------------- fuse


@_jit
def fuse_arrays(
    boxes, scores, labels, tile_ids, trunc, win, seam, final_nms, threshold, threshold32,
    class_agnostic, tol, two_tol, min_parallel_iou, max_edge_gap, per_tile_nms, score_max,
    min_relative_score, seam_min_score, gate, gate_class_agnostic, gate_min_inside, tiers,
):  # fmt: skip
    """``easi.postprocess.fuse`` on NumPy arrays (options already resolved). ``seam_min_score``
    and ``min_relative_score`` are float32, 0 when off; ``tiers`` has no rows when the edge
    clean-up is off."""
    keep = np.empty(boxes.shape[0], np.bool_)
    for i in range(boxes.shape[0]):
        keep[i] = boxes[i, 2] > boxes[i, 0] and boxes[i, 3] > boxes[i, 1]
    idx = _where(keep)
    boxes, scores, labels = boxes[idx], scores[idx], labels[idx]
    tile_ids, trunc = tile_ids[idx], trunc[idx]
    if per_tile_nms:
        idx = _tile_nms_keep(boxes, scores, labels, tile_ids, win, threshold, class_agnostic)
        boxes, scores, labels = boxes[idx], scores[idx], labels[idx]
        tile_ids, trunc = tile_ids[idx], trunc[idx]

    if not seam:
        if final_nms:
            return _batched_nms(boxes, scores, labels, threshold, class_agnostic)
        return _wbf(boxes, scores, labels, threshold, threshold32, class_agnostic, score_max,
                    min_relative_score)  # fmt: skip

    if gate:
        idx = _gate_keep(boxes, labels, tile_ids, trunc, tol, gate_min_inside,
                         gate_class_agnostic)  # fmt: skip
        boxes, scores, labels = boxes[idx], scores[idx], labels[idx]
        tile_ids, trunc = tile_ids[idx], trunc[idx]
    weak = np.zeros(boxes.shape[0], np.bool_)
    if seam_min_score > np.float32(0.0):
        for i in range(boxes.shape[0]):
            weak[i] = scores[i] < seam_min_score
    strong_idx = _where(~weak)
    weak_idx = _where(weak)
    merged_boxes, merged_scores, merged_labels = _seam_fuse(
        boxes[strong_idx], scores[strong_idx], labels[strong_idx], tile_ids[strong_idx],
        trunc[strong_idx], win, tol, two_tol, min_parallel_iou, max_edge_gap, class_agnostic,
    )  # fmt: skip
    boxes = np.concatenate((merged_boxes, boxes[weak_idx]))
    scores = np.concatenate((merged_scores, scores[weak_idx]))
    labels = np.concatenate((merged_labels, labels[weak_idx]))
    if final_nms:
        boxes, scores, labels = _batched_nms(boxes, scores, labels, threshold, class_agnostic)
    else:
        boxes, scores, labels = _wbf(boxes, scores, labels, threshold, threshold32,
                                     class_agnostic, score_max, min_relative_score)  # fmt: skip
    if tiers.shape[0] == 0:
        return boxes, scores, labels
    return _drop_edge_pieces(boxes, scores, labels, win, tol, tiers, class_agnostic)


@_jit
def merge_view_arrays(boxes, scores, labels, tile_ids, threshold, threshold32, class_agnostic):
    """WBF clusters of :func:`easi.postprocess.merge_views`: ``(fused boxes, seeds)``."""
    groups = _tile_class_groups(tile_ids, labels, class_agnostic)
    fused, _, _, seeds = _wbf_clusters(
        boxes, scores, groups, threshold, threshold32, np.float32(0.0)
    )
    return fused, seeds


# ------------------------------------------------------------------------- torch wrappers


def _np(t: torch.Tensor) -> np.ndarray:
    return t.contiguous().numpy()


def fuse(
    detections, windows, seam, final_nms, iou_threshold, class_agnostic, edge_tolerance,
    min_parallel_iou, max_edge_gap, per_tile_nms, score_max, min_relative_score,
    seam_min_score, whole_view_gate, whole_view_min_inside, tiers,
):  # fmt: skip
    """:func:`fuse_arrays` on CPU tensors (options resolved by ``easi.postprocess.fuse``)."""
    nan = float("nan")
    tier_rows = np.array(
        [[inside, nan if ratio is None else ratio, extension,
          nan if misalign is None else misalign, float(any_class)]
         for inside, ratio, extension, misalign, any_class in tiers],
        dtype=np.float32,
    ).reshape(-1, 5)  # fmt: skip
    f32 = np.float32
    boxes, scores, labels = fuse_arrays(
        *(_np(t) for t in detections), _np(windows.to(torch.float32)), bool(seam),
        bool(final_nms), float(iou_threshold), f32(iou_threshold), bool(class_agnostic),
        f32(edge_tolerance), f32(2 * edge_tolerance), f32(min_parallel_iou), f32(max_edge_gap),
        bool(per_tile_nms), bool(score_max), f32(max(min_relative_score, 0.0)),
        f32(max(seam_min_score, 0.0)), whole_view_gate != "off",
        bool(class_agnostic or whole_view_gate == "any"), f32(whole_view_min_inside), tier_rows,
    )  # fmt: skip
    return torch.from_numpy(boxes), torch.from_numpy(scores), torch.from_numpy(labels)


def merge_view_clusters(boxes, scores, labels, tile_ids, iou_threshold, class_agnostic):
    """:func:`merge_view_arrays` on CPU tensors: ``(fused boxes, seed indices)``."""
    fused, seeds = merge_view_arrays(
        _np(boxes), _np(scores), _np(labels), _np(tile_ids), float(iou_threshold),
        np.float32(iou_threshold), bool(class_agnostic),
    )  # fmt: skip
    return torch.from_numpy(fused), torch.from_numpy(seeds)
