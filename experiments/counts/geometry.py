"""PER-656: group YOLO tissue boxes of one slide into level sections and assign glomerulus detections to them.

Pure geometry (numpy only, no sklearn, no I/O). Handoff: docs/handoffs/2026-12-02_PER-656_recover_N_from_sections.md

    boxes, assignment, raw_inside = sections(slide, yolo_conf, merge_rule, d_merge_um)

slide (dict)
    'boxes'  list/array of [x0, y0, x1, y1, confidence], level-0 px, suppressed_contained boxes ALREADY removed
    'xy'     ndarray (N, 2): kept glomerulus centres, level-0 px
    'mpp_x', 'mpp_y'  um per level-0 px;  'width', 'height'  level-0 px

returns
    boxes       list of [x0, y0, x1, y1, n_yolo_merged]; floats and an int; sorted by (centre x, centre y), stable
                (same ordering as tools/glom_check/section_proposals.py); empty list if there is nothing.
    assignment  int64 array (N,): 0-based index into `boxes`, -1 = outside every section. Unique per detection.
    raw_inside  bool array (N,): centre lies in the UNION of the raw boxes with confidence >= yolo_conf (before any merging).

Containment is half-open, x0 <= cx < x1 and y0 <= cy < y1 (as in section_proposals.py). Boxes with a non-finite
coordinate or confidence are dropped; inverted corners are swapped. Detections with non-finite centres are outside.

Assignment when merged boxes overlap (deterministic): among the boxes containing the centre, take the one with the
smallest normalised centre distance max(|cx - bx| / (w/2), |cy - by| / (h/2)) (bx, by = box centre); ties go to the
lowest box index in the sorted output order.

merge_rule (confidence filter first: keep boxes with confidence >= yolo_conf)
  'overlap'     Faithful port of section_proposals.merge(): repeat { find the first pair (i < j, input order) with
                IoU >= 0.3 or intersection / smaller area >= 0.7; replace box i by the union rectangle, delete j } until
                no pair matches. n = number of raw boxes merged. d_merge_um is ignored (rule is d = 0). Input order
                matters, as in the original. Only deviation: the original divides by zero on zero-area boxes, here
                they never overlap-merge.
  'isotropic'   Single-linkage to a fixed point: two boxes join when their Euclidean edge-to-edge gap in um,
                sqrt((gx*mpp_x)^2 + (gy*mpp_y)^2) with gx, gy the px gaps along x and y (0 if the intervals overlap),
                is <= d_merge_um. The union rectangle is re-tested until stable. Any overlapping or touching pair has
                gap 0, so this is a superset of 'overlap' (for d = 0 it also joins pairs with IoU < 0.3).
  'axis'        Ribbon-axis-aware, one linkage pass then clean-up. Long axis = x if width*mpp_x >= height*mpp_y, else y
                (if width/height are unusable: the extent of the boxes and centres; ties -> x). L = long axis,
                P = perpendicular. For each pair (lengths in um): ovL = overlap along L, gapL / gapP = edge gaps along
                L / P (0 when intervals overlap), frac = ovL / min(lenL_a, lenL_b) (0 if a length is 0).
                    A "stacked strips" : frac >= 0.5  and  gapP <= d_merge_um
                    B "collinear pieces": gapP == 0    and  gapL <= min(300 um, d_merge_um)
                Join when A or B. Strips of one level lie side by side perpendicular to the ribbon and share most of
                their L extent (A, perpendicular pairing limited to d_merge_um). Consecutive levels are separated along
                L with little L overlap, so they do not join; B only bridges a gap of up to 300 um along L, and only
                when the P extents overlap. Components become their bounding boxes (no re-linking of the grown boxes,
                so a grown box cannot start chaining the next level), then the 'overlap' rule runs once to absorb
                heavily overlapping results. d_merge_um = 0 gives touching/overlapping boxes only.
  'projection'  Project the boxes on the long axis (same axis choice as 'axis'), sort by lower edge, and start a new
                cluster when next_lo - running_max_hi > d_merge_um (um; overlaps and gaps <= d join). A cluster's section
                is the bounding box of its boxes (full perpendicular extent), n = its box count. Glomerulus centres
                outside every box stay -1. If NO box passes yolo_conf, fall back to the centres: project them on the
                long axis, split where consecutive centres are more than max(d_merge_um, 3000 um) apart, and use the
                bounding box of each cluster padded by 1 px on every side (so it contains its points under the
                half-open test), n = 0. The 3000 um floor is a heuristic, untuned, because centre-to-centre gaps in one
                section exceed edge gaps.
  Rules other than 'overlap' need valid mpp (if only one of mpp_x / mpp_y is usable it is used for both; if neither,
  ValueError). Only 'projection' has the centre fallback; the other rules return no sections when no box passes.
"""
from __future__ import annotations

import math

import numpy as np

__all__ = ["sections", "long_axis", "MERGE_RULES"]

MERGE_RULES = ("overlap", "isotropic", "axis", "projection")

MERGE_IOU = 0.3                 # same as tools/glom_check/section_proposals.py RULE
MERGE_CONTAINMENT = 0.7
AXIS_MIN_L_OVERLAP = 0.5        # 'axis' rule A: shared fraction of the shorter L extent
AXIS_COLLINEAR_TOL_UM = 300.0   # 'axis' rule B: largest L gap bridged between collinear pieces
FALLBACK_MIN_GAP_UM = 3000.0    # 'projection' centre fallback: smallest split gap
FALLBACK_PAD_PX = 1.0           # 'projection' centre fallback: bbox padding


# ----------------------------------------------------------------------------- inputs
def _prepare(slide, yolo_conf):
    """(rects (B, 4) float, input order, filtered by confidence), (xy (N, 2) float)."""
    raw = slide.get("boxes")
    a = np.asarray([] if raw is None else raw, dtype=np.float64)
    if a.size == 0:
        rects = np.empty((0, 4))
    else:
        if a.ndim == 1:
            a = a[None, :]
        if a.shape[1] < 5:
            raise ValueError("slide['boxes'] rows must be [x0, y0, x1, y1, confidence]")
        a = a[:, :5]
        a = a[np.isfinite(a).all(axis=1) & (a[:, 4] >= yolo_conf)]
        rects = np.column_stack([np.minimum(a[:, 0], a[:, 2]), np.minimum(a[:, 1], a[:, 3]),
                                 np.maximum(a[:, 0], a[:, 2]), np.maximum(a[:, 1], a[:, 3])])
    xy = slide.get("xy")
    xy = np.empty((0, 2)) if xy is None else np.asarray(xy, dtype=np.float64)
    xy = xy.reshape(-1, 2) if xy.size else np.empty((0, 2))
    return rects, xy


def _mpp(slide):
    """(mpp_x, mpp_y) in um/px; one unusable value is replaced by the other."""
    def ok(v):
        try:
            v = float(v)
        except (TypeError, ValueError):
            return None
        return v if math.isfinite(v) and v > 0 else None
    mx, my = ok(slide.get("mpp_x")), ok(slide.get("mpp_y"))
    if mx is None and my is None:
        raise ValueError("valid mpp_x / mpp_y needed for this merge_rule")
    return (mx if mx is not None else my), (my if my is not None else mx)


def long_axis(slide, rects=None, xy=None, mpp=None):
    """0 if the slide is longer along x (physical width >= height), else 1. Falls back to the extent of the
    boxes and centres when width/height are unusable."""
    mx, my = mpp if mpp is not None else _mpp(slide)
    try:
        w, h = float(slide.get("width")), float(slide.get("height"))
    except (TypeError, ValueError):
        w = h = float("nan")
    if math.isfinite(w) and math.isfinite(h) and w > 0 and h > 0:
        return 0 if w * mx >= h * my else 1
    xs, ys = [], []
    if rects is not None and len(rects):
        xs += [rects[:, 0].min(), rects[:, 2].max()]
        ys += [rects[:, 1].min(), rects[:, 3].max()]
    if xy is not None and len(xy):
        fin = np.isfinite(xy).all(axis=1)
        if fin.any():
            xs += [xy[fin, 0].min(), xy[fin, 0].max()]
            ys += [xy[fin, 1].min(), xy[fin, 1].max()]
    if not xs:
        return 0
    return 0 if (max(xs) - min(xs)) * mx >= (max(ys) - min(ys)) * my else 1


# ----------------------------------------------------------------------------- merging helpers
def _overlap_merge(rows):
    """Faithful port of section_proposals.merge(). rows: [x0, y0, x1, y1, n] lists."""
    rows = [list(r) for r in rows]
    while True:
        m = len(rows)
        hit = None
        for i in range(m):
            a = rows[i]
            area_a = (a[2] - a[0]) * (a[3] - a[1])
            for j in range(i + 1, m):
                b = rows[j]
                iw = min(a[2], b[2]) - max(a[0], b[0])
                if iw <= 0:
                    continue
                ih = min(a[3], b[3]) - max(a[1], b[1])
                if ih <= 0:
                    continue
                inter = iw * ih
                area_b = (b[2] - b[0]) * (b[3] - b[1])
                if (inter / (area_a + area_b - inter) >= MERGE_IOU
                        or inter / min(area_a, area_b) >= MERGE_CONTAINMENT):
                    hit = (i, j)
                    break
            if hit:
                break
        if hit is None:
            return rows
        i, j = hit
        a, b = rows[i], rows[j]
        rows[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]), a[4] + b[4]]
        del rows[j]


def _edge_gap(arr, axis, scale):
    """Pairwise (overlap in px, edge gap in um) along one axis; arr columns x0, y0, x1, y1."""
    lo, hi = arr[:, axis], arr[:, axis + 2]
    ov = np.minimum(hi[:, None], hi[None, :]) - np.maximum(lo[:, None], lo[None, :])
    return ov, np.maximum(-ov, 0.0) * scale


def _link(arr, adj):
    """Connected components of the boolean (m, m) matrix `adj`; each becomes its bounding box with summed n.
    Returns (rows, changed). Component order: by smallest member index."""
    m = len(arr)
    parent = list(range(m))

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    ii, jj = np.nonzero(np.triu(adj, 1))
    for i, j in zip(ii.tolist(), jj.tolist()):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)
    groups = {}
    for k in range(m):
        groups.setdefault(find(k), []).append(k)
    if len(groups) == m:
        return arr.tolist(), False
    rows = []
    for root in sorted(groups):
        g = arr[groups[root]]
        rows.append([g[:, 0].min(), g[:, 1].min(), g[:, 2].max(), g[:, 3].max(), g[:, 4].sum()])
    return rows, True


def _merge_isotropic(rows, mx, my, d):
    d2 = d * d
    while len(rows) > 1:
        arr = np.asarray(rows, dtype=np.float64)
        _, gx = _edge_gap(arr, 0, mx)
        _, gy = _edge_gap(arr, 1, my)
        rows, changed = _link(arr, gx * gx + gy * gy <= d2)
        if not changed:
            break
    return rows


def _merge_axis(rows, mx, my, axis, d):
    if len(rows) < 2:
        return rows
    arr = np.asarray(rows, dtype=np.float64)
    perp = 1 - axis
    sL, sP = (mx, my)[axis], (mx, my)[perp]
    ovL, gapL = _edge_gap(arr, axis, sL)
    _, gapP = _edge_gap(arr, perp, sP)
    lenL = (arr[:, axis + 2] - arr[:, axis]) * sL
    shorter = np.minimum(lenL[:, None], lenL[None, :])
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = np.where(shorter > 0, np.maximum(ovL, 0.0) * sL / shorter, 0.0)
    stacked = (frac >= AXIS_MIN_L_OVERLAP) & (gapP <= d)                         # rule A
    collinear = (gapP <= 0.0) & (gapL <= min(AXIS_COLLINEAR_TOL_UM, d))          # rule B
    rows, changed = _link(arr, stacked | collinear)
    return _overlap_merge(rows) if changed else rows


def _project(rects, weights, axis, scale, gap_um):
    """1D clustering along `axis` (um = px * scale). Returns bounding-box rows [x0, y0, x1, y1, sum of weights]."""
    if len(rects) == 0:
        return []
    lo, hi = rects[:, axis] * scale, rects[:, axis + 2] * scale
    order = np.argsort(lo, kind="stable")
    lo_s, hi_s = lo[order], hi[order]
    run_hi = np.maximum.accumulate(hi_s)
    start = np.ones(len(order), dtype=bool)
    start[1:] = (lo_s[1:] - run_hi[:-1]) > gap_um
    starts = np.flatnonzero(start)
    r, w = rects[order], weights[order]
    return np.column_stack([np.minimum.reduceat(r[:, 0], starts), np.minimum.reduceat(r[:, 1], starts),
                            np.maximum.reduceat(r[:, 2], starts), np.maximum.reduceat(r[:, 3], starts),
                            np.add.reduceat(w, starts)]).tolist()


# ----------------------------------------------------------------------------- containment
def _inside(rects, xy):
    """bool (B, N): half-open containment of centres in boxes."""
    cx, cy = xy[:, 0], xy[:, 1]
    return ((cx[None, :] >= rects[:, 0:1]) & (cx[None, :] < rects[:, 2:3])
            & (cy[None, :] >= rects[:, 1:2]) & (cy[None, :] < rects[:, 3:4]))


def _assign(boxes, xy):
    out = np.full(len(xy), -1, dtype=np.int64)
    if not boxes or not len(xy):
        return out
    b = np.asarray(boxes, dtype=np.float64)[:, :4]
    inside = _inside(b, xy)
    if len(b) == 1:
        out[inside[0]] = 0
        return out
    bx, by = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2
    hw = np.maximum((b[:, 2] - b[:, 0]) / 2, 1e-9)
    hh = np.maximum((b[:, 3] - b[:, 1]) / 2, 1e-9)
    dist = np.maximum(np.abs(xy[None, :, 0] - bx[:, None]) / hw[:, None],
                      np.abs(xy[None, :, 1] - by[:, None]) / hh[:, None])
    dist = np.where(inside, dist, np.inf)
    hit = inside.any(axis=0)
    out[hit] = dist.argmin(axis=0)[hit]          # argmin: first minimum -> lowest index on ties
    return out


# ----------------------------------------------------------------------------- entry point
def sections(slide, yolo_conf, merge_rule, d_merge_um=0.0):
    """See the module docstring. Returns (boxes, assignment, raw_inside)."""
    if merge_rule not in MERGE_RULES:
        raise ValueError(f"merge_rule must be one of {MERGE_RULES}, got {merge_rule!r}")
    d = float(d_merge_um)
    if not math.isfinite(d):
        raise ValueError("d_merge_um must be finite")
    d = max(d, 0.0)

    rects, xy = _prepare(slide, yolo_conf)
    raw_inside = (_inside(rects, xy).any(axis=0) if len(rects) and len(xy)
                  else np.zeros(len(xy), dtype=bool))

    base = [r + [1.0] for r in rects.tolist()]
    if merge_rule == "overlap":
        rows = _overlap_merge(base)
    else:
        mpp = _mpp(slide)
        mx, my = mpp
        if merge_rule == "isotropic":
            rows = _merge_isotropic(base, mx, my, d)
        else:
            axis = long_axis(slide, rects, xy, mpp)
            if merge_rule == "axis":
                rows = _merge_axis(base, mx, my, axis, d)
            elif len(rects):                                           # projection on boxes
                rows = _project(rects, np.ones(len(rects)), axis, (mx, my)[axis], d)
            else:                                                      # projection, centre fallback
                pts = xy[np.isfinite(xy).all(axis=1)]
                rows = _project(np.column_stack([pts, pts]), np.zeros(len(pts)), axis, (mx, my)[axis],
                                max(d, FALLBACK_MIN_GAP_UM))
                for r in rows:
                    r[0] -= FALLBACK_PAD_PX
                    r[1] -= FALLBACK_PAD_PX
                    r[2] += FALLBACK_PAD_PX
                    r[3] += FALLBACK_PAD_PX

    rows.sort(key=lambda r: ((r[0] + r[2]) / 2, (r[1] + r[3]) / 2))      # list.sort is stable
    boxes = [[float(r[0]), float(r[1]), float(r[2]), float(r[3]), int(round(r[4]))] for r in rows]
    return boxes, _assign(boxes, xy), raw_inside
