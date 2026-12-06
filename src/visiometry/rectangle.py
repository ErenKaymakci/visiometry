"""Rectangle measurement: each side is measured like a line (calipers -> subpixel
edges -> RANSAC), then the four sides are fitted together as one rectangle with
right angles."""

from __future__ import annotations

import math

import numpy as np

from .fit import FitError, fit_rectangle, rectangle_residuals
from .line import default_calipers, measure_line
from .results import EdgePoints, RectangleResult

SIDES = ("top", "right", "bottom", "left")


def _side_consensus(xy, side, valid, inl, rect, threshold):
    """Re-select every side's inliers with the rectangle's orientation held fixed.

    A per-side line RANSAC lets each side tilt freely, so a blob sitting on an edge
    can pull a tilted line through its distorted points. Here the orientation comes
    from the joint fit (dominated by the good sides) and each side only chooses its
    offset: a 1D MSAC over the points' distances to the side, with the threshold set
    to 3x the measured edge noise. Then the four sides are re-fitted together.
    """
    res = np.full(len(xy), np.nan)
    for _ in range(5):
        res[valid] = rectangle_residuals(xy[valid], side[valid], rect)
        r = res[inl]
        sigma = 1.4826 * np.median(np.abs(r - np.median(r)))
        t = min(threshold, max(3.0 * sigma, 0.1 * threshold))
        new = np.zeros_like(inl)
        for k in range(4):
            idx = np.flatnonzero(valid & (side == k))
            d = res[idx]
            cost = np.minimum((d[:, None] - d[None, :]) ** 2, t * t).sum(axis=0)
            new[idx] = np.abs(d - d[np.argmin(cost)]) <= t
        if any((new & (side == k)).sum() < 2 for k in range(4)) or np.array_equal(new, inl):
            break
        inl = new
        rect = fit_rectangle([xy[inl & (side == k)] for k in range(4)])
    return rect, inl


def measure_rectangle(
    image,
    center: tuple[float, float],
    size: tuple[float, float],
    angle: float = 0.0,
    *,
    search: float = 8.0,
    calipers_per_side: int | None = None,
    caliper_width: int = 5,
    corner_margin: float | None = None,
    smooth: float = 1.0,
    polarity: str = "any",
    select: str = "strongest",
    rel_threshold: float = 0.25,
    subpixel: str = "gauss",
    interp: str = "bspline",
    threshold: float = 1.0,
    seed: int | None = 0,
    debug: dict | None = None,
) -> RectangleResult:
    """Measure a rectangle near the nominal one given by ``center``,
    ``size = (width, height)`` and ``angle`` [deg] of the width direction.

    Each side is measured like :func:`visiometry.measure_line`: calipers across the
    side search ``±search`` px along its outward normal (``polarity`` refers to
    walking outwards) and a RANSAC line fit rejects outliers on that side. Calipers
    closer than ``corner_margin`` px to a corner are skipped, where the adjacent side
    would interfere (default: ``search + 2``, at most a quarter of the side). The
    inliers of all four sides are then fitted together as one rectangle with right
    angles (:func:`visiometry.fit_rectangle`), and each side's inliers are chosen
    again with that orientation held fixed, so that clutter on one side cannot tilt
    it (see ``_side_consensus``).

    ``calipers_per_side`` defaults to one caliper per 2 px of side length. Other
    parameters as in :func:`visiometry.measure_circle`.
    """
    w, h = map(float, size)
    if not (w > 0 and h > 0):
        raise ValueError("size must be positive")
    if not search > 0:
        raise ValueError("search must be > 0")
    c = np.array(center, np.float64)
    ta = math.radians(angle)
    u = np.array([math.cos(ta), math.sin(ta)])
    v = np.array([-u[1], u[0]])
    # outward normal, side midpoint, side length; order top, right, bottom, left
    geo = [(-v, c - v * h / 2, w), (u, c + u * w / 2, h), (v, c + v * h / 2, w),
           (-u, c - u * w / 2, h)]  # fmt: skip
    kw = dict(search=search, caliper_width=caliper_width, smooth=smooth, polarity=polarity,
              select=select, rel_threshold=rel_threshold, subpixel=subpixel, interp=interp,
              threshold=threshold,
              seed=seed)  # fmt: skip

    parts, dbgs = [], []
    for normal, mid, length in geo:
        margin = corner_margin if corner_margin is not None else min(search + 2, 0.25 * length)
        half = length / 2 - margin
        if half <= 0:
            raise ValueError("corner_margin leaves no room for calipers")
        d = np.array([normal[1], -normal[0]])  # measure_line's normal is right of d
        n = calipers_per_side or default_calipers(2 * half)
        dbg: dict = {}
        r = measure_line(image, mid - half * d, mid + half * d, n_calipers=n, debug=dbg, **kw)
        parts.append(r)
        dbgs.append(dbg)

    side = np.concatenate([np.full(len(p.edge_points), k) for k, p in enumerate(parts)])
    ep_all = [p.edge_points for p in parts]
    px = np.concatenate([e.x for e in ep_all])
    py = np.concatenate([e.y for e in ep_all])
    valid = np.concatenate([e.valid for e in ep_all])
    inl = np.concatenate([e.inlier for e in ep_all])
    amp = np.concatenate([e.amplitude for e in ep_all])
    xy = np.c_[px, py]
    n_cal = len(side)

    if debug is not None:
        debug.update(
            kind="rectangle", s=dbgs[0]["s"],
            half_width=dbgs[0]["half_width"],
            u=np.concatenate([np.tile(g["u"], (len(g["pos"]), 1)) for g in dbgs]),
            threshold=np.concatenate([np.full(len(g["pos"]), g["threshold"]) for g in dbgs]),
            side=side,
            **{k: np.concatenate([g[k] for g in dbgs])
               for k in ("profile", "X", "Y", "pos", "amplitude", "width2", "valid", "index",
                         "signal")},
        )  # fmt: skip

    message = ""
    try:
        if any((inl & (side == k)).sum() < 2 for k in range(4)):
            bad = [SIDES[k] for k in range(4) if (inl & (side == k)).sum() < 2]
            raise FitError("no edge found on side(s): " + ", ".join(bad))
        rect = fit_rectangle([xy[inl & (side == k)] for k in range(4)])
        rect, inl = _side_consensus(xy, side, valid, inl, rect, threshold)
    except FitError as e:
        nan = float("nan")
        res = np.full(n_cal, np.nan)
        ep = EdgePoints(px, py, amp, valid, np.zeros(n_cal, bool), res)
        return RectangleResult(nan, nan, nan, nan, nan, nan, 0, int(valid.sum()), n_cal, ep,
                               side, ok=False, message=str(e))  # fmt: skip

    res = np.full(n_cal, np.nan)
    res[valid] = rectangle_residuals(xy[valid], side[valid], rect)
    rms = float(np.sqrt(np.mean(res[inl] ** 2)))
    n_in = int(inl.sum())
    side_ok = all((inl & (side == k)).sum() >= 0.5 * (side == k).sum() for k in range(4))
    ok = side_ok and n_in >= n_cal // 2
    if not message and not ok:
        message = "fewer than half of the calipers on a side are inliers"
    ep = EdgePoints(px, py, amp, valid, inl, res)
    return RectangleResult(*rect, rms, n_in, int(valid.sum()), n_cal, ep, side, ok=ok,
                           message=message)  # fmt: skip
