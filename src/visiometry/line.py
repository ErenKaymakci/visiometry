"""Line measurement: calipers across a nominal segment -> subpixel edges -> RANSAC -> fit."""

from __future__ import annotations

import math

import numpy as np

from .edges import find_edges, sample
from .fit import FitError, line_residuals, ransac_line
from .results import EdgePoints, LineResult, _nan_points


def default_calipers(length: float) -> int:
    """About one caliper per 2 px of length, clipped to 8..400."""
    return int(np.clip(round(length / 2.0), 8, 400))


def measure_line(
    image,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    search: float = 10.0,
    n_calipers: int | None = None,
    caliper_width: int = 5,
    smooth: float = 1.0,
    polarity: str = "any",
    select: str = "strongest",
    rel_threshold: float = 0.25,
    subpixel: str = "gauss",
    interp: str = "bspline",
    threshold: float = 1.0,
    seed: int | None = 0,
    debug: dict | None = None,
) -> LineResult:
    """Measure a straight edge near the nominal segment ``start`` -> ``end``.

    Calipers are spread evenly along the segment. Each one searches ``search`` px
    to both sides along the normal; the normal points to the **right-hand side
    when walking start -> end on screen**, and ``polarity`` refers to that
    direction. Each caliper averages ``caliper_width`` samples (1 px apart) along
    the line. A straight edge has no curvature bias, so no correction is applied.

    Other parameters as in :func:`visiometry.measure_circle`.
    """
    p0 = np.asarray(start, np.float64)
    p1 = np.asarray(end, np.float64)
    d = p1 - p0
    length = float(np.hypot(*d))
    if not length > 0:
        raise ValueError("start and end must differ")
    if not search > 0:
        raise ValueError("search must be > 0")
    u = d / length
    nrm = np.array([-u[1], u[0]])
    if n_calipers is None:
        n_calipers = default_calipers(length)
    if n_calipers < 2:
        raise ValueError("n_calipers must be >= 2")

    along = length * (np.arange(n_calipers) + 0.5) / n_calipers
    s = np.arange(-math.floor(search), math.floor(search) + 1, dtype=np.float64)
    t = np.arange(caliper_width) - (caliper_width - 1) / 2.0
    # (caliper, position across, sample along)
    base = p0[None, None, None, :] + (along[:, None, None] + t[None, None, :])[..., None] * u
    pts = base + s[None, :, None, None] * nrm
    X, Y = pts[..., 0], pts[..., 1]
    prof = sample(image, X, Y, interp).mean(axis=2)
    edge = find_edges(
        prof,
        smooth=smooth,
        polarity=polarity,
        select=select,
        rel_threshold=rel_threshold,
        subpixel=subpixel,
    )
    off = s[0] + edge["pos"]
    cxy = p0 + along[:, None] * u
    px = cxy[:, 0] + off * nrm[0]
    py = cxy[:, 1] + off * nrm[1]
    valid = edge["valid"]

    if debug is not None:
        mid = (caliper_width - 1) // 2
        debug.update(
            kind="line", s=s, profile=prof, X=X[:, :, mid], Y=Y[:, :, mid], along=along,
            u=u, normal=nrm, half_width=(caliper_width - 1) / 2.0, **edge,
        )  # fmt: skip

    try:
        (q, v), inl_v = ransac_line(np.c_[px[valid], py[valid]], threshold=threshold, seed=seed)
    except FitError as e:
        ep = _nan_points(n_calipers)
        ep.x, ep.y, ep.valid = px, py, valid
        nan2 = np.full(2, np.nan)
        return LineResult(
            nan2, nan2.copy(), nan2.copy(), nan2.copy(), np.nan, 0, int(valid.sum()), n_calipers,
            ep, ok=False, message=str(e),
        )  # fmt: skip

    if np.dot(v, u) < 0:  # orient like start -> end
        v = -v
    inl = np.zeros(n_calipers, bool)
    inl[np.flatnonzero(valid)] = inl_v
    res = np.full(n_calipers, np.nan)
    res[valid] = line_residuals(np.c_[px[valid], py[valid]], (q, v))
    rms = float(np.sqrt(np.mean(res[inl] ** 2)))

    def project(p):
        return q + np.dot(p - q, v) * v

    ep = EdgePoints(px, py, edge["amplitude"], valid, inl, res)
    n_in = int(inl.sum())
    ok = n_in >= max(2, n_calipers // 2)
    return LineResult(
        project(0.5 * (p0 + p1)), v, project(p0), project(p1), rms, n_in, int(valid.sum()),
        n_calipers, ep, ok=ok, message="" if ok else "fewer than half of the calipers are inliers",
    )  # fmt: skip
