"""Ellipse measurement: calipers across a nominal ellipse -> subpixel edges ->
5-point RANSAC -> direct least-squares ellipse fit."""

from __future__ import annotations

import math

import numpy as np

from .edges import curve_calipers, find_edges, sample
from .fit import FitError, ellipse_normals, ellipse_residuals, fit_ellipse, ransac_ellipse
from .results import EdgePoints, EllipseResult, _nan_points


def ellipse_perimeter(a: float, b: float) -> float:
    """Ramanujan's approximation of the ellipse perimeter."""
    h = ((a - b) / (a + b)) ** 2
    return math.pi * (a + b) * (1 + 3 * h / (10 + math.sqrt(4 - 3 * h)))


def default_calipers(a: float, b: float) -> int:
    """About one caliper per pixel of perimeter, clipped to 16..720."""
    return int(np.clip(round(ellipse_perimeter(a, b)), 16, 720))


def ellipse_frame(ellipse, n: int):
    """``n`` points evenly spaced in arc length on the ellipse, with outward unit
    normals and curvature. Returns (points, normals, curvature)."""
    cx, cy, a, b, ang = ellipse
    t = np.linspace(0.0, 2.0 * np.pi, 4097)
    speed = np.hypot(a * np.sin(t), b * np.cos(t))
    arc = np.r_[0.0, np.cumsum(0.5 * (speed[1:] + speed[:-1]) * np.diff(t))]
    tt = np.interp(arc[-1] * (np.arange(n) + 0.5) / n, arc, t)
    c, s = math.cos(math.radians(ang)), math.sin(math.radians(ang))
    x, y = a * np.cos(tt), b * np.sin(tt)
    pts = np.c_[cx + c * x - s * y, cy + s * x + c * y]
    nx, ny = b * np.cos(tt), a * np.sin(tt)
    nn = np.hypot(nx, ny)
    nrm = np.c_[(c * nx - s * ny) / nn, (s * nx + c * ny) / nn]
    kappa = a * b / (a * a * np.sin(tt) ** 2 + b * b * np.cos(tt) ** 2) ** 1.5
    return pts, nrm, kappa


def measure_ellipse(
    image,
    center: tuple[float, float],
    axes: tuple[float, float],
    angle: float = 0.0,
    *,
    search: float = 8.0,
    n_calipers: int | None = None,
    caliper_width: int = 5,
    smooth: float = 1.0,
    polarity: str = "any",
    select: str = "strongest",
    rel_threshold: float = 0.25,
    subpixel: str = "gauss",
    interp: str = "bspline",
    threshold: float = 1.0,
    iterations: int = 2,
    recenter_tol: float = 0.2,
    curvature_correction: bool | float = True,
    seed: int | None = 0,
    debug: dict | None = None,
) -> EllipseResult:
    """Measure an ellipse near the nominal one given by ``center``, semi-axes
    ``axes = (a, b)`` and ``angle`` [deg] of the ``a`` axis.

    Calipers are placed evenly along the nominal ellipse and search ``±search`` px
    along its normal; ``polarity`` refers to walking outwards. Each caliper averages
    ``caliper_width`` samples along the curve (parallel to it). After a 5-point
    RANSAC the ellipse is re-fitted with the direct least-squares method.

    ``iterations``: maximum passes; the calipers are re-placed on the fitted ellipse
    unless it moved less than ``recenter_tol`` [px]. ``curvature_correction``: True
    estimates the blur σ from the edge width and moves every edge point outward by
    σ²κ/2 (κ = local curvature) before the final fit, removing the inward bias of a
    blurred curved edge; False disables it; a float is a known σ [px].

    Other parameters as in :func:`visiometry.measure_circle`.
    """
    a0, b0 = map(float, axes)
    if not (a0 > 0 and b0 > 0):
        raise ValueError("axes must be positive")
    if not search > 0:
        raise ValueError("search must be > 0")
    nominal = (float(center[0]), float(center[1]), a0, b0, float(angle))
    if n_calipers is None:
        n_calipers = default_calipers(a0, b0)
    if n_calipers < 5:
        raise ValueError("n_calipers must be >= 5")
    s = np.arange(-math.floor(search), math.floor(search) + 1, dtype=np.float64)
    t = np.arange(caliper_width) - (caliper_width - 1) / 2.0

    fitted, inl, message = None, np.zeros(n_calipers, bool), ""
    for _ in range(max(1, iterations)):
        pts, nrm, kappa = ellipse_frame(nominal, n_calipers)
        X, Y = curve_calipers(pts, nrm, kappa, s, t)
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
        px, py = pts[:, 0] + off * nrm[:, 0], pts[:, 1] + off * nrm[:, 1]
        valid = edge["valid"]
        try:
            fitted, inl_v = ransac_ellipse(np.c_[px[valid], py[valid]], threshold, seed=seed)
        except FitError as e:
            fitted, message = None, str(e)
            break
        inl = np.zeros(n_calipers, bool)
        inl[np.flatnonzero(valid)] = inl_v
        moved = max(math.hypot(fitted[0] - nominal[0], fitted[1] - nominal[1]),
                    abs(fitted[2] - nominal[2]), abs(fitted[3] - nominal[3]))  # fmt: skip
        if debug is not None:
            mid = (caliper_width - 1) // 2
            debug.update(
                kind="ellipse", s=s, profile=prof, X=X[:, :, mid], Y=Y[:, :, mid],
                nominal=nominal, **edge,
            )  # fmt: skip
        nominal = fitted
        if moved < recenter_tol:
            break

    xy = np.c_[px, py]
    if fitted is None:
        ep = _nan_points(n_calipers)
        ep.x, ep.y, ep.valid = px, py, valid
        nan = float("nan")
        return EllipseResult(nan, nan, nan, nan, nan, nan, 0, int(valid.sum()), n_calipers, nan,
                             ep, ok=False, message=message or "fit failed")  # fmt: skip

    res = np.full(n_calipers, np.nan)
    res[valid] = ellipse_residuals(xy[valid], fitted)
    rms = float(np.sqrt(np.mean(res[inl] ** 2)))

    sigma = float("nan")
    if curvature_correction is not False:
        if curvature_correction is True:
            w2 = edge["width2"][inl]
            w2 = w2[np.isfinite(w2)]
            s2 = max(float(np.median(w2)) - smooth**2, 0.0) if len(w2) else 0.0
        else:
            s2 = float(curvature_correction) ** 2
        sigma = math.sqrt(s2)
        if s2 > 0:
            n_out, k = ellipse_normals(xy[inl], fitted)
            fitted = fit_ellipse(xy[inl] + (s2 * k / 2.0)[:, None] * n_out)

    ep = EdgePoints(px, py, edge["amplitude"], valid, inl, res)
    n_in = int(inl.sum())
    ok = n_in >= max(5, n_calipers // 2)
    return EllipseResult(
        *fitted, rms, n_in, int(valid.sum()), n_calipers, sigma, ep,
        ok=ok, message="" if ok else "fewer than half of the calipers are inliers",
    )  # fmt: skip
