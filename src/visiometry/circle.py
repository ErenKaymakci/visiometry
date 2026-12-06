"""Circle measurement: rays across an annulus -> subpixel edges -> RANSAC -> fit."""

from __future__ import annotations

import math

import numpy as np

from .edges import find_edges, sample
from .fit import FitError, circle_residuals, ransac_circle
from .results import CircleResult, EdgePoints, _nan_points


def default_rays(r_min: float, r_max: float, angle_range=(0.0, 360.0)) -> int:
    """About one ray per pixel of arc at the mid radius, clipped to 16..720."""
    span = math.radians(min(abs(angle_range[1] - angle_range[0]), 360.0))
    return int(np.clip(round(span * 0.5 * (r_min + r_max)), 16, 720))


def measure_circle(
    image,
    center: tuple[float, float],
    r_min: float,
    r_max: float,
    *,
    n_rays: int | None = None,
    ray_width: int = 5,
    angle_range: tuple[float, float] = (0.0, 360.0),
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
) -> CircleResult:
    """Measure a circle to subpixel accuracy.

    Parameters
    ----------
    image : 2D array (RGB is averaged to gray).
    center, r_min, r_max : search annulus around a rough center [px].
    n_rays : number of rays; default about one per pixel of arc.
    ray_width : samples averaged per ray, 1 px apart **along the arc** (not along a
        straight tangent, which would bias the radius by about t²/2R).
    angle_range : (start, end) [deg]; 0 = +x, positive toward +y (clockwise on
        screen). Use it to measure an arc.
    smooth : sigma of the Gaussian derivative along each ray [px]. Larger values
        suppress noise; 1-2 is typical.
    polarity : ``any``, ``dark_to_light`` or ``light_to_dark`` walking outwards.
    select : ``strongest``, ``first`` or ``last`` edge on each ray.
    rel_threshold : ignore edges weaker than this x the median edge strength.
    subpixel : ``gauss`` (log-parabola, exact for the Gaussian-shaped gradient peak)
        or ``parabola``.
    interp : ``bspline`` (cubic B-spline) or ``bilinear``. Bilinear is slightly faster
        but shifts edges by up to ~0.03 px depending on their sub-pixel position;
        on a circle this averages out, on a straight edge it does not.
    threshold : RANSAC inlier distance [px]. It is tightened automatically to 3x
        the measured edge noise, so clutter touching the edge is rejected too.
    iterations : maximum number of passes. After each pass the rays are re-cast
        from the fitted center, unless it moved less than ``recenter_tol`` [px].
        Rays from a wrong center cross the edge obliquely, which costs accuracy.
    curvature_correction : True estimates the blur from the edge width and adds
        sigma²/2R to the radius (on a blurred curved edge the gradient maximum lies
        inside the true contour by that amount); False disables it; a float is a
        known blur sigma [px].
    seed : makes RANSAC deterministic.
    debug : pass a dict to receive the sampled profiles and edge data of the last
        pass (used by the GUI).
    """
    if not r_max > r_min >= 0:
        raise ValueError("need 0 <= r_min < r_max")
    a0, a1 = angle_range
    if n_rays is None:
        n_rays = default_rays(r_min, r_max, angle_range)
    if n_rays < 3:
        raise ValueError("n_rays must be >= 3")
    cx, cy = map(float, center)
    span = math.radians(a1 - a0) if abs(a1 - a0) < 360 else 2 * math.pi
    theta = math.radians(a0) + span * (np.arange(n_rays) + 0.5) / n_rays
    rs = r_min + np.arange(int(math.floor(r_max - r_min)) + 1, dtype=np.float64)
    t = np.arange(ray_width) - (ray_width - 1) / 2.0
    # (ray, radius, along-arc sample): same radius, angle offset t / r.
    ang = theta[:, None, None] + t[None, None, :] / np.maximum(rs, 1.0)[None, :, None]
    cos, sin = np.cos(ang), np.sin(ang)

    edge = None
    inl = np.zeros(n_rays, bool)
    circle = (np.nan, np.nan, np.nan)
    message = ""
    for _ in range(max(1, iterations)):
        X = cx + rs[None, :, None] * cos
        Y = cy + rs[None, :, None] * sin
        prof = sample(image, X, Y, interp).mean(axis=2)
        edge = find_edges(
            prof,
            smooth=smooth,
            polarity=polarity,
            select=select,
            rel_threshold=rel_threshold,
            subpixel=subpixel,
        )
        r_edge = r_min + edge["pos"]
        px = cx + r_edge * np.cos(theta)
        py = cy + r_edge * np.sin(theta)
        valid = edge["valid"]
        try:
            fitted, inl_v = ransac_circle(
                np.c_[px[valid], py[valid]], threshold=threshold, seed=seed
            )
        except FitError as e:
            message = str(e)
            inl = np.zeros(n_rays, bool)
            circle = (np.nan, np.nan, np.nan)
            break
        inl = np.zeros(n_rays, bool)
        inl[np.flatnonzero(valid)] = inl_v
        circle = fitted
        if debug is not None:
            debug.update(origin=(cx, cy))
        shift = math.hypot(circle[0] - cx, circle[1] - cy)
        cx, cy = circle[0], circle[1]
        if shift < recenter_tol:
            break

    if debug is not None and edge is not None:
        debug.update(
            kind="circle", theta=theta, s=rs, profile=prof, X=X[:, :, (ray_width - 1) // 2],
            Y=Y[:, :, (ray_width - 1) // 2], **edge,
        )  # fmt: skip
        debug.setdefault("origin", (cx, cy))

    if edge is None or not np.isfinite(circle[2]):
        ep = _nan_points(n_rays)
        if edge is not None:
            ep.x, ep.y, ep.valid = px, py, edge["valid"]
        return CircleResult(
            np.nan, np.nan, np.nan, np.nan, 0, int(ep.valid.sum()), n_rays, np.nan, 0.0, ep,
            ok=False, message=message or "fit failed",
        )  # fmt: skip

    pts = np.c_[px, py]
    res = np.full(n_rays, np.nan)
    res[edge["valid"]] = circle_residuals(pts[edge["valid"]], circle)
    rms = float(np.sqrt(np.mean(res[inl] ** 2)))

    radius = circle[2]
    sigma, corr = np.nan, 0.0
    if curvature_correction is not False:
        if curvature_correction is True:
            w2 = edge["width2"][inl]
            w2 = w2[np.isfinite(w2)]
            s2 = max(float(np.median(w2)) - smooth**2, 0.0) if len(w2) else 0.0
        else:
            s2 = float(curvature_correction) ** 2
        sigma = math.sqrt(s2)
        corr = s2 / (2.0 * radius)
        radius += corr

    ep = EdgePoints(px, py, edge["amplitude"], edge["valid"], inl, res)
    n_in = int(inl.sum())
    ok = n_in >= max(3, n_rays // 2)
    return CircleResult(
        circle[0], circle[1], radius, rms, n_in, int(edge["valid"].sum()), n_rays, sigma, corr, ep,
        ok=ok, message="" if ok else "fewer than half of the rays are inliers",
    )  # fmt: skip
