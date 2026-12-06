"""Least-squares shape fits and a vectorised RANSAC shared by all tools."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np


class FitError(RuntimeError):
    """Raised when a fit is degenerate or has too few points."""


def _points(points) -> np.ndarray:
    p = np.asarray(points, np.float64)
    if p.ndim != 2 or p.shape[1] != 2:
        raise ValueError("points must have shape (n, 2)")
    return p


# ----------------------------------------------------------------- circle


def fit_circle(points) -> tuple[float, float, float]:
    """Algebraic (Kasa) circle fit: least squares on x² + y² + Dx + Ey + F = 0.

    Points are centred and scaled first for numerical stability. On points spread
    around most of the circle this is as accurate as a geometric fit.
    Returns ``(cx, cy, r)``.
    """
    p = _points(points)
    if len(p) < 3:
        raise FitError("a circle needs at least 3 points")
    mean = p.mean(axis=0)
    q = p - mean
    scale = np.sqrt((q**2).sum(axis=1).mean())
    if not scale > 0:
        raise FitError("all points coincide")
    q /= scale
    A = np.c_[q, np.ones(len(q))]
    b = -(q**2).sum(axis=1)
    sol, _, rank, _ = np.linalg.lstsq(A, b, rcond=None)
    if rank < 3:
        raise FitError("degenerate circle (points are collinear)")
    cx, cy = -sol[0] / 2, -sol[1] / 2
    r2 = cx * cx + cy * cy - sol[2]
    if not (np.isfinite(r2) and r2 > 0):
        raise FitError("degenerate circle (points are collinear?)")
    return float(cx * scale + mean[0]), float(cy * scale + mean[1]), float(np.sqrt(r2) * scale)


def circle_residuals(points, circle) -> np.ndarray:
    """Signed distance of each point to the circle (positive = outside)."""
    p = _points(points)
    cx, cy, r = circle
    return np.hypot(p[:, 0] - cx, p[:, 1] - cy) - r


def _circles_from_3(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Circumcircles of k point triples, shape (k, 3); NaN for collinear triples."""
    ax, ay, bx, by, cx, cy = a[:, 0], a[:, 1], b[:, 0], b[:, 1], c[:, 0], c[:, 1]
    d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    sa, sb, sc = (a**2).sum(1), (b**2).sum(1), (c**2).sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ux = (sa * (by - cy) + sb * (cy - ay) + sc * (ay - by)) / d
        uy = (sa * (cx - bx) + sb * (ax - cx) + sc * (bx - ax)) / d
    r = np.hypot(ax - ux, ay - uy)
    out = np.c_[ux, uy, r]
    out[np.abs(d) < 1e-9] = np.nan
    return out


# ------------------------------------------------------------------- line


def fit_line(points) -> tuple[np.ndarray, np.ndarray]:
    """Total least squares (orthogonal) line fit.

    Returns ``(point, direction)``: the centroid and a unit direction vector.
    """
    p = _points(points)
    if len(p) < 2:
        raise FitError("a line needs at least 2 points")
    mean = p.mean(axis=0)
    _, sv, vt = np.linalg.svd(p - mean, full_matrices=False)
    if not sv[0] > 0:
        raise FitError("all points coincide")
    return mean, vt[0]


def line_residuals(points, line) -> np.ndarray:
    """Signed distance of each point to the line (positive = right-hand side
    when walking along ``direction`` on screen, i.e. along the normal (-dy, dx))."""
    p = _points(points)
    p0, u = line
    return (p[:, 0] - p0[0]) * -u[1] + (p[:, 1] - p0[1]) * u[0]


def _lines_from_2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Lines through k point pairs as (x0, y0, ux, uy), shape (k, 4)."""
    d = b - a
    n = np.hypot(d[:, 0], d[:, 1])
    with np.errstate(divide="ignore", invalid="ignore"):
        u = d / n[:, None]
    out = np.c_[a, u]
    out[n < 1e-9] = np.nan
    return out


# ---------------------------------------------------------------- ellipse
# An ellipse is (cx, cy, a, b, angle): semi-axes a >= b, angle [deg] of the major
# axis (0 = +x, positive toward +y). Internally it is also handled as a conic
# A x² + B xy + C y² + D x + E y + F = 0, scaled so that F < 0 inside.


def _normalise(p: np.ndarray):
    """Shift to the centroid and scale to unit RMS radius (for conditioning)."""
    m = p.mean(axis=0)
    s = float(np.sqrt(((p - m) ** 2).sum(axis=1).mean()))
    if not s > 0:
        raise FitError("all points coincide")
    return (p - m) / s, m, s


def _conic_from_ellipse(e) -> np.ndarray:
    cx, cy, a, b, ang = e
    t = math.radians(ang)
    s, c = math.sin(t), math.cos(t)
    A = a * a * s * s + b * b * c * c
    B = 2.0 * (b * b - a * a) * s * c
    C = a * a * c * c + b * b * s * s
    D = -2.0 * A * cx - B * cy
    E = -B * cx - 2.0 * C * cy
    F = A * cx * cx + B * cx * cy + C * cy * cy - a * a * b * b
    return np.array([A, B, C, D, E, F])


def _ellipse_from_conic(k) -> tuple[float, float, float, float, float]:
    A, B, C, D, E, F = k
    den = B * B - 4.0 * A * C
    if not den < 0:
        raise FitError("conic is not an ellipse")
    cx = (2.0 * C * D - B * E) / den
    cy = (2.0 * A * E - B * D) / den
    f0 = A * cx * cx + B * cx * cy + C * cy * cy + D * cx + E * cy + F  # value at the center
    lam, vec = np.linalg.eigh(np.array([[A, B / 2.0], [B / 2.0, C]]))
    if lam[0] * f0 >= 0 or lam[1] * f0 >= 0:
        raise FitError("conic is not a real ellipse")
    a = math.sqrt(-f0 / lam[0])  # smaller eigenvalue -> major axis
    b = math.sqrt(-f0 / lam[1])
    ang = math.degrees(math.atan2(vec[1, 0], vec[0, 0]))
    ang = (ang + 90.0) % 180.0 - 90.0  # [-90, 90)
    return float(cx), float(cy), float(a), float(b), float(ang)


def _direct_ellipse(q: np.ndarray) -> np.ndarray:
    """Halír & Flusser's numerically stable version of Fitzgibbon's direct
    least-squares ellipse fit. Returns the conic (always an ellipse)."""
    x, y = q[:, 0], q[:, 1]
    D1 = np.c_[x * x, x * y, y * y]
    D2 = np.c_[x, y, np.ones_like(x)]
    S1, S2, S3 = D1.T @ D1, D1.T @ D2, D2.T @ D2
    try:
        T = -np.linalg.solve(S3, S2.T)
    except np.linalg.LinAlgError as e:
        raise FitError("degenerate ellipse fit") from e
    M = S1 + S2 @ T
    M = np.array([M[2] / 2.0, -M[1], M[0] / 2.0])
    _, vec = np.linalg.eig(M)
    vec = np.real(vec)
    cond = 4.0 * vec[0] * vec[2] - vec[1] ** 2
    ok = np.flatnonzero(cond > 0)
    if len(ok) == 0:
        raise FitError("degenerate ellipse fit")
    a1 = vec[:, ok[0]]
    k = np.r_[a1, T @ a1]
    return k if k[0] > 0 else -k


def _sampson(p: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Signed Sampson distance (first-order geometric distance) of points to one or
    many conics. ``k`` has shape (6,) or (h, 6); the result (n,) or (h, n)."""
    k = np.atleast_2d(k)
    x, y = p[None, :, 0], p[None, :, 1]
    A, B, C, D, E, F = (k[:, i : i + 1] for i in range(6))
    f = A * x * x + B * x * y + C * y * y + D * x + E * y + F
    gx, gy = 2 * A * x + B * y + D, B * x + 2 * C * y + E
    with np.errstate(divide="ignore", invalid="ignore"):
        d = f / np.sqrt(gx * gx + gy * gy)
    return d[0] if d.shape[0] == 1 else d


def _conics_from_5(*pts: np.ndarray) -> np.ndarray:
    """Conics through k 5-point samples, shape (k, 6); NaN where not an ellipse."""
    x = np.stack([q[:, 0] for q in pts], axis=1)
    y = np.stack([q[:, 1] for q in pts], axis=1)
    M = np.stack([x * x, x * y, y * y, x, y, np.ones_like(x)], axis=2)  # (k, 5, 6)
    k = np.linalg.svd(M)[2][:, -1, :]
    k = k * np.sign(k[:, 0:1] + (k[:, 0:1] == 0))
    k[k[:, 1] ** 2 - 4 * k[:, 0] * k[:, 2] >= 0] = np.nan
    return k


def fit_ellipse(points) -> tuple[float, float, float, float, float]:
    """Direct least-squares ellipse fit (Fitzgibbon / Halír–Flusser).

    Returns ``(cx, cy, a, b, angle)`` with semi-axes a >= b and the major-axis angle
    [deg]. Always returns an ellipse; needs at least 5 points.
    """
    p = _points(points)
    if len(p) < 5:
        raise FitError("an ellipse needs at least 5 points")
    q, m, s = _normalise(p)
    cx, cy, a, b, ang = _ellipse_from_conic(_direct_ellipse(q))
    return cx * s + m[0], cy * s + m[1], a * s, b * s, ang


def ellipse_residuals(points, ellipse) -> np.ndarray:
    """Signed distance of each point to the ellipse (positive = outside), using the
    Sampson approximation, which is accurate close to the curve."""
    p = _points(points)
    e = ellipse
    q = (p - [e[0], e[1]]) / e[2]  # conditioning: center and scale by a
    return _sampson(q, _conic_from_ellipse((0.0, 0.0, 1.0, e[3] / e[2], e[4]))) * e[2]


def ellipse_normals(points, ellipse) -> tuple[np.ndarray, np.ndarray]:
    """Outward unit normal and curvature of the ellipse near each point."""
    p = _points(points)
    cx, cy, a, b, ang = ellipse
    t = math.radians(ang)
    c, s = math.cos(t), math.sin(t)
    qx = (p[:, 0] - cx) * c + (p[:, 1] - cy) * s
    qy = -(p[:, 0] - cx) * s + (p[:, 1] - cy) * c
    par = np.arctan2(qy / b, qx / a)
    nx, ny = b * np.cos(par), a * np.sin(par)
    norm = np.hypot(nx, ny)
    nx, ny = nx / norm, ny / norm
    kappa = a * b / (a * a * np.sin(par) ** 2 + b * b * np.cos(par) ** 2) ** 1.5
    return np.c_[nx * c - ny * s, nx * s + ny * c], kappa


# -------------------------------------------------------------- rectangle


def fit_rectangle(sides) -> tuple[float, float, float, float, float]:
    """Least-squares rectangle from edge points of its four sides.

    ``sides`` holds four point arrays in the order top, right, bottom, left (in the
    rectangle's own frame: top/bottom run along the width). All four sides share
    one orientation and meet at right angles. Each side gets its own offset; the
    common orientation minimises the summed squared distances, which is a 2x2
    eigenproblem (no iteration). Returns ``(cx, cy, width, height, angle)`` with the
    angle [deg] of the width direction.
    """
    if len(sides) != 4:
        raise ValueError("need point arrays for 4 sides (top, right, bottom, left)")
    pts = [_points(s) for s in sides]
    if any(len(s) < 2 for s in pts):
        raise FitError("each side needs at least 2 points")

    def scatter(q):
        d = q - q.mean(axis=0)
        return d.T @ d

    # n_tb is the normal of top/bottom; for left/right the same vector is the
    # direction, and nᵀ S n + n⊥ᵀ S' n⊥ = nᵀ (S - S') n + trace(S').
    m = scatter(pts[0]) + scatter(pts[2]) - scatter(pts[1]) - scatter(pts[3])
    v = np.linalg.eigh(m)[1][:, 0]
    if v @ (pts[2].mean(axis=0) - pts[0].mean(axis=0)) < 0:  # v points top -> bottom
        v = -v
    u = np.array([v[1], -v[0]])
    if u @ (pts[1].mean(axis=0) - pts[3].mean(axis=0)) < 0:
        raise FitError("sides are not in the order top, right, bottom, left")
    ct, cb = (pts[0] @ v).mean(), (pts[2] @ v).mean()
    cl, cr = (pts[3] @ u).mean(), (pts[1] @ u).mean()
    c = u * (cl + cr) / 2 + v * (ct + cb) / 2
    ang = math.degrees(math.atan2(u[1], u[0]))
    return float(c[0]), float(c[1]), float(cr - cl), float(cb - ct), ang


def rectangle_residuals(points, side, rect) -> np.ndarray:
    """Signed distance of each point to its side (positive = outside). ``side`` is
    0..3 for top, right, bottom, left."""
    p = _points(points)
    cx, cy, w, h, ang = rect
    t = math.radians(ang)
    u = np.array([math.cos(t), math.sin(t)])
    v = np.array([-u[1], u[0]])
    q = p - [cx, cy]
    pu, pv = q @ u, q @ v
    side = np.asarray(side)
    return np.select(
        [side == 0, side == 1, side == 2, side == 3],
        [-pv - h / 2, pu - w / 2, pv - h / 2, -pu - w / 2],
        np.nan,
    )


def rectangle_corners(rect) -> np.ndarray:
    """Corners top-left, top-right, bottom-right, bottom-left (rectangle frame)."""
    cx, cy, w, h, ang = rect
    t = math.radians(ang)
    u = np.array([math.cos(t), math.sin(t)]) * w / 2
    v = np.array([-math.sin(t), math.cos(t)]) * h / 2
    c = np.array([cx, cy])
    return np.array([c - u - v, c + u - v, c + u + v, c - u + v])


# ----------------------------------------------------------------- RANSAC


def _ransac(
    p: np.ndarray,
    k: int,
    hypotheses: Callable[..., np.ndarray],
    distances: Callable[[np.ndarray, np.ndarray], np.ndarray],
    refit: Callable[[np.ndarray], object],
    residuals: Callable[[np.ndarray, object], np.ndarray],
    threshold: float,
    iterations: int,
    seed: int | None,
):
    n = len(p)
    if n < k:
        raise FitError(f"need at least {k} points, got {n}")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, (2 * iterations, k))
    distinct = np.ones(len(idx), bool)
    for i in range(k):
        for j in range(i + 1, k):
            distinct &= idx[:, i] != idx[:, j]
    idx = idx[distinct][:iterations]
    hyp = hypotheses(*(p[idx[:, i]] for i in range(k)))
    hyp = hyp[np.all(np.isfinite(hyp), axis=1)]
    if len(hyp) == 0:
        raise FitError("RANSAC found no non-degenerate sample")
    # MSAC score: inliers cost their squared residual, outliers cost threshold².
    dist = distances(p, hyp)
    cost = np.minimum(dist**2, threshold**2).sum(axis=1)
    inl = dist[np.argmin(cost)] <= threshold
    model, inl = _refine(p, inl, k, refit, residuals, threshold)
    # Clutter right next to the edge passes a fixed threshold. Tighten it to 3x the
    # robust noise level (MAD) of the inliers, refit, and repeat while it shrinks.
    t = threshold
    for _ in range(3):
        r = residuals(p, model)[inl]
        sigma = 1.4826 * np.median(np.abs(r - np.median(r)))
        tight = max(3.0 * sigma, 0.1 * threshold)
        if tight >= 0.99 * t:
            break
        t = tight
        model, inl = _refine(p, np.abs(residuals(p, model)) <= t, k, refit, residuals, t)
    return model, inl


def _refine(p, inl, k, refit, residuals, threshold):
    """Re-fit on the inliers until the inlier set stops changing."""
    model = None
    for _ in range(10):
        if inl.sum() < k:
            raise FitError("too few inliers")
        model = refit(p[inl])
        new = np.abs(residuals(p, model)) <= threshold
        if np.array_equal(new, inl):
            break
        inl = new
    return model, inl


def ransac_circle(points, threshold: float = 1.0, iterations: int = 300, seed: int | None = 0):
    """Robust circle fit. Returns ``((cx, cy, r), inlier_mask)``."""

    def dist(p, h):
        return np.abs(np.hypot(p[None, :, 0] - h[:, 0:1], p[None, :, 1] - h[:, 1:2]) - h[:, 2:3])

    return _ransac(
        _points(points), 3, _circles_from_3, dist, fit_circle, circle_residuals,
        threshold, iterations, seed,
    )  # fmt: skip


def ransac_line(points, threshold: float = 1.0, iterations: int = 200, seed: int | None = 0):
    """Robust line fit. Returns ``((point, direction), inlier_mask)``."""

    def dist(p, h):
        return np.abs(
            (p[None, :, 0] - h[:, 0:1]) * -h[:, 3:4] + (p[None, :, 1] - h[:, 1:2]) * h[:, 2:3]
        )

    return _ransac(
        _points(points), 2, _lines_from_2, dist, fit_line, line_residuals,
        threshold, iterations, seed,
    )  # fmt: skip


def ransac_ellipse(points, threshold: float = 1.0, iterations: int = 400, seed: int | None = 0):
    """Robust ellipse fit from 5-point samples. Returns ``(ellipse, inlier_mask)``."""
    p = _points(points)
    if len(p) < 5:
        raise FitError(f"need at least 5 points, got {len(p)}")
    q, m, s = _normalise(p)

    def dist(pts, h):
        return np.abs(_sampson(pts, h))

    def resid(pts, k):
        return _sampson(pts, k)

    k, inl = _ransac(q, 5, _conics_from_5, dist, _direct_ellipse, resid,
                     threshold / s, iterations, seed)  # fmt: skip
    cx, cy, a, b, ang = _ellipse_from_conic(k)
    return (cx * s + m[0], cy * s + m[1], a * s, b * s, ang), inl
