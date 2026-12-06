"""Shape-independent 1D edge detection on a batch of intensity profiles.

Every tool (circle, line, ...) reduces to the same thing: a set of 1D profiles,
each sampled at 1 px steps along a search direction and averaged over a few
samples *along the edge*. This module samples those profiles and finds one
subpixel edge per profile, fully vectorised.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

POLARITIES = ("any", "dark_to_light", "light_to_dark")
SELECTS = ("strongest", "first", "last")


def as_gray(image) -> np.ndarray:
    """2D array view of ``image``; RGB(A) is averaged to gray."""
    img = np.asarray(image)
    if img.ndim == 3:
        img = img[..., :3].mean(axis=2)
    if img.ndim != 2:
        raise ValueError("image must be a 2D grayscale (or HxWx3 colour) array")
    return img


INTERPS = ("bspline", "bilinear")
SUBPIXELS = ("gauss", "parabola")

_TILE, _MARGIN = 48, 10  # B-spline tiles: the prefilter decays to 0.27**10 ≈ 2e-6 in 10 px


def _bspline_weights(f: np.ndarray) -> list[np.ndarray]:
    """Cubic B-spline basis weights for fractional offsets ``f`` in [0, 1)."""
    f2, f3 = f * f, f * f * f
    return [(1 - f) ** 3 / 6, (3 * f3 - 6 * f2 + 4) / 6, (-3 * f3 + 3 * f2 + 3 * f + 1) / 6, f3 / 6]


def _mirror(i: np.ndarray, n: int) -> np.ndarray:
    """Reflect indices at the borders (d c b | a b c d | c b a), like scipy's 'mirror'."""
    if n == 1:
        return np.zeros_like(i)
    period = 2 * (n - 1)
    i = np.abs(i) % period
    return np.where(i > n - 1, period - i, i)


def _sample_bspline(img: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Cubic B-spline interpolation that prefilters only small tiles around the
    samples (a whole-image prefilter would cost time proportional to the image)."""
    h, w = img.shape[:2]
    T, M = _TILE, _MARGIN
    P = T + 2 * M
    xf, yf = np.floor(xs).astype(np.int64), np.floor(ys).astype(np.int64)
    tx, ty = xf // T, yf // T
    key = ty * (w // T + 1) + tx
    uniq, tile = np.unique(key, return_inverse=True)
    uty, utx = uniq // (w // T + 1), uniq % (w // T + 1)
    ar = np.arange(P) - M
    rows = _mirror(uty[:, None] * T + ar, h)
    cols = _mirror(utx[:, None] * T + ar, w)
    patch = img[rows[:, :, None], cols[:, None, :]]
    if patch.ndim == 4:  # colour: average the tiles only
        patch = patch[..., :3].mean(axis=3)
    coef = ndimage.spline_filter1d(patch.astype(np.float64), order=3, axis=1, mode="mirror")
    coef = ndimage.spline_filter1d(coef, order=3, axis=2, mode="mirror").ravel()
    # local integer position inside the tile; the 4x4 support starts one pixel before
    lx = xf - utx[tile] * T + M - 1
    ly = yf - uty[tile] * T + M - 1
    base = tile * P * P + ly * P + lx
    wx, wy = _bspline_weights(xs - xf), _bspline_weights(ys - yf)
    out = np.zeros(len(xs))
    for i in range(4):
        row = np.zeros(len(xs))
        for j in range(4):
            row += wx[j] * coef[base + i * P + j]
        out += wy[i] * row
    return out


def sample(image: np.ndarray, x: np.ndarray, y: np.ndarray, interp: str = "bspline") -> np.ndarray:
    """Interpolated samples at (x, y); NaN outside the image.

    Coordinates use the image convention: x = column, y = row, the *center* of the
    top-left pixel is (0, 0). ``interp="bspline"`` (cubic B-spline, default) keeps
    the edge position free of the sub-pixel phase error of bilinear interpolation
    (up to 0.03 px on a straight edge parallel to the pixel grid). Only small tiles
    around the samples are read and prefiltered, so the image size does not matter.
    """
    img = np.asarray(image)
    if img.ndim not in (2, 3):
        raise ValueError("image must be a 2D grayscale (or HxWx3 colour) array")
    if interp not in INTERPS:
        raise ValueError(f"interp must be one of {INTERPS}")
    h, w = img.shape[:2]
    out = np.full(np.shape(x), np.nan)
    inside = np.isfinite(x) & np.isfinite(y) & (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
    if not inside.any():
        return out
    xs, ys = x[inside], y[inside]
    if interp == "bspline":
        out[inside] = _sample_bspline(img, xs, ys)
        return out
    if img.ndim == 3:
        x0, y0 = int(np.floor(xs.min())), int(np.floor(ys.min()))
        x1, y1 = int(np.ceil(xs.max())) + 1, int(np.ceil(ys.max())) + 1
        img = as_gray(img[y0:y1, x0:x1])
        xs, ys = xs - x0, ys - y0
    out[inside] = ndimage.map_coordinates(
        img, [ys, xs], order=1, mode="nearest", prefilter=False, output=np.float64
    )
    return out


def find_edges(
    profiles: np.ndarray,
    *,
    smooth: float = 1.0,
    polarity: str = "any",
    select: str = "strongest",
    rel_threshold: float = 0.25,
    subpixel: str = "gauss",
) -> dict:
    """One subpixel edge per row of ``profiles`` (shape ``(n, m)``, 1 px steps).

    1. Gaussian derivative with sigma ``smooth`` along each row.
    2. Keep local maxima of the requested polarity whose strength is at least
       ``rel_threshold`` x the median strongest peak over all rows.
    3. Pick the ``strongest``, ``first`` or ``last`` of those per row.
    4. Refine with 3 samples around the derivative peak: ``gauss`` fits a parabola
       to their logarithms, which is exact for the Gaussian-shaped peak of a blurred
       edge; ``parabola`` fits the values directly and has a phase-dependent error
       of up to ~0.02 px on edges parallel to the pixel grid.

    Returns a dict of arrays (length ``n``): ``pos`` (subpixel index along the
    row), ``amplitude``, ``width2`` (squared Gaussian width of the derivative peak
    from a log-parabola, used for blur estimation), ``valid``, ``index`` (integer
    peak index), plus ``signal`` (the polarity-signed derivative, shape ``(n, m)``)
    and ``threshold`` for inspection.
    """
    if polarity not in POLARITIES:
        raise ValueError(f"polarity must be one of {POLARITIES}")
    if select not in SELECTS:
        raise ValueError(f"select must be one of {SELECTS}")
    if subpixel not in SUBPIXELS:
        raise ValueError(f"subpixel must be one of {SUBPIXELS}")
    prof = np.atleast_2d(np.asarray(profiles, np.float64))
    n, m = prof.shape
    ok_row = np.all(np.isfinite(prof), axis=1)
    p = np.where(ok_row[:, None], prof, 0.0)
    if m < 3:
        raise ValueError("profiles need at least 3 samples")
    if smooth > 0:
        d = ndimage.gaussian_filter1d(p, smooth, axis=1, order=1, mode="nearest")
    else:
        d = np.gradient(p, axis=1)
    s = np.abs(d) if polarity == "any" else (d if polarity == "dark_to_light" else -d)
    s = np.where(ok_row[:, None], np.maximum(s, 0.0), 0.0)
    # interpolation round-off on a flat region is not an edge
    s[s < 1e-9 * (np.abs(p).max() + 1.0)] = 0.0

    cand = np.zeros_like(s, dtype=bool)
    mid = s[:, 1:-1]
    cand[:, 1:-1] = (mid >= s[:, :-2]) & (mid > s[:, 2:]) & (mid > 0)
    peak = np.where(cand, s, 0.0).max(axis=1)
    good = peak[ok_row & (peak > 0)]
    threshold = rel_threshold * float(np.median(good)) if len(good) else np.inf
    cand &= s >= threshold
    valid = ok_row & cand.any(axis=1)

    if select == "strongest":
        j = np.argmax(np.where(cand, s, -1.0), axis=1)
    elif select == "first":
        j = np.argmax(cand, axis=1)
    else:
        j = m - 1 - np.argmax(cand[:, ::-1], axis=1)
    j = np.clip(j, 1, m - 2)
    rows = np.arange(n)
    a, b, c = s[rows, j - 1], s[rows, j], s[rows, j + 1]
    den = a - 2.0 * b + c
    with np.errstate(divide="ignore", invalid="ignore"):
        off = np.where(den < 0, 0.5 * (a - c) / den, 0.0)
        pos_ok = (a > 0) & (b > 0) & (c > 0)
        la, lb, lc = (np.log(np.where(pos_ok, v, 1.0)) for v in (a, b, c))
        lden = la - 2.0 * lb + lc
        width2 = np.where(pos_ok & (lden < 0), -1.0 / lden, np.nan)
        if subpixel == "gauss":
            off = np.where(pos_ok & (lden < 0), 0.5 * (la - lc) / lden, off)
    pos = j + np.clip(off, -0.5, 0.5)
    pos[~valid] = np.nan
    return dict(
        pos=pos,
        amplitude=np.where(valid, b, 0.0),
        width2=np.where(valid, width2, np.nan),
        valid=valid,
        index=j,
        signal=s,
        threshold=threshold,
    )


def curve_calipers(
    points: np.ndarray,
    normals: np.ndarray,
    curvature: np.ndarray,
    across: np.ndarray,
    along: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample coordinates for calipers placed across a curve.

    Caliper i sits at ``points[i]`` with outward unit ``normals[i]`` and the local
    ``curvature[i]`` (1/radius; 0 for a straight edge). Samples are taken at
    ``across`` offsets along the normal and, for averaging, at ``along`` offsets
    following the curve *parallel to it* (on the local circle of curvature), so that
    averaging does not blur a curved edge. Returns X, Y of shape
    (n_calipers, len(across), len(along)).
    """
    p = np.asarray(points, np.float64)
    nrm = np.asarray(normals, np.float64)
    tan = np.c_[-nrm[:, 1], nrm[:, 0]]
    k = np.asarray(curvature, np.float64)[:, None, None]
    s = np.asarray(across, np.float64)[None, :, None]
    t = np.asarray(along, np.float64)[None, None, :]
    # angle subtended on the circle of radius 1/k + s; straight when k = 0
    phi = t * k / np.maximum(1.0 + s * k, 1e-3)
    tang = t * np.sinc(phi / np.pi)  # r sin(phi)
    norm = s - t * (phi / 2.0) * np.sinc(phi / (2.0 * np.pi)) ** 2  # s - r (1 - cos phi)
    X = p[:, 0, None, None] + norm * nrm[:, 0, None, None] + tang * tan[:, 0, None, None]
    Y = p[:, 1, None, None] + norm * nrm[:, 1, None, None] + tang * tan[:, 1, None, None]
    return X, Y
