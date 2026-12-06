"""Synthetic test images with exactly known shapes.

Pixel (row i, col j) covers x in [j - 0.5, j + 0.5], y in [i - 0.5, i + 0.5].

Like a camera, the scene is blurred first and then integrated over each pixel: it is
rendered on a grid 4x finer than the pixels (cells near the contour are integrated
with 1024 Hammersley points), blurred there with the Gaussian PSF and averaged back
to pixels. Blurring the pixel image directly would shift straight edges by up to
0.02 px depending on their sub-pixel position. Then noise is added and the image is
quantised. New shapes only need a signed distance function (negative inside).
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from scipy import ndimage


def _hammersley(n: int) -> tuple[np.ndarray, np.ndarray]:
    """``n`` sample offsets in [-0.5, 0.5)² with n distinct x and n distinct y values.

    A regular k x k grid only has k distinct x positions, so an edge parallel to the
    pixel grid would be rounded to 1/k px; this set resolves 1/n px on both axes.
    """
    i = np.arange(n)
    rev = np.zeros(n)
    bit, f = i.copy(), 0.5
    while bit.any():
        rev += f * (bit & 1)
        bit >>= 1
        f /= 2
    return (i + 0.5) / n - 0.5, rev + 0.5 / n - 0.5


def _factor(shape: tuple[int, int], blur: float) -> int:
    """Render scale: blur is applied on a finer grid (see the module docstring)."""
    if blur <= 0:
        return 1
    px = shape[0] * shape[1]
    return 4 if px <= 1_000_000 else 2 if px <= 4_000_000 else 1


def render(
    shape: tuple[int, int],
    sdf: Callable[[np.ndarray, np.ndarray], np.ndarray],
    *,
    inside: float = 50.0,
    outside: float = 200.0,
    supersample: int = 32,
    factor: int = 1,
    window: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """Area-integrated rendering of the region ``sdf(x, y) < 0``; float64 image.

    With ``factor`` F > 1 the result has F x F cells per pixel (cell centers in pixel
    coordinates). ``window = (r0, r1, c0, c1)`` renders only those cells.
    """
    h, w = shape[0] * factor, shape[1] * factor
    r0, r1, c0, c1 = window if window is not None else (0, h, 0, w)
    yy, xx = np.mgrid[r0:r1, c0:c1].astype(np.float64)
    xx, yy = (xx + 0.5) / factor - 0.5, (yy + 0.5) / factor - 0.5
    d = sdf(xx, yy)
    cov = (d < 0).astype(np.float64)
    band = np.abs(d) < 1.0 / factor  # the contour can pass through these cells
    if band.any():
        ox, oy = _hammersley(supersample * supersample)
        bx = xx[band][:, None] + ox[None, :] / factor
        by = yy[band][:, None] + oy[None, :] / factor
        cov[band] = (sdf(bx, by) < 0).mean(axis=1)
    return outside + (inside - outside) * cov


def _finish(img, rng, blur, noise, dtype, factor=1):
    if blur > 0:
        img = ndimage.gaussian_filter(img, blur * factor, mode="nearest")
    if factor > 1:  # integrate over the pixel area
        h, w = img.shape[0] // factor, img.shape[1] // factor
        img = img.reshape(h, factor, w, factor).mean(axis=(1, 3))
    if noise > 0:
        img = img + rng.normal(0.0, noise, img.shape)
    if dtype is not None and np.issubdtype(np.dtype(dtype), np.integer):
        info = np.iinfo(dtype)
        return np.clip(np.round(img), info.min, info.max).astype(dtype)
    return img if dtype is None else img.astype(dtype)


def _clutter(img, rng, shape, n, where, a, b, factor=1):
    """Paint ``n`` small blobs of value ``a`` or ``b`` at positions from ``where(rng)``."""
    H, W = img.shape
    for _ in range(n):
        bx, by = where(rng)
        rr = rng.uniform(1.5, 3.0)
        r0 = int(np.clip(np.floor((by - rr - 2) * factor), 0, H))
        r1 = int(np.clip(np.ceil((by + rr + 2) * factor), 0, H))
        c0 = int(np.clip(np.floor((bx - rr - 2) * factor), 0, W))
        c1 = int(np.clip(np.ceil((bx + rr + 2) * factor), 0, W))
        if r1 <= r0 or c1 <= c0:
            continue
        blob = render(
            shape, lambda x, y, bx=bx, by=by, rr=rr: np.hypot(x - bx, y - by) - rr,
            inside=1.0, outside=0.0, factor=factor, window=(r0, r1, c0, c1),
        )  # fmt: skip
        win = img[r0:r1, c0:c1]
        img[r0:r1, c0:c1] = win * (1 - blob) + blob * (a if rng.random() < 0.5 else b)
    return img


def make_circle_image(
    shape: tuple[int, int] = (200, 200),
    center: tuple[float, float] = (100.3, 99.7),
    radius: float = 50.0,
    *,
    blur: float = 1.0,
    noise: float = 0.0,
    inside: float = 50.0,
    outside: float = 200.0,
    clutter: int = 0,
    dtype=np.uint8,
    seed: int | None = 0,
) -> np.ndarray:
    """Disk image; ``clutter`` random blobs are scattered within ±4 px of the edge."""
    cx, cy = center
    F = _factor(shape, blur)
    img = render(shape, lambda x, y: np.hypot(x - cx, y - cy) - radius, inside=inside,
                 outside=outside, factor=F)  # fmt: skip
    rng = np.random.default_rng(seed)

    def where(r):
        a, rr = r.uniform(0, 2 * np.pi), radius + r.uniform(-4, 4)
        return cx + rr * np.cos(a), cy + rr * np.sin(a)

    img = _clutter(img, rng, shape, clutter, where, inside, outside, F)
    return _finish(img, rng, blur, noise, dtype, F)


def make_line_image(
    shape: tuple[int, int] = (200, 200),
    point: tuple[float, float] = (100.3, 99.7),
    angle: float = 10.0,
    *,
    blur: float = 1.0,
    noise: float = 0.0,
    left: float = 50.0,
    right: float = 200.0,
    clutter: int = 0,
    dtype=np.uint8,
    seed: int | None = 0,
) -> np.ndarray:
    """Straight edge through ``point`` with direction ``angle`` [deg] (0 = +x,
    positive toward +y). ``right`` is the gray value on the right-hand side when
    walking along the direction on screen (the side :func:`measure_line` searches
    toward), ``left`` the other side."""
    px, py = point
    ux, uy = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    # signed distance, negative on the left-hand side
    F = _factor(shape, blur)
    img = render(shape, lambda x, y: (x - px) * -uy + (y - py) * ux, inside=left, outside=right,
                 factor=F)  # fmt: skip
    rng = np.random.default_rng(seed)
    h, w = shape
    reach = 0.5 * math.hypot(h, w)

    def where(r):
        t, o = r.uniform(-reach, reach), r.uniform(-4, 4)
        return px + t * ux - o * uy, py + t * uy + o * ux

    img = _clutter(img, rng, shape, clutter, where, left, right, F)
    return _finish(img, rng, blur, noise, dtype, F)


def make_ellipse_image(
    shape: tuple[int, int] = (200, 200),
    center: tuple[float, float] = (100.3, 99.7),
    axes: tuple[float, float] = (60.0, 35.0),
    angle: float = 20.0,
    *,
    blur: float = 1.0,
    noise: float = 0.0,
    inside: float = 50.0,
    outside: float = 200.0,
    clutter: int = 0,
    dtype=np.uint8,
    seed: int | None = 0,
) -> np.ndarray:
    """Filled ellipse with semi-axes ``axes = (a, b)``; ``angle`` [deg] is the
    direction of the ``a`` axis. ``clutter`` blobs lie within ±4 px of the edge."""
    cx, cy = center
    a, b = axes
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))

    def sdf(x, y):  # Sampson distance: exact sign, accurate near the contour
        qx = (x - cx) * c + (y - cy) * s
        qy = -(x - cx) * s + (y - cy) * c
        f = (qx / a) ** 2 + (qy / b) ** 2 - 1.0
        g = 2.0 * np.hypot(qx / a**2, qy / b**2)
        return f / np.maximum(g, 1e-12)

    F = _factor(shape, blur)
    img = render(shape, sdf, inside=inside, outside=outside, factor=F)
    rng = np.random.default_rng(seed)

    def where(r):
        t, o = r.uniform(0, 2 * np.pi), r.uniform(-4, 4)
        nx, ny = b * math.cos(t), a * math.sin(t)
        nn = math.hypot(nx, ny)
        x, y = a * math.cos(t) + o * nx / nn, b * math.sin(t) + o * ny / nn
        return cx + c * x - s * y, cy + s * x + c * y

    img = _clutter(img, rng, shape, clutter, where, inside, outside, F)
    return _finish(img, rng, blur, noise, dtype, F)


def make_rectangle_image(
    shape: tuple[int, int] = (200, 200),
    center: tuple[float, float] = (100.3, 99.7),
    size: tuple[float, float] = (110.0, 60.0),
    angle: float = 15.0,
    *,
    blur: float = 1.0,
    noise: float = 0.0,
    inside: float = 50.0,
    outside: float = 200.0,
    clutter: int = 0,
    dtype=np.uint8,
    seed: int | None = 0,
) -> np.ndarray:
    """Filled rectangle of ``size = (width, height)``; ``angle`` [deg] is the
    direction of the width. ``clutter`` blobs lie within ±4 px of the edge."""
    cx, cy = center
    hw, hh = size[0] / 2.0, size[1] / 2.0
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))

    def sdf(x, y):  # exact signed distance to a box
        dx = np.abs((x - cx) * c + (y - cy) * s) - hw
        dy = np.abs(-(x - cx) * s + (y - cy) * c) - hh
        return np.hypot(np.maximum(dx, 0), np.maximum(dy, 0)) + np.minimum(np.maximum(dx, dy), 0)

    F = _factor(shape, blur)
    img = render(shape, sdf, inside=inside, outside=outside, factor=F)
    rng = np.random.default_rng(seed)
    per = 4 * (hw + hh)

    def where(r):
        d, o = r.uniform(0, per), r.uniform(-4, 4)
        for nx, ny, length, x0, y0, tx, ty in (
            (0, -1, 2 * hw, -hw, -hh, 1, 0), (1, 0, 2 * hh, hw, -hh, 0, 1),
            (0, 1, 2 * hw, hw, hh, -1, 0), (-1, 0, 2 * hh, -hw, hh, 0, -1),
        ):  # fmt: skip
            if d <= length:
                x, y = x0 + d * tx + o * nx, y0 + d * ty + o * ny
                return cx + c * x - s * y, cy + s * x + c * y
            d -= length
        return cx, cy

    img = _clutter(img, rng, shape, clutter, where, inside, outside, F)
    return _finish(img, rng, blur, noise, dtype, F)
