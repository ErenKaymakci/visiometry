"""Result containers returned by the measurement tools."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class EdgePoints:
    """One entry per caliper (profile). Invalid calipers have NaN coordinates."""

    x: np.ndarray
    y: np.ndarray
    amplitude: np.ndarray
    valid: np.ndarray
    inlier: np.ndarray
    residual: np.ndarray

    def __len__(self) -> int:
        return len(self.x)

    @property
    def xy(self) -> np.ndarray:
        return np.c_[self.x, self.y]


def _nan_points(n: int) -> EdgePoints:
    z = np.full(n, np.nan)
    f = np.zeros(n, bool)
    return EdgePoints(z, z.copy(), np.zeros(n), f, f.copy(), z.copy())


@dataclass
class CircleResult:
    cx: float
    cy: float
    radius: float
    rms: float
    """RMS geometric residual of the inliers [px]."""
    n_inliers: int
    n_valid: int
    """Calipers that found an edge."""
    n_calipers: int
    psf_sigma: float
    """Estimated (or given) blur sigma used for the curvature correction [px]."""
    radius_correction: float
    """Added to the fitted radius: sigma² / 2R [px]."""
    edge_points: EdgePoints = field(repr=False)
    ok: bool = True
    message: str = ""

    @property
    def center(self) -> tuple[float, float]:
        return (self.cx, self.cy)

    @property
    def diameter(self) -> float:
        return 2.0 * self.radius

    @property
    def inlier_ratio(self) -> float:
        return self.n_inliers / self.n_calipers if self.n_calipers else 0.0

    def to_dict(self) -> dict:
        return dict(
            cx=self.cx, cy=self.cy, radius=self.radius, rms=self.rms,
            n_inliers=self.n_inliers, n_valid=self.n_valid, n_calipers=self.n_calipers,
            psf_sigma=self.psf_sigma, radius_correction=self.radius_correction,
            ok=self.ok, message=self.message,
        )  # fmt: skip

    def __repr__(self) -> str:
        if not self.ok and not math.isfinite(self.radius):
            return f"CircleResult(ok=False, message={self.message!r})"
        return (
            f"CircleResult(center=({self.cx:.4f}, {self.cy:.4f}), radius={self.radius:.4f}, "
            f"rms={self.rms:.4f}, inliers={self.n_inliers}/{self.n_calipers}, ok={self.ok})"
        )


@dataclass
class LineResult:
    point: np.ndarray
    """Point on the fitted line closest to the middle of the search region."""
    direction: np.ndarray
    """Unit vector, oriented like start -> end."""
    start: np.ndarray
    """Nominal start projected onto the fitted line."""
    end: np.ndarray
    """Nominal end projected onto the fitted line."""
    rms: float
    n_inliers: int
    n_valid: int
    n_calipers: int
    edge_points: EdgePoints = field(repr=False)
    ok: bool = True
    message: str = ""

    @property
    def normal(self) -> np.ndarray:
        """Unit normal (-dy, dx): the right-hand side walking start -> end on screen."""
        return np.array([-self.direction[1], self.direction[0]])

    @property
    def angle(self) -> float:
        """Direction angle [deg]; 0 = +x, positive toward +y (clockwise on screen)."""
        return math.degrees(math.atan2(self.direction[1], self.direction[0]))

    @property
    def inlier_ratio(self) -> float:
        return self.n_inliers / self.n_calipers if self.n_calipers else 0.0

    def distance(self, x: float, y: float) -> float:
        """Signed distance of (x, y) to the line (positive on the normal side)."""
        return float(np.dot(np.array([x, y]) - self.point, self.normal))

    def to_dict(self) -> dict:
        return dict(
            point=self.point.tolist(), direction=self.direction.tolist(), angle=self.angle,
            start=self.start.tolist(), end=self.end.tolist(), rms=self.rms,
            n_inliers=self.n_inliers, n_valid=self.n_valid, n_calipers=self.n_calipers,
            ok=self.ok, message=self.message,
        )  # fmt: skip

    def __repr__(self) -> str:
        if not self.ok and not np.all(np.isfinite(self.point)):
            return f"LineResult(ok=False, message={self.message!r})"
        return (
            f"LineResult(point=({self.point[0]:.4f}, {self.point[1]:.4f}), "
            f"angle={self.angle:.4f}°, rms={self.rms:.4f}, "
            f"inliers={self.n_inliers}/{self.n_calipers}, ok={self.ok})"
        )


@dataclass
class EllipseResult:
    cx: float
    cy: float
    a: float
    """Semi-major axis [px]."""
    b: float
    """Semi-minor axis [px]."""
    angle: float
    """Direction of the major axis [deg], in [-90, 90); 0 = +x, positive toward +y."""
    rms: float
    n_inliers: int
    n_valid: int
    n_calipers: int
    psf_sigma: float
    """Estimated (or given) blur sigma used for the curvature correction [px]."""
    edge_points: EdgePoints = field(repr=False)
    ok: bool = True
    message: str = ""

    @property
    def center(self) -> tuple[float, float]:
        return (self.cx, self.cy)

    @property
    def axes(self) -> tuple[float, float]:
        """Full major and minor axis lengths (2a, 2b) [px]."""
        return (2.0 * self.a, 2.0 * self.b)

    @property
    def params(self) -> tuple[float, float, float, float, float]:
        return (self.cx, self.cy, self.a, self.b, self.angle)

    @property
    def inlier_ratio(self) -> float:
        return self.n_inliers / self.n_calipers if self.n_calipers else 0.0

    def to_dict(self) -> dict:
        return dict(
            cx=self.cx, cy=self.cy, a=self.a, b=self.b, angle=self.angle, rms=self.rms,
            n_inliers=self.n_inliers, n_valid=self.n_valid, n_calipers=self.n_calipers,
            psf_sigma=self.psf_sigma, ok=self.ok, message=self.message,
        )  # fmt: skip

    def __repr__(self) -> str:
        if not math.isfinite(self.a):
            return f"EllipseResult(ok=False, message={self.message!r})"
        return (
            f"EllipseResult(center=({self.cx:.4f}, {self.cy:.4f}), a={self.a:.4f}, "
            f"b={self.b:.4f}, angle={self.angle:.4f}°, rms={self.rms:.4f}, "
            f"inliers={self.n_inliers}/{self.n_calipers}, ok={self.ok})"
        )


@dataclass
class RectangleResult:
    cx: float
    cy: float
    width: float
    """Size along the width direction (``angle``) [px]."""
    height: float
    """Size perpendicular to it [px]."""
    angle: float
    """Direction of the width side [deg]; 0 = +x, positive toward +y."""
    rms: float
    n_inliers: int
    n_valid: int
    n_calipers: int
    edge_points: EdgePoints = field(repr=False)
    side: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0, int))
    """Side of each caliper: 0 top, 1 right, 2 bottom, 3 left (rectangle frame)."""
    ok: bool = True
    message: str = ""

    @property
    def center(self) -> tuple[float, float]:
        return (self.cx, self.cy)

    @property
    def size(self) -> tuple[float, float]:
        return (self.width, self.height)

    @property
    def params(self) -> tuple[float, float, float, float, float]:
        return (self.cx, self.cy, self.width, self.height, self.angle)

    @property
    def corners(self) -> np.ndarray:
        """Top-left, top-right, bottom-right, bottom-left (in the rectangle frame)."""
        from .fit import rectangle_corners

        return rectangle_corners(self.params)

    @property
    def inlier_ratio(self) -> float:
        return self.n_inliers / self.n_calipers if self.n_calipers else 0.0

    def to_dict(self) -> dict:
        return dict(
            cx=self.cx, cy=self.cy, width=self.width, height=self.height, angle=self.angle,
            corners=self.corners.tolist(), rms=self.rms, n_inliers=self.n_inliers,
            n_valid=self.n_valid, n_calipers=self.n_calipers, ok=self.ok, message=self.message,
        )  # fmt: skip

    def __repr__(self) -> str:
        if not math.isfinite(self.width):
            return f"RectangleResult(ok=False, message={self.message!r})"
        return (
            f"RectangleResult(center=({self.cx:.4f}, {self.cy:.4f}), size=({self.width:.4f}, "
            f"{self.height:.4f}), angle={self.angle:.4f}°, rms={self.rms:.4f}, "
            f"inliers={self.n_inliers}/{self.n_calipers}, ok={self.ok})"
        )
