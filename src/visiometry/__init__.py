"""visiometry: subpixel-accurate dimensional measurement in images.

import visiometry as vm
res = vm.measure_circle(img, center=(100, 100), r_min=44, r_max=56)
line = vm.measure_line(img, start=(20, 50), end=(180, 60), search=8)
"""

from .circle import measure_circle
from .edges import curve_calipers, find_edges, sample
from .ellipse import measure_ellipse
from .fit import (
    FitError,
    circle_residuals,
    ellipse_residuals,
    fit_circle,
    fit_ellipse,
    fit_line,
    fit_rectangle,
    line_residuals,
    ransac_circle,
    ransac_ellipse,
    ransac_line,
    rectangle_corners,
    rectangle_residuals,
)
from .io import imread, read_pgm, write_pgm
from .line import measure_line
from .rectangle import measure_rectangle
from .results import CircleResult, EdgePoints, EllipseResult, LineResult, RectangleResult

__version__ = "0.1.0"

__all__ = [
    "CircleResult",
    "EdgePoints",
    "EllipseResult",
    "FitError",
    "LineResult",
    "RectangleResult",
    "circle_residuals",
    "curve_calipers",
    "ellipse_residuals",
    "find_edges",
    "fit_circle",
    "fit_ellipse",
    "fit_line",
    "fit_rectangle",
    "imread",
    "line_residuals",
    "measure_circle",
    "measure_ellipse",
    "measure_line",
    "measure_rectangle",
    "ransac_circle",
    "ransac_ellipse",
    "ransac_line",
    "read_pgm",
    "rectangle_corners",
    "rectangle_residuals",
    "sample",
    "write_pgm",
]
