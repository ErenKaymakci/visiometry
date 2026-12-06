# Changelog

## 0.1.0 – 2026-12-06

- Four tools on one pipeline (calipers → subpixel edges → RANSAC → least squares):
  - `measure_circle()`: rays with along-arc averaging, 3-point RANSAC, Kasa fit,
    σ²/2R curvature correction, re-centering.
  - `measure_ellipse()`: calipers along the normals of the nominal ellipse, 5-point
    RANSAC, direct ellipse fit, point-wise σ²κ/2 curvature correction.
  - `measure_line()`: perpendicular calipers, 2-point RANSAC, orthogonal fit.
  - `measure_rectangle()`: each side measured like a line, joint right-angled fit,
    per-side inliers re-selected with the joint orientation held fixed.
- Cubic B-spline sampling on small prefiltered tiles (`interp`) and log-parabola
  subpixel peaks (`subpixel`): no sub-pixel phase bias on grid-aligned edges
  (0.003 px instead of 0.034 px). Time stays independent of the image size.
- RANSAC with MSAC scoring and an inlier threshold that adapts to the edge noise.
- Building blocks: `sample`, `find_edges`, `curve_calipers`, `fit_*`, `ransac_*`,
  `*_residuals`, `rectangle_corners`.
- Synthetic images of all four shapes, rendered like a camera (blur on a 4× finer
  grid, then pixel integration).
- Interactive explorer `visiometry-gui` (extra `[gui]`).
- Benchmarks `benchmarks/accuracy.py` and `benchmarks/speed.py`.
