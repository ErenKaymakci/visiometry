# Benchmark results

Generated with `python benchmarks/accuracy.py 30` (single thread, laptop on battery,
Windows power throttling disabled; timings are indicative). Defaults: cubic B-spline
sampling and Gaussian (log-parabola) sub-pixel peaks.

N = 30 images per scenario, uint8, Intel64 Family 6 Model 183 Stepping 1, GenuineIntel

### measure_circle

| scenario | center RMS [px] | radius RMS [px] | radius bias [px] | ok | ms |
|---|---:|---:|---:|---:|---:|
| R40, blur 1.2, noise 3 | 0.0088 | 0.0044 | -0.0001 | 30/30 | 9.6 |
| R40, noise 10 | 0.0300 | 0.0145 | -0.0007 | 30/30 | 9.6 |
| R10, blur 1.5 | 0.0332 | 0.0130 | +0.0029 | 30/30 | 2.9 |
| R120 | 0.0058 | 0.0029 | -0.0001 | 30/30 | 25.0 |
| R40, blur 2.5 | 0.0427 | 0.0209 | -0.0047 | 30/30 | 8.3 |
| R40, 25 clutter blobs | 0.0221 | 0.0133 | +0.0022 | 28/30 | 8.5 |
| R40, 90° arc, noise 5 | 0.1871 | 0.1647 | -0.0192 | 30/30 | 3.1 |
| R40, guess ±5 px | 0.0088 | 0.0044 | -0.0001 | 30/30 | 9.2 |

### measure_line (140 px segment, search ±8 px)

| scenario | angle RMS [deg] | position RMS [px] | ok | ms |
|---|---:|---:|---:|---:|
| blur 1.2, noise 3 | 0.0097 | 0.0069 | 30/30 | 2.0 |
| noise 10 | 0.0346 | 0.0207 | 30/30 | 1.9 |
| blur 2.5 | 0.0437 | 0.0288 | 30/30 | 2.0 |
| 20 clutter blobs | 0.0383 | 0.0265 | 30/30 | 2.0 |

### measure_ellipse (a = 60, b = 35, random angle)

| scenario | center RMS [px] | a RMS [px] | b RMS [px] | angle RMS [deg] | ok | ms |
|---|---:|---:|---:|---:|---:|---:|
| blur 1.2, noise 3 | 0.0091 | 0.0122 | 0.0074 | 0.0123 | 30/30 | 17.4 |
| noise 10 | 0.0315 | 0.0417 | 0.0249 | 0.0422 | 30/30 | 17.7 |
| blur 2.5 | 0.0430 | 0.0572 | 0.0346 | 0.0559 | 30/30 | 17.9 |
| 20 clutter blobs | 0.0188 | 0.0216 | 0.0155 | 0.0336 | 30/30 | 18.5 |

### measure_rectangle (110 x 60, random angle)

| scenario | center RMS [px] | width RMS [px] | height RMS [px] | angle RMS [deg] | ok | ms |
|---|---:|---:|---:|---:|---:|---:|
| blur 1.2, noise 3 | 0.0103 | 0.0149 | 0.0118 | 0.0125 | 30/30 | 5.0 |
| noise 10 | 0.0337 | 0.0512 | 0.0408 | 0.0430 | 30/30 | 5.3 |
| blur 2.5 | 0.0464 | 0.0646 | 0.0549 | 0.0577 | 30/30 | 5.2 |
| axis-aligned, noise 3 | 0.0104 | 0.0152 | 0.0097 | 0.0120 | 30/30 | 5.0 |
| 20 clutter blobs | 0.0186 | 0.0288 | 0.0174 | 0.0166 | 20/30 | 6.0 |

### Sub-pixel phase bias on grid-aligned straight edges (noise-free)

Worst edge-position error over 7 x 7 edge / sampling phases [px].

| interp, subpixel | blur 0.8 | blur 1.2 | blur 2.0 |
|---|---:|---:|---:|
| bilinear, parabola | 0.0472 | 0.0340 | 0.0177 |
| bspline, gauss | 0.0054 | 0.0027 | 0.0006 |
