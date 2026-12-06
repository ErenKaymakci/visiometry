# Speed

Generated with `python benchmarks/speed.py` on an Intel i7-14650HX laptop running on
battery (Windows "Balanced" plan), single thread, Windows power throttling disabled
for the benchmark process. Default settings (cubic B-spline sampling); `interp="bilinear"`
is about 2x faster. On mains power expect somewhat lower numbers.

Times in ms: best (10th percentile) / median of 25 runs.
Windows power throttling disabled: True

### 1. Same object, growing image (circle R = 40 px, line 140 px)

| image | circle gray | circle RGB | line gray | line RGB |
|---|---:|---:|---:|---:|
| 256×256 | 8.3 / 8.6 | 9.7 / 10.0 | 1.9 / 2.0 | 2.4 / 2.6 |
| 512×512 | 8.8 / 9.1 | 10.1 / 10.5 | 1.8 / 1.9 | 2.2 / 2.3 |
| 1024×1024 | 8.4 / 8.8 | 9.8 / 10.3 | 1.9 / 2.0 | 2.4 / 2.6 |
| 2048×2048 | 8.2 / 8.7 | 9.7 / 10.3 | 1.8 / 1.8 | 2.1 / 2.2 |
| 4096×4096 | 8.4 / 8.8 | 9.7 / 10.0 | 1.9 / 2.0 | 2.4 / 2.5 |
| 8192×8192 | 8.3 / 8.5 | — | 1.8 / 1.9 | — |

### 2. Object grows with the image (circle R = size/4, line length = size/2)

| image | R [px] | rays | circle | line length | calipers | line |
|---|---:|---:|---:|---:|---:|---:|
| 256×256 | 64 | 402 | 12.1 / 12.4 | 128 | 64 | 1.8 / 1.9 |
| 512×512 | 128 | 720 | 23.0 / 24.2 | 256 | 128 | 2.7 / 3.0 |
| 1024×1024 | 256 | 720 | 27.2 / 27.8 | 512 | 256 | 4.5 / 4.7 |
| 2048×2048 | 512 | 720 | 35.4 / 36.0 | 1024 | 400 | 7.6 / 7.9 |
| 4096×4096 | 1024 | 720 | 49.0 / 51.1 | 2048 | 400 | 10.0 / 10.6 |
