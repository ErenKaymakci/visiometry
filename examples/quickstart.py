"""visiometry quickstart: measure a circle, ellipse, line and rectangle.

Run:  python quickstart.py
Needs: pip install "visiometry[image]"   (Pillow only for part 2)

Part 1 uses synthetic images whose true geometry is known, so you can see the error.
Part 2 measures a hole in one of the test images in ../testsample.
"""

from pathlib import Path

import visiometry as vm
from visiometry.synthetic import (
    make_circle_image,
    make_ellipse_image,
    make_line_image,
    make_rectangle_image,
)

print("visiometry", vm.__version__)

# ---------------------------------------------------------------------------
# 1) Synthetic images: true values known
# ---------------------------------------------------------------------------
print("\n--- synthetic ---")

# Circle: give a rough center and a radius range to search in.
img = make_circle_image((200, 200), center=(100.3, 99.7), radius=40, blur=1.2, noise=3)
c = vm.measure_circle(img, center=(102, 98), r_min=34, r_max=46)
print(f"circle    : center=({c.center[0]:.3f}, {c.center[1]:.3f})  R={c.radius:.4f}  "
      f"(true R=40)  rms={c.rms:.3f}  ok={c.ok}")  # fmt: skip

# Ellipse: rough center, semi-axes (a, b) and angle of the a axis [deg].
img = make_ellipse_image(
    (200, 200), center=(100.3, 99.7), axes=(60, 35), angle=20, blur=1.2, noise=3
)
e = vm.measure_ellipse(img, center=(101, 99), axes=(57, 37), angle=15)
print(f"ellipse   : a={e.a:.4f}  b={e.b:.4f}  angle={e.angle:.3f}°  "
      f"(true 60 / 35 / 20°)  ok={e.ok}")  # fmt: skip

# Line: two points roughly on the edge; calipers search ±search px across it.
img = make_line_image((200, 200), point=(100.3, 99.7), angle=10, blur=1.2, noise=3)
ln = vm.measure_line(img, start=(30, 87), end=(170, 112), search=8)
print(f"line      : angle={ln.angle:.4f}°  (true 10°)  "
      f"distance of true point = {ln.distance(100.3, 99.7):+.4f} px  ok={ln.ok}")  # fmt: skip

# Rectangle: rough center, size (width along angle, height) and angle.
img = make_rectangle_image(
    (200, 200), center=(100.3, 99.7), size=(110, 60), angle=15, blur=1.2, noise=3
)
r = vm.measure_rectangle(img, center=(101, 99), size=(106, 63), angle=13)
print(f"rectangle : {r.width:.4f} x {r.height:.4f}  angle={r.angle:.3f}°  "
      f"(true 110 x 60, 15°)  ok={r.ok}")  # fmt: skip
print("            corners:", [(round(float(x), 2), round(float(y), 2)) for x, y in r.corners])

# ---------------------------------------------------------------------------
# 2) A real image
# ---------------------------------------------------------------------------
path = Path(__file__).resolve().parent.parent / "testsample" / "circle_plate_01.png"
if path.exists():
    print("\n--- real image:", path.name, "---")
    img = vm.imread(path)  # gray or colour, any size
    print("image size:", img.shape)

    # The plain hole (bright) in the dark plate, roughly at (523, 596), R ~ 53.
    # polarity: walking outwards from the center, the edge goes light -> dark.
    hole = vm.measure_circle(img, center=(520, 600), r_min=43, r_max=63, polarity="light_to_dark")
    print(hole)
    print(f"diameter = {hole.diameter:.4f} px, inliers {hole.n_inliers}/{hole.n_valid}")

    # Everything is also available as a plain dict (e.g. for CSV / JSON).
    d = hole.to_dict()
    print("keys:", ", ".join(k for k in d if not isinstance(d[k], (list, dict))))

    # Per-caliper edge points: which ones RANSAC rejected and how far they were.
    ep = hole.edge_points  # NumPy arrays, one entry per caliper
    out = ep.valid & ~ep.inlier
    print(f"outliers: {out.sum()}")
    for x, y, res in list(zip(ep.x[out], ep.y[out], ep.residual[out], strict=True))[:5]:
        print(f"   ({x:7.2f}, {y:7.2f})  residual {res:+.2f} px")
else:
    print("\n(testsample image not found, skipping the real-image part)")

# A failed measurement does not raise: check `ok` and `message`.
fail = vm.measure_circle(make_line_image((100, 100)), center=(50, 50), r_min=20, r_max=30)
print("\nno circle there -> ok =", fail.ok, "|", fail.message)
