"""Accuracy and speed of all measurement tools on synthetic images.

    python benchmarks/accuracy.py [N]      # N images per scenario (default 30)

Prints a Markdown table (copy it to benchmarks/RESULTS.md). Each image has a
random subpixel position and a rough initial guess (±2 px; ±2-4° for angles).
"""

from __future__ import annotations

import math
import platform
import sys
import time

import numpy as np
from speed import no_power_throttling  # same folder

import visiometry as vm
from visiometry.synthetic import (
    make_circle_image,
    make_ellipse_image,
    make_line_image,
    make_rectangle_image,
)

N = int(sys.argv[1]) if len(sys.argv) > 1 else 30

CIRCLES = {
    "R40, blur 1.2, noise 3": dict(R=40),
    "R40, noise 10": dict(R=40, noise=10),
    "R10, blur 1.5": dict(R=10, blur=1.5),
    "R120": dict(R=120, size=300),
    "R40, blur 2.5": dict(R=40, blur=2.5),
    "R40, 25 clutter blobs": dict(R=40, clutter=25),
    "R40, 90° arc, noise 5": dict(R=40, noise=5, arc=(20, 110)),
    "R40, guess ±5 px": dict(R=40, guess=5),
}
LINES = {
    "blur 1.2, noise 3": {},
    "noise 10": dict(noise=10),
    "blur 2.5": dict(blur=2.5),
    "20 clutter blobs": dict(clutter=20),
}


def rms(a) -> float:
    return float(np.sqrt(np.mean(np.square(a))))


def circles() -> None:
    print("### measure_circle\n")
    print("| scenario | center RMS [px] | radius RMS [px] | radius bias [px] | ok | ms |")
    print("|---|---:|---:|---:|---:|---:|")
    for name, s in CIRCLES.items():
        rng = np.random.default_rng(7)
        R, size, gs = s["R"], s.get("size", 200), s.get("guess", 2)
        span = max(6 if R > 12 else 4, gs + 3)
        ec, er, ok, ms = [], [], 0, []
        for k in range(N):
            c = (size / 2 + rng.uniform(-0.5, 0.5), size / 2 + rng.uniform(-0.5, 0.5))
            img = make_circle_image(
                (size, size), c, R, blur=s.get("blur", 1.2), noise=s.get("noise", 3),
                clutter=s.get("clutter", 0), seed=k,
            )  # fmt: skip
            g = (c[0] + rng.uniform(-gs, gs), c[1] + rng.uniform(-gs, gs))
            t = time.perf_counter()
            r = vm.measure_circle(img, g, R - span, R + span, angle_range=s.get("arc", (0, 360)))
            ms.append(1000 * (time.perf_counter() - t))
            ec.append(math.hypot(r.cx - c[0], r.cy - c[1]))
            er.append(r.radius - R)
            ok += r.ok
        print(
            f"| {name} | {rms(ec):.4f} | {rms(er):.4f} | {np.mean(er):+.4f} | {ok}/{N} "
            f"| {np.median(ms):.1f} |"
        )


def lines() -> None:
    print("\n### measure_line (140 px segment, search ±8 px)\n")
    print("| scenario | angle RMS [deg] | position RMS [px] | ok | ms |")
    print("|---|---:|---:|---:|---:|")
    for name, s in LINES.items():
        rng = np.random.default_rng(3)
        ea, eo, ok, ms = [], [], 0, []
        for k in range(N):
            ang = rng.uniform(-30, 30)
            p = np.array([100 + rng.uniform(-0.5, 0.5), 100 + rng.uniform(-0.5, 0.5)])
            img = make_line_image(
                (200, 200), p, ang, blur=s.get("blur", 1.2), noise=s.get("noise", 3),
                clutter=s.get("clutter", 0), seed=k,
            )  # fmt: skip
            a = math.radians(ang + rng.uniform(-2, 2))
            u = np.array([math.cos(a), math.sin(a)])
            m = p + rng.uniform(-2, 2) * np.array([-u[1], u[0]])
            t = time.perf_counter()
            r = vm.measure_line(img, m - 70 * u, m + 70 * u, search=8)
            ms.append(1000 * (time.perf_counter() - t))
            ea.append(((r.angle - ang + 90) % 180) - 90)
            eo.append(r.distance(*p))
            ok += r.ok
        print(f"| {name} | {rms(ea):.4f} | {rms(eo):.4f} | {ok}/{N} | {np.median(ms):.1f} |")


def da(a, b):
    return ((a - b + 90) % 180) - 90


def ellipses() -> None:
    print("\n### measure_ellipse (a = 60, b = 35, random angle)\n")
    print("| scenario | center RMS [px] | a RMS [px] | b RMS [px] | angle RMS [deg] | ok | ms |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    cases = {"blur 1.2, noise 3": {}, "noise 10": dict(noise=10), "blur 2.5": dict(blur=2.5),
             "20 clutter blobs": dict(clutter=20)}  # fmt: skip
    for name, s in cases.items():
        rng = np.random.default_rng(11)
        e, ok, ms = [], 0, []
        for k in range(N):
            c = (110 + rng.uniform(-0.5, 0.5), 110 + rng.uniform(-0.5, 0.5))
            ang = rng.uniform(-90, 90)
            img = make_ellipse_image(
                (220, 220), c, (60, 35), ang, blur=s.get("blur", 1.2), noise=s.get("noise", 3),
                clutter=s.get("clutter", 0), seed=k,
            )  # fmt: skip
            g = (c[0] + rng.uniform(-2, 2), c[1] + rng.uniform(-2, 2))
            t = time.perf_counter()
            r = vm.measure_ellipse(img, g, (57, 37), ang + rng.uniform(-4, 4))
            ms.append(1000 * (time.perf_counter() - t))
            e.append((math.hypot(r.cx - c[0], r.cy - c[1]), r.a - 60, r.b - 35, da(r.angle, ang)))
            ok += r.ok
        e = np.array(e)
        print(f"| {name} | {rms(e[:, 0]):.4f} | {rms(e[:, 1]):.4f} | {rms(e[:, 2]):.4f} "
              f"| {rms(e[:, 3]):.4f} | {ok}/{N} | {np.median(ms):.1f} |")  # fmt: skip


def rectangles() -> None:
    print("\n### measure_rectangle (110 x 60, random angle)\n")
    print("| scenario | center RMS [px] | width RMS [px] | height RMS [px] | angle RMS [deg] "
          "| ok | ms |")  # fmt: skip
    print("|---|---:|---:|---:|---:|---:|---:|")
    for name, s in {"blur 1.2, noise 3": {}, "noise 10": dict(noise=10),
                    "blur 2.5": dict(blur=2.5), "axis-aligned, noise 3": dict(aligned=True),
                    "20 clutter blobs": dict(clutter=20)}.items():  # fmt: skip
        rng = np.random.default_rng(13)
        e, ok, ms = [], 0, []
        for k in range(N):
            c = (110 + rng.uniform(-0.5, 0.5), 110 + rng.uniform(-0.5, 0.5))
            ang = 0.0 if s.get("aligned") else rng.uniform(-45, 45)
            img = make_rectangle_image(
                (220, 220), c, (110, 60), ang, blur=s.get("blur", 1.2), noise=s.get("noise", 3),
                clutter=s.get("clutter", 0), seed=k,
            )  # fmt: skip
            g = (c[0] + rng.uniform(-2, 2), c[1] + rng.uniform(-2, 2))
            t = time.perf_counter()
            r = vm.measure_rectangle(img, g, (107, 63), ang + rng.uniform(-2, 2))
            ms.append(1000 * (time.perf_counter() - t))
            e.append((math.hypot(r.cx - c[0], r.cy - c[1]), r.width - 110, r.height - 60,
                      da(r.angle, ang)))  # fmt: skip
            ok += r.ok
        e = np.array(e)
        print(f"| {name} | {rms(e[:, 0]):.4f} | {rms(e[:, 1]):.4f} | {rms(e[:, 2]):.4f} "
              f"| {rms(e[:, 3]):.4f} | {ok}/{N} | {np.median(ms):.1f} |")  # fmt: skip


def phase_bias() -> None:
    print("\n### Sub-pixel phase bias on grid-aligned straight edges (noise-free)\n")
    print("Worst edge-position error over 7 x 7 edge / sampling phases [px].\n")
    print("| interp, subpixel | blur 0.8 | blur 1.2 | blur 2.0 |")
    print("|---|---:|---:|---:|")
    for interp, sub in (("bilinear", "parabola"), ("bspline", "gauss")):
        row = []
        for blur in (0.8, 1.2, 2.0):
            w = 0.0
            for pe in np.linspace(0, 0.9, 7):
                x = 100 + pe
                img = make_line_image((40, 200), (x, 20), 90.0, blur=blur, noise=0, dtype=None)
                for ps in np.linspace(0, 0.9, 7):
                    r = vm.measure_line(img, (100 + ps, 32), (100 + ps, 8), search=8,
                                        interp=interp, subpixel=sub)  # fmt: skip
                    w = max(w, abs(r.point[0] - x))
            row.append(w)
        print(f"| {interp}, {sub} | " + " | ".join(f"{v:.4f}" for v in row) + " |")


if __name__ == "__main__":
    no_power_throttling()
    print(f"N = {N} images per scenario, uint8, {platform.processor() or platform.machine()}\n")
    circles()
    lines()
    ellipses()
    rectangles()
    phase_bias()
