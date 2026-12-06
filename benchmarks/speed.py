"""Measurement time vs. image size and object size.

    python benchmarks/speed.py

Times are the 10th percentile / median of repeated runs [ms], single process.
Methods are interleaved within each repetition so CPU turbo/thermal changes hit
all of them equally.
"""

from __future__ import annotations

import math
import sys
import time

import numpy as np

import visiometry as vm
from visiometry.synthetic import make_circle_image, make_line_image

REPS = 25


def no_power_throttling() -> bool:
    """Opt this process out of Windows power throttling (EcoQoS).

    On laptops (especially on battery) Windows moves processes that pause, even
    briefly, to efficiency cores / low clocks, which made identical runs 4-10x
    slower. Returns True if the setting was applied.
    """
    if sys.platform != "win32":
        return False
    import ctypes
    from ctypes import wintypes

    class State(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG),
                    ("StateMask", wintypes.ULONG)]  # fmt: skip

    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetCurrentProcess.restype = wintypes.HANDLE
    k.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p,
                                        wintypes.DWORD]  # fmt: skip
    k.SetProcessInformation.restype = wintypes.BOOL
    # ProcessPowerThrottling = 4; control EXECUTION_SPEED (0x1) and switch it off
    st = State(1, 0x1, 0)
    return bool(k.SetProcessInformation(k.GetCurrentProcess(), 4, ctypes.byref(st),
                                        ctypes.sizeof(st)))  # fmt: skip


def bench(fs: dict) -> dict:
    for f in fs.values():
        f()
    ts = {k: [] for k in fs}
    for _ in range(REPS):
        for k, f in fs.items():
            t = time.perf_counter()
            f()
            ts[k].append(1000 * (time.perf_counter() - t))
    return {k: (np.percentile(v, 10), np.median(v)) for k, v in ts.items()}


def fmt(p) -> str:
    return f"{p[0]:.1f} / {p[1]:.1f}"


def circle_img(size, R):
    c = (size / 2 + 0.3, size / 2 - 0.2)
    if size <= 1024:
        return make_circle_image((size, size), c, R, blur=1.2, noise=3), c
    # big images: render the object on a small tile and paste it into a flat image
    t = int(2 * R + 40)
    tile = make_circle_image((t, t), (t / 2 + 0.3, t / 2 - 0.2), R, blur=1.2, noise=3)
    img = np.full((size, size), 200, np.uint8)
    o = size // 2 - t // 2
    img[o : o + t, o : o + t] = tile
    return img, (o + t / 2 + 0.3, o + t / 2 - 0.2)


def line_img(size):
    p = (size / 2 + 0.3, size / 2 - 0.2)
    if size <= 1024:
        return make_line_image((size, size), p, 10.0, blur=1.2, noise=3), p
    return None, p


def fixed_object() -> None:
    print("### 1. Same object, growing image (circle R = 40 px, line 140 px)\n")
    print("| image | circle gray | circle RGB | line gray | line RGB |")
    print("|---|---:|---:|---:|---:|")
    for size in (256, 512, 1024, 2048, 4096, 8192):
        img, c = circle_img(size, 40)
        g = (c[0] + 1.5, c[1] - 1)
        # straight edge through the middle: a dark half-plane pasted around the circle
        limg = img.copy()
        yy = np.arange(size)[:, None]
        limg[yy > size / 2 + 60 + 0.18 * (np.arange(size)[None, :] - size / 2)] = 50
        ly = size / 2 + 60
        s, e = (size / 2 - 70, ly - 0.18 * 70), (size / 2 + 70, ly + 0.18 * 70)
        fs = {
            "c": lambda img=img, g=g: vm.measure_circle(img, g, 34, 46),
            "l": lambda li=limg, s=s, e=e: vm.measure_line(li, s, e, search=8),
        }
        if size <= 4096:
            rgb, lrgb = np.dstack([img] * 3), np.dstack([limg] * 3)
            fs["cr"] = lambda rgb=rgb, g=g: vm.measure_circle(rgb, g, 34, 46)
            fs["lr"] = lambda lr=lrgb, s=s, e=e: vm.measure_line(lr, s, e, search=8)
        r = bench(fs)
        na = "—"
        print(
            f"| {size}×{size} | {fmt(r['c'])} | {fmt(r['cr']) if 'cr' in r else na} "
            f"| {fmt(r['l'])} | {fmt(r['lr']) if 'lr' in r else na} |"
        )


def growing_object() -> None:
    print("\n### 2. Object grows with the image (circle R = size/4, line length = size/2)\n")
    print("| image | R [px] | rays | circle | line length | calipers | line |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    cases = []  # build every image first: rendering heats the CPU and skews timings
    for size in (256, 512, 1024, 2048, 4096):
        R = size / 4
        img, c = circle_img(size, R)
        L = size / 2
        a = math.radians(10)
        u = np.array([math.cos(a), math.sin(a)])
        p = np.array([size / 2, size / 2])
        yy, xx = np.arange(size)[:, None], np.arange(size)[None, :]
        limg = np.where((yy - p[1]) * u[0] - (xx - p[0]) * u[1] > 0, 200, 50).astype(np.uint8)
        cases.append((size, R, img, (c[0] + 1.5, c[1] - 1), L, limg, p - L / 2 * u, p + L / 2 * u))
    for size, R, img, g, L, limg, s, e in cases:
        r = bench(
            {
                "c": lambda img=img, g=g, R=R: vm.measure_circle(img, g, R - 6, R + 6),
                "l": lambda li=limg, s=s, e=e: vm.measure_line(li, s, e, search=8),
            }
        )
        rays = int(np.clip(round(2 * math.pi * R), 16, 720))
        cal = int(np.clip(round(L / 2), 8, 400))
        print(
            f"| {size}×{size} | {R:.0f} | {rays} | {fmt(r['c'])} "
            f"| {L:.0f} | {cal} | {fmt(r['l'])} |"
        )


if __name__ == "__main__":
    throttling_off = no_power_throttling()
    print(f"Times in ms: best (10th percentile) / median of {REPS} runs.")
    print(f"Windows power throttling disabled: {throttling_off}\n")
    fixed_object()
    growing_object()
