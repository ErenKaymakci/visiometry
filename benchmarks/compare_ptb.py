"""Compare visiometry with OpenCV and scikit-image on PTB circle images.

Two data sets in evaluationdataset/ (PTB, Zenodo 10.5281/zenodo.23757601):

* ptb_synthetic_blur03: synthetic, exact ground truth (Gaussian blur sigma 3 px)
* ptb_dpcr_real: real camera images, annotations rounded to whole pixels

Every method gets the same task as in an inspection: a rough initial guess (centre
and radius up to +-3 px off) and a radius search range of +-10 px. Only circles fully
inside the image are used. Results are written after every image (low memory).

    pip install opencv-python-headless scikit-image
    python benchmarks/compare_ptb.py
"""

from __future__ import annotations

import csv
import glob
import json
import time
import warnings
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from skimage import feature, measure

import visiometry as vm

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputImages" / "method_comparison"
W, H = 2752, 2208
SEARCH, JITTER, FAIL = 10.0, 3.0, 2.0

DATASETS = {
    # name: (folder, half-pixel shift of the annotations, visiometry polarity)
    "synthetic (exact truth)": ("ptb_synthetic_blur03", 0.5, "light_to_dark"),
    "real dPCR (whole-pixel annotations)": ("ptb_dpcr_real", 0.0, "dark_to_light"),
}


def ground_truth(path, shift):
    d = json.load(open(path))  # origin bottom-left, normalised to the width
    return [(c["centre"]["x"] * W - shift, H - c["centre"]["y"] * W - shift, c["radius"] * W)
            for c in d["circles"]]  # fmt: skip


def roi(img, cx, cy, r):
    m = int(np.ceil(r + SEARCH + 4))
    x0, y0 = max(int(cx) - m, 0), max(int(cy) - m, 0)
    return img[y0 : int(cy) + m + 1, x0 : int(cx) + m + 1], x0, y0


def in_annulus(xy, cx, cy, r):
    d = np.hypot(xy[:, 0] - cx, xy[:, 1] - cy)
    return xy[(d > r - SEARCH) & (d < r + SEARCH)]


def ransac(pts, thr):
    if len(pts) < 3:
        return None
    model, _ = measure.ransac(pts, measure.CircleModel, min_samples=3,
                              residual_threshold=thr, max_trials=300, rng=0)  # fmt: skip
    return None if model is None else tuple(model.params)


# ---------------------------------------------------------------- methods
def m_visiometry(img, u8, cx, cy, r, pol):
    m = vm.measure_circle(img, (cx, cy), r - SEARCH, r + SEARCH, polarity=pol)
    return m.cx, m.cy, m.radius


def m_cv_hough(img, u8, cx, cy, r, pol):
    sub, x0, y0 = roi(u8, cx, cy, r)
    c = cv2.HoughCircles(sub, cv2.HOUGH_GRADIENT_ALT, dp=1.5, minDist=r, param1=100,
                         param2=0.5, minRadius=int(r - SEARCH),
                         maxRadius=int(np.ceil(r + SEARCH)))  # fmt: skip
    if c is None:
        return None
    c = c[0] + [x0, y0, 0]
    return tuple(c[np.argmin(np.hypot(c[:, 0] - cx, c[:, 1] - cy))])


def m_cv_contour(img, u8, cx, cy, r, pol):
    sub, x0, y0 = roi(u8, cx, cy, r)
    _, bw = cv2.threshold(sub, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cs, _ = cv2.findContours(bw, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    best = None
    for c in cs:
        xy = in_annulus(c[:, 0, :].astype(float) + [x0, y0], cx, cy, r)
        if best is None or len(xy) > len(best):
            best = xy
    if best is None or len(best) < 5:
        return None
    (ex, ey), (a, b), _ = cv2.fitEllipse(best.astype(np.float32))
    return ex, ey, (a + b) / 4


def m_sk_canny(img, u8, cx, cy, r, pol):
    sub, x0, y0 = roi(img, cx, cy, r)
    yy, xx = np.nonzero(feature.canny(sub, sigma=2.0))
    return ransac(in_annulus(np.c_[xx + x0, yy + y0].astype(float), cx, cy, r), 1.0)


def m_sk_contour(img, u8, cx, cy, r, pol):
    sub, x0, y0 = roi(img, cx, cy, r)
    level = float(np.percentile(sub, 50) + np.percentile(sub, 2)) / 2
    best = None
    for c in measure.find_contours(sub, level):
        xy = in_annulus(c[:, ::-1] + [x0, y0], cx, cy, r)
        if best is None or len(xy) > len(best):
            best = xy
    return None if best is None else ransac(best, 0.5)


METHODS = {
    "visiometry": m_visiometry,
    "OpenCV HoughCircles (ALT)": m_cv_hough,
    "OpenCV Otsu contour + fitEllipse": m_cv_contour,
    "skimage Canny + RANSAC": m_sk_canny,
    "skimage subpixel contour + RANSAC": m_sk_contour,
}


def run_dataset(label, folder, shift, pol, writer):
    rows = []
    files = sorted(glob.glob(str(ROOT / "evaluationdataset" / folder / "*.json")))
    for i, f in enumerate(files):
        img = np.asarray(Image.open(f[:-4] + "tif")).astype(float)
        u8 = np.clip(np.round(img), 0, 255).astype(np.uint8)
        rng = np.random.default_rng(1000 + i)
        gts = [
            g
            for g in ground_truth(f, shift)
            if min(g[0] - g[2], g[1] - g[2], W - g[0] - g[2], H - g[1] - g[2]) > SEARCH + 4
        ]
        for j, (gx, gy, gr) in enumerate(gts):
            cx, cy, r = np.array([gx, gy, gr]) + rng.uniform(-JITTER, JITTER, 3)
            for name, fn in METHODS.items():
                t = time.perf_counter()
                try:
                    res = fn(img, u8, cx, cy, r, pol)
                    mx, my, mr = map(float, res) if res is not None else (np.nan,) * 3
                except Exception:
                    mx = my = mr = np.nan
                row = dict(dataset=label, image=Path(f).stem, circle=j, method=name,
                           gt_x=gx, gt_y=gy, gt_r=gr, x=mx, y=my, r=mr,
                           dc=np.hypot(mx - gx, my - gy), dr=mr - gr,
                           ms=1e3 * (time.perf_counter() - t))  # fmt: skip
                rows.append(row)
                writer.writerow(row)
        print(f"{label}: {i + 1}/{len(files)}", flush=True)
    return rows


def stats(rs):
    dc = np.array([r["dc"] for r in rs])
    dr = np.array([r["dr"] for r in rs])
    good = np.isfinite(dc) & (dc < FAIL) & (np.abs(dr) < FAIL)
    if not good.any():
        return dict(n=len(rs), fail=100.0, c=np.nan, c95=np.nan, rb=np.nan, rs=np.nan,
                    ms=np.median([r["ms"] for r in rs]))  # fmt: skip
    return dict(
        n=len(rs), fail=100 * (1 - good.mean()), c=np.sqrt(np.mean(dc[good] ** 2)),
        c95=np.percentile(dc[good], 95), rb=dr[good].mean(), rs=dr[good].std(),
        ms=np.median([r["ms"] for r in rs]),
    )  # fmt: skip


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fh = open(OUT / "results.csv", "w", newline="")
    keys = ["dataset", "image", "circle", "method", "gt_x", "gt_y", "gt_r", "x", "y", "r",
            "dc", "dr", "ms"]  # fmt: skip
    writer = csv.DictWriter(fh, fieldnames=keys)
    writer.writeheader()
    L = ["visiometry vs OpenCV vs scikit-image on PTB circle images", "=" * 64, "",
         f"Initial guess up to +-{JITTER:g} px off (centre, radius); radius range "
         f"+-{SEARCH:g} px; circles fully inside the image.",
         f"failure = no result or error > {FAIL:g} px. Accuracy over the successful ones.",
         "centre = RMS of the centre distance; radius bias = mean(found - true);",
         "radius std = scatter of (found - true); ms = median time per circle.", ""]  # fmt: skip
    for label, (folder, shift, pol) in DATASETS.items():
        rows = run_dataset(label, folder, shift, pol, writer)
        fh.flush()
        n_img = len({r["image"] for r in rows})
        L += [f"{label}: {n_img} images, {len(rows) // len(METHODS)} circles", "-" * 64,
              f"{'method':36s} {'fail %':>6s} {'centre':>7s} {'p95':>6s} {'R bias':>7s} "
              f"{'R std':>6s} {'ms':>6s}"]  # fmt: skip
        for name in METHODS:
            s = stats([r for r in rows if r["method"] == name])
            L.append(f"{name:36s} {s['fail']:6.1f} {s['c']:7.3f} {s['c95']:6.3f} "
                     f"{s['rb']:+7.3f} {s['rs']:6.3f} {s['ms']:6.1f}")  # fmt: skip
        L.append("")
    fh.close()
    (OUT / "results.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
