"""Measure the real PTB dPCR images with visiometry and compare with the annotations.

Data: evaluationdataset/ptb_dpcr_real (10 real camera images of dPCR droplets from
PTB, Zenodo 10.5281/zenodo.23757601). Each .json lists annotated circles in
normalised units (width = 1.0), origin at the bottom-left.

For every image: a visualisation with every measured circle, its number, and a side
panel with measured centre / radius next to the annotated values. All results go to
results.txt and results.csv.

    python examples/evaluate_ptb_real.py
"""

from __future__ import annotations

import csv
import glob
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import visiometry as vm

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "evaluationdataset" / "ptb_dpcr_real"
OUT = ROOT / "outputImages" / "ptb_dpcr_real"
W, H = 2752, 2208
SEARCH = 10  # radius search range +- [px]
JITTER = 1.5  # the initial guess is moved this far from the annotation [px]


def annotations(path):
    """Annotated circles in image pixels (x right, y down).

    The annotations are whole pixels; y is flipped (origin bottom-left). Unlike the
    synthetic PTB sets, no half-pixel shift is needed here (checked: mean offset of
    the measured centres is < 0.1 px without it, ~0.5 px with it).
    """
    d = json.load(open(path))
    return [(c["centre"]["x"] * W, H - c["centre"]["y"] * W, c["radius"] * W) for c in d["circles"]]


def font(size):
    for name in ("consola.ttf", "DejaVuSansMono.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def measure_image(img, gts):
    rows = []
    for k, (gx, gy, gr) in enumerate(gts, 1):
        inside = (
            gx - gr > SEARCH and gy - gr > SEARCH and gx + gr < W - SEARCH and gy + gr < H - SEARCH
        )
        # The droplets have a dark rim; the annotation follows its outer side, so
        # look for the dark -> light transition walking outwards.
        m = vm.measure_circle(img, (gx + JITTER, gy - JITTER), gr - SEARCH, gr + SEARCH,
                              polarity="dark_to_light")  # fmt: skip
        rows.append(dict(
            id=k, gt_x=gx, gt_y=gy, gt_r=gr, x=m.cx, y=m.cy, r=m.radius,
            dx=m.cx - gx, dy=m.cy - gy, dr=m.radius - gr, rms=m.rms,
            inliers=f"{m.n_inliers}/{m.n_valid}", ok=m.ok, full=inside,
        ))  # fmt: skip
    return rows


def visualise(img, rows, name, path):
    lo, hi = np.percentile(img, (0.5, 99.5))
    g = np.clip((img - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)
    panel_w = 1250
    canvas = Image.new("RGB", (W + panel_w, H), (24, 24, 28))
    canvas.paste(Image.fromarray(g).convert("RGB"), (0, 0))
    d = ImageDraw.Draw(canvas)
    f_id, f_txt, f_head = font(34), font(21), font(30)
    for r in rows:
        good = r["ok"] and r["full"]
        col = (40, 220, 60) if good else (255, 170, 0)
        d.ellipse([r["gt_x"] - r["gt_r"], r["gt_y"] - r["gt_r"], r["gt_x"] + r["gt_r"],
                   r["gt_y"] + r["gt_r"]], outline=(255, 60, 60), width=2)  # fmt: skip
        if np.isfinite(r["r"]):
            d.ellipse([r["x"] - r["r"], r["y"] - r["r"], r["x"] + r["r"], r["y"] + r["r"]],
                      outline=col, width=3)  # fmt: skip
            d.line([r["x"] - 8, r["y"], r["x"] + 8, r["y"]], fill=col, width=3)
            d.line([r["x"], r["y"] - 8, r["x"], r["y"] + 8], fill=col, width=3)
        d.text((r["gt_x"], r["gt_y"] + 22), str(r["id"]), fill=(255, 255, 0), font=f_id,
               anchor="mm")  # fmt: skip

    x0, y = W + 20, 18
    d.text((x0, y), f"{name}   visiometry vs annotation (px)", fill="white", font=f_head)
    y += 40
    d.text((x0, y), "green = measured  red = annotation  orange = cut by border / not ok",
           fill=(190, 190, 190), font=f_txt)  # fmt: skip
    y += 34
    hdr = " #     found x    found y   found R |  true x  true y  true R |    dx     dy     dR"
    d.text((x0, y), hdr, fill=(255, 255, 0), font=f_txt)
    y += 26
    step = max(14, min(26, (H - y - 120) // max(len(rows), 1)))
    ft = font(min(21, step - 2))
    for r in rows:
        line = (f"{r['id']:2d} {r['x']:10.3f} {r['y']:10.3f} {r['r']:9.3f} | "
                f"{r['gt_x']:7.1f} {r['gt_y']:7.1f} {r['gt_r']:7.1f} | "
                f"{r['dx']:+6.2f} {r['dy']:+6.2f} {r['dr']:+6.2f}")  # fmt: skip
        col = (230, 230, 230) if (r["ok"] and r["full"]) else (255, 170, 0)
        d.text((x0, y), line, fill=col, font=ft)
        y += step
    s = summary([r for r in rows if r["ok"] and r["full"]])
    y += 14
    for t in (f"full circles: {s['n']}   mean |centre diff| {s['dc']:.3f} px",
              f"radius: mean diff {s['dr']:+.3f} px, std {s['dr_std']:.3f} px",
              "annotations are whole pixels (+-0.5 px rounding)"):  # fmt: skip
        d.text((x0, y), t, fill=(120, 200, 255), font=f_txt)
        y += 28
    canvas.save(path, optimize=True)


def summary(rows):
    if not rows:
        return dict(n=0, dc=np.nan, dr=np.nan, dr_std=np.nan, dx=np.nan, dy=np.nan)
    a = lambda k: np.array([r[k] for r in rows])  # noqa: E731
    return dict(n=len(rows), dc=np.hypot(a("dx"), a("dy")).mean(), dx=a("dx").mean(),
                dy=a("dy").mean(), dr=a("dr").mean(), dr_std=a("dr").std(),
                dx_std=a("dx").std(), dy_std=a("dy").std(), r=a("r").mean())  # fmt: skip


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    all_rows, per_image = [], []
    for jf in sorted(glob.glob(str(DATA / "*.json"))):
        name = Path(jf).stem
        img = np.asarray(Image.open(jf[:-4] + "tif")).astype(float)
        rows = measure_image(img, annotations(jf))
        for r in rows:
            r["image"] = name
        visualise(img, rows, name, OUT / f"{name}_visu.png")
        good = [r for r in rows if r["ok"] and r["full"]]
        per_image.append((name, len(rows), summary(good)))
        all_rows += rows
        print(f"{name}: {len(rows)} circles, {len(good)} full + ok")

    keys = ["image", "id", "x", "y", "r", "gt_x", "gt_y", "gt_r", "dx", "dy", "dr", "rms",
            "inliers", "ok", "full"]  # fmt: skip
    with open(OUT / "results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(all_rows)

    good = [r for r in all_rows if r["ok"] and r["full"]]
    s = summary(good)
    L = ["visiometry on real PTB dPCR images (10 images)", "=" * 60, "",
         "Units: pixels. Annotation = PTB ground truth (whole pixels, +-0.5 px rounding).",
         "Call: measure_circle(img, guess, r-10, r+10, polarity='dark_to_light'),",
         f"guess = annotation moved by ({JITTER:+g}, {-JITTER:+g}) px.",
         "Statistics use circles fully inside the image with ok=True.", "",
         f"OVERALL: {s['n']} circles",
         f"  centre: mean dx {s['dx']:+.3f} (std {s['dx_std']:.3f}), "
         f"mean dy {s['dy']:+.3f} (std {s['dy_std']:.3f}), mean |d| {s['dc']:.3f}",
         f"  radius: mean {s['r']:.3f}, mean diff {s['dr']:+.3f}, std of diff {s['dr_std']:.3f}",
         "", "PER IMAGE", f"{'image':10s} {'circles':>7s} {'used':>5s} {'mean|dc|':>9s} "
         f"{'mean dR':>8s} {'std dR':>7s}"]  # fmt: skip
    for name, n, si in per_image:
        L.append(f"{name:10s} {n:7d} {si['n']:5d} {si['dc']:9.3f} {si['dr']:+8.3f} "
                 f"{si['dr_std']:7.3f}")  # fmt: skip
    L += ["", "ALL CIRCLES",
          f"{'image':10s} {'#':>3s} {'found x':>10s} {'found y':>10s} {'found R':>9s} | "
          f"{'true x':>7s} {'true y':>7s} {'true R':>7s} | {'dx':>6s} {'dy':>6s} {'dR':>6s} "
          f"{'rms':>6s} {'inliers':>8s} note"]  # fmt: skip
    for r in all_rows:
        note = "" if r["ok"] and r["full"] else ("cut by border" if not r["full"] else "not ok")
        L.append(
            f"{r['image']:10s} {r['id']:3d} {r['x']:10.3f} {r['y']:10.3f} {r['r']:9.3f} | "
            f"{r['gt_x']:7.1f} {r['gt_y']:7.1f} {r['gt_r']:7.1f} | {r['dx']:+6.2f} "
            f"{r['dy']:+6.2f} {r['dr']:+6.2f} {r['rms']:6.3f} {r['inliers']:>8s} {note}"
        )
    (OUT / "results.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L[:20]))


if __name__ == "__main__":
    main()
