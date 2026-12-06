"""Measure the plate images in testsample/ with all four tools.

    python examples/measure_testsample.py [input_dir] [output_dir]

For every image the features are found automatically (Otsu threshold, connected
components, inscribed circle), measured with visiometry, and drawn with their
values into ``output_dir`` (plus results.csv and REPORT.md). Two kinds of
repeatability are reported:

* within an image: the same feature measured 30 times, each time from a randomly
  shifted initial guess (center ±3 px, size ±3 px, angle ±2°) and a new RANSAC
  seed. This shows how much the result depends on where the calipers land.
* across images: the same feature in the different plate poses. This also contains
  real changes (perspective, lens distortion, distance), so it is an upper bound.

A camera's repeatability (several shots of the same pose) cannot be measured from
these images: every image shows a different pose.
"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, Ellipse, Polygon  # noqa: E402
from scipy import ndimage  # noqa: E402

import visiometry as vm  # noqa: E402
from visiometry.synthetic import make_circle_image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
IN_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "testsample"
OUT_DIR = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "outputImages"
N_REPEAT = 30
CIRCLES = ("circle", "circle_thin_lines", "circle_bars", "circle_slits")
NAMES = {
    "circle": "plain circular hole",
    "circle_thin_lines": "circle with thin lines",
    "circle_bars": "circle with thick bars",
    "circle_slits": "circle with cross slits",
    "ellipse": "plain hole, measured as ellipse",
    "line": "long plate edge",
    "plate": "plate outline (rectangle)",
    "rounded_rect": "rounded rectangular hole",
}


# ------------------------------------------------------------------ detection
def otsu(img: np.ndarray) -> float:
    hist = np.bincount(img.ravel(), minlength=256).astype(float)
    p = hist / hist.sum()
    w = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    between = (mu[-1] * w - mu) ** 2 / np.maximum(w * (1 - w), 1e-12)
    return float(np.argmax(between))


def disk(r: int) -> np.ndarray:
    y, x = np.mgrid[-r : r + 1, -r : r + 1]
    return x * x + y * y <= r * r


def oriented_box(mask: np.ndarray):
    """Center, (long, short) size and angle [deg] of the long side, from PCA."""
    ys, xs = np.nonzero(mask)
    p = np.c_[xs, ys].astype(float)
    c = p.mean(axis=0)
    vec = np.linalg.eigh(np.cov((p - c).T))[1][:, ::-1]  # major axis first
    q = (p - c) @ vec
    lo, hi = q.min(axis=0), q.max(axis=0)
    center = c + vec @ ((lo + hi) / 2)
    ang = math.degrees(math.atan2(vec[1, 0], vec[0, 0]))
    return center, hi - lo + 1, ang


def detect(img: np.ndarray) -> dict:
    """Rough positions of the plate and its holes (what an operator would click)."""
    bright = img > otsu(img)
    lab, _ = ndimage.label(~bright)
    plate = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    plate = ndimage.binary_fill_holes(plate)
    holes = plate & bright
    # close the slits of the cross-slit circle so that it is one blob again
    closed = ndimage.binary_closing(holes, structure=disk(9)) & plate
    lab_h, nh = ndimage.label(closed)
    dist = ndimage.distance_transform_edt(closed)
    feats = []
    for k in range(1, nh + 1):
        m = lab_h == k
        r_in = float(dist[m].max())
        if r_in < 15:
            continue  # the thin paper-clip slot
        cy, cx = np.unravel_index(np.argmax(np.where(m, dist, 0)), dist.shape)
        t = np.linspace(0, 2 * np.pi, 720, endpoint=False)
        rx = np.clip(np.round(cx + (r_in + 8) * np.cos(t)).astype(int), 0, img.shape[1] - 1)
        ry = np.clip(np.round(cy + (r_in + 8) * np.sin(t)).astype(int), 0, img.shape[0] - 1)
        feats.append(dict(
            cx=float(cx), cy=float(cy), r=r_in, mask=m,
            ring=1.0 - closed[ry, rx].mean(),  # 1.0: nothing bright just outside the disk
            area_closed=m.sum() / (math.pi * r_in**2),  # > 1: something sticks out
            area_raw=(holes & m).sum() / m.sum(),  # < 1: slits inside
        ))  # fmt: skip
    out = {}
    circ = [f for f in feats if f["ring"] > 0.75 and f["area_closed"] < 1.4]
    if len(circ) == 4:
        circ.sort(key=lambda f: f["area_raw"])
        out["circle_slits"] = circ.pop(0)
        circ.sort(key=lambda f: f["area_closed"])
        out["circle_bars"] = circ.pop(-1)
        circ.sort(key=lambda f: f["ring"])
        out["circle_thin_lines"] = circ.pop(0)
        out["circle"] = circ.pop(0)
    best = None
    for f in feats:
        if f["ring"] > 0.75 and f["area_closed"] < 1.4:
            continue
        c, size, ang = oriented_box(f["mask"])
        fill = f["mask"].sum() / (size[0] * size[1])
        if fill > 0.88 and (best is None or fill > best[0]):
            best = (fill, dict(center=c, size=size, angle=ang))
    if best:
        out["rounded_rect"] = best[1]
    c, size, ang = oriented_box(plate)
    out["plate"] = dict(center=c, size=size, angle=ang)
    return out


# ---------------------------------------------------------------- measurement
def line_nominal(init):
    """Midpoint, direction and half length of the measured plate side."""
    c, (w, h), ang = init["center"], init["size"], init["angle"]
    t = math.radians(ang)
    u, v = np.array([math.cos(t), math.sin(t)]), np.array([-math.sin(t), math.cos(t)])
    return c - v * h / 2, u, 0.35 * w


def measure(img, kind, init, rng=None):
    """Measure one feature; with ``rng`` the initial guess is randomly perturbed."""
    j = (lambda s: rng.uniform(-s, s)) if rng is not None else (lambda s: 0.0)
    seed = int(rng.integers(1 << 30)) if rng is not None else 0
    if kind in CIRCLES:
        cx, cy, r = init["cx"] + j(3), init["cy"] + j(3), init["r"] + j(3)
        return vm.measure_circle(img, (cx, cy), r - 10, r + 10, polarity="light_to_dark",
                                 seed=seed)  # fmt: skip
    if kind == "ellipse":
        cx, cy, r = init["cx"] + j(3), init["cy"] + j(3), init["r"] + j(3)
        return vm.measure_ellipse(img, (cx, cy), (r, r), j(90), search=10,
                                  polarity="light_to_dark", seed=seed)  # fmt: skip
    if kind in ("plate", "rounded_rect"):
        c = init["center"] + [j(3), j(3)]
        size = init["size"] + [j(3), j(3)]
        pol = "dark_to_light" if kind == "plate" else "light_to_dark"
        margin = 12 if kind == "plate" else 26  # the hole has large corner radii
        return vm.measure_rectangle(img, c, size, init["angle"] + j(2), search=10,
                                    corner_margin=margin, polarity=pol, seed=seed)  # fmt: skip
    if kind == "line":  # the long side of the plate that faces -v
        mid, u, half = line_nominal(init)
        t = math.atan2(u[1], u[0]) + math.radians(j(2))
        u = np.array([math.cos(t), math.sin(t)])
        mid = mid + [j(3), j(3)]
        # walking from +u to -u puts the outside (-v) on the right-hand side
        return vm.measure_line(img, mid + half * u, mid - half * u, search=12,
                               polarity="dark_to_light", seed=seed)  # fmt: skip
    raise ValueError(kind)


def values(kind, r, init) -> dict:
    """The quantities reported for each tool."""
    if kind in CIRCLES:
        return dict(cx=r.cx, cy=r.cy, radius=r.radius)
    if kind == "ellipse":
        return dict(cx=r.cx, cy=r.cy, a=r.a, b=r.b, a_minus_b=r.a - r.b, angle=r.angle)
    if kind in ("plate", "rounded_rect"):
        return dict(cx=r.cx, cy=r.cy, width=r.width, height=r.height, angle=r.angle)
    # position: signed distance of the (fixed) nominal midpoint from the fitted line
    return dict(angle=r.angle, offset=r.distance(*line_nominal(init)[0]))


def angle_std(a):
    """Standard deviation of angles that are defined modulo 180°."""
    a = np.radians(np.asarray(a, float)) * 2
    m = np.arctan2(np.sin(a).mean(), np.cos(a).mean())
    d = (a - m + np.pi) % (2 * np.pi) - np.pi
    return float(np.degrees(d.std(ddof=1)) / 2)


def spread(runs) -> dict:
    """Std of every reported value over repeated measurements."""
    out = {}
    for key in runs[0]:
        v = np.array([r[key] for r in runs], float)
        out[key] = angle_std(v) if key == "angle" else float(v.std(ddof=1))
    if "cx" in out:
        out["center"] = math.hypot(out.pop("cx"), out.pop("cy"))
    return out


# ------------------------------------------------------------------- drawing
COLORS = {"ellipse": "#e879f9", "plate": "#4ade80", "rounded_rect": "#a3e635", "line": "#facc15"}


def draw(img, results, path):
    h, w = img.shape
    fig = plt.figure(figsize=(w / 100, h / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    ax.set_xlim(-0.5, w - 0.5), ax.set_ylim(h - 0.5, -0.5)
    ax.axis("off")
    box = dict(boxstyle="round,pad=0.3", fc="black", ec="none", alpha=0.75)
    for kind, (r, rep) in results.items():
        col = COLORS.get(kind, "#22d3ee")
        ep = r.edge_points
        ax.plot(ep.x[ep.inlier], ep.y[ep.inlier], ".", color="#22c55e", ms=1.5)
        out = ep.valid & ~ep.inlier
        ax.plot(ep.x[out], ep.y[out], "x", color="#ef4444", ms=3)
        flag = "" if r.ok else f"\nCHECK: {r.message}"
        if not np.isfinite(r.rms):
            continue
        if kind in CIRCLES:
            ax.add_patch(Circle((r.cx, r.cy), r.radius, fill=False, ec=col, lw=1.2))
            ax.plot([r.cx], [r.cy], "+", color=col, ms=8)
            txt = f"R = {r.radius:.3f} px\nσ = {rep['radius']:.4f} px{flag}"
            ax.text(r.cx + r.radius + 8, r.cy - 12, txt, color=col, fontsize=8, va="center",
                    bbox=box)  # fmt: skip
        elif kind == "ellipse":
            ax.add_patch(Ellipse((r.cx, r.cy), 2 * r.a, 2 * r.b, angle=r.angle, fill=False,
                                 ec=col, lw=1, ls="--"))  # fmt: skip
            txt = f"ellipse a = {r.a:.3f}  b = {r.b:.3f}\na − b = {r.a - r.b:.3f} px{flag}"
            ax.text(r.cx, r.cy + r.a + 14, txt, color=col, fontsize=8, ha="center", va="top",
                    bbox=box)  # fmt: skip
        elif kind in ("plate", "rounded_rect"):
            ax.add_patch(Polygon(r.corners, closed=True, fill=False, ec=col, lw=1.2))
            name = "plate" if kind == "plate" else "rect hole"
            txt = (f"{name} {r.width:.3f} × {r.height:.3f} px\n"
                   f"σ = {rep['width']:.4f} / {rep['height']:.4f} px{flag}")  # fmt: skip
            x, y = (r.cx, r.cy) if kind == "plate" else (r.cx, r.cy + r.height / 2 + 20)
            ax.text(x, y, txt, color=col, fontsize=8, ha="center", va="center", bbox=box)
        else:
            a = r.start - 0.15 * (r.end - r.start)
            b = r.end + 0.15 * (r.end - r.start)
            ax.plot([a[0], b[0]], [a[1], b[1]], color=col, lw=1.2)
            m = 0.5 * (r.start + r.end) + 28 * r.normal
            txt = (f"line {r.angle:.3f}°  rms {r.rms:.3f} px\n"
                   f"σ = {rep['offset']:.4f} px / {rep['angle']:.4f}°{flag}")  # fmt: skip
            m = np.clip(m, [130, 20], [w - 130, h - 20])  # keep the label inside
            ax.text(*m, txt, color=col, fontsize=8, ha="center", va="center", bbox=box)
    fig.savefig(path, dpi=100)
    plt.close(fig)


# ------------------------------------------------------------------ analysis
SIDES = ("top", "right", "bottom", "left")


def edge_bow(r) -> list[dict]:
    """Straightness of the plate sides: a parabola through the residuals along each
    side. A systematic bow that is much larger than the scatter around the parabola
    means the edge is curved in the image (lens distortion or a bent plate)."""
    ep, out = r.edge_points, []
    for s in range(4):
        m = (r.side == s) & ep.valid
        if m.sum() < 10:
            out.append(dict(side=SIDES[s], valid=int(m.sum()), n=int((r.side == s).sum())))
            continue
        d = ep.xy[m] - ep.xy[m].mean(axis=0)
        t = d @ np.linalg.svd(d, full_matrices=False)[2][0]
        res = ep.residual[m]
        c = np.polyfit(t, res, 2)
        curve = res - np.polyval(c, t)
        out.append(dict(side=SIDES[s], valid=int(m.sum()), n=int((r.side == s).sum()),
                        length=float(np.ptp(t)), bow=float(c[0] * (np.ptp(t) / 2) ** 2),
                        rms_line=float(np.sqrt(np.mean(res**2))),
                        rms_curve=float(np.sqrt(np.mean(curve**2)))))  # fmt: skip
    return out


def camera_stats(img, r) -> dict:
    """Noise (local high-pass) and gray levels inside / outside a measured hole."""
    f = img.astype(float)
    yy, xx = np.mgrid[0 : f.shape[0], 0 : f.shape[1]]
    d = np.hypot(xx - r.cx, yy - r.cy)
    hp = (f - ndimage.uniform_filter(f, 7)) * math.sqrt(49 / 48)
    inside, outside = d < r.radius - 8, (d > r.radius + 8) & (d < r.radius + 25)
    return dict(noise_in=hp[inside].std(), noise_out=hp[outside].std(),
                level_in=float(np.median(f[inside])), level_out=float(np.median(f[outside])),
                psf=r.psf_sigma)  # fmt: skip


def simulate_shots(stats: list[dict], radius: float, n: int = 50) -> dict:
    """Shot-to-shot repeatability expected from the measured noise, contrast and blur:
    the same synthetic circle imaged ``n`` times with fresh noise."""
    psf = np.mean([s["psf"] for s in stats])
    blur = math.sqrt(max(psf**2 - 1 / 12, 0.01))  # the renderer adds the pixel area
    noise = np.mean([0.5 * (s["noise_in"] + s["noise_out"]) for s in stats])
    hi, lo = np.mean([s["level_in"] for s in stats]), np.mean([s["level_out"] for s in stats])
    c = (150.37, 149.71)
    rs, cs = [], []
    for k in range(n):
        img = make_circle_image((300, 300), c, radius, blur=blur, noise=noise,
                                             inside=hi, outside=lo, seed=100 + k)  # fmt: skip
        r = vm.measure_circle(img, (c[0] + 1, c[1] - 1), radius - 10, radius + 10,
                              polarity="light_to_dark")  # fmt: skip
        rs.append(r.radius)
        cs.append((r.cx, r.cy))
    cs = np.array(cs)
    return dict(noise=noise, contrast=hi - lo, psf=psf, n=n, radius_std=float(np.std(rs, ddof=1)),
                center_std=float(np.hypot(*cs.std(axis=0, ddof=1))),
                radius_bias=float(np.mean(rs) - radius))  # fmt: skip


# ---------------------------------------------------------------------- main
def run():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in IN_DIR.iterdir() if p.suffix.lower() in (".png", ".bmp", ".tif"))
    rows, per_feature = [], {}
    extra = dict(bow={}, stats=[])
    for f in files:
        img = vm.imread(f)
        det = detect(img)
        jobs = [(k, det[k]) for k in CIRCLES if k in det]
        if "circle" in det:
            jobs.append(("ellipse", det["circle"]))
        jobs += [("line", det["plate"]), ("plate", det["plate"])]
        if "rounded_rect" in det:
            jobs.append(("rounded_rect", det["rounded_rect"]))
        results = {}
        for kind, init in jobs:
            r = measure(img, kind, init)
            rng = np.random.default_rng(1234)
            runs = [values(kind, measure(img, kind, init, rng), init) for _ in range(N_REPEAT)]
            rep = spread(runs)
            results[kind] = (r, rep)
            if kind == "plate":
                extra["bow"][f.name] = edge_bow(r)
            if kind == "circle" and r.ok:
                extra["stats"].append(camera_stats(img, r))
            val = values(kind, r, init)
            per_feature.setdefault(kind, []).append((f.name, val, rep, r))
            rows.append(dict(image=f.name, feature=kind, ok=r.ok, message=r.message, rms=r.rms,
                             inliers=f"{r.n_inliers}/{r.n_calipers}", **val,
                             **{f"repeat_std_{k}": v for k, v in rep.items()}))  # fmt: skip
            vals = "  ".join(f"{k}={v:.4f}" for k, v in val.items())
            reps = "  ".join(f"{k}={v:.4f}" for k, v in rep.items())
            print(f"{f.name}  {kind:18s} ok={r.ok!s:5} {vals}   repeat σ: {reps}")
        draw(img, results, OUT_DIR / f"{f.stem}_measured.png")
    fields = ["image", "feature", "ok", "message", "rms", "inliers"]
    fields += sorted({k for r in rows for k in r} - set(fields))
    with open(OUT_DIR / "results.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields)
        wr.writeheader()
        wr.writerows(rows)
    radius = np.mean([v["radius"] for _, v, _, r in per_feature["circle"] if r.ok])
    extra["sim"] = simulate_shots(extra["stats"], radius)
    s = extra["sim"]
    print(f"\nsimulated shot-to-shot: radius σ {s['radius_std']:.4f} px, "
          f"center σ {s['center_std']:.4f} px")  # fmt: skip
    return files, per_feature, extra


def report(files, per_feature, extra):
    s = extra["sim"]
    L = ["# visiometry on testsample/", "",
         f"{len(files)} images of the same plate in different poses, 1280 × 1024, 8 bit. "
         "Values in pixels.", "",
         "## Summary", "",
         "| feature | value (mean over poses) | σ poses | range | σ repeat (median) |",
         "|---|---:|---:|---:|---:|"]  # fmt: skip
    for kind, key in (("circle", "radius"), ("circle_thin_lines", "radius"),
                      ("circle_bars", "radius"), ("circle_slits", "radius"),
                      ("ellipse", "a"), ("ellipse", "b"), ("ellipse", "a_minus_b"),
                      ("rounded_rect", "width"), ("rounded_rect", "height"),
                      ("plate", "width"), ("plate", "height")):  # fmt: skip
        good = [(v, rep) for _, v, rep, r in per_feature.get(kind, []) if r.ok]
        if len(good) < 2:
            continue
        x = np.array([v[key] for v, _ in good])
        rp = np.median([rep[key] for _, rep in good])
        L.append(f"| {NAMES[kind]}: {key} | {x.mean():.4f} | {x.std(ddof=1):.4f} | "
                 f"{np.ptp(x):.4f} | {rp:.4f} |")  # fmt: skip
    L += ["",
          f"**Expected shot-to-shot repeatability** (same pose, fresh camera noise; simulated "
          f"with the measured noise {s['noise']:.2f} gray, contrast {s['contrast']:.0f} gray "
          f"and blur σ {s['psf']:.2f} px, {s['n']} shots): radius σ **{s['radius_std']:.4f} "
          f"px**, center σ **{s['center_std']:.4f} px**.", "",
          "## Plate edges: straightness", "",
          "Residuals along each plate side, fitted with a parabola. `bow` is the "
          "sagitta over the side; `rms line` is the scatter around a straight line, `rms "
          "curve` around the parabola. A bow much larger than `rms curve` means the edge "
          "is curved in the image (lens distortion, or a bent plate).", "",
          "| image | side | valid calipers | length | bow | rms line | rms curve |",
          "|---|---|---:|---:|---:|---:|---:|"]  # fmt: skip
    for name, sides in extra["bow"].items():
        for b in sides:
            if "bow" in b:
                L.append(f"| {name} | {b['side']} | {b['valid']}/{b['n']} "
                         f"| {b['length']:.0f} | {b['bow']:+.3f} | {b['rms_line']:.3f} "
                         f"| {b['rms_curve']:.3f} |")  # fmt: skip
            else:
                L.append(f"| {name} | {b['side']} | {b['valid']}/{b['n']} | | | | |")
    # radius vs. distance from the image center (all circular holes, all poses)
    d, rad = [], []
    for kind in CIRCLES:
        for _, v, _, r in per_feature.get(kind, []):
            if r.ok:
                d.append(math.hypot(v["cx"] - 639.5, v["cy"] - 511.5))
                rad.append(v["radius"])
    d, rad = np.array(d), np.array(rad)
    if len(d) > 3:
        c = np.polyfit(d**2, rad, 1)
        L += ["", "## Radius vs. position in the image", "",
              f"All {len(d)} circular-hole measurements: correlation between radius and "
              f"distance from the image center = {np.corrcoef(d, rad)[0, 1]:+.2f}. A fit "
              f"R ≈ {c[1]:.3f} {c[0] * 1e6:+.3f}·10⁻⁶·d² means a hole 500 px from the center "
              f"has its radius changed by {c[0] * 500**2:+.3f} px: radial lens distortion "
              f"(barrel), consistent with the bowed plate edges. Removing this trend reduces "
              f"the radius scatter of the holes from σ {rad.std(ddof=1):.3f} to "
              f"{np.std(rad - np.polyval(c, d**2), ddof=2):.3f} px. Calibrate the lens "
              "before comparing sizes across the field of view."]  # fmt: skip
    L += ["", "## Details", ""]
    L += [
        "* **σ repeat**: standard deviation of 30 measurements of the same feature in the "
         "same image, each from a randomly shifted initial guess (±3 px, ±2°) and a new "
         "RANSAC seed.",
         "* **σ poses**: standard deviation of the same feature over the images (ok results "
         "only). The plate moves and tilts between images, so this includes real "
         "perspective and lens effects; it is an upper bound, not the camera's "
         "repeatability (that needs several shots of one pose).", ""]  # fmt: skip
    for kind, items in per_feature.items():
        keys = [k for k in items[0][1] if k not in ("cx", "cy")]
        L += [f"## {NAMES[kind]} (`{kind}`)", ""]
        L += ["| image | ok | " + " | ".join(keys) + " | σ repeat | rms | inliers |",
              "|---|---|" + "---:|" * (len(keys) + 3)]  # fmt: skip
        for name, val, rep, r in items:
            main = {"radius": "radius", "a": "a", "width": "width", "angle": "offset"}
            mk = next(k for k in main if k in val)
            rk = main[mk] if main[mk] in rep else mk
            unit = "°" if rk == "angle" else ""
            cells = [f"{val[k]:.4f}" for k in keys]
            L.append(f"| {name} | {'yes' if r.ok else 'CHECK'} | " + " | ".join(cells)
                     + f" | {rep[rk]:.4f}{unit} ({rk}) | {r.rms:.4f} "
                     f"| {r.n_inliers}/{r.n_calipers} |")  # fmt: skip
        good = [(v, rep) for _, v, rep, r in items if r.ok]
        for key in ("radius", "a", "b", "a_minus_b", "width", "height"):
            if good and key in good[0][0]:
                x = np.array([v[key] for v, _ in good])
                rp = [rep[key] for _, rep in good if key in rep]
                rtxt = f", median σ repeat {np.median(rp):.4f}" if rp else ""
                L.append("")
                L.append(f"**{key}** over {len(x)} poses: mean {x.mean():.4f}, σ poses "
                         f"{x.std(ddof=1):.4f}, range {np.ptp(x):.4f}{rtxt}")  # fmt: skip
        bad = [(n, r.message) for n, _, _, r in items if not r.ok]
        for n, msg in bad:
            L.append(f"\n{n}: not ok — {msg}")
        L.append("")
    (OUT_DIR / "REPORT.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    # The output contains σ and —; a Windows console code page (e.g. cp1254) cannot
    # encode them when the output is redirected to a file or pipe.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    report(*run())
