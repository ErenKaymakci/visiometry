"""Compare visiometry, OpenCV and scikit-image on the testsample circle holes.

No ground truth exists for these images, so the methods are compared on what can be
measured without it:

* repeatability: 20 runs per hole with the initial guess moved up to +-3 px
  (centre and radius) -> std of radius and centre within one image
* consistency across the 5 poses: std of the mean radius of the same physical hole
  (includes lens distortion, the same for every method)
* agreement: mean radius difference to visiometry
* failures: no result, or a radius outside the search range

    python examples/compare_testsample.py
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

import visiometry as vm

ROOT = Path(__file__).resolve().parent.parent


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ts = load(ROOT / "examples" / "measure_testsample.py", "measure_testsample")
cp = load(ROOT / "benchmarks" / "compare_ptb.py", "compare_ptb")
OUT = ROOT / "outputImages" / "method_comparison"
FEATURES = ["circle", "circle_thin_lines", "circle_bars", "circle_slits"]
RUNS, JITTER = 20, 3.0


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    files = sorted((ROOT / "testsample").glob("*.png"))
    # res[feature][method] = list over images of arrays (RUNS, 3)
    res = {f: {m: [] for m in cp.METHODS} for f in FEATURES}
    for i, path in enumerate(files):
        img = vm.imread(path).astype(float)
        u8 = np.clip(np.round(img), 0, 255).astype(np.uint8)
        found = ts.detect(u8)
        for feat in FEATURES:
            if feat not in found:
                continue
            d = found[feat]
            rng = np.random.default_rng(100 * i + FEATURES.index(feat))
            guesses = np.array([d["cx"], d["cy"], d["r"]]) + rng.uniform(-JITTER, JITTER, (RUNS, 3))
            for name, fn in cp.METHODS.items():
                out = []
                for cx, cy, r in guesses:
                    try:
                        o = fn(img, u8, cx, cy, r, "light_to_dark")
                        o = tuple(map(float, o)) if o is not None else (np.nan,) * 3
                    except Exception:
                        o = (np.nan,) * 3
                    if not abs(o[2] - r) <= cp.SEARCH:
                        o = (np.nan,) * 3
                    out.append(o)
                res[feat][name].append(np.array(out))
        print(f"{path.name} done", flush=True)

    L = ["Methods on testsample (5 images, 4 circular holes each, no ground truth)",
         "=" * 78, "",
         f"{RUNS} runs per hole and image, initial guess +-{JITTER:g} px off. Units: px.",
         "fail      = no result / radius outside the search range (of all runs)",
         "R mean    = mean radius over images",
         "R std rep = radius std over the runs within one image (mean over images)",
         "c std rep = centre std over the runs within one image",
         "R std pose= std over the 5 images of the per-image median radius",
         "dR vs vm  = mean radius difference to visiometry", ""]  # fmt: skip
    for feat in FEATURES:
        L += [f"{feat}", "-" * 78,
              f"{'method':36s} {'fail%':>5s} {'R mean':>8s} {'R std rep':>9s} "
              f"{'c std rep':>9s} {'R std pose':>10s} {'dR vs vm':>8s}"]  # fmt: skip
        ref = [np.nanmedian(a[:, 2]) for a in res[feat]["visiometry"]]
        for name in cp.METHODS:
            arrs = res[feat][name]
            if not arrs:
                continue
            allr = np.concatenate(arrs)
            fail = 100 * np.isnan(allr[:, 2]).mean()
            med = np.array([np.nanmedian(a[:, 2]) if np.isfinite(a[:, 2]).any() else np.nan
                            for a in arrs])  # fmt: skip
            rstd = np.nanmean([np.nanstd(a[:, 2]) for a in arrs if np.isfinite(a[:, 2]).sum() > 1])
            cstd = np.nanmean([np.hypot(np.nanstd(a[:, 0]), np.nanstd(a[:, 1]))
                               for a in arrs if np.isfinite(a[:, 0]).sum() > 1])  # fmt: skip
            L.append(
                f"{name:36s} {fail:5.1f} {np.nanmean(med):8.3f} {rstd:9.4f} {cstd:9.4f} "
                f"{np.nanstd(med, ddof=1):10.4f} {np.nanmean(med - np.array(ref)):+8.3f}"
            )
        L.append("")
    (OUT / "testsample_results.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
