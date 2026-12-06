import math

import numpy as np
import pytest

import visiometry as vm
from visiometry.synthetic import make_ellipse_image


def ellipse_points(e, n=200, noise=0.0, seed=0):
    cx, cy, a, b, ang = e
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    c, s = math.cos(math.radians(ang)), math.sin(math.radians(ang))
    x, y = a * np.cos(t), b * np.sin(t)
    p = np.c_[cx + c * x - s * y, cy + s * x + c * y]
    return p + np.random.default_rng(seed).normal(0, noise, p.shape)


def angle_err(a, b):
    return ((a - b + 90) % 180) - 90


def test_fit_ellipse_exact_and_canonical():
    e = (120.3, 80.7, 50.0, 30.0, 25.0)
    assert np.allclose(vm.fit_ellipse(ellipse_points(e)), e, atol=1e-8)
    # axes given the other way round come back as a >= b with the angle turned by 90°
    r = vm.fit_ellipse(ellipse_points((0.0, 0.0, 20.0, 40.0, 10.0)))
    assert r[2] == pytest.approx(40) and r[3] == pytest.approx(20)
    assert angle_err(r[4], 100.0) == pytest.approx(0, abs=1e-6)


def test_ellipse_residuals_sign_and_scale():
    e = (10.0, 20.0, 30.0, 12.0, -40.0)
    p = ellipse_points(e, 48)  # includes the ends of both axes
    n, k = vm.fit.ellipse_normals(p, e)
    assert np.allclose(vm.ellipse_residuals(p, e), 0, atol=1e-9)
    # Sampson distance is first order: small error where the curvature is high
    assert np.allclose(vm.ellipse_residuals(p + 0.2 * n, e), 0.2, atol=5e-3)
    assert np.allclose(vm.ellipse_residuals(p - 0.2 * n, e), -0.2, atol=5e-3)
    assert k.min() == pytest.approx(12 / 30**2) and k.max() == pytest.approx(30 / 12**2)


def test_ransac_ellipse_outliers():
    e = (100.0, 90.0, 60.0, 35.0, 30.0)
    p = ellipse_points(e, 300, noise=0.03)
    rng = np.random.default_rng(1)
    bad = rng.choice(300, 90, replace=False)
    p[bad] += rng.uniform(-6, 6, (90, 2))
    r, inl = vm.ransac_ellipse(p, threshold=1.0)
    assert np.allclose(r[:4], e[:4], atol=0.03) and abs(angle_err(r[4], e[4])) < 0.05
    assert inl.sum() < 300 - 50


def test_fit_ellipse_too_few_points():
    with pytest.raises(vm.FitError):
        vm.fit_ellipse(np.zeros((4, 2)))


@pytest.mark.parametrize("angle", [0.0, 35.0, -70.0])
def test_measure_ellipse_accuracy(angle):
    rng = np.random.default_rng(2)
    errs = []
    for k in range(6):
        c = (110 + rng.uniform(-0.5, 0.5), 100 + rng.uniform(-0.5, 0.5))
        img = make_ellipse_image((220, 200), c, (60, 35), angle, blur=1.2, noise=3, seed=k)
        r = vm.measure_ellipse(img, (c[0] + 1.5, c[1] - 1), (57, 37), angle + 3)
        assert r.ok
        errs.append((math.hypot(r.cx - c[0], r.cy - c[1]), r.a - 60, r.b - 35,
                     angle_err(r.angle, angle)))  # fmt: skip
    e = np.array(errs)
    assert e[:, 0].max() < 0.04
    assert abs(e[:, 1].mean()) < 0.01 and abs(e[:, 2].mean()) < 0.01
    assert np.abs(e[:, 3]).max() < 0.05


def test_ellipse_curvature_correction_removes_bias():
    img = make_ellipse_image((200, 200), (100.3, 99.6), (60, 25), 10, blur=2.0, noise=0,
                             dtype=None)  # fmt: skip
    on = vm.measure_ellipse(img, (101, 99), (58, 27), 12)
    off = vm.measure_ellipse(img, (101, 99), (58, 27), 12, curvature_correction=False)
    # the bias σ²κ/2 is largest at the ends of the major axis (κ = a/b²), so it
    # mostly shortens a; at the ends of the minor axis κ = b/a² is small
    assert off.a - 60 < -0.1 and abs(off.b - 25) < 0.02
    assert abs(on.a - 60) < 0.01 and abs(on.b - 25) < 0.01
    assert on.psf_sigma == pytest.approx(math.sqrt(2.0**2 + 1 / 12), abs=0.1)


def test_ellipse_clutter_and_debug():
    c = (100.3, 99.7)
    img = make_ellipse_image((200, 200), c, (60, 35), 20, blur=1.2, noise=3, clutter=15, seed=3)
    dbg = {}
    r = vm.measure_ellipse(img, (101.5, 98.6), (57, 37), 15, debug=dbg)
    assert math.hypot(r.cx - c[0], r.cy - c[1]) < 0.06 and abs(r.a - 60) < 0.05
    assert r.n_inliers < r.n_valid
    assert dbg["kind"] == "ellipse" and dbg["profile"].shape[0] == r.n_calipers
    assert r.axes == (2 * r.a, 2 * r.b) and r.to_dict()["ok"] == r.ok


def test_ellipse_no_edge_and_bad_args():
    r = vm.measure_ellipse(np.full((100, 100), 80, np.uint8), (50, 50), (30, 20))
    assert not r.ok and "ok=False" in repr(r)
    with pytest.raises(ValueError):
        vm.measure_ellipse(np.zeros((50, 50)), (25, 25), (0, 10))
