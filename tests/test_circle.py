import numpy as np
import pytest

import visiometry as vm
from visiometry.synthetic import make_circle_image


def err(res, c, r):
    return np.hypot(res.cx - c[0], res.cy - c[1]), res.radius - r


def test_basic_accuracy():
    c = (100.3, 99.7)
    img = make_circle_image((200, 200), c, 40, blur=1.2, noise=3, seed=1)
    res = vm.measure_circle(img, (101.8, 98.6), 34, 46)
    ec, er = err(res, c, 40)
    assert res.ok and res.n_inliers > 0.9 * res.n_calipers
    assert ec < 0.03 and abs(er) < 0.015
    assert res.diameter == pytest.approx(2 * res.radius)


@pytest.mark.parametrize("R, blur", [(10, 1.5), (40, 2.5)])
def test_curvature_correction_removes_bias(R, blur):
    rng = np.random.default_rng(0)
    on, off = [], []
    for k in range(8):
        c = (60 + rng.uniform(-0.5, 0.5), 60 + rng.uniform(-0.5, 0.5))
        img = make_circle_image((120, 120), c, R, blur=blur, noise=2, seed=k, dtype=None)
        kw = dict(center=(c[0] + 1, c[1] - 1), r_min=R - 5, r_max=R + 5)
        on.append(vm.measure_circle(img, **kw).radius - R)
        off.append(vm.measure_circle(img, **kw, curvature_correction=False).radius - R)
    expected = -(blur**2) / (2 * R)
    assert np.mean(off) == pytest.approx(expected, rel=0.35)  # the bias is real ...
    assert abs(np.mean(on)) < 0.25 * abs(expected)  # ... and removed


def test_known_sigma_correction():
    img = make_circle_image((120, 120), (60.2, 59.9), 12, blur=1.5, noise=0, dtype=None)
    res = vm.measure_circle(img, (61, 59), 7, 17, curvature_correction=1.5)
    assert res.psf_sigma == 1.5
    fitted = res.radius - res.radius_correction
    assert res.radius_correction == pytest.approx(1.5**2 / (2 * fitted))


def test_estimated_psf_sigma():
    img = make_circle_image((200, 200), (100.2, 99.6), 50, blur=1.5, noise=1)
    res = vm.measure_circle(img, (101, 99), 43, 57)
    assert res.psf_sigma == pytest.approx(1.5, abs=0.25)


def test_clutter():
    c = (100.3, 99.7)
    img = make_circle_image((200, 200), c, 40, blur=1.2, noise=3, clutter=15, seed=4)
    res = vm.measure_circle(img, (101.5, 98.5), 34, 46)
    ec, er = err(res, c, 40)
    assert ec < 0.08 and abs(er) < 0.05
    assert res.n_inliers < res.n_valid  # blobs were rejected


def test_polarity():
    c = (100.0, 100.0)
    img = make_circle_image((200, 200), c, 40, blur=1.0, noise=1)  # dark disk
    good = vm.measure_circle(img, (101, 99), 34, 46, polarity="dark_to_light")
    bad = vm.measure_circle(img, (101, 99), 34, 46, polarity="light_to_dark")
    assert good.ok and err(good, c, 40)[0] < 0.03
    assert not bad.ok


def test_arc():
    c = (100.3, 99.7)
    img = make_circle_image((200, 200), c, 40, blur=1.2, noise=1, seed=2)
    res = vm.measure_circle(img, (101, 99), 34, 46, angle_range=(20, 200))
    ec, er = err(res, c, 40)
    assert res.ok and ec < 0.05 and abs(er) < 0.05
    ang = np.degrees(np.arctan2(res.edge_points.y - c[1], res.edge_points.x - c[0])) % 360
    assert np.all((ang > 19) & (ang < 201))


def test_partly_outside_image():
    c = (25.0, 100.0)
    img = make_circle_image((200, 200), c, 40, blur=1.2, noise=2)
    res = vm.measure_circle(img, (26, 101), 34, 46)
    assert res.n_valid < res.n_calipers  # rays leaving the image are dropped
    ec, er = err(res, c, 40)
    assert ec < 0.05 and abs(er) < 0.03


def test_rgb_and_no_edge():
    img = make_circle_image((120, 120), (60, 60), 20, blur=1.0)
    rgb = np.dstack([img] * 3)
    a, b = vm.measure_circle(rgb, (60, 60), 15, 25), vm.measure_circle(img, (60, 60), 15, 25)
    assert a.ok and (a.cx, a.cy, a.radius) == (b.cx, b.cy, b.radius)
    flat = np.full((120, 120), 100, np.uint8)
    res = vm.measure_circle(flat, (60, 60), 15, 25)
    assert not res.ok and np.isnan(res.radius)
    assert "ok=False" in repr(res)


def test_debug_and_dict():
    img = make_circle_image((120, 120), (60, 60), 20, blur=1.0)
    dbg = {}
    res = vm.measure_circle(img, (61, 59), 15, 25, n_rays=40, debug=dbg)
    assert dbg["kind"] == "circle" and dbg["profile"].shape == (40, 11)
    assert dbg["X"].shape == (40, 11) and len(dbg["pos"]) == 40
    d = res.to_dict()
    assert d["n_calipers"] == 40 and d["ok"]


def test_bad_args():
    img = np.zeros((50, 50))
    with pytest.raises(ValueError):
        vm.measure_circle(img, (25, 25), 10, 5)
    with pytest.raises(ValueError):
        vm.measure_circle(img, (25, 25), 5, 10, polarity="up")
