import math

import numpy as np
import pytest

import visiometry as vm
from visiometry.synthetic import make_rectangle_image


def angle_err(a, b):
    return ((a - b + 90) % 180) - 90


def side_points(rect, n=30, noise=0.0, seed=0):
    corners = vm.rectangle_corners(rect)
    rng = np.random.default_rng(seed)
    t = np.linspace(0.15, 0.85, n)[:, None]
    return [corners[i] + t * (corners[(i + 1) % 4] - corners[i]) + rng.normal(0, noise, (n, 2))
            for i in range(4)]  # fmt: skip


def test_fit_rectangle_exact():
    r = (100.2, 60.3, 80.0, 40.0, 12.0)
    assert np.allclose(vm.fit_rectangle(side_points(r)), r, atol=1e-9)
    pts = side_points(r)
    side = np.repeat(np.arange(4), 30)
    assert np.allclose(vm.rectangle_residuals(np.vstack(pts), side, r), 0, atol=1e-9)
    # outward is positive on every side
    out = [p + 0.3 * n for p, n in zip(pts, _outward(r), strict=True)]
    assert np.allclose(vm.rectangle_residuals(np.vstack(out), side, r), 0.3)


def _outward(rect):
    t = math.radians(rect[4])
    u = np.array([math.cos(t), math.sin(t)])
    v = np.array([-u[1], u[0]])
    return [-v, u, v, -u]


def test_fit_rectangle_errors():
    with pytest.raises(ValueError):
        vm.fit_rectangle([np.zeros((3, 2))] * 3)
    with pytest.raises(vm.FitError):
        vm.fit_rectangle([np.zeros((1, 2))] * 4)


def test_corners_order():
    c = vm.rectangle_corners((0.0, 0.0, 4.0, 2.0, 0.0))
    assert np.allclose(c, [[-2, -1], [2, -1], [2, 1], [-2, 1]])


@pytest.mark.parametrize("angle", [0.0, 15.0, -32.0, 90.0])
def test_measure_rectangle_accuracy(angle):
    rng = np.random.default_rng(3)
    errs = []
    for k in range(6):
        c = (110 + rng.uniform(-0.5, 0.5), 110 + rng.uniform(-0.5, 0.5))
        img = make_rectangle_image((220, 220), c, (110, 60), angle, blur=1.2, noise=3, seed=k)
        r = vm.measure_rectangle(img, (c[0] + 1.5, c[1] - 1), (106, 63), angle + 2)
        assert r.ok
        errs.append((math.hypot(r.cx - c[0], r.cy - c[1]), r.width - 110, r.height - 60,
                     angle_err(r.angle, angle)))  # fmt: skip
    e = np.array(errs)
    assert e[:, 0].max() < 0.03
    assert np.abs(e[:, 1]).max() < 0.03 and np.abs(e[:, 2]).max() < 0.03
    assert np.abs(e[:, 3]).max() < 0.03


def test_rectangle_noise_free_axis_aligned_is_exact():
    # edges parallel to the pixel grid at fractional positions: no phase bias
    img = make_rectangle_image((220, 220), (100.3, 99.6), (110, 60), 0, blur=1.2, noise=0,
                               dtype=None)  # fmt: skip
    r = vm.measure_rectangle(img, (101, 99), (107, 63), 1)
    assert r.cx == pytest.approx(100.3, abs=0.005) and r.cy == pytest.approx(99.6, abs=0.005)
    assert r.width == pytest.approx(110, abs=0.005) and r.height == pytest.approx(60, abs=0.005)


def test_rectangle_clutter_and_result():
    c = (110.3, 109.7)
    img = make_rectangle_image((220, 220), c, (110, 60), 15, blur=1.2, noise=3, clutter=12, seed=7)
    dbg = {}
    r = vm.measure_rectangle(img, (111, 109), (107, 63), 13, debug=dbg)
    assert math.hypot(r.cx - c[0], r.cy - c[1]) < 0.06
    assert abs(r.width - 110) < 0.06 and abs(r.height - 60) < 0.06
    assert r.n_inliers < r.n_valid
    assert set(np.unique(r.side)) == {0, 1, 2, 3} and len(r.side) == r.n_calipers
    assert dbg["kind"] == "rectangle" and dbg["u"].shape == (r.n_calipers, 2)
    assert r.corners.shape == (4, 2) and len(r.to_dict()["corners"]) == 4


def test_rectangle_missing_side():
    img = np.full((200, 200), 200, np.uint8)
    img[60:140, 40 : 300 - 100] = 50  # right side outside the search region
    r = vm.measure_rectangle(img, (90, 100), (100, 80), 0, search=6)
    assert not r.ok and "right" in r.message
