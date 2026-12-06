import math

import numpy as np
import pytest

import visiometry as vm
from visiometry.synthetic import make_line_image


def nominal(p, angle, off=0.0, half=70.0):
    u = np.array([math.cos(math.radians(angle)), math.sin(math.radians(angle))])
    n = np.array([-u[1], u[0]])
    m = np.asarray(p) + off * n
    return m - half * u, m + half * u


@pytest.mark.parametrize("angle", [0.0, 12.5, -37.0, 90.0, 135.0])
def test_line_accuracy(angle):
    p = (100.3, 99.6)
    img = make_line_image((200, 200), p, angle, blur=1.2, noise=3, seed=1)
    s, e = nominal(p, angle + 1.5, off=1.5)
    res = vm.measure_line(img, s, e, search=8, polarity="dark_to_light")
    assert res.ok
    assert abs(((res.angle - angle + 90) % 180) - 90) < 0.05
    assert abs(res.distance(*p)) < 0.03
    # oriented like start -> end, start/end lie on the fitted line
    assert np.dot(res.direction, e - s) > 0
    assert abs(res.distance(*res.start)) < 1e-9 and abs(res.distance(*res.end)) < 1e-9


def test_line_polarity_and_normal():
    p = (100.0, 100.0)
    img = make_line_image((200, 200), p, 0.0, blur=1.0, noise=1)  # dark above, light below
    s, e = nominal(p, 0.0)
    assert vm.measure_line(img, s, e, search=8, polarity="dark_to_light").ok
    assert not vm.measure_line(img, s, e, search=8, polarity="light_to_dark").ok
    # walking the other way flips the normal, so the polarity flips too
    assert vm.measure_line(img, e, s, search=8, polarity="light_to_dark").ok
    r = vm.measure_line(img, s, e, search=8)
    assert np.allclose(r.normal, [0, 1], atol=1e-3)


def test_line_clutter():
    p = (100.3, 99.6)
    img = make_line_image((200, 200), p, 20.0, blur=1.2, noise=3, clutter=20, seed=5)
    s, e = nominal(p, 20.0)
    res = vm.measure_line(img, s, e, search=8)
    assert abs(res.angle - 20.0) < 0.1 and abs(res.distance(*p)) < 0.06


def test_line_debug_shapes():
    img = make_line_image((100, 100), (50, 50), 5.0, blur=1.0)
    dbg = {}
    vm.measure_line(img, (10, 47), (90, 53), search=6, n_calipers=20, debug=dbg)
    assert dbg["kind"] == "line" and dbg["profile"].shape == (20, 13)


def test_line_bad_args():
    with pytest.raises(ValueError):
        vm.measure_line(np.zeros((10, 10)), (1, 1), (1, 1))


@pytest.mark.parametrize("blur", [0.8, 1.2, 2.0])
def test_no_subpixel_phase_bias_on_grid_aligned_edges(blur):
    # an edge parallel to the pixel columns, at fractional positions, sampled at
    # fractional positions: bilinear + parabola is off by up to ~0.05 px here
    worst = 0.0
    for pe in np.linspace(0, 0.9, 5):
        x = 100 + pe
        img = make_line_image((40, 200), (x, 20), 90.0, blur=blur, noise=0, dtype=None)
        for ps in np.linspace(0, 0.9, 5):
            r = vm.measure_line(img, (100 + ps, 32), (100 + ps, 8), search=8)
            worst = max(worst, abs(r.point[0] - x))
    assert worst < 0.01


def test_bilinear_parabola_options_still_work():
    img = make_line_image((200, 200), (100.3, 99.6), 12.0, blur=1.2, noise=1)
    s, e = nominal((100.3, 99.6), 13.0, off=1.0)
    r = vm.measure_line(img, s, e, search=8, interp="bilinear", subpixel="parabola")
    assert r.ok and abs(r.distance(100.3, 99.6)) < 0.05
    with pytest.raises(ValueError):
        vm.measure_line(img, s, e, interp="nearest")
