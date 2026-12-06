import numpy as np
import pytest

import visiometry as vm


def circle_points(cx, cy, r, n=100, a0=0.0, a1=2 * np.pi, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.linspace(a0, a1, n, endpoint=False)
    rr = r + rng.normal(0, noise, n)
    return np.c_[cx + rr * np.cos(t), cy + rr * np.sin(t)]


def test_fit_circle_exact():
    p = circle_points(12.5, -3.25, 7.0)
    assert np.allclose(vm.fit_circle(p), (12.5, -3.25, 7.0), atol=1e-9)


def test_fit_circle_far_from_origin():
    p = circle_points(1e4, 2e4, 30.0)
    assert np.allclose(vm.fit_circle(p), (1e4, 2e4, 30.0), atol=1e-6)


def test_fit_circle_degenerate():
    with pytest.raises(vm.FitError):
        vm.fit_circle([[0, 0], [1, 1]])
    with pytest.raises(vm.FitError):
        vm.fit_circle([[0, 0], [1, 1], [2, 2], [3, 3]])


def test_fit_line_exact_and_residual_sign():
    t = np.linspace(-5, 5, 20)
    u = np.array([np.cos(0.3), np.sin(0.3)])
    p = np.array([2.0, 3.0]) + t[:, None] * u
    q, v = vm.fit_line(p)
    assert abs(abs(v @ u) - 1) < 1e-12
    assert np.allclose(vm.line_residuals(p, (q, v)), 0, atol=1e-9)
    # right-hand side of the walking direction on screen (y down) is +normal
    right = q + np.array([-v[1], v[0]])
    assert vm.line_residuals(right[None], (q, v))[0] == pytest.approx(1.0)


def test_ransac_circle_rejects_outliers():
    p = circle_points(50, 40, 20, n=200, noise=0.02)
    rng = np.random.default_rng(1)
    bad = rng.choice(200, 60, replace=False)
    p[bad] += rng.uniform(-6, 6, (60, 2))
    (cx, cy, r), inl = vm.ransac_circle(p, threshold=1.0)
    assert abs(cx - 50) < 0.02 and abs(cy - 40) < 0.02 and abs(r - 20) < 0.02
    assert not inl[bad[np.abs(vm.circle_residuals(p[bad], (50, 40, 20))) > 0.5]].any()


def test_ransac_line_rejects_outliers():
    t = np.linspace(0, 100, 150)
    p = np.c_[t, 0.1 * t + 5] + np.random.default_rng(2).normal(0, 0.02, (150, 2))
    p[::5, 1] += 4.0
    (q, v), inl = vm.ransac_line(p, threshold=1.0)
    assert abs(v[1] / v[0] - 0.1) < 1e-3
    assert not inl[::5].any()


def test_ransac_deterministic():
    p = circle_points(0, 0, 10, noise=0.1)
    assert vm.ransac_circle(p, seed=3)[0] == vm.ransac_circle(p, seed=3)[0]


def test_ransac_too_few_points():
    with pytest.raises(vm.FitError):
        vm.ransac_circle([[0, 0], [1, 0]])
