import numpy as np
import pytest

import visiometry as vm


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_pgm_roundtrip(tmp_path, dtype):
    img = (np.arange(35).reshape(5, 7) * 7).astype(dtype)
    f = tmp_path / "a.pgm"
    vm.write_pgm(f, img)
    out = vm.imread(f)
    assert out.dtype == dtype and np.array_equal(out, img)


@pytest.mark.parametrize("data", [b"P5\n4 4", b"P5\n# comment", b"P5\n4 4\n255\n\x00\x01"])
def test_truncated_pgm_raises(tmp_path, data):
    f = tmp_path / "t.pgm"
    f.write_bytes(data)
    with pytest.raises(ValueError):
        vm.read_pgm(f)


def test_sample_nan_outside():
    img = np.arange(16, dtype=float).reshape(4, 4)
    v = vm.sample(img, np.array([0.0, 1.5, -1.0, 3.0]), np.array([0.0, 0.0, 0.0, 3.5]))
    assert v[0] == pytest.approx(0, abs=1e-12) and v[1] == pytest.approx(1.5)
    assert np.isnan(v[2]) and np.isnan(v[3])


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.int16, np.float32])
def test_sample_dtypes_and_rgb_match_float(dtype):
    rng = np.random.default_rng(0)
    img = (rng.random((30, 40)) * 200 - (50 if dtype == np.int16 else 0)).astype(dtype)
    x, y = rng.uniform(-2, 42, 300), rng.uniform(-2, 32, 300)
    ref = vm.sample(img.astype(np.float64), x, y)
    for im in (img, np.dstack([img] * 3)):
        v = vm.sample(im, x, y)
        assert np.array_equal(np.isnan(v), np.isnan(ref))
        assert np.nanmax(np.abs(v - ref)) < 1e-3


def test_synthetic_edge_matches_continuous_model():
    # blurred step integrated over each pixel, computed analytically
    from scipy import special

    from visiometry.synthetic import make_line_image

    sig, x = 1.2, 100.37

    def G(t):
        z = t / (sig * np.sqrt(2))
        return 0.5 * (t + t * special.erf(z) + sig * np.sqrt(2 / np.pi) * np.exp(-z * z))

    img = make_line_image((20, 200), (x, 10), 90.0, blur=sig, noise=0, dtype=None)
    xs = np.arange(200.0)
    ref = 50 + 150 * (G(x - xs + 0.5) - G(x - xs - 0.5))
    assert np.abs(img[10, 20:180] - ref[20:180]).max() < 0.3  # gray levels, of 150


def test_bspline_sample_matches_scipy():
    from scipy import ndimage

    rng = np.random.default_rng(0)
    img = ndimage.gaussian_filter(rng.random((70, 90)) * 255, 1.5).astype(np.uint8)
    x, y = rng.uniform(0, 89, 5000), rng.uniform(0, 69, 5000)
    ref = ndimage.map_coordinates(img.astype(float), [y, x], order=3, mode="mirror")
    assert np.abs(vm.sample(img, x, y) - ref).max() < 1e-3
