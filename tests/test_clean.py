import numpy as np
from scipy import ndimage

from gunmatch.clean import prepare


def _scan(shift=(0, 0), plane=0.0, n=1300):
    rng = np.random.default_rng(0)
    tex = ndimage.gaussian_filter(rng.normal(size=(n, n)), 8)
    tex = tex / tex.std() * 0.5
    yy, xx = np.indices((n, n))
    r = np.hypot(xx - n / 2, yy - n / 2)
    mask = (r > 150) & (r < 560)                       # ring with a central hole
    z = np.where(mask, tex + plane * (xx - n / 2) / n, np.nan)
    return np.roll(z, shift, axis=(0, 1)), np.roll(mask, shift, axis=(0, 1))


def _ncc(a, b):
    return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b)))


def test_shape_normalisation_and_hole():
    z, m = _scan()
    f, ok = prepare(z, 3.125, m)
    assert f.shape == ok.shape == (256, 256)
    assert abs(f[ok].mean()) < 1e-3 and abs(f[ok].std() - 1) < 1e-3
    assert (f[~ok] == 0).all()
    assert not ok[128, 128]                            # the central hole is excluded
    assert 0.3 < ok.mean() < 0.7


def test_centring_makes_output_shift_invariant():
    z0, m0 = _scan()
    f0, _ = prepare(z0, 3.125, m0)
    z, m = _scan(shift=(40, -20))
    f1, _ = prepare(z, 3.125, m)
    assert _ncc(f0, f1) > 0.95


def test_tilt_is_removed():
    z0, m0 = _scan()
    f0, _ = prepare(z0, 3.125, m0)
    z, m = _scan(plane=40.0)
    f1, _ = prepare(z, 3.125, m)
    assert _ncc(f0, f1) > 0.97