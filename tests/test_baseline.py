import numpy as np
from scipy import ndimage
from gunmatch.synthetic import _texture, _mask
from gunmatch.baseline import baseline_score

def test_recovers_known_rotation():
    rng = np.random.default_rng(1)
    a = _texture(rng); m = _mask()
    b = ndimage.rotate(a, 40, reshape=False, order=1)
    a = a * m; b = b * m
    score, angle = baseline_score(a, b)
    assert abs(angle - (-40)) <= 1.5      # rotating b by -40 undoes the +40
    assert score > 0.5

def test_different_texture_scores_low():
    rng = np.random.default_rng(2)
    m = _mask()
    a, b = _texture(rng) * m, _texture(rng) * m
    score, _ = baseline_score(a, b)
    assert score < 0.3

def test_masked_score_recovers_rotation_with_partial_coverage():
    rng = np.random.default_rng(3)
    n = 256
    tex = ndimage.gaussian_filter(rng.normal(size=(n, n)), 3)
    yy, xx = np.indices((n, n))
    r = np.hypot(xx - n / 2, yy - n / 2)
    ma = (r > 40) & (r < 115) & (xx < 0.8 * n)        # ring with a chunk missing
    a = tex * ma
    b = ndimage.rotate(a, 30, reshape=False, order=1)
    mb = ndimage.rotate(ma.astype(float), 30, reshape=False, order=1) > 0.9
    from gunmatch.baseline import masked_score
    score, angle = masked_score(a, ma, b * mb, mb)
    assert score > 0.9 and abs(angle + 30) <= 1.5