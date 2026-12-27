import numpy as np, pandas as pd
from pathlib import Path
from scipy import ndimage

SIZE = 256

def _texture(rng):
    t = rng.normal(size=(SIZE, SIZE))
    t = ndimage.gaussian_filter(t, 2) - ndimage.gaussian_filter(t, 12)
    return t / t.std()

def _mask():
    yy, xx = np.indices((SIZE, SIZE))
    r = np.hypot(xx - SIZE / 2, yy - SIZE / 2)
    return (r < 120) & (r > 25)          # annulus: pin dent inside, rim outside

def make_dataset(n_guns=20, n_scans=4, noise=0.5, max_angle=20, seed=0,
                 out="data/synthetic"):
    rng = np.random.default_rng(seed)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    mask = _mask()
    rows, base = [], None
    for g in range(n_guns):
        # guns 2k and 2k+1 share half their texture: "consecutively manufactured"
        if g % 2 == 0:
            base = _texture(rng); tex = base
        else:
            tex = 0.5 * base + 0.5 * _texture(rng)
        for s in range(n_scans):
            ang = rng.uniform(-max_angle, max_angle)
            x = ndimage.rotate(tex, ang, reshape=False, order=1)
            x = x + noise * ndimage.gaussian_filter(rng.normal(size=x.shape), 1.5) * 2
            x[~mask] = 0
            x = (x - x[mask].mean()) / x[mask].std()
            x[~mask] = 0
            p = out / f"gun{g:02d}_scan{s}.npy"
            np.save(p, x.astype(np.float32))
            rows.append(dict(path=str(p), gun_id=g, consec_group=g // 2,
                             true_angle=ang))
    pd.DataFrame(rows).to_csv(out / "manifest.csv", index=False)
    print(f"wrote {len(rows)} scans to {out}")