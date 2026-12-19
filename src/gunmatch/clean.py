from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage
from skimage.morphology import convex_hull_image
from tqdm import tqdm

from gunmatch.x3p import read_x3p

SIGMA_PER_CUTOFF = 0.1874   # Gaussian sigma = 0.1874 * cutoff wavelength (50 % transmission)


def masked_gauss(f, w, sigma):
    """Gaussian smoothing that ignores pixels where w is False (normalised convolution)."""
    num = ndimage.gaussian_filter(np.where(w, f, 0.0), sigma)
    den = ndimage.gaussian_filter(w.astype(float), sigma)
    return num / np.maximum(den, 1e-6)


def clean_region(ok, px_um, erode_um=60.0, open_um=30.0):
    """Drop specks, keep the largest connected region, shrink it away from the rim."""
    ok = ndimage.binary_opening(ok, iterations=max(1, round(open_um / px_um)))
    lab, n = ndimage.label(ok)
    if n == 0:
        return ok
    sizes = ndimage.sum(ok, lab, range(1, n + 1))
    ok = lab == (1 + int(np.argmax(sizes)))
    return ndimage.binary_erosion(ok, iterations=max(1, round(erode_um / px_um)))


def _crop(a, y0, x0, n):
    """n x n window with top-left (y0, x0); zero padded outside the array."""
    out = np.zeros((n, n), dtype=a.dtype)
    ys, xs = max(y0, 0), max(x0, 0)
    ye, xe = min(y0 + n, a.shape[0]), min(x0 + n, a.shape[1])
    if ye > ys and xe > xs:
        out[ys - y0:ye - y0, xs - x0:xe - x0] = a[ys:ye, xs:xe]
    return out


def prepare(z, px_um, mask=None, lo_um=25.0, hi_um=250.0, target_um=15.625,
            size=256, erode_um=60.0, clip_sigma=6.0):
    """Raw height map (um) + annotation mask -> (size, size) float32 band-passed image
    and its validity mask. Heights are zero-mean, unit-std inside the mask, 0 outside."""
    ok = np.isfinite(z)
    if mask is not None:
        ok &= mask
    ok = clean_region(ok, px_um, erode_um)
    if ok.sum() < 1000:
        raise ValueError("too few valid pixels after cleaning")

    # ring centre: centroid of the convex hull (hull on a 4x subsample for speed)
    hull = convex_hull_image(ok[::4, ::4])
    cy, cx = (np.array(ndimage.center_of_mass(hull)) * 4 + 1.5)

    # remove tilt: plane fitted on valid breech-face pixels only
    yy, xx = np.indices(z.shape)
    sel = np.flatnonzero(ok.ravel())[::8]
    A = np.c_[xx.ravel()[sel], yy.ravel()[sel], np.ones(sel.size)]
    c = np.linalg.lstsq(A, z.ravel()[sel], rcond=None)[0]
    r = np.where(ok, z - (c[0] * xx + c[1] * yy + c[2]), 0.0)

    # reject spikes
    med = np.median(r[ok])
    mad = 1.4826 * np.median(np.abs(r[ok] - med)) + 1e-9
    ok &= np.abs(r - med) < clip_sigma * mad
    r = np.where(ok, r, 0.0)

    # band-pass at native resolution, wavelengths converted to Gaussian sigma in pixels
    f = (masked_gauss(r, ok, SIGMA_PER_CUTOFF * lo_um / px_um)
         - masked_gauss(r, ok, SIGMA_PER_CUTOFF * hi_um / px_um))
    f = np.where(ok, f, 0.0)

    # fixed physical window centred on the ring, then masked block average down
    down = max(1, round(target_um / px_um))
    n = size * down
    y0, x0 = int(round(cy)) - n // 2, int(round(cx)) - n // 2
    fc, okc = _crop(f, y0, x0, n), _crop(ok, y0, x0, n)
    blk = lambda a: a.reshape(size, down, size, down).mean(axis=(1, 3))
    num, den = blk(fc * okc), blk(okc.astype(float))
    okd = den > 0.5
    out = np.where(okd, num / np.maximum(den, 1e-9), 0.0)
    out = (out - out[okd].mean()) / (out[okd].std() + 1e-9)
    out[~okd] = 0.0
    return out.astype(np.float32), okd


def run(manifest="data/weller/manifest.csv", out_dir="data/weller/clean",
        out_manifest="data/weller/clean_manifest.csv", **kw):
    df = pd.read_csv(manifest)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows, failed = [], []
    for r in tqdm(list(df.itertuples(index=False)), desc="clean", ncols=70):
        try:
            z, px, mask = read_x3p(r.path)
            f, ok = prepare(z, px, mask, **kw)
        except Exception as e:
            failed.append((r.name, str(e)))
            continue
        p, pm = out / f"{r.name}.npy", out / f"{r.name}_mask.npy"
        np.save(p, f)
        np.save(pm, ok)
        rows.append(dict(path=str(p), mask_path=str(pm), name=r.name, gun_id=r.gun_id,
                         shot=r.shot, consec_group=r.consec_group, valid_frac=float(ok.mean())))
    res = pd.DataFrame(rows)
    res.to_csv(out_manifest, index=False)
    print(f"\ncleaned {len(res)}/{len(df)} scans -> {out_manifest}")
    print("valid fraction: min %.2f  median %.2f  max %.2f"
          % (res.valid_frac.min(), res.valid_frac.median(), res.valid_frac.max()))
    for name, err in failed:
        print("FAILED", name, err)