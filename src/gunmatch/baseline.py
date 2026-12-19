import itertools
from pathlib import Path

from concurrent.futures import ProcessPoolExecutor
from scipy import fft as sfft

import numpy as np
import pandas as pd
from scipy import ndimage
from sklearn.metrics import roc_auc_score
from tqdm import tqdm


def ncc_max(a, b, max_shift=12):
    Fa, Fb = np.fft.rfft2(a), np.fft.rfft2(b)
    c = np.fft.irfft2(Fa * np.conj(Fb), s=a.shape)
    c /= (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)
    c = np.fft.fftshift(c)
    n = a.shape[0] // 2
    return c[n - max_shift:n + max_shift + 1, n - max_shift:n + max_shift + 1].max()


def baseline_score(a, b, step=3.0, fine=0.5, max_shift=20):
    rot = lambda x, t: ndimage.rotate(x, t, reshape=False, order=1)
    coarse = [(ncc_max(a, rot(b, t), max_shift), t) for t in np.arange(-180, 180, step)]
    s0, t0 = max(coarse)
    fine_ = [(ncc_max(a, rot(b, t), max_shift), t)
             for t in np.arange(t0 - step, t0 + step + fine, fine)]
    return max(fine_)  # (score, angle applied to b)


def run(manifest="data/synthetic/manifest.csv", out="outputs/baseline_pairs.csv"):
    df = pd.read_csv(manifest)
    imgs = [np.load(p) for p in df.path]
    pairs = list(itertools.combinations(range(len(df)), 2))
    rows = []
    for i, j in tqdm(pairs, desc="pairs"):
        score, ang = baseline_score(imgs[i], imgs[j])
        rows.append(dict(
            i=i, j=j,
            same=int(df.gun_id[i] == df.gun_id[j]),
            consec=int(df.consec_group[i] == df.consec_group[j]),
            score=score, angle=ang,
        ))
    res = pd.DataFrame(rows)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out, index=False)

    print("overall AUC:", roc_auc_score(res.same, res.score))
    # hard subset: same-gun pairs vs different-gun pairs inside a consecutive group
    hard = res[(res.same == 1) | ((res.same == 0) & (res.consec == 1))]
    print("hard (consecutive) AUC:", roc_auc_score(hard.same, hard.score))

def _prep_a(a, ma, S):
    m = a.shape[0] + 2 * S                    # zero padding so shifts never wrap
    r = lambda x: sfft.rfft2(x, s=(m, m))
    return dict(m=m, S=S, Fa=r(a), Fa2=r(a * a), Fma=r(ma.astype(float)))


def masked_ncc(A, b, mb, min_overlap):
    """Best normalised cross-correlation over shifts, using only pixels valid in both."""
    m, S = A["m"], A["S"]
    r = lambda x: sfft.rfft2(x, s=(m, m))
    Fb, Fb2, Fmb = r(b), r(b * b), r(mb.astype(float))

    def cc(F1, F2):                            # c[s] = sum_x f1(x+s) f2(x), shifts -S..S
        c = sfft.irfft2(F1 * np.conj(F2), s=(m, m))
        return np.roll(c, (S, S), axis=(0, 1))[:2 * S + 1, :2 * S + 1]

    N = cc(A["Fma"], Fmb)
    Sab, Sa, Sb = cc(A["Fa"], Fb), cc(A["Fa"], Fmb), cc(A["Fma"], Fb)
    Saa, Sbb = cc(A["Fa2"], Fmb), cc(A["Fma"], Fb2)
    ok = N >= min_overlap
    Ns = np.where(ok, N, 1.0)
    num = Sab - Sa * Sb / Ns
    den = np.sqrt(np.maximum(Saa - Sa ** 2 / Ns, 0) * np.maximum(Sbb - Sb ** 2 / Ns, 0))
    ok &= den > 1e-9
    return float((num[ok] / den[ok]).max()) if ok.any() else -1.0


def masked_score(a, ma, b, mb, S=16, coarse_step=4.0, fine_step=1.0, min_frac=0.4):
    """Rotation search with masked NCC. Returns (score, angle applied to b)."""
    A = _prep_a(a * ma, ma, S)
    min_ov = min_frac * min(ma.sum(), mb.sum())

    def at(t):
        bt = ndimage.rotate(b * mb, t, reshape=False, order=1)
        mt = ndimage.rotate(mb.astype(float), t, reshape=False, order=1) > 0.9
        return masked_ncc(A, bt * mt, mt, min_ov)

    s0, t0 = max((at(t), t) for t in np.arange(-180, 180, coarse_step))
    return max((at(t), t) for t in np.arange(t0 - coarse_step, t0 + coarse_step + fine_step, fine_step))


def _job(args):
    i, j, pa, pma, pb, pmb, mask_control, min_frac = args
    a, ma, b, mb = np.load(pa), np.load(pma), np.load(pb), np.load(pmb)
    s, ang = masked_score(a, ma, b, mb, min_frac=min_frac)
    out = dict(i=i, j=j, score=s, angle=ang)
    if mask_control:                           # shortcut check: do the outlines alone match?
        out["mask_score"], _ = baseline_score(ma - ma.mean(), mb - mb.mean(), step=6.0, fine=1.0)
    return out


def run_real(manifest="data/weller/clean_manifest.csv", out="outputs/baseline_real.csv",
             n_diff=800, limit=0, workers=4, seed=0, mask_control=False, min_frac=0.4):
    df = pd.read_csv(manifest)
    rng = np.random.default_rng(seed)
    same, diff = [], []
    for i, j in itertools.combinations(range(len(df)), 2):
        (same if df.gun_id[i] == df.gun_id[j] else diff).append((i, j))
    diff = [diff[k] for k in rng.choice(len(diff), min(n_diff, len(diff)), replace=False)]
    pairs = same + diff
    if limit:
        pairs = [pairs[k] for k in rng.permutation(len(pairs))[:limit]]
    jobs = [(i, j, df.path[i], df.mask_path[i], df.path[j], df.mask_path[j], mask_control, min_frac)
            for i, j in pairs]
    with ProcessPoolExecutor(workers) as ex:
        res = pd.DataFrame(list(tqdm(ex.map(_job, jobs, chunksize=2), total=len(jobs), ncols=70)))
    res["same"] = [int(df.gun_id[i] == df.gun_id[j]) for i, j in zip(res.i, res.j)]
    res["hard"] = [int(df.consec_group[i] == 0 and df.consec_group[j] == 0)
                   for i, j in zip(res.i, res.j)]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out, index=False)

    cols = ["score"] + (["mask_score"] if mask_control else [])
    hard = res[res.hard == 1]
    print(f"\nmin_frac {min_frac}: {len(res)} pairs ({res.same.sum()} same-gun) -> {out}")
    for c in cols:
        print(f"{c}: AUC all {roc_auc_score(res.same, res[c]):.3f}   "
              f"AUC guns 1-10 only {roc_auc_score(hard.same, hard[c]):.3f}")
    print("same-gun angle: median %.1f  IQR %.1f to %.1f" % (
        res[res.same == 1].angle.median(),
        *res[res.same == 1].angle.quantile([0.25, 0.75])))