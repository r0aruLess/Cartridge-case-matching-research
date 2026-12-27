from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gunmatch.x3p import read_x3p


def _detilt(z, ok):
    yy, xx = np.indices(z.shape)
    A = np.c_[xx[ok], yy[ok], np.ones(ok.sum())]
    c = np.linalg.lstsq(A, z[ok], rcond=None)[0]
    return z - (c[0] * xx + c[1] * yy + c[2])


def contact_sheet(manifest="data/weller/manifest.csv", n=12, seed=0, step=4,
                  out="outputs/contact_sheet.png"):
    df = pd.read_csv(manifest)
    pick = df.sample(min(n, len(df)), random_state=seed).sort_values(["gun_id", "shot"])
    cols = 4
    rows = int(np.ceil(len(pick) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, (_, r) in zip(axes, pick.iterrows()):
        z, px, m = read_x3p(r.path)
        z = z[::step, ::step]
        m = np.ones_like(z, bool) if m is None else m[::step, ::step]
        ok = np.isfinite(z) & m
        if ok.sum() > 10:
            z = _detilt(z, ok)
            lo, hi = np.nanpercentile(z[ok], [2, 98])
            ax.imshow(z, cmap="gray", vmin=lo, vmax=hi)
        if m.any() and not m.all():
            ax.contour(m.astype(float), levels=[0.5], colors="red", linewidths=0.8)
        ax.set_title(f"{r['name']}  mask {m.mean():.0%}", fontsize=9)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print("wrote", out)

def clean_sheet(manifest="data/weller/clean_manifest.csv", guns=(1, 5, 9), shots=4,
                out="outputs/clean_sheet.png"):
    """One row per gun: do scans from the same gun look alike after cleaning?"""
    df = pd.read_csv(manifest)
    fig, axes = plt.subplots(len(guns), shots, figsize=(3.2 * shots, 3.2 * len(guns)))
    axes = np.atleast_2d(axes)
    for ax in axes.ravel():
        ax.axis("off")
    for i, g in enumerate(guns):
        rows = df[df.gun_id == g].sort_values("shot").head(shots)
        for j, (_, r) in enumerate(rows.iterrows()):
            axes[i, j].imshow(np.load(r.path), cmap="gray", vmin=-2.5, vmax=2.5)
            axes[i, j].set_title(r["name"], fontsize=9)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print("wrote", out)