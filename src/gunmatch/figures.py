import argparse
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy import fft as sfft
from scipy import ndimage
from tqdm import tqdm

from gunmatch.baseline import _prep_a, masked_score
from gunmatch.viz import _detilt
from gunmatch.x3p import read_x3p


def _rot(b, mb, t):
    bt = ndimage.rotate(b * mb, t, reshape=False, order=1)
    mt = ndimage.rotate(mb.astype(float), t, reshape=False, order=1) > 0.9
    return bt * mt, mt


def _shift(bt, mt, sh):
    ms = ndimage.shift(mt.astype(float), sh, order=0) > 0.5
    return ndimage.shift(bt, sh, order=1) * ms, ms


def _direct_ncc(a, ma, b, mb):
    ov = ma & mb
    if ov.sum() < 50:
        return -1.0
    x, y = a[ov] - a[ov].mean(), b[ov] - b[ov].mean()
    return float((x * y).sum() / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-9))


def _ncc_surface(a, ma, b, mb, S, min_overlap):
    """Masked NCC for every shift in [-S, S]^2 (same maths as baseline.masked_ncc)."""
    A = _prep_a(a, ma, S)
    m = A["m"]
    r = lambda x: sfft.rfft2(x, s=(m, m))
    Fb, Fb2, Fmb = r(b), r(b * b), r(mb.astype(float))

    def cc(F1, F2):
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
    return np.where(ok, num / np.maximum(den, 1e-12), -1.0)


def _overlay(a, b):
    """Red = scan A, cyan = scan B. Grey where they agree."""
    to = lambda x: np.clip((x + 2.5) / 5, 0, 1)
    return np.stack([to(a), to(b), to(b)], -1)


def align(a, ma, b, mb, S=16, min_frac=0.25):
    """Baseline alignment: best rotation (from masked_score) plus the best shift."""
    score, ang = masked_score(a, ma, b, mb, S=S, min_frac=min_frac)
    am = a * ma
    bt, mt = _rot(b, mb, ang)
    surf = _ncc_surface(am, ma, bt, mt, S, min_frac * min(ma.sum(), mb.sum()))
    ky, kx = np.unravel_index(np.argmax(surf), surf.shape)
    best = None
    for sg in (1, -1):                      # guard against a sign slip in the shift
        bs, ms = _shift(bt, mt, (sg * (ky - S), sg * (kx - S)))
        n = _direct_ncc(am, ma, bs, ms)
        if best is None or n > best[0]:
            best = (n, bs, ms)
    return score, ang, best


def match_fig(A, B, out, title):
    (a, ma), (b, mb) = A, B
    score, ang, (n, bs, ms) = align(a, ma, b, mb)
    print(f"{title}: baseline score {score:.3f}, angle {ang:.1f}, aligned NCC {n:.3f}")
    fig, ax = plt.subplots(1, 3, figsize=(12, 4.3))
    ax[0].imshow(a * ma, cmap="gray", vmin=-2.5, vmax=2.5)
    ax[0].set_title("scan A")
    ax[1].imshow(b * mb, cmap="gray", vmin=-2.5, vmax=2.5)
    ax[1].set_title("scan B (as scanned)")
    ax[2].imshow(_overlay(a * ma, bs))
    ax[2].set_title(f"B aligned onto A: score {score:.2f}, rotation {ang:+.0f}°")
    for x in ax:
        x.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def sweep_gif(A, B, out, title, S=16, min_frac=0.25, step=4.0):
    (a, ma), (b, mb) = A, B
    am = a * ma
    min_ov = min_frac * min(ma.sum(), mb.sum())
    angles = np.arange(-180, 180, step)
    scores, shifts = [], []
    for t in tqdm(angles, desc="sweep", ncols=70):
        bt, mt = _rot(b, mb, t)
        surf = _ncc_surface(am, ma, bt, mt, S, min_ov)
        ky, kx = np.unravel_index(np.argmax(surf), surf.shape)
        scores.append(float(surf.max()))
        shifts.append((ky - S, kx - S))
    k = int(np.argmax(scores))
    bt, mt = _rot(b, mb, angles[k])
    sg = max((1, -1), key=lambda s: _direct_ncc(
        am, ma, *_shift(bt, mt, (s * shifts[k][0], s * shifts[k][1]))))
    sp = np.maximum(scores, -0.2)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4.2), dpi=70)
    im = ax1.imshow(np.zeros(a.shape + (3,)))
    ax1.axis("off")
    (line,) = ax2.plot([], [], color="tab:blue")
    (dot,) = ax2.plot([], [], "o", color="tab:red")
    ax2.set(xlim=(-180, 180), ylim=(-0.25, 0.9),
            xlabel="rotation of scan B (degrees)", ylabel="best correlation over shifts")
    ax2.set_title(title, fontsize=10)

    def snap(i, caption):
        bs, _ = _shift(*_rot(b, mb, angles[i]), (sg * shifts[i][0], sg * shifts[i][1]))
        im.set_data(_overlay(am, bs))
        ax1.set_title(caption, fontsize=10)
        fig.canvas.draw()
        rgb = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        return Image.fromarray(rgb).convert("P", palette=Image.ADAPTIVE)

    frames, durs = [], []
    for i, t in enumerate(angles):
        line.set_data(angles[:i + 1], sp[:i + 1])
        dot.set_data([t], [sp[i]])
        frames.append(snap(i, f"A (red) vs B (cyan), B rotated {t:+.0f}°"))
        durs.append(60)
    line.set_data(angles, sp)
    dot.set_data([angles[k]], [sp[k]])
    frames.append(snap(k, f"best alignment: rotation {angles[k]:+.0f}°, score {scores[k]:.2f}"))
    durs.append(3000)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=durs, loop=0, optimize=True)
    plt.close(fig)
    print(f"{title}: peak {max(scores):.3f} at {angles[k]:+.0f}° -> {out}")


def pipeline_fig(cm, raw, name, out):
    r = cm.set_index("name").loc[name]
    z, px, mask = read_x3p(raw.set_index("name").path[name])
    z = z[::4, ::4]
    mk = np.ones_like(z, bool) if mask is None else mask[::4, ::4]
    ok = np.isfinite(z) & mk
    zd = _detilt(z, ok)
    lo, hi = np.percentile(zd[ok], [2, 98])
    clean, cmask = np.load(r.path), np.load(r.mask_path)
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.3))
    ax[0].imshow(zd, cmap="gray", vmin=lo, vmax=hi)
    ax[0].contour(mk.astype(float), levels=[0.5], colors="red", linewidths=0.8)
    ax[0].set_title(f"{name}: raw, tilt removed\n(red = hand-drawn annotation)", fontsize=10)
    ax[1].imshow(clean, cmap="gray", vmin=-2.5, vmax=2.5)
    ax[1].set_title("after cleaning\n(band-pass 25-250 µm, normalised)", fontsize=10)
    ax[2].imshow(cmask, cmap="gray")
    ax[2].set_title("usable breech-face region\n(white = valid pixels)", fontsize=10)
    for x in ax:
        x.axis("off")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def fold_chart(out, path="outputs/report/per_fold_auc.csv"):
    if not Path(path).exists():
        print("skipped per-fold chart (run gunmatch.report first)")
        return
    t = pd.read_csv(path)
    cols = [c for c in ["baseline", "siamese", "mask_only"] if c in t]
    w = 0.8 / len(cols)
    fig, ax = plt.subplots(figsize=(8, 4))
    for k, c in enumerate(cols):
        ax.bar(t.fold + k * w, t[c], w, label=c.replace("_", " "))
    ax.axhline(0.5, color="k", ls=":", lw=1)
    ax.set(xlabel="fold (2 held-out guns each)", ylabel="AUC", ylim=(0.3, 1.15),
           title="AUC on held-out guns")
    ax.set_xticks(t.fold + w * (len(cols) - 1) / 2)
    ax.set_xticklabels(t.fold)
    ax.legend(loc="upper center", ncol=3)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def run(same=("TW05-01", "TW05-04"), diff=("TW05-01", "TW07-03"), out="docs",
        clean_manifest="data/weller/clean_manifest.csv", raw_manifest="data/weller/manifest.csv",
        gifs=True):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cm, raw = pd.read_csv(clean_manifest), pd.read_csv(raw_manifest)
    byname = cm.set_index("name")

    def load(n):
        if n not in byname.index:
            raise SystemExit(f"{n} is not in {clean_manifest}")
        return np.load(byname.path[n]), np.load(byname.mask_path[n])

    pipeline_fig(cm, raw, same[0], out / "pipeline.png")
    for tag, (p, q), lab in [("same", same, "same gun"), ("diff", diff, "different guns")]:
        A, B = load(p), load(q)
        match_fig(A, B, out / f"match_{tag}.png", f"{p} vs {q} ({lab})")
        if gifs:
            sweep_gif(A, B, out / f"sweep_{tag}.gif", f"{p} vs {q} ({lab})")
    fold_chart(out / "per_fold_auc.png")
    rp = Path("outputs/report/report.png")
    if rp.exists():
        shutil.copy(rp, out / "report.png")
    print("\nfigures in", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--same", nargs=2, default=["TW05-01", "TW05-04"])
    ap.add_argument("--diff", nargs=2, default=["TW05-01", "TW07-03"])
    ap.add_argument("--no-gifs", action="store_true")
    a = ap.parse_args()
    run(tuple(a.same), tuple(a.diff), gifs=not a.no_gifs)