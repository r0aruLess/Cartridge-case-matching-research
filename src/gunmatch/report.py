import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve
from tqdm import tqdm

from gunmatch.baseline import _job


def tpr_at(y, s, fpr_max=0.01):
    fpr, tpr, _ = roc_curve(y, s)
    return float(tpr[fpr <= fpr_max].max())


def eer(y, s):
    fpr, tpr, _ = roc_curve(y, s)
    k = int(np.argmin(np.abs((1 - tpr) - fpr)))
    return float((fpr[k] + 1 - tpr[k]) / 2)


def tci(x, conf=0.95):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float("nan"), float("nan")
    h = stats.t.ppf((1 + conf) / 2, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean() - h, x.mean() + h


def run(root="outputs/real_cv", manifest="data/weller/clean_manifest.csv",
        out="outputs/report", min_frac=0.25, workers=4):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    runs = {0: "texture_pre", **{f: f"texture_final_f{f}" for f in range(1, 5)}}
    frames = []
    for f, d in runs.items():
        p = Path(root) / d / "pairs.csv"
        if p.exists():
            frames.append(pd.read_csv(p).rename(columns={"score": "siamese"}))
        else:
            print("missing:", p)
    df = pd.concat(frames, ignore_index=True)

    # baseline on exactly the same held-out pairs
    m = pd.read_csv(manifest)
    idx = {n: i for i, n in enumerate(m.name)}
    cache = out / "baseline_pairs.csv"
    if cache.exists():
        base = pd.read_csv(cache)
    else:
        jobs = [(idx[a], idx[b], m.path[idx[a]], m.mask_path[idx[a]],
                 m.path[idx[b]], m.mask_path[idx[b]], False, min_frac)
                for a, b in zip(df.a, df.b)]
        with ProcessPoolExecutor(workers) as ex:
            res = pd.DataFrame(list(tqdm(ex.map(_job, jobs, chunksize=2),
                                         total=len(jobs), ncols=70)))
        base = pd.DataFrame(dict(a=df.a, b=df.b, baseline=res.score.values))
        base.to_csv(cache, index=False)
    df = df.merge(base, on=["a", "b"])

    # mask-only shortcut control, if it has been run
    ctl = [pd.read_csv(Path(root) / f"mask_ctl_f{f}" / "pairs.csv")[["a", "b", "score"]]
           .rename(columns={"score": "maskctl"})
           for f in range(5) if (Path(root) / f"mask_ctl_f{f}" / "pairs.csv").exists()]
    if ctl:
        df = df.merge(pd.concat(ctl), on=["a", "b"], how="left")

    df["gun_a"], df["gun_b"] = df.a.str[2:4].astype(int), df.b.str[2:4].astype(int)
    # network scores come from a different network in each fold: standardise within fold
    df["sia_z"] = df.groupby("fold").siamese.transform(lambda s: (s - s.mean()) / s.std())

    # per-fold table
    rows = []
    for f, g in df.groupby("fold"):
        r = dict(fold=f, guns=sorted(set(g.gun_a) | set(g.gun_b)), same=int(g.same.sum()),
                 diff=int((1 - g.same).sum()),
                 baseline=roc_auc_score(g.same, g.baseline),
                 siamese=roc_auc_score(g.same, g.siamese))
        if "maskctl" in g and g.maskctl.notna().all():
            r["mask_only"] = roc_auc_score(g.same, g.maskctl)
        rows.append(r)
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "per_fold_auc.csv", index=False)
    print("\nper-fold AUC (held-out guns)\n", tab.round(3).to_string(index=False))

    for name, sub in [("folds 1-4 (clean)", tab[tab.fold > 0]), ("all 5 folds", tab)]:
        print(f"\n{name}:")
        for c in [c for c in ["baseline", "siamese", "mask_only"] if c in sub]:
            lo, hi = tci(sub[c])
            print(f"  {c:10s} mean AUC {sub[c].mean():.3f}   95% t-CI over folds [{lo:.3f}, {hi:.3f}]")
        d = sub.baseline - sub.siamese
        lo, hi = tci(d)
        print(f"  baseline - siamese: {d.mean():.3f}  [{lo:.3f}, {hi:.3f}]")

    # operating points on pooled pairs (network scores standardised per fold: approximate)
    print("\npooled operating points")
    for c in ["baseline", "sia_z"]:
        print(f"  {c:9s} TPR@1%FPR {tpr_at(df.same, df[c]):.3f}   EER {eer(df.same, df[c]):.3f}")

    # figures
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for a, c, t in [(ax[0], "baseline", "baseline score"), (ax[1], "sia_z", "Siamese score (z per fold)")]:
        a.hist(df[df.same == 0][c], bins=30, alpha=.6, label="different gun", density=True)
        a.hist(df[df.same == 1][c], bins=30, alpha=.6, label="same gun", density=True)
        a.set_title(t)
        a.legend()
    for c, lab in [("baseline", "baseline"), ("sia_z", "Siamese")]:
        fpr, tpr, _ = roc_curve(df.same, df[c])
        ax[2].plot(fpr, tpr, label=lab)
    ax[2].plot([0, 1], [0, 1], "k:")
    ax[2].set(title="ROC, pooled held-out pairs", xlabel="FPR", ylabel="TPR")
    ax[2].legend()
    fig.tight_layout()
    fig.savefig(out / "report.png", dpi=120)

    # error analysis: worst same-gun pairs for each method
    cols = ["fold", "a", "b", "baseline", "sia_z"]
    with open(out / "worst_pairs.txt", "w") as fh:
        fh.write("lowest baseline score, same gun:\n")
        fh.write(df[df.same == 1].nsmallest(10, "baseline")[cols].round(3).to_string(index=False))
        fh.write("\n\nlowest Siamese score, same gun:\n")
        fh.write(df[df.same == 1].nsmallest(10, "sia_z")[cols].round(3).to_string(index=False))
    df.to_csv(out / "all_pairs.csv", index=False)
    print("\nwrote", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    run(workers=ap.parse_args().workers)