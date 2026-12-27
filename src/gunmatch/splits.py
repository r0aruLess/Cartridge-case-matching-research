import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold


def split_by_group(df, group_col="consec_group", fracs=(0.6, 0.2, 0.2), seed=0):
    """Split scans into train/val/test so no group (hence no gun) crosses splits.

    Grouping on consec_group keeps consecutively manufactured neighbours together,
    so the test set contains its own hard negatives. The original df index is
    preserved so rows can be mapped back to images and to baseline_pairs.csv.
    """
    rng = np.random.default_rng(seed)
    groups = df[group_col].unique()
    rng.shuffle(groups)
    n = len(groups)
    n_tr, n_va = round(fracs[0] * n), round(fracs[1] * n)
    assert n_tr >= 1 and n_va >= 1 and n - n_tr - n_va >= 1, "too few groups for 3 splits"
    parts = {
        "train": groups[:n_tr],
        "val": groups[n_tr:n_tr + n_va],
        "test": groups[n_tr + n_va:],
    }
    return {k: df[df[group_col].isin(v)].copy() for k, v in parts.items()}


def grouped_kfold(df, group_col="consec_group", k=5):
    """Yield (train_df, test_df) folds, grouped so no group is in both."""
    gkf = GroupKFold(n_splits=k)
    for tr, te in gkf.split(df, groups=df[group_col]):
        yield df.iloc[tr].copy(), df.iloc[te].copy()