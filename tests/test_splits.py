import pandas as pd
from gunmatch.splits import split_by_group, grouped_kfold


def _df(n_guns=20, n_scans=4):
    rows = [dict(gun_id=g, consec_group=g // 2) for g in range(n_guns) for _ in range(n_scans)]
    return pd.DataFrame(rows)


def test_no_gun_in_two_splits():
    s = split_by_group(_df(), seed=3)
    guns = {k: set(v.gun_id) for k, v in s.items()}
    assert not guns["train"] & guns["val"]
    assert not guns["train"] & guns["test"]
    assert not guns["val"] & guns["test"]


def test_consecutive_neighbours_stay_together():
    s = split_by_group(_df(), seed=3)
    groups = {k: set(v.consec_group) for k, v in s.items()}
    assert not groups["train"] & groups["test"]
    assert not groups["val"] & groups["test"]


def test_all_scans_used_once():
    df = _df()
    s = split_by_group(df)
    assert sum(len(v) for v in s.values()) == len(df)
    assert sorted(i for v in s.values() for i in v.index) == list(df.index)


def test_kfold_no_leak():
    for tr, te in grouped_kfold(_df(), k=5):
        assert not set(tr.gun_id) & set(te.gun_id)