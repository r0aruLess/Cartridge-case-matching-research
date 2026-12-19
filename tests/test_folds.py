import pandas as pd

from gunmatch.train_real import make_folds


def _df():
    rows = [dict(gun_id=g, consec_group=0 if g <= 10 else 1, name=f"g{g}-{s}")
            for g in range(1, 12) for s in range(5)]
    return pd.DataFrame(rows)


def test_folds_are_leave_guns_out():
    seen = []
    for tr, te in make_folds(_df(), k=5):
        assert not set(tr.gun_id) & set(te.gun_id)
        assert 11 in set(tr.gun_id) and 11 not in set(te.gun_id)
        seen += list(te.gun_id.unique())
    assert sorted(seen) == list(range(1, 11))