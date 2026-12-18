import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from gunmatch.dataset import PairDataset
from gunmatch.model import Embedder, contrastive_loss


def _fake(n_guns=6, n_scans=3, size=64):
    rng = np.random.default_rng(0)
    rows = [dict(gun_id=g, consec_group=g // 2) for g in range(n_guns) for _ in range(n_scans)]
    imgs = [rng.normal(size=(size, size)).astype(np.float32) for _ in rows]
    return pd.DataFrame(rows), imgs


def test_pairs_are_valid_and_balanced():
    df, imgs = _fake()
    ds = PairDataset(df, imgs, n_pairs=200, hard_frac=1.0)
    gun = df.gun_id.to_numpy()
    same = 0
    for i, j, s in ds.pairs:
        assert i != j
        assert (gun[i] == gun[j]) == bool(s)
        same += s
        if not s:   # hard_frac=1 -> negatives come from the consecutive neighbour
            assert df.consec_group[i] == df.consec_group[j]
    assert same == 100


def test_one_training_step_runs():
    df, imgs = _fake()
    ds = PairDataset(df, imgs, n_pairs=16)
    a, b, same = next(iter(DataLoader(ds, batch_size=8)))
    assert a.shape == (8, 1, 64, 64)
    net = Embedder(dim=32, pretrained=False)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    loss = contrastive_loss(net(a), net(b), same)
    assert torch.isfinite(loss)
    opt.zero_grad(); loss.backward(); opt.step()


def test_embeddings_are_unit_norm():
    net = Embedder(dim=32, pretrained=False).eval()
    e = net(torch.randn(4, 1, 64, 64))
    assert torch.allclose(e.norm(dim=1), torch.ones(4), atol=1e-5)