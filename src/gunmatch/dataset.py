import numpy as np
import torch
from scipy import ndimage
from torch.utils.data import Dataset


def load_images(df):
    """Load cached .npy scans, in the same order as the rows of df."""
    return [np.load(p) for p in df.path]


class PairDataset(Dataset):
    """Samples balanced same-gun / different-gun pairs from ONE split only.

    Call resample(epoch) at the start of each epoch for fresh pairs.
    images must be aligned with the rows of df.
    """

    def __init__(self, df, images, n_pairs=512, rot_deg=30.0, noise=0.05,
                 hard_frac=0.5, seed=0):
        assert len(df) == len(images)
        self.imgs, self.n_pairs = images, n_pairs
        self.rot_deg, self.noise, self.hard_frac, self.seed = rot_deg, noise, hard_frac, seed
        gun = df.gun_id.to_numpy()
        self.guns = list(np.unique(gun))
        self.by_gun = {g: np.flatnonzero(gun == g) for g in self.guns}
        self.group_of = dict(zip(df.gun_id, df.consec_group))
        self.pos_guns = [g for g in self.guns if len(self.by_gun[g]) >= 2]
        assert self.pos_guns, "need at least one gun with 2+ scans"
        assert len(self.guns) >= 2, "need at least two guns"
        self.resample(0)

    def resample(self, epoch=0):
        rng = np.random.default_rng(self.seed + epoch)
        pick = lambda seq: seq[rng.integers(len(seq))]
        pairs = []
        for k in range(self.n_pairs):
            if k % 2 == 0:                                  # same gun
                ix = self.by_gun[pick(self.pos_guns)]
                i, j = rng.choice(ix, 2, replace=False)
                pairs.append((i, j, 1.0))
            else:                                           # different gun
                g = pick(self.guns)
                others = [h for h in self.guns if h != g]
                if rng.random() < self.hard_frac:           # prefer consecutive neighbour
                    near = [h for h in others if self.group_of[h] == self.group_of[g]]
                    others = near or others
                h = pick(others)
                pairs.append((pick(self.by_gun[g]), pick(self.by_gun[h]), 0.0))
        self.pairs = pairs
        self.rng = np.random.default_rng(self.seed + 10_000 + epoch)

    def _aug(self, x):
        x = ndimage.rotate(x, self.rng.uniform(-self.rot_deg, self.rot_deg),
                           reshape=False, order=1)
        x = x + self.noise * self.rng.normal(size=x.shape)
        return torch.from_numpy(x.astype(np.float32))[None]   # (1, H, W)

    def __len__(self):
        return self.n_pairs

    def __getitem__(self, k):
        i, j, same = self.pairs[k]
        return self._aug(self.imgs[i]), self._aug(self.imgs[j]), torch.tensor(same)