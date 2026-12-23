import itertools

import numpy as np
import torch
from scipy import ndimage
from sklearn.metrics import roc_auc_score


@torch.no_grad()
def embed_all(net, images, device="cpu", bs=32, rotations=(0.0,)):
    """Return array (n_rot, n_scans, dim) of embeddings, one slice per rotation angle."""
    net.eval()
    out = []
    for ang in rotations:
        embs = []
        for k in range(0, len(images), bs):
            batch = images[k:k + bs]
            if ang != 0.0:
                batch = [ndimage.rotate(x, ang, reshape=False, order=1) for x in batch]
            x = torch.from_numpy(np.stack(batch).astype(np.float32))[:, None].to(device)
            embs.append(net(x).cpu())
        out.append(torch.cat(embs).numpy())
    return np.stack(out)


def pair_scores(net, df, images, device="cpu", rotations=(0.0,)):
    """All pairs within df. Score = -min over rotations of embedding distance.

    Returns a DataFrame with i, j (positions within df), same, consec, score.
    """
    E = embed_all(net, images, device=device, rotations=rotations)   # (R, N, D)
    gun, grp = df.gun_id.to_numpy(), df.consec_group.to_numpy()
    rows = []
    for i, j in itertools.combinations(range(len(df)), 2):
        # embed i unrotated, j at each rotation; keep the smallest distance
        d = np.linalg.norm(E[0, i][None] - E[:, j], axis=1).min()
        rows.append((i, j, int(gun[i] == gun[j]), int(grp[i] == grp[j]), -d))
    return __import__("pandas").DataFrame(rows, columns=["i", "j", "same", "consec", "score"])


def auc(res):
    return roc_auc_score(res.same, res.score)


def hard_auc(res):
    hard = res[(res.same == 1) | ((res.same == 0) & (res.consec == 1))]
    return roc_auc_score(hard.same, hard.score)


def run():
    raise NotImplementedError("full evaluation comes after training works")