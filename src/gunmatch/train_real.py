import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import ndimage
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from gunmatch.dataset import PairDataset
from gunmatch.evaluate import pair_scores
from gunmatch.model import Embedder, contrastive_loss


def make_folds(df, k=5, seed=0):
    """Leave-guns-out folds over the consecutive guns (consec_group 0).
    Guns outside that set (slide 11) are always in the training side."""
    core = np.array(sorted(df[df.consec_group == 0].gun_id.unique()))
    np.random.default_rng(seed).shuffle(core)
    for test_guns in np.array_split(core, k):
        te = df[df.gun_id.isin(test_guns)]
        tr = df[~df.gun_id.isin(test_guns)]
        yield tr.reset_index(drop=True), te.reset_index(drop=True)


def load(df, scale, mode):
    out = []
    for r in df.itertuples():
        x = np.load(r.path if mode == "texture" else r.mask_path).astype(np.float32)
        if mode == "mask":
            x = (x - x.mean()) / (x.std() + 1e-9)
        if scale != 1.0:
            x = ndimage.zoom(x, scale, order=1).astype(np.float32)
        out.append(x)
    return out


class ErasePairDataset(PairDataset):
    """PairDataset plus random disc erasing, so the outline is a less reliable cue."""

    def __init__(self, *a, erase_p=0.5, **k):
        self.erase_p = erase_p
        super().__init__(*a, **k)

    def _aug(self, x):
        t = super()._aug(x)
        if self.rng.random() < self.erase_p:
            h, w = t.shape[1:]
            cy, cx = self.rng.uniform(0, h), self.rng.uniform(0, w)
            r = self.rng.uniform(0.05, 0.15) * h
            yy, xx = np.ogrid[:h, :w]
            t[0][torch.from_numpy((yy - cy) ** 2 + (xx - cx) ** 2 < r ** 2)] = 0.0
        return t


def run(manifest="data/weller/clean_manifest.csv", out="outputs/real_cv", mode="texture", tag="",
        scale=1.0, epochs=20, pairs=256, k=5, only_fold=-1, lr=3e-4, wd=1e-2, dim=64,
        rot=30.0, margin=1.0, batch=32, pretrained=False, freeze=False, erase=0.5, seed=0,
        rots=(-24.0, -16.0, -8.0, 0.0, 8.0, 16.0, 24.0)):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(out) / (mode + tag)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(manifest)
    fold_aucs, frames, log = [], [], []
    for f, (tr, te) in enumerate(make_folds(df, k, seed)):
        if only_fold >= 0 and f != only_fold:
            continue
        torch.manual_seed(seed + f)
        print(f"\nfold {f}: train guns {sorted(int(g) for g in tr.gun_id.unique())}  "
              f"test guns {sorted(int(g) for g in te.gun_id.unique())}")
        tr_imgs, te_imgs = load(tr, scale, mode), load(te, scale, mode)
        ds = ErasePairDataset(tr, tr_imgs, n_pairs=pairs, rot_deg=rot, noise=0.05,
                              hard_frac=0.5, seed=seed + f, erase_p=erase)
        net = Embedder(dim, pretrained).to(device)
        if freeze:                                   # keep the generic early filters fixed
            for m in (net.net.conv1, net.net.bn1, net.net.layer1):
                for p in m.parameters():
                    p.requires_grad = False
        opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],
                                lr=lr, weight_decay=wd)
        t0 = time.time()
        for ep in range(epochs):
            ds.resample(ep)
            net.train()
            losses = []
            for a, b, same in DataLoader(ds, batch_size=batch, shuffle=True):
                a, b, same = a.to(device), b.to(device), same.to(device)
                loss = contrastive_loss(net(a), net(b), same, margin)
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(loss.item())
            print(f"  epoch {ep + 1:2d}  loss {np.mean(losses):.4f}", flush=True)
            if (ep + 1) % 5 == 0 or ep == epochs - 1:     # monitoring only, never used to choose
                res = pair_scores(net, te, te_imgs, device, rotations=rots)
                auc = roc_auc_score(res.same, res.score)
                trr = pair_scores(net, tr, tr_imgs, device, rotations=(0.0,))
                tauc = roc_auc_score(trr.same, trr.score)
                log.append(dict(fold=f, epoch=ep + 1, loss=float(np.mean(losses)),
                                train_auc=tauc, test_auc=auc))
                print(f"  >> epoch {ep + 1:2d}  train AUC {tauc:.3f}  test AUC {auc:.3f}"
                      f"  ({time.time() - t0:.0f}s)", flush=True)
        res["fold"] = f                                   # last epoch is the reported result
        res["a"], res["b"] = te.name[res.i].values, te.name[res.j].values
        frames.append(res)
        fold_aucs.append(auc)

    pd.concat(frames).to_csv(out / "pairs.csv", index=False)
    json.dump(dict(mode=mode, tag=tag, scale=scale, epochs=epochs, pairs=pairs, lr=lr, wd=wd,
                   dim=dim, rot=rot, pretrained=pretrained, freeze=freeze,
                   fold_aucs=fold_aucs, log=log), open(out / "run.json", "w"), indent=2)
    print(f"\n[{mode}{tag}] last-epoch AUC per fold: {np.round(fold_aucs, 3).tolist()}")
    print(f"[{mode}{tag}] mean {np.mean(fold_aucs):.3f}  sd {np.std(fold_aucs):.3f}   -> {out / 'pairs.csv'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="texture", choices=["texture", "mask"])
    p.add_argument("--tag", default="")
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--pairs", type=int, default=256)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--only-fold", type=int, default=-1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--wd", type=float, default=1e-2)
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--rot", type=float, default=30.0)
    p.add_argument("--pretrained", action="store_true")
    p.add_argument("--freeze", action="store_true")
    a = p.parse_args()
    run(mode=a.mode, tag=a.tag, scale=a.scale, epochs=a.epochs, pairs=a.pairs, k=a.folds,
        only_fold=a.only_fold, lr=a.lr, wd=a.wd, dim=a.dim, rot=a.rot,
        pretrained=a.pretrained, freeze=a.freeze)

