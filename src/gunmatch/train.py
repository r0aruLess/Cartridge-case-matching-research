import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from gunmatch.dataset import PairDataset, load_images
from gunmatch.evaluate import auc, hard_auc, pair_scores
from gunmatch.model import Embedder, contrastive_loss
from gunmatch.splits import split_by_group

DEFAULTS = dict(
    manifest="data/synthetic/manifest.csv", out="outputs/run1",
    seed=0, embed_dim=128, lr=1e-4, weight_decay=1e-2, batch_size=32,
    epochs=40, margin=1.0, pretrained=False, rot_deg=30.0, noise=0.05,
    hard_frac=0.5, pairs_per_epoch=512, patience=8,
)


def run(**overrides):
    cfg = {**DEFAULTS, **overrides}
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(cfg["out"]); out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(cfg["manifest"])
    s = split_by_group(df, seed=cfg["seed"])
    tr, va = s["train"], s["val"]
    print(f"train {tr.gun_id.nunique()} guns / val {va.gun_id.nunique()} guns "
          f"/ test {s['test'].gun_id.nunique()} guns (test untouched)")
    tr_imgs, va_imgs = load_images(tr), load_images(va)
    va_r = va.reset_index(drop=True)

    ds = PairDataset(tr.reset_index(drop=True), tr_imgs, n_pairs=cfg["pairs_per_epoch"],
                     rot_deg=cfg["rot_deg"], noise=cfg["noise"],
                     hard_frac=cfg["hard_frac"], seed=cfg["seed"])
    net = Embedder(cfg["embed_dim"], cfg["pretrained"]).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])

    best, best_state, bad, history = -1.0, None, 0, []
    for epoch in range(cfg["epochs"]):
        ds.resample(epoch)
        net.train()
        losses = []
        for a, b, same in DataLoader(ds, batch_size=cfg["batch_size"], shuffle=True):
            a, b, same = a.to(device), b.to(device), same.to(device)
            loss = contrastive_loss(net(a), net(b), same, cfg["margin"])
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(loss.item())
        res = pair_scores(net, va_r, va_imgs, device=device)
        v, vh = auc(res), hard_auc(res)
        history.append(dict(epoch=epoch, loss=float(np.mean(losses)), val_auc=v, val_hard_auc=vh))
        print(f"epoch {epoch:2d}  loss {np.mean(losses):.4f}  val AUC {v:.4f}  hard {vh:.4f}")
        if v > best:
            best, best_state, bad = v, copy.deepcopy(net.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg["patience"]:
                print("early stop"); break

    torch.save(best_state, out / "best.pt")
    json.dump(dict(cfg=cfg, history=history, best_val_auc=best), open(out / "run.json", "w"), indent=2)
    print(f"best val AUC {best:.4f} -> {out / 'best.pt'}")