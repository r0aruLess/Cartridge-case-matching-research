import pandas as pd
from sklearn.metrics import roc_auc_score

d = pd.read_csv("outputs/report/all_pairs.csv")
for f, g in d.groupby("fold"):
    s, n = g[g.same == 1].baseline, g[g.same == 0].baseline
    print(f"fold {f}: AUC {roc_auc_score(g.same, g.baseline):.5f}  "
          f"lowest same-gun {s.min():.3f}  highest diff-gun {n.max():.3f}  "
          f"same-gun below that: {(s < n.max()).sum()}/{len(s)}")