import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

for tag, f in [("0.40", "outputs/baseline_real.csv"), ("0.25", "outputs/baseline_mf25.csv"),
               ("0.10", "outputs/baseline_mf10.csv")]:
    r = pd.read_csv(f)
    fpr, tpr, _ = roc_curve(r.same, r.score)
    d = r[r.same == 0].score
    s = r[r.same == 1].score
    print(f"min_frac {tag}: AUC {roc_auc_score(r.same, r.score):.4f}  "
          f"TPR@1%FPR {tpr[fpr <= 0.01].max():.3f}  best diff {d.max():.3f}  "
          f"99th pct diff {d.quantile(0.99):.3f}  same-gun below that: {(s < d.quantile(0.99)).sum()}")