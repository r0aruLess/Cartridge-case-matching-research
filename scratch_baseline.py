import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

r = pd.read_csv("outputs/baseline_real.csv")
m = pd.read_csv("data/weller/clean_manifest.csv")
r["a"], r["b"] = m["name"][r.i].values, m["name"][r.j].values

fpr, tpr, _ = roc_curve(r.same, r.score)
print(f"TPR at 1% FPR: {tpr[fpr <= 0.01].max():.3f}")
print("same-gun score: min %.3f  median %.3f" % (r[r.same == 1].score.min(), r[r.same == 1].score.median()))
print("diff-gun score: median %.3f  max %.3f" % (r[r.same == 0].score.median(), r[r.same == 0].score.max()))

cols = ["a", "b", "score", "angle", "mask_score"]
print("\nworst same-gun pairs:\n", r[r.same == 1].nsmallest(8, "score")[cols].round(3).to_string(index=False))
print("\nhighest-scoring different-gun pairs:\n", r[r.same == 0].nlargest(8, "score")[cols].round(3).to_string(index=False))

# does the outline explain the score? AUC of the texture score inside outline-similarity bands
r["band"] = pd.qcut(r.mask_score, 3, labels=["low", "mid", "high"])
for b, g in r.groupby("band", observed=True):
    if g.same.nunique() == 2:
        print(f"mask_score {b}: {len(g)} pairs, {g.same.sum()} same-gun, texture-score AUC {roc_auc_score(g.same, g.score):.3f}")