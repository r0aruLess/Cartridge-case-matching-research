import pandas as pd
from sklearn.metrics import roc_auc_score
from gunmatch.splits import split_by_group

df = pd.read_csv("data/synthetic/manifest.csv")
test_idx = set(split_by_group(df, seed=0)["test"].index)
res = pd.read_csv("outputs/baseline_pairs.csv")
t = res[res.i.isin(test_idx) & res.j.isin(test_idx)]
print(len(t), "test pairs, AUC:", roc_auc_score(t.same, t.score))