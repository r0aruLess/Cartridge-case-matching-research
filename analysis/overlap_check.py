import numpy as np, pandas as pd
from gunmatch.baseline import masked_score

m = pd.read_csv("data/weller/clean_manifest.csv").set_index("name")
for a, b in [("TW06-05", "TW06-07"), ("TW02-02", "TW02-03"), ("TW06-03", "TW06-05")]:
    A, B = m.loc[a], m.loc[b]
    xa, ma = np.load(A.path), np.load(A.mask_path)
    xb, mb = np.load(B.path), np.load(B.mask_path)
    for mf in (0.4, 0.25, 0.1):
        s, ang = masked_score(xa, ma, xb, mb, min_frac=mf)
        print(a, b, f"min_frac={mf}: score {s:.3f} angle {ang:.1f}")