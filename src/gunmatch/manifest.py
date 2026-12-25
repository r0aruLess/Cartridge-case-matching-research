import re
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from gunmatch.x3p import read_x3p


def build(root="data/raw/zemmels/wellerMasked", out="data/weller/manifest.csv"):
    files = sorted(Path(root).rglob("*.x3p"))
    rows = []
    for f in tqdm(files, desc="scans", ncols=70):
        m = re.match(r"TW(\d+)-(\d+)", f.stem)
        if not m:
            print("skipping (name not TWxx-yy):", f.name)
            continue
        z, px, mask = read_x3p(f)
        gun = int(m[1])
        rows.append(dict(
            path=str(f), name=f.stem, study="weller", gun_id=gun, shot=int(m[2]),
            consec_group=0 if gun <= 10 else 1,   # ASSUMPTION: TW11 is the non-consecutive slide
            px_um=px, nx=z.shape[1], ny=z.shape[0],
            nan_frac=float(np.isnan(z).mean()),
            mask_frac=float(mask.mean()) if mask is not None else np.nan,
            z_min_um=float(np.nanmin(z)), z_max_um=float(np.nanmax(z)),
        ))
    df = pd.DataFrame(rows)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    # sanity checks
    assert df.name.is_unique, "duplicate scan names"
    print(f"\n{len(df)} scans, {df.gun_id.nunique()} guns -> {out}")
    print("scans per gun:", df.groupby("gun_id").size().to_dict())
    print("pixel sizes (um):", sorted(df.px_um.round(4).unique()))
    print("image sizes:", sorted(set(zip(df.nx, df.ny))))
    print("mask fraction: min %.2f  median %.2f  max %.2f"
          % (df.mask_frac.min(), df.mask_frac.median(), df.mask_frac.max()))
    print("height range (um): min %.1f  max %.1f" % (df.z_min_um.min(), df.z_max_um.max()))
    print("NaN fraction:      median %.3f  max %.3f" % (df.nan_frac.median(), df.nan_frac.max()))
    return df