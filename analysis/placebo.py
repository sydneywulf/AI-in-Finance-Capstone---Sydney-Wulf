"""Diagnostic: does adding three pure-noise features 'help' as much as the care features?"""
import numpy as np, pandas as pd
from analysis import models as M
d = M.load(); rng = np.random.default_rng(7)
s = d.dropna(subset=["y_prod"]).reset_index(drop=True)
for k in range(3):
    s[f"noise{k}"] = rng.standard_normal(len(s))
orig = M.DIMS; M.DIMS = ["noise0", "noise1", "noise2"]
P = M.walk_forward(s); M.DIMS = orig
T = M.r2_table(P, B=300); print(T.round(4).to_string(index=False))
P0 = pd.read_parquet("outputs/tables/walkforward_predictions.parquet")
def r2(g): return 1 - ((g.y - g.yhat) ** 2).sum() / ((g.y - g.train_mean) ** 2).sum()
print(P0.groupby(["model", "with_care", "fy"]).apply(r2).unstack().round(3))
