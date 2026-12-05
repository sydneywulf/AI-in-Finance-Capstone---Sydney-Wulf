"""Cross-sectional version of the walk-forward test (correction found after the frozen run):
productivity growth is demeaned within each fiscal year before training and evaluation, so the
models are judged on ranking firms within a year rather than on forecasting the year's common
shock (the sample mean of growth falls from 14.5% in FY2020 to -0.1% in FY2022). Benchmark =
zero (= the year mean). Reported beside the frozen version."""
import pandas as pd
from analysis import models as M
d = M.load()
d["y_prod_xs"] = d.y_prod - d.groupby("fy").y_prod.transform("mean")
P = M.walk_forward(d, "y_prod_xs")
P["train_mean"] = 0.0
P.to_parquet("outputs/tables/walkforward_xs_predictions.parquet", index=False)
T = M.r2_table(P)
T.round(5).to_csv("outputs/tables/walkforward_xs_r2.csv", index=False)
print(T.round(4).to_string(index=False))
def r2(g): return 1 - ((g.y - g.yhat) ** 2).sum() / (g.y ** 2).sum()
print(P.groupby(["model", "with_care", "fy"]).apply(r2).unstack().round(3))
