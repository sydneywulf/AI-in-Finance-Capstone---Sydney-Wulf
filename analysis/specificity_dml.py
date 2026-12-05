import numpy as np, pandas as pd
from analysis import models as M
d = M.load()
sp = pd.read_parquet("data/processed/specificity.parquet")
d = d.merge(sp[["cik", "fy", "concrete_sentences", "specific_care"]], on=["cik", "fy"], how="left")
d["has_concrete"] = (d.concrete_sentences > 0).astype(float)
d["specific_care"] = M.winsor_z(d["specific_care"], d.fy)
rows = []
for y, drop in [("y_prod", ()), ("y_level", ("labour_int",)), ("y_roa", ()), ("y_q", ())]:
    for m in ["has_concrete", "specific_care"]:
        r = M.dml(d, y, m, drop); rows.append(dict(outcome=y, measure=m, control_talk=False, **{k: r[k] for k in ["theta", "se", "p", "n"]}))
    M.CONTROLS.append("care"); r = M.dml(d, y, "has_concrete", drop); M.CONTROLS.remove("care")
    rows.append(dict(outcome=y, measure="has_concrete", control_talk=True, **{k: r[k] for k in ["theta", "se", "p", "n"]}))
R = pd.DataFrame(rows)
idx = R[(R.measure == "has_concrete") & ~R.control_talk & R.outcome.isin(["y_prod", "y_level"])].index
R.loc[idx, "p_holm"] = M.holm(R.loc[idx, "p"].tolist())
R.round(5).to_csv("outputs/tables/dml_specificity.csv", index=False); print(R.round(4).to_string(index=False))
