"""Li et al. (2021, Table 6) horse race: which care measure is most associated with an
external marker of parent-friendly employers (Fortune Best Large Workplaces for Parents,
lists published Dec 2024 and Dec 2025, matched to FY2024 and FY2025)."""
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from sklearn.metrics import roc_auc_score
f = pd.read_csv("data/external/fortune_parents_large.csv").merge(pd.read_csv("data/external/fortune_parents_match.csv"), on="name")
f = f.rename(columns={"list_year": "fy"})[["cik", "fy"]].assign(on_list=1)
sc = pd.read_parquet("data/processed/care_scores.parquet")
pn = pd.read_parquet("data/processed/panel.parquet")[["cik", "fy", "log_assets", "ff12"]]
d = sc[sc.fy.isin([2024, 2025])].merge(pn, on=["cik", "fy"], how="left").merge(f, on=["cik", "fy"], how="left")
d["on_list"] = d.on_list.fillna(0).astype(int)
d = d.dropna(subset=["log_assets", "ff12"])
dims = ["dependent_care", "time_flexibility"]
for s in ["", "_exact", "_seedcount"]:
    d["care" + s] = d[[k + s for k in dims]].sum(axis=1)
def z(x):  # winsorise 1/99 within year, then standardise
    lo, hi = x.quantile(.01), x.quantile(.99); x = x.clip(lo, hi); return (x - x.mean()) / x.std()
rows = []
for meas in ["care", "dependent_care", "time_flexibility", "wellbeing_contrast"]:
    for s, label in [("", "Main (learned, compound rule)"), ("_exact", "Li-faithful (exact match)"), ("_seedcount", "Seed-word count")]:
        col = meas + s
        d["x"] = d.groupby("fy")[col].transform(z)
        auc = roc_auc_score(d.on_list, d.x)
        m = smf.logit("on_list ~ x + log_assets + C(fy)", data=d).fit(disp=0, cov_type="cluster", cov_kwds={"groups": d.cik})
        rows.append(dict(measure=meas, version=label, auc=round(auc, 3), coef=round(m.params["x"], 3), z=round(m.tvalues["x"], 2), p=round(m.pvalues["x"], 4)))
r = pd.DataFrame(rows)
print(f"firm-years {len(d)}, on list {d.on_list.sum()} ({d[d.on_list==1].cik.nunique()} firms)")
print(r.to_string(index=False))
r.to_csv("outputs/tables/horse_race.csv", index=False)
