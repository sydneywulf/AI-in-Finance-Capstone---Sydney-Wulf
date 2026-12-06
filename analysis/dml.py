"""Outcome tests (Sections 2.4 and 3.2, Table 2, Figure 3), as frozen in docs/analysis_plan.md and run once.
Co-primary (Holm, 2 tests): panel DML of AI score on sales growth t->t+1; cross-section DML of FY2021 AI score on
cumulative return Dec 2022-Nov 2026. Secondary: revenue/employee growth, employment growth, next-year ROA,
change in log Q FY2022->FY2025; year-by-year and pre/post-ChatGPT panel slopes from the pooled residuals."""
import json, sys
import numpy as np, pandas as pd
from scipy.stats import norm
from analysis.common import crossfit, holm, tuned_gbr, winsor_z

PC = ["log_assets", "log_emp", "roa", "leverage", "rd_int", "rd_missing", "log_q", "sales_growth", "log_rev_emp",
      "digital", "log_item1_len"]
XC = ["log_assets", "log_q", "ret_past12", "beta", "roa", "leverage", "rd_int", "rd_missing", "digital", "log_item1_len"]

def prep(d, y, ctrl):
    d = d.copy(); d["fy_"] = d.fy if "fy" in d else 2021
    d["AI"] = winsor_z(d.ai_tfidf_main, d.fy_); d["digital"] = winsor_z(d.digital_tfidf_main, d.fy_)
    for c in [c for c in ctrl if c != "digital"] + [y]:
        d[c] = winsor_z(d[c], d.fy_, z=False)
    return d.dropna(subset=[y, "AI"]).reset_index(drop=True)

def design(d, ctrl, sic_year=False):
    parts = [d[ctrl], pd.get_dummies(d.sic2, prefix="sic", dtype=float)]
    if d.fy_.nunique() > 1: parts.append(pd.get_dummies(d.fy_, prefix="yr", dtype=float))
    if sic_year: parts.append(pd.get_dummies(d.sic2.astype(str) + "_" + d.fy_.astype(str), prefix="sy", dtype=float))
    return pd.concat(parts, axis=1)

def dml(d, y, ctrl, label, sic_year=False):
    s = prep(d, y, ctrl); X = design(s, ctrl, sic_year); g = s.cik
    rY = crossfit(X, s[y], g, tuned_gbr(X, s[y], g)); rD = crossfit(X, s.AI, g, tuned_gbr(X, s.AI, g))
    th = (rY * rD).sum() / (rD ** 2).sum(); eps = rY - th * rD
    se = np.sqrt((pd.Series(rD * eps).groupby(g.values).sum() ** 2).sum()) / (rD ** 2).sum()
    out = dict(test=label, outcome=y, theta=th, se=se, p=2 * (1 - norm.cdf(abs(th / se))), n=len(s), firms=g.nunique())
    return out, s.assign(rY=rY, rD=rD)

def by_group(s, key):
    rows, psi = [], {}
    for k, gr in s.groupby(key):
        S = (gr.rD ** 2).sum(); th = (gr.rY * gr.rD).sum() / S; e = gr.rY - th * gr.rD
        inf = (gr.rD * e / S).groupby(gr.cik).sum(); se = np.sqrt((inf ** 2).sum())
        rows.append(dict(group=k, theta=th, se=se, p=2 * (1 - norm.cdf(abs(th / se))), n=len(gr))); psi[k] = inf
    return pd.DataFrame(rows), psi

def run():
    p = pd.read_parquet("data/processed/analysis_panel.parquet"); x = pd.read_parquet("data/processed/analysis_xsec.parquet")
    res = []
    r1, s1 = dml(p, "y_sales", PC, "panel"); res.append(r1)
    r2, _ = dml(x, "ret_post", XC, "cross-section"); res.append(r2)
    for r, h in zip(res, holm([r1["p"], r2["p"]])): r["p_holm"] = h
    for y in ["y_rev_emp", "y_emp", "y_roa"]:
        res.append(dml(p, y, PC, "panel (secondary)")[0])
    # change in log Q FY2022 -> FY2025 on FY2021 AI score (cross-section)
    pn = pd.read_parquet("data/processed/panel.parquet").set_index(["cik", "fy"]).log_q
    x["d_log_q"] = [pn.get((c, 2025), np.nan) - pn.get((c, 2022), np.nan) for c in x.cik]
    res.append(dml(x, "d_log_q", [c for c in XC], "cross-section (secondary)")[0])
    t = pd.DataFrame(res); t.to_csv("outputs/tables/dml_main.csv", index=False)
    yr, _ = by_group(s1, "fy_")
    s1["period"] = np.where(s1.fy_ <= 2021, "pre (FY2020-21)", "post (FY2022-24)")
    pp, psi = by_group(s1, "period")
    diff = pp.set_index("group").theta; d_ = diff["post (FY2022-24)"] - diff["pre (FY2020-21)"]
    a = psi["post (FY2022-24)"]; b = psi["pre (FY2020-21)"]; idx = a.index.union(b.index)
    se_d = np.sqrt(((a.reindex(idx, fill_value=0) - b.reindex(idx, fill_value=0)) ** 2).sum())
    by = pd.concat([yr.assign(kind="year"), pp.assign(kind="period"),
               pd.DataFrame([dict(group="post - pre", theta=d_, se=se_d, p=2 * (1 - norm.cdf(abs(d_ / se_d))), kind="difference")])]
              ); by.to_csv("outputs/tables/dml_by_year.csv", index=False)
    s1[["cik", "fy_", "rY", "rD"]].to_parquet("data/processed/panel_residuals.parquet")
    return t, by


if __name__ == "__main__":
    t, by = run(); print(t.round(4).to_string()); print(by.round(4).to_string())
