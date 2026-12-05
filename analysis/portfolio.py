"""Exploratory portfolio test (frozen plan C). Firms with Yahoo prices only (survivors).
FY t care scores -> portfolios formed end of June t+1, held July t+1 to June t+2.
Sort: industry-adjusted combined care (standardised score minus its FF12-industry mean
in that year). Quintiles; long Q5, short Q1; equal and value weights (value = price x
shares outstanding at formation). Costs: 25 bp per unit of one-way turnover at each
rebalancing. Alpha: FF5 + momentum, Newey-West (6 lags)."""
import numpy as np, pandas as pd, statsmodels.api as sm
from analysis.models import winsor_z
sc = pd.read_parquet("data/processed/care_scores.parquet")
pn = pd.read_parquet("data/processed/panel.parquet")[["cik", "fy", "ff12"]]
s = sc.merge(pn, on=["cik", "fy"], how="left").dropna(subset=["ff12"])
s["care"] = winsor_z(s.dependent_care + s.time_flexibility, s.fy)
s["care_adj"] = s.care - s.groupby(["fy", "ff12"]).care.transform("mean")
px = pd.read_parquet("data/processed/prices_monthly.parquet").sort_values(["cik", "ticker", "date"])
first = px.groupby("cik").ticker.agg(lambda t: t.value_counts().index[0])
px = px[px.ticker == px.cik.map(first)].copy()
px["ret"] = px.groupby("cik").close.pct_change()
px["ym"] = px.date.dt.year * 100 + px.date.dt.month
fl = pd.read_parquet("data/processed/fundamentals_long.parquet")
sh = fl[fl.tag == "EntityCommonStockSharesOutstanding"].sort_values("filed").groupby("cik").value.last()
ff = pd.read_parquet("data/processed/ff_factors_monthly.parquet")
for c in ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF", "Mom"]:
    ff[c] = ff[c] / 100
rows, holdings = [], {}
for fy in range(2020, 2026):
    g = s[s.fy == fy].dropna(subset=["care_adj"])
    form = (fy + 1) * 100 + 6
    p_form = px[px.ym == form].set_index("cik").close
    g = g[g.cik.isin(p_form.index)].copy()
    g["q"] = pd.qcut(g.care_adj.rank(method="first"), 5, labels=False) + 1
    g["mcap"] = g.cik.map(p_form) * g.cik.map(sh)
    holdings[fy] = g
    months = [(fy + 1) * 100 + m for m in range(7, 13)] + [(fy + 2) * 100 + m for m in range(1, 7)]
    for ym in months:
        r = px[px.ym == ym].set_index("cik").ret
        h = g[g.cik.isin(r.index)]
        if h.empty:
            continue
        out = {"ym": ym, "fy": fy}
        for w in ["ew", "vw"]:
            for q in (1, 5):
                hq = h[h.q == q]
                wt = np.ones(len(hq)) if w == "ew" else hq.mcap.fillna(hq.mcap.median()).values
                out[f"{w}_q{q}"] = np.average(r.loc[hq.cik].values, weights=wt)
            out[f"{w}_ls"] = out[f"{w}_q5"] - out[f"{w}_q1"]
        rows.append(out)
R = pd.DataFrame(rows).merge(ff, on="ym", how="inner")
# turnover: share of each leg's names replaced at each rebalance (equal weight)
to = []
for fy in range(2021, 2026):
    a, b = holdings[fy - 1], holdings[fy]
    for q in (1, 5):
        A, B = set(a[a.q == q].cik), set(b[b.q == q].cik)
        to.append(1 - len(A & B) / max(len(A), 1))
turnover = float(np.mean(to))
res = []
for w in ["ew", "vw"]:
    x = R[f"{w}_ls"].copy()
    xn = x.copy(); xn[R.ym % 100 == 7] -= 2 * 0.0025 * turnover  # both legs, at each July rebalance
    for lab, y in [("gross", x), ("net", xn)]:
        cum = (1 + y).cumprod(); mdd = (cum / cum.cummax() - 1).min()
        X = sm.add_constant(R[["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]])
        m = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 6})
        res.append(dict(weights=w, costs=lab, months=len(y), mean_monthly=y.mean(), ann_return=(1 + y.mean()) ** 12 - 1,
                        sharpe=y.mean() / y.std() * np.sqrt(12), max_drawdown=mdd, turnover=turnover,
                        alpha_monthly=m.params["const"], alpha_t=m.tvalues["const"], alpha_p=m.pvalues["const"]))
T = pd.DataFrame(res); T.round(4).to_csv("outputs/tables/portfolio.csv", index=False)
R.to_csv("outputs/tables/portfolio_monthly.csv", index=False)
print(T.round(4).to_string(index=False))
print("firms per year with prices:", {k: len(v) for k, v in holdings.items()})
