"""Minimum detectable effect for the care score, computed WITHOUT estimating the
care-outcome relationship: uses only the noise in each outcome after controls,
the variation in the care score after controls, sample size and within-firm
correlation. No product of outcome and care residuals is ever computed."""
import numpy as np, pandas as pd, json
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

p = pd.read_parquet("data/processed/panel.parquet")
p = p[(p.fy.between(2020, 2024)) & (~p.fin_util) & p.hc_words.gt(0)].copy()

def wins(s, g):  # winsorize at 1/99 within year
    lo = s.groupby(g).transform(lambda x: x.quantile(.01)); hi = s.groupby(g).transform(lambda x: x.quantile(.99))
    return s.clip(lo, hi)

ctrl = ["log_assets", "log_emp", "roa", "leverage", "rd_int", "rd_missing", "log_q", "sales_growth", "hc_words", "labour_int"]
for c in ctrl + ["y_prod", "y_roa", "y_q"]:
    p[c] = wins(p[c], p.fy)
X = pd.concat([p[ctrl], pd.get_dummies(p.ff12, prefix="ind", dtype=float), pd.get_dummies(p.fy, prefix="yr", dtype=float)], axis=1)

def crossfit_resid(y, X, groups):
    r = pd.Series(np.nan, index=y.index); ok = y.notna()
    for tr, te in GroupKFold(5).split(X[ok], y[ok], groups[ok]):
        m = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=300, random_state=0)
        m.fit(X[ok].iloc[tr], y[ok].iloc[tr])
        idx = y[ok].index[te]; r.loc[idx] = y.loc[idx] - m.predict(X.loc[idx])
    return r

def within_corr(r, firm):
    d = pd.DataFrame({"r": r, "f": firm}).dropna()
    d["dev"] = d.r - d.r.mean()
    s = d.groupby("f").dev.agg(["sum", "count"]); ss = (d.dev**2).sum()
    num = (s["sum"]**2).sum() - ss; den = ((s["count"]**2).sum() - len(d)) * ss / len(d)
    return num / den if den > 0 else 0.0

out = {}
for dname in ["seed_care", "seed_dependent_care", "seed_time_flexibility", "seed_wellbeing_contrast"]:
    D = p.groupby("fy")[dname].transform(lambda x: (x - x.mean()) / x.std())
    rD = crossfit_resid(D, X, p.cik)
    for yname in ["y_prod", "y_roa", "y_q"]:
        y = p[yname]; ok = y.notna() & rD.notna()
        rY = crossfit_resid(y.where(ok), X, p.cik)
        n = int((rY.notna() & rD.notna()).sum()); firms = p.loc[rY.notna(), "cik"].nunique(); m = n / firms
        sY, sD = rY.std(), rD[rY.notna()].std()
        rhoY, rhoD = within_corr(rY, p.cik), within_corr(rD.where(rY.notna()), p.cik)
        deff = 1 + (m - 1) * max(rhoY, 0) * max(rhoD, 0)
        se = sY / (np.sqrt(n) * sD) * np.sqrt(deff)
        mde = 2.8 * se
        out[f"{dname}|{yname}"] = dict(n=n, firms=firms, sd_outcome_resid=round(sY, 4), sd_care_resid=round(sD, 3),
            share_care_var_left=round(sD**2, 3), within_firm_rho_y=round(rhoY, 3), within_firm_rho_d=round(rhoD, 3),
            design_effect=round(deff, 2), se=round(se, 5), mde=round(mde, 5),
            mde_incremental_r2=round(mde**2 * sD**2 / y[ok].var(), 5))
r = pd.DataFrame(out).T
print(r.to_string())
r.to_csv("outputs/tables/mde.csv")
