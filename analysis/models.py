"""Outcome analysis, as frozen in docs/analysis_plan.md.

A. Double machine learning (partially linear model) with cross-fitted gradient
   boosting, folds grouped by firm, firm-clustered standard errors.
B. Walk-forward prediction of productivity growth, models with and without the
   care features, out-of-sample R2 and a paired bootstrap over firms.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, LinearRegression
from sklearn.model_selection import GridSearchCV, GroupKFold

SEED = 42
rng = np.random.default_rng(SEED)
DIMS = ["dependent_care", "time_flexibility", "wellbeing_contrast"]
CONTROLS = ["log_assets", "log_emp", "roa", "leverage", "rd_int", "rd_missing", "log_q", "sales_growth",
            "hc_words", "female_share", "labour_int"]


def winsor_z(s: pd.Series, by: pd.Series, z: bool = True) -> pd.Series:
    lo = s.groupby(by).transform(lambda x: x.quantile(.01))
    hi = s.groupby(by).transform(lambda x: x.quantile(.99))
    s = s.clip(lo, hi)
    if not z:
        return s
    return (s - s.groupby(by).transform("mean")) / s.groupby(by).transform("std")


def load(scores_suffix: str = "", exclude_care_industry: bool = False) -> pd.DataFrame:
    p = pd.read_parquet("data/processed/panel.parquet")
    sc = pd.read_parquet("data/processed/care_scores.parquet")
    cols = {d + scores_suffix: d for d in DIMS}
    sc = sc[["cik", "fy"] + list(cols)].rename(columns=cols)
    d = p.merge(sc, on=["cik", "fy"], how="inner")
    d = d[d.fy.between(2020, 2024) & ~d.fin_util.astype(bool)].copy()
    if exclude_care_industry:
        d = d[~d.care_industry.astype(bool)]
    full = pd.read_parquet("data/processed/panel.parquet").set_index(["cik", "fy"])["log_rev_emp"]
    d["y_level"] = [full.get((c, f + 1), np.nan) for c, f in zip(d.cik, d.fy)]
    d["care"] = d["dependent_care"] + d["time_flexibility"]
    for c in DIMS + ["care"]:
        d[c] = winsor_z(d[c], d.fy)
    for c in CONTROLS + ["y_prod", "y_level", "y_roa", "y_q"]:
        d[c] = winsor_z(d[c], d.fy, z=False)
    d["sic2"] = (d.sic // 100).astype(int)
    return d.reset_index(drop=True)


def design(d: pd.DataFrame, drop: tuple[str, ...] = ()) -> pd.DataFrame:
    X = d[[c for c in CONTROLS if c not in drop]].copy()
    X = pd.concat([X, pd.get_dummies(d.ff12, prefix="ind", dtype=float),
                   pd.get_dummies(d.fy, prefix="yr", dtype=float)], axis=1)
    X["sic2"] = d["sic2"]
    return X


def gbr(**kw):
    return HistGradientBoostingRegressor(learning_rate=0.05, random_state=SEED, **kw)


def tuned_gbr(X, y, groups):
    g = GridSearchCV(gbr(), {"max_depth": [2, 3, 4], "max_iter": [150, 300]},
                     cv=GroupKFold(5), scoring="neg_mean_squared_error")
    g.fit(X, y, groups=groups)
    return g.best_params_


def crossfit(X, y, groups, params):
    r = np.full(len(y), np.nan)
    for tr, te in GroupKFold(5).split(X, y, groups):
        m = gbr(**params).fit(X.iloc[tr], y.iloc[tr])
        r[te] = y.iloc[te].values - m.predict(X.iloc[te])
    return r


def dml(d: pd.DataFrame, yname: str, dname: str, drop=()) -> dict:
    s = d.dropna(subset=[yname, dname]).reset_index(drop=True)
    X, y, D, g = design(s, drop), s[yname], s[dname], s.cik
    pY, pD = tuned_gbr(X, y, g), tuned_gbr(X, D, g)
    rY, rD = crossfit(X, y, g, pY), crossfit(X, D, g, pD)
    theta = (rY * rD).sum() / (rD ** 2).sum()
    eps = rY - theta * rD
    num = pd.Series(rD * eps).groupby(g.values).sum()
    se = np.sqrt((num ** 2).sum()) / (rD ** 2).sum()
    from scipy.stats import norm
    p = 2 * (1 - norm.cdf(abs(theta / se)))
    return dict(outcome=yname, measure=dname, theta=theta, se=se, p=p, n=len(s), firms=s.cik.nunique(),
                rY=rY, rD=rD, frame=s)


def holm(ps: list[float]) -> list[float]:
    order = np.argsort(ps)
    adj, running = [0.0] * len(ps), 0.0
    for k, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = running
    return adj


# ---------------------------------------------------------------------------
# B. Walk-forward prediction

def rank_transform(df: pd.DataFrame, cols: list[str], by: pd.Series) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for c in cols:
        r = df[c].groupby(by).rank(pct=True)
        out[c] = (2 * r - 1).fillna(0.0)
        out[c + "_na"] = df[c].isna().astype(float)
    return out


def features(d: pd.DataFrame, with_care: bool) -> pd.DataFrame:
    cols = CONTROLS + (DIMS if with_care else [])
    F = rank_transform(d, cols, d.fy)
    F = F.loc[:, F.std() > 0]
    return pd.concat([F, pd.get_dummies(d.ff12, prefix="ind", dtype=float)], axis=1)


MODELS = {
    "OLS": lambda: (LinearRegression(), None),
    "Elastic net": lambda: (ElasticNet(max_iter=10000, random_state=SEED),
                             {"alpha": list(np.logspace(-4, 0, 9)), "l1_ratio": [.1, .5, .9]}),
    "Random forest": lambda: (RandomForestRegressor(n_estimators=300, min_samples_leaf=20, random_state=SEED, n_jobs=-1),
                              {"max_depth": [4, 6, 8]}),
    "Gradient boosting": lambda: (gbr(), {"max_depth": [2, 3], "max_iter": [100, 300]}),
}


def fit_predict(name, Xtr, ytr, gtr, Xte):
    model, grid = MODELS[name]()
    if grid:
        model = GridSearchCV(model, grid, cv=GroupKFold(5), scoring="neg_mean_squared_error")
        model.fit(Xtr, ytr, groups=gtr)
    else:
        model.fit(Xtr, ytr)
    return model.predict(Xte), model


def walk_forward(d: pd.DataFrame, yname: str = "y_prod", test_years=(2022, 2023, 2024)) -> pd.DataFrame:
    s = d.dropna(subset=[yname]).reset_index(drop=True)
    preds = []
    for wc in (False, True):
        F = features(s, wc)
        for T in test_years:
            tr, te = s.fy < T, s.fy == T
            for name in MODELS:
                yhat, _ = fit_predict(name, F[tr], s.loc[tr, yname], s.loc[tr, "cik"], F[te])
                preds.append(pd.DataFrame({"cik": s.loc[te, "cik"], "fy": T, "model": name, "with_care": wc,
                                           "y": s.loc[te, yname], "yhat": yhat,
                                           "train_mean": s.loc[tr, yname].mean()}))
    return pd.concat(preds, ignore_index=True)


def r2_table(P: pd.DataFrame, B: int = 1000) -> pd.DataFrame:
    rows = []
    for name in MODELS:
        a = P[(P.model == name) & ~P.with_care].set_index(["cik", "fy"])
        b = P[(P.model == name) & P.with_care].set_index(["cik", "fy"]).loc[a.index]
        den_mean = ((a.y - a.train_mean) ** 2).sum()
        den_zero = (a.y ** 2).sum()
        r2 = lambda x, den: 1 - ((x.y - x.yhat) ** 2).sum() / den
        diff = ((a.y - a.yhat) ** 2 - (b.y - b.yhat) ** 2)  # >0 means care helps
        firms = diff.index.get_level_values("cik")
        per_firm = diff.groupby(firms).sum()
        boots = np.array([per_firm.sample(len(per_firm), replace=True, random_state=int(rng.integers(1e9))).sum()
                          for _ in range(B)])
        rows.append(dict(model=name, r2_without=r2(a, den_mean), r2_with=r2(b, den_mean),
                         gain=diff.sum() / den_mean, p_boot=(boots <= 0).mean(),
                         r2_without_zero=r2(a, den_zero), r2_with_zero=r2(b, den_zero), n=len(a)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import sys
    d = load()
    if "wf" in sys.argv:
        P = walk_forward(d); P.to_parquet("outputs/tables/walkforward_predictions.parquet", index=False)
        T = r2_table(P); T.round(5).to_csv("outputs/tables/walkforward_r2.csv", index=False)
        print(T.round(4).to_string(index=False)); sys.exit()
    out = {}
    # A. DML: co-primary (combined care on growth and level), then secondary
    res = []
    for y, drop in [("y_prod", ()), ("y_level", ("labour_int",)), ("y_roa", ()), ("y_q", ())]:
        for m in ["care", "dependent_care", "time_flexibility", "wellbeing_contrast"]:
            r = dml(d, y, m, drop)
            res.append({k: v for k, v in r.items() if k not in ("rY", "rD", "frame")})
            if m == "care" and y in ("y_prod", "y_level"):
                f = r["frame"].assign(rY=r["rY"], rD=r["rD"])
                med = f.female_share.median()
                for lab, g in [("high_female", f[f.female_share > med]), ("low_female", f[f.female_share <= med])]:
                    th = (g.rY * g.rD).sum() / (g.rD ** 2).sum()
                    e = g.rY - th * g.rD
                    se = np.sqrt(((g.rD * e).groupby(g.cik).sum() ** 2).sum()) / (g.rD ** 2).sum()
                    res.append(dict(outcome=y, measure=f"care_{lab}", theta=th, se=se,
                                    p=2 * (1 - __import__("scipy.stats").stats.norm.cdf(abs(th / se))),
                                    n=len(g), firms=g.cik.nunique()))
    R = pd.DataFrame(res)
    prim = R[(R.measure == "care") & R.outcome.isin(["y_prod", "y_level"])]
    R.loc[prim.index, "p_holm"] = holm(prim.p.tolist())
    R.round(5).to_csv("outputs/tables/dml_main.csv", index=False)
    print(R.round(4).to_string(index=False))
    # B. Walk-forward
    P = walk_forward(d)
    P.to_parquet("outputs/tables/walkforward_predictions.parquet", index=False)
    T = r2_table(P)
    T.round(5).to_csv("outputs/tables/walkforward_r2.csv", index=False)
    print(T.round(4).to_string(index=False))
