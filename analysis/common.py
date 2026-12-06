"""Shared estimation tools: winsorising, cross-fitted gradient boosting (double machine
learning), Holm adjustment, walk-forward models and out-of-sample R2."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, LinearRegression
from sklearn.model_selection import GridSearchCV, GroupKFold

SEED = 42
rng = np.random.default_rng(SEED)


def winsor_z(s: pd.Series, by: pd.Series, z: bool = True) -> pd.Series:
    lo = s.groupby(by).transform(lambda x: x.quantile(.01))
    hi = s.groupby(by).transform(lambda x: x.quantile(.99))
    s = s.clip(lo, hi)
    if not z:
        return s
    return (s - s.groupby(by).transform("mean")) / s.groupby(by).transform("std")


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


def holm(ps: list[float]) -> list[float]:
    order = np.argsort(ps)
    adj, running = [0.0] * len(ps), 0.0
    for k, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = running
    return adj


def rank_transform(df: pd.DataFrame, cols: list[str], by: pd.Series) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for c in cols:
        r = df[c].groupby(by).rank(pct=True)
        out[c] = (2 * r - 1).fillna(0.0)
        out[c + "_na"] = df[c].isna().astype(float)
    return out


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


def r2_table(P: pd.DataFrame, B: int = 1000) -> pd.DataFrame:
    rows = []
    for name in MODELS:
        a = P[(P.model == name) & ~P.with_ai].set_index(["cik", "fy"])
        b = P[(P.model == name) & P.with_ai].set_index(["cik", "fy"]).loc[a.index]
        den_mean = ((a.y - a.train_mean) ** 2).sum()
        den_zero = (a.y ** 2).sum()
        r2 = lambda x, den: 1 - ((x.y - x.yhat) ** 2).sum() / den
        diff = ((a.y - a.yhat) ** 2 - (b.y - b.yhat) ** 2)  # >0 means AI helps
        firms = diff.index.get_level_values("cik")
        per_firm = diff.groupby(firms).sum()
        boots = np.array([per_firm.sample(len(per_firm), replace=True, random_state=int(rng.integers(1e9))).sum()
                          for _ in range(B)])
        rows.append(dict(model=name, r2_without=r2(a, den_mean), r2_with=r2(b, den_mean),
                         gain=diff.sum() / den_mean, p_boot=(boots <= 0).mean(),
                         r2_without_zero=r2(a, den_zero), r2_with_zero=r2(b, den_zero), n=len(a)))
    return pd.DataFrame(rows)


def wins(s, g):  # winsorize at 1/99 within year
    lo = s.groupby(g).transform(lambda x: x.quantile(.01)); hi = s.groupby(g).transform(lambda x: x.quantile(.99))
    return s.clip(lo, hi)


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
