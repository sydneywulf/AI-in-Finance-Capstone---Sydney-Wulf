"""MDE for the level outcome (log revenue per employee in t+1), same method as mde.py.
Controls exclude current productivity (otherwise the level test becomes the growth test)."""
import numpy as np, pandas as pd
exec(open("analysis/mde.py").read().split("out = {}")[0])  # reuse data prep and helpers
p = p.sort_values(["cik", "fy"]); g = p.groupby("cik")
full = pd.read_parquet("data/processed/panel.parquet").set_index(["cik", "fy"])["log_rev_emp"]
p["y_level"] = [full.get((c, f + 1), np.nan) for c, f in zip(p.cik, p.fy)]
p["y_level"] = wins(p["y_level"], p.fy)
p["sic2"] = (p.sic // 100).astype(float)
ctrl_l = [c for c in ctrl if c not in ("labour_int",)]  # labour intensity = employees/assets, mechanically tied to the level
res = {}
for label, extra in [("FF12 industry", None), ("2-digit SIC industry", "sic2")]:
    Xl = pd.concat([p[ctrl_l], pd.get_dummies(p.ff12, prefix="ind", dtype=float), pd.get_dummies(p.fy, prefix="yr", dtype=float)]
                   + ([p[[extra]]] if extra else []), axis=1)
    D = p.groupby("fy")["seed_care"].transform(lambda x: (x - x.mean()) / x.std())
    rD = crossfit_resid(D, Xl, p.cik)
    y = p["y_level"]; ok = y.notna() & rD.notna()
    rY = crossfit_resid(y.where(ok), Xl, p.cik)
    n = int(rY.notna().sum()); firms = p.loc[rY.notna(), "cik"].nunique(); m = n / firms
    sY, sD = rY.std(), rD[rY.notna()].std()
    rhoY, rhoD = within_corr(rY, p.cik), within_corr(rD.where(rY.notna()), p.cik)
    deff = 1 + (m - 1) * max(rhoY, 0) * max(rhoD, 0); se = sY / (np.sqrt(n) * sD) * np.sqrt(deff)
    res[label] = dict(n=n, firms=firms, sd_level=round(y[ok].std(), 3), sd_level_resid=round(sY, 3), controls_r2=round(1 - sY**2 / y[ok].var(), 3),
                      sd_care_resid=round(sD, 3), rho_y=round(rhoY, 3), rho_d=round(rhoD, 3), design_effect=round(deff, 2), mde_log_points=round(2.8 * se, 4))
r = pd.DataFrame(res).T; print(r.to_string()); r.to_csv("outputs/tables/mde_level.csv")
