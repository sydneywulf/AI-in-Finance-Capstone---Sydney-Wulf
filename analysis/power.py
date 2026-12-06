"""Minimum detectable effect (Section 2.5, Table 2), computed before any outcome test and
WITHOUT estimating the AI-outcome relationship: only the residual noise of each outcome after
the controls, the residual variation of the AI score, the sample size and within-firm
correlation. MDE = 2.8 x SE (5% two-sided, 80% power); Holm-adjusted for the first test: 3.08 x SE."""
import numpy as np
import pandas as pd

from analysis.common import crossfit_resid, within_corr, wins


def design(d, ctrl):
    return pd.concat([d[ctrl], pd.get_dummies(d.sic2, prefix="sic", dtype=float),
                      pd.get_dummies(d.fy, prefix="yr", dtype=float) if d.fy.nunique() > 1 else None], axis=1)

def mde(d, yname, ctrl, label, firm_cluster=True):
    d = d.copy()
    for c in ctrl + [yname]:
        d[c] = wins(d[c], d.fy)
    d["D"] = wins(d.ai_tfidf_main, d.fy); d["D"] = d.groupby("fy").D.transform(lambda x: (x - x.mean()) / x.std())
    X = design(d, ctrl)
    rD = crossfit_resid(d.D, X, d.cik)
    rY = crossfit_resid(d[yname].where(rD.notna()), X, d.cik)
    ok = rY.notna() & rD.notna(); n = int(ok.sum()); firms = d.loc[ok, "cik"].nunique(); m = n / firms
    sY, sD = rY[ok].std(), rD[ok].std()
    rho = max(within_corr(rY.where(ok), d.cik), 0) * max(within_corr(rD.where(ok), d.cik), 0) if m > 1 else 0
    deff = 1 + (m - 1) * rho; se = sY / (np.sqrt(n) * sD) * np.sqrt(deff)
    return dict(test=label, outcome=yname, n=n, firms=firms, sd_y_resid=round(sY, 4), sd_ai_resid=round(sD, 3),
                design_effect=round(deff, 2), se=round(se, 4), mde=round(2.8 * se, 4), mde_holm=round(3.08 * se, 4),
                mde_per_year_approx=round(2.8 * se * np.sqrt(5), 4) if label.startswith("panel") else None)

def run():
    p = pd.read_parquet("data/processed/analysis_panel.parquet")
    x = pd.read_parquet("data/processed/analysis_xsec.parquet"); x["fy"] = 2021
    pc = ["log_assets", "log_emp", "roa", "leverage", "rd_int", "rd_missing", "log_q", "sales_growth", "log_rev_emp",
          "digital_tfidf_main", "log_item1_len"]
    xc = ["log_assets", "log_q", "ret_past12", "beta", "roa", "leverage", "rd_int", "rd_missing", "digital_tfidf_main", "log_item1_len"]
    rows = [mde(p, "y_sales", pc, "panel (co-primary)"), mde(x, "ret_post", xc, "cross-section (co-primary)")]
    for y in ["y_rev_emp", "y_emp", "y_roa"]:
        rows.append(mde(p, y, pc, "panel (secondary)"))
    r = pd.DataFrame(rows); r.to_csv("outputs/tables/mde.csv", index=False)
    return r


if __name__ == "__main__":
    print(run().to_string())
