"""Robustness (Section 3.4, Annex E): pre-specified variations of the two co-primary tests,
and the exploratory (not pre-specified) any-AI-mention comparison of returns."""
import pandas as pd
import statsmodels.formula.api as smf

from analysis.build_data import panel, xsec
from analysis.dml import PC, XC, dml


def run():
    P, X = panel(), xsec(); PP, XP = panel(producers=True), xsec(producers=True); X23 = xsec(end=202312)
    rows = []

    def add(name, r):
        rows.append(dict(spec=name, **r))
    for nm, d, ctrl in [("main", P, PC), ("AI producers added", PP, PC),
                        ("no digital control", P, [c for c in PC if c != "digital"]), ("excluding FY2020", P[P.fy > 2020], PC)]:
        add("panel | " + nm, dml(d, "y_sales", ctrl, nm)[0])
    add("panel | SIC2 x year controls", dml(P, "y_sales", PC, "sicyear", sic_year=True)[0])
    for v in ["exact", "seedonly"]:
        d = P.copy(); d["ai_tfidf_main"] = d[f"ai_tfidf_{v}"]; add(f"panel | {v} matching", dml(d, "y_sales", PC, v)[0])
    for nm, d, ctrl in [("main", X, XC), ("AI producers added", XP, XC),
                        ("no digital control", X, [c for c in XC if c != "digital"]), ("return to Dec 2023", X23, XC)]:
        add("returns | " + nm, dml(d, "ret_post", ctrl, nm)[0])
    for v in ["exact", "seedonly"]:
        d = X.copy(); d["ai_tfidf_main"] = d[f"ai_tfidf_{v}"]; add(f"returns | {v} matching", dml(d, "ret_post", XC, v)[0])
    R = pd.DataFrame(rows); R.to_csv("outputs/tables/robustness.csv", index=False)

    ex = []   # exploratory: OLS of winsorised cumulative return on an any-AI-mention dummy (HC1 errors)
    for prod in (False, True):
        x = xsec(producers=prod); x["r"] = x.ret_post.clip(*x.ret_post.quantile([.01, .99])); x["ai"] = (x.ai_count_main > 0).astype(int)
        for lab, f in [("no controls", "r ~ ai"), ("industry", "r ~ ai + C(sic2)"),
                       ("industry, digital, beta, momentum, size", "r ~ ai + C(sic2) + digital_tfidf_main + beta + ret_past12 + log_assets")]:
            m = smf.ols(f, x).fit(cov_type="HC1")
            ex.append(dict(sample="including producers" if prod else "excluding producers", n=int(m.nobs), controls=lab,
                           diff_pp=m.params["ai"] * 100, p=m.pvalues["ai"]))
    E = pd.DataFrame(ex); E.to_csv("outputs/tables/exploratory_ai_mention.csv", index=False)
    return R, E


if __name__ == "__main__":
    R, E = run(); print(R.round(4).to_string()); print(E.round(3).to_string())
