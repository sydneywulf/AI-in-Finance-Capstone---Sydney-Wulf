"""Tables in the format of the manuscript, built from the files in outputs/tables/."""
import pandas as pd

T = "outputs/tables"


def table1():
    s = pd.read_csv(f"{T}/validation_audit_shares.csv").set_index("group")
    a = pd.read_csv(f"{T}/validation_agreement.csv", index_col=0)
    lab = pd.read_csv(f"{T}/validation_labelling.csv").set_index("dimension")
    top = pd.DataFrame({"Seed-matched": s.loc["seed"], "Model-added only": s.loc["expansion"],
                        "Digital only": s.loc["digital"], "Zero AI score": s.loc["missed"]}).T
    top = top.rename(columns={"sentences": "Sentences coded", "own_ai_share": "Describe the firm's own AI"})
    top["Describe the firm's own AI"] = (top["Describe the firm's own AI"] * 100).round(0).astype(int).astype(str) + "%"
    rows = [("Dictionary size labels, AI (48 words)", lab.loc["ai", "kappa"], lab.loc["ai", "agreement"]),
            ("Dictionary size labels, digital (48 words)", lab.loc["digital", "kappa"], lab.loc["digital", "agreement"])]
    names = {"audit AI, original codes": "Audit: AI or not (124 sentences)", "audit C/V, human raters": "Audit: concrete or vague, human raters",
             "rule 1 vs reconciled audit codes": "Specificity rule 1 against human codes (44)",
             "fresh sample, human raters": "Fresh sample (40): human raters", "rule 2 vs researcher": "Fresh sample (40): rule 2 against researcher"}
    rows += [(names[k], a.loc[k, "kappa"], a.loc[k, "agreement"]) for k in names]
    bot = pd.DataFrame(rows, columns=["Agreement between raters", "Cohen's kappa", "Agreement"]).set_index("Agreement between raters")
    bot["Cohen's kappa"] = bot["Cohen's kappa"].round(2); bot["Agreement"] = (bot["Agreement"] * 100).round(0).astype(int).astype(str) + "%"
    return top, bot


def table2():
    m = pd.read_csv(f"{T}/dml_main.csv"); mde = pd.read_csv(f"{T}/mde.csv").set_index("outcome").mde
    by = pd.read_csv(f"{T}/dml_by_year.csv")
    names = {"y_sales": "Sales growth, t to t+1 (pp)", "ret_post": "Cumulative return, Dec 2022 - Nov 2026 (pp)",
             "y_rev_emp": "Sales per employee growth (pp)", "y_emp": "Employment growth (pp)",
             "y_roa": "Return on assets, t+1 (pp)", "d_log_q": "Change in log Q, FY2022-25 (%)"}
    rows = []
    for _, r in m.iterrows():
        rows.append([names[r.outcome], r.theta * 100, r.se * 100, r.p, r.get("p_holm"), mde.get(r.outcome, float("nan")) * 100, int(r.n)])
    lab = {"pre (FY2020-21)": "Before ChatGPT (FY2020-21)", "post (FY2022-24)": "After ChatGPT (FY2022-24)", "post - pre": "Difference"}
    for g in ["pre (FY2020-21)", "post (FY2022-24)", "post - pre"]:
        r = by[by.group == g].iloc[0]
        rows.append([lab[g], r.theta * 100, r.se * 100, r.p, None, None, None if pd.isna(r.n) else int(r.n)])
    out = pd.DataFrame(rows, columns=["Outcome", "theta", "(SE)", "p", "Holm p", "MDE", "N"]).set_index("Outcome")
    out = out.round({"theta": 2, "(SE)": 2, "p": 2, "Holm p": 2, "MDE": 2})
    out["(SE)"] = "(" + out["(SE)"].map("{:.2f}".format) + ")"
    out["N"] = out["N"].map(lambda v: "" if pd.isna(v) else f"{int(v):,}")
    return out.astype(object).where(out.notna(), "")


def table3():
    w = pd.read_csv(f"{T}/walkforward_r2.csv")
    return w[["model", "r2_without_ai", "r2_with_ai", "gain", "p_boot"]].rename(columns={
        "model": "Model", "r2_without_ai": "R2 without AI", "r2_with_ai": "R2 with AI", "gain": "Gain", "p_boot": "Bootstrap p"}).set_index("Model").round(3)


def table4():
    p = pd.read_csv(f"{T}/portfolio.csv"); g = p[p.costs == "gross"].set_index("weights"); n = p[p.costs == "net"].set_index("weights")
    rows = {"Annual return, gross": g.ann_return * 100, "Annual return, net of 25 bp costs": n.ann_return * 100,
            "Sharpe ratio, gross": g.sharpe, "Maximum drawdown (%)": g.max_drawdown * 100, "Turnover per year (%)": g.turnover * 100,
            "Monthly alpha, FF5 + momentum (%)": g.alpha_monthly * 100, "(t-statistic)": g.alpha_t}
    return pd.DataFrame(rows).T.rename(columns={"ew": "Equal-weighted", "vw": "Value-weighted"}).round(2)


def annex_e():
    r = pd.read_csv(f"{T}/robustness.csv")
    r["test"] = r.spec.str.split(" \\| ").str[0]; r["variation"] = r.spec.str.split(" \\| ").str[1]
    r["estimate"] = (r.theta * 100).round(2).astype(str) + " (" + (r.se * 100).round(2).astype(str) + ")"
    order = ["main", "AI producers added", "no digital control", "excluding FY2020", "SIC2 x year controls",
             "exact matching", "seedonly matching", "return to Dec 2023"]
    t = r.pivot(index="variation", columns="test", values="estimate").reindex(order).rename(
        columns={"panel": "Sales growth", "returns": "Cumulative return"})
    e = pd.read_csv(f"{T}/exploratory_ai_mention.csv")
    e["estimate"] = e.diff_pp.round(1).astype(str) + " (p = " + e.p.round(2).astype(str) + ")"
    e = e.pivot(index="sample", columns="controls", values="estimate")[["no controls", "industry", "industry, digital, beta, momentum, size"]]
    return t.fillna(""), e
