"""Analysis datasets (Section 2.1). Builds variables only; no AI-outcome relationship is estimated here.
Panel: FY2020-24 firm-years, non-financial, excluding AI producers (SIC 357, 367, 737).
Outcome y_sales = log revenue t+1 - log revenue t. Cross-section: FY2021 scores, cumulative price return
from end-Nov 2022 to end-Nov 2026 (or the last month with a price, for firms that stop trading)."""
import numpy as np, pandas as pd

PRODUCERS = {357, 367, 737}
def producer(sic): return (pd.to_numeric(sic, errors="coerce").fillna(0).astype(int) // 10).isin(PRODUCERS)

def scores():
    s = pd.read_parquet("data/processed/scores.parquet")
    s = s.pivot_table(index=["cik", "fy"], columns="variant", values=["ai_tfidf", "digital_tfidf", "ai_count", "digital_count", "length"])
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    return s.reset_index().rename(columns={"length_main": "item1_len"})

def panel(producers=False):
    p = pd.read_parquet("data/processed/panel.parquet").sort_values(["cik", "fy"])
    p["log_rev"] = np.log(p.revenue.where(p.revenue > 0))
    nxt = p[["cik", "fy", "log_rev", "log_emp", "log_rev_emp", "roa"]].copy(); nxt["fy"] -= 1
    p = p.merge(nxt, on=["cik", "fy"], how="left", suffixes=("", "_next"))
    p["y_sales"] = p.log_rev_next - p.log_rev
    p["y_emp"] = p.log_emp_next - p.log_emp
    p["y_rev_emp"] = p.log_rev_emp_next - p.log_rev_emp
    p["y_roa"] = p.roa_next
    p["sic2"] = pd.to_numeric(p.sic, errors="coerce").fillna(0).astype(int) // 100
    p = p.merge(scores(), on=["cik", "fy"], how="inner")
    p = p[p.fy.between(2020, 2024) & ~p.fin_util & (producers | ~producer(p.sic))]
    p["log_item1_len"] = np.log(p.item1_len); p["producer"] = producer(p.sic)
    return p

def xsec(producers=False, end=202611):
    px = pd.read_parquet("data/processed/prices_monthly.parquet")
    px["ym"] = px.date.dt.year * 100 + px.date.dt.month
    px = px.sort_values(["cik", "ticker", "date"]).groupby(["cik", "ym"]).close.last().unstack()
    ret = px.pct_change(axis=1, fill_method=None)
    start = px[202211]
    after = px.loc[:, [c for c in px.columns if 202212 <= c <= end]]
    last = after.ffill(axis=1).iloc[:, -1]
    out = pd.DataFrame({"ret_post": last / start - 1,
                        "months_traded": after.notna().sum(axis=1),
                        "ret_past12": px[202211] / px[202111] - 1})
    ff = pd.read_parquet("data/processed/ff_factors_monthly.parquet").set_index("ym")
    mkt = (ff["Mkt-RF"] + ff["RF"]) / 100
    cols = [c for c in ret.columns if 202001 <= c <= 202211]
    m = mkt.reindex(cols)
    def beta(r):
        r = r[cols]; ok = r.notna() & m.notna()
        return np.cov(r[ok], m[ok])[0, 1] / m[ok].var() if ok.sum() >= 24 else np.nan
    out["beta"] = ret.apply(beta, axis=1)
    out = out.reset_index()
    p = pd.read_parquet("data/processed/panel.parquet")
    p21 = p[p.fy == 2021][["cik", "sic", "fin_util", "log_assets", "log_q", "roa", "leverage", "rd_int", "rd_missing", "sales_growth"]]
    x = p21.merge(out, on="cik").merge(scores().query("fy == 2021"), on="cik")
    x = x[~x.fin_util & (producers | ~producer(x.sic)) & x.ret_post.notna()]
    x["producer"] = producer(x.sic)
    x["sic2"] = pd.to_numeric(x.sic, errors="coerce").fillna(0).astype(int) // 100
    x["log_item1_len"] = np.log(x.item1_len)
    return x

def run():
    p = panel(); p.to_parquet("data/processed/analysis_panel.parquet")
    x = xsec(); x.to_parquet("data/processed/analysis_xsec.parquet")
    return p, x


if __name__ == "__main__":
    p = panel(); p.to_parquet("data/processed/analysis_panel.parquet")
    x = xsec(); x.to_parquet("data/processed/analysis_xsec.parquet")
    print("panel", len(p), p.cik.nunique(), p.y_sales.notna().sum(), p.groupby("fy").size().to_dict())
    print("xsec", len(x), "AI>0", (x.ai_count_main > 0).sum(), "stopped trading early", (x.months_traded < 48).sum())
