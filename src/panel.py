"""Firm-year panel: outcomes, controls and a simple seed-count care score.

Fiscal years follow the Compustat convention (fiscal years ending January to
May belong to the previous calendar year). Text features come from the 10-K
for fiscal year t; outcomes are measured in fiscal year t+1.
"""
from __future__ import annotations

import glob
import json
import re

import numpy as np
import pandas as pd

REVENUE_TAGS = [
    "Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
    "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet",
    "RevenuesNetOfInterestExpense",
]


def fiscal_year(end) -> pd.Series:
    d = pd.to_datetime(end)
    return np.where(d.dt.month <= 5, d.dt.year - 1, d.dt.year)


def ff12(sic: int) -> str:
    """Fama-French 12-industry classification from a 4-digit SIC code."""
    s = int(sic)
    r = lambda a, b: a <= s <= b
    if any(r(*x) for x in [(100, 999), (2000, 2399), (2700, 2749), (2770, 2799), (3100, 3199), (3940, 3989)]):
        return "NoDur"
    if any(r(*x) for x in [(2500, 2519), (2590, 2599), (3630, 3659), (3710, 3711), (3714, 3714), (3716, 3716),
                           (3750, 3751), (3792, 3792), (3900, 3939), (3990, 3999)]):
        return "Durbl"
    if any(r(*x) for x in [(2520, 2589), (2600, 2699), (2750, 2769), (3000, 3099), (3200, 3569), (3580, 3629),
                           (3700, 3709), (3712, 3713), (3715, 3715), (3717, 3749), (3752, 3791), (3793, 3799),
                           (3830, 3839), (3860, 3899)]):
        return "Manuf"
    if r(1200, 1399) or r(2900, 2999):
        return "Enrgy"
    if r(2800, 2829) or r(2840, 2899):
        return "Chems"
    if any(r(*x) for x in [(3570, 3579), (3660, 3692), (3694, 3699), (3810, 3829), (7370, 7379)]):
        return "BusEq"
    if r(4800, 4899):
        return "Telcm"
    if r(4900, 4949):
        return "Utils"
    if r(5000, 5999) or r(7200, 7299) or r(7600, 7699):
        return "Shops"
    if r(2830, 2839) or r(3693, 3693) or r(3840, 3859) or r(8000, 8099):
        return "Hlth"
    if r(6000, 6999):
        return "Money"
    return "Other"


def load_text(root: str = "data/processed/text") -> pd.DataFrame:
    cols = ["cik", "fy", "accessionNumber", "filingDate", "hc_text", "hc_words", "hc_method", "employees"]
    return pd.concat(pd.read_parquet(f, columns=cols) for f in sorted(glob.glob(f"{root}/*.parquet")))


def wide_fundamentals(path: str = "data/processed/fundamentals_long.parquet") -> pd.DataFrame:
    f = pd.read_parquet(path)
    f = f[f.unit.isin(["USD", "shares", "pure", "employee"]) | f.tag.eq("EntityNumberOfEmployees")]
    f = f[f.tag != "EntityPublicFloat"].copy()
    f["fy"] = fiscal_year(f["end"])
    f = f.sort_values("filed").drop_duplicates(["cik", "tag", "fy"], keep="first")
    w = f.pivot_table(index=["cik", "fy"], columns="tag", values="value", aggfunc="first")
    rev = w.reindex(columns=REVENUE_TAGS)
    w["revenue"] = rev.max(axis=1)
    return w.reset_index()


def public_float(path: str = "data/processed/fundamentals_long.parquet",
                 index_path: str = "data/processed/filings_index.parquet") -> pd.DataFrame:
    """Public float reported on the cover page of the 10-K for fiscal year t."""
    f = pd.read_parquet(path)
    pf = f[f.tag == "EntityPublicFloat"][["cik", "accn", "value", "end"]]
    idx = pd.read_parquet(index_path)[["cik", "fy", "accessionNumber"]]
    m = pf.merge(idx, left_on=["cik", "accn"], right_on=["cik", "accessionNumber"])
    m = m.sort_values("end").drop_duplicates(["cik", "fy"], keep="last")
    return m[["cik", "fy"]].assign(public_float=m["value"].values)


def seed_patterns(seeds_path: str = "dictionaries/seeds.json") -> dict[str, re.Pattern]:
    s = json.load(open(seeds_path))
    out = {}
    for dim in ["dependent_care", "time_flexibility", "wellbeing_contrast"]:
        alts = []
        for w in s[dim]:
            parts = [re.escape(p) for p in w.split("_")]
            alts.append(r"[\s\-_]?".join(parts) if w in ("childcare", "eldercare") else r"[\s\-_]+".join(parts))
        alts = sorted(set(alts), key=len, reverse=True)
        out[dim] = re.compile(r"\b(?:" + "|".join(alts) + r")\b", re.I)
    out["dependent_care"] = re.compile(out["dependent_care"].pattern.replace(r"childcare", r"child[\s\-_]?care"), re.I)
    return out


def seed_counts(text: pd.DataFrame) -> pd.DataFrame:
    pats = seed_patterns()
    t = text["hc_text"].fillna("")
    words = text["hc_words"].replace(0, np.nan)
    out = text[["cik", "fy"]].copy()
    for dim, p in pats.items():
        out[f"seed_{dim}"] = t.str.count(p) / words * 1000
    out["seed_care"] = out["seed_dependent_care"] + out["seed_time_flexibility"]
    return out


def clean_employees(p: pd.DataFrame) -> pd.Series:
    """Set implausible parsed headcounts to missing (parse errors, not real changes).

    Rule 1: revenue per employee outside $10,000 to $20 million.
    Rule 2: headcount more than 3x away from the firm's median headcount (FY2020+)
    while revenue is within 1.5x of the firm's median revenue.
    """
    e = p["employees"].where(p["employees"] > 0)
    rev = p["revenue"].where(p["revenue"] > 0)
    rpe = rev / e
    e = e.where(~((rpe < 1e4) | (rpe > 2e7)))
    recent = p["fy"] >= 2020
    le, lr = np.log(e.where(recent)), np.log(rev.where(recent))
    med_e = le.groupby(p["cik"]).transform("median")
    med_r = lr.groupby(p["cik"]).transform("median")
    bad = ((le - med_e).abs() > np.log(3)) & ((lr - med_r).abs() < np.log(1.5))
    return e.where(~bad)


def build_panel() -> pd.DataFrame:
    text = load_text()
    text = text.sort_values("filingDate").drop_duplicates(["cik", "fy"], keep="first")
    w = wide_fundamentals()
    pf = public_float()
    uni = pd.read_parquet("data/processed/universe_fy2019.parquet")[["cik", "sic"]]

    p = w.merge(text.drop(columns=["hc_text"]), on=["cik", "fy"], how="outer")
    p = p.merge(pf, on=["cik", "fy"], how="left").merge(uni, on="cik", how="left")
    p["employees"] = p["employees"].fillna(p.get("EntityNumberOfEmployees"))
    p["employees"] = clean_employees(p)
    p["equity"] = p["StockholdersEquity"]
    p["liabilities"] = p["Liabilities"].fillna(p["Assets"] - p["equity"])
    p["debt"] = p["LongTermDebtNoncurrent"].fillna(p["LongTermDebt"])
    p["rd"] = p["ResearchAndDevelopmentExpense"]

    pos = lambda s: s.where(s > 0)
    p["log_assets"] = np.log(pos(p["Assets"]))
    p["log_emp"] = np.log(pos(p["employees"]))
    p["log_rev_emp"] = np.log(pos(p["revenue"]) / pos(p["employees"]))
    p["roa"] = p["OperatingIncomeLoss"] / pos(p["Assets"])
    p["leverage"] = p["liabilities"] / pos(p["Assets"])
    p["rd_int"] = (p["rd"] / pos(p["revenue"]))
    p["rd_missing"] = p["rd_int"].isna().astype(int)
    p["rd_int"] = p["rd_int"].fillna(0)
    p["q"] = (p["public_float"] + p["Assets"] - p["equity"]) / pos(p["Assets"])
    p["log_q"] = np.log(pos(p["q"]))
    p["labour_int"] = p["employees"] / pos(p["Assets"]) * 1e6
    p["ff12"] = p["sic"].dropna().astype(int).map(ff12).reindex(p.index)
    p["fin_util"] = p["sic"].between(6000, 6999) | p["sic"].between(4900, 4999)
    from .female_share import female_share
    p["female_share"] = p["sic"].dropna().astype(int).map(female_share).reindex(p.index)
    p["care_industry"] = p["sic"].isin([8351, 8082, 8361])

    p = p.sort_values(["cik", "fy"])
    g = p.groupby("cik")
    nxt = lambda c: g[c].shift(-1).where(g["fy"].shift(-1) == p["fy"] + 1)
    prv = lambda c: g[c].shift(1).where(g["fy"].shift(1) == p["fy"] - 1)
    p["sales_growth"] = np.log(pos(p["revenue"])) - np.log(pos(prv("revenue")))
    p["y_prod"] = nxt("log_rev_emp") - p["log_rev_emp"]
    p["y_roa"] = nxt("roa")
    p["y_q"] = nxt("log_q") - p["log_q"]

    sc = seed_counts(text[["cik", "fy", "hc_text", "hc_words"]])
    p = p.merge(sc, on=["cik", "fy"], how="left")
    keep = ["cik", "fy", "sic", "ff12", "fin_util", "hc_words", "hc_method", "employees", "revenue",
            "log_assets", "log_emp", "log_rev_emp", "roa", "leverage", "rd_int", "rd_missing", "q", "log_q",
            "labour_int", "female_share", "care_industry", "sales_growth", "y_prod", "y_roa", "y_q"] + [c for c in sc.columns if c.startswith("seed_")]
    return p[keep]


if __name__ == "__main__":
    panel = build_panel()
    panel.to_parquet("data/processed/panel.parquet", index=False)
    print(panel.describe().T.round(3).to_string())
