"""Rebuild of the raw data from free public sources (only needed with REBUILD = True;
the processed files are in data/processed/). About 2 hours, mostly EDGAR downloads.
The SEC asks every client to identify itself: pass your name and email.
  A  sample: the 1,500 largest 10-K filers by fiscal 2019 revenue (SEC Financial Statement Data Sets)
  B  10-K filing lists, fiscal 2020-2025 (data.sec.gov submissions)
  C  each 10-K: Item 1 text and employee count (EDGAR archives)
  D  annual fundamentals (XBRL company facts)
  E  monthly prices (Yahoo Finance, adjusted for splits and dividends) and Fama-French factors
Usage: python -m src.data_pull "Your Name" you@example.com"""
import io
import os
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from supporting_files.sec_data import SecClient, build_universe, company_facts, get_submissions, process_filing, tenk_filings

D = "data/processed"
FY_MIN, FY_MAX, BATCH, WORKERS = 2020, 2025, 500, 6


def french(url: str) -> pd.DataFrame:
    import requests
    z = zipfile.ZipFile(io.BytesIO(requests.get(url, timeout=60).content))
    raw = z.read(z.namelist()[0]).decode("latin-1").splitlines()
    rows, header = [], None
    for ln in raw:
        parts = [p.strip() for p in ln.split(",")]
        if header is None and len(parts) > 1 and parts[0] == "" and any(c.isalpha() for c in parts[1]):
            header = ["ym"] + parts[1:]; continue
        if header and len(parts) == len(header) and parts[0].isdigit() and len(parts[0]) == 6:
            rows.append(parts)
        elif header and rows and not (parts[0].isdigit() and len(parts[0]) == 6):
            break
    return pd.DataFrame(rows, columns=header).apply(pd.to_numeric, errors="coerce")


def run(name: str, email: str) -> None:
    client = SecClient(name, email)
    os.makedirs(f"{D}/text", exist_ok=True)
    universe = build_universe(client, fiscal_year=2019, n_firms=1500)                       # A
    universe.to_parquet(f"{D}/universe_fy2019.parquet", index=False)

    def one(cik):                                                                           # B
        try:
            m, hist = get_submissions(client, int(cik), fy_min=FY_MIN)
            return m, tenk_filings(int(cik), hist, FY_MIN, FY_MAX)
        except Exception as e:
            return {"cik": int(cik), "error": str(e)[:200]}, pd.DataFrame()
    with ThreadPoolExecutor(WORKERS) as ex:
        res = list(ex.map(one, universe.cik))
    meta = pd.DataFrame([r[0] for r in res]); meta.to_parquet(f"{D}/firm_meta.parquet", index=False)
    filings = pd.concat([r[1] for r in res if len(r[1])], ignore_index=True)
    filings.to_parquet(f"{D}/filings_index.parquet", index=False)

    filings = filings.sort_values(["fy", "cik"]).reset_index(drop=True)                     # C
    for b in range(int(np.ceil(len(filings) / BATCH))):
        path = f"{D}/text/part_{b:03d}.parquet"
        if os.path.exists(path):
            continue
        recs = filings.iloc[b * BATCH:(b + 1) * BATCH].to_dict("records")
        with ThreadPoolExecutor(WORKERS) as ex:
            out = pd.DataFrame(list(ex.map(lambda r: process_filing(client, r), recs)))
        out.to_parquet(path, index=False, compression="zstd")
        print("filings batch", b + 1, flush=True)

    with ThreadPoolExecutor(WORKERS) as ex:                                                 # D
        parts = list(ex.map(lambda c: company_facts(client, int(c)), universe.cik))
    fund = pd.concat([p for p in parts if len(p)], ignore_index=True)
    fund["value"] = pd.to_numeric(fund.value, errors="coerce")
    fund.to_parquet(f"{D}/fundamentals_long.parquet", index=False, compression="zstd")

    import yfinance as yf                                                                   # E
    tick = meta.dropna(subset=["tickers"]).copy()
    tick["ticker"] = tick.tickers.str.split("|").str[0].str.replace(".", "-", regex=False)
    tick = tick[tick.ticker.str.len() > 0][["cik", "ticker"]]
    frames = []
    for i in range(0, len(tick), 200):
        tk = tick.ticker.iloc[i:i + 200].tolist()
        px = yf.download(tk, start="2019-12-01", end="2026-12-01", interval="1mo", auto_adjust=True,
                         progress=False, group_by="column", threads=True)
        close = px["Close"] if isinstance(px.columns, pd.MultiIndex) else px[["Close"]].rename(columns={"Close": tk[0]})
        frames.append(close.stack().rename("close").reset_index())
    prices = pd.concat(frames, ignore_index=True); prices.columns = ["date", "ticker", "close"]
    prices.merge(tick, on="ticker", how="left").to_parquet(f"{D}/prices_monthly.parquet", index=False)
    base = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    ff = french(base + "F-F_Research_Data_5_Factors_2x3_CSV.zip").merge(
        french(base + "F-F_Momentum_Factor_CSV.zip"), on="ym", how="left")
    ff.to_parquet(f"{D}/ff_factors_monthly.parquet", index=False)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
