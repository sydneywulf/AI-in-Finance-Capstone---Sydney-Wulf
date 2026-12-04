"""Builds notebooks/02_data_pull.ipynb."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

nb.cells = [
md("""# 02 · Data pull: filings, fundamentals, prices and factors

Downloads every dataset the project needs and saves it to the repository, so the analysis notebook never needs to contact the SEC again.

| Step | What | Source | Time |
| --- | --- | --- | --- |
| A | Firm metadata and 10-K filing lists for the 1,500 firms | SEC submissions | about 5 min |
| B | Each 10-K for FY2020–FY2025: Item 1, human capital section, employee count | EDGAR filings | about 60–90 min |
| C | Annual fundamentals (revenue, operating income, assets, liabilities, shares) | SEC XBRL company facts | about 10 min |
| D | Monthly stock prices and Fama-French factors | Yahoo Finance, Kenneth French library | about 5 min |

**Resumable.** Step B saves and pushes each batch of 500 filings as soon as it is done. If Colab disconnects, run all cells again: finished batches are skipped.

**Before running:** the `GITHUB_TOKEN` secret must be set (as for the pilot), and fill in your name and email below. Keep this tab open and the computer awake while it runs."""),

code("""# ---- Fill in ----
SEC_NAME  = ""   # your full name
SEC_EMAIL = ""   # your email address
# -----------------
REPO = "sydneywulf/AI-in-Finance-Capstone---Sydney-Wulf"
FY_MIN, FY_MAX = 2020, 2025       # human capital disclosure is mandatory from FY2020
BATCH = 500                       # filings per saved batch
WORKERS = 6                       # parallel downloads (the client keeps the total below 8 requests per second)
assert SEC_NAME and "@" in SEC_EMAIL, "Fill in SEC_NAME and SEC_EMAIL first."
"""),

code("""import os, subprocess, sys
try:
    from google.colab import userdata
    TOKEN = userdata.get("GITHUB_TOKEN")
except Exception:
    TOKEN = os.environ.get("GITHUB_TOKEN", "")
assert TOKEN, "Add GITHUB_TOKEN as a Colab secret first."

def run(cmd, cwd="repo"):
    r = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True)
    out = (r.stdout + r.stderr).replace(TOKEN, "***")
    if r.returncode != 0:
        raise RuntimeError(out)
    return out

if not os.path.exists("repo"):
    run(f"git clone https://x-access-token:{TOKEN}@github.com/{REPO}.git repo", cwd=None)
run(f'git config user.email "{SEC_EMAIL}"'); run(f'git config user.name "{SEC_NAME}"')
run("git pull")
sys.path.insert(0, "repo/src")

def push(paths, message):
    run("git add " + " ".join(paths))
    if "nothing to commit" in subprocess.run("git status", shell=True, cwd="repo", capture_output=True, text=True).stdout:
        return
    run(f'git commit -m "{message}"')
    for attempt in range(3):
        try:
            run("git pull --rebase"); run("git push"); return
        except RuntimeError as e:
            print("push retry", attempt + 1, str(e)[:200])
    raise RuntimeError("push failed three times")
print("Repository ready.")
"""),

code("""import json, time, glob, io, zipfile
import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
import importlib, sec_data
importlib.reload(sec_data)
from sec_data import SecClient, get_submissions, tenk_filings, process_filing, company_facts
client = SecClient(SEC_NAME, SEC_EMAIL)
D = "repo/data/processed"
os.makedirs(f"{D}/text", exist_ok=True)
universe = pd.read_parquet(f"{D}/universe_fy2019.parquet")
print(len(universe), "firms in the universe")
"""),

md("""## A. Firm metadata and filing lists"""),

code("""if os.path.exists(f"{D}/filings_index.parquet"):
    filings = pd.read_parquet(f"{D}/filings_index.parquet"); meta = pd.read_parquet(f"{D}/firm_meta.parquet")
    print("Loaded existing filing index.")
else:
    def one(cik):
        try:
            m, hist = get_submissions(client, int(cik), fy_min=FY_MIN)
            return m, tenk_filings(int(cik), hist, FY_MIN, FY_MAX)
        except Exception as e:
            return {"cik": int(cik), "error": str(e)[:200]}, pd.DataFrame()
    t0 = time.time()
    with ThreadPoolExecutor(WORKERS) as ex:
        res = list(ex.map(one, universe["cik"]))
    meta = pd.DataFrame([r[0] for r in res])
    filings = pd.concat([r[1] for r in res if len(r[1])], ignore_index=True)
    meta.to_parquet(f"{D}/firm_meta.parquet", index=False)
    filings.to_parquet(f"{D}/filings_index.parquet", index=False)
    push([f"data/processed/firm_meta.parquet", f"data/processed/filings_index.parquet"], "Data A: firm metadata and 10-K filing index")
    print(f"{time.time()-t0:.0f} s")
print(f"{len(filings):,} 10-K filings, {filings['cik'].nunique():,} firms")
print(filings.groupby("fy").size().to_string())
"""),

md("""## B. Download and parse every 10-K (resumable)"""),

code("""filings = filings.sort_values(["fy", "cik"]).reset_index(drop=True)
n_batches = int(np.ceil(len(filings) / BATCH))
t_start = time.time()
for b in range(n_batches):
    path = f"{D}/text/part_{b:03d}.parquet"
    if os.path.exists(path):
        continue
    recs = filings.iloc[b * BATCH:(b + 1) * BATCH].to_dict("records")
    t0 = time.time()
    with ThreadPoolExecutor(WORKERS) as ex:
        out = pd.DataFrame(list(ex.map(lambda r: process_filing(client, r), recs)))
    out.to_parquet(path, index=False, compression="zstd")
    push([f"data/processed/text/part_{b:03d}.parquet"], f"Data B: filings batch {b+1}/{n_batches}")
    ok = out["ok"].mean(); hc = (out["hc_method"] == "heading").mean() if "hc_method" in out else 0
    print(f"batch {b+1}/{n_batches}: {time.time()-t0:.0f} s, ok {ok:.0%}, HC heading {hc:.0%}, "
          f"elapsed {(time.time()-t_start)/60:.0f} min, {os.path.getsize(path)/1e6:.1f} MB")
print("All batches done.")
"""),

md("""## C. Fundamentals from XBRL company facts"""),

code("""if not os.path.exists(f"{D}/fundamentals_long.parquet"):
    t0 = time.time()
    with ThreadPoolExecutor(WORKERS) as ex:
        parts = list(ex.map(lambda c: company_facts(client, int(c)), universe["cik"]))
    fund = pd.concat([p for p in parts if len(p)], ignore_index=True)
    fund["value"] = pd.to_numeric(fund["value"], errors="coerce")
    fund.to_parquet(f"{D}/fundamentals_long.parquet", index=False, compression="zstd")
    push(["data/processed/fundamentals_long.parquet"], "Data C: XBRL fundamentals")
    print(f"{len(fund):,} facts for {fund['cik'].nunique():,} firms in {time.time()-t0:.0f} s")
else:
    print("Fundamentals already saved.")
"""),

md("""## D. Monthly prices (Yahoo Finance) and Fama-French factors

Tickers come from the SEC's current company records, so firms delisted before today have no ticker and no prices; the analysis reports how many are missing."""),

code("""!pip -q install yfinance
import yfinance as yf
if not os.path.exists(f"{D}/prices_monthly.parquet"):
    tick = meta.dropna(subset=["tickers"]).copy()
    tick["ticker"] = tick["tickers"].str.split("|").str[0].str.replace(".", "-", regex=False)
    tick = tick[tick["ticker"].str.len() > 0][["cik", "ticker"]]
    frames = []
    for i in range(0, len(tick), 200):
        tk = tick["ticker"].iloc[i:i + 200].tolist()
        px = yf.download(tk, start="2019-12-01", end="2026-12-01", interval="1mo",
                         auto_adjust=True, progress=False, group_by="column", threads=True)
        close = px["Close"] if isinstance(px.columns, pd.MultiIndex) else px[["Close"]].rename(columns={"Close": tk[0]})
        frames.append(close.stack().rename("close").reset_index().rename(columns={"level_1": "ticker", "Ticker": "ticker"}))
    prices = pd.concat(frames, ignore_index=True)
    prices.columns = ["date", "ticker", "close"]
    prices = prices.merge(tick, on="ticker", how="left")
    prices.to_parquet(f"{D}/prices_monthly.parquet", index=False)
    print(f"prices for {prices['ticker'].nunique():,} of {len(tick):,} tickers")

def french(url):
    import requests
    z = zipfile.ZipFile(io.BytesIO(requests.get(url, timeout=60).content))
    raw = z.read(z.namelist()[0]).decode("latin-1").splitlines()
    rows, header = [], None
    for ln in raw:
        parts = [p.strip() for p in ln.split(",")]
        if header is None and len(parts) > 1 and parts[0] == "" and any(c.isalpha() for c in parts[1]):
            header = ["ym"] + parts[1:]
            continue
        if header and len(parts) == len(header) and parts[0].isdigit() and len(parts[0]) == 6:
            rows.append(parts)
        elif header and rows and not (parts[0].isdigit() and len(parts[0]) == 6):
            break  # end of the monthly block (annual block follows)
    df = pd.DataFrame(rows, columns=header)
    return df.apply(pd.to_numeric, errors="coerce")

if not os.path.exists(f"{D}/ff_factors_monthly.parquet"):
    base = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    ff5 = french(base + "F-F_Research_Data_5_Factors_2x3_CSV.zip")
    mom = french(base + "F-F_Momentum_Factor_CSV.zip")
    ff = ff5.merge(mom, on="ym", how="left")
    ff.to_parquet(f"{D}/ff_factors_monthly.parquet", index=False)
    print(ff.tail(3))
push(["data/processed/prices_monthly.parquet", "data/processed/ff_factors_monthly.parquet"], "Data D: prices and factors")
"""),

md("""## Summary"""),

code("""txt = pd.concat([pd.read_parquet(p, columns=["cik", "fy", "ok", "item1_found", "hc_method", "hc_words", "employees", "seconds"])
                 for p in sorted(glob.glob(f"{D}/text/part_*.parquet"))])
summary = {
    "filings": int(len(txt)), "downloaded": int(txt["ok"].sum()), "firms": int(txt["cik"].nunique()),
    "item1_found": round(float(txt["item1_found"].mean()), 3),
    "hc_heading": round(float((txt["hc_method"] == "heading").mean()), 3),
    "employees_parsed": round(float(txt["employees"].notna().mean()), 3),
    "hc_words_median": int(txt["hc_words"].median()),
    "requests": client.n_requests, "request_errors": client.n_errors,
}
print(json.dumps(summary, indent=2))
with open(f"{D}/data_pull_summary.json", "w") as fh:
    json.dump(summary, fh, indent=2)
push([f"data/processed/data_pull_summary.json"], "Data: summary")
print("Done. Tell Claude the data pull is finished.")
"""),
]
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3"}
nbf.write(nb, "notebooks/02_data_pull.ipynb")
print("written")
