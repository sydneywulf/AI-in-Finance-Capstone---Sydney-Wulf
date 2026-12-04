"""Builds notebooks/01_pilot.ipynb (kept as a script so the notebook is easy to regenerate)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

nb.cells = [
md("""# 01 · Pilot: can we get the data?

**Purpose.** Before downloading thousands of filings, this notebook tests the data pipeline on 50 firms:

1. Build the sample universe: the 1,500 largest 10-K filers by FY2019 revenue (SEC Financial Statement Data Sets).
2. Draw 50 of them (10 per revenue quintile) and download their 10-Ks for FY2019 to FY2025.
3. Measure: how often Item 1 and the human capital section are found, how often the employee count can be parsed, how long each filing takes, and how often care-related words appear (including in FY2019, before the disclosure rule, for the optional COVID test).
4. Save the results to the repository so the extraction rules can be refined without downloading again.

**Run time:** about 20 to 30 minutes. **Before running:** add your GitHub token as a Colab secret named `GITHUB_TOKEN` (key icon in the left sidebar, with notebook access switched on), and fill in your name and email in the next cell. The SEC requires every request to identify its sender."""),

code("""# ---- Fill in ----
SEC_NAME  = ""   # your full name
SEC_EMAIL = ""   # your email address
# -----------------
REPO = "sydneywulf/AI-in-Finance-Capstone---Sydney-Wulf"
N_PILOT_FIRMS = 50
SEED = 42
assert SEC_NAME and "@" in SEC_EMAIL, "Fill in SEC_NAME and SEC_EMAIL first."
"""),

code("""# Clone the repository with the token stored in Colab secrets (the token is never printed)
import os, subprocess, sys
try:
    from google.colab import userdata
    TOKEN = userdata.get("GITHUB_TOKEN")
except Exception:
    TOKEN = os.environ.get("GITHUB_TOKEN", "")
assert TOKEN, "Add GITHUB_TOKEN as a Colab secret first."

def run(cmd, cwd=None):
    r = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True)
    out = (r.stdout + r.stderr).replace(TOKEN, "***")
    if r.returncode != 0:
        raise RuntimeError(out)
    return out

if not os.path.exists("repo"):
    run(f"git clone https://x-access-token:{TOKEN}@github.com/{REPO}.git repo")
run('git config user.email "' + SEC_EMAIL + '"', cwd="repo")
run('git config user.name "' + SEC_NAME + '"', cwd="repo")
run("git pull", cwd="repo")
sys.path.insert(0, "repo/src")
print("Repository ready.")
"""),

code("""import json, time
import numpy as np
import pandas as pd
from sec_data import (SecClient, build_universe, list_10k_filings, html_to_text,
                      extract_item1, extract_human_capital, parse_employees, care_hits)
client = SecClient(SEC_NAME, SEC_EMAIL)
os.makedirs("repo/data/processed", exist_ok=True)
os.makedirs("repo/data/pilot", exist_ok=True)
"""),

md("""## 1. Universe: the 1,500 largest filers by FY2019 revenue

Selected once, on FY2019 revenue, which was known before the first human capital disclosures (FY2020 10-Ks). Firms keep their place in the sample until they stop filing, so there is no survivorship bias. Blank-check companies (SIC 6770) are excluded. This step downloads six quarterly SEC data files (about 5 to 10 minutes)."""),

code("""t0 = time.time()
universe = build_universe(client, fiscal_year=2019, n_firms=1500)
universe.to_parquet("repo/data/processed/universe_fy2019.parquet", index=False)
print(f"Universe: {len(universe):,} firms in {time.time()-t0:.0f} s")
print(f"Revenue of firm #1,500: ${universe['revenue_fy2019'].iloc[-1]/1e6:,.0f} million")
universe.head(10)
"""),

md("""## 2. Pilot sample: 50 firms, 10 per revenue quintile"""),

code("""universe["quintile"] = pd.qcut(universe["revenue_rank"], 5, labels=[1, 2, 3, 4, 5])
pilot = (universe.groupby("quintile", observed=True, group_keys=False)
                 .apply(lambda g: g.sample(N_PILOT_FIRMS // 5, random_state=SEED)))
filings = []
for cik in pilot["cik"]:
    try:
        filings.append(list_10k_filings(client, int(cik), fy_min=2019, fy_max=2025))
    except Exception as e:
        print("filing list failed", cik, str(e)[:120])
filings = pd.concat(filings, ignore_index=True)
print(f"{len(filings)} 10-K filings for {filings['cik'].nunique()} firms")
filings.groupby("fy").size()
"""),

md("""## 3. Download and parse each filing

For every filing: download the primary document, convert it to text, extract Item 1 and the human capital section, and parse the employee count. The full text is kept so that the extraction rules can be checked and refined later without downloading again."""),

code("""rows = []
for i, f in filings.iterrows():
    t = time.time()
    rec = f.to_dict()
    try:
        html = client.get(f["url"]).text
        text = html_to_text(html)
        item1 = extract_item1(text)
        hc = extract_human_capital(item1 if item1 else text)
        rec.update(
            ok=True, seconds=time.time() - t, html_kb=len(html) / 1e3,
            full_text=text, item1_words=len(item1.split()), hc_text=hc.text, hc_method=hc.method,
            hc_words=len(hc.text.split()), employees=parse_employees(hc.text) or parse_employees(item1),
            care_hits_hc=care_hits(hc.text), care_hits_item1=care_hits(item1),
        )
    except Exception as e:
        rec.update(ok=False, seconds=time.time() - t, error=str(e)[:200])
    rows.append(rec)
    if (i + 1) % 25 == 0:
        print(f"{i+1}/{len(filings)} filings, {np.mean([r['seconds'] for r in rows]):.1f} s each on average")
res = pd.DataFrame(rows)
print("done")
"""),

md("""## 4. Pilot report (Gate A)

- **Extraction:** share of filings where Item 1 and a human capital heading are found (target: 85% or more).
- **Employees:** share with a parsable headcount (target: 70% or more, Gate B).
- **Speed:** seconds per filing, which sets how many firms the full pull can cover.
- **Care language:** how often care words appear, by fiscal year. If FY2019 shows almost none, the COVID test (variant B) is dropped."""),

code("""ok = res[res["ok"]]
post = ok[ok["fy"] >= 2020]
report = {
    "filings_listed": int(len(res)),
    "filings_downloaded": int(len(ok)),
    "firms": int(ok["cik"].nunique()),
    "seconds_per_filing_median": round(float(ok["seconds"].median()), 2),
    "seconds_per_filing_mean": round(float(ok["seconds"].mean()), 2),
    "requests_total": client.n_requests, "request_errors": client.n_errors,
    "item1_found_share": round(float((ok["item1_words"] > 300).mean()), 3),
    "hc_heading_share_fy2020plus": round(float((post["hc_method"] == "heading").mean()), 3),
    "hc_fallback_share_fy2020plus": round(float((post["hc_method"] == "fallback_employees").mean()), 3),
    "hc_words_median_fy2020plus": int(post["hc_words"].median()),
    "employees_parsed_share": round(float(ok["employees"].notna().mean()), 3),
    "care_hits_hc_by_fy": ok.groupby("fy")["care_hits_hc"].mean().round(2).to_dict(),
    "share_with_any_care_word_by_fy": ok.groupby("fy")["care_hits_hc"].apply(lambda s: round(float((s > 0).mean()), 3)).to_dict(),
    "care_hits_item1_fy2019_mean": round(float(ok.loc[ok["fy"] == 2019, "care_hits_item1"].mean()), 2),
}
est_hours = report["seconds_per_filing_mean"] * 1500 * 6.5 / 3600
report["estimated_hours_full_pull_1500_firms"] = round(est_hours, 1)
print(json.dumps(report, indent=2, default=str))
with open("repo/data/pilot/pilot_report.json", "w") as fh:
    json.dump(report, fh, indent=2, default=str)
"""),

code("""# A few human capital sections to read by eye
for _, r in post.sample(3, random_state=SEED).iterrows():
    print("=" * 100)
    print(r["cik"], r["fy"], r["hc_method"], r["hc_words"], "words, employees:", r["employees"])
    print(r["hc_text"][:1500])
"""),

md("""## 5. Save to the repository

Saves the filing texts (compressed) and the report, then pushes them to GitHub."""),

code("""res.to_parquet("repo/data/pilot/pilot_filings.parquet", index=False, compression="zstd")
size_mb = os.path.getsize("repo/data/pilot/pilot_filings.parquet") / 1e6
print(f"pilot_filings.parquet: {size_mb:.1f} MB")
assert size_mb < 95, "File too large for GitHub; tell Claude."
run("git add data/processed/universe_fy2019.parquet data/pilot/", cwd="repo")
run('git commit -m "Pilot: universe and 50-firm test download"', cwd="repo")
print(run("git push", cwd="repo"))
print("Pushed. Tell Claude the pilot is done.")
"""),
]

nb.metadata["colab"] = {"provenance": []}
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3"}
nbf.write(nb, "notebooks/01_pilot.ipynb")
print("written")
