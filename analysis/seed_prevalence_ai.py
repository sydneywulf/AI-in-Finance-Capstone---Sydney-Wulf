"""Share of firm-year Item 1 sections mentioning each candidate seed term, by fiscal year
(raw text, case-insensitive). Used only for seed selection (no outcome data)."""
import glob, re, pandas as pd
TERMS = {
 "artificial intelligence": r"artificial intelligence", "machine learning": r"machine learning",
 "deep learning": r"deep learning", "neural network": r"neural network",
 "generative AI": r"generative (ai|artificial)", "large language model": r"large language model",
 "natural language processing": r"natural language processing", "computer vision": r"computer vision",
 "AI (standalone)": r"\bAI\b", "predictive analytics": r"predictive analytic",
 "digital": r"\bdigital\b", "cloud": r"\bcloud\b", "software": r"\bsoftware\b",
 "data analytics": r"data analytic", "digital transformation": r"digital transformation",
 "automation": r"\bautomat", "big data": r"big data"}
rows = []
for f in sorted(glob.glob("data/processed/text/*.parquet")):
    t = pd.read_parquet(f, columns=["cik", "fy", "filingDate", "item1_text"])
    t = t[t.item1_text.fillna("").str.len() > 0].sort_values("filingDate").drop_duplicates(["cik", "fy"])
    for k, p in TERMS.items():
        flags = 0 if k == "AI (standalone)" else re.I
        rows.append(pd.DataFrame({"fy": t.fy, "term": k, "hit": t.item1_text.str.contains(p, flags=flags, regex=True)}))
d = pd.concat(rows)
out = (d.groupby(["term", "fy"]).hit.mean().unstack() * 100).round(1)
out["firm_years"] = d.groupby("term").hit.sum()
out.to_csv("outputs/tables/ai_seed_prevalence.csv"); print(out.to_string())
