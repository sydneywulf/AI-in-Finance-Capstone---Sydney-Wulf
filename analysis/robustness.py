"""Pre-specified robustness for the co-primary DML test (combined care on growth and level)."""
import json, sys
import numpy as np, pandas as pd
sys.path.insert(0, "outputs/curation")
from analysis import models as M
from src.dictionary_final import score_corpus, PART2_REMOVE
from src.curation import after_rules
from src.measure import seeds

S = seeds(); D = json.load(open("dictionaries/final_dictionary.json"))
kept = after_rules(pd.read_parquet("data/processed/candidates_raw.parquet"))
REMOTE = lambda w: any(k in w for k in ["remote", "hybrid", "work_home", "work_from_home", "telework", "telecommut", "virtual_first"])
variants = {
    "Li-faithful: exact match, 500 words, no manual curation":
        (lambda: score_corpus({d: S[d] + kept[(kept.dimension == d) & (kept["rank"] <= 500)].word.tolist() for d in S}, None), {}),
    "Exact match (our dictionary)": (lambda: score_corpus(D, None), {}),
    "Seed-word count": (lambda: score_corpus(S, None, tfidf=False), {}),
    "Smaller dictionary (top 25 curated)":
        (lambda: score_corpus({d: S[d] + [w for w in D[d] if w not in S[d] and w in set(kept[(kept.dimension == d) & (kept['rank'] <= 25)].word)] for d in S}, S), {}),
    "Flexibility without remote-work words":
        (lambda: score_corpus({**D, "time_flexibility": [w for w in D["time_flexibility"] if not REMOTE(w)]},
                              {**S, "time_flexibility": [w for w in S["time_flexibility"] if not REMOTE(w)]}), {}),
    "Excluding care-industry firms": (None, {"exclude_care_industry": True}),
    "Main measure (reference)": (None, {}),
}
base = M.load
rows = []
for name, (fn, kw) in variants.items():
    if fn is not None:
        sc = fn()
        orig = pd.read_parquet("data/processed/care_scores.parquet")
        tmp = orig[["cik", "fy"]].merge(sc[["cik", "fy"] + M.DIMS], on=["cik", "fy"], how="left")
        tmp.to_parquet("/tmp/alt_scores.parquet", index=False)
        real = pd.read_parquet
        pd.read_parquet = lambda p, *a, **k: real("/tmp/alt_scores.parquet") if p == "data/processed/care_scores.parquet" else real(p, *a, **k)
        d = base(); pd.read_parquet = real
    else:
        d = base(**kw)
    for y, drop in [("y_prod", ()), ("y_level", ("labour_int",))]:
        r = M.dml(d, y, "care", drop)
        rows.append(dict(variant=name, outcome=y, theta=r["theta"], se=r["se"], p=r["p"], n=r["n"]))
    print(name, "done", flush=True)
# raw weighted count with length as a control (not normalised)
d = base()
sc = pd.read_parquet("data/processed/care_scores.parquet")
d = d.drop(columns=["care"]).merge(sc[["cik", "fy", "dependent_care", "time_flexibility", "length"]].rename(
    columns={"dependent_care": "dc_raw", "time_flexibility": "tf_raw"}), on=["cik", "fy"])
d["care"] = M.winsor_z((d.dc_raw + d.tf_raw) * d.length / 1000, d.fy)
for y, drop in [("y_prod", ()), ("y_level", ("labour_int",))]:
    r = M.dml(d, y, "care", drop)
    rows.append(dict(variant="Raw weighted count (section length controlled)", outcome=y, theta=r["theta"], se=r["se"], p=r["p"], n=r["n"]))
# by year (growth and level), main measure
d = base()
for fy in range(2020, 2025):
    for y, drop in [("y_prod", ()), ("y_level", ("labour_int",))]:
        r = M.dml(d[d.fy == fy].reset_index(drop=True), y, "care", drop)
        rows.append(dict(variant=f"Year FY{fy} only", outcome=y, theta=r["theta"], se=r["se"], p=r["p"], n=r["n"]))
R = pd.DataFrame(rows); R.round(5).to_csv("outputs/tables/robustness.csv", index=False)
print(R.round(4).to_string(index=False))
