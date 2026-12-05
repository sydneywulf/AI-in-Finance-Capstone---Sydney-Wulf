"""Final dictionaries (seeds + curated candidates inside N) and scores.

Inputs: candidates_raw.parquet (expansion), the removal rule (src/curation.py),
N per dimension (outputs/curation/N.json), the reconciled Part 1 labels and the
Part 2 decisions (all proposals accepted by the researcher on 5 Dec 2026)."""
from __future__ import annotations

import json
import sys

import pandas as pd

sys.path.insert(0, "outputs/curation")
from src.curation import after_rules
from src.measure import pipeline, seeds

PART2_REMOVE = set(__import__("claude_curation_proposals").R)  # all accepted


def final_dictionary(n: dict[str, int] | None = None) -> dict[str, list[str]]:
    n = n or json.load(open("outputs/curation/N.json"))
    kept = after_rules(pd.read_parquet("data/processed/candidates_raw.parquet"))
    lab = pd.read_csv("outputs/curation/labelling_reconciled.csv")[["dimension", "word", "final"]]
    k = kept.merge(lab, on=["dimension", "word"], how="left")
    s = seeds()
    out = {}
    for d, nd in n.items():
        g = k[(k.dimension == d) & (k["rank"] <= nd)]
        keep = g[(g.final == 1) | (g.final.isna() & ~g.word.isin(PART2_REMOVE))].word.tolist()
        out[d] = list(dict.fromkeys(s[d] + keep))
    return out


def score(dic: dict[str, list[str]], methods=("TFIDF", "TF")) -> dict[str, pd.DataFrame]:
    p = pipeline(dic)
    p._culture_dict = dic
    res = p.score(methods=methods, force=True)
    out = {}
    for m, df in res.items():
        df = df.copy()
        dims = list(dic)
        length = df["document_length"].where(df["document_length"] > 0)
        if length is not None:
            for c in dims:
                df[c] = df[c] / length * 1000  # per 1,000 words, as Li et al. normalise by length
        df[["cik", "fy"]] = df["Doc_ID"].str.split("_", expand=True).astype(int)
        out[m] = df
    return out


# ---------------------------------------------------------------------------
# Main measure: exact dictionary match OR a compound token that contains one of
# the dimension's seeds as a component, unless the token was removed in
# curation or is caught by the removal rule (approved 5 Dec 2026).
# Li et al.'s exact matching is kept as the "Li-faithful" robustness version.
import math
from collections import Counter


def _contains(tok: str, entry: str) -> bool:
    tp, ep = tok.split("_"), entry.split("_")
    n = len(ep)
    return any(tp[i:i + n] == ep for i in range(len(tp) - n + 1))


def score_corpus(dic: dict[str, list[str]], seed_dict: dict[str, list[str]] | None,
                 corpus_path: str = "data/w2v/corpora/pass2.txt",
                 ids_path: str = "data/w2v/parsed/sentence_ids.txt", tfidf: bool = True) -> pd.DataFrame:
    """Document scores per 1,000 tokens. seed_dict=None gives exact matching only."""
    from src.curation import rule_category
    sets = {d: set(w) for d, w in dic.items()}
    docs: dict[str, Counter] = {}
    for sid, line in zip(open(ids_path).read().split(), open(corpus_path)):
        doc = sid.rsplit("_", 1)[0] if sid.count("_") > 1 else sid
        docs.setdefault(doc, Counter()).update(line.split())
    cache: dict[str, list[str]] = {}

    def dims_of(t: str) -> list[str]:
        if t not in cache:
            out = [d for d, s in sets.items() if t in s]
            if seed_dict is not None and "_" in t and t not in PART2_REMOVE and rule_category(t) is None:
                out += [d for d in seed_dict if d not in out and any(_contains(t, s) for s in seed_dict[d])]
            cache[t] = out
        return cache[t]

    n_docs = len(docs)
    dfreq: Counter = Counter()
    for c in docs.values():
        dfreq.update(t for t in c if dims_of(t))
    rows = []
    for doc, c in docs.items():
        length = sum(c.values())
        r = {"Doc_ID": doc, "length": length}
        for d in dic:
            r[d] = 0.0
        for t, tf in c.items():
            for d in dims_of(t):
                r[d] += tf * (math.log(n_docs / dfreq[t]) if tfidf else 1.0)
        for d in dic:
            r[d] = r[d] / length * 1000 if length else float("nan")
        rows.append(r)
    out = pd.DataFrame(rows)
    out[["cik", "fy"]] = out["Doc_ID"].str.split("_", expand=True).iloc[:, :2].astype(int)
    return out
