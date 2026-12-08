"""Final dictionaries and firm-year scores (Section 2.2).
Main score: a token counts for a dimension if it is in that dictionary, or if it is a
compound token that contains one of the dimension's seeds as a component, unless curation
removed it from that dimension or the removal rule catches it. Standalone 'ai' is not counted
in sentences about avian influenza. Scores are tf-idf weighted counts per 1,000 tokens of Item 1.
Variants: 'exact' (Li et al.'s exact match) and 'seedonly' (seed words only), for robustness.
Usage: python -m src.dictionary"""
from __future__ import annotations

import json
import math
from collections import Counter

import pandas as pd

from .expansion import rule_category

CORPUS, IDS = "data/w2v/corpora/pass2.txt", "data/w2v/parsed/sentence_ids.txt"
AVIAN = {"avian_influenza", "influenza", "hpai", "bird_flu"}
REMOVE = json.load(open("dictionaries/curation.json"))["removed"]


def seeds() -> dict:
    return json.load(open("dictionaries/seeds.json"))


def final_dictionary() -> dict:
    n = json.load(open("dictionaries/N.json"))
    k = pd.read_parquet("supporting_files/intermediate/candidates_kept.parquet")
    s, out = seeds(), {}
    for d in s:
        g = k[(k.dimension == d) & (k["rank"] <= n[d])]
        out[d] = list(dict.fromkeys(s[d] + [w for w in g.word if w not in REMOVE[d]]))
    return out


def _contains(tok: str, entry: str) -> bool:
    tp, ep = tok.split("_"), entry.split("_")
    return any(tp[i:i + len(ep)] == ep for i in range(len(tp) - len(ep) + 1))


def make_dims_of(dic: dict, seed_dict: dict, compound: bool = True):
    """Function token -> list of dimensions it counts for."""
    sets, cache = {d: set(w) for d, w in dic.items()}, {}

    def dims_of(t):
        if t not in cache:
            out = [d for d, s in sets.items() if t in s]
            if compound and "_" in t and rule_category(t) is None:
                out += [d for d in seed_dict if d not in out and t not in REMOVE[d]
                        and any(_contains(t, s) for s in seed_dict[d])]
            cache[t] = out
        return cache[t]
    return dims_of


def score_all() -> tuple[dict, pd.DataFrame]:
    dic, sd = final_dictionary(), seeds()
    variants = {"main": make_dims_of(dic, sd, True), "exact": make_dims_of(dic, sd, False),
                "seedonly": make_dims_of(sd, sd, False)}
    counts = {v: {} for v in variants}; length = Counter()
    for sid, line in zip(open(IDS), open(CORPUS)):
        doc = sid.strip().rsplit("_", 1)[0]
        toks = line.split(); length[doc] += len(toks)
        avian = bool(AVIAN.intersection(toks))
        for v, f in variants.items():
            c = counts[v].setdefault(doc, Counter())
            for t in toks:
                if t == "ai" and avian:
                    continue
                if f(t):
                    c[t] += 1
    rows = []
    for v, f in variants.items():
        dfreq = Counter(t for c in counts[v].values() for t in c); n = len(length)
        for doc, L in length.items():
            c = counts[v].get(doc, Counter())
            r = {"Doc_ID": doc, "variant": v, "length": L}
            for d in dic:
                r[f"{d}_count"] = sum(x for t, x in c.items() if d in f(t))
                r[f"{d}_tfidf"] = sum(x * math.log(n / dfreq[t]) for t, x in c.items() if d in f(t)) / L * 1000 if L else float("nan")
            rows.append(r)
    out = pd.DataFrame(rows)
    out[["cik", "fy"]] = out.Doc_ID.str.split("_", expand=True).astype(int)
    return dic, out


def run():
    dic, out = score_all()
    json.dump(dic, open("dictionaries/final_dictionary.json", "w"), indent=1)
    out.to_parquet("data/processed/scores.parquet")
    return dic, out


if __name__ == "__main__":
    dic, out = run()
    print({d: len(w) for d, w in dic.items()})
