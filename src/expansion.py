"""Step 4 of the measure: seed expansion (Li et al., 2021), the automatic removal rule
(written before any candidate was seen), and the blind labelling sample used to fix
the dictionary size N. Usage: python -m src.expansion"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

CORE = ["artificial_intelligence", "machine_learn", "deep_learn", "neural", "generative", "genai",
        "gen_ai", "llm", "language_model", "computer_vision", "natural_language", "chatbot", "agentic",
        "cloud", "software", "saas", "analytic", "digital", "data_science"]
RULES = {
    "generic business vocabulary": [r"^(solution|platform|technology|technologies|capability|innovation|innovative|tool|"
        r"advanced|leading|leverage|enable|enhance|accelerate|transform|transformation|insight|efficiency|"
        r"efficient|scalable|scale|optimize|optimization|strategy|strategic|initiative|offering|portfolio|"
        r"customer|client|product|service|system|value|growth|opportunity|integrate|integration|"
        r"seamless|robust|cutting_edge|state_of_the_art|next_generation|best_in_class|world_class)$"],
    "numbers, dates and fragments": [r"^\d", r"^[a-z]{1,2}$", r"^(january|february|march|april|may|june|july|"
        r"august|september|october|november|december)$"],
    "covid operations": [r"covid", r"pandemic", r"vaccin", r"quarantin"],
}

CORE_COMPONENTS = {"ai", "ml", "llm", "llms", "genai", "saas", "cloud", "software", "digital", "agentic",
                   "chatbot", "generative", "neural", "analytic", "analytics"}

def is_core(word: str) -> bool:
    """Compound rule by token components (as in scoring), so 'retail' is not protected by 'ai'."""
    w = word.lower()
    return bool(set(w.split("_")) & CORE_COMPONENTS) or any(t in w for t in CORE if t not in CORE_COMPONENTS)

def rule_category(word: str) -> str | None:
    if is_core(word):
        return None
    for cat, pats in RULES.items():
        if any(re.search(p, word.lower()) for p in pats):
            return cat
    return None


def ranked_candidates(wv, seeds: dict[str, list[str]], n: int = 500) -> pd.DataFrame:
    """Li et al.'s expansion: mean of normalised seed vectors, top-n by cosine;
    each word assigned to the dimension it is most similar to (deduplication)."""
    vocab = wv.key_to_index
    all_seeds = {w for ws in seeds.values() for w in ws}
    means = {}
    for dim, words in seeds.items():
        iv = [w for w in words if w in vocab]
        means[dim] = wv.get_mean_vector(iv, pre_normalize=True, post_normalize=True)
    norms = np.linalg.norm(wv.vectors, axis=1)
    sims = {d: wv.vectors @ m / norms for d, m in means.items()}
    rows = []
    for dim in seeds:
        order = np.argsort(-sims[dim])
        cands = [i for i in order if wv.index_to_key[i] not in all_seeds
                 and "[ner:" not in wv.index_to_key[i]][:n]
        for r, i in enumerate(cands, 1):
            w = wv.index_to_key[i]
            best = max(sims, key=lambda d: sims[d][i])
            rows.append(dict(dimension=dim, raw_rank=r, word=w, similarity=float(sims[dim][i]),
                             count=int(wv.get_vecattr(w, "count")), closest_dimension=best))
    df = pd.DataFrame(rows)
    df["assigned_elsewhere"] = df["closest_dimension"] != df["dimension"]
    df["auto_rule"] = df["word"].map(rule_category)
    return df


BANDS = [(1, 50), (51, 100), (101, 200), (201, 500)]


def labelling_sample(kept: pd.DataFrame, per_band: int = 12, seed: int = 7) -> pd.DataFrame:
    out = []
    for dim, g in kept.groupby("dimension"):
        for lo, hi in BANDS:
            b = g[g["rank"].between(lo, hi)]
            if len(b):
                out.append(b.sample(min(per_band, len(b)), random_state=seed).assign(band=f"{lo}-{hi}"))
    s = pd.concat(out)
    return s.sample(frac=1, random_state=seed).reset_index(drop=True)


def run():
    from .embed import load_vectors
    seeds = json.load(open("dictionaries/seeds.json"))
    json.dump({"protected_core_terms": CORE, "protected_components": sorted(CORE_COMPONENTS), "rules": RULES},
              open("dictionaries/removal_rule.json", "w"), indent=1)
    df = ranked_candidates(load_vectors(), seeds, n=500)
    df.to_parquet("supporting_files/intermediate/candidates_raw.parquet")
    kept = df[~df.assigned_elsewhere & df.auto_rule.isna()].copy()
    kept["rank"] = kept.groupby("dimension").cumcount() + 1
    kept.to_parquet("supporting_files/intermediate/candidates_kept.parquet")
    return df, kept


if __name__ == "__main__":
    df, kept = run()
    print(kept.groupby("dimension").size())
