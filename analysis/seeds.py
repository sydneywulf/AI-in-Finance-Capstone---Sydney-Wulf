"""Seed selection support (Section 2.2): firm-level prevalence of candidate seed terms in raw
Item 1 text by fiscal year, and nearest neighbours of each candidate in the trained model
(Li et al.'s two criteria: frequent, and unambiguous neighbours). No outcome data are used."""
import re

import pandas as pd

from src.text import load_item1

TERMS = {
 "artificial intelligence": r"artificial intelligence", "machine learning": r"machine learning",
 "deep learning": r"deep learning", "neural network": r"neural network",
 "generative AI": r"generative (ai|artificial)", "large language model": r"large language model",
 "natural language processing": r"natural language processing", "computer vision": r"computer vision",
 "AI (standalone)": r"\bAI\b", "predictive analytics": r"predictive analytic",
 "digital": r"\bdigital\b", "cloud": r"\bcloud\b", "software": r"\bsoftware\b",
 "data analytics": r"data analytic", "digital transformation": r"digital transformation",
 "automation": r"\bautomat", "big data": r"big data"}
CANDS = {"ai": ["artificial_intelligence", "machine_learning", "deep_learning", "neural_network", "generative_ai",
                "large_language_model", "natural_language_processing", "computer_vision", "ai", "predictive_analytic",
                "predictive_analytics", "ai_power", "ai_powered", "ai_enable", "ai_enabled", "llm"],
         "digital": ["digital", "cloud", "software", "data_analytic", "data_analytics", "digital_transformation",
                     "cloud_base", "cloud_based", "saas", "automation", "big_data"]}


def prevalence():
    t = load_item1(); rows = []
    for k, pat in TERMS.items():
        flags = 0 if k == "AI (standalone)" else re.I
        rows.append(pd.DataFrame({"fy": t.fy, "term": k, "hit": t.item1_text.str.contains(pat, flags=flags, regex=True)}))
    d = pd.concat(rows)
    out = (d.groupby(["term", "fy"]).hit.mean().unstack() * 100).round(1)
    out.to_csv("supporting_files/intermediate/seed_prevalence.csv")
    return out


def neighbours():
    from src.embed import load_vectors
    m = load_vectors(); rows = []
    for dim, ws in CANDS.items():
        for w in ws:
            if w not in m.key_to_index:
                rows.append(dict(dim=dim, seed=w, count=0, neighbours="not in vocabulary")); continue
            rows.append(dict(dim=dim, seed=w, count=m.get_vecattr(w, "count"),
                             neighbours=", ".join(x for x, _ in m.most_similar(w, topn=15))))
    d = pd.DataFrame(rows); d.to_csv("supporting_files/intermediate/seed_neighbours.csv", index=False)
    return d


if __name__ == "__main__":
    import warnings; warnings.filterwarnings("ignore")
    print(prevalence()); print(neighbours().to_string())
