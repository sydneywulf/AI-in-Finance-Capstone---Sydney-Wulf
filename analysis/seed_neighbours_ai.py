"""Nearest neighbours of candidate AI and digital seeds in the Item 1 word2vec model
(seed selection only; no outcome data). Writes outputs/curation/ai_seed_neighbours.csv."""
import glob, pandas as pd
from gensim.models import Word2Vec
m = Word2Vec.load("data/w2v_item1/models/w2v.mod").wv
CANDS = {"ai": ["artificial_intelligence", "machine_learning", "deep_learning", "neural_network", "generative_ai",
                "large_language_model", "natural_language_processing", "computer_vision", "ai", "predictive_analytic",
                "predictive_analytics", "ai_power", "ai_powered", "ai_enable", "ai_enabled", "llm"],
         "digital": ["digital", "cloud", "software", "data_analytic", "data_analytics", "digital_transformation",
                     "cloud_base", "cloud_based", "saas", "automation", "big_data"]}
rows = []
for dim, ws in CANDS.items():
    for w in ws:
        if w not in m.key_to_index:
            rows.append(dict(dim=dim, seed=w, count=0, neighbours="NOT IN VOCABULARY")); continue
        nb = ", ".join(f"{x}" for x, s in m.most_similar(w, topn=15))
        rows.append(dict(dim=dim, seed=w, count=m.get_vecattr(w, "count"), neighbours=nb))
d = pd.DataFrame(rows); d.to_csv("outputs/curation/ai_seed_neighbours.csv", index=False)
pd.set_option("display.max_colwidth", 400); print(d.to_string())
