"""Steps 2-3 of the measure (Li et al., 2021, via their lmsy_w2v_rfs package): clean the
parsed sentences, learn multi-word phrases in two passes, and train word2vec
(300 dimensions, window 5, minimum count 5, 20 epochs, seed 42).
Reads data/w2v/parsed/ (from src.parse); writes data/w2v/corpora/ and data/w2v/models/.
Usage: python -m src.embed"""
from pathlib import Path

import pandas as pd
from lmsy_w2v_rfs import Config, Pipeline

WORK = Path("data/w2v")
# The package asks for seeds at construction; they do not affect steps 2-3.
_PLACEHOLDER = {"ai": ["artificial_intelligence"], "digital": ["cloud"]}


def pipeline() -> Pipeline:
    ids = [l.strip().rsplit("_", 1)[0] for l in open(WORK / "parsed/sentence_ids.txt")]
    docs = pd.DataFrame({"doc_id": sorted(set(ids)), "text": ""})
    cfg = Config(seeds=_PLACEHOLDER, preprocessor="spacy", n_cores=1, n_words_dim=500, random_state=42)
    return Pipeline.from_dataframe(docs, text_col="text", id_col="doc_id", work_dir=str(WORK), config=cfg)


def run() -> None:
    p = pipeline()
    p.parse()          # reuses data/w2v/parsed (written by src.parse)
    p.clean(); p.phrase(); p.train()
    print("vocabulary:", len(p.w2v.wv))


def load_vectors():
    """Trained word vectors (KeyedVectors)."""
    from gensim.models import KeyedVectors
    return KeyedVectors.load(str(WORK / "models/w2v.kv"))


if __name__ == "__main__":
    run()
    from gensim.models import Word2Vec
    Word2Vec.load(str(WORK / "models/w2v.mod")).wv.save(str(WORK / "models/w2v.kv"))
