"""AI-exposure measure: Li, Mai, Shen and Yan (2021) via lmsy_w2v_rfs, applied to
10-K Item 1 (Business), FY2020-FY2025. Same preprocessing departures as the care
measure (src/measure.py): bullets -> sentence breaks, hyphenated compounds joined,
ORG entities not masked (capitalised product names such as "Machine Learning
Platform" would otherwise be deleted)."""
from __future__ import annotations

import glob
from pathlib import Path

import pandas as pd
from lmsy_w2v_rfs import Config, Pipeline
from lmsy_w2v_rfs.preprocessors import spacy_pp

from . import measure as _care  # applies the ORG patch
from .measure import BULLET, HYPHEN

WORK = Path("data/w2v_item1")
MAX_CHARS = 150_000

_orig_init = spacy_pp.SpacyPreprocessor.__init__


def _init(self, config):
    _orig_init(self, config)
    self.nlp.max_length = 2_000_000


spacy_pp.SpacyPreprocessor.__init__ = _init

PROVISIONAL_SEEDS = {"ai": ["artificial_intelligence", "machine_learning"], "digital": ["digital", "cloud"]}


def corpus() -> pd.DataFrame:
    cols = ["cik", "fy", "filingDate", "item1_text"]
    t = pd.concat(pd.read_parquet(f, columns=cols) for f in sorted(glob.glob("data/processed/text/*.parquet")))
    t = t[t["item1_text"].fillna("").str.len() > 0]
    t = t.sort_values("filingDate").drop_duplicates(["cik", "fy"], keep="first")
    t["doc_id"] = t["cik"].astype(str) + "_" + t["fy"].astype(str)
    x = t["item1_text"].str.slice(0, MAX_CHARS)
    t["text"] = x.str.replace(BULLET, ". ", regex=True).str.replace(HYPHEN, "_", regex=True)
    return t[["doc_id", "cik", "fy", "text"]].reset_index(drop=True)


def pipeline(seed_dict=None, n_words: int = 500) -> Pipeline:
    cfg = Config(seeds=seed_dict or PROVISIONAL_SEEDS, preprocessor="spacy", n_cores=1, parse_chunk_size=100,
                 n_words_dim=n_words, random_state=42)
    return Pipeline.from_dataframe(corpus(), text_col="text", id_col="doc_id", work_dir=str(WORK), config=cfg)


def stream_parse(chunk_chars: int = 8000) -> None:
    """Memory-safe replacement for Pipeline.parse on long Item 1 texts: documents are
    split at paragraph boundaries into pieces of about 8,000 characters and parsed
    sequentially; output files have the package's format, so clean/phrase/train
    reuse them unchanged."""
    import re
    from lmsy_w2v_rfs.preprocessors.spacy_pp import SpacyPreprocessor
    pre = SpacyPreprocessor(Config(seeds=PROVISIONAL_SEEDS, preprocessor="spacy", n_cores=1))
    out = WORK / "parsed"; out.mkdir(parents=True, exist_ok=True)
    seen = set()
    with open(out / "sentences.txt.tmp", "w") as ft, open(out / "sentence_ids.txt.tmp", "w") as fi:
        n = 0
        for f in sorted(glob.glob("data/processed/text/*.parquet")):
            t = pd.read_parquet(f, columns=["cik", "fy", "filingDate", "item1_text"])
            t = t[t["item1_text"].fillna("").str.len() > 0].sort_values("filingDate")
            for cik, fy, txt in zip(t.cik, t.fy, t.item1_text):
                did = f"{cik}_{fy}"
                if did in seen:
                    continue
                seen.add(did)
                txt = HYPHEN.sub("_", BULLET.sub(". ", txt[:MAX_CHARS]))
                paras, buf, pieces = re.split(r"\n+", txt), "", []
                for p_ in paras:
                    if len(buf) + len(p_) > chunk_chars and buf:
                        pieces.append(buf); buf = ""
                    buf += p_ + "\n"
                if buf.strip():
                    pieces.append(buf)
                j = 0
                for doc in pre.nlp.pipe(pieces, batch_size=4):
                    for sent in doc.sents:
                        toks = pre._sentence_tokens(sent)
                        if toks:
                            ft.write(" ".join(toks) + "\n"); fi.write(f"{did}_{j}\n"); j += 1
                n += 1
                if n % 250 == 0:
                    print("parsed", n, flush=True)
    (out / "sentences.txt.tmp").replace(out / "sentences.txt")
    (out / "sentence_ids.txt.tmp").replace(out / "sentence_ids.txt")


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    stream_parse()
    p = pipeline()
    p.parse(); p.clean(); p.phrase(); p.train()
    print("vocab", len(p.w2v.wv))
