"""Care-culture measure: Li, Mai, Shen and Yan (2021) via their updated package
lmsy_w2v_rfs, applied to 10-K human capital sections (FY2020-FY2025).

Departures from the package defaults (each logged in logs/decisions.md):
  * Hyphenated compounds are joined with an underscore before parsing
    ("well-being" -> "well_being"), because spaCy splits them into separate
    lemmas ("well", "-", "be"). CoreNLP keeps such words whole.
  * Bullet characters are replaced by a sentence break, so list items are
    not glued to the next word ("\u2022paid") and are parsed as separate sentences.
  * Named-entity masking skips ORG entities: spaCy tags capitalised benefit
    names ("Employee Assistance Program", "Paid Parental Leave") as
    organisations, which would delete the signal. Company names that survive
    are removed in curation (Li et al.'s named-entity rule).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from lmsy_w2v_rfs import Config, Pipeline
from lmsy_w2v_rfs.preprocessors import spacy_pp

from .panel import load_text

WORK = Path("data/w2v")
HYPHEN = re.compile(r"(?<=[A-Za-z])-(?=[A-Za-z])")
BULLET = re.compile(r"[\u2022\u25e6\u25aa\u25cf\u00b7\u2023\u2043\uf0b7]+")
KEEP_ENTITY_TYPES = {"ORG"}  # not masked

_orig = spacy_pp.SpacyPreprocessor._sentence_tokens


class _SentView:
    """Wraps a spaCy sentence so that .ents omits the entity types we keep."""

    def __init__(self, sent):
        self._s = sent

    @property
    def ents(self):
        return [e for e in self._s.ents if e.label_ not in KEEP_ENTITY_TYPES]

    def __iter__(self):
        return iter(self._s)


def _sentence_tokens(self, sent):
    return _orig(self, _SentView(sent))


spacy_pp.SpacyPreprocessor._sentence_tokens = _sentence_tokens


def corpus() -> pd.DataFrame:
    t = load_text()
    t = t[t["hc_text"].fillna("").str.len() > 0].copy()
    t = t.sort_values("filingDate").drop_duplicates(["cik", "fy"], keep="first")
    t["doc_id"] = t["cik"].astype(str) + "_" + t["fy"].astype(str)
    t["text"] = (t["hc_text"].str.replace(BULLET, ". ", regex=True)
                 .str.replace(HYPHEN, "_", regex=True))
    return t[["doc_id", "cik", "fy", "text"]].reset_index(drop=True)


def seeds(path: str = "dictionaries/seeds.json") -> dict[str, list[str]]:
    s = json.load(open(path))
    return {k: v for k, v in s.items() if not k.startswith("_")}


def config(seed_dict: dict[str, list[str]], n_words: int = 500) -> Config:
    return Config(seeds=seed_dict, preprocessor="spacy", n_cores=2, parse_chunk_size=500,
                  n_words_dim=n_words, random_state=42)


def pipeline(seed_dict=None, n_words: int = 500) -> Pipeline:
    df = corpus()
    return Pipeline.from_dataframe(df, text_col="text", id_col="doc_id", work_dir=str(WORK),
                                   config=config(seed_dict or seeds(), n_words))


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = pipeline()
    p.parse()
    p.clean()
    p.phrase()
    p.train()
    print("vocab", len(p.w2v.wv))
