"""Shared text rules and corpus loading for 10-K Item 1.

Two preprocessing departures from Li et al. (2021), documented in Annex B:
bullet characters become sentence breaks, and letters joined by a hyphen are
joined by an underscore so that 'AI-driven' stays one token."""
import glob
import re

import pandas as pd

HYPHEN = re.compile(r"(?<=[A-Za-z])-(?=[A-Za-z])")
BULLET = re.compile(r"[•◦▪●·‣⁃]+")
MAX_CHARS = 150_000          # cap on Item 1 length (affects very few filings)
TEXT_DIR = "data/processed/text"


def load_item1() -> pd.DataFrame:
    """One Item 1 per firm-year (first filing if a firm filed twice)."""
    cols = ["cik", "fy", "filingDate", "item1_text"]
    t = pd.concat(pd.read_parquet(f, columns=cols) for f in sorted(glob.glob(f"{TEXT_DIR}/*.parquet")))
    t = t[t.item1_text.fillna("").str.len() > 0].sort_values("filingDate").drop_duplicates(["cik", "fy"])
    t["doc"] = t.cik.astype(str) + "_" + t.fy.astype(str)
    return t.reset_index(drop=True)


def clean(text: str) -> str:
    return HYPHEN.sub("_", BULLET.sub(". ", text[:MAX_CHARS]))


def pieces(text: str, size: int = 8000) -> list[str]:
    """Split a document at paragraph breaks into pieces of about `size` characters
    (keeps spaCy's memory use low on very long business descriptions)."""
    out, buf = [], ""
    for p in re.split(r"\n+", text):
        if len(buf) + len(p) > size and buf:
            out.append(buf); buf = ""
        buf += p + "\n"
    if buf.strip():
        out.append(buf)
    return out


def nlp():
    """spaCy small English model with sentence segmentation, tagging and lemmatisation
    (parser and named-entity recogniser excluded: Annex B)."""
    import spacy
    m = spacy.load("en_core_web_sm", exclude=["parser", "ner"])
    m.enable_pipe("senter")
    m.max_length = 2_000_000
    return m


def sentences(doc_text: str, model) -> list:
    """spaCy sentences of one cleaned Item 1, in the order used by the parsed corpus."""
    out = []
    for d in model.pipe(pieces(clean(doc_text)), batch_size=16):
        out += [s for s in d.sents if [w for w in s if not w.is_space]]
    return out
