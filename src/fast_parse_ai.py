"""Faster Phase-1 parse for the 63M-word Item 1 corpus (time constraint): spaCy
en_core_web_sm with the statistical sentence segmenter and lemmatiser, but without
the dependency parser and the entity recogniser. Departures from the care measure,
recorded in Annex B: no named-entity masking and no dependency-based multi-word
joining (gensim Phrases still learns multi-word expressions in Phase 2). Output has
the package's format. Usage: python -m src.fast_parse_ai <part_from> <part_to> <outfile>"""
import glob, re, sys
import pandas as pd, spacy
from .measure import BULLET, HYPHEN
MAX_CHARS = 150_000
nlp = spacy.load("en_core_web_sm", exclude=["parser", "ner"]); nlp.enable_pipe("senter"); nlp.max_length = 2_000_000
a, b, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
parts = sorted(glob.glob("data/processed/text/*.parquet"))[a:b]
with open(out + ".sents", "w") as ft, open(out + ".ids", "w") as fi:
    for f in parts:
        t = pd.read_parquet(f, columns=["cik", "fy", "filingDate", "item1_text"])
        t = t[t.item1_text.fillna("").str.len() > 0].sort_values("filingDate").drop_duplicates(["cik", "fy"])
        for cik, fy, txt in zip(t.cik, t.fy, t.item1_text):
            txt = HYPHEN.sub("_", BULLET.sub(". ", txt[:MAX_CHARS]))
            pieces, buf = [], ""
            for p_ in re.split(r"\n+", txt):
                if len(buf) + len(p_) > 8000 and buf:
                    pieces.append(buf); buf = ""
                buf += p_ + "\n"
            if buf.strip():
                pieces.append(buf)
            j = 0
            for doc in nlp.pipe(pieces, batch_size=16):
                for s in doc.sents:
                    toks = [w.lemma_.lower() for w in s if not w.is_space]
                    if toks:
                        ft.write(" ".join(toks) + "\n"); fi.write(f"{cik}_{fy}_{j}\n"); j += 1
        print("done", f, flush=True)
