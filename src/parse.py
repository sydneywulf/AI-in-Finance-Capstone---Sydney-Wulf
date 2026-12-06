"""Step 1 of the measure: sentence splitting and lemmatisation of every Item 1.
Writes data/w2v/parsed/sentences.txt (one lemmatised, lower-case sentence per line)
and sentence_ids.txt ('<cik>_<fy>_<sentence number>'), the input format of the
lmsy_w2v_rfs package. Usage: python -m src.parse [n_processes]"""
import sys
from multiprocessing import Pool
from pathlib import Path

from .text import load_item1, nlp, sentences

OUT = Path("data/w2v/parsed")


def _work(args):
    k, docs = args
    model = nlp()
    with open(OUT / f"part{k}.sents", "w") as fs, open(OUT / f"part{k}.ids", "w") as fi:
        for doc, txt in docs:
            for j, s in enumerate(sentences(txt, model)):
                fs.write(" ".join(w.lemma_.lower() for w in s if not w.is_space) + "\n")
                fi.write(f"{doc}_{j}\n")


def run(n_proc: int = 2) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t = load_item1()
    docs = list(zip(t.doc, t.item1_text))
    chunks = [(k, docs[k::n_proc]) for k in range(n_proc)]
    with Pool(n_proc) as p:
        p.map(_work, chunks)
    with open(OUT / "sentences.txt", "w") as fs, open(OUT / "sentence_ids.txt", "w") as fi:
        for k in range(n_proc):
            fs.write(open(OUT / f"part{k}.sents").read()); fi.write(open(OUT / f"part{k}.ids").read())


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 2)
