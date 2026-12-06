"""Restore the trained word2vec model and the parsed corpus from artifacts/ into data/w2v/
(the model is stored in two parts because GitHub limits files to 100 MB). Checks SHA-256 sums,
so the restored files are byte-for-byte those used in the manuscript."""
import gzip
import hashlib
import shutil
from pathlib import Path

A, W = Path("artifacts"), Path("data/w2v")


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def run() -> None:
    for d in ["models", "corpora", "parsed"]:
        (W / d).mkdir(parents=True, exist_ok=True)
    shutil.copy(A / "w2v.kv", W / "models/w2v.kv")
    with open(W / "models/w2v.kv.vectors.npy", "wb") as out:
        for part in sorted(A.glob("w2v.kv.vectors.npy.part*")):
            out.write(part.read_bytes())
    for src, dst in [("pass2.txt.gz", "corpora/pass2.txt"), ("sentence_ids.txt.gz", "parsed/sentence_ids.txt")]:
        with gzip.open(A / src, "rb") as fi, open(W / dst, "wb") as fo:
            shutil.copyfileobj(fi, fo)
    for line in open(A / "SHA256SUMS"):
        digest, name = line.split()
        assert _sha(Path(name)) == digest, f"checksum mismatch: {name}"
    print("Model and corpus restored and verified.")


if __name__ == "__main__":
    run()
