"""Specificity ('talk vs substance') rules, kept for the record: both were fixed before
validation and both FAILED it (Section 3.1, Table 1). Neither is used in the outcome tests.
  Rule 1: concrete if the AI sentence has a number, a product name (marked (R)/(TM) or a
          proper noun) or a use verb followed by a purpose.
  Rule 2 (after concreteness was redefined as 'states what the AI does'): concrete if an AI
          term is linked to a task verb (detect, predict, extract, generate, ...).
Also extracts every AI sentence (raw text) for validation sampling.
Usage: python -m src.specificity [n_processes]"""
from __future__ import annotations

import re
import sys
from collections import defaultdict
from multiprocessing import Pool

import pandas as pd

GENERIC = {"ai", "ml", "genai", "gen", "generative", "artificial", "intelligence", "machine", "learning", "llm", "llms",
           "agentic", "company", "we", "our", "the", "u.s.", "us", "eu", "item", "table", "contents", "inc", "corporation",
           "nlp", "natural", "language", "processing", "deep", "neural", "networks", "network", "computer", "vision",
           "cloud", "data", "digital", "solutions", "platform", "technologies", "technology", "january", "february",
           "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"}
NUM = re.compile(r"(\$\s?\d|\d+(\.\d+)?\s?%|\b\d[\d,]*(\.\d+)?\b)")
YEAR = re.compile(r"\b(19|20)\d{2}\b|\bitem\s+\d+[a-z]?\b", re.I)
DEPLOY = re.compile(r"\b(use[sd]?|using|utiliz\w*|employ\w*|deploy\w*|launch\w*|introduc\w*|power(?:s|ed)? by|built|"
                    r"develop(?:s|ed)?|appl(?:y|ies|ied)|leverag\w*|incorporat\w*|integrat\w*)\b.*?\b(to \w+|for \w+|that "
                    r"(?:enable|allow|help)s?)\b", re.I)

def concrete_rule1(sent_doc) -> bool:
    """Rule 1 (failed validation): a number, a marked or proper-noun product name, or a use verb with a purpose."""
    txt = sent_doc.text
    if NUM.search(YEAR.sub(" ", txt)): return True
    if "®" in txt or "™" in txt: return True
    for i, w in enumerate(sent_doc):
        if i > 0 and w.pos_ == "PROPN" and w.text[:1].isupper() and w.text.lower().strip(".") not in GENERIC: return True
    return bool(DEPLOY.search(txt))


# ---------------------------------------------------------------- rule 2
AI_RAW = re.compile(r"\b(A\.?I\.?|artificial intelligence|machine[\s-]?learning|deep[\s-]learning|neural[\s-]networks?|"
                    r"generative|gen[\s-]?ai|large[\s-]language[\s-]models?|LLMs?|natural[\s-]language[\s-](?:processing|understanding)|"
                    r"NLP|NLU|computer[\s-]vision|chat[\s-]?bots?|facial[\s-]recognition|agentic|ML|virtual[\s-]assistants?|"
                    r"AI[\s-](?:powered|driven|enabled|based))\b", re.I)
TASK = (r"(detect|identif|predict|forecast|recommend|personaliz|personalis|classif|categoriz|extract|generat|creat|"
        r"automat|optimi|analy[sz]|quantif|monitor|block|prevent|screen|scan|translat|transcrib|summari|diagnos|find|"
        r"search|match|route|answer|respond|draft|write|writ|design|score|flag|recogni|sort|inspect|map|price|schedul|"
        r"assess|estimat|target|segment|surface|retriev|interpret|understand|converse|chat|resolv|triag|simulat|"
        r"train|label|tag|read|review|verif|authenticat|navigat|drive autonomously|locat|count|measur|engage|"
        r"suggest|answer|code|test|debug|process)\w*")
LINK_A = re.compile(r"\b(to|that|which|for|designed to|in order to|allows?|enables?|helps?)\b\W+(?:\w+\W+){0,6}?" + TASK + r"\b", re.I)
USE = re.compile(r"\b(using|uses?|used|employ\w*|leverag\w*|appl(?:y|ies|ying)|powered by|built on)\b", re.I)
TASK_RE = re.compile(r"\b" + TASK + r"\b", re.I)

def concrete_rule2(text: str) -> bool:
    """Rule 2 (failed validation): an AI term linked to a task verb."""
    t = " ".join(text.split())
    for m in AI_RAW.finditer(t):
        if m.group(0) in ("ML", "ml") and not re.search(r"\bML\b", m.group(0)):
            continue
        if LINK_A.search(t[m.end(): m.end() + 120]):
            return True
        if USE.search(t[max(0, m.start() - 60): m.start()]) and TASK_RE.search(t[m.end(): m.end() + 150]):
            return True
    return False


# ---------------------------------------------------------------- AI sentences in raw text
def ai_sentence_ids() -> dict:
    from .dictionary import AVIAN, final_dictionary, make_dims_of, seeds
    f = make_dims_of(final_dictionary(), seeds(), True); out = defaultdict(dict)
    for sid, line in zip(open("data/w2v/parsed/sentence_ids.txt"), open("data/w2v/corpora/pass2.txt")):
        toks = line.split(); av = bool(AVIAN.intersection(toks))
        n = sum(1 for t in toks if "ai" in f(t) and not (t == "ai" and av))
        if n:
            doc, j = sid.strip().rsplit("_", 1); out[doc][int(j)] = n
    return out


def _work(args):
    from .text import load_item1, nlp, sentences
    ids, docs = args
    tmap = load_item1().set_index("doc").item1_text
    model, rows = nlp(), []
    for doc in docs:
        for j, s in enumerate(sentences(tmap[doc], model)):
            if j in ids[doc]:
                rows.append(dict(doc=doc, j=j, n_ai=ids[doc][j], concrete_rule1=concrete_rule1(s),
                                 text=s.text.strip().replace("_", "-")[:1000]))
    return rows


def run(n_proc: int = 2) -> pd.DataFrame:
    ids = ai_sentence_ids(); docs = sorted(ids)
    with Pool(n_proc) as p:
        parts = p.map(_work, [(ids, docs[k::n_proc]) for k in range(n_proc)])
    s = pd.DataFrame([r for part in parts for r in part])
    s["concrete_rule2"] = s.text.map(concrete_rule2)
    s.to_parquet("supporting_files/intermediate/ai_sentences.parquet")
    return s


if __name__ == "__main__":
    s = run(int(sys.argv[1]) if len(sys.argv) > 1 else 2)
    print(len(s), s[["concrete_rule1", "concrete_rule2"]].mean().round(3).to_dict())
