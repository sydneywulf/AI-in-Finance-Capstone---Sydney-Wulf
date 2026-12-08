"""How the human-coding samples in human_coding/ were drawn (run once, before any coding;
kept for transparency, not re-run by the notebook).
  labelling_sample  12 random words per rank band and dimension, shuffled (src.expansion.labelling_sample)
  audit_sample      4 hidden groups x 25 sentences, one per filing: seed-matched, model-added only,
                    digital but not AI, zero-AI-score filings with a broad keyword (recall)
  audit_recall2     25 further zero-score sentences without the keyword 'learning'
  specificity       40 fresh AI sentences, 20 called concrete and 20 vague by rule 2, shuffled"""
import random
import re

import pandas as pd

BROAD = r"automat|intelligen|smart|algorithm|predictive|autonomous|robot|cognitive"


def labelling():
    from src.expansion import labelling_sample
    kept = pd.read_parquet("supporting_files/intermediate/candidates_kept.parquet")
    return labelling_sample(kept)


def _pools():
    from src.dictionary import AVIAN, final_dictionary, make_dims_of, seeds
    D, S = final_dictionary(), seeds()
    f_main, f_seed = make_dims_of(D, S, True), make_dims_of(S, S, True)
    pools = {"seed": [], "expansion": [], "digital": []}; doc_ai = set()
    for sid, line in zip(open("data/w2v/parsed/sentence_ids.txt"), open("data/w2v/corpora/pass2.txt")):
        sid = sid.strip(); toks = [t for t in line.split() if not (t == "ai" and AVIAN.intersection(line.split()))]
        ai = [t for t in toks if "ai" in f_main(t)]
        if ai:
            doc_ai.add(sid.rsplit("_", 1)[0])
            if all("ai" in f_seed(t) for t in ai): pools["seed"].append(sid)
            elif not any("ai" in f_seed(t) for t in ai): pools["expansion"].append(sid)
        elif any("digital" in f_main(t) for t in toks): pools["digital"].append(sid)
    return pools, doc_ai


def _pick(lst, n, used):
    random.shuffle(lst); out = []
    for s in lst:
        d = s.rsplit("_", 1)[0]
        if d not in used: out.append(s); used.add(d)
        if len(out) == n: break
    return out


def _zero_score(docs, tmap, used, pattern, n):
    rows = []
    for doc in docs:
        c = [s for s in re.split(r"(?<=[.;])\s+|\n+|•", tmap[doc][:150_000]) if re.search(pattern, s, re.I) and 40 < len(s) < 600]
        if c: rows.append(dict(sid=doc, sentence=random.choice(c).strip())); used.add(doc)
        if len(rows) == n: break
    return rows


def audit():
    from src.text import load_item1, nlp, sentences
    random.seed(11)
    pools, doc_ai = _pools(); used = set(); sample = []
    for p in ["expansion", "seed", "digital"]:
        sample += [(p, s) for s in _pick(pools[p], 25, used)]
    t = load_item1(); tmap = dict(zip(t.doc, t.item1_text)); m = nlp()
    rows = [dict(pool=p, sid=sid, sentence=sentences(tmap[sid.rsplit("_", 1)[0]], m)[int(sid.rsplit("_", 1)[1])].text.strip().replace("_", "-"))
            for p, sid in sample]
    zero = [d for d in t.doc if d not in doc_ai and d not in used]; random.shuffle(zero)
    rows += [dict(pool="missed", **r) for r in _zero_score(zero, tmap, used, BROAD + "|learning", 25)]
    a = pd.DataFrame(rows).sample(frac=1, random_state=11).reset_index(drop=True); a.index.name = "id"
    random.seed(12)
    zero2 = [d for d in t.doc if d not in doc_ai and d not in used]; random.shuffle(zero2)
    r2 = pd.DataFrame(_zero_score(zero2, tmap, used, BROAD, 25)); r2.insert(0, "id", range(100, 100 + len(r2)))
    return a, r2


def specificity():
    s = pd.read_parquet("supporting_files/intermediate/ai_sentences.parquet")
    used = set(pd.read_csv("human_coding/audit_sample.csv").sid.str.split("_").str[:2].str.join("_"))
    s = s[~s.doc.isin(used) & s.text.str.len().between(60, 700)].sample(frac=1, random_state=13).drop_duplicates("doc")
    v = pd.concat([s[s.concrete_rule2].head(20), s[~s.concrete_rule2].head(20)]).sample(frac=1, random_state=13).reset_index(drop=True)
    v["id"] = v.index + 200
    return v
