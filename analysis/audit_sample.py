"""Human audit sample (Sautner et al. style), drawn before any coding.
Four pools of 25 sentences, one sentence per filing, shuffled together:
  seed      - dependent-care/flexibility sentences matched only through seed words
  expansion - dependent-care/flexibility sentences matched only through words the
              model added (not seeds, no seed component): the machine-learning step
  wellbeing - sentences matched by the wellbeing dictionary
  missed    - sentences from filings with zero dependent-care and flexibility score
              that contain a broad care keyword (recall check)
The coder sees only the sentence; pool labels are stored separately."""
import json, random, re, sys
import pandas as pd
from src.dictionary_final import _contains, PART2_REMOVE
from src.curation import rule_category
from src.measure import seeds, HYPHEN, BULLET
from src.panel import load_text
random.seed(11)
D = json.load(open("dictionaries/final_dictionary.json")); S = seeds()
def kind(tok, dim):
    if tok in S[dim] or ("_" in tok and any(_contains(tok, s) for s in S[dim])):
        return "seed" if tok not in PART2_REMOVE and rule_category(tok) is None or tok in S[dim] else None
    return "exp" if tok in D[dim] else None
ids = open("data/w2v/parsed/sentence_ids.txt").read().split()
pools = {"seed": [], "expansion": [], "wellbeing": []}
doc_has = {}
for sid, line in zip(ids, open("data/w2v/corpora/pass2.txt")):
    toks = line.split(); doc = sid.rsplit("_", 1)[0]
    k = {kind(t, d) for t in toks for d in ("dependent_care", "time_flexibility")} - {None}
    if k: doc_has[doc] = True
    if k == {"seed"}: pools["seed"].append(sid)
    elif k == {"exp"}: pools["expansion"].append(sid)
    if any(t in D["wellbeing_contrast"] for t in toks): pools["wellbeing"].append(sid)
def pick(lst, n, used):
    random.shuffle(lst); out = []
    for s in lst:
        d = s.rsplit("_", 1)[0]
        if d not in used: out.append(s); used.add(d)
        if len(out) == n: break
    return out
used = set(); sample = []
for p in ["expansion", "seed", "wellbeing"]:
    sample += [(p, s) for s in pick(pools[p], 25, used)]
# missed pool: zero-score filings with a broad keyword in the raw text
text = load_text(); text["doc"] = text.cik.astype(str) + "_" + text.fy.astype(str)
zero = text[~text.doc.isin(doc_has) & text.hc_text.fillna("").str.len().gt(0)]
broad = re.compile(r"parent|maternity|paternity|child|elder|caregiv|family leave|flexib|remote|work from home|hybrid|part-time", re.I)
cands = []
for _, r in zero.sample(frac=1, random_state=11).iterrows():
    if r.doc in used: continue
    sents = [s.strip() for s in re.split(r"(?<=[.;])\s+|\n+|•", r.hc_text) if broad.search(s or "")]
    if sents: cands.append((r.doc, random.choice(sents))); used.add(r.doc)
    if len(cands) == 25: break
# raw text for the other pools: re-segment the sampled filings exactly as the pipeline did
import spacy
nlp = spacy.load("en_core_web_sm")
need = {}
for p, s in sample:
    doc, n = s.rsplit("_", 1); need.setdefault(doc, []).append((p, s, int(n)))
tmap = dict(zip(text.doc, text.hc_text))
rows = []
for doc, items in need.items():
    t = BULLET.sub(". ", tmap[doc]); t = HYPHEN.sub("_", t)
    sents = list(nlp(t).sents)
    for p, s, n in items:
        raw = sents[n].text if n < len(sents) else None
        rows.append(dict(pool=p, sid=s, doc=doc, sentence=raw))
rows += [dict(pool="missed", sid=None, doc=d, sentence=s) for d, s in cands]
out = pd.DataFrame(rows).sample(frac=1, random_state=3).reset_index(drop=True)
out["item"] = range(1, len(out) + 1)
out["sentence"] = out.sentence.str.replace("_", "-").str.replace(r"\s+", " ", regex=True).str.strip()
out.to_csv("outputs/curation/audit_key.csv", index=False)
print(out.pool.value_counts()); print(out.sentence.str.len().describe())
