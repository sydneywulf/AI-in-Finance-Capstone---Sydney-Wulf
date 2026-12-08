"""Validation of the measure (Sections 2.2-2.3 and 3.1, Table 1). Recomputes, from the stored
human codes in human_coding/:
  1. blind labelling of rank bands: agreement (Cohen's kappa) and dictionary size N (50% rule);
  2. human audit: share of sentences describing the firm's own AI per hidden group, recall, kappa;
  3. the two specificity rules against the human concrete/vague codes (both failed).
Reconciliation: after discussing each disagreement, the researcher accepted the second rater's
reading in every case (sentence 63, left blank by the researcher, takes the second rater's code)."""
import json
import re

import pandas as pd
from sklearn.metrics import cohen_kappa_score

H = "human_coding"
BANDS = ["1-50", "51-100", "101-200", "201-500"]


def _codes(name):
    return {int(k): v for k, v in json.load(open(f"{H}/{name}")).items()}


def labelling():
    k = pd.read_csv(f"{H}/labelling_sample.csv")
    r, c = _codes("labels_researcher.json"), _codes("labels_claude.json")
    k["researcher"] = [int(str(r[i]).upper() == "Y") for i in k.id]; k["claude"] = [c[i] for i in k.id]
    k["reconciled"] = k.claude
    agree = pd.DataFrame([dict(dimension=d, kappa=cohen_kappa_score(g.researcher, g.claude), agreement=(g.researcher == g.claude).mean(),
                               n=len(g)) for d, g in k.groupby("dimension")])
    bands = k.groupby(["dimension", "band"])[["researcher", "claude", "reconciled"]].mean().unstack(0).reindex(BANDS)
    N = {}
    for d in ["ai", "digital"]:
        share = bands["reconciled"][d]; ok = [b for b in BANDS if share[b] >= 0.5]
        N[d] = int(ok[-1].split("-")[1]) if ok and ok == BANDS[:len(ok)] else (int(ok[-1].split("-")[1]) if ok else 0)
    return agree, bands, N


def audit():
    a = pd.read_csv(f"{H}/audit_sample.csv"); s = pd.read_csv(f"{H}/audit_sample_recall2.csv")
    r, c = _codes("audit_codes_researcher.json"), _codes("audit_codes_claude.json")
    a = pd.concat([a, s.assign(pool="missed2")], ignore_index=True)
    a["r_ai"] = [r[i][0] for i in a.id]; a["r_cv"] = [r[i][1] for i in a.id]
    a["c_ai"] = [c[i][0] for i in a.id]; a["c_cv"] = [c[i][1] for i in a.id]
    a["final_ai"], a["final_cv"] = a.c_ai, a.c_cv                        # reconciled
    other = re.compile(r"automat|intelligen|smart|algorithm|predictive|autonomous|robot|cognitive", re.I)
    a["learning_only"] = (a.pool == "missed") & ~a.sentence.map(lambda x: bool(other.search(x)))
    grp = a.assign(group=a.pool.replace({"missed2": "missed"}))
    grp = grp[~grp.learning_only]
    shares = grp.groupby("group").agg(sentences=("id", "size"), own_ai_share=("final_ai", lambda x: (x == "Y").mean()))
    coded = a[a.r_ai != ""]
    both = a[(a.r_ai == "Y") & (a.c_ai == "Y")]
    kappas = {"audit AI, original codes": (cohen_kappa_score(coded.r_ai, coded.c_ai), (coded.r_ai == coded.c_ai).mean(), len(coded)),
              "audit C/V, human raters": (cohen_kappa_score(both.r_cv, both.c_cv), (both.r_cv == both.c_cv).mean(), len(both))}
    a.to_csv("supporting_files/intermediate/audit_coded.csv", index=False)
    return shares, kappas, a


def specificity(a):
    """Rule 1 against the reconciled audit codes (sentences coded AI); rule 2 on the fresh sample."""
    from src.specificity import concrete_rule1, concrete_rule2
    from src.text import nlp
    m = nlp(); y = a[a.final_ai == "Y"]
    r1 = ["C" if concrete_rule1(m(" ".join(t.split()))) else "V" for t in y.sentence]
    f = pd.read_csv(f"{H}/specificity_sample.csv")
    rr, cc = _codes("specificity_codes_researcher.json"), _codes("specificity_codes_claude.json")
    f["researcher"] = f.id.map(rr); f["claude"] = f.id.map(cc); f["rule2"] = ["C" if concrete_rule2(t) else "V" for t in f.text]
    out = {"rule 1 vs reconciled audit codes": (cohen_kappa_score(y.final_cv, r1), (y.final_cv == pd.Series(r1, index=y.index)).mean(), len(y)),
           "fresh sample, human raters": (cohen_kappa_score(f.researcher, f.claude), (f.researcher == f.claude).mean(), len(f)),
           "rule 2 vs researcher": (cohen_kappa_score(f.researcher, f.rule2), (f.researcher == f.rule2).mean(), len(f)),
           "rule 2 vs second rater": (cohen_kappa_score(f.claude, f.rule2), (f.claude == f.rule2).mean(), len(f))}
    return out


def run():
    agree, bands, N = labelling()
    shares, kappas, a = audit()
    kappas.update(specificity(a))
    k = pd.DataFrame(kappas, index=["kappa", "agreement", "n"]).T
    k.to_csv("outputs/tables/validation_agreement.csv"); shares.to_csv("outputs/tables/validation_audit_shares.csv")
    agree.to_csv("outputs/tables/validation_labelling.csv", index=False)
    return agree, bands, N, shares, k


if __name__ == "__main__":
    agree, bands, N, shares, k = run()
    print(agree.round(2)); print(bands.round(2)); print("N =", N); print(shares.round(2)); print(k.round(2))
