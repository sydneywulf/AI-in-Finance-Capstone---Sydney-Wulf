"""Human audit results: precision by pool, recall check, inter-rater agreement."""
import json, pandas as pd
from sklearn.metrics import cohen_kappa_score
a = pd.read_csv("outputs/curation/audit_key.csv")
her = json.load(open("outputs/curation/researcher_audit_codes.json"))
cl = set(json.load(open("outputs/curation/claude_audit_codes.json"))["yes"])
a["researcher"] = a["item"].map(lambda i: her[str(i)] == "Y").astype(int)
a["claude"] = a["item"].isin(cl).astype(int)
t = a.groupby("pool")[["researcher", "claude"]].mean().round(2)
t["n"] = a.groupby("pool").size()
print(t.reindex(["seed", "expansion", "wellbeing", "missed"]))
print("agreement", round((a.researcher == a.claude).mean(), 2), "kappa", round(cohen_kappa_score(a.researcher, a.claude), 2))
print(a[a.researcher != a.claude][["item", "pool", "researcher", "claude", "sentence"]].assign(sentence=lambda x: x.sentence.str[:110]).to_string(index=False))
a.to_csv("outputs/curation/audit_round1.csv", index=False)
t.to_csv("outputs/tables/audit_precision.csv")
