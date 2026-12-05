"""Expansion, automatic removal rule, blind labelling sample and curation list.

The removal rule (dictionaries/removal_rule.json) is applied automatically to
the ranked candidates before any human judgement. A candidate that contains a
care term is never removed automatically (compound-token rule). Terms that are
removed only in some contexts (equal-opportunity boilerplate such as
"pregnancy") are flagged for the curation session, with example sentences.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

# Care terms: a candidate containing one of these is never auto-removed.
CARE_TERMS = [
    "child", "daycare", "parent", "maternity", "paternity", "maternal", "paternal", "caregiv",
    "caretak", "elder", "dependent_care", "backup_care", "back_up_care", "adoption_leave", "bonding",
    "family_leave", "family_care", "sick_leave", "sick_time", "short_term_disability", "pregnancy_leave",
    "paid_pregnancy", "flexib", "flextime", "flex_time", "remote", "hybrid", "telework", "telecommut",
    "work_from_home", "work_life", "lactation", "nursing_mother",
]

RULES = {
    "general compensation and insurance": [
        r"insurance", r"^medical", r"dental", r"vision", r"long_term_disability", r"\bltd\b", r"401",
        r"retirement", r"pension", r"\bhsa\b", r"\bfsa\b", r"health_saving", r"spending_account",
        r"stock_purchase", r"\bespp\b", r"tuition", r"education_assistance", r"commut", r"^pet",
        r"vacation", r"holiday", r"paid_time_off", r"^pto$", r"^time_off$", r"^paid_leave$",
        r"jury", r"bereavement", r"military", r"severance", r"student_loan", r"discount", r"legal_",
    ],
    "financial family formation": [
        r"fertility", r"infertil", r"\bivf\b", r"in_vitro", r"vitro", r"egg_freez", r"cryopreserv",
        r"surroga", r"adoption_assist", r"adoption_reimburs", r"adoption_benefit", r"family_planning",
        r"^adoption$", r"gestation",
    ],
    "covid operations": [
        r"covid", r"pandemic", r"distanc", r"touchless", r"contactless", r"plexiglass", r"screening",
        r"\bppe\b", r"protective_equipment", r"sanitiz", r"cleaning", r"mask", r"vaccin", r"booster",
        r"return_to_office", r"temperature_check", r"quarantin", r"outbreak", r"virus",
    ],
}
FLAG_EEO = [r"pregnan", r"marital", r"familial", r"gender_identity", r"sexual_orientation", r"veteran",
            r"national_origin", r"ancestry", r"genetic_information", r"religion", r"creed"]


def rule_category(word: str) -> str | None:
    w = word.lower()
    if any(t in w for t in CARE_TERMS):
        return None
    for cat, pats in RULES.items():
        if any(re.search(p, w) for p in pats):
            return cat
    return None


def eeo_flag(word: str) -> bool:
    return any(re.search(p, word.lower()) for p in FLAG_EEO)


def ranked_candidates(wv, seeds: dict[str, list[str]], n: int = 500) -> pd.DataFrame:
    """Li et al.'s expansion: mean of normalised seed vectors, top-n by cosine;
    each word assigned to the dimension it is most similar to (deduplication)."""
    vocab = wv.key_to_index
    all_seeds = {w for ws in seeds.values() for w in ws}
    means = {}
    for dim, words in seeds.items():
        iv = [w for w in words if w in vocab]
        means[dim] = wv.get_mean_vector(iv, pre_normalize=True, post_normalize=True)
    norms = np.linalg.norm(wv.vectors, axis=1)
    sims = {d: wv.vectors @ m / norms for d, m in means.items()}
    rows = []
    for dim in seeds:
        order = np.argsort(-sims[dim])
        cands = [i for i in order if wv.index_to_key[i] not in all_seeds
                 and "[ner:" not in wv.index_to_key[i]][:n]
        for r, i in enumerate(cands, 1):
            w = wv.index_to_key[i]
            best = max(sims, key=lambda d: sims[d][i])
            rows.append(dict(dimension=dim, raw_rank=r, word=w, similarity=float(sims[dim][i]),
                             count=int(wv.get_vecattr(w, "count")), closest_dimension=best))
    df = pd.DataFrame(rows)
    df["assigned_elsewhere"] = df["closest_dimension"] != df["dimension"]
    df["auto_rule"] = df["word"].map(rule_category)
    df["eeo_flag"] = df["word"].map(eeo_flag)
    return df


def after_rules(df: pd.DataFrame) -> pd.DataFrame:
    """Candidates that survive deduplication and the automatic rule, re-ranked."""
    keep = df[~df.assigned_elsewhere & df.auto_rule.isna()].copy()
    keep["rank"] = keep.groupby("dimension").cumcount() + 1
    return keep


BANDS = [(1, 50), (51, 100), (101, 200), (201, 500)]


def labelling_sample(kept: pd.DataFrame, per_band: int = 12, seed: int = 7) -> pd.DataFrame:
    out = []
    for dim, g in kept.groupby("dimension"):
        for lo, hi in BANDS:
            b = g[g["rank"].between(lo, hi)]
            if len(b):
                out.append(b.sample(min(per_band, len(b)), random_state=seed).assign(band=f"{lo}-{hi}"))
    s = pd.concat(out)
    return s.sample(frac=1, random_state=seed).reset_index(drop=True)
