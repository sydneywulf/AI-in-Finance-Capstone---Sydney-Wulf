"""Specificity score (planned variant D): concrete care commitments vs general statements.
Rules frozen 5 Dec 2026 before any specificity-outcome relationship was estimated.

A care sentence mentions dependent care or time flexibility. It is *concrete* if it also states
a quantity (weeks, days, months, hours, a percentage, a dollar amount), full pay, or a named,
specific programme (on-site or subsidised child care, child-care centre, back-up care, lactation
rooms, reimbursements or stipends)."""
import re
import pandas as pd

CARE = re.compile(r"parental|maternity|paternity|family leave|caregiv|child[\s-]?care|day[\s-]?care|elder[\s-]?care|"
                  r"dependent care|back[\s-]?up care|adoption leave|bonding leave|flexib\w* (?:work|schedul|hour|arrangement|time)|"
                  r"flextime|remote work|work(?:ing)? remotely|work(?:ing)? from home|hybrid|telework|telecommut|job[\s-]shar|"
                  r"part[\s-]time (?:schedule|option)|compressed work", re.I)
CONCRETE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:-\s*)?(?:weeks?|days?|months?|hours?)\b|\b(?:one|two|three|four|five|six|eight|ten|twelve|sixteen|twenty)\s*(?:\(\d+\)\s*)?(?:weeks?|months?|days?)\b|"
                      r"\d+(?:\.\d+)?\s*%|\bpercent\b|\$\s?\d|fully[\s-]paid|100\s*%\s*(?:paid|of)|"
                      r"on[\s-]?site (?:child|day)[\s-]?care|(?:child|day)[\s-]?care (?:center|centre|facilit)|subsidi[sz]ed (?:child|day|back)|"
                      r"back[\s-]?up (?:child|dependent|elder|family|adult)?[\s-]?care|lactation|reimburs|stipend", re.I)
SPLIT = re.compile(r"(?<=[.;])\s+|\n+|•|●|◦")


def sentences(text: str) -> list[str]:
    return [s.strip() for s in SPLIT.split(text or "") if len(s.strip()) > 20]


def score(text: str, words: float) -> dict:
    care = [s for s in sentences(text) if CARE.search(s)]
    conc = [s for s in care if CONCRETE.search(s)]
    w = words if words and words > 0 else float("nan")
    return dict(care_sentences=len(care), concrete_sentences=len(conc),
                specific_care=len(conc) / w * 1000, concrete_share=(len(conc) / len(care)) if care else float("nan"))
