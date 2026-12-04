"""Download and parse SEC EDGAR data for the care-culture capstone.

All functions use only free, public SEC endpoints:
  - Financial Statement Data Sets (quarterly zips) to define the sample universe
  - data.sec.gov submissions JSON to list each firm's 10-K filings
  - EDGAR Archives to fetch each 10-K's primary document

The SEC asks every client to identify itself (name + email in the User-Agent)
and to stay below 10 requests per second. `SecClient` enforces both.
"""

from __future__ import annotations

import io
import re
import time
import zipfile
from dataclasses import dataclass

import pandas as pd
import requests
from bs4 import BeautifulSoup

# --------------------------------------------------------------------------
# HTTP client with rate limiting and retries
# --------------------------------------------------------------------------


class SecClient:
    """Polite HTTP client for SEC endpoints (<= ~8 requests per second)."""

    def __init__(self, name: str, email: str, min_interval: float = 0.125, max_retries: int = 5):
        if not name or not email or "@" not in email:
            raise ValueError("The SEC requires a name and a valid email in the User-Agent.")
        self.session = requests.Session()
        self.session.headers.update(
            {"User-Agent": f"{name} {email}", "Accept-Encoding": "gzip, deflate"}
        )
        self.min_interval = min_interval
        self.max_retries = max_retries
        self._last = 0.0
        self.n_requests = 0
        self.n_errors = 0

    def get(self, url: str, timeout: int = 60) -> requests.Response:
        for attempt in range(self.max_retries):
            wait = self.min_interval - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()
            self.n_requests += 1
            try:
                r = self.session.get(url, timeout=timeout)
            except requests.RequestException:
                self.n_errors += 1
                time.sleep(2 ** attempt)
                continue
            if r.status_code == 200:
                return r
            self.n_errors += 1
            if r.status_code in (403, 429, 500, 502, 503, 504):
                time.sleep(2 ** attempt + 1)  # back off and retry
                continue
            r.raise_for_status()
        raise RuntimeError(f"Failed after {self.max_retries} attempts: {url}")


# --------------------------------------------------------------------------
# Universe: largest filers by FY2019 revenue (Financial Statement Data Sets)
# --------------------------------------------------------------------------

FSDS_URL = "https://www.sec.gov/files/dera/data/financial-statement-data-sets/{q}.zip"

# Revenue tags, in order of preference. The universe uses the maximum across
# them, which is robust to firms reporting one total under different tags.
REVENUE_TAGS = [
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
    "SalesRevenueNet",
    "SalesRevenueGoodsNet",
    "SalesRevenueServicesNet",
    "RevenuesNetOfInterestExpense",
    "InterestAndDividendIncomeOperating",
]


def load_fsds_quarter(client: SecClient, quarter: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (sub, revenue facts) for one FSDS quarter such as '2020q1'."""
    r = client.get(FSDS_URL.format(q=quarter), timeout=300)
    z = zipfile.ZipFile(io.BytesIO(r.content))
    sub = pd.read_csv(
        z.open("sub.txt"), sep="\t", dtype=str, encoding="latin-1",
        usecols=["adsh", "cik", "name", "sic", "countryba", "form", "period", "fy", "fp", "filed", "afs"],
    )
    sub = sub[(sub["form"] == "10-K") & (sub["fp"] == "FY")]
    keep = set(sub["adsh"])
    parts = []
    for chunk in pd.read_csv(
        z.open("num.txt"), sep="\t", dtype=str, encoding="latin-1", chunksize=500_000,
        on_bad_lines="skip",
    ):
        cols = chunk.columns
        c = chunk[chunk["adsh"].isin(keep) & chunk["tag"].isin(REVENUE_TAGS)]
        c = c[(c["qtrs"] == "4") & (c["uom"] == "USD")]
        # consolidated figures only (no co-registrant / segment breakdown)
        for col in ("coreg", "segments"):
            if col in cols:
                c = c[c[col].isna()]
        parts.append(c[["adsh", "tag", "ddate", "value"]])
    num = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["adsh", "tag", "ddate", "value"])
    return sub, num


def build_universe(client: SecClient, fiscal_year: int = 2019, n_firms: int = 1500,
                   quarters: list[str] | None = None) -> pd.DataFrame:
    """Largest `n_firms` 10-K filers by revenue for `fiscal_year`.

    Excludes blank-check companies (SIC 6770). Financials and utilities stay
    in the universe (they are excluded later, only from the outcome analysis).
    """
    if quarters is None:
        y = fiscal_year
        quarters = [f"{y}q3", f"{y}q4", f"{y + 1}q1", f"{y + 1}q2", f"{y + 1}q3", f"{y + 1}q4"]
    subs, nums = [], []
    for q in quarters:
        s, n = load_fsds_quarter(client, q)
        subs.append(s)
        nums.append(n)
        print(f"  {q}: {len(s):,} 10-K filings, {len(n):,} revenue facts")
    sub = pd.concat(subs, ignore_index=True)
    num = pd.concat(nums, ignore_index=True)
    sub = sub[sub["fy"] == str(fiscal_year)]
    # facts for the fiscal period itself (ddate = period end)
    num = num.merge(sub[["adsh", "period"]], on="adsh")
    num = num[num["ddate"] == num["period"]]
    num["value"] = pd.to_numeric(num["value"], errors="coerce")
    rev = num.groupby("adsh")["value"].max().rename("revenue").reset_index()
    u = sub.merge(rev, on="adsh", how="inner")
    u = u.sort_values("filed").drop_duplicates("cik", keep="first")  # original filing
    u["sic"] = pd.to_numeric(u["sic"], errors="coerce")
    u = u[(u["sic"] != 6770) & (u["revenue"] > 0)]
    u = u.sort_values("revenue", ascending=False).head(n_firms).reset_index(drop=True)
    u["cik"] = u["cik"].astype(int)
    u["revenue_rank"] = range(1, len(u) + 1)
    u = u.rename(columns={"revenue": "revenue_fy2019", "period": "period_fy2019"})
    return u[["cik", "name", "sic", "countryba", "afs", "revenue_fy2019", "revenue_rank", "period_fy2019"]]


# --------------------------------------------------------------------------
# Filing lists and documents
# --------------------------------------------------------------------------


def fiscal_year_from_period(report_date: str) -> int:
    """Compustat convention: fiscal years ending Jan-May belong to the prior year."""
    d = pd.Timestamp(report_date)
    return d.year - 1 if d.month <= 5 else d.year


def list_10k_filings(client: SecClient, cik: int, fy_min: int = 2019, fy_max: int = 2025) -> pd.DataFrame:
    """Original 10-K filings of one firm with fiscal years in [fy_min, fy_max]."""
    base = "https://data.sec.gov/submissions/"
    j = client.get(f"{base}CIK{cik:010d}.json").json()
    frames = [pd.DataFrame(j["filings"]["recent"])]
    for f in j["filings"].get("files", []):
        # older pages: only needed if they reach back into our period
        if f.get("filingTo", "9999") >= f"{fy_min}-06-01":
            frames.append(pd.DataFrame(client.get(base + f["name"]).json()))
    df = pd.concat(frames, ignore_index=True)
    df = df[df["form"] == "10-K"].copy()
    df = df[df["reportDate"].astype(str).str.len() == 10]
    if df.empty:
        return df
    df["fy"] = df["reportDate"].map(fiscal_year_from_period)
    df = df[(df["fy"] >= fy_min) & (df["fy"] <= fy_max)]
    df = df.sort_values("filingDate").drop_duplicates("fy", keep="first")
    df["cik"] = cik
    df["url"] = [
        f"https://www.sec.gov/Archives/edgar/data/{cik}/{a.replace('-', '')}/{p}"
        for a, p in zip(df["accessionNumber"], df["primaryDocument"])
    ]
    return df[["cik", "fy", "reportDate", "filingDate", "accessionNumber", "url"]].reset_index(drop=True)


def html_to_text(html: str) -> str:
    """Plain text of a 10-K HTML document, one block per line."""
    soup = BeautifulSoup(html, "lxml")
    for t in soup.find_all(["script", "style", "ix:header"]):
        t.decompose()
    text = soup.get_text("\n")
    text = text.replace("\xa0", " ").replace("​", "")
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    lines = [ln.strip() for ln in text.split("\n")]
    out, blank = [], False
    for ln in lines:
        if ln:
            out.append(ln)
            blank = False
        elif not blank:
            out.append("")
            blank = True
    return "\n".join(out)


# --------------------------------------------------------------------------
# Section extraction
# --------------------------------------------------------------------------

_ITEM1A = re.compile(r"(?i)item\s*1a\s*[\.\:\-–—]?\s*risk\s+factors")
_ITEM2 = re.compile(r"(?i)item\s*2\s*[\.\:\-–—]?\s*properties")


def extract_item1(text: str) -> str:
    """Item 1 (Business): the longest span between an 'Item 1' heading and the
    next 'Item 1A' (or 'Item 2') heading. Taking the longest span skips the
    table of contents, where the headings sit a few lines apart."""
    starts = [m.start() for m in re.finditer(r"(?i)item\s*1\s*[\.\:\-–—]?\s*business", text)]
    ends = [m.start() for m in _ITEM1A.finditer(text)] + [m.start() for m in _ITEM2.finditer(text)]
    # for each end, keep the latest start before it (drops table-of-contents lines)
    spans: dict[int, int] = {}
    for s in starts:
        nxt = [e for e in ends if e > s + 200]
        if nxt:
            e = min(nxt)
            spans[e] = max(spans.get(e, -1), s)
    if not spans:
        return ""
    e, s = max(((e, s) for e, s in spans.items()), key=lambda es: es[0] - es[1])
    return text[s:e]


# Headings that commonly follow the human capital section inside Item 1.
_AFTER_HC = [
    r"available information", r"information about our executive officers", r"executive officers",
    r"government regulation", r"regulation", r"regulatory matters", r"environmental",
    r"intellectual property", r"patents", r"seasonality", r"competition", r"corporate information",
    r"website", r"where you can find", r"properties", r"legal proceedings", r"insurance",
    r"research and development", r"raw materials", r"customers", r"backlog", r"corporate history",
    r"our corporate", r"company information", r"additional information", r"sustainability",
    r"cybersecurity", r"supervision and regulation",
]
_AFTER_HC_RE = re.compile(r"(?i)^(" + "|".join(_AFTER_HC) + r")\b.{0,60}$")
_HC_HEAD = re.compile(r"(?im)^\s*(our\s+)?(human\s+capital(\s+resources|\s+management)?|employees\s+and\s+human\s+capital(\s+resources)?|our\s+people|people\s+and\s+culture|employees)\s*[\.\:]?\s*$")


@dataclass
class HCResult:
    text: str
    method: str  # 'heading', 'fallback_employees', 'none'


def extract_human_capital(item1: str, max_words: int = 4000) -> HCResult:
    """Human capital subsection of Item 1.

    1. Find a heading line such as 'Human Capital' or 'Human Capital Resources'
       (preferred) or 'Employees'.
    2. End it at the next line that looks like a typical later Item 1 heading
       (short line matching `_AFTER_HC`), or after `max_words` words.
    3. If no heading is found, fall back to the paragraphs that mention
       employees, flagged as 'fallback_employees'.
    """
    lines = item1.split("\n")
    idx, method = None, "none"
    for pref in (r"human\s+capital", r"our\s+people|people\s+and\s+culture", r"employees"):
        for i, ln in enumerate(lines):
            if len(ln.split()) <= 8 and re.search(pref, ln, re.I) and _HC_HEAD.match(ln):
                idx, method = i, "heading"
                break
        if idx is not None:
            break
    if idx is None:
        paras = [p for p in item1.split("\n") if re.search(r"(?i)\bemployees?\b|\bworkforce\b|\bcolleagues\b|\bassociates\b", p) and len(p.split()) > 15]
        txt = "\n".join(paras)
        return HCResult(" ".join(txt.split()[:max_words]), "fallback_employees" if txt else "none")
    out, words = [], 0
    for ln in lines[idx + 1:]:
        if _AFTER_HC_RE.match(ln.strip()) and len(ln.split()) <= 10:
            break
        out.append(ln)
        words += len(ln.split())
        if words >= max_words:
            break
    return HCResult("\n".join(out).strip(), method)


_EMP = re.compile(
    r"(?i)(?:approximately|about|over|more than|nearly|a total of|employed|employ|had|have)?\s*"
    r"(\d{1,3}(?:,\d{3})+|\d{3,7})\s+(?:full[- ]time(?: equivalent)?\s+|total\s+|global\s+|worldwide\s+)?"
    r"(?:employees|associates|team members|colleagues|people|teammates|workers|personnel)"
)


def parse_employees(text: str) -> int | None:
    """First headcount stated in the text, e.g. 'approximately 12,300 employees'."""
    for m in _EMP.finditer(text):
        n = int(m.group(1).replace(",", ""))
        if 10 <= n <= 3_000_000:
            return n
    return None


CARE_PATTERN = re.compile(
    r"(?i)child\s?care|day\s?care|parental leave|maternity|paternity|caregiv|family leave|"
    r"dependent care|elder\s?care|fertility|adoption|lactation|mental health|well[- ]?being|"
    r"wellness|flexible work|flexible schedul|remote work|hybrid work|work[- ]life"
)


def care_hits(text: str) -> int:
    return len(CARE_PATTERN.findall(text))
