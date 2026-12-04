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
import threading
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
        self.headers = {"User-Agent": f"{name} {email}", "Accept-Encoding": "gzip, deflate"}
        self.min_interval = min_interval
        self.max_retries = max_retries
        self._last = 0.0
        self._lock = threading.Lock()      # one shared rate limit across threads
        self._local = threading.local()    # one HTTP session per thread
        self.n_requests = 0
        self.n_errors = 0

    @property
    def session(self) -> requests.Session:
        if not hasattr(self._local, "s"):
            self._local.s = requests.Session()
            self._local.s.headers.update(self.headers)
        return self._local.s

    def _throttle(self) -> None:
        with self._lock:
            wait = self.min_interval - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()
            self.n_requests += 1

    def get(self, url: str, timeout: int = 60) -> requests.Response:
        for attempt in range(self.max_retries):
            self._throttle()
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


def get_submissions(client: SecClient, cik: int, fy_min: int = 2019) -> tuple[dict, pd.DataFrame]:
    """Firm metadata (name, SIC, tickers, exchanges) and its filing history."""
    base = "https://data.sec.gov/submissions/"
    j = client.get(f"{base}CIK{cik:010d}.json").json()
    frames = [pd.DataFrame(j["filings"]["recent"])]
    for f in j["filings"].get("files", []):
        # older pages: only needed if they reach back into our period
        if f.get("filingTo", "9999") >= f"{fy_min}-06-01":
            frames.append(pd.DataFrame(client.get(base + f["name"]).json()))
    meta = {
        "cik": cik, "name_current": j.get("name"), "sic_current": j.get("sic"),
        "tickers": "|".join(j.get("tickers") or []), "exchanges": "|".join(e or "" for e in (j.get("exchanges") or [])),
        "state_inc": j.get("stateOfIncorporation"), "fiscal_year_end": j.get("fiscalYearEnd"),
    }
    return meta, pd.concat(frames, ignore_index=True)


def tenk_filings(cik: int, hist: pd.DataFrame, fy_min: int = 2019, fy_max: int = 2025) -> pd.DataFrame:
    """Original 10-K filings (no amendments) with fiscal years in [fy_min, fy_max];
    if a firm filed two 10-Ks for one fiscal year, the first is kept."""
    df = hist[hist["form"] == "10-K"].copy()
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


def list_10k_filings(client: SecClient, cik: int, fy_min: int = 2019, fy_max: int = 2025) -> pd.DataFrame:
    """Original 10-K filings of one firm with fiscal years in [fy_min, fy_max]."""
    _, hist = get_submissions(client, cik, fy_min)
    return tenk_filings(cik, hist, fy_min, fy_max)


_BLOCK_TAGS = {"p", "div", "br", "tr", "li", "table", "h1", "h2", "h3", "h4", "h5", "h6",
               "ul", "ol", "section", "article", "title", "center", "blockquote", "pre", "hr"}


def html_to_text(html: str) -> str:
    """Plain text of a 10-K HTML document.

    Line breaks are inserted only after block elements (paragraphs, divs, table
    rows), so words split across inline <span> or <font> tags stay whole.
    Table cells are separated by a space. Hidden inline-XBRL headers are removed.
    """
    import lxml.html
    if isinstance(html, bytes):
        html = html.decode("utf-8", errors="replace")
    html = re.sub(r"(?is)<ix:header>.*?</ix:header>", " ", html)
    html = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", html)
    html = re.sub(r"^\s*<\?xml[^>]*>", "", html)
    try:
        root = lxml.html.fromstring(html)
    except Exception:
        return ""
    for el in root.iter():
        if not isinstance(el.tag, str):
            continue
        tag = el.tag.split("}")[-1].lower()
        if tag in _BLOCK_TAGS:
            el.tail = "\n" + (el.tail or "")
        elif tag in ("td", "th"):
            el.tail = " " + (el.tail or "")
    text = root.text_content()
    text = text.replace("\xa0", " ").replace("\u200b", "").replace("\u2009", " ")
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

# Item headings at the start of a line (body or table of contents). References
# inside the text ("see Item 1A, Risk Factors") are not at a line start.
_ITEM1_START = re.compile(r"(?im)^\s*item\s*1\s*[\.\:\-–—]?\s*(?:\n\s*)?business\b")
_ITEM1_END = re.compile(r"(?im)^\s*item\s*(?:1a\s*[\.\:\-–—]?\s*(?:\n\s*)?risk\s+factors|1b\b|2\s*[\.\:\-–—]?\s*(?:\n\s*)?(?:description\s+of\s+)?properties)")


def extract_item1(text: str) -> str:
    """Item 1 (Business): the longest span from an 'Item 1. Business' heading to
    the next 'Item 1A' / 'Item 1B' / 'Item 2' heading (headings must start a
    line). For each end, the latest start before it is used, which skips the
    table of contents."""
    starts = [m.start() for m in _ITEM1_START.finditer(text)]
    ends = [m.start() for m in _ITEM1_END.finditer(text)]
    spans: dict[int, int] = {}
    for s in starts:
        nxt = [e for e in ends if e > s + 200]
        if nxt:
            e = min(nxt)
            spans[e] = max(spans.get(e, -1), s)
    if not spans:
        return ""
    e, s = max(spans.items(), key=lambda es: es[0] - es[1])
    return text[s:e]


# A human capital heading: a short line naming the section.
_HC_HEAD = re.compile(
    r"(?i)^(?:item\s*1\.?\s*)?(?:our\s+)?(?:human\s+capital\b.*|employees(?:\s+and\s+human\s+capital.*)?|"
    r"our\s+people|people(?:\s+and\s+culture)?|our\s+employees|workforce|our\s+workforce|"
    r"people\s+and\s+culture|team\s+members|our\s+team\s+members|associates|our\s+associates)\s*[\.\:]?$"
)
# Headings that commonly follow the human capital section.
_AFTER_HC = [
    r"available information", r"information about (?:our )?executive officers", r"executive officers",
    r"(?:government |governmental )?regulation", r"regulatory", r"environmental", r"intellectual property",
    r"patents", r"trademarks", r"seasonality", r"competition", r"corporate information", r"website",
    r"where you can find", r"properties", r"legal proceedings", r"insurance", r"research and development",
    r"raw materials", r"customers", r"backlog", r"corporate history", r"our corporate", r"company information",
    r"additional information", r"cybersecurity", r"supervision and regulation", r"item\s*1a", r"item\s*2",
    r"forward[- ]looking", r"segment", r"geographic", r"suppliers", r"marketing", r"distribution",
    r"government contracts", r"climate", r"sustainability",
]
_AFTER_HC_RE = re.compile(r"(?i)^(?:" + "|".join(_AFTER_HC) + r")\w*\b")
# Vocabulary of human capital subheadings (benefits, culture, safety, ...). A
# short heading line without any of these words ends the section.
_HC_VOCAB = re.compile(
    r"(?i)employ|people|talent|divers|inclusi|equit|belong|benefit|compensat|pay\b|reward|health|safety|"
    r"well|culture|engag|develop|training|learning|labor|labour|union|recruit|retention|retain|workforce|"
    r"values|communit|career|leader|hiring|workplace|human|team|associate|colleague|family|parent|child|"
    r"care|flexib|hybrid|remote|volunteer|ethic|conduct|succession|turnover|attract|growth\s+and|"
    r"covid|pandemic|demographic|headcount|staff|personnel|crew|member|humans|dei\b|d&i|ie&d|purpose|"
    r"mission|philanthrop|giving|education|tuition|mentor|survey|listening|voice|recognition|perform"
)


@dataclass
class HCResult:
    text: str
    method: str  # 'heading', 'fallback_employees', 'none'


def _is_toc_entry(lines: list[str], i: int) -> bool:
    """A heading in a table of contents is followed within 3 lines by a page
    number and no line of running text."""
    for ln in lines[i + 1:i + 4]:
        if len(ln.split()) >= 12:
            return False
    nxt = " ".join(lines[i + 1:i + 3])
    return bool(re.search(r"(?:^|\s)(?:\d{1,3}|[A-Z]-\d{1,3})(?:\s|$)", nxt)) or not nxt.strip()


def _looks_like_heading(lines: list[str], i: int) -> bool:
    """Short title line (<= 8 words, no final period, capitalised) followed by
    running text."""
    st = lines[i].strip()
    if not st or len(st.split()) > 8 or st.endswith((".", ",", ";")) or not st[0].isupper():
        return False
    if re.fullmatch(r"[\d\W]+|table of contents", st, re.I):
        return False
    for ln in lines[i + 1:i + 4]:
        if len(ln.split()) >= 15:
            return True
    return False


def extract_human_capital(text: str, max_words: int = 3000) -> HCResult:
    """Human capital section, searched in the text given (Item 1, or the whole
    filing when Item 1 was not found).

    1. Candidate headings: short lines matching `_HC_HEAD`; 'human capital'
       headings are preferred over 'employees' / 'our people'. Table-of-contents
       entries are skipped.
    2. The section ends at the next short line that looks like a typical later
       Item 1 heading (`_AFTER_HC`), or after `max_words` words.
    3. Without a heading, the paragraphs that mention employees are used and
       flagged 'fallback_employees'.
    """
    lines = text.split("\n")
    cands = [i for i, ln in enumerate(lines) if 0 < len(ln.split()) <= 10 and _HC_HEAD.match(ln.strip())]
    cands = [i for i in cands if not _is_toc_entry(lines, i)]
    hc_first = [i for i in cands if re.search(r"(?i)human\s+capital", lines[i])]
    idx = (hc_first or cands or [None])[0]
    if idx is None:
        paras = [p for p in lines if len(p.split()) > 15 and re.search(
            r"(?i)\bemployees?\b|\bworkforce\b|\bcolleagues\b|\bassociates\b|\bteam members\b", p)]
        txt = "\n".join(paras)
        return HCResult(" ".join(txt.split()[:max_words]), "fallback_employees" if txt else "none")
    out, words = [], 0
    for ln in lines[idx + 1:]:
        st = ln.strip()
        if st and len(st.split()) <= 10 and _AFTER_HC_RE.match(st):
            break
        if (words >= 150 and len(st.split()) >= 2 and not _HC_VOCAB.search(st)
                and _looks_like_heading(lines, idx + 1 + len(out))):
            break
        out.append(ln)
        words += len(ln.split())
        if words >= max_words:
            break
    return HCResult("\n".join(out).strip(), "heading")


_NUM = r"(\d{1,3}(?:,\d{3})+|\d{2,7}(?:\.\d)?(?:\s*(?:thousand|million))?)"
_EMP_PATTERNS = [
    re.compile(r"(?i)" + _NUM + r"\s*\]?\s+(?:full[- ]time(?:[- ]equivalent)?\s+|total\s+|global\s+|worldwide\s+|active\s+|"
               r"permanent\s+|regular\s+|u\.s\.\s+(?:-based\s+)?)?(?:employees|associates|team\s+members|colleagues|"
               r"people|teammates|workers|personnel|persons|individuals|staff)"),
    re.compile(r"(?i)employ(?:ed|s)?\s+(?:a\s+total\s+of\s+|approximately\s+|about\s+|over\s+|more\s+than\s+|nearly\s+|"
               r"roughly\s+|some\s+)?" + _NUM),
    re.compile(r"(?i)" + _NUM + r"\s+(?:[a-z\-\.]+\s+){1,4}(?:employees|associates|team\s+members|colleagues|teammates|"
               r"workers|persons|individuals)"),
    re.compile(r"(?i)(?:workforce|headcount|employee\s+base)\s+(?:of|was|totaled|totalled|consisted\s+of|included)\s+"
               r"(?:approximately\s+|about\s+|over\s+|more\s+than\s+|nearly\s+)?" + _NUM),
]


def _to_int(s: str) -> int | None:
    s = s.lower().replace(",", "").strip()
    mult = 1
    if "thousand" in s:
        mult, s = 1_000, s.replace("thousand", "")
    elif "million" in s:
        mult, s = 1_000_000, s.replace("million", "")
    try:
        return int(float(s.strip()) * mult)
    except ValueError:
        return None


def parse_employees(text: str) -> int | None:
    """Headcount stated in the text: the earliest match of any pattern, e.g.
    'approximately 12,300 employees', 'employed 2,293 persons',
    'a workforce of approximately 9,600'. Values outside 10 to 3,000,000
    (years, dollar amounts) are ignored."""
    best = None
    for pat in _EMP_PATTERNS:
        for m in pat.finditer(text):
            n = _to_int(m.group(1))
            if n is None or not (10 <= n <= 3_000_000) or (1990 <= n <= 2030 and "," not in m.group(1)):
                continue
            if best is None or m.start() < best[0]:
                best = (m.start(), n)
            break
    return best[1] if best else None


CARE_PATTERN = re.compile(
    r"(?i)child\s?care|day\s?care|parental leave|maternity|paternity|caregiv|family leave|"
    r"dependent care|elder\s?care|fertility|adoption|lactation|mental health|well[- ]?being|"
    r"wellness|flexible work|flexible schedul|remote work|hybrid work|work[- ]life"
)


def care_hits(text: str) -> int:
    return len(CARE_PATTERN.findall(text))


# --------------------------------------------------------------------------
# One filing, end to end
# --------------------------------------------------------------------------


def process_filing(client: SecClient, rec: dict) -> dict:
    """Download one 10-K and return its Item 1 text, human capital section,
    extraction method, employee count and timing."""
    t0 = time.time()
    out = dict(rec)
    try:
        text = html_to_text(client.get(rec["url"], timeout=120).content)
        item1 = extract_item1(text)
        use_item1 = len(item1.split()) > 300
        hc = extract_human_capital(item1 if use_item1 else text)
        if hc.method != "heading" and use_item1:          # heading outside the parsed Item 1
            hc2 = extract_human_capital(text)
            if hc2.method == "heading":
                hc = hc2
        if not use_item1:                                  # keep a window around the section instead
            pos = text.find(hc.text[:200]) if hc.text else -1
            item1 = text[max(0, pos - 30000):pos + 30000] if pos >= 0 else ""
        out.update(
            ok=True, item1_found=use_item1, item1_text=item1, item1_words=len(item1.split()),
            hc_text=hc.text, hc_method=hc.method, hc_words=len(hc.text.split()),
            employees=parse_employees(hc.text) or parse_employees(item1),
            doc_words=len(text.split()), seconds=round(time.time() - t0, 2), error="",
        )
    except Exception as e:  # keep going; failures are listed in the report
        out.update(ok=False, seconds=round(time.time() - t0, 2), error=str(e)[:300])
    return out


# --------------------------------------------------------------------------
# Fundamentals from XBRL company facts
# --------------------------------------------------------------------------

# Duration items (flows over the fiscal year) and instant items (balances at year end).
FLOW_TAGS = [
    "Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
    "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet",
    "RevenuesNetOfInterestExpense", "OperatingIncomeLoss", "NetIncomeLoss",
    "ResearchAndDevelopmentExpense", "PaymentsToAcquirePropertyPlantAndEquipment",
    "SellingGeneralAndAdministrativeExpense", "CostOfRevenue", "CostOfGoodsAndServicesSold",
    "DepreciationDepletionAndAmortization", "LaborAndRelatedExpense",
]
INSTANT_TAGS = [
    "Assets", "Liabilities", "StockholdersEquity", "LongTermDebtNoncurrent", "LongTermDebt",
    "CashAndCashEquivalentsAtCarryingValue", "LiabilitiesAndStockholdersEquity",
]
DEI_TAGS = ["EntityCommonStockSharesOutstanding", "EntityNumberOfEmployees", "EntityPublicFloat"]


def company_facts(client: SecClient, cik: int) -> pd.DataFrame:
    """Annual values of the tags above, from 10-K filings only, one row per
    (tag, period end). Flow items keep only periods of roughly one year."""
    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
    try:
        j = client.get(url).json()
    except Exception:
        return pd.DataFrame()
    rows = []
    for ns, tags in (("us-gaap", FLOW_TAGS + INSTANT_TAGS), ("dei", DEI_TAGS)):
        facts = j.get("facts", {}).get(ns, {})
        for tag in tags:
            if tag not in facts:
                continue
            for unit, vals in facts[tag]["units"].items():
                for v in vals:
                    if v.get("form") not in ("10-K", "10-K/A"):
                        continue
                    start = v.get("start")
                    if tag in FLOW_TAGS:
                        if not start:
                            continue
                        days = (pd.Timestamp(v["end"]) - pd.Timestamp(start)).days
                        if not 350 <= days <= 380:
                            continue
                    rows.append((cik, tag, unit, start, v["end"], v["val"], v.get("fy"), v.get("form"), v.get("filed"), v.get("accn")))
    df = pd.DataFrame(rows, columns=["cik", "tag", "unit", "start", "end", "value", "fy_reported", "form", "filed", "accn"])
    if df.empty:
        return df
    # one value per tag and period end: the first one filed (as originally reported)
    df = df.sort_values("filed").drop_duplicates(["tag", "end", "unit"], keep="first")
    return df
