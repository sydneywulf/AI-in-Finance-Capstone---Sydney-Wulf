# Decision log

Every methodological choice, with its reason and date. Decisions marked **(pre-specified)** were fixed before any outcome data were examined.

| Date | Decision | Reason |
| --- | --- | --- |
| 2026-12-04 | Type B replication of Li, Mai, Shen and Yan (2021), list item 52 | Published, open-source method; free data; new context (care culture) is original |
| 2026-12-04 | Text source: 10-K human capital section (Item 1), FY2020 to FY2025 | Mandatory since Nov 2020 (Reg. S-K Item 101(c)(2)(ii)); dated by filing; legally accountable; full coverage. Rankings and benefits pages used only for validation |
| 2026-12-04 | Universe: 1,500 largest 10-K filers by FY2019 revenue, fixed cohort followed to FY2025 | FY2019 revenue known before the first disclosures (no look-ahead); fixed cohort avoids composition changes; firms stay until they stop filing (no survivorship bias). Annual re-selection as robustness |
| 2026-12-04 | Exclude blank-check companies (SIC 6770) from the universe; financials (6000-6999) and utilities (4900-4999) kept for text, excluded from outcome analysis | Revenue per employee and asset ratios not comparable for them |
| 2026-12-04 | Fiscal year by Compustat convention (fiscal years ending January to May belong to the previous year) | Standard; aligns firms with non-December year ends |
| 2026-12-04 | No WRDS; all data free and public | Full reproducibility; processed data can be published in the repository |
| 2026-12-04 | Measure: authors' package lmsy_w2v_rfs, spaCy preprocessing, their default hyperparameters (pre-specified) | Fidelity to the replicated paper; runs in Colab without Java |
| 2026-12-04 | Dictionary curated once, before any outcome is merged; every exclusion logged (pre-specified) | Prevents tuning the dictionary to the results |
| 2026-12-04 | Primary outcome: change in log revenue per employee, FY t to t+1 (pre-specified) | Firm-level counterpart of the care-productivity channel; less noisy than returns |
| 2026-12-04 | Primary test: gradient boosting with vs without care features, out-of-sample R squared, paired bootstrap, test years FY2023 and FY2024 (pre-specified) | Gu, Kelly and Xiu (2020) design with time-ordered validation |
| 2026-12-04 | Primary economic test: industry-adjusted care quintiles, long-short, formed each June, FF5 plus momentum alpha, net of 25 bp per trade (pre-specified) | Rubric asks for Sharpe, drawdowns, turnover and costs |
| 2026-12-04 | No language-model labelling of benefits | Would need an API key, so the professor could not rerun the code |
| 2026-12-04 | **Gate A (pilot, 50 firms, 315 filings):** 0 request errors; 1.6 s per filing. First extraction rules found the human capital heading in 68% of FY2020+ filings and the employee count in 54% | Below the 85% / 70% targets |
| 2026-12-04 | Extraction rules revised on the saved pilot texts: word-safe HTML conversion (no line breaks inside inline tags); Item headings must start a line; human capital heading searched in the whole filing when outside Item 1; table-of-contents entries skipped; section ends at a known later heading, or at a two-word-plus non-HR heading after 150 words, or at 3,000 words; wider employee-count patterns | Re-scored pilot: human capital heading 97.4%, employee count 97.4%, median section 584 words |
| 2026-12-04 | **Variant B (COVID test) dropped** | FY2019 filings contain no human capital section and no care language (0 care-word hits), so no pre-COVID measure is possible |
| 2026-12-04 | Full pull: all 1,500 firms, FY2020 to FY2025, 6 parallel downloads under the SEC rate limit, saved in batches of 500 | Pilot speed allows the full universe in about 1 to 1.5 hours |
| 2026-12-05 | **Data pull result:** 385 of 1,500 firms have no current ticker (acquired or delisted); 63 stopped filing before FY2020. Non-financial sample: 1,112 firms with text, 4,996 firm-years with a next-year outcome (test years FY2023 and FY2024: 1,888) | Prices only exist for 882 non-financial firms; SEC filings and financial data cover all firms for the years they filed |
| 2026-12-05 | Market value outcome: change in log Tobin's Q, FY t to t+1, with Q = (market equity + total assets - book equity) / total assets and market equity = public float from the 10-K cover page (dei:EntityPublicFloat) | Available for 1,499 of 1,500 firms including delisted ones, so no survivorship loss. Departure from Compustat (price x shares at year end): measured at the end of fiscal Q2 and excludes affiliates' shares. Recorded in Annex B |
| 2026-12-05 | Validation of the Q proxy: correlation of public-float Q with price x shares Q on firms that still trade. If agreement is poor, fall back to price-based Q on survivors and state the limit | Shows whether the approximation is acceptable |
| 2026-12-05 | Attrition check: compare care scores of firms that stop filing with firms that remain | Firms leaving the panel drop out of next-year outcomes; tests whether exit is related to care |
| 2026-12-05 | Portfolio return test kept as exploratory, survivors only, with both limits stated (survivorship; about 63 months, so the alpha standard error is roughly 3-4 points a year) | Low statistical power regardless of firm count; prices already downloaded |
