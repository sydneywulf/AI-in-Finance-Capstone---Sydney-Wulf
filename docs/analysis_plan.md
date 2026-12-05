# Analysis plan (frozen 5 Dec 2026 at 16:25, before any care-outcome relationship is estimated)

## Sample
Non-financial, non-utility firms of the fixed FY2019 cohort; firm-years FY2020-FY2024 with a human capital section; outcomes in FY t+1 (to FY2025). Headcounts cleaned by the pre-set rule.

## Care measures (from dictionaries/final_dictionary.json)
- Main: dependent care, time flexibility, combined care = dependent care + time flexibility; worker wellbeing as the contrast.
- Scoring: tf-idf per 1,000 tokens, exact match or compound containing a seed (curation removals excluded); winsorised 1/99% within year, then standardised within year.

## Controls (year t)
log assets, log employees, ROA, leverage, R&D intensity (+ missing flag), log Q, sales growth, section length, industry female share (BLS CPS table 18), labour intensity (dropped for the level outcome), industry (2-digit SIC / FF12), year.

## Outcomes (t+1)
1. Productivity growth: change in log revenue per employee (co-primary; also the prediction outcome).
2. Productivity level: log revenue per employee (co-primary).
Co-primary test: combined care in DML on growth and level, Holm-adjusted p-values (family of two, 5%).
3. ROA; change in log Tobin's Q (public float) (DML, secondary).
4. Returns: exploratory portfolio test.

## Tests
A. Double machine learning (partially linear): gradient-boosted nuisance models, 5 folds grouped by firm, firm-clustered SE. Coefficient per SD of the care score for combined care, each dimension and wellbeing. Pre-specified expectation: dependent care and flexibility positive, wellbeing not. Heterogeneity: industries above vs below median female share. MDE: growth 0.66 pp, level 3.2% per SD.
B. Walk-forward prediction of productivity growth: test years FY2022, FY2023, FY2024; training on all earlier years; hyperparameters by cross-validation within training years (folds grouped by firm); OLS, elastic net, random forest, gradient boosting, each with and without care features; inputs rank-transformed to [-1, 1] within year, medians for missing values; out-of-sample R2 against the training mean (zero benchmark also reported); paired bootstrap over firms for the gain; permutation importance and partial dependence.
C. Portfolio (exploratory, survivors only): end-June formation on industry-adjusted combined care, quintiles, July-June holding, equal and value weights; mean, Sharpe, max drawdown, turnover, FF5 + momentum alpha (Newey-West), 25 bp per trade.

## Framing
Investor side: does disclosed care culture carry information about future fundamentals (productivity level and growth, the cash-flow level and growth inputs of valuation), does it reach profitability (ROA), and is it priced (Q) or mispriced (returns)?

## Robustness
Li-faithful scoring (exact match) and Li-faithful size (500 words); seed count; dictionary sizes 25/100 (dependent care, flexibility) and 50/144 (wellbeing); flexibility without remote-work words; excluding care-industry firms (SIC 8351, 8082, 8361); raw weighted count with section length as control; results by year.

## Validation already done (not outcome-based)
Blind labelling (kappa 0.63), human audit (seed 80%, added words 44%, wellbeing 40%; kappa 0.68), Fortune horse race (null).
