# Pre-analysis plan: disclosed AI exposure (DRAFT, 5 Dec 2026; frozen once agreed, before any outcome is touched)

Mirror of the "Pre-specification and plan" tab in the project doc.

## Question
Does AI exposure disclosed in 10-K Item 1 carry information about future sales growth and value beyond
size, industry and profitability, and was pre-ChatGPT exposure (FY2021 10-Ks, all filed by 1 Aug 2022)
priced in the post-ChatGPT period?

## Measure
Li et al. (2021) word2vec seed expansion on Item 1 (7,445 firm-years, FY2020-25, capped at 150k chars).
Dimensions: AI (focal) and generic digital (contrast). Specificity score (named AI products/platforms,
quantities, deployment statements). Protocol as care project: Li seed criteria; top-500 expansion;
removal rule fixed in advance; N by two-rater blind band labelling (50% rule); curation; two-rater audit;
tf-idf per 1,000 tokens, seed-compound rule; winsorise 1/99 and standardise within year.
Departure (time): Phase-1 parse uses spaCy en_core_web_sm without parser and NER (no entity masking, no
dependency multi-word joining); gensim Phrases still learns multi-word terms.

## Co-primary (Holm, 2 tests, FWER 5%)
1. Panel DML: AI score (controlling for digital score) -> sales growth t to t+1, FY2020-24, non-financials.
2. Cross-section DML: FY2021 AI score -> cumulative return Dec 2022 to latest month; controls size, log Q,
   12m past return to Nov 2022, beta 2020-22, ROA, leverage, R&D, SIC2; returns winsorised 1/99.
Nuisance: gradient boosting, 5 folds grouped by firm, firm-clustered SE.

## Secondary
Revenue per employee growth; employment growth; ROA; change in log Q FY2022-25; specificity in both
co-primary tests; walk-forward prediction of within-year-demeaned sales growth (OLS, EN, RF, GBRT; R2oos,
paired bootstrap); June portfolios on industry-adjusted AI score (EW/VW, Sharpe, drawdown, turnover,
FF5+momentum alpha, 25 bp costs).

## Expectations
AI positive for sales growth and post-ChatGPT returns; specific > general; digital weaker than AI.

## Robustness
Li-faithful (exact match, 500 words); seed count; no digital control; exclude AI producers (SIC 357, 367,
737); exclude FY2020; return window to Dec 2023; EW vs VW.

## MDE before outcomes (2.8 x SE with clustering design effect).
