# Talk or Substance? Applying Machine Learning to Test the Informative Power of 10-K AI Disclosure in Equity Analysis

**Sydney Wulf · AI for Finance capstone (Type B replication)**

Can an investor evaluate a firm's AI implementation from its annual report? This project replicates the word-embedding method of Li, Mai, Shen and Yan (2021, *Review of Financial Studies*) on the business description (Item 1) of 7,899 10-K filings of the 1,500 largest U.S. filers (fiscal years 2020–2025), builds a validated AI-exposure measure, and tests whether it predicts sales growth and post-ChatGPT stock returns, using double machine learning, walk-forward prediction and long–short portfolios.

**Main result.** The measure identifies firms that talk about AI with high precision (80–92% in a blind audit), but for firms that use rather than produce AI it predicts neither next-year sales growth (−0.29 pp per SD, 95% interval −0.78 to +0.20) nor returns after ChatGPT.

## Run it

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sydneywulf/AI-in-Finance-Capstone---Sydney-Wulf/blob/main/capstone_ai_exposure.ipynb)

Open **`capstone_ai_exposure.ipynb`** in Colab and choose *Runtime → Run all*. No account, key or upload is needed. The notebook reproduces every table and figure in the manuscript in about 10–15 minutes on a standard Colab CPU runtime and checks each headline number against the manuscript at the end.

By default it starts from the processed public data in this repository and the trained word2vec model. Setting `REBUILD = True` in the first cell re-downloads everything from the SEC, Yahoo Finance and Kenneth French's library and retrains the model (about 3 hours; the SEC asks for a name and email in the request header). Retrained word vectors differ slightly because word2vec training is multi-threaded; the default path uses the exact model of the manuscript.

## Where each result comes from

| Manuscript | Notebook section | Code |
| --- | --- | --- |
| Sample, Annex A | 2. Data | `src/data_pull.py`, `src/panel.py`, `analysis/build_data.py` |
| Figure 1, Section 2.2, Annex C | 3. Measure | `src/parse.py`, `src/embed.py`, `analysis/seeds.py`, `src/expansion.py`, `src/dictionary.py` |
| Table 1, Section 3.1 | 4. Validation | `analysis/validation.py`, `src/specificity.py` |
| Minimum detectable effects (Table 2) | 5. Power | `analysis/power.py` |
| Table 2, Figure 3 | 6. Outcome tests | `analysis/dml.py` |
| Table 3 | 7. Walk-forward prediction | `analysis/prediction.py` |
| Table 4, Figure 4 | 8. Portfolios | `analysis/portfolio.py` |
| Annex E | 9. Robustness | `analysis/robustness.py` |
| Figures 1–4 | | `analysis/figures.py` |

## Repository

```
capstone_ai_exposure.ipynb   the notebook to run
src/                         data collection and the text measure
analysis/                    estimation, validation, tables and figures
data/processed/              public data used by the analysis (SEC EDGAR, XBRL, Yahoo Finance, French library)
artifacts/                   trained word2vec model (two parts) and parsed corpus, with checksums
dictionaries/                seeds, removal rule, curation decisions, final dictionaries
human_coding/                blind samples and both raters' original codes (labelling, audit, specificity)
outputs/                     tables and figures as reported
docs/                        decision log, use of generative AI
manuscript/                  manuscript text
supporting_files/            not needed to review the results: SEC download helper, sampling code, intermediate files
```

## Data sources

All public and free: SEC Financial Statement Data Sets (sample), EDGAR filings (Item 1 text), XBRL company facts (fundamentals), Yahoo Finance (monthly prices adjusted for splits and dividends), Kenneth French's data library (Fama–French five factors and momentum).

## Transparency

All tests and expected signs were fixed before any outcome was examined. Every data and method choice is listed with a short reason in `docs/decision_log.md`. Claude (Anthropic) was used for code, drafting and as the second rater in the human coding; see `docs/genai_use.md`.
