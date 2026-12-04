# Who Cares? Measuring Corporate Care Culture with Machine Learning

Capstone project, AI for Finance (MiF AG-1), IE Business School. Author: Sydney Wulf.
Type B: replication of Li, Mai, Shen and Yan (2021), *Measuring Corporate Culture Using Machine Learning* (Review of Financial Studies), applied to a new context.

**Research question.** Does a firm's support for its employees' care responsibilities (child care, family leave, caregiving, wellbeing, flexibility), measured from 10-K human capital disclosures with a word-embedding model, predict its future labor productivity, profitability and market value beyond standard firm characteristics?

## Data (all free and public)

| Source | Used for |
| --- | --- |
| SEC Financial Statement Data Sets | Sample universe: the 1,500 largest 10-K filers by FY2019 revenue |
| SEC EDGAR filings (10-K, FY2019 to FY2025) | Human capital text, employee counts |
| SEC XBRL company facts | Fundamentals (revenue, operating income, assets, liabilities, shares) |
| Yahoo Finance | Monthly stock prices |
| Kenneth French Data Library | Fama-French factors |

## Repository layout

| Folder | Contents |
| --- | --- |
| `notebooks/` | Notebooks in run order (`01_pilot`, then the full pipeline) |
| `src/` | Reusable code: SEC download and text extraction (`sec_data.py`) |
| `data/processed/` | Processed data committed to the repository, so results reproduce without re-downloading |
| `data/pilot/` | Pilot download (50 firms) used to test the extraction rules |
| `dictionaries/` | Seed words, learned dictionary and manual exclusions |
| `outputs/tables`, `outputs/figures` | Every table and figure in the manuscript, numbered to match |
| `logs/` | Decision log (every methodological choice and its reason) and generative-AI use log |

## How to run

Open a notebook in Google Colab (File → Open notebook → GitHub → this repository). The final notebook loads the processed data from this repository by default; a flag rebuilds everything from the SEC. Downloading from the SEC requires your name and email (the SEC's fair-access policy).
