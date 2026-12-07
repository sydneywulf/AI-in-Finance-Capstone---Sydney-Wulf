# Decision log

Every data and method choice in the project, grouped by stage, with a short reason. "Claude" is the AI assistant that acted as second rater and drafted code and text (see [genai_use.md](genai_use.md)). Every choice was made or approved by the author. Choices marked *pre-specified* were fixed in [analysis_plan.md](analysis_plan.md) before any outcome was examined.

## 1. Question and framing

| Choice | Comment |
| --- | --- |
| Question: can an investor evaluate a firm's AI implementation from its 10-K? | Finance framing: a signal any investor can build from mandatory filings, tested against growth and returns ("talk vs substance"). |
| Two co-primary tests: next-year sales growth (panel) and post-ChatGPT return (FY2021 cross-section) | *Pre-specified.* Sales growth tests real effects; the return test tests whether the market rewarded AI talk. Reading them jointly separates talk from substance. |
| Secondary: walk-forward forecast gain and a June long-short portfolio | *Pre-specified.* Tests whether the signal helps a real-time forecast and survives risk and costs. |

## 2. Data and sample

| Choice | Comment |
| --- | --- |
| Text: 10-K Item 1 (business description) | Filed under legal liability, on a known date, by every listed firm; describes products, technology and strategy. Capped at 150,000 characters (affects very few filings). |
| Cohort: 1,500 largest 10-K filers by fiscal 2019 revenue (SEC Financial Statement Data Sets), excluding blank-check companies | Fixed on pre-sample data, so selection uses no future information. |
| Years: fiscal 2020–2025 | Covers the period before and after ChatGPT (30 Nov 2022). Corpus: 7,899 filings from 1,437 firms, 2.3M sentences, 63M words. |
| Public data only: XBRL (SEC EDGAR), Yahoo Finance monthly prices adjusted for splits and dividends, Kenneth French factors | No WRDS. Fully reproducible by anyone. |
| Exclude financial firms and utilities from outcome tests | Sales and leverage mean something different for them. |
| Exclude AI producers (SIC 357, 367, 737) from outcome tests; add back as robustness | For producers AI demand is revenue, which would mix selling AI with using AI. They are 118 of 1,383 firms in fiscal 2021 but half of all AI mentions. Decided by the author. |
| Headcount cleaned with a revenue-per-employee rule | Removes XBRL scaling errors in employee counts. |
| Survivorship: firms acquired or delisted before the price download are largely missing | Not fixable with free price data; affects the return test only (sales come from filings). Reported as a limitation. |
| Final samples: panel 992 firms, 4,423 firm-years with next-year sales; return cross-section 772 firms | Result of the exclusions above and data availability (Annex A). |

## 3. Measure: replication of Li et al. (2021)

| Choice | Comment |
| --- | --- |
| spaCy lemmas without parser or named-entity masking | Departure from Li et al. (CoreNLP). The full parse needed more than 6 GB memory and about 2 hours; approved by the author (Annex B). |
| Two gensim phrase passes | Joins multi-word terms ("machine_learning", then "generative_ai"); Li et al. use a parser plus gensim. |
| word2vec: 300 dimensions, window 5, minimum count 5, 20 epochs, seed 42 | First three as Li et al.; epochs and seed are our settings (seed for reproducibility). |
| Two dimensions: AI and a digital-technology contrast | The contrast tests whether AI adds information beyond tech intensity, and assigning each word to the closer dimension keeps IT words out of the AI dictionary. Decided by the author. |
| AI seeds: artificial intelligence, AI, machine learning, generative AI, deep learning, computer vision, neural network | Li et al.'s criteria: in the vocabulary, neighbours unambiguous. Approved by the author after reviewing nearest neighbours. |
| Digital seeds: cloud, software, SaaS, cloud-based, data analytics, digital transformation | "Digital" rejected as a seed: its neighbours are online-sales words (e-commerce, omnichannel). |
| Expansion: 500 nearest words per dimension, each assigned to the closer dimension | As Li et al. Gave 331 AI and 406 digital candidates after the removal rule. |
| Removal rule written before candidates were seen | Drops generic business words, numbers and pandemic vocabulary. First version wrongly protected any word containing "ai" (e.g. "retail"); fixed to match token components, as in scoring. |
| Dictionary length N by blind band labelling: 12 words from each of four rank bands per dimension (96), labelled by both raters; N = last band with at least 50% concept words | Makes Li et al.'s manual cut-off explicit. Kappa AI 0.78, digital 0.56. N = 50 for both; the author accepted Claude's reading on all 14 disagreements; digital N is 50 under either rater. |
| Curation of the top 50 | Removed product names, other technologies and over-broad words (algorithm, digital, data, enterprise, analytic); borderline words kept. Decided by the author. Final: 40 AI and 29 digital words. |
| Avian-influenza rule: "AI" not counted in bird-flu sentences | Egg producers use "AI" for avian influenza. Approved by the author. |
| Score: tf-idf weighted count per 1,000 words of Item 1 | As Li et al. (weighted count scaled by length). |
| Compound tokens containing a seed also count (e.g. "ai_driven") | Departure; adds 12% of mentions. Exact matching run as robustness. |
| Winsorise at 1%/99%, standardise within fiscal year | Limits outliers; makes θ "per standard deviation" and comparable across years. |

## 4. Validation

| Choice | Comment |
| --- | --- |
| Blind audit of randomly drawn sentences in hidden groups: seed-matched (25), model-added only (25), digital-only (25), zero AI score (25) | Adapted from Sautner, van Lent, Vilkov, and Zhang (2023). Each group tests one property: seed precision, expansion precision, separation, recall. |
| Two independent coders: the author and Claude | Claude coded first and its codes were saved before comparison. Kappa reported on original codes: 0.72 (87%) on all 124 sentences. The author accepted Claude's reading on 17 AI disagreements. |
| Supplementary recall pool of 25 without the keyword "learning" | The first recall pool was dominated by employee-training sentences; 11 "learning"-only sentences excluded. Result: 0 of 39 missed (95% upper bound about 8%). Decided by the author. |
| Specificity rule 1 (number, product name or use verb), fixed before validation | Failed: kappa 0.15 against human codes. |
| Specificity redefined: concrete = the sentence states what the AI does | Based on the author's coding logic. Rule 2 (AI term linked to a task verb) written without seeing the audit sentences and validated once on 40 fresh sentences. Failed: kappa 0.20; humans agreed at 0.69. |
| Specificity dropped from the outcome tests | Decided by the author. Both failures reported as a finding (word patterns capture topic, not credibility); the "concrete > vague" expectation recorded as pre-specified but untestable. |

## 5. Co-primary tests

| Choice | Comment |
| --- | --- |
| Double machine learning, partially linear model | OLS would force the controls to enter linearly; DML learns them flexibly while keeping θ a single interpretable coefficient (Chernozhukov et al., 2018). Extends the course's tree ensembles. |
| Nuisance models: HistGradientBoosting, depth 2–4, 150 or 300 iterations, learning rate 0.05, tuned by grouped 5-fold CV | Settings in Annex D. |
| Cross-fitting: 5 folds grouped by firm | Prevents overfitting bias and stops the model from learning a firm in one year and "predicting" it in another. |
| Firm-clustered standard errors | A firm's years are correlated. |
| Panel controls: log assets, log employees, ROA, leverage, R&D intensity, log Tobin's Q, past sales growth, sales per employee, digital score, Item 1 length, SIC2 and year | Size, profitability, valuation, growth, tech intensity and industry. |
| Return test: fiscal-2021 score, cumulative return Dec 2022–Nov 2026 | Only pre-ChatGPT disclosure (all filed by 1 Aug 2022), so the score cannot react to the AI boom. Controls add the 12-month return to Nov 2022 and the 2020–2022 beta. |
| Holm adjustment across the two co-primary tests | Two tests double the chance of a false positive. |
| Minimum detectable effect computed before outcomes | 0.69 pp of sales growth and 14 pp of cumulative return per SD (80% power, 5% level). Lets a null be read as informative. |
| Year-by-year and pre/post-ChatGPT slopes from the pooled DML residuals | Replaces an early/late adopter split; keeps all data for training. Hype would predict weaker effects after ChatGPT, capability stronger. Decided by the author. |
| Secondary outcomes: sales per employee growth, employment growth, next-year ROA, change in log Q (FY2022–2025) | Checks for cost-saving or valuation channels instead of sales. |
| Outcome tests run once, as pre-specified | No re-specification after seeing results. |

## 6. Walk-forward prediction and portfolios

| Choice | Comment |
| --- | --- |
| Four models: OLS, elastic net, random forest, gradient boosting, each with and without the AI score | Linear and nonlinear benchmarks, following Gu, Kelly, and Xiu (2020). |
| Expanding window; test years fiscal 2022–2024 | Mimics a real-time forecaster: train only on earlier years. |
| Inputs ranked to [−1, 1] within year with missing-value indicators; target demeaned within year | Removes outliers and year-level shifts (pandemic rebound, AI boom). |
| Hyperparameters tuned by grouped CV inside the training window | Departure from Gu, Kelly, and Xiu, who tune on a separate validation sample that follows the training years. |
| Gain = change in out-of-sample R², firm-level bootstrap (1,000 resamples) | Tests whether the gain is reliable across firms. |
| June portfolios: quintiles on AI score minus FF12 industry mean, previous fiscal year's 10-K, 12-month holding | Formed after 10-Ks are public; industry adjustment avoids a hidden sector bet. |
| Equal- and value-weighted; Sharpe, maximum drawdown, turnover, 25 bp costs, FF5 + momentum alpha with Newey-West (6 lags) | Standard net, risk-adjusted evaluation. |

## 7. Robustness and exploratory analysis

| Choice | Comment |
| --- | --- |
| Robustness: producers added, no digital control, excluding FY2020, industry-by-year (SIC2 × year) controls, exact matching, seed words only, return window to Dec 2023 | *Pre-specified.* Industry-by-year chosen by the author for credibility. All null at 5%. |
| Exploratory: any-AI-mention dummy, OLS on cumulative return, with and without producers | Not pre-specified and labelled as such. Shows the raw "AI stock" premium sits with producers. |
| Comparison with Babina et al.'s AI investment data not done | Their measure uses proprietary resumes and job postings; the replication file needs a WRDS link. Compared with their published estimates instead. Decided by the author. |

## 8. Corrections

| Correction | Comment |
| --- | --- |
| Corpus size 7,899 filings (1,437 firms), not 7,445 | Found when re-running the restructured code. |
| Audit kappa 0.72 on all 124 sentences, not 0.68 | The earlier figure covered only the first 99 sentences. |
| Repository restructured for submission | One notebook and self-contained modules; every table and figure re-run and checked against the originals. |
