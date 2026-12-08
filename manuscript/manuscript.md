# Talk or Substance? Applying Machine Learning to Test the Informative Power of 10k AI Disclosure in Equity Analysis

|  |  |
| --- | --- |
| Student | Sydney Wulf |
| Project type | Type B: replication of Li, Mai, Shen, and Yan (2021), *Measuring Corporate Culture Using Machine Learning*, in a new context |
| Course and class | AI for Finance, MiF AG-1 |
| Word count | 3,067 (Sections 1–4, including headings and footnotes; abstract 240) |
| Code | github.com/sydneywulf/AI-in-Finance-Capstone---Sydney-Wulf (notebook: capstone_ai_exposure.ipynb, Open in Colab button in the README) |

## Abstract

A leading question in today's artificial intelligence debate is the extent to which AI integration will impact financial performance across firms. Ordinary investors rely on public disclosure to judge which firms will benefit. This study asks whether the AI exposure disclosed in the business description (Item 1) of the 10-K contains information indicative of future sales growth and stock returns. It replicates the word-embedding method of Li, Mai, Shen, and Yan (2021) in a new context: Trained on 7,899 business descriptions of the 1,500 largest U.S. filers in fiscal years 2020-2025, a word2vec model expands seven AI seed terms into a 40-word dictionary, with a 29-word digital-technology dictionary as a contrast. A blind dual audit confirms that 80-92% of matched sentences describe the firm's own AI activity. Double machine learning with cross-fitted gradient boosting estimates the incremental information that the AI score contributes to the investor. One standard deviation of disclosed AI exposure changes next-year sales growth by −0.29 percentage points (95% interval −0.78 to +0.20; Holm-adjusted p = 0.50) and the cumulative return from December 2022 to November 2026 by +1.8 points (−6.7 to +10.3; p = 0.68). Walk-forward forecasts, long-short portfolios, and eleven robustness checks confirm the absence of a reliable signal. Disclosed AI language identifies which firms talk about AI, not which firms grow from it; a raw AI premium appears only among chip, hardware, and software companies. Rules separating concrete from vague AI statements failed validation.

## 1. Introduction and Business Problem

Between 2023 and 2025, artificial intelligence became the dominant theme in equity markets. Amid growing reservations around AI spending and executives' promises of AI-fuelled productivity gains, the share of large U.S. firms that mention AI in their business description more than doubled in four years (Section 3.1). For an analyst, the practical question is how to evaluate a firm's AI implementation and whether it should change expectations of growth and value. Without access to data on AI hiring, patents, or software installations, ordinary investors have to infer AI implementation from what firms disclose. Regulators have made the risk of this inference explicit by pursuing "AI-washing", the overstatement of AI use to investors, and have fined two investment advisers for it (SEC, 2024).

The annual 10-K filing requires every U.S. listed firm to describe its business under legal liability, on a known date. Its Item 1 sets out products, technologies, and strategy, making it the natural source for an investor and a fair test of what could have been known at the time.

This study therefore asks whether the disclosed AI exposure in Item 1 contains information about firms' future sales growth and stock returns beyond size, industry, profitability, and general digital intensity. The financial objective is a signal that any investor can build from mandatory filings. Success is judged by two co-primary criteria fixed before testing: the incremental effect of the AI score on next-year sales growth, and on the stock return after the release of ChatGPT (30 November 2022) using only earlier disclosures. Secondary criteria are out-of-sample forecast accuracy and the net, risk-adjusted performance of a long-short portfolio.

Two strands of evidence motivate the question. Babina, Fedyk, He, and Hodson (2024) measure AI investment from employee resumes and job postings and find that investing firms grow faster in sales, employment, and market value, mainly through product innovation. Eisfeldt, Schubert, and Zhang (2023) show that firms whose workforces were more exposed to generative AI earned higher returns after ChatGPT. Both measures rely on proprietary labor-market data. Whether the same information is visible in what firms say about themselves determines whether disclosure-based AI screens are useful or merely reward the firms that talk the most.

The study replicates the word-embedding method of Li et al. (2021), who trained a word2vec model on earnings calls to expand a few seed words into dictionaries of corporate culture. Machine learning is required for two reasons. Firms describe AI in varied and changing language, and AI-disclosing firms differ from others in size, industry, and technology intensity in nonlinear ways. A model trained on the corpus learns the dictionary, and double machine learning can flexibly control for these differences (Chernozhukov et al., 2018).

## 2. Data and Methodology

### 2.1 Sample and data sources

The sample is a fixed cohort: the 1,500 largest 10-K filers by fiscal 2019 revenue in the SEC Financial Statement Data Sets, excluding blank-check companies. Sample selection therefore uses no future information. Item 1 is extracted from all 7,899 10-K filings of 1,437 cohort firms for fiscal years 2020 to 2025 (63 million words in total). Financial data come from XBRL filings on SEC EDGAR, monthly prices from Yahoo Finance, and factor returns from Kenneth French's data library. All data are public. Annex A documents the extraction and sample attrition.

The outcome tests exclude financial firms and utilities, whose sales and leverage have a different meaning, along with AI producers¹, for whom AI demand is revenue, which would distort the effect. These producers are 118 of 1,383 firms in fiscal 2021 but account for half of all AI mentions. 72% of the firms that mention AI remain. The panel contains 992 firms and 4,423 firm-years with next-year sales; the return cross-section contains the 772 firms with prices in December 2022.

### 2.2 Measuring AI exposure: replication of Li et al. (2021)

Figure 1 summarises the measurement pipeline. Each Item 1 section is split into sentences and lemmatised with spaCy. Frequent multi-word expressions such as "machine learning" and "generative AI" are joined into single tokens in two passes of phrase detection, and a word2vec model² is trained on the 2.3 million resulting sentences. Word2vec represents each word by its contexts, so words used in similar contexts receive similar vectors.

![Figure 1](../outputs/figures/fig1_pipeline.png)

*Figure 1. Measurement pipeline.* The AI and digital dictionaries are built from the 10-K Item 1 corpus in four steps that follow Li et al. (2021), followed by scoring and a blind human audit.

Seeds were chosen with the two criteria of Li et al.: a seed must appear in the corpus vocabulary, and its nearest neighbours in the trained model must refer unambiguously to the same concept. The AI dimension uses seven seeds. The contrast dimension, generic digital technology, uses six seeds³ and tests whether AI language adds information beyond technology intensity. Because each candidate word is assigned to the closer dimension, it also keeps general IT vocabulary out of the AI dictionary. The word "digital" itself was rejected as a seed because its neighbours (online, e-commerce, omnichannel) mostly refer to online sales rather than IT capability.

The model ranks the 500 words closest to each dimension's seed vector. A pre-specified removal rule drops generic business words, numbers, and pandemic vocabulary. To set the dictionary size N, twelve words were drawn at random from each rank band (1-50, 51-100, 101-200, 201-500) and manually labelled by two blind raters. N is the last band in which at least half of the words belong to the concept. Rater agreement was substantial for AI words (Cohen's kappa 0.78) and moderate for digital (0.56), resulting in N = 50 for both dimensions. The top 50 words were adjusted to remove product names, other technologies, and overly broad words such as "algorithm", which appears mostly in a pricing or trading context. The final dictionaries contain 40 AI and 29 digital words (Annex C).

Each filing is scored as the tf-idf weighted count of dictionary words per 1,000 words of Item 1; tf-idf down-weights words that appear in most filings. Departing from Li et al., a compound token that contains a seed (for example "ai_driven") also counts, which adds 12% of mentions; exact matching is a robustness check. Scores are winsorised at 1% and 99% and standardised within each fiscal year⁴. Annex B lists all departures from the original settings.

### 2.3 Validation of the measure

Adapting the structured human audit of Sautner, van Lent, Vilkov, and Zhang (2023), the measure is validated on randomly sampled sentences, drawn before coding from hidden groups that each test one property:

- *Seed-matched* (25): precision of the seed words.
- *Model-added only* (25): precision of the machine-learning expansion.
- *Digital but not AI* (25): separation of the two dimensions.
- *Zero AI score* (50)⁵: recall, using sentences with broad keywords such as "automated" or "intelligent".

The author coded each sentence, blind to its group and score, for whether it states that the firm develops, uses, or sells AI. Claude (Anthropic) coded the same sentences independently as a second rater.

The audit also tested a specificity score designed to separate concrete AI statements, which state what the AI does, from vague claims of adoption or leadership. Human coders applied this distinction consistently, but two pre-coded rules did not, and the specificity score was therefore not used in the outcome tests (Section 3.1).

### 2.4 Empirical design

**Co-primary tests.** Two tests were fixed in advance:

- *Sales growth.* The panel test regresses sales growth from year t to t+1 on the fiscal-year-t AI score for fiscal years 2020–2024, controlling for size, profitability, valuation, growth, digital intensity, industry, and year.
- *Stock returns.* The return test is a cross-section: the fiscal-2021 AI score explains the cumulative return from December 2022 to November 2026, with size, valuation, momentum, market beta, and industry among the controls (full lists in Annex D).

The two co-primary p-values are adjusted for multiple testing with the Holm method. To test whether AI talk lost or gained information after 2021, the panel coefficient is also computed for each disclosure year from the pooled residuals. Secondary outcomes are growth in sales per employee, employment growth, next-year return on assets, and the change in log Q from fiscal 2022 to 2025.

**Estimation.** Both tests estimate a partially linear model, y = θ·AI + g(X) + ε, in which θ is the incremental effect of the standardised AI score and g(X) is an unknown function of the controls (size, profitability, digital score, etc.). Ordinary least squares would restrict g to be linear. Double machine learning, extending the tree ensembles from the course to the estimation of a single coefficient, lets g be learned flexibly while keeping θ interpretable (Chernozhukov et al., 2018). Two gradient boosting models separately predict the outcome and the AI score from the controls. θ is the slope of the outcome residual on the AI-score residual (AI talk beyond what a firm like this would normally say). To keep overfitting from biasing θ, each prediction is made out of sample in five folds that keep all years of a firm together. Standard errors are clustered by firm⁶.

**Out-of-sampleprediction.** Following the recursive design of Gu, Kelly, and Xiu (2020): OLS, elastic net, random forest, and gradient boosting predict next-year sales growth, demeaned within each year, with and without the AI score. Models are trained on all years before the test year and evaluated on fiscal 2022, 2023, and 2024. Inputs are ranked between −1 and 1 within year, hyperparameters are tuned by grouped cross-validation within the training window, and the gain from AI is the change in out-of-sample R², bootstrapped over firms.

**Portfolio test.** Each June, firms are sorted into quintiles on the AI score minus its industry average, using the previous fiscal year's 10-K, and held for twelve months. The long-short return is evaluated by Sharpe ratio, maximum drawdown, turnover, 25 basis point trading costs, and its alpha against the Fama-French five factors and momentum (Newey-West errors).

### 2.5 Financial data challenges

- *Look-ahead bias:* a score built from text that was not yet public would credit the investor with information they did not have. Here: every fiscal-2021 10-K was filed by 1 August 2022, months before the return window opens in December 2022, and portfolios are formed in June, after the previous year's 10-Ks are public.
- *Leakage:* a firm's years are highly correlated, so a model trained on one year of a firm and tested on another overstates its accuracy. Here: folds keep all years of a firm together, and walk-forward models never see the test year.
- *Non-stationarity:* AI vocabulary and growth rates shift from year to year, so a relationship learned in one year may not hold in the next. Here: scores are standardised and the prediction target demeaned within year, because the sample spans the pandemic rebound and the AI boom.
- *Confounding by technology:* AI talk is concentrated in technology-intensive firms, whose growth and returns differ for other reasons. Here: producers are excluded, and the digital score and industry are controlled for.
- *Power:* noisy firm-level outcomes over a short sample can produce a null result that says nothing. Here, the minimum detectable effect, the smallest true effect a test finds with 80% probability at 5% significance, was computed from residual variances before any outcome was examined: 0.69 points of sales growth and 14 points of cumulative return per standard deviation (Table 2).
- *Survivorship:* acquired or delisted firms are largely missing from the price data, which affects the return test but not the sales panel.

The analysis plan, including all tests and expected signs, was committed to the repository before any outcome was examined.

## 3. Empirical Results

### 3.1 The measure

AI disclosure rose steeply after ChatGPT while digital disclosure stayed flat (Figure 2). In fiscal 2021, 19.5% of firms used at least one AI dictionary word; by fiscal 2025, 44.7% did. The digital share stayed near 51%, so the AI dictionary captures a new topic rather than general technology language.

![Figure 2](../outputs/figures/fig2_prevalence.png)

*Figure 2. Share of firms whose Item 1 contains at least one dictionary word, by fiscal year.* All 1,500 cohort firms with a 10-K in the year. The dotted line separates the last 10-Ks filed before the release of ChatGPT (fiscal 2021) from later ones.

**Table 1. Validation of the AI measure**

|  | Seed-matched | Model-added only | Digital only | Zero AI score |
| --- | --- | --- | --- | --- |
| Sentences coded (audit) | 25 | 25 | 25 | 39 |
| Share describing the firm's own AI activity | 80% | 92% | 4% | 0% |
|  |  |  |  |  |
| **Agreement between raters** | **Cohen's kappa** | **Agreement** |  |  |
| Dictionary size labels, AI (48 words) | 0.78 | 92% |  |  |
| Dictionary size labels, digital (48 words) | 0.56 | 79% |  |  |
| Audit: AI or not (124 sentences) | 0.72 | 87% |  |  |
| Audit: concrete or vague, human raters | 0.76 | 89% |  |  |
| Fresh sample (40): human raters | 0.69 | 85% |  |  |
| Fresh sample (40): best rule against human rater | 0.20 | 60% |  |  |

*Notes:* Sentences were drawn before coding and shown without their group. Shares use the reconciled codes; kappa uses both raters' original codes. The zero-score column excludes 11 sentences selected only by the keyword "learning", which referred to employee training. With 0 of 39 sentences missed, the 95% upper bound on the miss rate is about 8%.

The audit supports the measure (Table 1). Eighty percent of seed-matched sentences and 92% of sentences matched only through model-added words describe the firm's own AI activity, so the machine-learning expansion adds relevant mentions rather than noise. Only 4% of digital-only sentences concern AI, and none of 39 sentences from zero-score filings did, which bounds the miss rate at about 8% with 95% confidence. Most false positives mention AI as regulation or as a source of demand, such as a utility citing data-centre growth.

The specificity score did not pass validation. A preliminary rule deemed a sentence concrete if it contained a number, a product name, or a use verb. After redefining concreteness as a stated task, a second rule required an AI term to be linked to a task verb. Both were fixed in advance and, when tested, agreed with the auditing coders barely above chance (kappa 0.15 and 0.20), vs. substantial agreement between the coders (0.76 and 0.69). The rules mistook risk and regulation sentences containing task verbs for deployments. Word patterns measure which topic a firm discusses, not how credibly.

### 3.2 AI disclosure, sales growth, and returns

**Table 2. AI exposure, growth,and returns: double machine learning**

| Outcome | θ | (SE) | p | Holm p | MDE | N |
| --- | --- | --- | --- | --- | --- | --- |
| *Panel A. Co-primary* |  |  |  |  |  |  |
| Sales growth, t to t+1 (pp) | −0.29 | (0.25) | 0.25 | 0.50 | 0.69 | 4,423 |
| Cumulative return, Dec 2022 - Nov 2026 (pp) | 1.79 | (4.34) | 0.68 | 0.68 | 13.98 | 772 |
| *Panel B. Secondary* |  |  |  |  |  |  |
| Sales per employee growth (pp) | −0.26 | (0.26) | 0.32 |  | 0.76 | 4,015 |
| Employment growth (pp) | −0.05 | (0.24) | 0.84 |  | 0.71 | 4,054 |
| Return on assets, t+1 (pp) | −0.12 | (0.12) | 0.30 |  | 0.30 | 3,939 |
| Change in log Q, FY2022-25 (%) | 0.26 | (1.51) | 0.87 |  |  | 689 |
| *Panel C. Sales growth by disclosure period* |  |  |  |  |  |  |
| Before ChatGPT (FY2020-21) | −0.78 | (0.45) | 0.08 |  |  | 1,858 |
| After ChatGPT (FY2022-24) | 0.09 | (0.24) | 0.70 |  |  | 2,565 |
| Difference | 0.87 | (0.49) | 0.08 |  |  |  |

*Notes:* θ is the effect of a one-standard-deviation increase in the AI score, estimated with cross-fitted gradient boosting (five folds grouped by firm); standard errors clustered by firm. Panel tests: fiscal years 2020-2024, non-financial firms excluding AI producers. Return and Q tests: fiscal-2021 AI score. MDE is the minimum detectable effect at 5% significance and 80% power, computed before outcomes were examined. Panel C uses the residuals of the pooled model.

Neither co-primary test finds an effect (Table 2). One standard deviation of AI exposure changes next-year sales growth by −0.29 percentage points (standard error 0.25, Holm-adjusted p = 0.50). The test is well powered, and the 95% interval excludes any increase larger than 0.20 points, about one third of the detectable effect. Firms that talk more about AI did not grow faster than comparable firms with the same industry and digital intensity. Sales per employee, employment, profitability, and the change in Q show no effect either, so an offsetting labor-substitution channel is unlikely.

Firms that disclosed more AI before ChatGPT did not earn higher returns after it. The cumulative return effect is +1.8 points per standard deviation (standard error 4.3, Holm p = 0.68). This test is less precise, because four-year returns are noisy and each firm contributes one observation. With a 95% confidence interval from −6.7 to +10.3 points, the result can exclude an AI premium above 10 points over four years, but not a small one.

![Figure 3](../outputs/figures/fig3_by_year.png)

*Figure 3. Effect of AI exposure on next-year sales growth, by fiscal year of the 10-K.* Points are double machine learning estimates from the pooled model; bars are 95% confidence intervals. The dotted line marks the release of ChatGPT.

The year-by-year estimates (Figure 3) move from slightly negative for disclosures made before ChatGPT (−0.78 points, p = 0.08) to zero afterwards (+0.09, p = 0.70); the difference of +0.87 points is marginal (p = 0.08). The pattern fits AI language becoming slightly more informative as the tools matured, but no single year differs significantly from zero.

### 3.3 Prediction and portfolios

**Table 3. Walk-forward prediction of next-year sales growth**

| Model | R² without AI | R² with AI | Gain | Bootstrap p |
| --- | --- | --- | --- | --- |
| OLS | −0.314 | −0.329 | −0.015 | 1.00 |
| Elastic net | −0.286 | −0.299 | −0.013 | 1.00 |
| Random forest | −0.308 | −0.274 | 0.035 | 0.01 |
| Gradient boosting | −0.320 | −0.242 | 0.078 | 0.00 |

*Notes:* Out-of-sample R² over test years FY2022-2024 (2,565 firm-years), relative to the training-sample mean. The target is sales growth demeaned within year. The bootstrap p is the share of 1,000 firm-level resamples in which AI does not lower the squared error.

Out-of-sample R² is negative for every model (Table 3), worst in fiscal 2022, when training covers only the pandemic years, whose rebound patterns did not persist. Adding the AI score lowers accuracy for OLS and elastic net. It raises R² by 3.5 points for random forest and 7.8 for gradient boosting, but the gain comes almost entirely from fiscal 2023 and disappears in 2024, showing a one-year pattern, not a stable relationship.

**Table 4. Long-short portfolio sorted on industry-adjusted AI exposure**

|  | Equal-weighted | Value-weighted |
| --- | --- | --- |
| Annual return, gross | 0.0% | 4.6% |
| Annual return, net of 25 bp costs | −0.1% | 4.5% |
| Sharpe ratio, gross | 0.00 | 0.35 |
| Maximum drawdown | −19.7% | −22.0% |
| Turnover per year | 20% | 20% |
| Monthly alpha, FF5 + momentum | −0.05% | 0.62% |
| (t-statistic) | (−0.22) | (1.40) |

*Notes:* July 2021 to September 2026, 63 months. Quintiles formed each June on the AI score minus its FF12 industry mean; long the top and short the bottom quintile. Non-financial firms excluding AI producers with available prices. Newey-West standard errors with six lags.

![Figure 4](../outputs/figures/fig4_portfolio.png)

*Figure 4. Cumulative return of the high-minus-low AI portfolio.* The dotted line marks the release of ChatGPT.

The portfolio confirms the panel result in investment terms (Table 4, Figure 4). The equal-weighted long-short portfolio earns nothing over 63 months, with a Sharpe ratio of zero. The value-weighted portfolio earns 4.6% a year (Sharpe 0.35) with a monthly alpha of 0.62% that is not significant (t = 1.40) and a maximum drawdown of 22%. Turnover is low (20% a year), so trading costs do not change the result.

### 3.4 Robustness and an exploratory pattern

No pre-specified variation is significant at the 5% level (Annex E): adding producers back, removing the digital control, excluding fiscal 2020, industry-by-year controls, exact matching, seed words only, and a return window ending December 2023.

One exploratory comparison, which was not pre-specified, locates the raw "AI stock" effect. Firms that mentioned AI in fiscal 2021 earned 11.5 points more than other firms afterwards if producers are excluded (p = 0.36), but 31 points more if they are included (p = 0.02), and 23 points with controls (p = 0.08). The visible AI premium belongs to the firms that sell AI rather than to the firms that say they use it.

## 4. Conclusion and Implementation Risks

This study tested whether an investor can judge a firm's AI implementation from its 10-K. The replicated word-embedding measure identifies with high precision which firms describe AI activity and separates AI from general digital language, but that information does not translate into growth or returns. Among firms that use rather than produce AI, disclosed AI exposure predicts neither next-year sales growth nor the returns that followed ChatGPT, and the sales result is precise enough to exclude economically relevant positive effects. Compared with Babina et al. (2024), who find growth effects for AI investment measured from hiring, the results separate higher use of AI vocabulary in public disclosures from a firm's ability to translate it into growth. For an investor, the implication is to treat AI language in annual reports as uninformative about growth and to look for evidence of AI investment instead.

Several risks limit deployment:

- *Overfitting:* cross-fitting and walk-forward evaluation limit it within the sample, but a nonlinear model can still learn a pattern that holds for one year only. The gradient-boosting gain from the AI score would have looked like a signal in a fiscal-2023 backtest and vanished in 2024, so a disclosure-based model needs several years of out-of-sample evidence before it is deployed.
- *Data limitations:* six fiscal years and one large market episode, and a return test without acquired or delisted firms, so the results cannot be generalised to other periods.
- *Strategic disclosure and regulation:* firms choose what to write, and the incentive to describe AI changed sharply in 2023, so the measure must be re-validated when the regulatory or market environment changes.
- *Computational cost:* model training takes about an hour on a standard cloud machine, but the human validation that detected the failure of the specificity rules does not scale.

Separating AI substance from talk appears to require supervised or language models trained on human-coded examples, the natural next step together with public measures of AI investment.

## Notes

¹ Computer hardware (SIC 357), semiconductors (367), and software and IT services (737).

² Settings follow Li et al. (2021): 300 dimensions, a window of five words, and a minimum count of five; the model is trained for 20 epochs (Annex B).

³ AI: artificial intelligence, AI, machine learning, generative AI, deep learning, computer vision, neural network. Digital: cloud, software, SaaS, cloud-based, data analytics, digital transformation.

⁴ "AI" is not counted in sentences about avian influenza, which egg producers abbreviate the same way.

⁵ 25 sentences, plus 25 added because the keyword "learning" mostly selected human-resources sentences.

⁶ Hyperparameters (tree depth 2–4, 150 or 300 iterations) are tuned by cross-validation grouped by firm (Annex D).

## References

Babina, T., Fedyk, A., He, A., & Hodson, J. (2024). Artificial intelligence, firm growth, and product innovation. *Journal of Financial Economics*, 151, 103745.

Chernozhukov, V., Chetverikov, D., Demirer, M., Duflo, E., Hansen, C., Newey, W., & Robins, J. (2018). Double/debiased machine learning for treatment and structural parameters. *The Econometrics Journal*, 21(1), C1-C68.

Eisfeldt, A. L., Schubert, G., & Zhang, M. B. (2023). Generative AI and firm values. NBER Working Paper 31222.

Gu, S., Kelly, B., & Xiu, D. (2020). Empirical asset pricing via machine learning. *Review of Financial Studies*, 33(5), 2223-2273.

Li, K., Mai, F., Shen, R., & Yan, X. (2021). Measuring corporate culture using machine learning. *Review of Financial Studies*, 34(7), 3265-3315.

Sautner, Z., van Lent, L., Vilkov, G., & Zhang, R. (2023). Firm-level climate change exposure. *Journal of Finance*, 78(3), 1449-1498.

Securities and Exchange Commission [SEC] (2024, 18 March). SEC charges two investment advisers with making false and misleading statements about their use of artificial intelligence. Press release 2024-36.

## Acknowledgement of Generative AI Use

I acknowledge the use of Claude (Anthropic) in the preparation of this project. The prompts used included requests for feedback on research design and its consistency with the project guidelines, drafting and review of Python code for data collection, text processing, and estimation, independent second coding in the blind dictionary labelling and the specificity check, proposals for dictionary curation, and initial drafting of the manuscript. All research questions, design decisions, curation and coding decisions, interpretations, and conclusions were made or approved by me, and I take full responsibility for the accuracy of all content, citations, and calculations. A full log of decisions and of generative AI use is included in the repository (docs/decision_log.md, docs/genai_use.md).

## Annexes

### Annex A. Data and sample

| Step | Firms or filings |
| --- | --- |
| Cohort: largest 10-K filers by fiscal 2019 revenue, excluding blank-check companies | 1,500 firms |
| 10-K filings with Item 1 extracted, fiscal 2020-2025 | 7,899 firm-years |
| Fiscal 2021 filers | 1,383 firms |
| Panel: non-financial, excluding AI producers, fiscal 2020-2024 | 992 firms, 4,635 firm-years |
| Panel with next-year sales | 958 firms, 4,423 firm-years |
| Return cross-section: fiscal 2021 score and prices in Dec 2022 | 772 firms |

Item 1 text is extracted from EDGAR filings and capped at 150,000 characters (affecting very few filings). Financial variables come from XBRL company facts; headcount errors are cleaned with a revenue-per-employee rule. Prices are monthly closing prices adjusted for splits and dividends from Yahoo Finance for firms in the price download, so firms acquired or delisted before the download are largely missing.

### Annex B. Replication fidelity

| Setting | Li et al. (2021) | This study |
| --- | --- | --- |
| Corpus | Earnings call transcripts | 10-K Item 1, fiscal 2020-2025 |
| Concept | Five cultural values | AI and digital technology (contrast) |
| Parsing | Stanford CoreNLP, named entities masked | spaCy lemmas without parser or named-entity masking (memory and time) |
| Phrases | Dependency parsing plus gensim phrases | Two gensim phrase passes |
| word2vec | 300 dimensions, window 5, minimum count 5 | Same; 20 epochs, seed 42 |
| Expansion | Top 500 words per value | Same, words assigned to the closer dimension |
| Dictionary size | Manual inspection | Blind two-rater labelling of rank bands, 50% rule |
| Scoring | tf-idf, exact match | tf-idf per 1,000 words, compound tokens containing a seed also count; exact match as robustness |
| Validation | Established markers of each value (e.g. patents, accounting malfeasance) | Blind two-rater audit with recall sample |

Pre-specified but untestable: the expectation that concrete AI statements predict outcomes more strongly than vague ones could not be tested, because no rule-based specificity score passed validation (Section 3.1).

### Annex C. Seeds and final dictionaries

**AI (40 words).** Seeds: artificial intelligence, AI, machine learning, generative AI, deep learning, computer vision, neural network. Added: artificial intelligence AI, AI ML, AI machine learning, AI-driven, machine learn, AI-enable, artificial intelligence machine learning, agentic, learning ML, machine learning AI, machine learning artificial intelligence, AI-powered, agentic AI, natural language, GenAI, chatbot, machine learning ML, LLM, AI machine learn, artificial intelligence AI machine, cloud computing artificial intelligence, LLMs, artificial intelligence machine learn, advanced analytic artificial, generative artificial intelligence AI, inference, facial recognition, AI-based, AI training inference, gen AI, conversational, generative AI-powered, training inference.

**Digital (29 words).** Seeds: cloud, software, SaaS, cloud-based, data analytics, digital transformation. Added: cloud native, cloud based, Kubernetes, multi-cloud, data analytics (lemma form), software as a service, cloud computing, hardware software, hybrid multi-cloud, cloud native application, private cloud, SASE, hybrid cloud, cloud hosted, software hardware, cloud on premise, SD-WAN, unified communications, SaaS-based, orchestration, DevOps, virtualization, zero trust.

### Annex D. Models and settings

Double machine learning: HistGradientBoosting nuisance models, depth 2-4 and 150 or 300 iterations chosen by five-fold grouped cross-validation, learning rate 0.05; five cross-fitting folds grouped by firm; firm-clustered standard errors; Holm adjustment across the two co-primary tests. Walk-forward: expanding window; inputs ranked to [−1, 1] within year with missing-value indicators; elastic net (α 10⁻⁴ to 1, L1 ratio 0.1-0.9), random forest (300 trees, depth 4-8, minimum leaf 20), gradient boosting (depth 2-3, 100 or 300 iterations), tuned by grouped cross-validation within the training window. Minimum detectable effect: 2.8 standard errors, from residual variances and within-firm correlation, before outcomes were examined.

Controls. Panel tests: log assets, log employees, return on assets, leverage, R&D intensity, log Tobin's Q, past sales growth, sales per employee, the digital score, the length of Item 1, and two-digit SIC and year indicators. Return and Q tests: log assets, log Q, the 12-month return to November 2022, the 2020–2022 market beta, return on assets, leverage, R&D intensity, the digital score, the length of Item 1, and two-digit SIC indicators.

### Annex E. Robustness

| Specification | Sales growth θ (SE) | Cumulative return θ (SE) |
| --- | --- | --- |
| Main | −0.29 (0.25) | 1.79 (4.34) |
| AI producers added | −0.22 (0.30) | 0.24 (5.88) |
| No digital control | −0.43 (0.25) | 0.24 (4.31) |
| Excluding fiscal 2020 | −0.03 (0.27) |  |
| Industry-by-year controls | −0.28 (0.26) |  |
| Exact matching (Li et al.) | −0.22 (0.25) | 0.32 (4.46) |
| Seed words only | −0.16 (0.28) | 2.51 (4.36) |
| Return window to Dec 2023 |  | −0.69 (1.63) |

**Exploratory (not pre-specified).** OLS of the winsorised cumulative return on an indicator for any AI mention in fiscal 2021, robust standard errors.

| Sample | No controls | Industry | Industry, digital, beta, momentum, size |
| --- | --- | --- | --- |
| Excluding producers (772) | 11.5 (p = 0.36) | 16.2 (p = 0.21) | 13.5 (p = 0.30) |
| Including producers (865) | 31.4 (p = 0.02) | 37.7 (p = 0.01) | 22.9 (p = 0.08) |


