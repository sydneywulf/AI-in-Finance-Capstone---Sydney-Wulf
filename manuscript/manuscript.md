# Talk or Substance? Measuring Disclosed AI Exposure with Machine Learning and Testing Its Value for Equity Analysis

<!--COVER-->

## Abstract

Since ChatGPT, firms increasingly describe themselves in terms of artificial intelligence, and investors without proprietary data must judge from disclosure which firms will benefit. This study asks whether the AI exposure disclosed in the business description (Item 1) of the 10-K contains information about future sales growth and stock returns. It replicates the word-embedding method of Li, Mai, Shen and Yan (2021) in a new context: a word2vec model trained on 7,899 business descriptions of the 1,500 largest U.S. filers (fiscal years 2020–2025) expands seven AI seed terms into a 40-word dictionary, with a 29-word digital-technology dictionary as a contrast. A blind two-rater audit confirms that 80–92% of matched sentences describe the firm's own AI activity. Double machine learning with cross-fitted gradient boosting then estimates the incremental information in the AI score for firms that use rather than produce AI. One standard deviation of AI exposure changes next-year sales growth by −0.29 percentage points (95% interval −0.78 to +0.20; minimum detectable effect 0.69) and the cumulative return from December 2022 to November 2026 by +1.8 points (−6.7 to +10.3). Walk-forward forecasts, long–short portfolios and eleven robustness checks confirm the absence of a reliable signal. Disclosed AI language identifies which firms talk about AI, not which firms grow from it; a raw AI premium appears only among firms that sell AI. Rules separating concrete from vague AI statements failed validation, although human coders agreed.

## 1. Introduction and Business Problem

Between 2023 and 2025, artificial intelligence became the dominant theme in equity markets. Executives promise productivity gains from AI, and the share of large U.S. firms that mention AI in their business description more than doubled in four years (Section 3.1). For an equity analyst, the practical question is how to evaluate a firm's AI implementation and whether it should change expectations of growth and value. Professional investors can buy data on AI hiring, patents or software installations. Ordinary investors have to infer AI implementation from what firms disclose. Regulators have made the risk of this inference explicit by pursuing "AI-washing", the overstatement of AI use to investors (SEC, 2024).

The 10-K is the one document in which every U.S. listed firm must describe its business, under legal liability, on a known date. Its Item 1 sets out products, technologies and strategy, which makes it the natural source for an investor and a fair test of what could have been known at the time.

This study therefore asks whether the AI exposure that firms disclose in Item 1 contains information about their future sales growth and stock returns beyond size, industry, profitability and general digital intensity. The financial objective is a signal that any investor can build from mandatory filings. Success is judged by two co-primary criteria fixed before any outcome was observed: the incremental effect of the AI score on next-year sales growth, and on the stock return after the release of ChatGPT (30 November 2022) using only earlier disclosures. Secondary criteria are out-of-sample forecast accuracy and the net, risk-adjusted performance of a long–short portfolio.

Two strands of evidence motivate the question. Babina, Fedyk, He and Hodson (2024) measure AI investment from employee resumes and job postings and find that investing firms grow faster in sales, employment and market value, mainly through product innovation. Eisfeldt, Schubert, Taska and Zhang (2023) show that firms whose workforces were more exposed to generative AI earned higher returns after ChatGPT. Both measures rely on proprietary labor-market data. Whether the same information is visible in what firms say about themselves determines whether disclosure-based AI screens are useful or merely reward the firms that talk the most.

The study replicates the word-embedding method of Li et al. (2021), who trained a word2vec model on earnings calls to expand a few seed words into dictionaries of corporate culture. Machine learning is needed twice. Firms describe AI in varied and changing language – machine learning, copilots, agentic AI – that a model trained on the corpus learns better than a fixed list. And AI-disclosing firms differ from others in size, industry and technology intensity in nonlinear ways, which double machine learning (Chernozhukov et al., 2018) controls for flexibly.

## 2. Data and Methodology

### 2.1 Sample and data sources

The sample is a fixed cohort: the 1,500 largest 10-K filers by fiscal 2019 revenue in the SEC Financial Statement Data Sets, excluding blank-check companies. Membership therefore uses no future information. Item 1 is extracted from all 7,899 10-K filings of 1,437 cohort firms for fiscal years 2020 to 2025 (63 million words in total). Financial data come from XBRL filings on SEC EDGAR, monthly prices from Yahoo Finance and factor returns from Kenneth French's data library. All data are public; Annex A documents the extraction and sample attrition.

The outcome tests exclude financial firms and utilities, whose sales and leverage have a different meaning, and AI producers – computer hardware (SIC 357), semiconductors (367) and software and IT services (737) – for whom AI demand is revenue, a different question from whether using AI raises growth. These producers are 118 of 1,383 firms in fiscal 2021 but account for half of all AI mentions; 72% of the firms that mention AI remain. The panel contains 992 firms and 4,423 firm-years with next-year sales; the return cross-section contains the 772 firms with prices in December 2022.

### 2.2 Measuring AI exposure: replication of Li et al. (2021)

Figure 1 summarises the measurement pipeline. Each Item 1 is split into sentences and lemmatised with spaCy. Frequent multi-word expressions such as "machine learning" and "generative AI" are joined into single tokens in two passes of phrase detection, and a word2vec model (300 dimensions, window of five words, 20 epochs) is trained on the 2.3 million resulting sentences. Word2vec represents each word by its contexts, so words used in similar contexts receive similar vectors.

<!--FIGURE1-->

Seeds were chosen with the two criteria of Li et al.: a seed must be frequent in the corpus, and its nearest neighbours in the trained model must refer unambiguously to the same concept. The AI dimension uses seven seeds (artificial intelligence, AI, machine learning, generative AI, deep learning, computer vision and neural network). The contrast dimension, generic digital technology, uses six (cloud, software, SaaS, cloud-based, data analytics and digital transformation). The word "digital" itself was rejected as a seed because its neighbours (online, e-commerce, omnichannel) show that in 10-Ks it mostly refers to online sales rather than IT capability. The contrast tests whether AI language adds information beyond technology intensity, and because each candidate word is assigned to the closer dimension, it keeps general IT vocabulary out of the AI dictionary.

The model ranks the 500 words closest to each dimension's seed vector. A removal rule, written before any candidate was seen, drops generic business words, numbers and pandemic vocabulary. The dictionary size N was set objectively: twelve words were drawn at random from each rank band (1–50, 51–100, 101–200, 201–500), labelled blind by two raters, and N is the last band in which at least half of the words belong to the concept. Agreement was substantial for AI (Cohen's kappa 0.78) and moderate for digital (0.56); N = 50 for both dimensions under either rater's labels. Curation of the top 50 removed product names, other technologies and overly broad words such as "algorithm", which appears in 138 firms mostly in a pricing or trading sense. The final dictionaries contain 40 AI and 29 digital words (Annex C).

Each filing is scored as the tf-idf weighted count of dictionary words per 1,000 words of Item 1; tf-idf down-weights words that appear in most filings. Departing from Li et al., a compound token that contains a seed (for example "ai_driven") also counts, which adds 12% of mentions; exact matching is a robustness check. A context rule excludes "AI" in sentences about avian influenza, which egg producers abbreviate the same way. Scores are winsorised at 1% and 99% and standardised within each fiscal year. Annex B lists all departures from the original settings.

### 2.3 Validation of the measure

Following Sautner, van Lent, Vilkov and Zhang (2023), the measure is validated by a blind human audit. One hundred sentences were drawn before coding in four hidden groups: sentences matched through seeds, sentences matched only through words added by the model, sentences matched by the digital but not the AI dictionary, and sentences from filings with a zero AI score that contain broad keywords such as "automated" or "intelligent". Two raters coded whether each sentence states that the firm develops, uses or sells AI. Because the keyword "learning" mostly selected human-resources sentences, 25 further recall sentences were added. Table 1 reports the results.

The audit also tested a specificity score designed to separate concrete AI statements, which state what the AI does, from vague claims of adoption or leadership. Human coders applied this distinction consistently, but two rules written in advance did not, and the specificity score was therefore not used in the outcome tests (Section 3.1).

### 2.4 Empirical design

**Double machine learning.** The co-primary tests estimate a partially linear model, y = θ·AI + g(X) + ε, in which θ is the incremental effect of the standardised AI score and g(X) is an unknown function of the controls. Ordinary least squares would assume g is linear. Double machine learning, which extends the tree ensembles of the course to the estimation of a single coefficient, combines the two (Chernozhukov et al., 2018). Gradient boosting first predicts the outcome from the controls and, separately, the AI score from the controls. θ is the slope of the outcome residual on the AI-score residual, the same logic as partialling out a control in a multiple regression. To keep overfitting from biasing θ, each prediction is made out of sample in five folds that keep all years of a firm together. Hyperparameters (tree depth 2–4, 150 or 300 iterations) are tuned by grouped cross-validation, and standard errors are clustered by firm.

The panel test regresses sales growth from year t to t+1 on the fiscal-year-t AI score, for fiscal years 2020–2024. The controls are log assets, log employees, return on assets, leverage, R&D intensity, log Tobin's Q, past sales growth, sales per employee, the digital score, the length of Item 1, and industry (two-digit SIC) and year indicators. The return test is a cross-section: the fiscal-2021 AI score explains the cumulative return from December 2022 to November 2026, with size, log Q, the 12-month return to November 2022, the 2020–2022 market beta, profitability, leverage, R&D, the digital score and industry as controls. The two co-primary p-values are adjusted for multiple testing with the Holm method. To test whether AI talk lost or gained information after ChatGPT, the panel coefficient is also computed for each disclosure year from the pooled residuals. Secondary outcomes are growth in sales per employee, employment growth, next-year return on assets and the change in log Q from fiscal 2022 to 2025.

**Walk-forward prediction.** Following Gu, Kelly and Xiu (2020), OLS, elastic net, random forest and gradient boosting predict next-year sales growth, demeaned within each year, with and without the AI score. Models are trained on all years before the test year and evaluated on fiscal 2022, 2023 and 2024. Inputs are ranked between −1 and 1 within year, hyperparameters are tuned within the training window, and the gain from AI is the change in out-of-sample R², bootstrapped over firms.

**Portfolios.** Each June, firms are sorted into quintiles on the AI score minus its industry average, using the previous fiscal year's 10-K, and held for twelve months. The long–short return is evaluated by Sharpe ratio, maximum drawdown, turnover, 25 basis point trading costs and its alpha against the Fama–French five factors and momentum (Newey–West errors).

### 2.5 Financial data challenges

*Look-ahead bias.* Every fiscal-2021 10-K was filed by 1 August 2022, four months before ChatGPT, so the return test uses only information available before the shock. Portfolios are formed in June, after all 10-Ks for the previous fiscal year are public.

*Leakage.* Folds group all observations of a firm, so no firm's later years inform its earlier predictions, and walk-forward models never see the test year.

*Non-stationarity.* The sample spans the pandemic rebound and the AI boom, so scores are standardised and the prediction target demeaned within year.

*Confounding by technology.* AI talk is concentrated in technology industries, which rallied; producers are excluded and the digital score and industry are controlled for.

*Power.* Before any outcome was examined, the minimum detectable effect – the smallest true effect the test would find with 80% probability at a 5% significance level – was computed from the residual variances only. It is 0.69 percentage points of sales growth and 14 points of cumulative return per standard deviation of AI exposure (Table 2).

*Survivorship.* Acquired or delisted firms are largely missing from the price data, which affects the return test but not the sales panel.

The analysis plan, including all tests and expected signs, was committed to the repository before any outcome was examined.

## 3. Empirical Results

### 3.1 The measure

AI disclosure rose steeply after ChatGPT while digital disclosure stayed flat (Figure 2). In fiscal 2021, 19.5% of firms used at least one AI dictionary word; by fiscal 2025, 44.7% did. The digital share stayed near 51%, so the AI dictionary captures a new topic rather than general technology language.

<!--FIGURE2-->

<!--TABLE1-->

The audit supports the measure (Table 1). Eighty percent of seed-matched sentences and 92% of sentences matched only through model-added words describe the firm's own AI activity, so the machine-learning expansion adds relevant mentions rather than noise. Only 4% of digital-only sentences concern AI, and none of 39 sentences from zero-score filings did, which bounds the miss rate at about 8% with 95% confidence. Most false positives mention AI as regulation or as a source of demand, such as a utility citing data-centre growth.

The specificity score did not pass validation. A first rule called a sentence concrete if it contained a number, a product name or a use verb; a second, after concreteness was redefined as a stated task, required an AI term linked to a task verb. Both were fixed before testing and agreed with human coders barely above chance (kappa 0.15 and 0.20), while the human coders agreed well (0.76 and 0.69). The rules mistook risk and regulation sentences containing task verbs for deployments. Word patterns measure which topic a firm discusses, not how credibly.

### 3.2 AI disclosure, sales growth and returns

<!--TABLE2-->

Neither co-primary test finds an effect (Table 2). One standard deviation of AI exposure changes next-year sales growth by −0.29 percentage points (standard error 0.25, Holm-adjusted p = 0.50). The test is well powered, and the 95% interval excludes any increase larger than 0.20 points, about one third of the detectable effect. Firms that talk more about AI did not grow faster than comparable firms with the same industry and digital intensity. Sales per employee, employment, profitability and the change in Q show no effect either, so an offsetting labor-substitution channel is unlikely.

Firms that disclosed more AI before ChatGPT did not earn higher returns after it. The cumulative return effect is +1.8 points per standard deviation (standard error 4.3, Holm p = 0.68). This test is less precise: it can exclude an AI premium above 10 points over four years, but not a small one.

<!--FIGURE3-->

The year-by-year estimates (Figure 3) move from slightly negative for disclosures made before ChatGPT (−0.78 points, p = 0.08) to zero afterwards (+0.09, p = 0.70); the difference of +0.87 points is marginal (p = 0.08). Hype, with AI talk spreading to firms that change nothing, would predict the opposite. The pattern fits AI language becoming slightly more informative as the tools matured, but no single year differs significantly from zero.

### 3.3 Prediction and portfolios

<!--TABLE3-->

Out-of-sample R² is negative for every model (Table 3), worst in fiscal 2022, when training covers only the pandemic years, whose rebound patterns did not persist. Adding the AI score lowers accuracy for OLS and elastic net. It raises R² by 3.5 points for random forest and 7.8 for gradient boosting, but the gain comes almost entirely from fiscal 2023 and disappears in 2024: a one-year pattern, not a stable relationship.

<!--TABLE4-->

<!--FIGURE4-->

The portfolio confirms the panel result in investment terms (Table 4, Figure 4). The equal-weighted long–short portfolio earns nothing over 63 months, with a Sharpe ratio of zero. The value-weighted portfolio earns 4.6% a year (Sharpe 0.35) with a monthly alpha of 0.62% that is not significant (t = 1.40) and a maximum drawdown of 22%. Turnover is low (20% a year), so trading costs do not change the result.

### 3.4 Robustness and an exploratory pattern

No pre-specified variation is significant at the 5% level (Annex E): adding producers back, removing the digital control, excluding fiscal 2020, industry-by-year controls, exact matching, seed words only, and a return window ending December 2023.

One exploratory comparison, which was not pre-specified, locates the raw "AI stock" effect. Firms that mentioned AI in fiscal 2021 earned 11.5 points more than other firms afterwards if producers are excluded (p = 0.36), but 31 points more if they are included (p = 0.02), and 23 points with controls (p = 0.08). The visible AI premium belongs to the firms that sell AI rather than to the firms that say they use it.

## 4. Conclusion and Implementation Risks

This study tested whether an investor can evaluate a firm's AI implementation from its 10-K. The replicated word-embedding measure identifies with high precision which firms describe AI activity and separates AI from general digital language, but that information does not translate into growth or returns. Among firms that use rather than produce AI, disclosed AI exposure predicts neither next-year sales growth nor the returns that followed ChatGPT, and the sales result is precise enough to exclude economically relevant positive effects. Compared with Babina et al. (2024), who find growth effects for AI investment measured from hiring, the results suggest that disclosure reveals that firms discuss AI, not how much they invest in it. For an investor, the implication is to treat AI language in annual reports as uninformative about growth and to look for evidence of AI investment instead.

Several risks limit deployment. Overfitting is controlled by cross-fitting and walk-forward evaluation, but the one apparent predictive gain was confined to a single year, which illustrates how easily nonlinear models find temporary patterns in short panels. The data cover six fiscal years and one large market episode, and the return test excludes firms that were acquired or delisted, so it cannot be generalised to other periods. Disclosure is strategic, and the incentive to describe AI changed sharply in 2023, so the measure must be re-validated when the regulatory or market environment changes. Computation is modest (about an hour of model training on a standard cloud machine), but the human validation that detected the failure of the specificity rules does not scale. Finally, separating AI substance from talk appears to require supervised or language models trained on human-coded examples, the natural next step together with public measures of AI investment.

## References

Babina, T., Fedyk, A., He, A., & Hodson, J. (2024). Artificial intelligence, firm growth, and product innovation. *Journal of Financial Economics*, 151, 103745.

Chernozhukov, V., Chetverikov, D., Demirer, M., Duflo, E., Hansen, C., Newey, W., & Robins, J. (2018). Double/debiased machine learning for treatment and structural parameters. *The Econometrics Journal*, 21(1), C1–C68.

Eisfeldt, A. L., Schubert, G., Taska, B., & Zhang, M. B. (2023). Generative AI and firm values. NBER Working Paper 31222.

Gu, S., Kelly, B., & Xiu, D. (2020). Empirical asset pricing via machine learning. *Review of Financial Studies*, 33(5), 2223–2273.

Li, K., Mai, F., Shen, R., & Yan, X. (2021). Measuring corporate culture using machine learning. *Review of Financial Studies*, 34(7), 3265–3315.

Securities and Exchange Commission [SEC] (2024). SEC charges two investment advisers with making false and misleading statements about their use of artificial intelligence. Press release 2024-36.

Sautner, Z., van Lent, L., Vilkov, G., & Zhang, R. (2023). Firm-level climate change exposure. *Journal of Finance*, 78(3), 1449–1498.
