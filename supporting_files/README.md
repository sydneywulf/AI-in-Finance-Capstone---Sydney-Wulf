# Supporting files

Not needed to review the results. The notebook reproduces every table and figure without opening anything here directly; these files are kept for completeness.

| File | What it is |
| --- | --- |
| `sec_data.py` | Helper that downloads 10-K filings and XBRL data from SEC EDGAR. Used only when `REBUILD = True` (via `src/data_pull.py`). It also locates the human capital section of each 10-K, only to read the employee count. |
| `sampling.py` | How the human-coding samples in `human_coding/` were drawn. Run once before any coding; not re-run by the notebook. |
| `intermediate/` | Files the pipeline writes between steps: the expansion candidates before and after the removal rule (`candidates_raw`, `candidates_kept`), all AI sentences used for sampling (`ai_sentences`), seed prevalence and nearest neighbours used to choose the seeds, the merged audit codes (`audit_coded`), the residuals of the sales-growth DML (`panel_residuals`) and the walk-forward predictions behind Table 3. |
