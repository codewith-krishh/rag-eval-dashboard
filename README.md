# RAG Evaluation Dashboard

**Live app:** [DASHBOARD_URL](https://rag-eval-dashboard-2026.streamlit.app/) · **The evaluator and the audit behind it:** [EVAL_REPO_URL](https://github.com/codewith-krishh/rag-eval-audit)

An interactive view of an audit I ran on an automated RAG evaluator. I planted known failures in a 28-row test set and checked what the evaluator caught, what it missed and what it wrongly flagged. This dashboard lets you explore every run instead of reading tables.

## What you can do

- **Results tab:** pick a run, move the faithfulness threshold slider and watch three headline numbers change (abstention rate, flagged rows among answered rows, mean context precision). Scores are charted by failure type, and any row can be opened to read the question, the answer, the reference answer and the retrieved text.
- **Cross-check tab:** two independent evaluators (RAGAS and TruLens) scored the same rows. See how closely they rank the rows, which rows each one flags and the rows where they disagree.
- **Limits tab:** how much scores move when nothing changes (a repeat run), how often the judge agreed with a human grader, and other caveats.

## What it shows

On the baseline run, the faithfulness flag caught all 10 real failures but also flagged 4 of 10 clean answers, and no threshold fixes that. A flag is a prompt to look at a row, not proof of a hallucination. The full write-up is in the [evaluation repo](https://github.com/codewith-krishh/rag-eval-audit).

## Run it locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

No API key is needed: the app only reads precomputed results from `results/`.

## Files

| File | Purpose |
|---|---|
| `app.py` | The Streamlit app (Results, Cross-check and Limits tabs) |
| `dashboard_data.py` | Loads a results CSV and computes the headline numbers, group means, noise and cross-check statistics |
| `results/*.csv` | Scored runs copied from the evaluation repo (`baseline`, `clean_planted`, `noise_rerun`) and the TruLens scores (`trulens_run`) |
| `results/eval_set.jsonl`, `results/eval_set_clean.jsonl` | The test sets. The results CSVs store only the number of retrieved chunks, so the row drill-down reads the chunk text from these |
| `requirements.txt` | Only what the dashboard imports: `streamlit`, `pandas`, `altair`, `jinja2` |

## Notes

- The run selector applies to the Results tab. Cross-check and Limits always use the `baseline` run.
- The hand-grading figures on the Limits tab (6 of 9 decided rows agreed) were recorded by hand during the audit. They are not computed from any file and are labelled that way in the app.
- To add a run, drop its CSV into `results/` and, if it was scored on a different test set, add it to `CONTEXT_SOURCES` in `app.py`.
- Hosted on Streamlit Community Cloud.