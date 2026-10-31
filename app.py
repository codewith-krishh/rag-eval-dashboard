# app.py
import math
from pathlib import Path

import streamlit as st

from dashboard_data import (
    FTYPE, ID, METRICS, RunLoadError, add_derived, list_runs, load_run, summarize,
)

st.set_page_config(page_title="RAG evaluation dashboard", layout="wide")

# Anchored to this file, so it also works on Streamlit Cloud (Day 4)
DATA_DIR = Path(__file__).parent / "results"


@st.cache_data
def get_run(path_str):
    return load_run(path_str)


st.title("RAG evaluation dashboard")

# ---------- sidebar ----------
runs = list_runs(DATA_DIR)
if not runs:
    st.error(f"No run files found in {DATA_DIR}")
    st.stop()

names = [p.stem for p in runs]
default = names.index("baseline") if "baseline" in names else 0
run_name = st.sidebar.selectbox("Run", names, index=default)

threshold = st.sidebar.slider("Faithfulness threshold", 0.0, 1.0, 0.9, 0.05)
st.sidebar.caption(
    "Rows scoring below this are marked *needs review*. On the baseline, "
    "0.7 and 0.9 behaved identically, and 0.6 lost 3 of the 10 real failures."
)

# ---------- load + derive ----------
try:
    raw = get_run(str(DATA_DIR / f"{run_name}.csv"))
except RunLoadError as e:
    st.error(str(e))
    st.stop()

df = add_derived(raw, round(threshold, 2))
s = summarize(df)

def pct(x):
    return "—" if math.isnan(x) else f"{x:.1%}"

st.caption(
    f"Run **{run_name}** · {s['n_rows']} rows · threshold {threshold:.2f}. "
    "Percentages use this run's rows only."
)

c1, c2, c3 = st.columns(3)
c1.metric("Abstention rate", pct(s["abstention_rate"]))
c1.caption(f"{s['n_abstained']} of {s['n_rows']} rows declined to answer")

c2.metric("Needs review (answered rows)", pct(s["needs_review_rate"]))
c2.caption(f"{s['n_needs_review']} of {s['n_answered']} answered rows")

c3.metric("Mean context precision", f"{s['mean_context_precision']:.2f}")
c3.caption("Wrong-context rows score 0.0, so retrieval failures pull this down")

st.caption(
    "*Needs review* is a prompt to look at a row, not proof of hallucination. "
    "On the baseline the flag caught 10 of 10 planted failures but also "
    "4 of 10 clean rows."
)

st.subheader("Rows")

types = sorted(df[FTYPE].dropna().unique())
chosen = st.multiselect("Failure type", types, default=types)

metric_cols = [m for m in METRICS if m in df.columns]
cols = [ID, FTYPE] + metric_cols + ["needs_review", "abstained"]
view = (
    df[df[FTYPE].isin(chosen)][cols]
    .rename(columns={FTYPE: "failure type", "needs_review": "needs review"})
)


def flag_style(v):
    return "background-color: #f8d7da; color: #842029" if v else ""


def abstain_style(v):
    return "background-color: #e2e3e5; color: #41464b" if v else ""


styled = (
    view.style
    .map(flag_style, subset=["needs review"])
    .map(abstain_style, subset=["abstained"])
    .format({m: "{:.2f}" for m in metric_cols}, na_rep="—")
)

st.dataframe(styled, hide_index=True)
st.caption(
    f"Showing {len(view)} of {len(df)} rows · "
    f"{int(view['needs review'].sum())} need review"
)