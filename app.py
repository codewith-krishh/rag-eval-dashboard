# app.py
import json
import math
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from dashboard_data import (
    CLEAN, FTYPE, ID, METRICS, RunLoadError, add_derived, cross_check, group_means,
    list_runs, load_run, load_trulens, noise_stats, parse_contexts, sort_rows, summarize,
)

st.set_page_config(page_title="RAG evaluation dashboard", layout="wide")

# Anchored to this file, so it also works on Streamlit Cloud (Day 4)
DATA_DIR = Path(__file__).parent / "results"

# ---- adjust to match the header of your results CSVs (drill-down text fields)
QUESTION, CONTEXTS, ANSWER, REFERENCE = "question", "contexts", "answer", "reference"

# The results CSVs only store n_contexts, not the context text. The text lives in the
# eval-set files from Week 32. Copy them into results/ (they are not run files, so the
# run selector ignores them) and map each run to the eval set it was scored on.
CONTEXT_SOURCES = {
    "baseline": "eval_set.jsonl",
    "noise_rerun": "eval_set.jsonl",
    "clean_planted": "eval_set_clean.jsonl",
}

# ---- recorded by hand in Week 32 Day 5 (hand_grade_verdicts.csv / day5_findings.md).
# NOT computed from any CSV on this page, and labelled that way where it is shown.
HAND_GRADE = {
    "graded": 10,
    "decided": 9,
    "agreed": 6,
    "borderline": ["q27"],
    "judge_too_strict": ["q01", "q11", "q15"],
}



@st.cache_data
def get_run(path_str):
    return load_run(path_str)


@st.cache_data
def get_trulens(path_str):
    return load_trulens(path_str)


@st.cache_data
def get_context_map(path_str):
    """id -> list of context strings, read from an eval-set .jsonl file."""
    out = {}
    with open(path_str, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            out[rec.get(ID)] = parse_contexts(rec.get("retrieved_contexts"))
    return out


def pct(x):
    return "—" if math.isnan(x) else f"{x:.1%}"


def num(x, digits=2):
    return "—" if x is None or pd.isna(x) else f"{x:.{digits}f}"


# ---------------------------------------------------------------- chart helper

def metric_chart(labels, values, kinds, title):
    """Horizontal bars: every group keeps its own label (vertical axes silently drop
    overlapping labels). Value printed at the end of each bar, so a real 0.00 can't be
    mistaken for a missing bar. Groups with no data show 'n/a'."""
    d = pd.DataFrame({"group": labels, "value": values, "kind": kinds})
    d["x"] = d["value"].fillna(0.0)
    d["text"] = d["value"].map(lambda v: "n/a" if pd.isna(v) else f"{v:.2f}")

    y = alt.Y("group:N", sort=None, title=None,
              axis=alt.Axis(labelLimit=280, labelOverlap=False))
    x = alt.X("x:Q", scale=alt.Scale(domain=[0, 1.15]), title=None,
              axis=alt.Axis(values=[0, 0.25, 0.5, 0.75, 1.0], format=".2f"))
    color = alt.Color(
        "kind:N", legend=None,
        scale=alt.Scale(domain=["clean", "failure type"], range=["#7a8794", "#d9534f"]),
    )
    bars = alt.Chart(d).mark_bar().encode(
        y=y, x=x, color=color, tooltip=["group", alt.Tooltip("text", title="mean")]
    )
    labels_layer = alt.Chart(d).mark_text(
        align="left", dx=4, fontSize=12, color="#9aa5b1"
    ).encode(y=y, x=x, text="text:N")
    return (bars + labels_layer).properties(height=alt.Step(30), title=title)


# ------------------------------------------------------------ cross-check tab

def render_cross_check(thr):
    st.subheader("Do two independent evaluators agree?")
    st.caption(
        "RAGAS and TruLens scored the same rows of `baseline.csv`. This tab ignores the "
        "run selector; the faithfulness threshold slider still applies."
    )
    base_path, tl_path = DATA_DIR / "baseline.csv", DATA_DIR / "trulens_run.csv"
    missing = [p.name for p in (base_path, tl_path) if not p.exists()]
    if missing:
        st.info(f"Needs {', '.join(missing)} in {DATA_DIR.name}/")
        return
    try:
        base, tl = get_run(str(base_path)), get_trulens(str(tl_path))
    except RunLoadError as e:
        st.error(str(e))
        return

    cc = cross_check(base, tl, thr)
    if cc["only_in_ragas"] or cc["only_in_trulens"]:
        st.warning(
            f"Compared {cc['n_merged']} rows present in both files. "
            f"Only in RAGAS: {cc['only_in_ragas'] or 'none'}. "
            f"Only in TruLens: {cc['only_in_trulens'] or 'none'}."
        )

    st.markdown("**1. Do they rank the rows the same way?**")
    cols = st.columns(len(cc["rhos"]))
    for col, r in zip(cols, cc["rhos"]):
        col.metric(r["label"], num(r["rho"]))
        col.caption(f"Spearman rank correlation, {r['n']} rows")
    st.caption(
        "Spearman compares orderings, not raw values: 1.00 means both tools put the rows "
        "in the same order, 0 means no relationship."
    )

    st.markdown("**2. Do they flag the same rows?**")
    by_type = cc["by_type"].rename(columns={
        "answered": "answered rows",
        "ragas_flagged": "RAGAS flagged",
        "trulens_flagged": "TruLens flagged",
    })
    by_type.index.name = "failure type"
    st.dataframe(by_type)
    st.caption(
        f"Flag = answered row with faithfulness (RAGAS) or groundedness (TruLens) below "
        f"{thr:.2f}. Abstained rows are left out of both."
    )

    dis = cc["disagreements"]
    st.markdown(f"**3. The {len(dis)} rows where the flags differ**")
    if dis.empty:
        st.success("No disagreements at this threshold.")
    else:
        n_r = int((dis["flagged by"] == "RAGAS only").sum())
        n_t = len(dis) - n_r
        shown = dis.rename(columns={
            FTYPE: "failure type",
            "faithfulness": "RAGAS faithfulness",
            "tl_groundedness": "TruLens groundedness",
        })
        st.dataframe(
            shown.style.format(
                {"RAGAS faithfulness": "{:.2f}", "TruLens groundedness": "{:.2f}"}, na_rep="—"
            ),
            hide_index=True,
        )
        st.caption(
            f"{n_r} flagged by RAGAS only, {n_t} by TruLens only. Read the failure-type "
            f"column: a RAGAS-only row of type `{CLEAN}` is probably a false alarm, while a "
            "RAGAS-only row with a real failure type is probably something TruLens missed."
        )
    if cc["n_groundedness_missing"]:
        st.warning(
            f"{cc['n_groundedness_missing']} answered rows have no groundedness score, "
            "so they cannot be flagged by TruLens."
        )


# ------------------------------------------------------------------ limits tab

def render_limits(thr):
    st.subheader("How far can you trust these scores?")

    base_path, noise_path = DATA_DIR / "baseline.csv", DATA_DIR / "noise_rerun.csv"
    st.markdown("**1. If nothing changes, do the scores?**")
    if not (base_path.exists() and noise_path.exists()):
        st.info(f"Needs baseline.csv and noise_rerun.csv in {DATA_DIR.name}/")
        base = None
    else:
        try:
            base = get_run(str(base_path))
            rerun = get_run(str(noise_path))
        except RunLoadError as e:
            st.error(str(e))
            base = None
        else:
            ns = noise_stats(base, rerun, thr)
            st.caption(
                f"The same {ns['n_ids']} rows were scored twice with identical inputs "
                "(baseline vs `noise_rerun.csv`). Any change is judge noise."
            )
            table = ns["table"].rename(columns={"metric": "metric"})
            st.dataframe(
                table.style.format(
                    {"mean change": "{:.3f}", "largest change": "{:.2f}"}, na_rep="—"
                ),
                hide_index=True,
            )
            st.metric(
                "Rows whose needs-review flag flipped",
                f"{ns['flag_flips']} of {ns['n_ids']}",
            )
            rel_max = ns["table"].loc[
                ns["table"]["metric"] == "answer_relevancy", "largest change"
            ].iloc[0]
            if not pd.isna(rel_max):
                st.caption(
                    f"Answer relevancy moved by up to {rel_max:.2f} on identical inputs, "
                    "so treat gaps smaller than that on a single row as noise."
                )

    st.markdown("**2. Does the judge agree with a human?**")
    h = HAND_GRADE
    c1, c2 = st.columns(2)
    c1.metric("Agreed with the judge", f"{h['agreed']} of {h['decided']} decided rows")
    c2.metric("Rows hand-graded", h["graded"])
    st.caption(
        f"Graded against the retrieved context only. {len(h['borderline'])} borderline row "
        f"({', '.join(h['borderline'])}) is not counted as decided. The judge was never too "
        f"lenient; it was too strict on {', '.join(h['judge_too_strict'])}. "
        "These figures were recorded by hand in Week 32 and are not recomputed on this page."
    )

    st.markdown("**3. Other limits**")
    bullets = [
        "A needs-review flag is a prompt to look at a row, not proof of a hallucination.",
    ]
    if base is not None:
        n = len(base)
        bullets.insert(
            0, f"Small evaluation set: {n} rows, so one row moves a percentage by about "
               f"{100 / n:.0f} points."
        )
    for b in bullets:
        st.markdown(f"- {b}")


# ---------- sidebar ----------
st.title("RAG evaluation dashboard")

runs = list_runs(DATA_DIR)
if not runs:
    st.error(f"No run files found in {DATA_DIR}")
    st.stop()

names = [p.stem for p in runs]
default = names.index("baseline") if "baseline" in names else 0
run_name = st.sidebar.selectbox("Run", names, index=default)
st.sidebar.caption(
    "The run selector applies to the Results tab. Cross-check and Limits always "
    "compare against `baseline`."
)

threshold = st.sidebar.slider("Faithfulness threshold", 0.0, 1.0, 0.9, 0.05)
st.sidebar.caption(
    "Rows scoring below this are marked *needs review*. On the baseline, "
    "0.7 and 0.9 behaved identically, and 0.6 lost 3 of the 10 real failures."
)
thr = round(threshold, 2)

tab_results, tab_cross, tab_limits = st.tabs(["Results", "Cross-check", "Limits"])

with tab_cross:
    render_cross_check(thr)

with tab_limits:
    render_limits(thr)

# ---------- Results tab: load + derive ----------
with tab_results:
    try:
        raw = get_run(str(DATA_DIR / f"{run_name}.csv"))
    except RunLoadError as e:
        st.error(str(e))
        st.stop()

    df = add_derived(raw, thr)
    s = summarize(df)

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

    # ---------- charts ----------
    st.subheader("Scores by failure type")
    means = group_means(df)
    order = ([CLEAN] if CLEAN in means.index else []) + [g for g in means.index if g != CLEAN]

    CHARTS = [
        ("faithfulness", "Faithfulness (answered rows only)", "answered"),
        ("answer_relevancy", "Answer relevancy, clipped at 0 (answered rows only)", "answered"),
        ("context_precision", "Context precision (all rows)", "rows"),
        ("context_recall", "Context recall (all rows)", "rows"),
    ]
    grid = st.columns(2)
    slot = 0
    for metric, title, n_col in CHARTS:
        if metric not in means.columns:
            continue
        labels = [
            f"{'none (clean)' if g == CLEAN else g} (n={int(means.loc[g, n_col])})"
            for g in order
        ]
        values = [means.loc[g, metric] for g in order]
        kinds = ["clean" if g == CLEAN else "failure type" for g in order]
        grid[slot % 2].altair_chart(metric_chart(labels, values, kinds, title))
        slot += 1

    no_answers = [g for g in order if means.loc[g, "answered"] == 0]
    st.caption(
        "Each bar is the mean over the rows of that failure type; n is how many rows were "
        "averaged. Grey is the clean group. A bar labelled 0.00 is a real zero."
    )
    if no_answers:
        st.caption(
            f"No faithfulness or relevancy bar for {', '.join(no_answers)}: every row of "
            "that type abstained, and an abstention has nothing to score."
        )
    with st.expander("Numbers behind the charts"):
        st.dataframe(
            means.rename(columns={"rows": "all rows", "answered": "answered rows"})
            .style.format({m: "{:.2f}" for m in METRICS}, na_rep="—")
        )

    # ---------- rows table ----------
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

    # ---------- drill-down ----------
    st.subheader("Drill into one row")
    SORTS = {
        "File order": "id",
        "Worst faithfulness first": "faithfulness",
        "Lowest context precision first": "context_precision",
    }
    sort_label = st.radio("Order rows by", list(SORTS), horizontal=True)
    pool = sort_rows(df[df[FTYPE].isin(chosen)], SORTS[sort_label])

    if pool.empty:
        st.info("No rows match the failure-type filter above.")
    else:
        if SORTS[sort_label] == "faithfulness":
            st.caption(
                "Abstained rows sort to the bottom: their faithfulness of 0 is not a "
                "hallucination."
            )
        by_id = pool.set_index(ID)

        def row_label(i):
            r = by_id.loc[i]
            tag = " · abstained" if r["abstained"] else (" · needs review" if r["needs_review"] else "")
            return f"{i} · {r[FTYPE]} · faithfulness {num(r['faithfulness'])}{tag}"

        picked = st.selectbox("Row", list(pool[ID]), format_func=row_label)
        row = by_id.loc[picked]

        if row["abstained"]:
            st.info(
                "Abstained: the answer declined to respond. Faithfulness 0 here is "
                "expected and is not counted as a hallucination."
            )
        elif row["needs_review"]:
            st.error(
                f"Needs review: faithfulness {num(row['faithfulness'])} is below the "
                f"{thr:.2f} threshold."
            )
        else:
            st.success("Not flagged at this threshold.")

        score_cols = st.columns(len(metric_cols))
        for col, m in zip(score_cols, metric_cols):
            col.metric(m.replace("_", " "), num(row[m]))

        if "context_precision" in row.index and row["context_precision"] == 0:
            st.warning(
                "Context precision is 0.00: none of the retrieved contexts were judged "
                "relevant. That is a retrieval failure or an out-of-scope question, and "
                "the metric can't tell which."
            )

        missing_fields = [c for c in (QUESTION, ANSWER, REFERENCE) if c not in df.columns]
        if missing_fields:
            st.warning(
                f"These columns are not in {run_name}.csv: {missing_fields}. "
                f"Found: {list(df.columns)}. Adjust QUESTION / ANSWER / REFERENCE "
                "at the top of app.py."
            )
        else:
            st.markdown("**Question**")
            st.write(row[QUESTION])
            left, right = st.columns(2)
            with left:
                st.markdown("**Answer given**")
                st.write(row[ANSWER])
            with right:
                st.markdown("**Reference answer**")
                st.write(row[REFERENCE])

            # contexts: from the CSV if it has them, else from the eval-set file
            ctxs, ctx_note = None, None
            if CONTEXTS in df.columns:
                ctxs = parse_contexts(row[CONTEXTS])
            else:
                src = CONTEXT_SOURCES.get(run_name)
                src_path = DATA_DIR / src if src else None
                if src_path is not None and src_path.exists():
                    ctx_map = get_context_map(str(src_path))
                    if picked in ctx_map:
                        ctxs = ctx_map[picked]
                    else:
                        ctx_note = f"{picked} is not in {src}."
                else:
                    ctx_note = (
                        f"The context text isn't stored in {run_name}.csv"
                        + (f" and {src} isn't in {DATA_DIR.name}/." if src else
                           f"; add {run_name} to CONTEXT_SOURCES in app.py.")
                    )

            n_ctx = row["n_contexts"] if "n_contexts" in row.index else None
            if ctxs is None:
                count = f" ({int(n_ctx)} retrieved)" if n_ctx is not None and not pd.isna(n_ctx) else ""
                st.markdown(f"**Retrieved contexts{count}**")
                st.caption(ctx_note)
            else:
                st.markdown(f"**Retrieved contexts ({len(ctxs)})**")
                if not ctxs:
                    st.caption("No contexts were retrieved for this row.")
                for i, c in enumerate(ctxs, 1):
                    with st.container(border=True):
                        st.caption(f"Context {i}")
                        st.write(c)