import ast
import json
from pathlib import Path

import pandas as pd

# adjust to match Step 0
ID, FTYPE = "id", "failure_type"
METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
REQUIRED = [ID, FTYPE, "faithfulness", "answer_relevancy", "context_precision"]
DEFAULT_THRESHOLD = 0.9
CLEAN = "none"  # the failure_type value that means "no planted or natural failure"

# Day 3: our internal name -> the column name in trulens_run.csv.
# Adjust the right-hand side to match the header of your TruLens file.
TRULENS_COLS = {
    "tl_groundedness": "tl_groundedness",
    "tl_answer_relevance": "tl_answer_relevance",
    "tl_context_relevance": "tl_context_relevance",
}

# (RAGAS column, TruLens column, label) -- the three pairs the cross-check compares
CROSS_PAIRS = [
    ("faithfulness", "tl_groundedness", "Faithfulness vs groundedness"),
    ("answer_relevancy", "tl_answer_relevance", "Answer relevancy vs answer relevance"),
    ("context_precision", "tl_context_relevance", "Context precision vs context relevance"),
]


class RunLoadError(Exception):
    """Raised with a human-readable message when a results file is unusable."""


def load_run(path, threshold=DEFAULT_THRESHOLD):
    """Load a results CSV defensively and return a DataFrame with derived columns."""
    path = Path(path)
    try:
        df = pd.read_csv(path)
    except Exception as e:
        raise RunLoadError(f"Could not read {path.name}: {e}") from e

    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise RunLoadError(
            f"{path.name} is missing columns {missing}. Found: {list(df.columns)}"
        )
    if df.empty:
        raise RunLoadError(f"{path.name} has no rows.")
    if df[ID].isna().any() or df[ID].duplicated().any():
        raise RunLoadError(
            f"{path.name} has blank or duplicate ids. Was it re-saved from Excel?"
        )

    for m in METRICS:
        if m in df.columns:
            df[m] = pd.to_numeric(df[m], errors="coerce")

    return add_derived(df, threshold)


def add_derived(df, threshold=DEFAULT_THRESHOLD):
    """Compute abstained / relevancy_clipped / needs_review. Re-run when the slider moves."""
    df = df.copy()
    rel = df["answer_relevancy"]
    df["abstained"] = rel.abs() < 1e-9               # decided on the RAW value
    df["relevancy_clipped"] = rel.clip(lower=0)      # only for averaging
    df["needs_review"] = (~df["abstained"]) & (df["faithfulness"] < threshold)
    return df


def summarize(df):
    """Headline numbers computed from the DataFrame alone."""
    n = len(df)
    n_abs = int(df["abstained"].sum())
    n_ans = n - n_abs
    n_flag = int(df["needs_review"].sum())
    return {
        "n_rows": n,
        "n_abstained": n_abs,
        "abstention_rate": n_abs / n,
        "n_answered": n_ans,
        "n_needs_review": n_flag,
        "needs_review_rate": n_flag / n_ans if n_ans else float("nan"),
        "mean_context_precision": df["context_precision"].mean(),
        "mean_relevancy_clipped": df["relevancy_clipped"].mean(),
        "n_faithfulness_missing": int(df["faithfulness"].isna().sum()),
    }


def list_runs(folder="demo_results"):
    """RAGAS run CSVs the run selector can offer on Day 2 (TruLens file excluded)."""
    return sorted(p for p in Path(folder).glob("*.csv") if "trulens" not in p.name)


# ---------------------------------------------------------------- Day 3: charts

def group_means(df):
    """Mean of each metric per failure type, plus the row counts behind each mean.

    Faithfulness and relevancy skip abstained rows: an abstention scores
    faithfulness 0 and relevancy exactly 0 by construction, so averaging them in
    would make "wrong_context" look like a hallucination problem. Context
    precision and recall use every row, because a retrieval failure is a
    retrieval failure whether or not the model then abstained.
    """
    groups = sorted(df[FTYPE].dropna().unique())
    answered = df[~df["abstained"]]

    out = pd.DataFrame(index=pd.Index(groups, name=FTYPE))
    out["rows"] = df.groupby(FTYPE).size().reindex(groups, fill_value=0)
    out["answered"] = answered.groupby(FTYPE).size().reindex(groups, fill_value=0)
    out["faithfulness"] = answered.groupby(FTYPE)["faithfulness"].mean().reindex(groups)
    out["answer_relevancy"] = (
        answered.groupby(FTYPE)["relevancy_clipped"].mean().reindex(groups)
    )
    out["context_precision"] = df.groupby(FTYPE)["context_precision"].mean().reindex(groups)
    if "context_recall" in df.columns:
        out["context_recall"] = df.groupby(FTYPE)["context_recall"].mean().reindex(groups)
    return out


# ------------------------------------------------------------ Day 3: drill-down

def sort_rows(df, how):
    """Order rows for the drill-down picker.

    "faithfulness": answered rows first, lowest faithfulness first. Abstentions go
    to the bottom because their faithfulness of 0 is not a hallucination.
    "context_precision": lowest first (retrieval failures on top).
    anything else: keep file order.
    """
    if how == "faithfulness":
        return df.sort_values(
            ["abstained", "faithfulness", ID],
            ascending=[True, True, True], na_position="last", kind="stable",
        )
    if how == "context_precision":
        return df.sort_values(
            ["context_precision", ID], na_position="last", kind="stable"
        )
    return df


def parse_contexts(value):
    """A contexts cell may be a JSON list, a Python-list repr, or plain text."""
    if isinstance(value, (list, tuple)):
        return [str(x) for x in value]
    if not isinstance(value, str) or not value.strip():
        return []
    text = value.strip()
    if text.startswith("["):
        for parser in (json.loads, ast.literal_eval):
            try:
                out = parser(text)
            except Exception:
                continue
            if isinstance(out, (list, tuple)):
                return [str(x) for x in out]
    return [text]


# ------------------------------------------------------------ Day 3: cross-check

def load_trulens(path):
    """Load trulens_run.csv with our internal column names (tl_*)."""
    path = Path(path)
    try:
        df = pd.read_csv(path)
    except Exception as e:
        raise RunLoadError(f"Could not read {path.name}: {e}") from e

    wanted = [ID, *TRULENS_COLS.values()]
    missing = [c for c in wanted if c not in df.columns]
    if missing:
        raise RunLoadError(
            f"{path.name} is missing columns {missing}. Found: {list(df.columns)}. "
            "Adjust TRULENS_COLS in dashboard_data.py to match."
        )
    if df[ID].isna().any() or df[ID].duplicated().any():
        raise RunLoadError(f"{path.name} has blank or duplicate ids.")

    out = df[wanted].rename(columns={v: k for k, v in TRULENS_COLS.items()})
    for col in TRULENS_COLS:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def spearman(a, b):
    """Spearman rank correlation on rows where both values exist. Returns (rho, n)."""
    pair = pd.concat([a, b], axis=1).dropna()
    if len(pair) < 3:
        return float("nan"), len(pair)
    return pair.iloc[:, 0].rank().corr(pair.iloc[:, 1].rank()), len(pair)


def cross_check(ragas_df, trulens_df, threshold):
    """Compare RAGAS and TruLens on the rows both scored.

    A row is flagged by a tool when it is answered and its faithfulness-like score
    (RAGAS faithfulness, TruLens groundedness) is below the threshold. Abstained
    rows are excluded from both flags so the comparison is like for like.
    """
    ragas = add_derived(ragas_df, threshold)
    merged = ragas.merge(trulens_df, on=ID, how="inner", validate="one_to_one")

    merged["ragas_flag"] = merged["needs_review"]
    merged["trulens_flag"] = (~merged["abstained"]) & (merged["tl_groundedness"] < threshold)

    rhos = []
    for ragas_col, tl_col, label in CROSS_PAIRS:
        rho, n = spearman(merged[ragas_col], merged[tl_col])
        rhos.append({"label": label, "rho": rho, "n": n})

    types = sorted(merged[FTYPE].dropna().unique())
    answered = merged[~merged["abstained"]]
    by_type = pd.DataFrame(index=pd.Index(types, name=FTYPE))
    by_type["answered"] = answered.groupby(FTYPE).size().reindex(types, fill_value=0)
    by_type["ragas_flagged"] = (
        answered.groupby(FTYPE)["ragas_flag"].sum().reindex(types, fill_value=0).astype(int)
    )
    by_type["trulens_flagged"] = (
        answered.groupby(FTYPE)["trulens_flag"].sum().reindex(types, fill_value=0).astype(int)
    )

    dis = merged[merged["ragas_flag"] != merged["trulens_flag"]].copy()
    dis["flagged by"] = dis["ragas_flag"].map({True: "RAGAS only", False: "TruLens only"})
    dis = dis.sort_values(["flagged by", ID])[
        [ID, FTYPE, "faithfulness", "tl_groundedness", "flagged by"]
    ]

    return {
        "n_merged": len(merged),
        "only_in_ragas": sorted(set(ragas[ID]) - set(trulens_df[ID])),
        "only_in_trulens": sorted(set(trulens_df[ID]) - set(ragas[ID])),
        "n_groundedness_missing": int(answered["tl_groundedness"].isna().sum()),
        "rhos": rhos,
        "by_type": by_type,
        "disagreements": dis,
    }


# ----------------------------------------------------------------- Day 3: limits

NOISE_METRICS = ["faithfulness", "answer_relevancy", "context_precision"]


def noise_stats(base_df, rerun_df, threshold, tol=1e-6):
    """How much did scores move when the same rows were scored again?

    Compares the re-run against the baseline on the ids they share. "Moved" means
    the score changed by more than `tol`.
    """
    b = add_derived(base_df, threshold).set_index(ID)
    r = add_derived(rerun_df, threshold).set_index(ID)
    ids = b.index.intersection(r.index)

    rows = []
    for m in NOISE_METRICS:
        diff = (r.loc[ids, m] - b.loc[ids, m]).abs().dropna()
        rows.append({
            "metric": m,
            "rows compared": len(diff),
            "rows that moved": int((diff > tol).sum()),
            "mean change": diff.mean() if len(diff) else float("nan"),
            "largest change": diff.max() if len(diff) else float("nan"),
        })
    flips = int((b.loc[ids, "needs_review"] != r.loc[ids, "needs_review"]).sum())
    return {"n_ids": len(ids), "table": pd.DataFrame(rows), "flag_flips": flips}