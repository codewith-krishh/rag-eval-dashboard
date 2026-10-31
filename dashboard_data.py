from pathlib import Path
import pandas as pd

# adjust to match Step 0
ID, FTYPE = "id", "failure_type"
METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
REQUIRED = [ID, FTYPE, "faithfulness", "answer_relevancy", "context_precision"]
DEFAULT_THRESHOLD = 0.9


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