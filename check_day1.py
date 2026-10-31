from dashboard_data import load_run, summarize

df = load_run("results/baseline.csv")
s = summarize(df)
for k, v in s.items():
    print(f"{k:26} {v}")

print()
print(df.groupby("failure_type")["needs_review"].agg(["sum", "count"]))

assert s["n_rows"] == 28
assert s["n_abstained"] == 7 and round(s["abstention_rate"], 3) == 0.25
assert s["n_answered"] == 21 and s["n_needs_review"] == 15
assert round(s["needs_review_rate"], 3) == 0.714
assert round(s["mean_context_precision"], 2) == 0.68
print("\nPASS: matches the Week 32 audit")