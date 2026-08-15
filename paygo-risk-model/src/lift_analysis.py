"""
lift_analysis.py
-----------------
A hard 0.5-probability threshold is the wrong evaluation frame for this
use case. In practice, Sun King's ops/collections team doesn't binary-
classify accounts - they rank all customers by risk score and prioritize
field-agent follow-up (calls, visits, payment reminders) on the highest-
risk slice, subject to how many agent-hours are available that week.

The right metric for that workflow is CAPTURE RATE BY DECILE / LIFT:
"If we only have bandwidth to follow up with the riskiest 10% of
customers, what fraction of actual future defaulters does that catch?"

This script computes exactly that from the scored customer file.
"""

import json
from pathlib import Path

import pandas as pd

OUT_DIR = Path(__file__).parent / "../outputs"

df = pd.read_csv(OUT_DIR / "scored_customers.csv")
df = df.sort_values("risk_score", ascending=False).reset_index(drop=True)
df["decile"] = pd.qcut(df.index, 10, labels=[f"{i+1}0%" for i in range(10)])

total_defaults = df["default_30d"].sum()

rows = []
cum_defaults = 0
for i, decile in enumerate([f"{i+1}0%" for i in range(10)]):
    chunk = df[df["decile"] == decile]
    n = len(chunk)
    d = chunk["default_30d"].sum()
    cum_defaults += d
    rows.append({
        "decile": decile,
        "n_customers": int(n),
        "defaults_in_decile": int(d),
        "default_rate_in_decile": round(d / n, 4),
        "cumulative_defaults_captured": int(cum_defaults),
        "pct_of_all_defaults_captured": round(cum_defaults / total_defaults, 4),
    })

lift_table = pd.DataFrame(rows)
lift_table.to_csv(OUT_DIR / "lift_table.csv", index=False)

top10_capture = lift_table.iloc[0]["pct_of_all_defaults_captured"]
top20_capture = lift_table.iloc[1]["pct_of_all_defaults_captured"]
top30_capture = lift_table.iloc[2]["pct_of_all_defaults_captured"]

summary = {
    "total_defaults": int(total_defaults),
    "total_customers": int(len(df)),
    "top10_pct_customers_capture_rate": round(float(top10_capture), 4),
    "top20_pct_customers_capture_rate": round(float(top20_capture), 4),
    "top30_pct_customers_capture_rate": round(float(top30_capture), 4),
    "random_baseline_top10_capture": 0.10,
    "random_baseline_top20_capture": 0.20,
    "random_baseline_top30_capture": 0.30,
}
with open(OUT_DIR / "lift_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print(lift_table.to_string(index=False))
print("\n=== Headline lift numbers ===")
print(f"Top 10% riskiest customers capture {top10_capture:.1%} of all future defaults "
      f"(vs. 10% expected at random)")
print(f"Top 20% riskiest customers capture {top20_capture:.1%} of all future defaults "
      f"(vs. 20% expected at random)")
print(f"Top 30% riskiest customers capture {top30_capture:.1%} of all future defaults "
      f"(vs. 30% expected at random)")
