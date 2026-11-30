"""
Generates charts for the origin-country-FX, bed-capacity, and stay-length findings
(the three items from the supervisor's 3rd round of feedback). The bed-capacity
occupancy chart itself already lives in eda/tourism_eda.ipynb; this script covers
the origin-FX comparison, the stay-length within-year comparison, and the
Granger-causality before/after-excluding-2020 comparison.

Reads from model_outputs/ and prophet_model/model_outputs/ (already-committed CSVs,
nothing recomputed here) and writes PNGs to model_outputs/fx_bed_stay_charts/.
"""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

ROOT = Path(__file__).parent.parent
OUT = ROOT / "model_outputs" / "fx_bed_stay_charts"
OUT.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

# --- Chart 1: origin_fx vs demand_only, year by year, both model families ---
sarimax = pd.read_csv(ROOT / "model_outputs" / "origin_fx_vs_demand_only_sarimax.csv")
prophet = pd.read_csv(ROOT / "prophet_model" / "model_outputs" / "origin_fx_vs_demand_only_prophet.csv")

fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

for ax, df, demand_col, fx_col, name in [
    (axes[0], sarimax, "demand_only", "origin_fx", "SARIMAX"),
    (axes[1], prophet, "prophet_demand_only", "prophet_origin_fx", "Prophet"),
]:
    years = df["year"].astype(str)
    x = range(len(years))
    width = 0.35
    ax.bar([i - width/2 for i in x], df[demand_col], width, label="demand_only (MVR/USD)", color="#4C72B0")
    ax.bar([i + width/2 for i in x], df[fx_col], width, label="origin_fx (CNY/RUB/EUR)", color="#DD8452")
    ax.set_xticks(list(x))
    ax.set_xticklabels(years, rotation=45)
    ax.set_title(f"{name}: yearly backtest MAPE")
    ax.set_ylabel("MAPE (%)")
    ax.legend(fontsize=8)

plt.suptitle("Origin-country FX vs. MVR/USD regressor, year-by-year backtest (2017-2025)")
plt.tight_layout()
plt.savefig(OUT / "origin_fx_vs_demand_only.png", dpi=150)
plt.close()

# --- Chart 2: stay-length within-year comparison (medium vs long only, years with both) ---
stay = pd.read_csv(ROOT / "model_outputs" / "stay_length_within_year_check.csv")
stay = stay[stay["bucket"].isin(["medium", "long"])]
# keep only variant/year combos where BOTH buckets are present -- that's the actual
# within-year comparison; years with only one bucket (e.g. medium-only) aren't comparable
both_present = (
    stay.groupby(["model_family", "variant", "year"])["bucket"].nunique().reset_index(name="n")
)
both_present = both_present[both_present["n"] == 2][["model_family", "variant", "year"]]
stay = stay.merge(both_present, on=["model_family", "variant", "year"])

fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=False)

for ax, family, title in [
    (axes[0], "sarimax", "SARIMAX (demand_only)"),
    (axes[1], "prophet", "Prophet (prophet_demand_only)"),
]:
    variant = "demand_only" if family == "sarimax" else "prophet_demand_only"
    sub = stay[(stay["model_family"] == family) & (stay["variant"] == variant)]
    pivot = sub.pivot(index="year", columns="bucket", values="abs_pct_err")
    pivot.plot(kind="bar", ax=ax, color=["#55A868", "#C44E52"])
    ax.set_title(title)
    ax.set_ylabel("Mean abs. % error")
    ax.set_xlabel("Year")
    ax.legend(title="stay-length bucket")

plt.suptitle("Forecast error by stay-length bucket, within years that have both (medium vs. long)")
plt.tight_layout()
plt.savefig(OUT / "stay_length_within_year.png", dpi=150)
plt.close()

# --- Chart 3: bed-capacity Granger causality, full series vs. excluding 2020 ---
# Exact p-values read from eda/tourism_eda.ipynb's own executed Granger-causality cell.
granger = pd.DataFrame({
    "lag": [1, 2, 3, 1, 2, 3],
    "direction": ["beds -> arrivals"] * 3 + ["arrivals -> beds"] * 3,
    "full_series": [0.0000, 0.0000, 0.0000, 0.0001, 0.0002, 0.0005],
    "excl_2020": [0.5791, 0.8731, 0.9196, 0.0840, 0.2133, 0.2136],
})

fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

for ax, direction in zip(axes, ["beds -> arrivals", "arrivals -> beds"]):
    sub = granger[granger["direction"] == direction]
    x = range(len(sub))
    width = 0.35
    # floor tiny p-values so the "full series" bars are visible on a log scale
    full_plot = sub["full_series"].clip(lower=1e-4)
    ax.bar([i - width/2 for i in x], full_plot, width, label="Full series (2009-2026)", color="#C44E52")
    ax.bar([i + width/2 for i in x], sub["excl_2020"], width, label="Excluding 2020", color="#55A868")
    ax.axhline(0.05, color="black", linestyle="--", linewidth=1, label="p = 0.05 significance line")
    ax.set_yscale("log")
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"lag {l}" for l in sub["lag"]])
    ax.set_title(f"Granger test: {direction}")
    ax.set_ylabel("p-value (log scale)")
    ax.legend(fontsize=8)

plt.suptitle("Bed capacity <-> arrivals Granger causality: a COVID-shock artifact, not real causality")
plt.tight_layout()
plt.savefig(OUT / "bed_capacity_granger_causality.png", dpi=150)
plt.close()

print("Wrote:")
print(f"  {OUT / 'origin_fx_vs_demand_only.png'}")
print(f"  {OUT / 'stay_length_within_year.png'}")
print(f"  {OUT / 'bed_capacity_granger_causality.png'}")
