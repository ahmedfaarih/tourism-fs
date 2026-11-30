"""
Generates a chart comparing the BIC-selected vs. walk-forward-selected SARIMA
settings (Brownlee ch. 13 method) across all 4 model variants, on the single
12-month holdout.

Reads from model_outputs/baseline_eval_metrics.csv and
model_outputs/walkforward_eval_metrics.csv (already-committed CSVs, nothing
recomputed here) and writes a PNG to model_outputs/walkforward_chart/.
"""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

ROOT = Path(__file__).parent.parent
OUT = ROOT / "model_outputs" / "walkforward_chart"
OUT.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

bic = pd.read_csv(ROOT / "model_outputs" / "baseline_eval_metrics.csv")
wf = pd.read_csv(ROOT / "model_outputs" / "walkforward_eval_metrics.csv")

bic = bic[bic["model"] != "seasonal_naive"]
df = bic.merge(wf, on="model", suffixes=("_bic", "_walkforward"))

fig, ax = plt.subplots(figsize=(9, 5.5))
x = range(len(df))
width = 0.35
ax.bar([i - width / 2 for i in x], df["mape_bic"], width, label="BIC-selected settings", color="#4C72B0")
ax.bar([i + width / 2 for i in x], df["mape_walkforward"], width, label="Walk-forward-selected settings (ch. 13)", color="#DD8452")

for i, (bic_val, wf_val) in enumerate(zip(df["mape_bic"], df["mape_walkforward"])):
    better = "better" if wf_val < bic_val else "worse"
    color = "#2a7f3e" if better == "better" else "#a83232"
    ax.annotate(better, xy=(i + width / 2, wf_val), xytext=(0, 5), textcoords="offset points",
                ha="center", fontsize=9, color=color, fontweight="bold")

ax.set_xticks(list(x))
ax.set_xticklabels(df["model"], rotation=15)
ax.set_ylabel("MAPE (%) on the 12-month holdout")
ax.set_title("BIC-selected vs. walk-forward-selected SARIMA settings, by model variant")
ax.legend()
plt.tight_layout()
plt.savefig(OUT / "bic_vs_walkforward_mape.png", dpi=150)
plt.close()

print(f"Wrote {OUT / 'bic_vs_walkforward_mape.png'}")
