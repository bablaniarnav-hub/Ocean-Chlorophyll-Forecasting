"""Per-region tables and charts for the LSTM, in the same form as tuned_figures.py (run lstm_model.py first).
All scores use the same 2020-2024 test months as the tuned tree models.

- summary_by_region.csv: LSTM R2 and MAPE per region, approach A and B, each horizon, with the best tree model
  (chosen by validation) and the climatology baseline
- summary_overall.csv
- figures/skill_vs_horizon.png: LSTM vs best tree model vs climatology, A and B
- figures/region_r2.png, region_mape.png: LSTM bars A vs B per region; markers = best tree model, baseline
- figures/ape_histogram_h{h}.png: per-region histograms of LSTM absolute percentage error, A vs B
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
L = ROOT / "results" / "lstm"
T = ROOT / "results" / "tuned"
FIG = L / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10.5, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 200, "savefig.bbox": "tight"})
REGIONS = ["Barents Sea", "North Sea", "East China Sea", "Hawaii (offshore)", "Florida Keys"]
SITE_LABEL = {"barents": "Barents Sea", "northsea": "North Sea", "ecs": "East China Sea",
              "hawaii": "Hawaii (offshore)", "florida": "Florida Keys"}
A, B = "A: past chlorophyll", "B: + environment"
COL = {A: "#7f8c99", B: "#1b7f5a"}
HL = {0: "Today", 1: "1 month", 3: "3 months", 6: "6 months", 9: "9 months", 12: "12 months"}

overall = pd.read_csv(L / "metrics_overall_vs_trees.csv")
region = pd.read_csv(L / "metrics_by_region_vs_trees.csv")
H = sorted(overall.horizon.unique())

# ---------- tables
overall.pivot_table(index=["approach", "model"], columns="horizon", values=["R2", "MAPE_pct"]) \
    .round(3).to_csv(L / "summary_overall.csv")
wide = region.pivot_table(index=["horizon", "approach", "region"], columns="model",
                          values=["R2", "MAPE_pct", "n_test"])
wide.columns = [f"{m}_{v}".replace("Best tree model", "best_tree").replace("Climatology", "climatology")
                for m, v in wide.columns]
summary = wide.reset_index()
summary["n_test_months"] = summary["n_test_LSTM"].astype(int)
summary = summary[["horizon", "approach", "region", "R2_LSTM", "MAPE_pct_LSTM", "R2_best_tree", "MAPE_pct_best_tree",
                   "R2_climatology", "MAPE_pct_climatology", "n_test_months"]]
summary.round(3).to_csv(L / "summary_by_region.csv", index=False)

# ---------- skill vs horizon
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
style = {"LSTM": dict(marker="o"), "Best tree model": dict(marker="s")}
for ax, met, lab in zip(axes, ["R2", "MAPE_pct"], ["R² (log10 chlorophyll)", "MAPE (%)"]):
    for (ap, mo), g in overall[overall.model != "Climatology"].groupby(["approach", "model"]):
        g = g.sort_values("horizon")
        ax.plot(g.horizon, g[met], color=COL[ap], ls="-" if mo == "LSTM" else "--", ms=5, lw=2 if mo == "LSTM" else 1.3,
                label=f"{mo}, approach {ap[0]}", **style[mo])
    g = overall[(overall.model == "Climatology") & (overall.approach == A)].sort_values("horizon")
    ax.plot(g.horizon, g[met], "k:", lw=1.5, label="Baseline: long-term monthly average")
    ax.set_xticks(H); ax.set_xticklabels(["Today" if h == 0 else str(h) for h in H])
    ax.set_xlabel("Months ahead"); ax.set_title(lab, loc="left", fontweight="bold")
    ax.grid(alpha=0.3)
axes[1].legend(fontsize=8.5, loc="upper left", bbox_to_anchor=(1.01, 1))
fig.suptitle("LSTM vs best tuned tree model on the 2020–2024 test set (same test months)", x=0.06, ha="left",
             fontweight="bold")
fig.savefig(FIG / "skill_vs_horizon.png"); plt.close(fig)


# ---------- per-region bars
def region_bars(metric, label, fname, ylim):
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5), sharey=True)
    x = np.arange(len(REGIONS))
    for ax, h in zip(axes.flat, H):
        for k, ap in enumerate([A, B]):
            r = region[(region.horizon == h) & (region.approach == ap)]
            lstm = r[r.model == "LSTM"].set_index("region").reindex(REGIONS)[metric]
            tree = r[r.model == "Best tree model"].set_index("region").reindex(REGIONS)[metric]
            xs = x + (k - 0.5) * 0.38
            ax.bar(xs, lstm.clip(*ylim), 0.36, color=COL[ap], label=f"LSTM, approach {ap}")
            ax.scatter(xs, tree.clip(*ylim), marker="D", s=28, color="white", edgecolor="black", zorder=6,
                       label="Best tree model (same approach)" if k == 0 else None)
            for i, v in enumerate(lstm):
                if v > ylim[1] or v < ylim[0]:
                    ax.text(xs[i], ylim[1] * 0.97 if v > ylim[1] else ylim[0] + 0.03 * (ylim[1] - ylim[0]),
                            f"{'↑' if v > ylim[1] else '↓'}{v:.0f}" if metric != "R2" else f"↓{v:.1f}",
                            ha="center", va="top" if v > ylim[1] else "bottom", fontsize=7.5)
        c = region[(region.horizon == h) & (region.approach == A) & (region.model == "Climatology")] \
            .set_index("region").reindex(REGIONS)
        ax.scatter(x, c[metric].clip(*ylim), marker="_", s=500, color="black", zorder=5,
                   label="Baseline: long-term monthly average")
        for i, v in enumerate(c[metric]):
            if v > ylim[1] or v < ylim[0]:
                ax.text(i, ylim[1] * 0.88 if v > ylim[1] else ylim[0] + 0.1 * (ylim[1] - ylim[0]),
                        f"baseline {v:.0f}" if metric != "R2" else f"baseline {v:.1f}", ha="center", fontsize=7.5)
        n = region[(region.horizon == h) & (region.approach == A) & (region.model == "LSTM")] \
            .set_index("region").reindex(REGIONS).n_test.astype(int)
        ax.set_xticks(x); ax.set_xticklabels([f"{r}\n(n={v})" for r, v in zip(REGIONS, n)], fontsize=8.5)
        ax.set_title(HL[h], loc="left", fontweight="bold"); ax.grid(axis="y", alpha=0.3)
        ax.axhline(0, color="#999", lw=0.8); ax.set_ylim(*ylim)
    axes[0, 0].set_ylabel(label); axes[1, 0].set_ylabel(label)
    axes[0, 0].legend(fontsize=8.5, loc="upper left")
    fig.suptitle(f"LSTM {label} by region, approach A vs B. Diamonds = best tuned tree model; "
                 "n = test months; values off the chart are labelled", x=0.06, ha="left", fontweight="bold")
    fig.tight_layout(); fig.savefig(FIG / fname); plt.close(fig)


region_bars("R2", "R² (log10 chlorophyll)", "region_r2.png", ylim=(-0.5, 1))
region_bars("MAPE_pct", "MAPE (%)", "region_mape.png", ylim=(0, 100))

# ---------- histograms of absolute percentage error per region (LSTM, same test months as the trees)
pred = pd.read_csv(L / "predictions.csv")
trees = pd.read_csv(T / "predictions.csv")
sel = pd.read_csv(T / "selected_models.csv")
keys = ["horizon", "approach", "site", "target_month"]
common = trees[trees.version == "tuned"].merge(sel, on=["horizon", "approach", "model"])[keys]
p = pred.merge(common, on=keys)
p["APE"] = (p.predicted - p.observed).abs() / p.observed * 100
p["region"] = p.site.map(SITE_LABEL)
bins = np.arange(0, 155, 10)
for h in H:
    fig, axes = plt.subplots(1, 5, figsize=(18, 3.8), sharex=True)
    for ax, reg in zip(axes, REGIONS):
        for ap in (A, B):
            v = p[(p.horizon == h) & (p.approach == ap) & (p.region == reg)].APE.clip(upper=149.9)
            ax.hist(v, bins=bins, color=COL[ap], alpha=0.55, label=f"{ap[0]} (MAPE {v.mean():.0f}%)")
            ax.axvline(v.median(), color=COL[ap], lw=1.5, ls="--")
        ax.set_title(reg, fontweight="bold", fontsize=10.5); ax.legend(fontsize=8); ax.set_xlabel("Absolute % error")
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Test months")
    fig.suptitle(f"LSTM, {HL[h]} ahead: absolute percentage error per region, 2020–2024 "
                 "(dashed line = median; errors above 150% shown in the last bar)", x=0.06, ha="left", fontweight="bold")
    fig.tight_layout(); fig.savefig(FIG / f"ape_histogram_h{h:02d}.png"); plt.close(fig)

pd.set_option("display.width", 250)
print(summary.round(2).to_string(index=False))
