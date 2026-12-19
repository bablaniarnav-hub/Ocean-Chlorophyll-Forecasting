"""Tables and charts from results/tuned (run tune_models.py first).

- summary_overall.csv / skill_vs_horizon.png: R2 and MAPE per model, approach, horizon (tuned), plus baselines
- summary_by_region.csv: R2 and MAPE per region, approach A and B, each horizon
- region_r2.png / region_mape.png: per-region bars, approach A vs B, one panel per horizon
- ape_histogram_h{h}.png: per-region histograms of absolute percentage error, A vs B
- tuned_vs_untuned.csv, tuned_parameters.csv
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
T = ROOT / "results" / "tuned"
FIG = T / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10.5, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 200, "savefig.bbox": "tight"})
REGIONS = ["Barents Sea", "North Sea", "East China Sea", "Hawaii (offshore)", "Florida Keys"]
A, B = "A: past chlorophyll", "B: + environment"
COL = {A: "#7f8c99", B: "#1b7f5a"}
MODEL_COL = dict(zip(["Random Forest", "Extra Trees", "XGBoost", "LightGBM", "CatBoost"],
                     ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7"]))
HL = {0: "Today", 1: "1 month", 3: "3 months", 6: "6 months", 9: "9 months", 12: "12 months"}

overall = pd.read_csv(T / "metrics_overall.csv")
region = pd.read_csv(T / "metrics_by_region.csv")
preds = pd.read_csv(T / "predictions.csv")
params = pd.read_csv(T / "best_params.csv")
sel = pd.read_csv(T / "selected_models.csv")
H = sorted(overall.horizon.unique())

# ---------- tables
tuned = overall[overall.version == "tuned"]
base = overall[overall.version == "baseline"]
pd.concat([tuned, base]).pivot_table(index=["approach", "model"], columns="horizon", values=["R2", "MAPE_pct"]) \
    .round(3).to_csv(T / "summary_overall.csv")

cmp_ = overall[overall.version != "baseline"].pivot_table(index=["horizon", "approach", "model"], columns="version",
                                                           values=["R2", "MAPE_pct"])
cmp_.columns = [f"{m}_{v}" for m, v in cmp_.columns]
cmp_.round(3).to_csv(T / "tuned_vs_untuned.csv")

rows = []
for _, r in params.iterrows():
    for k, v in json.loads(r.best_params).items():
        rows.append({"model": r.model, "approach": r.approach, "horizon": r.horizon, "parameter": k, "value": v})
pd.DataFrame(rows).pivot_table(index=["model", "parameter"], columns=["approach", "horizon"], values="value",
                               aggfunc="first").to_csv(T / "tuned_parameters.csv")

# per region: model selected by validation score for each approach and horizon, and the mean over all 5 models
rt = region[region.version == "tuned"]
selected = rt.merge(sel, on=["horizon", "approach", "model"])
mean5 = rt.groupby(["horizon", "approach", "region"])[["R2", "MAPE_pct"]].agg(["mean", "min", "max"])
out = []
for (h, ap, reg), g in selected.groupby(["horizon", "approach", "region"]):
    m = mean5.loc[(h, ap, reg)]
    out.append({"horizon": h, "approach": ap, "region": reg, "selected_model": g.model.iloc[0],
                "R2_selected": g.R2.iloc[0], "MAPE_selected": g.MAPE_pct.iloc[0],
                "R2_mean_5_models": m[("R2", "mean")], "MAPE_mean_5_models": m[("MAPE_pct", "mean")],
                "n_test_months": int(g.n_test.iloc[0])})
summary = pd.DataFrame(out)
clim = region[region.model == "Climatology"].set_index(["horizon", "region"])
summary["R2_climatology"] = [clim.loc[(h, r), "R2"] for h, r in zip(summary.horizon, summary.region)]
summary["MAPE_climatology"] = [clim.loc[(h, r), "MAPE_pct"] for h, r in zip(summary.horizon, summary.region)]
summary.round(3).to_csv(T / "summary_by_region.csv", index=False)

# ---------- skill vs horizon
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, met, lab in zip(axes, ["R2", "MAPE_pct"], ["R² (log10 chlorophyll)", "MAPE (%)"]):
    for (ap, mo), g in tuned.groupby(["approach", "model"]):
        g = g.sort_values("horizon")
        ax.plot(g.horizon, g[met], marker="o", ms=4, color=MODEL_COL[mo], ls="--" if ap == A else "-",
                alpha=0.9, label=f"{mo} ({'A' if ap == A else 'B'})")
    for bm, st in (("Climatology", "k:"), ("Persistence", "k-.")):
        g = base[base.model == bm].sort_values("horizon")
        ax.plot(g.horizon, g[met], st, lw=1.5, label=f"Baseline: {'long-term monthly average' if bm == 'Climatology' else 'same as last month'}")
    ax.set_xticks(H); ax.set_xticklabels([HL[h] for h in H]); ax.set_title(lab, loc="left", fontweight="bold")
    ax.grid(alpha=0.3)
axes[1].legend(fontsize=8, ncol=2, loc="upper left", bbox_to_anchor=(1.01, 1))
fig.suptitle("Tuned models on the 2020–2024 test set (dashed = approach A, solid = approach B)", x=0.06, ha="left",
             fontweight="bold")
fig.savefig(FIG / "skill_vs_horizon.png"); plt.close(fig)


# ---------- per-region bars
def region_bars(metric, col_sel, label, fname, ylim=None):
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5), sharey=True)
    x = np.arange(len(REGIONS))
    for ax, h in zip(axes.flat, H):
        for k, ap in enumerate([A, B]):
            s = summary[(summary.horizon == h) & (summary.approach == ap)].set_index("region").reindex(REGIONS)
            m = mean5.xs((h, ap), level=(0, 1)).reindex(REGIONS)[metric]
            ax.bar(x + (k - 0.5) * 0.38, s[col_sel], 0.36, color=COL[ap], label=f"Approach {ap}")
            ax.errorbar(x + (k - 0.5) * 0.38, m["mean"], yerr=[m["mean"] - m["min"], m["max"] - m["mean"]],
                        fmt="none", ecolor="#333", elinewidth=0.9, capsize=2.5)
        c = summary[(summary.horizon == h) & (summary.approach == A)].set_index("region").reindex(REGIONS)
        ax.scatter(x, c[f"{metric.split('_')[0] if metric == 'R2' else 'MAPE'}_climatology"], marker="_", s=500,
                   color="black", zorder=5, label="Baseline: long-term monthly average")
        n = c.n_test_months
        ax.set_xticks(x); ax.set_xticklabels([f"{r}\n(n={v})" for r, v in zip(REGIONS, n)], fontsize=8.5)
        ax.set_title(HL[h], loc="left", fontweight="bold"); ax.grid(axis="y", alpha=0.3); ax.axhline(0, color="#999", lw=0.8)
        if ylim:
            ax.set_ylim(*ylim)
            # label anything that runs off the chart with its value
            clim_vals = c[f"{metric.split('_')[0] if metric == 'R2' else 'MAPE'}_climatology"].to_numpy()
            for k, ap in enumerate([A, B]):
                m = mean5.xs((h, ap), level=(0, 1)).reindex(REGIONS)[metric]
                for i, (lo_, hi_) in enumerate(zip(m["min"], m["max"])):
                    if hi_ > ylim[1]:
                        ax.text(i + (k - 0.5) * 0.38, ylim[1] * 0.97, f"↑{hi_:.0f}", ha="center", va="top", fontsize=7.5)
                    if lo_ < ylim[0]:
                        ax.text(i + (k - 0.5) * 0.38, ylim[0] + 0.03 * (ylim[1] - ylim[0]), f"↓{lo_:.1f}",
                                ha="center", fontsize=7.5)
            for i, v in enumerate(clim_vals):
                if v > ylim[1] or v < ylim[0]:
                    ax.text(i, ylim[1] * 0.9 if v > ylim[1] else ylim[0] + 0.1 * (ylim[1] - ylim[0]),
                            f"baseline {v:.0f}" if metric != "R2" else f"baseline {v:.1f}", ha="center", fontsize=7.5)
    axes[0, 0].set_ylabel(label); axes[1, 0].set_ylabel(label)
    axes[0, 0].legend(fontsize=8.5, loc="upper left")
    fig.suptitle(f"{label} by region. Bars = model chosen by validation score; whiskers = range across all 5 tuned "
                 "models; n = test months", x=0.06, ha="left", fontweight="bold")
    fig.tight_layout(); fig.savefig(FIG / fname); plt.close(fig)


region_bars("R2", "R2_selected", "R² (log10 chlorophyll)", "region_r2.png", ylim=(-0.3, 1))
region_bars("MAPE_pct", "MAPE_selected", "MAPE (%)", "region_mape.png", ylim=(0, 100))

# ---------- histograms of absolute percentage error per region (selected model)
p = preds[preds.version == "tuned"].merge(sel, on=["horizon", "approach", "model"])
p["APE"] = (p.predicted - p.observed).abs() / p.observed * 100
p["region"] = p.site.map({"barents": "Barents Sea", "northsea": "North Sea", "ecs": "East China Sea",
                          "hawaii": "Hawaii (offshore)", "florida": "Florida Keys"})
bins = np.arange(0, 155, 10)
for h in H:
    fig, axes = plt.subplots(1, 5, figsize=(18, 3.8), sharex=True)
    for ax, reg in zip(axes, REGIONS):
        for ap in (A, B):
            v = p[(p.horizon == h) & (p.approach == ap) & (p.region == reg)].APE.clip(upper=149.9)
            ax.hist(v, bins=bins, color=COL[ap], alpha=0.55, label=f"{'A' if ap == A else 'B'} (MAPE {v.mean():.0f}%)")
            ax.axvline(v.median(), color=COL[ap], lw=1.5, ls="--")
        ax.set_title(reg, fontweight="bold", fontsize=10.5); ax.legend(fontsize=8); ax.set_xlabel("Absolute % error")
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Test months")
    fig.suptitle(f"{HL[h]} ahead: distribution of absolute percentage error per region, 2020–2024 "
                 "(dashed line = median; errors above 150% shown in the last bar)", x=0.06, ha="left", fontweight="bold")
    fig.tight_layout(); fig.savefig(FIG / f"ape_histogram_h{h:02d}.png"); plt.close(fig)

print(summary.round(2).to_string(index=False))
