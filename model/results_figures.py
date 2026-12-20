"""Three result figures (tuned tree models + LSTM, 2020-2024 test set, same test months for every model).

A  timeseries_<approach>_h<h>.png  observed vs predicted chlorophyll over the test years, one panel per station
                                   stacked vertically, lines coloured by model
B  best_model_r2_h<h>.png          R2 of the best model at each station, bars coloured by approach (A vs B)
C  r2_by_horizon.png               R2 vs forecast horizon, bars coloured by model; top = past chlorophyll,
                                   bottom = past chlorophyll + environment
Output: results/final_figures/ (300 dpi PNG + PDF)
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from sklearn.metrics import r2_score

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "final_figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#555", "xtick.color": "#444",
                     "ytick.color": "#444", "savefig.dpi": 300, "savefig.bbox": "tight"})
INK, MUTED = "#1f2328", "#5a6270"
A, B = "A: past chlorophyll", "B: + environment"
AP_LABEL = {A: "Past chlorophyll", B: "Past chlorophyll + environment"}
AP_COL = {A: "#7f8c99", B: "#1b7f5a"}
MODELS = ["Random Forest", "Extra Trees", "XGBoost", "LightGBM", "CatBoost", "LSTM"]
# Okabe-Ito colour-blind-safe colours; the LSTM also gets a dashed line / hatching as a second cue
MCOL = dict(zip(MODELS, ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9"]))
SITES = [("northsea", "North Sea"), ("barents", "Barents Sea"), ("ecs", "East China Sea"),
         ("hawaii", "Hawaii (offshore)"), ("florida", "Florida Keys")]
HL = {0: "Today", 1: "1 month", 3: "3 months", 6: "6 months", 9: "9 months", 12: "12 months"}


def save(fig, name):
    fig.savefig(OUT / f"{name}.png"); fig.savefig(OUT / f"{name}.pdf"); plt.close(fig)
    print("saved", name)


# ---------------------------------------------------------------- data: every model on the same test months
trees = pd.read_csv(ROOT / "results" / "tuned" / "predictions.csv")
trees = trees[trees.version == "tuned"].drop(columns="version")
lstm = pd.read_csv(ROOT / "results" / "lstm" / "predictions.csv")
sel = pd.read_csv(ROOT / "results" / "tuned" / "selected_models.csv")
keys = ["horizon", "approach", "site", "target_month"]
common = trees[keys].drop_duplicates()
pred = pd.concat([trees, lstm.merge(common, on=keys)], ignore_index=True)
pred["date"] = pd.PeriodIndex(pred.target_month, freq="M").to_timestamp() + pd.Timedelta(days=14)
H = sorted(pred.horizon.unique())


def r2(g):
    return r2_score(np.log10(g.observed), np.log10(g.predicted))


site_r2 = pred.groupby(["horizon", "approach", "model", "site"]).apply(r2, include_groups=False).rename("R2").reset_index()
site_r2.to_csv(OUT / "r2_by_site_all_models.csv", index=False, float_format="%.4f")


# ---------------------------------------------------------------- A: time series per station
def timeseries(h, ap):
    d = pred[(pred.horizon == h) & (pred.approach == ap)]
    fig, axes = plt.subplots(len(SITES), 1, figsize=(13, 15), sharex=True)
    for ax, (site, name) in zip(axes, SITES):
        s = d[d.site == site]
        full = pd.date_range("2020-01-15", "2024-12-15", freq="MS") + pd.Timedelta(days=14)

        def gapped(g, col):     # one value per month, NaN where there is no data, so lines break at gaps
            return g.set_index("date")[col].reindex(full)

        obs = s[s.model == "Extra Trees"]
        for m in MODELS:
            ax.plot(full, gapped(s[s.model == m], "predicted"), color=MCOL[m], lw=1.5,
                    ls="--" if m == "LSTM" else "-", alpha=0.9, label=m, zorder=2)
        ax.plot(full, gapped(obs, "observed"), color="black", lw=2.4, marker="o", ms=3.5,
                label="Satellite (observed)", zorder=3)
        ax.set_yscale("log")
        vals = pd.concat([s.observed, s.predicted])
        lo, hi = vals.min(), vals.max()
        nice = [0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1, 1.5, 2, 3, 5]
        ticks = [t for t in nice if lo * 0.97 <= t <= hi * 1.03]
        if len(ticks) > 5:                       # keep 3-5 readable labels
            ticks = ticks[::2]
        ax.set_ylim(lo * 0.9, hi * 1.1)
        ax.yaxis.set_major_locator(mticker.FixedLocator(ticks))
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_locator(mticker.NullLocator())
        ax.set_title(name, loc="left", fontweight="bold", fontsize=13, color=INK)
        ax.set_ylabel("Chl-a (mg/m³)")
        ax.grid(axis="y", which="both", alpha=0.25)
        ax.text(0.995, 1.02, f"n = {len(obs)} test months", transform=ax.transAxes, ha="right", va="bottom",
                fontsize=9, color=MUTED)
    axes[-1].xaxis.set_major_locator(matplotlib.dates.YearLocator())
    axes[-1].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
    axes[-1].set_xlabel("Test period")
    axes[0].legend(ncol=7, fontsize=9.5, loc="lower left", bbox_to_anchor=(0, 1.13), frameon=False,
                   handlelength=2.2, columnspacing=1.2)
    fig.suptitle(f"Observed vs predicted chlorophyll-a, {HL[h].lower()} ahead, {AP_LABEL[ap].lower()} (2020–2024 test data)",
                 x=0.125, y=0.95, ha="left", fontsize=15, fontweight="bold", color=INK)
    fig.text(0.125, 0.045, "Log scale. Breaks in the lines = months without a satellite value or without the "
             "inputs a forecast needs (e.g. Barents Sea polar night).\nEach model was trained on 2003–2019 and never "
             "saw these years.", fontsize=9, color=MUTED)
    save(fig, f"timeseries_{ap[0]}_h{h:02d}")


# ---------------------------------------------------------------- B: best model R2 per station, A vs B
def best_model_bars(h):
    fig, ax = plt.subplots(figsize=(11, 5.6))
    x = np.arange(len(SITES))
    for k, ap in enumerate([A, B]):
        best = sel[(sel.horizon == h) & (sel.approach == ap)].model.iloc[0]
        r = site_r2[(site_r2.horizon == h) & (site_r2.approach == ap) & (site_r2.model == best)] \
            .set_index("site").reindex([s for s, _ in SITES]).R2
        xs = x + (k - 0.5) * 0.38
        ax.bar(xs, r, 0.36, color=AP_COL[ap], label=f"{AP_LABEL[ap]}  (best model: {best})")
        for xi, v in zip(xs, r):
            ax.text(xi, v + (0.015 if v >= 0 else -0.015), f"{v:.2f}", ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=10, color=INK)
    ax.axhline(0, color="#888", lw=0.9)
    ax.set_xticks(x); ax.set_xticklabels([n for _, n in SITES], fontsize=11)
    ax.set_ylabel("R² (log chlorophyll, within station)")
    lo = min(-0.1, site_r2[(site_r2.horizon == h)].R2.min() - 0.1) if False else -0.15
    ax.set_ylim(lo, 1); ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=10, loc="upper right", frameon=False)
    ax.set_title(f"Best model: R² at each station, {HL[h].lower()} ahead (2020–2024 test data)", loc="left",
                 fontweight="bold", fontsize=14, color=INK, pad=12)
    fig.text(0.125, -0.02, "Best model = tree model with the lowest error on the 2015–2019 validation years "
             "(chosen before testing). R² = 1 is perfect; 0 = no better than the station's average.",
             fontsize=9, color=MUTED)
    save(fig, f"best_model_r2_h{h:02d}")


# ---------------------------------------------------------------- C: R2 vs horizon, coloured by model, A on top, B below
def r2_by_horizon():
    mean_r2 = site_r2.groupby(["horizon", "approach", "model"]).R2.mean().reset_index()
    mean_r2.to_csv(OUT / "r2_by_horizon_mean_of_stations.csv", index=False, float_format="%.4f")
    fig, axes = plt.subplots(2, 1, figsize=(13, 9.5), sharex=True, sharey=True)
    x = np.arange(len(H))
    bw = 0.8 / len(MODELS)
    for ax, ap in zip(axes, [A, B]):
        for i, m in enumerate(MODELS):
            v = mean_r2[(mean_r2.approach == ap) & (mean_r2.model == m)].set_index("horizon").reindex(H).R2
            ax.bar(x - 0.4 + bw * (i + 0.5), v, bw * 0.9, color=MCOL[m], label=m,
                   hatch="///" if m == "LSTM" else None, edgecolor="white" if m == "LSTM" else None, lw=0)
        ax.set_title(AP_LABEL[ap], loc="left", fontweight="bold", fontsize=13.5, color=AP_COL[ap])
        ax.set_ylabel("R² (mean of the 5 stations)")
        ax.grid(axis="y", alpha=0.3); ax.axhline(0, color="#888", lw=0.9)
        ax.set_ylim(0, 0.6)
    axes[1].set_xticks(x); axes[1].set_xticklabels([HL[h] for h in H], fontsize=11)
    axes[1].set_xlabel("Forecast horizon (how far ahead)")
    axes[0].legend(ncol=6, fontsize=10, loc="lower left", bbox_to_anchor=(0, 1.1), frameon=False)
    fig.suptitle("R² of every model at each forecast horizon (2020–2024 test data)", x=0.125, y=0.995, ha="left",
                 fontsize=15, fontweight="bold", color=INK)
    fig.text(0.125, 0.01, "R² is calculated inside each station and then averaged, so it measures how well the "
             "month-to-month changes are predicted.\nPooling all stations gives R² ≈ 0.90–0.94 for every model, "
             "because the stations differ so much from each other.", fontsize=9, color=MUTED)
    save(fig, "r2_by_horizon")


# ---------------------------------------------------------------- D: same layout as C, but MAPE (lower = better)
def mape_by_horizon():
    mape = pred.groupby(["horizon", "approach", "model"]).apply(
        lambda g: float(np.mean(np.abs(g.predicted - g.observed) / g.observed) * 100),
        include_groups=False).rename("MAPE").reset_index()
    mape.to_csv(OUT / "mape_by_horizon_all_stations.csv", index=False, float_format="%.2f")
    fig, axes = plt.subplots(2, 1, figsize=(13, 9.5), sharex=True, sharey=True)
    x = np.arange(len(H))
    bw = 0.8 / len(MODELS)
    for ax, ap in zip(axes, [A, B]):
        for i, m in enumerate(MODELS):
            v = mape[(mape.approach == ap) & (mape.model == m)].set_index("horizon").reindex(H).MAPE
            ax.bar(x - 0.4 + bw * (i + 0.5), v, bw * 0.9, color=MCOL[m], label=m,
                   hatch="///" if m == "LSTM" else None, edgecolor="white" if m == "LSTM" else None, lw=0)
        ax.set_title(AP_LABEL[ap], loc="left", fontweight="bold", fontsize=13.5, color=AP_COL[ap])
        ax.set_ylabel("MAPE (%, all 5 stations)")
        ax.grid(axis="y", alpha=0.3); ax.axhline(0, color="#888", lw=0.9)
        ax.set_ylim(0, 35)
    axes[1].set_xticks(x); axes[1].set_xticklabels([HL[h] for h in H], fontsize=11)
    axes[1].set_xlabel("Forecast horizon (how far ahead)")
    axes[0].legend(ncol=6, fontsize=10, loc="lower left", bbox_to_anchor=(0, 1.1), frameon=False)
    fig.suptitle("MAPE of every model at each forecast horizon (2020–2024 test data)", x=0.125, y=0.995,
                 ha="left", fontsize=15, fontweight="bold", color=INK)
    fig.text(0.125, 0.01, "MAPE = mean absolute percentage error: the average size of a forecast's mistake as a "
             "percentage of the observed chlorophyll.\nLower is better. Calculated over all test months at all "
             "five stations.", fontsize=9, color=MUTED)
    save(fig, "mape_by_horizon")


if __name__ == "__main__":
    import sys
    if "--mape-only" in sys.argv:
        mape_by_horizon()
    else:
        for h in H:
            for ap in (A, B):
                timeseries(h, ap)
            best_model_bars(h)
        r2_by_horizon()
        mape_by_horizon()
