"""
Forecast monthly chlorophyll-a at five sites, 0, 1, 3 and 6 months ahead.

Approach 1: past chlorophyll only (plus season and location).
Approach 2: approach 1 + environmental variables.
Models: Random Forest, Extra Trees, XGBoost, LightGBM, CatBoost.
Split by time: targets 2003-2019 train, 2020-2024 test.
Metrics: R2 and RMSE on log10(chl), RMSE and MAPE on chl in mg/m3.

Run:  python run_models.py [--target chl_sat|chl_model]
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.metrics import r2_score, mean_squared_error
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "features_monthly.csv"
HORIZONS = [0, 1, 3, 6]
TRAIN_END = pd.Period("2019-12", "M")
SEED = 42
ENV = ["no3", "po4", "si", "fe", "o2", "thetao", "so", "mlotst", "uo", "vo"]
SITE_LABEL = {"barents": "Barents Sea", "northsea": "North Sea", "ecs": "East China Sea",
              "hawaii": "Hawaii (offshore)", "florida": "Florida Keys"}


def make_models():
    return {
        "Random Forest": RandomForestRegressor(n_estimators=500, min_samples_leaf=5, n_jobs=-1, random_state=SEED),
        "Extra Trees": ExtraTreesRegressor(n_estimators=500, min_samples_leaf=5, n_jobs=-1, random_state=SEED),
        "XGBoost": XGBRegressor(n_estimators=400, learning_rate=0.03, max_depth=4, subsample=0.8,
                                colsample_bytree=0.8, random_state=SEED, n_jobs=-1),
        "LightGBM": LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=10,
                                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                  random_state=SEED, verbose=-1),
        "CatBoost": CatBoostRegressor(iterations=600, learning_rate=0.03, depth=5, random_seed=SEED, verbose=0),
    }


def build_table(df, target, h):
    """One row per (site, target month). Inputs come from the forecast month t = target month - h.
    For h = 0 ("today"), chlorophyll inputs stop at last month; environmental inputs are this month's."""
    rows = []
    for site, g in df.groupby("site"):
        g = g.set_index("period").sort_index()
        y = np.log10(g[target])
        clim = g.loc[g.index <= TRAIN_END].groupby("month_of_year")["thetao"].mean()  # training years only
        t_anom = g["thetao"] - g["month_of_year"].map(clim)
        chl_end = 1 if h == 0 else 0        # months between the forecast month and the newest chlorophyll used
        env_shift = h                        # environmental data from the forecast month
        for tgt in g.index:
            t = tgt - h
            ref = t - chl_end
            need = [ref - k for k in (0, 1, 2, 12)]
            if any(p not in g.index for p in need) or t - 1 not in g.index:
                continue
            r = {"site": site, "target_month": tgt, "y": y[tgt],
                 "lat": g.at[tgt, "lat"], "lon": g.at[tgt, "lon"],
                 "m_sin": np.sin(2 * np.pi * tgt.month / 12), "m_cos": np.cos(2 * np.pi * tgt.month / 12),
                 "chl_lag0": y[ref], "chl_lag1": y[ref - 1], "chl_lag2": y[ref - 2], "chl_lag12": y[ref - 12],
                 "chl_roll3": np.mean([y[ref], y[ref - 1], y[ref - 2]])}
            for v in ENV:
                r[v] = g.at[t, v]
            r["thetao_anom"] = t_anom[t]
            r["d_thetao"] = g.at[t, "thetao"] - g.at[t - 1, "thetao"]
            r["d_no3"] = g.at[t, "no3"] - g.at[t - 1, "no3"]
            r["sunlight_target"] = g.at[tgt, "sunlight_toa"]   # known in advance from date and latitude
            rows.append(r)
    return pd.DataFrame(rows)


FEAT_A = ["lat", "lon", "m_sin", "m_cos", "chl_lag0", "chl_lag1", "chl_lag2", "chl_lag12", "chl_roll3"]
FEAT_B = FEAT_A + ENV + ["thetao_anom", "d_thetao", "d_no3", "sunlight_target"]


def metrics(y_log, p_log):
    y, p = 10 ** y_log, 10 ** p_log
    return {"R2": r2_score(y_log, p_log),
            "RMSE_log10": np.sqrt(mean_squared_error(y_log, p_log)),
            "RMSE_mg_m3": np.sqrt(mean_squared_error(y, p)),
            "MAPE_pct": float(np.mean(np.abs((y - p) / y)) * 100)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="chl_sat", choices=["chl_sat", "chl_model"])
    args = ap.parse_args()
    out = ROOT / "results" / args.target
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA)
    df["period"] = pd.PeriodIndex(df["month"], freq="M")
    global ENV, FEAT_B
    missing = [v for v in ENV if v not in df.columns]
    if missing:
        print(f"Not in the data, skipped: {missing}")
        ENV = [v for v in ENV if v in df.columns]
        FEAT_B = FEAT_A + ENV + ["thetao_anom", "d_thetao", "d_no3", "sunlight_target"]

    results, preds, importances = [], [], []
    t0 = time.time()
    for h in HORIZONS:
        tab = build_table(df, args.target, h).dropna(subset=["y"] + FEAT_B)  # same rows for both approaches
        train = tab[tab.target_month <= TRAIN_END]
        test = tab[tab.target_month > TRAIN_END]
        print(f"h={h}: train {len(train)} rows, test {len(test)} rows")

        # baselines: persistence (last known chlorophyll) and monthly climatology from training years
        clim = train.assign(m=train.target_month.dt.month).groupby(["site", "m"])["y"].mean()
        base = {"Persistence": test["chl_lag0"].to_numpy(),
                "Climatology": np.array([clim[(s, m.month)] for s, m in zip(test.site, test.target_month)])}
        for name, p in base.items():
            results.append({"horizon": h, "approach": "Baseline", "model": name, **metrics(test.y, p)})

        for approach, feats in (("1: past chlorophyll", FEAT_A), ("2: + environment", FEAT_B)):
            for name, model in make_models().items():
                model.fit(train[feats], train.y)
                p = model.predict(test[feats])
                results.append({"horizon": h, "approach": approach, "model": name, **metrics(test.y, p)})
                preds.append(pd.DataFrame({"horizon": h, "approach": approach, "model": name, "site": test.site,
                                           "target_month": test.target_month.astype(str),
                                           "observed": 10 ** test.y, "predicted": 10 ** p}))
                if approach.startswith("2") and hasattr(model, "feature_importances_"):
                    imp = np.asarray(model.feature_importances_, dtype=float)
                    importances.append(pd.DataFrame({"horizon": h, "model": name, "feature": feats,
                                                     "importance": imp / imp.sum()}))
                print(f"  {approach:22s} {name:14s} done ({time.time() - t0:.0f}s)")

    res = pd.DataFrame(results)
    res.to_csv(out / "metrics.csv", index=False, float_format="%.4f")
    pd.concat(preds).to_csv(out / "predictions.csv", index=False, float_format="%.5f")
    imp = pd.concat(importances).groupby(["horizon", "feature"])["importance"].mean().reset_index()
    imp.to_csv(out / "feature_importance.csv", index=False, float_format="%.4f")

    # summary: approach 2 minus approach 1, per model and horizon
    piv = res[res.approach != "Baseline"].pivot_table(index=["horizon", "model"], columns="approach",
                                                      values=["R2", "RMSE_log10", "MAPE_pct"])
    diff = pd.DataFrame({
        "R2_approach1": piv[("R2", "1: past chlorophyll")], "R2_approach2": piv[("R2", "2: + environment")],
        "RMSE_log10_approach1": piv[("RMSE_log10", "1: past chlorophyll")],
        "RMSE_log10_approach2": piv[("RMSE_log10", "2: + environment")],
        "MAPE_approach1": piv[("MAPE_pct", "1: past chlorophyll")],
        "MAPE_approach2": piv[("MAPE_pct", "2: + environment")]})
    diff["RMSE_change_pct"] = (diff.RMSE_log10_approach2 / diff.RMSE_log10_approach1 - 1) * 100
    diff.to_csv(out / "approach_comparison.csv", float_format="%.4f")

    # figure: error vs horizon
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, metric, label in zip(axes, ["R2", "RMSE_log10", "MAPE_pct"],
                                 ["R² (log10 chl)", "RMSE (log10 chl)", "MAPE (%)"]):
        for (approach, model), g in res[res.approach != "Baseline"].groupby(["approach", "model"]):
            ax.plot(g.horizon, g[metric], marker="o", ls="-" if approach.startswith("2") else "--",
                    color=plt.cm.tab10(list(make_models()).index(model)), alpha=0.85,
                    label=f"{model} ({'env' if approach.startswith('2') else 'chl only'})")
        b = res[res.model == "Persistence"]
        ax.plot(b.horizon, b[metric], color="black", ls=":", marker="x", label="Persistence baseline")
        ax.set_xticks(HORIZONS); ax.set_xlabel("Months ahead"); ax.set_title(label); ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7, ncol=2)
    fig.suptitle(f"Test-set skill, 2020–2024 (target: {args.target}); dashed = approach 1, solid = approach 2")
    fig.tight_layout(); fig.savefig(out / "skill_vs_horizon.png", dpi=150); plt.close(fig)

    # figure: feature importance (approach 2, averaged over models)
    fig, axes = plt.subplots(1, len(HORIZONS), figsize=(16, 5), sharey=True)
    order = imp.groupby("feature")["importance"].mean().sort_values().index
    for ax, h in zip(axes, HORIZONS):
        s = imp[imp.horizon == h].set_index("feature").reindex(order)["importance"]
        ax.barh(order, s, color=["#1f77b4" if f in FEAT_A else "#ff7f0e" for f in order])
        ax.set_title(f"{h} months ahead"); ax.grid(axis="x", alpha=0.3)
    fig.suptitle("Approach 2 feature importance (mean over models). Blue = chlorophyll/season/location, orange = environment")
    fig.tight_layout(); fig.savefig(out / "feature_importance.png", dpi=150); plt.close(fig)

    print(f"\nDone in {time.time() - t0:.0f}s. Results in {out}")
    show = res.copy()
    print(show.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
