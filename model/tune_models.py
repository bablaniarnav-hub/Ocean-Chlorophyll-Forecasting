"""
Bayesian hyperparameter tuning (Optuna, TPE sampler) for every model x approach x horizon.

Target: satellite chlorophyll-a (chl_sat), log10.
Horizons: 0 (today), 1, 3, 6, 9, 12 months.
Tuning uses only 2003-2019: five rolling yearly folds (validate on 2015, 2016, 2017, 2018, 2019,
each time training on all earlier years). Objective: mean validation RMSE of log10(chl).
Best settings are refit on 2003-2019 and tested once on 2020-2024.

Run:  python tune_models.py [--trials 40] [--jobs 8]
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import optuna
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.metrics import r2_score, mean_squared_error
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor

import run_models as rm

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "tuned"
TARGET = "chl_sat"
HORIZONS = [0, 1, 3, 6, 9, 12]
VAL_YEARS = [2015, 2016, 2017, 2018, 2019]
SEED = 42
THREADS = 2
APPROACHES = {"A: past chlorophyll": rm.FEAT_A, "B: + environment": rm.FEAT_B}
MODELS = ["Random Forest", "Extra Trees", "XGBoost", "LightGBM", "CatBoost"]


def suggest(trial, name):
    """Search space for each model. Returns constructor keyword arguments."""
    if name in ("Random Forest", "Extra Trees"):
        p = {"n_estimators": trial.suggest_int("n_estimators", 200, 1000, step=50),
             "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
             "max_features": trial.suggest_float("max_features", 0.3, 1.0)}
        p["max_depth"] = trial.suggest_int("max_depth", 3, 20) if trial.suggest_categorical("limit_depth", [True, False]) else None
        return p
    if name == "XGBoost":
        return {"n_estimators": trial.suggest_int("n_estimators", 100, 1000, step=50),
                "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.2, log=True),
                "max_depth": trial.suggest_int("max_depth", 2, 8),
                "min_child_weight": trial.suggest_float("min_child_weight", 1, 20, log=True),
                "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.01, 10, log=True)}
    if name == "LightGBM":
        return {"n_estimators": trial.suggest_int("n_estimators", 100, 1000, step=50),
                "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.2, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 4, 64),
                "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
                "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.01, 10, log=True)}
    if name == "CatBoost":
        return {"iterations": trial.suggest_int("iterations", 200, 1000, step=50),
                "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.2, log=True),
                "depth": trial.suggest_int("depth", 3, 8),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1, 10, log=True),
                "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 1.0)}
    raise ValueError(name)


def build(name, params):
    if name == "Random Forest":
        return RandomForestRegressor(**params, n_jobs=THREADS, random_state=SEED)
    if name == "Extra Trees":
        return ExtraTreesRegressor(**params, n_jobs=THREADS, random_state=SEED)
    if name == "XGBoost":
        return XGBRegressor(**params, n_jobs=THREADS, random_state=SEED)
    if name == "LightGBM":
        return LGBMRegressor(**params, subsample_freq=1, n_jobs=THREADS, random_state=SEED, verbose=-1)
    if name == "CatBoost":
        return CatBoostRegressor(**params, thread_count=THREADS, random_seed=SEED, verbose=0)


def untuned(name):
    m = rm.make_models()[name]
    for k, v in (("n_jobs", THREADS), ("thread_count", THREADS)):
        if k in m.get_params():
            m.set_params(**{k: v})
    return m


def run_job(h, approach, name, train, test, n_trials):
    warnings.filterwarnings("ignore")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    feats = APPROACHES[approach]
    t0 = time.time()

    def objective(trial):
        params = suggest(trial, name)
        errs = []
        for vy in VAL_YEARS:
            tr = train[train.target_month.dt.year < vy]
            va = train[train.target_month.dt.year == vy]
            if len(va) == 0 or len(tr) < 50:
                continue
            m = build(name, params).fit(tr[feats], tr.y)
            errs.append(np.sqrt(mean_squared_error(va.y, m.predict(va[feats]))))
        return float(np.mean(errs))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=n_trials)
    best = {k: v for k, v in study.best_params.items() if k != "limit_depth"}
    if name in ("Random Forest", "Extra Trees") and not study.best_params.get("limit_depth", True):
        best["max_depth"] = None

    preds = []
    for version, model in (("tuned", build(name, best)), ("untuned", untuned(name))):
        model.fit(train[feats], train.y)
        preds.append(pd.DataFrame({"horizon": h, "approach": approach, "model": name, "version": version,
                                   "site": test.site.values, "target_month": test.target_month.astype(str).values,
                                   "observed": 10 ** test.y.values, "predicted": 10 ** model.predict(test[feats])}))
    info = {"horizon": h, "approach": approach, "model": name, "val_RMSE_log10": study.best_value,
            "n_trials": n_trials, "seconds": round(time.time() - t0), "best_params": json.dumps(best)}
    print(f"done h={h:2d} {approach:20s} {name:14s} val RMSE {study.best_value:.4f}  ({info['seconds']}s)", flush=True)
    return info, pd.concat(preds)


def scores(g):
    ly, lp = np.log10(g.observed), np.log10(g.predicted)
    return pd.Series({"R2": r2_score(ly, lp) if len(g) > 1 else np.nan,
                      "RMSE_log10": np.sqrt(mean_squared_error(ly, lp)),
                      "MAPE_pct": np.mean(np.abs(g.predicted - g.observed) / g.observed) * 100,
                      "n_test": len(g)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(rm.DATA)
    df["period"] = pd.PeriodIndex(df["month"], freq="M")
    jobs, baselines, counts = [], [], []
    for h in HORIZONS:
        tab = rm.build_table(df, TARGET, h).dropna(subset=["y"] + rm.FEAT_B)
        train, test = tab[tab.target_month <= rm.TRAIN_END], tab[tab.target_month > rm.TRAIN_END]
        counts.append({"horizon": h, "train_rows": len(train), "test_rows": len(test),
                       **{f"test_{s}": int((test.site == s).sum()) for s in rm.SITE_LABEL}})
        # monthly climatology from all observed months 2003-2019 (not only rows that survived the lag filter)
        clim = np.log10(df[df.period <= rm.TRAIN_END].groupby(["site", "month_of_year"])[TARGET].mean())
        test = test[[(s, m.month) in clim.index and np.isfinite(clim[(s, m.month)])
                     for s, m in zip(test.site, test.target_month)]]
        for bname, p in (("Persistence", test.chl_lag0.values),
                         ("Climatology", np.array([clim[(s, m.month)] for s, m in zip(test.site, test.target_month)]))):
            baselines.append(pd.DataFrame({"horizon": h, "approach": "Baseline", "model": bname, "version": "baseline",
                                           "site": test.site.values, "target_month": test.target_month.astype(str).values,
                                           "observed": 10 ** test.y.values, "predicted": 10 ** p}))
        for approach in APPROACHES:
            for name in MODELS:
                jobs.append((h, approach, name, train, test))
    pd.DataFrame(counts).to_csv(OUT / "row_counts.csv", index=False)
    print(pd.DataFrame(counts).to_string(index=False), flush=True)

    # slowest jobs first so the pool stays busy
    order = {"Random Forest": 0, "Extra Trees": 1, "CatBoost": 2, "XGBoost": 3, "LightGBM": 4}
    jobs.sort(key=lambda j: order[j[2]])
    t0 = time.time()
    out = Parallel(n_jobs=args.jobs)(delayed(run_job)(*j, args.trials) for j in jobs)
    print(f"tuning finished in {(time.time() - t0) / 60:.1f} min", flush=True)

    info = pd.DataFrame([o[0] for o in out]).sort_values(["approach", "model", "horizon"])
    info.to_csv(OUT / "best_params.csv", index=False)
    preds = pd.concat([o[1] for o in out] + baselines, ignore_index=True)
    preds.to_csv(OUT / "predictions.csv", index=False, float_format="%.5f")

    keys = ["horizon", "approach", "model", "version"]
    overall = preds.groupby(keys).apply(scores, include_groups=False).reset_index()
    overall.to_csv(OUT / "metrics_overall.csv", index=False, float_format="%.4f")
    region = preds.groupby(keys + ["site"]).apply(scores, include_groups=False).reset_index()
    region["region"] = region.site.map(rm.SITE_LABEL)
    region.to_csv(OUT / "metrics_by_region.csv", index=False, float_format="%.4f")

    # model chosen per approach and horizon by validation score only (no test-set peeking)
    sel = info.loc[info.groupby(["horizon", "approach"]).val_RMSE_log10.idxmin(), ["horizon", "approach", "model"]]
    sel.to_csv(OUT / "selected_models.csv", index=False)
    print(overall[overall.version != "untuned"].to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
