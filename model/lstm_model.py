"""
LSTM forecasts of monthly satellite chlorophyll-a, Approach A and Approach B, horizons 0-12 months.

Input: a sequence of the last L months (L is tuned) ending at the forecast month t = target - h.
  Approach A, each month: log10 chl, a "chl missing" flag, season (sin, cos)
  Approach B, each month: the same + nitrate, phosphate, silicate, iron, oxygen, temperature,
              salinity, mixed-layer depth, currents (u, v), top-of-atmosphere sunlight
  For h = 0 ("today") the chlorophyll of month t is hidden (flag = 1), as in the tree models.
  Missing satellite months (polar night) are filled with 0 and flagged, so gaps do not break sequences.
  Added after the LSTM: latitude, longitude and the season of the target month.
Target: log10 chl of the target month (standardised).

Split, as for the tree models: targets <= 2019 for training, 2020-2024 test.
Tuning: Bayesian optimisation (Optuna TPE) with five rolling yearly validation folds (2015-2019,
each training on all earlier years, early stopping on the fold year). Objective: mean validation RMSE (log10).
Final model: refit on all targets <= 2019 for the median best epoch count; average of 5 random seeds.
Scored on the same test months as the tuned tree models, plus on every test month it can predict.

Run:  python lstm_model.py [--trials 25] [--jobs 12]
Output: results/lstm/
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import optuna
import torch
from torch import nn
from joblib import Parallel, delayed
from sklearn.metrics import r2_score

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "features_monthly.csv"
OUT = ROOT / "results" / "lstm"
TREES = ROOT / "results" / "tuned"
TARGET = "chl_sat"
HORIZONS = [0, 1, 3, 6, 9, 12]
TRAIN_END = pd.Period("2019-12", "M")
VAL_YEARS = [2015, 2016, 2017, 2018, 2019]
ENV = ["no3", "po4", "si", "fe", "o2", "thetao", "so", "mlotst", "uo", "vo", "sunlight_toa"]
APPROACHES = {"A: past chlorophyll": [], "B: + environment": ENV}
MAX_EPOCHS, PATIENCE, BATCH = 300, 30, 64
FINAL_SEEDS = [0, 1, 2, 3, 4]
SITE_LABEL = {"barents": "Barents Sea", "northsea": "North Sea", "ecs": "East China Sea",
              "hawaii": "Hawaii (offshore)", "florida": "Florida Keys"}


# ---------------------------------------------------------------- data
def load():
    df = pd.read_csv(DATA)
    df["period"] = pd.PeriodIndex(df["month"], freq="M")
    df["logchl"] = np.log10(df[TARGET])
    return df.sort_values(["site", "period"]).reset_index(drop=True)


def make_samples(df, h, env, L, fit_end):
    """Sequences for every (site, target month) with an observed target and a full window.
    Scaling statistics use months <= fit_end only (no peeking at validation/test years)."""
    fit = df[df.period <= fit_end]
    mu_c, sd_c = fit.logchl.mean(), fit.logchl.std()
    mu_e, sd_e = fit[env].mean(), fit[env].std().replace(0, 1)
    X, S, y, meta = [], [], [], []
    for site, g in df.groupby("site"):
        g = g.reset_index(drop=True)
        chl = ((g.logchl - mu_c) / sd_c).to_numpy()
        miss = np.isnan(chl).astype(float)
        chl = np.nan_to_num(chl)
        mo = g.period.dt.month.to_numpy()
        steps = [chl, miss, np.sin(2 * np.pi * mo / 12), np.cos(2 * np.pi * mo / 12)]
        steps += [((g[v] - mu_e[v]) / sd_e[v]).to_numpy() for v in env]
        seq = np.stack(steps, axis=1).astype(np.float32)
        lat, lon = g.lat.iloc[0] / 90, g.lon.iloc[0] / 180
        for i in range(len(g)):
            t = i - h
            if t - L + 1 < 0 or np.isnan(g.logchl.iloc[i]):
                continue
            w = seq[t - L + 1: t + 1].copy()
            if h == 0:                      # this month's chlorophyll is what we predict: hide it
                w[-1, 0], w[-1, 1] = 0.0, 1.0
            tm = mo[i]
            X.append(w)
            S.append([lat, lon, np.sin(2 * np.pi * tm / 12), np.cos(2 * np.pi * tm / 12)])
            y.append((g.logchl.iloc[i] - mu_c) / sd_c)
            meta.append((site, g.period.iloc[i]))
    meta = pd.DataFrame(meta, columns=["site", "target_month"])
    return (np.array(X, np.float32), np.array(S, np.float32), np.array(y, np.float32), meta, (mu_c, sd_c))


# ---------------------------------------------------------------- model
class ChlLSTM(nn.Module):
    def __init__(self, n_in, hidden, layers, dropout):
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden + 4, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x, s):
        _, (hn, _) = self.lstm(x)
        return self.head(torch.cat([hn[-1], s], dim=1)).squeeze(1)


def train(p, Xtr, Str, ytr, seed, epochs=None, Xva=None, Sva=None, yva=None):
    """Train with Adam on MSE. With validation data: early stopping, returns (best val RMSE, best epoch).
    Without: trains a fixed number of epochs and returns the model."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = ChlLSTM(Xtr.shape[2], p["hidden"], p["layers"], p["dropout"])
    opt = torch.optim.Adam(m.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
    Xt, St, yt = map(torch.from_numpy, (Xtr, Str, ytr))
    if Xva is not None:
        Xv, Sv = torch.from_numpy(Xva), torch.from_numpy(Sva)
    best, best_ep, wait = np.inf, 0, 0
    for ep in range(1, (epochs or MAX_EPOCHS) + 1):
        m.train()
        idx = rng.permutation(len(yt))
        for b in range(0, len(idx), BATCH):
            j = idx[b:b + BATCH]
            opt.zero_grad()
            loss = nn.functional.mse_loss(m(Xt[j], St[j]), yt[j])
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        if Xva is None:
            continue
        m.eval()
        with torch.no_grad():
            rmse = float(torch.sqrt(torch.mean((m(Xv, Sv) - torch.from_numpy(yva)) ** 2)))
        if rmse < best - 1e-4:
            best, best_ep, wait = rmse, ep, 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    return m if Xva is None else (best, best_ep)


def predict(m, X, S):
    m.eval()
    with torch.no_grad():
        return m(torch.from_numpy(X), torch.from_numpy(S)).numpy()


# ---------------------------------------------------------------- one approach x horizon
def run(approach, h, n_trials):
    torch.set_num_threads(1)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    df = load()
    env = APPROACHES[approach]
    t0 = time.time()
    cache = {}

    def fold_data(L, vy):
        key = (L, vy)
        if key not in cache:
            X, S, y, meta, sc = make_samples(df, h, env, L, pd.Period(f"{vy - 1}-12", "M"))
            yr = meta.target_month.dt.year.to_numpy()
            tr, va = yr < vy, yr == vy
            cache[key] = (X[tr], S[tr], y[tr], X[va], S[va], y[va], sc[1])
        return cache[key]

    def objective(trial):
        p = {"L": trial.suggest_categorical("L", [6, 12, 18, 24]),
             "hidden": trial.suggest_categorical("hidden", [16, 32, 64]),
             "layers": trial.suggest_int("layers", 1, 2),
             "dropout": trial.suggest_float("dropout", 0.0, 0.5),
             "lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True),
             "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)}
        errs, eps = [], []
        for vy in VAL_YEARS:
            Xtr, Str, ytr, Xva, Sva, yva, sd = fold_data(p["L"], vy)
            if len(yva) == 0:
                continue
            rmse, ep = train(p, Xtr, Str, ytr, seed=0, Xva=Xva, Sva=Sva, yva=yva)
            errs.append(rmse * sd)          # back to log10 units
            eps.append(ep)
        trial.set_user_attr("epochs", int(np.median(eps)))
        return float(np.mean(errs))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials)
    p = dict(study.best_params)
    epochs = max(10, study.best_trial.user_attrs["epochs"])

    # final: refit on all targets <= 2019, average 5 seeds, predict 2020-2024
    X, S, y, meta, (mu, sd) = make_samples(df, h, env, p["L"], TRAIN_END)
    tr = (meta.target_month <= TRAIN_END).to_numpy()
    preds = np.mean([predict(train(p, X[tr], S[tr], y[tr], seed=s, epochs=epochs), X[~tr], S[~tr])
                     for s in FINAL_SEEDS], axis=0)
    m = meta[~tr].copy()
    m["observed"] = 10 ** (y[~tr] * sd + mu)
    m["predicted"] = 10 ** (preds * sd + mu)
    m.insert(0, "horizon", h)
    m.insert(1, "approach", approach)
    m.insert(2, "model", "LSTM")
    m["target_month"] = m.target_month.astype(str)
    info = {"horizon": h, "approach": approach, **p, "epochs": epochs,
            "val_rmse_log10": study.best_value, "n_train": int(tr.sum()), "minutes": (time.time() - t0) / 60}
    print(f"done {approach} h={h}: val RMSE {study.best_value:.4f}, {info['minutes']:.1f} min", flush=True)
    return info, m


# ---------------------------------------------------------------- scoring
def score(g):
    ly, lp = np.log10(g.observed), np.log10(g.predicted)
    return pd.Series({"R2": r2_score(ly, lp) if len(g) > 1 else np.nan,
                      "RMSE_log10": np.sqrt(np.mean((ly - lp) ** 2)),
                      "MAPE_pct": np.mean(np.abs(g.predicted - g.observed) / g.observed) * 100,
                      "n_test": len(g)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=25)
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--horizons", type=int, nargs="*", default=HORIZONS)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    jobs = [(a, h) for h in args.horizons for a in APPROACHES]
    res = Parallel(n_jobs=args.jobs, verbose=0)(delayed(run)(a, h, args.trials) for a, h in jobs)
    params = pd.DataFrame([r[0] for r in res])
    pred = pd.concat([r[1] for r in res], ignore_index=True)
    params.to_csv(OUT / "best_params.csv", index=False, float_format="%.5g")
    pred.to_csv(OUT / "predictions.csv", index=False, float_format="%.5f")

    # same test months as the tuned tree models (selected model per approach x horizon)
    trees = pd.read_csv(TREES / "predictions.csv")
    sel = pd.read_csv(TREES / "selected_models.csv")
    trees = trees[trees.version == "tuned"].merge(sel, on=["horizon", "approach", "model"])
    base = pd.read_csv(TREES / "predictions.csv")
    clim = base[(base.version == "baseline") & (base.model == "Climatology")]
    keys = ["horizon", "approach", "site", "target_month"]
    common = trees[keys].merge(pred[keys], on=keys)
    lstm_c = pred.merge(common, on=keys)
    trees_c = trees.merge(common, on=keys).assign(model="Best tree model")
    clim_c = clim.drop(columns="approach").merge(common, on=["horizon", "site", "target_month"])
    both = pd.concat([lstm_c.assign(model="LSTM"), trees_c, clim_c.assign(model="Climatology")])

    overall = both.groupby(["horizon", "approach", "model"]).apply(score, include_groups=False).reset_index()
    region = both.groupby(["horizon", "approach", "model", "site"]).apply(score, include_groups=False).reset_index()
    region["region"] = region.site.map(SITE_LABEL)
    allrows = pred.groupby(["horizon", "approach"]).apply(score, include_groups=False).reset_index()
    overall.to_csv(OUT / "metrics_overall_vs_trees.csv", index=False, float_format="%.4f")
    region.to_csv(OUT / "metrics_by_region_vs_trees.csv", index=False, float_format="%.4f")
    allrows.to_csv(OUT / "metrics_lstm_all_test_months.csv", index=False, float_format="%.4f")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    print(f"\nTotal {(time.time() - t0) / 60:.1f} min\n")
    print(params[["horizon", "approach", "L", "hidden", "layers", "dropout", "lr", "weight_decay", "epochs",
                  "val_rmse_log10"]].round(4).to_string(index=False))
    for col in ("R2", "MAPE_pct"):
        print(f"\n{col}, same test months as the trees")
        print(overall.pivot_table(index="horizon", columns=["approach", "model"], values=col).round(3))
    print("\nwithin-region R2 / MAPE, LSTM vs best tree (mean over horizons)")
    print(region[region.model != "Climatology"].groupby(["region", "approach", "model"])[["R2", "MAPE_pct"]]
          .mean().unstack("model").round(3))
    print("\nLSTM on every test month it can predict")
    print(allrows.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
