"""
Does adding lagged environmental data help?
Compares, on identical rows and the same time split (train <= 2019, test 2020-2024):
  A        past chlorophyll only
  B        A + environment at the forecast month t (current setup)
  B+L12    B + every environmental variable at t-1 and t-2
  B+L12y   B + every environmental variable at t-1, t-2 and t-12
Untuned model settings from run_models.py (quick check, not a full re-tune).
Output: results/env_lag_test/metrics_overall.csv, metrics_by_region.csv, summary.csv
"""
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

import run_models as rm

TARGET = "chl_sat"
HORIZONS = [0, 1, 3, 6, 9, 12]
OUT = rm.ROOT / "results" / "env_lag_test"


def add_env_lags(tab, df, h, lags):
    look = df.set_index(["site", "period"])[rm.ENV]
    t = tab.target_month - h
    for k in lags:
        idx = pd.MultiIndex.from_arrays([tab.site, t - k])
        vals = look.reindex(idx).to_numpy()
        for j, v in enumerate(rm.ENV):
            tab[f"{v}_lag{k}"] = vals[:, j]
    return tab


def scores(y_log, p_log):
    y, p = 10 ** y_log, 10 ** p_log
    return {"R2": r2_score(y_log, p_log), "MAPE_pct": float(np.mean(np.abs(p - y) / y) * 100), "n": len(y)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(rm.DATA)
    df["period"] = pd.PeriodIndex(df["month"], freq="M")
    lag12 = [f"{v}_lag{k}" for k in (1, 2) for v in rm.ENV]
    lag12y = lag12 + [f"{v}_lag12" for v in rm.ENV]
    sets = {"A": rm.FEAT_A, "B": rm.FEAT_B, "B+lags 1-2": rm.FEAT_B + lag12,
            "B+lags 1,2,12": rm.FEAT_B + lag12y}

    overall, region = [], []
    for h in HORIZONS:
        tab = add_env_lags(rm.build_table(df, TARGET, h), df, h, (1, 2, 12))
        tab = tab.dropna(subset=["y"] + sets["B+lags 1,2,12"])          # identical rows for every set
        train, test = tab[tab.target_month <= rm.TRAIN_END], tab[tab.target_month > rm.TRAIN_END]
        print(f"h={h}: train {len(train)}, test {len(test)}", flush=True)
        for name, feats in sets.items():
            for mname, model in rm.make_models().items():
                model.fit(train[feats], train.y)
                p = model.predict(test[feats])
                overall.append({"horizon": h, "features": name, "model": mname, **scores(test.y.values, p)})
                for site, idx in test.groupby("site").groups.items():
                    m = test.index.get_indexer(idx)
                    region.append({"horizon": h, "features": name, "model": mname, "site": site,
                                   **scores(test.y.values[m], p[m])})

    o = pd.DataFrame(overall)
    r = pd.DataFrame(region)
    o.to_csv(OUT / "metrics_overall.csv", index=False, float_format="%.4f")
    r.to_csv(OUT / "metrics_by_region.csv", index=False, float_format="%.4f")

    # summary: mean over the 5 models; within-region R2 averaged over the 5 sites
    s = o.groupby(["horizon", "features"])[["R2", "MAPE_pct"]].mean()
    s["within_region_R2"] = r.groupby(["horizon", "features"])["R2"].mean()
    s = s.reset_index()
    s.to_csv(OUT / "summary.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 200)
    for col in ("MAPE_pct", "within_region_R2", "R2"):
        print(f"\n{col} (mean of 5 models)")
        print(s.pivot(index="horizon", columns="features", values=col)[list(sets)].round(3))
    print("\nwithin-region R2 by site, mean of 5 models")
    print(r.groupby(["site", "features"])["R2"].mean().unstack()[list(sets)].round(3))


if __name__ == "__main__":
    main()
