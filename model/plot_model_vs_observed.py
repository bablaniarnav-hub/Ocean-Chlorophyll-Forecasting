"""Copernicus model chlorophyll (GLOBAL_MULTIYEAR_BGC_001_029) vs satellite chlorophyll
(OCEANCOLOUR_GLO_BGC_L4_MY_009_104) at the five sites, monthly 2003-2024."""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
df = pd.read_csv(ROOT / "data" / "features_monthly.csv")
df["date"] = pd.to_datetime(df["month"])
out = ROOT / "results"
out.mkdir(exist_ok=True)
sites = list(dict.fromkeys(df.site_name))

fig = plt.figure(figsize=(16, 3.0 * len(sites)))
gs = fig.add_gridspec(len(sites), 4)
stats = []
for i, name in enumerate(sites):
    g = df[df.site_name == name]
    ax = fig.add_subplot(gs[i, :3])
    ax.plot(g.date, g.chl_sat, color="#1f77b4", lw=1.2, label="Satellite (observed)")
    ax.plot(g.date, g.chl_model, color="#ff7f0e", lw=1.2, label="Copernicus model")
    ax.set_yscale("log"); ax.set_ylabel("chl-a (mg/m³)"); ax.set_title(name, loc="left"); ax.grid(alpha=0.3)
    if i == 0:
        ax.legend(loc="upper right")

    ok = g.dropna(subset=["chl_sat", "chl_model"])
    lo, lm = np.log10(ok.chl_sat), np.log10(ok.chl_model)
    r = np.corrcoef(lo, lm)[0, 1]
    bias = float(np.mean(lm - lo))
    rmse = float(np.sqrt(np.mean((lm - lo) ** 2)))
    mape = float(np.mean(np.abs(ok.chl_model - ok.chl_sat) / ok.chl_sat) * 100)
    stats.append({"site": name, "n_months": len(ok), "r_log10": r, "bias_log10": bias,
                  "model_over_satellite_ratio": 10 ** bias, "RMSE_log10": rmse, "MAPE_pct": mape})

    ax2 = fig.add_subplot(gs[i, 3])
    ax2.scatter(ok.chl_sat, ok.chl_model, s=8, alpha=0.6, color="#555")
    lims = [min(ok.chl_sat.min(), ok.chl_model.min()) * 0.8, max(ok.chl_sat.max(), ok.chl_model.max()) * 1.2]
    ax2.plot(lims, lims, color="black", lw=0.8, ls="--")
    ax2.set_xscale("log"); ax2.set_yscale("log"); ax2.set_xlim(lims); ax2.set_ylim(lims)
    ax2.set_xlabel("Satellite"); ax2.set_ylabel("Model")
    ax2.text(0.03, 0.97, f"r = {r:.2f}\nmodel/sat = {10 ** bias:.2f}×\nMAPE = {mape:.0f}%",
             transform=ax2.transAxes, va="top", fontsize=8)

fig.suptitle("Chlorophyll-a: Copernicus model vs satellite observations, monthly 2003–2024 (log scale)")
fig.tight_layout()
fig.savefig(out / "model_vs_observed.png", dpi=150)
pd.DataFrame(stats).to_csv(out / "model_vs_observed_stats.csv", index=False, float_format="%.3f")
print(pd.DataFrame(stats).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
