"""Poster-quality versions of the dashboard's first three figures (Copernicus model chlorophyll-a).

Figure 1  Surface chlorophyll-a, March vs September 2024 (world maps, 3-degree grid)
Figure 2  Average seasonal cycle of chlorophyll-a at the five sites, 2003-2024
Figure 3  One site in detail: chlorophyll-a and its environmental drivers, 2003-2024 (one file per site)

Output: results/poster/*.png (300 dpi) and *.pdf
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.dates as mdates
import matplotlib.patheffects  # noqa: F401
import matplotlib.ticker  # noqa: F401
from matplotlib.patches import Polygon
from matplotlib.collections import PatchCollection
import cmocean

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "poster"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "Segoe UI", "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold",
    "axes.labelsize": 11, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#444", "axes.labelcolor": "#222", "xtick.color": "#444", "ytick.color": "#444",
    "figure.dpi": 100, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.facecolor": "white",
})

# Okabe-Ito colour-blind-safe palette, same site colours in every figure
SITES = {
    "barents":  ("Barents Sea",       72.0,   35.0, "#0072B2"),
    "northsea": ("North Sea",         55.0,    3.0, "#009E73"),
    "ecs":      ("East China Sea",    30.0,  124.0, "#D55E00"),
    "hawaii":   ("Hawaii (offshore)", 20.5, -158.5, "#CC79A7"),
    "florida":  ("Florida Keys",      24.4,  -81.6, "#E69F00"),
}
SRC_BGC = "Data: Copernicus Marine Service, GLOBAL_MULTIYEAR_BGC_001_029 (model reanalysis), surface level, monthly means."
SRC_ALL = ("Data: Copernicus Marine Service, GLOBAL_MULTIYEAR_BGC_001_029 and GLOBAL_MULTIYEAR_PHY_001_030 "
           "(model reanalyses), surface level, monthly means.")
MONTHS = ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]


def save(fig, name):
    fig.savefig(OUT / f"{name}.png")
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print("saved", name)


def land_patches():
    g = json.loads((ROOT / "data" / "basemap" / "ne_50m_land.geojson").read_text(encoding="utf-8"))
    polys = []
    for f in g["features"]:
        geom = f["geometry"]
        for poly in (geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]):
            polys.append(Polygon(np.array(poly[0]), closed=True))
    return polys


def log_ticks(ax, axis="y"):
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")
    loc = matplotlib.ticker.LogLocator(base=10, subs=(1, 2, 5))
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_locator(loc)
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)
    (ax.yaxis if axis == "y" else ax.xaxis).set_minor_formatter(matplotlib.ticker.NullFormatter())


# ---------------------------------------------------------------- Figure 1
def figure1():
    grid = pd.read_csv(ROOT / "data" / "map_grid_3deg.csv")
    step = 3.0
    lats = np.arange(-90 + step / 2, 90, step)
    lons = np.arange(-180 + step / 2, 180, step)
    norm = mcolors.LogNorm(vmin=0.03, vmax=5)
    cmap = cmocean.cm.haline
    land = land_patches()

    fig, axes = plt.subplots(2, 1, figsize=(12, 12.5))
    titles = {"2024-03": "(a) March 2024: spring bloom begins in the north",
              "2024-09": "(b) September 2024: late summer, southern spring"}
    for ax, (month, title) in zip(axes, titles.items()):
        g = grid[grid.month == month]
        z = np.full((len(lats), len(lons)), np.nan)
        iy = np.round((g.lat - lats[0]) / step).astype(int)
        ix = np.round((g.lon - lons[0]) / step).astype(int)
        z[iy, ix] = g.chl.clip(lower=0.031)
        ax.set_facecolor("#dfe6ec")
        im = ax.pcolormesh(np.append(lons - step / 2, 180), np.append(lats - step / 2, 90), z,
                           cmap=cmap, norm=norm, shading="flat")
        ax.add_collection(PatchCollection(land, facecolor="#d9d4c7", edgecolor="#8a8578", linewidth=0.4, zorder=2))
        for key, (name, la, lo, col) in SITES.items():
            ax.plot(lo, la, "o", ms=11, mfc=col, mec="white", mew=2, zorder=4)
            off, ha = ((0, -20), "center") if key == "hawaii" else ((7, 5), "left")
            ax.annotate(name, (lo, la), xytext=off, textcoords="offset points", zorder=5,
                        ha=ha, fontsize=10.5, fontweight="bold", color="#111",
                        path_effects=[matplotlib.patheffects.withStroke(linewidth=3, foreground="white")])
        ax.set_xlim(-180, 180); ax.set_ylim(-80, 90); ax.set_aspect("equal")
        ax.set_xticks(range(-180, 181, 60)); ax.set_yticks(range(-60, 91, 30))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{abs(v):.0f}°{'E' if v > 0 else 'W' if v < 0 else ''}"))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{abs(v):.0f}°{'N' if v > 0 else 'S' if v < 0 else ''}"))
        ax.tick_params(labelsize=9)
        for s in ax.spines.values():
            s.set_visible(True); s.set_color("#888")
        ax.set_title(title, loc="left")
    cb = fig.colorbar(im, ax=axes, orientation="horizontal", fraction=0.035, pad=0.06, aspect=45,
                      ticks=[0.03, 0.05, 0.1, 0.2, 0.5, 1, 2, 5])
    cb.ax.set_xticklabels(["0.03", "0.05", "0.1", "0.2", "0.5", "1", "2", "5"])
    cb.set_label("Surface chlorophyll-a (mg/m³, log scale)   ·   dark blue = clear, nutrient-poor water;  green-yellow = productive water")
    fig.suptitle("Where phytoplankton grows: surface chlorophyll-a in two seasons", fontsize=17, fontweight="bold",
                 x=0.125, ha="left", y=0.93)
    fig.text(0.125, 0.035, SRC_BGC + " Values on a 3° grid; grey = land, pale blue = no data (sea ice / polar night).",
             fontsize=8.5, color="#555")
    save(fig, "figure1_chlorophyll_maps")


# ---------------------------------------------------------------- Figure 2
def figure2(df):
    fig, ax = plt.subplots(figsize=(11, 6.5))
    for key, (name, la, lo, col) in SITES.items():
        g = df[df.site == key]
        q = g.groupby("month_of_year")["chl_model"].quantile([0.25, 0.5, 0.75]).unstack()
        x = np.arange(1, 13)
        ax.fill_between(x, q[0.25], q[0.75], color=col, alpha=0.15, lw=0)
        ax.plot(x, q[0.5], color=col, lw=2.8, marker="o", ms=5)
        ax.annotate(f"{name}  ({la:g}°{'N' if la > 0 else 'S'})", (12, q[0.5].iloc[-1]), xytext=(10, 0),
                    textcoords="offset points", va="center", color=col, fontweight="bold", fontsize=11)
    ax.set_yscale("log"); log_ticks(ax)
    ax.set_xticks(range(1, 13)); ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug",
                                                     "Sep", "Oct", "Nov", "Dec"])
    ax.set_xlim(0.7, 12.3)
    ax.set_ylabel("Surface chlorophyll-a (mg/m³, log scale)")
    ax.grid(axis="y", which="major", color="#e5e5e5", lw=0.8); ax.set_axisbelow(True)
    ax.set_title("Seasonal cycle of chlorophyll-a at five sites, 2003–2024", loc="left", fontsize=16, pad=26)
    ax.text(0, 1.02, "Line = median of 22 years for each month; shaded band = middle 50% of years (25th–75th percentile)",
            transform=ax.transAxes, fontsize=10, color="#555")
    ax.annotate("Arctic spring bloom\n(Barents Sea, May)", xy=(5.12, 1.9), xytext=(6.4, 2.05), fontsize=10,
                color="#333", va="center", arrowprops=dict(arrowstyle="->", color="#666", lw=1))
    ax.annotate("North Sea bloom\n(March)", xy=(2.93, 1.9), xytext=(1.0, 2.6), fontsize=10, color="#333",
                va="center", arrowprops=dict(arrowstyle="->", color="#666", lw=1))
    ax.set_ylim(top=3.2)
    fig.text(0.125, -0.01, SRC_BGC + " Each site is one 0.25° grid cell.", fontsize=8.5, color="#555")
    save(fig, "figure2_seasonal_cycle")


# ---------------------------------------------------------------- Figure 3
PANELS = [  # column, label, unit, log scale, invert axis
    ("chl_model", "Chlorophyll-a", "mg/m³", True, False),
    ("thetao", "Sea surface temperature", "°C", False, False),
    ("mlotst", "Mixed-layer depth", "m (deeper ↓)", False, True),
    ("so", "Salinity", "PSU", False, False),
    ("no3", "Nitrate", "mmol/m³", False, False),
    ("po4", "Phosphate", "mmol/m³", False, False),
    ("si", "Silicate", "mmol/m³", False, False),
    ("fe", "Dissolved iron", "µmol/m³", False, False),
    ("o2", "Dissolved oxygen", "mmol/m³", False, False),
]


def figure3(df, key):
    name, la, lo, col = SITES[key]
    g = df[df.site == key].copy()
    g["date"] = pd.to_datetime(g.month)
    g["fe"] = g["fe"] * 1000  # mmol/m3 -> umol/m3 for readable numbers
    fig, axes = plt.subplots(len(PANELS), 1, figsize=(12, 15), sharex=True,
                             gridspec_kw={"height_ratios": [2.0] + [1] * (len(PANELS) - 1), "hspace": 0.18})
    # chlorophyll peaks: mark each year's maximum month on every panel
    peaks = g.loc[g.groupby("year")["chl_model"].idxmax(), "date"]
    for ax, (c, label, unit, logy, inv) in zip(axes, PANELS):
        main = c == "chl_model"
        ax.plot(g.date, g[c], color=col if main else "#3b4a5a", lw=2.0 if main else 1.3)
        if main:
            ax.fill_between(g.date, g[c], g[c].min() * 0.8, color=col, alpha=0.15, lw=0)
            ax.set_yscale("log"); log_ticks(ax)
            ax.plot(peaks, g.set_index("date").loc[peaks, c], "v", color=col, ms=7, mec="white")
        for p in peaks:
            ax.axvline(p, color=col, alpha=0.18, lw=1.2, zorder=0)
        if inv:
            ax.invert_yaxis()
        ax.set_ylabel(unit, fontsize=9.5)
        ax.text(1.005, 0.5, label, transform=ax.transAxes, fontsize=11.5 if main else 10.5,
                fontweight="bold", va="center", ha="left", color=col if main else "#222")
        ax.grid(axis="y", color="#ececec", lw=0.8); ax.set_axisbelow(True)
        ax.tick_params(labelsize=9)
    axes[-1].xaxis.set_major_locator(mdates.YearLocator(2))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[-1].set_xlim(g.date.min(), g.date.max() + pd.Timedelta(days=31))
    fig.suptitle(f"{name} ({la:g}°{'N' if la > 0 else 'S'}, {abs(lo):g}°{'E' if lo > 0 else 'W'}): "
                 "chlorophyll-a and its environmental drivers, 2003–2024",
                 fontsize=15, fontweight="bold", x=0.125, ha="left", y=0.935)
    fig.text(0.125, 0.905, "Vertical lines mark the month of each year's chlorophyll-a peak (▼), "
             "so you can compare what the drivers were doing at the time of the bloom.", fontsize=10, color="#555")
    fig.text(0.125, 0.072, SRC_ALL, fontsize=8.5, color="#555")
    save(fig, f"figure3_site_detail_{key}")


if __name__ == "__main__":
    import matplotlib.patheffects  # noqa: F401
    import matplotlib.ticker  # noqa: F401
    df = pd.read_csv(ROOT / "data" / "features_monthly.csv")
    figure2(df)
    for k in SITES:
        figure3(df, k)
    if (ROOT / "data" / "map_grid_3deg.csv").exists():
        figure1()
    else:
        print("map grid not downloaded yet; skipped figure 1")
