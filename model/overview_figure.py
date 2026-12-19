"""Overview figure: chlorophyll-a forecasting solution at five ocean sites.
Top: map of the five sites. Bottom: the workflow from data to evaluation and the web dashboard.
Output: results/poster/figure_overview.png (300 dpi) and .pdf
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import matplotlib.ticker as mticker
from matplotlib.collections import PatchCollection
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

from poster_figures import SITES, land_patches, save

INK, MUTED, LINE = "#1f2328", "#5a6270", "#c9ced6"
HEAD = "#26415c"                     # step header colour
COL_A, COL_B = "#7f8c99", "#1b7f5a"  # approach A / B, same as the result charts

DESC = {
    "barents":  ("Arctic shelf sea · polar night", (10, 6), "left"),
    "northsea": ("temperate shelf · strong spring bloom", (-12, 10), "right"),
    "ecs":      ("coastal · Yangtze River nutrients", (10, 6), "left"),
    "hawaii":   ("open-ocean gyre · nutrient-poor", (10, 6), "left"),
    "florida":  ("coral reef · warm shallow water", (10, -30), "left"),
}


def site_map(fig):
    ax = fig.add_axes([0.03, 0.50, 0.94, 0.44])
    ax.set_facecolor("#e3ebf2")
    ax.add_collection(PatchCollection(land_patches(), facecolor="#dcd6c8", edgecolor="#9a9486", linewidth=0.35))
    for key, (name, la, lo, col) in SITES.items():
        ax.plot(lo, la, "o", ms=14, mfc=col, mec="white", mew=2.2, zorder=4)
        desc, off, ha = DESC[key]
        stroke = [pe.withStroke(linewidth=3.5, foreground="white")]
        t = ax.annotate(name, (lo, la), xytext=off, textcoords="offset points", ha=ha, va="bottom",
                        fontsize=12.5, fontweight="bold", color=INK, zorder=5, path_effects=stroke)
        ax.annotate(desc, (lo, la), xytext=(off[0], off[1] - 3), textcoords="offset points", ha=ha, va="top",
                    fontsize=10, color=MUTED, zorder=5, path_effects=stroke)
    ax.set_xlim(-180, 180); ax.set_ylim(-5, 85); ax.set_aspect("equal")
    ax.set_xticks(range(-150, 181, 50)); ax.set_yticks([0, 30, 60])
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{abs(v):.0f}°{'E' if v > 0 else 'W' if v < 0 else ''}"))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{abs(v):.0f}°{'N' if v > 0 else ''}"))
    ax.tick_params(labelsize=8.5, colors=MUTED, length=0)
    for s in ax.spines.values():
        s.set_visible(True); s.set_color(LINE)
    ax.set_title("Five ocean sites with different conditions (one grid point each, monthly 2003–2024)",
                 loc="left", fontsize=13.5, fontweight="bold", color=INK, pad=8)


def step_box(fig, x, y, w, h, num, title):
    fig.patches.append(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.008",
                                      transform=fig.transFigure, facecolor="white", edgecolor=LINE, lw=1.2))
    fig.patches.append(FancyBboxPatch((x, y + h - 0.052), w, 0.052, boxstyle="round,pad=0,rounding_size=0.008",
                                      transform=fig.transFigure, facecolor=HEAD, edgecolor=HEAD, lw=1.2))
    fig.patches.append(Rectangle((x, y + h - 0.052), w, 0.02, transform=fig.transFigure, facecolor=HEAD, lw=0))
    fig.text(x + 0.012, y + h - 0.026, f"{num}  {title}", ha="left", va="center", fontsize=12.5,
             fontweight="bold", color="white")


def lines(fig, x, y, items, dy=0.028):
    """items: (text, style) with style in {'b' bold, 'n' normal, 'm' muted, 'gap'}"""
    for text, st in items:
        if st == "gap":
            y -= dy * 0.45
            continue
        fig.text(x, y, text, ha="left", va="top", fontsize=10.3 if st != "m" else 9.6,
                 fontweight="bold" if st == "b" else "normal", color=MUTED if st == "m" else INK)
        y -= dy
    return y


def chip(fig, x, y, w, text, col):
    fig.patches.append(FancyBboxPatch((x, y - 0.026), w, 0.03, boxstyle="round,pad=0,rounding_size=0.006",
                                      transform=fig.transFigure, facecolor=col, lw=0))
    fig.text(x + 0.007, y - 0.011, text, ha="left", va="center", fontsize=10.3, fontweight="bold", color="white")


def workflow(fig):
    x0, y0, h, gap = 0.03, 0.035, 0.40, 0.022
    w = (0.94 - 4 * gap) / 5
    xs = [x0 + i * (w + gap) for i in range(5)]
    titles = ["Data", "Inputs", "AI models", "Forecasts", "Evaluation"]
    for i, (x, t) in enumerate(zip(xs, titles), 1):
        step_box(fig, x, y0, w, h, i, t)
    for x in xs[:-1]:
        fig.patches.append(FancyArrowPatch((x + w + 0.003, y0 + h / 2), (x + w + gap - 0.003, y0 + h / 2),
                                           transform=fig.transFigure, arrowstyle="-|>", mutation_scale=18,
                                           color=HEAD, lw=1.8))
    top = y0 + h - 0.068
    pad = 0.012

    # 1 data
    lines(fig, xs[0] + pad, top, [
        ("Satellite chlorophyll-a", "b"), ("Copernicus GlobColour, 4 km", "m"), ("", "gap"),
        ("Nutrients and oxygen", "b"), ("nitrate, phosphate, silicate,", "n"), ("iron, dissolved O₂", "n"),
        ("Copernicus biogeochemistry model", "m"), ("", "gap"),
        ("Ocean physics", "b"), ("temperature, salinity,", "n"), ("mixed-layer depth, currents", "n"),
        ("Copernicus physics model", "m"), ("", "gap"),
        ("Sunlight", "b"), ("calculated from date and latitude", "m"),
    ], dy=0.0235)

    # 2 inputs
    x = xs[1] + pad
    chip(fig, x, top, w - 2 * pad, "Approach A: past chlorophyll", COL_A)
    y = lines(fig, x, top - 0.04, [
        ("chlorophyll of the last 3 months", "n"), ("same month one year earlier", "n"),
        ("3-month average", "n"), ("season and location", "n")], dy=0.026)
    chip(fig, x, y - 0.012, w - 2 * pad, "Approach B: A + environment", COL_B)
    lines(fig, x, y - 0.052, [
        ("everything in A, plus", "n"), ("nutrients, oxygen, temperature,", "n"),
        ("salinity, mixing depth,", "n"), ("currents and sunlight", "n")], dy=0.026)

    # 3 models
    lines(fig, xs[2] + pad, top, [
        ("Tree-based models", "b"), ("Random Forest", "n"), ("Extra Trees", "n"), ("XGBoost", "n"),
        ("LightGBM", "n"), ("CatBoost", "n"), ("", "gap"),
        ("Deep learning", "b"), ("LSTM neural network", "n"), ("reads the last 6–24 months", "m"), ("", "gap"),
        ("Settings tuned with", "b"), ("Bayesian optimisation (Optuna)", "n"),
    ], dy=0.0255)

    # 4 forecasts
    x = xs[3] + pad
    y = lines(fig, x, top, [("Predict chlorophyll-a", "b")])
    hz = ["Today", "1", "3", "6", "9", "12"]
    cw = (w - 2 * pad - 5 * 0.004) / 6
    for i, t in enumerate(hz):
        fig.patches.append(FancyBboxPatch((x + i * (cw + 0.004), y - 0.03), cw, 0.03,
                                          boxstyle="round,pad=0,rounding_size=0.005", transform=fig.transFigure,
                                          facecolor="#e8eef4", edgecolor=LINE, lw=0.8))
        fig.text(x + i * (cw + 0.004) + cw / 2, y - 0.015, t, ha="center", va="center",
                 fontsize=8.2 if t == "Today" else 9.6, fontweight="bold", color=HEAD)
    y = lines(fig, x, y - 0.038, [("months ahead", "m")])
    y = lines(fig, x, y - 0.012, [("Split by time", "b")])
    # timeline 2003-2024
    tw = w - 2 * pad
    yr = lambda v: x + (v - 2003) / 22 * tw
    segs = [(2003, 2015, "#9fb3c8", "Train", "2003–14"), (2015, 2020, "#5f7fa0", "Val.", "2015–19"),
            (2020, 2025, HEAD, "Test", "2020–24")]
    for a, b, c, lab, yrs in segs:
        fig.patches.append(Rectangle((yr(a), y - 0.034), yr(b) - yr(a) - 0.002, 0.034,
                                     transform=fig.transFigure, facecolor=c, lw=0))
        mid = (yr(a) + yr(b) - 0.002) / 2
        fig.text(mid, y - 0.017, lab, ha="center", va="center", fontsize=9.3, fontweight="bold", color="white")
        fig.text(mid, y - 0.04, yrs, ha="center", va="top", fontsize=8.4, color=MUTED)
    lines(fig, x, y - 0.072, [("Train on 2003–2019, tuning", "n"), ("checked on 2015–2019;", "n"),
                              ("test once on hidden", "n"), ("2020–2024", "n")], dy=0.025)

    # 5 evaluation
    lines(fig, xs[4] + pad, top, [
        ("Accuracy scores", "b"), ("R² and MAPE (% error)", "n"), ("all sites together and each site", "m"),
        ("", "gap"),
        ("Compared against", "b"), ("long-term monthly average", "n"), ("trees vs LSTM", "n"),
        ("Approach A vs Approach B", "n"), ("", "gap"),
        ("Research question", "b"), ("does environmental data improve", "n"), ("on past chlorophyll alone?", "n"),
        ("", "gap"),
        ("Shared in an interactive", "b"), ("web dashboard", "b"),
    ], dy=0.0245)


def main():
    fig = plt.figure(figsize=(16, 10.4))
    fig.patch.set_facecolor("white")
    site_map(fig)
    fig.text(0.03, 0.465, "Workflow", fontsize=13.5, fontweight="bold", color=INK, ha="left", va="bottom")
    workflow(fig)
    fig.text(0.03, 0.012, "Data: Copernicus Marine Service (OCEANCOLOUR_GLO_BGC_L4_MY_009_104, GLOBAL_MULTIYEAR_BGC_001_029, "
             "GLOBAL_MULTIYEAR_PHY_001_030). Coastlines: Natural Earth.", fontsize=8.6, color=MUTED, ha="left")
    save(fig, "figure_overview")


if __name__ == "__main__":
    main()
