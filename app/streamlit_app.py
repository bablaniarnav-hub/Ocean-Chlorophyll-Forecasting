"""
Forecasting ocean chlorophyll-a with machine learning: interactive results app.

Run locally (from the Research folder):
    .venv\\Scripts\\python.exe -m streamlit run app\\streamlit_app.py
"""
import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "features_monthly.csv"
LAND = ROOT / "data" / "basemap" / "ne_110m_land.geojson"
TREES = ROOT / "results" / "tuned"
LSTM = ROOT / "results" / "lstm"
POSTER = ROOT / "results" / "poster"

BRAND = "Ocean Chlorophyll Forecasting"
BYLINE = "Research project · Data science and machine learning"   # edit: add your name / school

st.set_page_config(page_title=BRAND, page_icon=":material/waves:", layout="wide",
                   initial_sidebar_state="expanded")

# ---------------------------------------------------------------- constants
SITES = {  # key: (name, lat, lon, colour, type, description)
    "northsea": ("North Sea", 55.0, 3.0, "#009E73", "Temperate shelf sea",
                 "Shallow, well-mixed sea with a strong spring bloom every March–April."),
    "barents": ("Barents Sea", 72.0, 35.0, "#0072B2", "Arctic shelf sea",
                "No satellite observations during the polar night, leaving long winter gaps."),
    "ecs": ("East China Sea", 30.0, 124.0, "#D55E00", "River-influenced coast",
            "Fed by nutrients from the Yangtze River; irregular, river-driven changes."),
    "hawaii": ("Hawaii (offshore)", 20.5, -158.5, "#CC79A7", "Open-ocean gyre",
               "Clear, nutrient-poor water with a small, steady seasonal cycle."),
    "florida": ("Florida Keys", 24.4, -81.6, "#E69F00", "Coral reef",
                "Warm, shallow waters along the Florida Reef Tract."),
}
A, B = "A: past chlorophyll", "B: + environment"
AP_LABEL = {A: "A — Past chlorophyll only", B: "B — Past chlorophyll + environment"}
AP_COL = {AP_LABEL[A]: "#8a95a3", AP_LABEL[B]: "#0e7c86"}
MODELS = ["Random Forest", "Extra Trees", "XGBoost", "LightGBM", "CatBoost", "LSTM"]
BASELINE = "Baseline (monthly average)"
OBS = "Satellite (observed)"
MCOL = dict(zip(MODELS + [BASELINE, OBS],
                ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#a3abb5", "#111827"]))
MTYPE = {"Random Forest": "Tree ensemble · bagging", "Extra Trees": "Tree ensemble · bagging",
         "XGBoost": "Tree ensemble · boosting", "LightGBM": "Tree ensemble · boosting",
         "CatBoost": "Tree ensemble · boosting", "LSTM": "Neural network · recurrent",
         BASELINE: "Reference"}
HL = {0: "Current month", 1: "1 month", 3: "3 months", 6: "6 months", 9: "9 months", 12: "12 months"}
ENV_VARS = {
    "chl_sat": ("Chlorophyll-a (satellite)", "mg/m³"), "thetao": ("Sea surface temperature", "°C"),
    "no3": ("Nitrate", "mmol/m³"), "po4": ("Phosphate", "mmol/m³"), "si": ("Silicate", "mmol/m³"),
    "fe": ("Iron", "mmol/m³"), "o2": ("Dissolved oxygen", "mmol/m³"), "so": ("Salinity", "PSU"),
    "mlotst": ("Mixed-layer depth", "m"), "uo": ("Eastward current", "m/s"), "vo": ("Northward current", "m/s"),
    "sunlight_toa": ("Sunlight (top of atmosphere)", "W/m²"),
}
PAGES = ["Overview", "Forecasts", "Results", "Data & methods"]
INK, BODY, MUTED, LINE, SOFT, ACCENT, NAV = "#111827", "#374151", "#6b7280", "#e5e7eb", "#f6f8fa", "#0e7c86", "#0f1b2d"
SANS = "Inter, 'Segoe UI', Helvetica, Arial, sans-serif"
SERIF = "'Source Serif 4', Georgia, 'Times New Roman', serif"

# ---------------------------------------------------------------- style
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Source+Serif+4:opsz,wght@8..60,500;8..60,600&display=swap');
html, body, [data-testid="stAppViewContainer"], .stMarkdown, p, li, label, input, button {{font-family: {SANS};}}
header[data-testid="stHeader"], footer, [data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="stStatusWidget"], [data-testid="stSidebarCollapseButton"] {{display: none !important;}}
.block-container {{max-width: 100%; padding: 2.4rem 3.2rem 0 3.2rem;}}
p, li {{color: {BODY}; font-size: 17px; line-height: 1.65;}}
h1, h2, h3, h4 {{font-family: {SERIF}; color: {INK}; letter-spacing: -0.01em;}}

/* sidebar navigation */
[data-testid="stSidebar"] {{background: {NAV}; min-width: 290px; max-width: 290px;}}
[data-testid="stSidebar"] > div:first-child {{padding-top: 1.6rem;}}
.sb-brand {{display: flex; align-items: center; gap: 12px; color: white; font-weight: 600; font-size: 18px;
            line-height: 1.25; padding: 0 6px 22px; border-bottom: 1px solid rgba(255,255,255,.12);
            margin-bottom: 18px;}}
.sb-brand .mark {{flex: 0 0 30px; height: 30px; border-radius: 50%;
                  background: conic-gradient(from 200deg, #0b3954, {ACCENT}, #7cc6c9, #0b3954);}}
.sb-k {{color: #8fa3b8; font-size: 12px; font-weight: 600; letter-spacing: .12em; text-transform: uppercase;
        padding: 0 6px 8px;}}
[data-testid="stSidebar"] [role="radiogroup"] {{display: flex; flex-direction: column; gap: 4px; width: 100%;}}
[data-testid="stSidebar"] .stRadio, [data-testid="stSidebar"] .stRadio > div {{width: 100%;}}
[data-testid="stSidebar"] [data-testid="stRadioOption"] {{width: 100%; padding: 13px 16px; border-radius: 6px;
        margin: 0; cursor: pointer;}}
[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover {{background: rgba(255,255,255,.06);}}
[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:not([data-testid]) {{display: none;}}
[data-testid="stSidebar"] [data-testid="stRadioOption"] p {{color: #c3cfdb; font-size: 17.5px; font-weight: 500;}}
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] {{background: rgba(255,255,255,.10);
        box-shadow: inset 3px 0 0 #5fc3c8;}}
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] p {{color: white; font-weight: 600;}}
.sb-foot {{color: #8fa3b8; font-size: 15px; font-family: {SANS}; line-height: 1.6; padding: 22px 6px 0;
           border-top: 1px solid rgba(255,255,255,.12); margin-top: 26px;}}
.sb-foot b {{color: #dbe5ee; font-weight: 600;}}

/* page header */
.eyebrow {{color: {ACCENT}; font-size: 13.5px; font-weight: 600; letter-spacing: .12em; text-transform: uppercase;}}
.pagehead h1 {{font-size: 52px; line-height: 1.08; font-weight: 600; margin: 8px 0 14px; padding: 0;}}
.pagehead .dek {{font-size: 21px; line-height: 1.55; color: {BODY}; max-width: 1100px; margin: 0;}}
.rq {{margin-top: 24px; border-left: 4px solid {ACCENT}; padding: 6px 0 6px 20px; max-width: 1100px;}}
.rq .k {{font-size: 13px; font-weight: 600; letter-spacing: .1em; text-transform: uppercase; color: {MUTED};}}
.rq .v {{font-family: {SERIF}; font-size: 23px; line-height: 1.45; color: {INK}; margin-top: 4px;}}

/* statistics strip */
.stats {{display: grid; grid-template-columns: repeat(4, 1fr); border-top: 2px solid {INK};
         border-bottom: 1px solid {LINE}; margin: 30px 0 34px;}}
.stat {{padding: 20px 22px 22px 0;}}
.stat + .stat {{padding-left: 22px; border-left: 1px solid {LINE};}}
.stat .n {{font-size: 44px; font-weight: 600; color: {INK}; font-variant-numeric: tabular-nums;
           letter-spacing: -0.02em; line-height: 1.05;}}
.stat .l {{font-size: 16px; font-weight: 600; color: {INK}; margin-top: 8px;}}
.stat .s {{font-size: 14.5px; color: {MUTED}; margin-top: 3px; line-height: 1.45;}}

/* sections */
.sec {{margin: 6px 0 16px;}}
.sec h2 {{font-size: 32px; font-weight: 600; margin: 6px 0 6px; padding: 0;}}
.sec p {{color: {MUTED}; font-size: 17px; margin: 0;}}
.gap {{height: 34px;}}

/* site list */
.siterow {{display: grid; grid-template-columns: 16px 1fr; gap: 14px; padding: 15px 0; border-bottom: 1px solid {LINE};}}
.siterow:first-child {{border-top: 1px solid {LINE};}}
.siterow .dot {{width: 13px; height: 13px; border-radius: 50%; margin-top: 7px;}}
.siterow .t {{font-weight: 600; color: {INK}; font-size: 18px;}}
.siterow .ty {{color: {MUTED}; font-weight: 500; font-size: 14.5px; margin-left: 8px;}}
.siterow .d {{color: {BODY}; font-size: 16px; margin-top: 3px; line-height: 1.5;}}

/* numbered blocks */
.step {{border-top: 2px solid {INK}; padding-top: 16px; height: 100%;}}
.step .num {{font-family: {SERIF}; color: {ACCENT}; font-size: 18px; font-weight: 600;}}
.step h4 {{font-family: {SANS}; font-size: 19px; font-weight: 600; margin: 6px 0 8px; color: {INK};}}
.step p {{font-size: 16.5px; line-height: 1.6; margin: 0;}}
.subhead {{font-family: {SANS}; font-size: 18px; font-weight: 600; color: {INK}; margin: 18px 0 2px;}}

.answer {{background: {SOFT}; border: 1px solid {LINE}; border-left: 4px solid {ACCENT}; padding: 24px 30px;
          margin: 4px 0 34px;}}
.answer .k {{font-size: 13px; font-weight: 600; letter-spacing: .1em; text-transform: uppercase; color: {ACCENT};}}
.answer .v {{font-family: {SERIF}; font-size: 24px; line-height: 1.5; color: {INK}; margin-top: 6px;}}

.metricrow {{display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
             border-top: 2px solid {INK}; border-bottom: 1px solid {LINE}; margin: 8px 0 6px;}}
.metricrow .m {{padding: 16px 20px 16px 0;}}
.metricrow .m + .m {{padding-left: 20px; border-left: 1px solid {LINE};}}
.metricrow .name {{font-size: 16px; font-weight: 600; color: {INK}; display: flex; align-items: center; gap: 9px;}}
.metricrow .sw {{width: 12px; height: 12px; border-radius: 2px; display: inline-block;}}
.metricrow .v {{font-size: 36px; font-weight: 600; color: {INK}; margin-top: 4px; font-variant-numeric: tabular-nums;}}
.metricrow .v small {{font-size: 16px; color: {MUTED}; font-weight: 500; margin-left: 6px;}}
.metricrow .s {{font-size: 14.5px; color: {MUTED};}}

.note {{color: {MUTED}; font-size: 15px; line-height: 1.55; margin-top: 6px;}}
.prose p, .prose li {{font-size: 17px; line-height: 1.7;}}
.prose h3 {{font-size: 25px; margin: 10px 0 8px; padding: 0;}}

/* widgets */
.stSelectbox label p, .stMultiSelect label p, .stRadio > label p, .stSlider label p {{font-size: 15.5px;
    font-weight: 600; color: {INK};}}
.stMain [role="radiogroup"] label p {{font-size: 16px;}}
.stMain [data-baseweb="select"] {{font-size: 16px;}}
[data-testid="stExpander"] summary p {{font-size: 17px; font-weight: 600;}}

/* footer */
.foot {{margin-top: 60px; border-top: 2px solid {INK}; padding: 26px 0 40px; display: grid;
        grid-template-columns: 2fr 1.4fr 1.4fr; gap: 44px;}}
.foot .h {{font-size: 13px; font-weight: 600; letter-spacing: .1em; text-transform: uppercase; color: {INK};
           margin-bottom: 8px;}}
.foot p {{font-size: 15px; color: {MUTED}; line-height: 1.6; margin: 0;}}
</style>
""", unsafe_allow_html=True)


def section(eyebrow, title, text=""):
    st.markdown(f"<div class='sec'><div class='eyebrow'>{eyebrow}</div><h2>{title}</h2>"
                f"{f'<p>{text}</p>' if text else ''}</div>", unsafe_allow_html=True)


def pagehead(eyebrow, title, dek):
    st.markdown(f"<div class='pagehead'><div class='eyebrow'>{eyebrow}</div><h1>{title}</h1>"
                f"<p class='dek'>{dek}</p></div><div class='gap'></div>", unsafe_allow_html=True)


def note(text):
    st.markdown(f"<div class='note'>{text}</div>", unsafe_allow_html=True)


def gap():
    st.markdown("<div class='gap'></div>", unsafe_allow_html=True)


def show(chart, height=None):
    """One consistent chart style."""
    if height:
        chart = chart.properties(height=height)
    chart = (chart.configure(font=SANS)
             .configure_axis(labelColor=MUTED, titleColor=BODY, gridColor="#eef0f3", domainColor="#d1d5db",
                             tickColor="#d1d5db", labelFontSize=14, titleFontSize=14.5, titleFontWeight=500,
                             labelFont=SANS, titleFont=SANS)
             .configure_legend(labelColor=BODY, labelFontSize=14.5, symbolStrokeWidth=3, symbolSize=160,
                               titleFontSize=14, labelFont=SANS, labelLimit=0)
             .configure_view(stroke=None))
    st.altair_chart(chart, width="stretch", theme=None)


# ---------------------------------------------------------------- data
@st.cache_data
def load_predictions():
    trees = pd.read_csv(TREES / "predictions.csv")
    base = trees[(trees.version == "baseline") & (trees.model == "Climatology")].drop(columns=["version", "approach"])
    trees = trees[trees.version == "tuned"].drop(columns="version")
    keys = ["horizon", "approach", "site", "target_month"]
    common = trees[keys].drop_duplicates()                       # every model scored on the same months
    lstm = pd.read_csv(LSTM / "predictions.csv").merge(common, on=keys)
    base = common.merge(base, on=["horizon", "site", "target_month"]).assign(model=BASELINE)
    p = pd.concat([trees, lstm, base], ignore_index=True)
    p["date"] = pd.PeriodIndex(p.target_month, freq="M").to_timestamp()
    return p


@st.cache_data
def load_features():
    d = pd.read_csv(DATA)
    d["date"] = pd.PeriodIndex(d.month, freq="M").to_timestamp()
    return d


@st.cache_data
def load_land():
    return json.loads(LAND.read_text(encoding="utf-8"))["features"] if LAND.exists() else None


def scores(g):
    ly, lp = np.log10(g.observed.to_numpy()), np.log10(g.predicted.to_numpy())
    ss_ = ((ly - ly.mean()) ** 2).sum()
    return pd.Series({"R²": 1 - ((ly - lp) ** 2).sum() / ss_ if ss_ > 0 else np.nan,
                      "MAPE (%)": float(np.mean(np.abs(g.predicted - g.observed) / g.observed) * 100),
                      "Test months": len(g)})


@st.cache_data
def site_scores():
    return load_predictions().groupby(["horizon", "approach", "model", "site"]).apply(
        scores, include_groups=False).reset_index()


@st.cache_data
def overall_scores():
    return load_predictions().groupby(["horizon", "approach", "model"]).apply(
        scores, include_groups=False).reset_index()


pred, feat = load_predictions(), load_features()
sel = pd.read_csv(TREES / "selected_models.csv")
ss, ov = site_scores(), overall_scores()
# primary measure: MAPE over every test month at all five sites (lower is better);
# R² (calculated within each site, then averaged) is shown alongside
ss_mean = ss.groupby(["horizon", "approach", "model"])[["R²"]].mean().reset_index()
ss_mean = ss_mean.merge(ov[["horizon", "approach", "model", "R²", "MAPE (%)"]]
                        .rename(columns={"R²": "R2_pooled", "MAPE (%)": "MAPE_all"}),
                        on=["horizon", "approach", "model"])

ai = ss_mean[ss_mean.model != BASELINE]
best = ai.loc[ai["MAPE_all"].idxmin()]
base_mape = ss_mean[(ss_mean.model == BASELINE) & (ss_mean.approach == A)].set_index("horizon")["MAPE_all"]
best_by_h = ai.groupby("horizon")["MAPE_all"].min()
beat = ai.assign(b=ai.horizon.map(base_mape)).eval("MAPE_all < b")
h_beat = int((best_by_h < base_mape.reindex(best_by_h.index)).sum())
site_low = ss[ss.model != BASELINE].groupby("site")["MAPE (%)"].min()
site_best = ss[ss.model != BASELINE].groupby("site")["R²"].max()
lstm_ab = ss_mean[ss_mean.model == "LSTM"].pivot(index="horizon", columns="approach", values="MAPE_all")
lstm_wins = int((lstm_ab[B] < lstm_ab[A]).sum())

# ---------------------------------------------------------------- sidebar navigation
with st.sidebar:
    st.markdown(f"<div class='sb-brand'><span class='mark'></span>{BRAND}</div><div class='sb-k'>Navigate</div>",
                unsafe_allow_html=True)
    page = st.radio("Navigate", PAGES, label_visibility="collapsed", key="page")
    st.markdown(f"<div class='sb-foot'><b>Study period</b><br>Training 2003–2019<br>Test 2020–2024"
                f"<br><br><b>Sites</b><br>{'<br>'.join(v[0] for v in SITES.values())}"
                f"<br><br><b>Data</b><br>Copernicus Marine Service</div>", unsafe_allow_html=True)


def footer():
    st.markdown(f"""
    <div class="foot">
      <div><div class="h">{BRAND}</div><p>{BYLINE}. Forecasting monthly chlorophyll-a at five ocean sites with
      tree ensembles and an LSTM network. All results are from 2020–2024, years the models never saw during
      training.</p></div>
      <div><div class="h">Data</div><p>E.U. Copernicus Marine Service: ocean colour, biogeochemistry and physics
      reanalyses. Coastlines: Natural Earth.</p></div>
      <div><div class="h">Built with</div><p>Python, pandas, scikit-learn, XGBoost, LightGBM, CatBoost, PyTorch,
      Optuna, Altair and Streamlit.</p></div>
    </div>""", unsafe_allow_html=True)


MAPE_NOTE = ("Average error (MAPE) is the typical size of a forecast's mistake as a percentage of the chlorophyll "
             "the satellite measured, so lower is better. R² (shown second) is the share of the month-to-month rise "
             "and fall that a model explains, calculated within each site and averaged.")

# ================================================================ OVERVIEW
if page == "Overview":
    st.markdown(f"""
    <div class="pagehead">
      <div class="eyebrow">Machine learning · Ocean biology</div>
      <h1>Can machine learning forecast ocean chlorophyll a year ahead?</h1>
      <p class="dek">Phytoplankton carry out about half of all photosynthesis on Earth, and satellites track them
      as chlorophyll-a. We trained six machine-learning models on 22 years of ocean data at five contrasting sites
      and tested their forecasts on years they had never seen.</p>
      <div class="rq"><div class="k">Research question</div>
      <div class="v">Does adding environmental data (nutrients, temperature, mixing and sunlight) make forecasts of
      chlorophyll-a more accurate than using past chlorophyll alone?</div></div>
    </div>
    <div class="stats">
      <div class="stat"><div class="n">{best.MAPE_all:.1f}%</div><div class="l">Lowest average error</div>
        <div class="s">{best.model}, {HL[int(best.horizon)].lower()}, approach {best.approach[0]}</div></div>
      <div class="stat"><div class="n">{best_by_h[12]:.1f}%</div><div class="l">Average error 12 months ahead</div>
        <div class="s">Best model, compared with {base_mape[12]:.1f}% for the seasonal average</div></div>
      <div class="stat"><div class="n">{site_low.min():.1f}%</div><div class="l">Lowest error at a single site</div>
        <div class="s">{SITES[site_low.idxmin()][0]}, where chlorophyll changes least</div></div>
      <div class="stat"><div class="n">{int(beat.sum())}/{len(beat)}</div><div class="l">Runs beating the baseline</div>
        <div class="s">Lower error than the long-term monthly average</div></div>
    </div>
    """, unsafe_allow_html=True)

    section("Study sites", "Five ocean sites with different conditions",
            "Each site is a single ocean grid point, chosen to cover Arctic, temperate, coastal, open-ocean and "
            "coral-reef environments.")
    left, right = st.columns([1.55, 1], gap="large")
    with left:
        land = load_land()
        sites_df = pd.DataFrame([{"Site": v[0], "lat": v[1], "lon": v[2], "Type": v[4], "About": v[5]}
                                 for v in SITES.values()])
        layers = []
        if land:
            layers.append(alt.Chart(alt.Data(values=land)).mark_geoshape(fill="#e4e1d9", stroke="#c9c4b8",
                                                                           strokeWidth=0.4))
        pts = alt.Chart(sites_df).encode(longitude="lon:Q", latitude="lat:Q")
        layers.append(pts.mark_circle(size=260, opacity=1, stroke="white", strokeWidth=2.5).encode(
            color=alt.Color("Site:N", legend=None, scale=alt.Scale(domain=[v[0] for v in SITES.values()],
                                                                   range=[v[3] for v in SITES.values()])),
            tooltip=["Site:N", "Type:N", "About:N"]))
        for stroke in (True, False):
            layers.append(pts.mark_text(align="left", dx=12, dy=-10, fontSize=15, fontWeight=600, color=INK,
                                        font=SANS, **({"stroke": "white", "strokeWidth": 4} if stroke else {}))
                          .encode(text="Site:N"))
        show(alt.layer(*layers).project(type="equalEarth").properties(height=470, background="#f1f4f6"))
    with right:
        st.markdown("".join(
            f"<div class='siterow'><span class='dot' style='background:{c}'></span><div><span class='t'>{n}</span>"
            f"<span class='ty'>{ty}</span><div class='d'>{d}</div></div></div>"
            for n, _, _, c, ty, d in SITES.values()), unsafe_allow_html=True)

    gap()
    section("Approach", "How the study works")
    steps = [("01", "Data", "Monthly satellite chlorophyll and ten environmental variables from Copernicus Marine, "
                            "2003–2024, plus calculated sunlight."),
             ("02", "Two approaches", "Each model is trained twice: with past chlorophyll only (A), and with "
                                      "environmental data added (B)."),
             ("03", "Six models", "Random Forest, Extra Trees, XGBoost, LightGBM, CatBoost and an LSTM network, "
                                  "each tuned with Bayesian optimisation."),
             ("04", "Out-of-sample test", "Trained on 2003–2019 and scored once on 2020–2024, at six forecast "
                                          "horizons from the current month to 12 months.")]
    for c, (n, h, p) in zip(st.columns(4, gap="large"), steps):
        c.markdown(f"<div class='step'><div class='num'>{n}</div><h4>{h}</h4><p>{p}</p></div>",
                   unsafe_allow_html=True)
    footer()

# ================================================================ FORECASTS
elif page == "Forecasts":
    pagehead("Forecast explorer", "Forecasts compared with satellite observations",
             "The dark line is the chlorophyll the satellite measured in 2020–2024. Coloured lines are forecasts "
             "made by models that never saw those years.")
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns([1, 1.3, 1.5, 1.8], gap="medium")
        site = c1.selectbox("Site", list(SITES), format_func=lambda k: SITES[k][0])
        h = c2.select_slider("Forecast horizon", options=list(HL), value=1, format_func=lambda v: HL[v])
        ap = c3.radio("Inputs", [A, B], format_func=lambda v: AP_LABEL[v], index=1)
        chosen = c4.multiselect("Models", MODELS + [BASELINE], default=["Extra Trees", "LSTM"])

    d = pred[(pred.site == site) & (pred.horizon == h) & (pred.approach == ap)]
    months = pd.DataFrame({"date": pd.date_range("2020-01-01", "2024-12-01", freq="MS")})
    obs = months.merge(d[d.model == "Extra Trees"][["date", "observed"]], on="date", how="left") \
        .rename(columns={"observed": "value"}).assign(series=OBS)
    ld = pd.concat([obs] + [months.merge(d[d.model == m][["date", "predicted"]], on="date", how="left")
                            .rename(columns={"predicted": "value"}).assign(series=m) for m in chosen])
    order = [OBS] + chosen

    if chosen:
        t = ss[(ss.site == site) & (ss.horizon == h) & (ss.approach == ap) & (ss.model.isin(chosen))] \
            .set_index("model").reindex(chosen)
        cells = "".join(
            f"<div class='m'><div class='name'><span class='sw' style='background:{MCOL[m]}'></span>{m}</div>"
            f"<div class='v'>{t.loc[m, 'MAPE (%)']:.1f}%<small>average error</small></div><div class='s'>R² "
            f"{t.loc[m, 'R²']:.2f} · {int(t.loc[m, 'Test months'])} test months</div></div>" for m in chosen)
        st.markdown(f"<div class='subhead'>Accuracy at {SITES[site][0]}, {HL[h].lower()} ahead</div>"
                    f"<div class='metricrow'>{cells}</div>", unsafe_allow_html=True)
        gap()

    enc = alt.Chart(ld).encode(
        x=alt.X("date:T", title=None, axis=alt.Axis(format="%Y", tickCount="year", grid=False)),
        y=alt.Y("value:Q", title="Chlorophyll-a (mg/m³, log scale)", scale=alt.Scale(type="log", zero=False)),
        color=alt.Color("series:N", title=None, sort=order,
                        scale=alt.Scale(domain=order, range=[MCOL[s] for s in order]),
                        legend=alt.Legend(orient="top", direction="horizontal", symbolType="stroke")),
        strokeDash=alt.StrokeDash("series:N", sort=order, legend=None,
                                  scale=alt.Scale(domain=order, range=[[6, 3] if s in ("LSTM", BASELINE)
                                                                       else [1, 0] for s in order])),
        tooltip=[alt.Tooltip("series:N", title="Series"), alt.Tooltip("date:T", title="Month", format="%B %Y"),
                 alt.Tooltip("value:Q", title="Chlorophyll (mg/m³)", format=".3f")])
    lines = enc.transform_filter(alt.datum.series != OBS).mark_line(strokeWidth=2.4)
    obs_line = enc.transform_filter(alt.datum.series == OBS).mark_line(
        strokeWidth=2.8, point=alt.OverlayMarkDef(size=34, filled=True))
    show(alt.layer(lines, obs_line).interactive(bind_y=False), height=520)
    note("Breaks in a line are months without a satellite value or without the earlier data a forecast needs "
         "(for example the Barents Sea polar night). Scroll to zoom along the time axis. " + MAPE_NOTE)
    footer()

# ================================================================ RESULTS
elif page == "Results":
    pagehead("Results", "Model comparison and findings",
             "All scores are for 2020–2024, years the models never saw during training. " + MAPE_NOTE)
    st.markdown("<div class='answer'><div class='k'>Answer to the research question</div>"
                "<div class='v'>Partly. Environmental data improved estimates of the current month, forecasts in "
                "the North Sea, and the LSTM network. For tree models forecasting months ahead, past chlorophyll "
                "alone was just as accurate: the seasonal cycle and recent history already carry most of the "
                "information.</div></div>", unsafe_allow_html=True)

    section("Ranking", "Which model is most accurate?",
            "Models ranked by average error (lowest first) for the selected forecast horizon and inputs.")
    c1, c2 = st.columns([1.4, 1], gap="large")
    hb = c1.select_slider("Forecast horizon", options=list(HL), value=1, format_func=lambda v: HL[v], key="hb")
    apb = c2.radio("Inputs", [A, B], format_func=lambda v: AP_LABEL[v], index=1, key="apb", horizontal=True)
    lb = ss_mean[(ss_mean.horizon == hb) & (ss_mean.approach == apb)].sort_values("MAPE_all") \
        .reset_index(drop=True)
    lb.insert(0, "Rank", range(1, len(lb) + 1))
    lb["Type"] = lb.model.map(MTYPE)
    st.dataframe(
        lb[["Rank", "model", "Type", "MAPE_all", "R²", "R2_pooled"]].rename(
            columns={"model": "Model", "MAPE_all": "Average error (MAPE)", "R²": "Mean R² within sites",
                     "R2_pooled": "R², all sites pooled"}),
        hide_index=True, width="stretch", row_height=44,
        column_config={
            "Rank": st.column_config.NumberColumn(width="small"),
            "Average error (MAPE)": st.column_config.ProgressColumn(format="%.1f%%", min_value=0, max_value=35,
                                                                    width="large"),
            "Mean R² within sites": st.column_config.NumberColumn(format="%.2f"),
            "R², all sites pooled": st.column_config.NumberColumn(format="%.3f")})
    note("Shorter bars are better: a smaller average error.")

    gap()
    section("Forecast horizon", "Accuracy at every horizon",
            "Average error of every model, from the current month to 12 months ahead. Lower is better.")
    s = ss_mean[ss_mean.model.isin(MODELS + [BASELINE])].assign(
        Horizon=lambda x: x.horizon.map(HL), Inputs=lambda x: x.approach.map(AP_LABEL))
    ydom = [0, float(s["MAPE_all"].max()) * 1.08]
    cols = st.columns(2, gap="large")
    for col, ap_ in zip(cols, (A, B)):
        with col:
            st.markdown(f"<div class='subhead'>{AP_LABEL[ap_]}</div>", unsafe_allow_html=True)
            bars = alt.Chart(s[s.approach == ap_]).mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2).encode(
                x=alt.X("Horizon:N", sort=list(HL.values()), title=None, axis=alt.Axis(labelAngle=0, labelFontSize=12.5)),
                xOffset=alt.XOffset("model:N", sort=MODELS + [BASELINE]),
                y=alt.Y("MAPE_all:Q", title="Average error (%)", scale=alt.Scale(domain=ydom)),
                color=alt.Color("model:N", title=None, sort=MODELS + [BASELINE],
                                scale=alt.Scale(domain=MODELS + [BASELINE],
                                                range=[MCOL[m] for m in MODELS + [BASELINE]]),
                                legend=alt.Legend(orient="top", direction="horizontal", columns=3,
                                                  labelFontSize=13.5, columnPadding=18)),
                tooltip=[alt.Tooltip("model:N", title="Model"), "Horizon:N", "Inputs:N",
                         alt.Tooltip("MAPE_all:Q", title="Average error (%)", format=".1f"),
                         alt.Tooltip("R²:Q", title="Mean R² within sites", format=".2f")])
            show(bars, height=340)

    gap()
    section("Research question by site", "Does environmental data help at each site?",
            "Average error of the best model for each approach, chosen on the 2015–2019 validation years before "
            "testing. Lower is better.")
    h2 = st.select_slider("Forecast horizon", options=list(HL), value=0, format_func=lambda v: HL[v], key="h_ab")
    rows = []
    for ap_ in (A, B):
        m = sel[(sel.horizon == h2) & (sel.approach == ap_)].model.iloc[0]
        for _, x in ss[(ss.horizon == h2) & (ss.approach == ap_) & (ss.model == m)].iterrows():
            rows.append({"Site": SITES[x.site][0], "Inputs": AP_LABEL[ap_], "Model": m, "R²": x["R²"],
                         "MAPE (%)": x["MAPE (%)"]})
    ab = pd.DataFrame(rows)
    xs = dict(x=alt.X("Site:N", sort=[v[0] for v in SITES.values()], title=None,
                      axis=alt.Axis(labelAngle=0, labelFontSize=14.5)),
              xOffset=alt.XOffset("Inputs:N", sort=list(AP_LABEL.values())))
    ab_chart = alt.Chart(ab).mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2).encode(
        **xs, y=alt.Y("MAPE (%):Q", title="Average error at the site (%)"),
        color=alt.Color("Inputs:N", title=None, sort=list(AP_LABEL.values()), legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=list(AP_COL), range=list(AP_COL.values()))),
        tooltip=["Site:N", "Inputs:N", "Model:N", alt.Tooltip("MAPE (%):Q", title="Average error (%)", format=".1f"),
                 alt.Tooltip("R²:Q", format=".2f")])
    labels = alt.Chart(ab).mark_text(dy=-9, fontSize=14, color=BODY, font=SANS).encode(
        **xs, y="MAPE (%):Q", text=alt.Text("MAPE (%):Q", format=".1f"))
    show(alt.layer(ab_chart, labels), height=380)

    gap()
    section("Findings", "Key findings")
    f = [("01", "Machine learning beats the seasonal baseline",
          f"The best model had a lower average error than the long-term monthly average at {h_beat} of 6 horizons, "
          f"and {int(beat.sum())} of {len(beat)} model runs beat it."),
         ("02", "Tree ensembles outperform the neural network",
          f"With about 750 training rows, tree models (Extra Trees in particular) usually made smaller errors than "
          f"the LSTM: {best_by_h.min():.1f}–{best_by_h.max():.1f}% for the best model at each horizon."),
         ("03", "Environmental data helps the LSTM most",
          f"Adding environmental data lowered the LSTM's error at {lstm_wins} of 6 horizons, suggesting that "
          "sequence models make better use of the ocean's history."),
         ("04", "Skill depends strongly on location",
          f"Errors were smallest off Hawaii ({site_low['hawaii']:.1f}%), where chlorophyll barely changes. The North "
          f"Sea's bloom was the most predictable (R² up to {site_best['northsea']:.2f}), while the Barents Sea was "
          "hardest because of long polar-night gaps.")]
    for c, (n, t_, p) in zip(st.columns(4, gap="large"), f):
        c.markdown(f"<div class='step'><div class='num'>{n}</div><h4>{t_}</h4><p>{p}</p></div>",
                   unsafe_allow_html=True)

    gap()
    c1, c2 = st.columns([1.5, 1], gap="large")
    with c1:
        section("Accuracy over time", "Best model compared with the seasonal baseline")
        hz = pd.DataFrame({"Horizon": [HL[i] for i in best_by_h.index], "Best model": best_by_h.values,
                           BASELINE: base_mape.reindex(best_by_h.index).values}).melt(
            "Horizon", var_name="Series", value_name="MAPE")
        enc = alt.Chart(hz).encode(
            x=alt.X("Horizon:N", sort=list(HL.values()), title=None, axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("Series:N", sort=["Best model", BASELINE]),
            y=alt.Y("MAPE:Q", title="Average error (%), lower is better"),
            tooltip=["Horizon:N", "Series:N", alt.Tooltip("MAPE:Q", title="Average error (%)", format=".1f")])
        bars = enc.mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2).encode(
            color=alt.Color("Series:N", title=None, sort=["Best model", BASELINE], legend=alt.Legend(orient="top"),
                            scale=alt.Scale(domain=["Best model", BASELINE], range=[ACCENT, "#cfd5dc"])))
        show(alt.layer(bars, enc.mark_text(dy=-9, fontSize=13.5, color=BODY, font=SANS).encode(
            text=alt.Text("MAPE:Q", format=".1f"))), height=340)
    with c2:
        section("Context", "Limitations and next steps")
        st.markdown("<div class='subhead'>Limitations</div>", unsafe_allow_html=True)
        st.markdown("- Each site is a single grid point, not a whole sea.\n"
                    "- The Barents Sea has only 8–27 test months.\n"
                    "- Monthly averages hide blooms that last only days.\n"
                    "- Environmental inputs come from model reanalyses.")
        st.markdown("<div class='subhead'>Next steps</div>", unsafe_allow_html=True)
        st.markdown("- Daily data and transformer-based models.\n"
                    "- Live NOAA data for up-to-date forecasts.\n"
                    "- Other biomass, such as zooplankton.\n"
                    "- Pooled vs. site-specific models.")
    footer()

# ================================================================ DATA & METHODS
else:
    pagehead("Data & methods", "The data and how the forecasts were built",
             "Explore 22 years of satellite chlorophyll and environmental data, and see how the models were "
             "trained and tested.")
    section("Data explorer", "Twenty-two years of ocean observations")
    with st.container(border=True):
        c1, c2 = st.columns([1.4, 1], gap="medium")
        sites_pick = c1.multiselect("Sites", list(SITES), default=["northsea", "hawaii"],
                                    format_func=lambda k: SITES[k][0])
        var = c2.selectbox("Variable", list(ENV_VARS), format_func=lambda v: ENV_VARS[v][0])
    dd = feat[feat.site.isin(sites_pick)][["date", "site", var]]       # keep missing months so lines break
    dd["Site"] = dd.site.map(lambda k: SITES[k][0])
    names = [SITES[k][0] for k in sites_pick]
    yscale = alt.Scale(type="log") if var == "chl_sat" else alt.Scale(zero=False)
    color = alt.Color("Site:N", title=None, legend=alt.Legend(orient="top"),
                      scale=alt.Scale(domain=names, range=[SITES[k][3] for k in sites_pick]))
    c1, c2 = st.columns([2, 1], gap="large")
    with c1:
        ts = alt.Chart(dd).mark_line(strokeWidth=1.7).encode(
            x=alt.X("date:T", title=None, axis=alt.Axis(grid=False)),
            y=alt.Y(f"{var}:Q", title=f"{ENV_VARS[var][0]} ({ENV_VARS[var][1]})", scale=yscale), color=color,
            tooltip=["Site:N", alt.Tooltip("date:T", title="Month", format="%B %Y"),
                     alt.Tooltip(f"{var}:Q", title=ENV_VARS[var][1], format=".3f")])
        show(ts.interactive(bind_y=False), height=380)
    with c2:
        sc = feat[feat.site.isin(sites_pick)].groupby(["site", "month_of_year"])[var].mean().reset_index()
        sc["Site"] = sc.site.map(lambda k: SITES[k][0])
        sc["Month"] = pd.to_datetime(sc.month_of_year.astype(str), format="%m").dt.strftime("%b").str[0]
        sc["m"] = sc.month_of_year
        season = alt.Chart(sc).mark_line(strokeWidth=2.4, point=alt.OverlayMarkDef(size=40, filled=True)).encode(
            x=alt.X("m:O", title="Average seasonal cycle", axis=alt.Axis(labelAngle=0, labelExpr=
                    "['J','F','M','A','M','J','J','A','S','O','N','D'][datum.value-1]")),
            y=alt.Y(f"{var}:Q", title=None, scale=yscale), color=color,
            tooltip=["Site:N", alt.Tooltip("m:O", title="Month"), alt.Tooltip(f"{var}:Q", format=".3f")])
        show(season, height=380)

    gap()
    section("Methodology", "How the forecasts were built and tested")
    if (POSTER / "figure_overview.png").exists():
        st.image(str(POSTER / "figure_overview.png"), width="stretch")
        note("Overview of the chlorophyll-a forecasting workflow at five ocean sites.")
    gap()
    m1, m2, m3 = st.columns(3, gap="large")
    m1.markdown("""<div class="prose">

### Data
Monthly values for 2003–2024 at five sites: chlorophyll-a from the Copernicus GlobColour satellite product
(4 km); nitrate, phosphate, silicate, iron and dissolved oxygen from the Copernicus biogeochemistry reanalysis;
temperature, salinity, mixed-layer depth and currents from the Copernicus physics reanalysis; and
top-of-atmosphere sunlight calculated from date and latitude.
</div>""", unsafe_allow_html=True)
    m2.markdown("""<div class="prose">

### Models
**Approach A** uses chlorophyll from the three most recent months and the same month a year earlier, a
three-month average, the season and the location. **Approach B** adds all environmental variables.
Five tree ensembles (Random Forest, Extra Trees, XGBoost, LightGBM, CatBoost) and an LSTM network were each
tuned with Bayesian optimisation (Optuna) on five yearly validation folds, 2015–2019.
</div>""", unsafe_allow_html=True)
    m3.markdown("""<div class="prose">

### Evaluation
Data were split by time: training on 2003–2019 and a single test on 2020–2024. All models are scored on the same
test months. The primary measure is the **mean absolute percentage error (MAPE)**, the average size of a
forecast's mistake; R², calculated within each site and averaged, is reported alongside. Every model is compared with a long-term monthly average baseline.
</div>""", unsafe_allow_html=True)

    gap()
    c1, c2 = st.columns(2, gap="large")
    with c1:
        with st.expander("Figures"):
            figs = {"Chlorophyll maps, March and September 2024": "figure1_chlorophyll_maps.png",
                    "Seasonal cycle at each site": "figure2_seasonal_cycle.png"}
            figs.update({f"Site detail: {v[0]}": f"figure3_site_detail_{k}.png" for k, v in SITES.items()})
            pick = st.selectbox("Figure", list(figs))
            if (POSTER / figs[pick]).exists():
                st.image(str(POSTER / figs[pick]), width="stretch")
    with c2:
        with st.expander("References"):
            st.markdown("""
- Akiba, T., et al. (2019). Optuna: A next-generation hyperparameter optimization framework. *KDD '19*.
- Aleshin, M., et al. (2024). Machine learning-based modeling of chl-a concentration in Northern marine regions
  using oceanic and atmospheric data. *Frontiers in Marine Science, 11*, 1412883.
- Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5–32.
- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *KDD '16*.
- Copernicus Marine Service. GLOBAL_MULTIYEAR_BGC_001_029; GLOBAL_MULTIYEAR_PHY_001_030;
  OCEANCOLOUR_GLO_BGC_L4_MY_009_104 [Data sets].
- Field, C. B., et al. (1998). Primary production of the biosphere. *Science, 281*(5374), 237–240.
- Geurts, P., Ernst, D., & Wehenkel, L. (2006). Extremely randomized trees. *Machine Learning, 63*(1), 3–42.
- Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). Why do tree-based models still outperform deep learning
  on typical tabular data? *NeurIPS 35*.
- Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation, 9*(8), 1735–1780.
- Ke, G., et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. *NeurIPS 30*.
- Prokhorenkova, L., et al. (2018). CatBoost: Unbiased boosting with categorical features. *NeurIPS 31*.
- Ruan, Q., et al. (2025). Prediction of sea surface chlorophyll-a concentrations by remote sensing and deep
  learning. *Remote Sensing, 17*(10), 1755.
""")
    footer()
