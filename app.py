"""Streamlit app: explore the 6-week sales forecast backtest for any of the 1,115 Rossmann stores.

Run locally:  streamlit run app.py
"""
import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Store Sales Forecaster", page_icon="📈", layout="wide")

MODELS = {
    "gbm": "Gradient boosting",
    "prophet": "Prophet",
    "baseline": "Baseline (12-week average)",
}
COLORS = {"Gradient boosting": "#2b8a7e", "Prophet": "#5b7fd6", "Baseline (12-week average)": "#d9822b"}


@st.cache_data
def load():
    data = pd.read_parquet("app_data/forecasts.parquet")
    per_store = pd.read_csv("reports/store_metrics.csv").set_index("Store")
    summary = json.loads(Path("reports/metrics.json").read_text())
    return data, per_store, summary


data, per_store, summary = load()

st.title("📈 Store Sales Forecaster")
st.caption(
    f"Six-week backtest on Rossmann store data. Models were trained on sales up to {summary['cutoff']} "
    f"and asked to forecast {summary['holdout']}, a period they never saw."
)

# Overall scoreboard
cols = st.columns(3)
for col, (key, label) in zip(cols, MODELS.items()):
    full = next(k for k in summary["daily"] if k.startswith(label.split(" (")[0]))
    col.metric(label, f"{summary['daily'][full]['MAPE']:.1f}% daily error", help="Mean absolute percentage error, all stores")

st.divider()

left, right = st.columns([1, 3])
with left:
    store = st.selectbox("Store", sorted(data["Store"].unique()), index=0)
    shown = st.multiselect("Forecasts to show", list(MODELS.values()), default=["Gradient boosting", "Baseline (12-week average)"])
    info = data[data["Store"] == store].iloc[0]
    st.markdown(
        f"**Store type:** {info['StoreType']}  \n"
        f"**Assortment:** {info['Assortment']}  \n"
        f"**Nearest competitor:** {info['CompetitionDistance']:,.0f} m"
    )

s = data[data["Store"] == store].copy()
holdout = s.dropna(subset=["gbm"])

with right:
    long = s.melt(id_vars=["Date"], value_vars=["Sales", *MODELS], var_name="Series", value_name="Value").dropna()
    long["Series"] = long["Series"].replace({"Sales": "Actual sales", **MODELS})
    long = long[long["Series"].isin(["Actual sales", *shown])]
    chart = (
        alt.Chart(long)
        .mark_line(point=alt.OverlayMarkDef(size=18))
        .encode(
            x=alt.X("Date:T", title=None),
            y=alt.Y("Value:Q", title="Daily sales (EUR)"),
            color=alt.Color(
                "Series:N",
                scale=alt.Scale(
                    domain=["Actual sales", *[m for m in MODELS.values() if m in shown]],
                    range=["#222222", *[COLORS[m] for m in MODELS.values() if m in shown]],
                ),
                legend=alt.Legend(orient="bottom", title=None),
            ),
            strokeDash=alt.condition(alt.datum.Series == "Actual sales", alt.value([1, 0]), alt.value([5, 3])),
            tooltip=["Date:T", "Series:N", alt.Tooltip("Value:Q", format=",.0f")],
        )
        .properties(height=360)
    )
    cutoff_rule = alt.Chart(pd.DataFrame({"Date": [holdout["Date"].min()]})).mark_rule(color="gray").encode(x="Date:T")
    st.altair_chart(chart + cutoff_rule, use_container_width=True)
    st.caption("The grey line marks where the forecast starts. Everything to the right is unseen data.")

# Store-level accuracy
st.subheader(f"How accurate was each model for store {store}?")
row = per_store.loc[store]
table = pd.DataFrame(
    {label: {"Daily error (MAPE)": f"{row[f'{key}_MAPE']:.1f}%", "Average miss per day (EUR)": f"{row[f'{key}_MAE']:,.0f}"}
     for key, label in MODELS.items()}
).T
st.dataframe(table, use_container_width=True)
best_key = min(MODELS, key=lambda k: row[f"{k}_MAPE"])
st.success(f"Best model for this store: **{MODELS[best_key]}**")

# Weekly view: what a store manager actually plans with
weekly = holdout.set_index("Date")[["Sales", *MODELS]].resample("W-FRI").sum().round(0)
weekly.index = weekly.index.strftime("Week ending %d %b")
weekly = weekly.rename(columns={"Sales": "Actual", **MODELS})
with st.expander("Weekly totals: actual vs forecast"):
    st.dataframe(weekly.style.format("{:,.0f}"), use_container_width=True)

with st.expander("About this project"):
    st.markdown(
        "- **Baseline:** each store's average sales for that weekday and promo status over the last 12 weeks.\n"
        "- **Prophet:** one model per store, with weekly and yearly seasonality, promotions and school holidays.\n"
        "- **Gradient boosting:** one model across all stores, using calendar, promotion, competition and store-profile features.\n\n"
        "Promotions and holidays are treated as known in advance, as they are in a retail planning cycle. "
        "Data: [Rossmann Store Sales (Kaggle)](https://www.kaggle.com/competitions/rossmann-store-sales)."
    )
