"""Data preparation and forecasting models for the Rossmann store sales backtest.

Three approaches are compared on the same 6-week holdout:
  1. Baseline       - each store's average sales by weekday and promo status over the last 12 weeks
  2. Prophet        - one model per store (trend + weekly/yearly seasonality + promo and school-holiday effects)
  3. LightGBM-style - one gradient-boosting model across all stores (sklearn HistGradientBoosting)

All models only see data up to the cutoff date. The promo calendar and holidays are treated as known
in advance, as they are in a real retail planning cycle.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

DATA_DIR = Path("data")
HORIZON_DAYS = 42  # 6 weeks


# --------------------------------------------------------------------------- data
def load_data(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load train.csv + store.csv, merge, and add calendar and store features."""
    sales = pd.read_csv(data_dir / "train.csv", dtype={"StateHoliday": str}, parse_dates=["Date"])
    stores = pd.read_csv(data_dir / "store.csv")

    # Missing competition distance = no nearby competitor recorded: use a large distance, not the mean.
    stores["CompetitionDistance"] = stores["CompetitionDistance"].fillna(stores["CompetitionDistance"].max() * 2)
    df = sales.merge(stores, on="Store", how="left")

    df["StateHoliday"] = df["StateHoliday"].replace({"0": "none", "a": "public", "b": "easter", "c": "christmas"})
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Day"] = df["Date"].dt.day
    df["WeekOfYear"] = df["Date"].dt.isocalendar().week.astype(int)

    comp_open = pd.to_datetime(
        dict(year=df["CompetitionOpenSinceYear"].fillna(1900), month=df["CompetitionOpenSinceMonth"].fillna(1), day=1),
        errors="coerce",
    )
    df["CompetitionMonthsOpen"] = ((df["Date"] - comp_open).dt.days / 30.4).clip(lower=0).fillna(0)

    month_abbr = df["Date"].dt.strftime("%b").replace({"Sep": "Sept"})
    df["Promo2Active"] = (
        (df["Promo2"] == 1)
        & (df["Year"] * 100 + df["WeekOfYear"] >= df["Promo2SinceYear"].fillna(9999) * 100 + df["Promo2SinceWeek"].fillna(0))
        & df["PromoInterval"].fillna("").str.split(",").combine(month_abbr, lambda months, m: m in months)
    ).astype(int)
    return df.sort_values(["Store", "Date"]).reset_index(drop=True)


def split(df: pd.DataFrame, horizon: int = HORIZON_DAYS) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """Hold out the last `horizon` days. Only days a store was open and selling are forecast."""
    cutoff = df["Date"].max() - pd.Timedelta(days=horizon)
    trading = df[(df["Open"] == 1) & (df["Sales"] > 0)]
    return trading[trading["Date"] <= cutoff].copy(), trading[trading["Date"] > cutoff].copy(), cutoff


# ------------------------------------------------------------------------ metrics
def metrics(actual: pd.Series, pred: pd.Series) -> dict:
    actual, pred = np.asarray(actual, float), np.asarray(pred, float)
    pct = (actual - pred) / actual
    return {
        "MAE": float(np.mean(np.abs(actual - pred))),
        "MAPE": float(np.mean(np.abs(pct)) * 100),
        "RMSPE": float(np.sqrt(np.mean(pct**2)) * 100),  # the official Kaggle metric
    }


# ------------------------------------------------------------------------- models
def baseline_forecast(train: pd.DataFrame, test: pd.DataFrame, weeks: int = 12) -> pd.Series:
    """Store x weekday x promo average over the last `weeks` weeks before the cutoff."""
    recent = train[train["Date"] > train["Date"].max() - pd.Timedelta(weeks=weeks)]
    keys = ["Store", "DayOfWeek", "Promo"]
    avg = recent.groupby(keys)["Sales"].mean().rename("pred")
    fallback = recent.groupby(["Store", "DayOfWeek"])["Sales"].mean().rename("fallback")
    out = test[keys].join(avg, on=keys).join(fallback, on=["Store", "DayOfWeek"])
    return out["pred"].fillna(out["fallback"]).fillna(recent["Sales"].mean())


GBM_FEATURES = [
    "Store", "DayOfWeek", "Promo", "SchoolHoliday", "StateHoliday", "StoreType", "Assortment",
    "CompetitionDistance", "CompetitionMonthsOpen", "Promo2", "Promo2Active",
    "Year", "Month", "Day", "WeekOfYear", "StoreAvgSales", "StoreDowAvgSales", "StorePromoLift",
]
GBM_CATEGORICAL = ["StateHoliday", "StoreType", "Assortment"]


def add_store_profiles(train: pd.DataFrame, frame: pd.DataFrame) -> pd.DataFrame:
    """Store-level averages computed from training data only (no peeking at the holdout)."""
    store_avg = train.groupby("Store")["Sales"].mean().rename("StoreAvgSales")
    dow_avg = train.groupby(["Store", "DayOfWeek"])["Sales"].mean().rename("StoreDowAvgSales")
    promo = train.groupby(["Store", "Promo"])["Sales"].mean().unstack()
    lift = (promo[1] / promo[0]).rename("StorePromoLift")
    return frame.join(store_avg, on="Store").join(dow_avg, on=["Store", "DayOfWeek"]).join(lift, on="Store")


def gbm_forecast(train: pd.DataFrame, test: pd.DataFrame, seed: int = 42) -> tuple[pd.Series, HistGradientBoostingRegressor]:
    tr, te = add_store_profiles(train, train), add_store_profiles(train, test)
    for col in GBM_CATEGORICAL:
        cats = pd.CategoricalDtype(sorted(tr[col].unique()))
        tr[col], te[col] = tr[col].astype(cats), te[col].astype(cats)
    model = HistGradientBoostingRegressor(
        max_iter=600, learning_rate=0.08, max_leaf_nodes=63, min_samples_leaf=40,
        categorical_features="from_dtype", random_state=seed,
    )
    model.fit(tr[GBM_FEATURES], np.log1p(tr["Sales"]))
    return pd.Series(np.expm1(model.predict(te[GBM_FEATURES])), index=test.index), model


def prophet_forecast_store(train_store: pd.DataFrame, test_store: pd.DataFrame) -> pd.Series:
    from prophet import Prophet

    logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
    logging.getLogger("prophet").setLevel(logging.WARNING)
    regs = ["Promo", "SchoolHoliday"]
    hist = train_store.rename(columns={"Date": "ds", "Sales": "y"})[["ds", "y", *regs]]
    fut = test_store.rename(columns={"Date": "ds"})[["ds", *regs]]
    m = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False)
    for r in regs:
        m.add_regressor(r)
    m.fit(hist)
    return pd.Series(m.predict(fut)["yhat"].clip(lower=0).to_numpy(), index=test_store.index)
