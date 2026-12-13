"""Run the 6-week backtest for every store and save results for the README and the app.

Run:  python backtest.py          (expects data/train.csv and data/store.csv)
Outputs:
  reports/metrics.json          overall error for each model
  reports/store_metrics.csv     error per store and model
  reports/figures/*.png         charts used in the README
  app_data/forecasts.parquet    recent actuals + holdout forecasts, used by app.py
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from forecasting import baseline_forecast, gbm_forecast, load_data, metrics, prophet_forecast_store, split

FIG = Path("reports/figures")
FIG.mkdir(parents=True, exist_ok=True)
Path("app_data").mkdir(exist_ok=True)
MODELS = {"baseline": "Baseline (12-week store/weekday/promo average)", "prophet": "Prophet (per store)",
          "gbm": "Gradient boosting (all stores)"}


def _prophet_job(args):
    store, tr, te = args
    return prophet_forecast_store(tr, te)


def main() -> None:
    df = load_data()
    train, test, cutoff = split(df)
    print(f"Training up to {cutoff.date()}, forecasting {test['Date'].min().date()} to {test['Date'].max().date()}")

    test["baseline"] = baseline_forecast(train, test)
    test["gbm"], _ = gbm_forecast(train, test)

    jobs = [(s, train[train["Store"] == s], g) for s, g in test.groupby("Store")]
    with ProcessPoolExecutor(max_workers=2) as pool:
        test["prophet"] = pd.concat(list(pool.map(_prophet_job, jobs, chunksize=20)))

    # Overall and per-store error
    overall = {MODELS[m]: {k: round(v, 2) for k, v in metrics(test["Sales"], test[m]).items()} for m in MODELS}
    per_store = (
        test.groupby("Store")
        .apply(lambda g: pd.Series({f"{m}_{k}": v for m in MODELS for k, v in metrics(g["Sales"], g[m]).items()}))
        .reset_index()
    )
    best = per_store[[f"{m}_MAPE" for m in MODELS]].idxmin(axis=1).str.replace("_MAPE", "")
    wins = best.map(MODELS).value_counts().to_dict()

    weekly = test.assign(Week=test["Date"].dt.to_period("W")).groupby(["Store", "Week"])[["Sales", *MODELS]].sum()
    weekly_err = {MODELS[m]: round(metrics(weekly["Sales"], weekly[m])["MAPE"], 2) for m in MODELS}

    summary = {
        "cutoff": str(cutoff.date()),
        "holdout": f"{test['Date'].min().date()} to {test['Date'].max().date()}",
        "stores": int(test["Store"].nunique()),
        "holdout_store_days": int(len(test)),
        "daily": overall,
        "weekly_store_MAPE": weekly_err,
        "stores_where_model_is_best": wins,
    }
    print(json.dumps(summary, indent=2))
    Path("reports/metrics.json").write_text(json.dumps(summary, indent=2))
    per_store.round(2).to_csv("reports/store_metrics.csv", index=False)

    # Data for the app: 20 weeks of history + the 6-week holdout with each model's forecast
    hist_start = cutoff - pd.Timedelta(weeks=20)
    recent = train[train["Date"] > hist_start][["Store", "Date", "Sales", "Promo"]]
    app = pd.concat([recent, test[["Store", "Date", "Sales", "Promo", *MODELS]]], ignore_index=True)
    stores = df.drop_duplicates("Store")[["Store", "StoreType", "Assortment", "CompetitionDistance"]]
    app.merge(stores, on="Store").to_parquet("app_data/forecasts.parquet", index=False)

    # Charts
    fig, ax = plt.subplots(figsize=(7, 3.6))
    vals = pd.Series({MODELS[m]: overall[MODELS[m]]["MAPE"] for m in MODELS}).sort_values()
    vals.plot.barh(ax=ax, color=["#2b8a7e", "#5fa8d3", "#c9c9c9"][: len(vals)])
    for i, v in enumerate(vals):
        ax.text(v + 0.2, i, f"{v:.1f}%", va="center")
    ax.set_xlabel("Daily MAPE (lower is better)")
    ax.set_title("6-week holdout error, all stores")
    fig.tight_layout()
    fig.savefig(FIG / "model_comparison.png", dpi=120)
    plt.close(fig)

    # Weekly totals (weeks end on Friday so the 6-week holdout is exactly 6 full weeks)
    total = test.set_index("Date")[["Sales", *MODELS]].resample("W-FRI").sum() / 1e6
    hist_total = train[train["Date"] > cutoff - pd.Timedelta(weeks=12)].set_index("Date")["Sales"].resample("W-FRI").sum() / 1e6
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.plot(hist_total.index, hist_total, color="#888", lw=1.4, marker="o", ms=3, label="Actual (history)")
    ax.plot(total.index, total["Sales"], color="#222", lw=1.8, marker="o", ms=4, label="Actual (holdout)")
    ax.plot(total.index, total["gbm"], color="#2b8a7e", lw=1.6, ls="--", marker="s", ms=3, label=MODELS["gbm"])
    ax.plot(total.index, total["baseline"], color="#d9822b", lw=1.2, ls=":", marker="^", ms=3, label=MODELS["baseline"])
    ax.axvline(cutoff, color="k", lw=0.8)
    ax.text(cutoff, ax.get_ylim()[0], "  forecast starts", va="bottom", fontsize=9)
    ax.set_ylabel("Weekly sales (EUR millions)")
    ax.set_title("All 1,115 stores: weekly forecast vs actual (sales alternate with promo weeks)")
    ax.legend(fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    fig.savefig(FIG / "total_forecast_vs_actual.png", dpi=120)
    plt.close(fig)

    dow = train.groupby(["DayOfWeek", "Promo"])["Sales"].mean().unstack()
    dow.index = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][: len(dow)]
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    dow.plot.bar(ax=ax, color=["#c9c9c9", "#d9822b"], rot=0)
    ax.legend(["No promo", "Promo"])
    ax.set_ylabel("Average daily sales (EUR)")
    ax.set_title("Promotions lift sales on every weekday")
    fig.tight_layout()
    fig.savefig(FIG / "promo_by_weekday.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
