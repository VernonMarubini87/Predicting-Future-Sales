# 📈 Store Sales Forecasting: Rossmann

Forecasts daily sales six weeks ahead for 1,115 retail stores. Three approaches are compared in an honest backtest, and an app lets you explore the forecast for any store.

**Live demo:** [Open the app](https://predicting-future-sales-cx9jb26tevsfvctaubi9qt.streamlit.app/)

## Business problem

Store managers need to know how much each store will sell over the next six weeks so they can plan **stock, staffing and promotions**. A forecast is only useful if it beats what a manager could work out from recent averages, so every model here is measured against that baseline.

## Results

All models were trained on sales up to **19 June 2015** and asked to forecast **20 June to 31 July 2015**: 40,282 store-days they never saw.

| Model | Daily error (MAPE) | Avg miss per day | RMSPE* | Best model for |
|---|---|---|---|---|
| Baseline: store's 12-week weekday and promo average | 11.8% | EUR 771 | 15.7% | 93 stores |
| Prophet: one model per store | 11.2% | EUR 755 | 15.2% | 199 stores |
| **Gradient boosting: one model across all stores** | **9.3%** | **EUR 615** | **13.1%** | **823 stores** |

<sub>*RMSPE is the official Kaggle competition metric.</sub>

- **Gradient boosting cuts the forecast error by 21%** against the baseline.
- **Weekly, which is what managers plan with**, it misses each store's sales by about **6%** on average.
- **Prophet barely beats the baseline.** With about 2.5 years of history per store, it can't learn as much as one model that learns from all stores at once.

![Weekly forecast vs actual](reports/figures/total_forecast_vs_actual.png)

The baseline over-forecasts every non-promo week. Gradient boosting follows the alternating promo pattern closely.

## Key insights from the data

- **Promotions are the biggest lever:** promo days sell **39% more** on average (EUR 8,229 vs EUR 5,930).
- **Monday is the strongest regular trading day**, and **December the strongest month**.
- **Store type b** sells far more per day than the other types (about EUR 10,200 vs EUR 6,900).

![Promo lift by weekday](reports/figures/promo_by_weekday.png)

## How it works

- **Honest backtest:** the last six weeks are held out. Store averages used as model features are calculated from training data only.
- **Closed days are excluded** from training and scoring, since a closed store's sales are known to be zero.
- **Missing competitor distance** means no nearby competitor, so it's filled with a large distance, not the average.
- **Promotions and holidays are treated as known in advance**, as they are in a retail planning calendar.
- **Gradient boosting features:** calendar (weekday, month, week), promo, holidays, store type, assortment, competition distance and age, Promo2 timing, and store profiles (average sales, weekday pattern, promo lift).

## Project structure

```
├── app.py                     # Streamlit app: pick a store, compare forecasts with actuals
├── forecasting.py             # data preparation, metrics and the three models
├── backtest.py                # runs the 6-week backtest for all stores and saves results
├── sales_forecasting.ipynb    # walkthrough: data quality, EDA, backtest, findings
├── app_data/forecasts.parquet # backtest results used by the app
├── reports/
│   ├── metrics.json           # overall results
│   ├── store_metrics.csv      # error for every store and model
│   └── figures/               # charts used in this README
├── requirements.txt         # app only
└── requirements-dev.txt     # full analysis (adds Prophet, scikit-learn)
```

## Run it locally

1. Download `train.csv` and `store.csv` from [Rossmann Store Sales on Kaggle](https://www.kaggle.com/competitions/rossmann-store-sales/data) into a `data/` folder. The raw data isn't included under Kaggle's competition rules.
2. Run:

```bash
pip install -r requirements-dev.txt   # everything, including Prophet
python backtest.py                    # about 2 minutes; regenerates reports/ and app_data/
streamlit run app.py                  # the app only needs app_data/ and reports/
```

`requirements.txt` holds only what the app needs, which keeps the Streamlit Cloud deployment light.

## Next steps

- Add prediction intervals so managers can see a best and worst case.
- Retrain weekly and track forecast error by store to catch drift early.
- Use the model to estimate a promotion's lift before committing to it.

## Tech stack

Python · pandas · scikit-learn (HistGradientBoosting) · Prophet · matplotlib · Altair · Streamlit

## Author

**Vernon Marubini**: Data Analyst & Data Scientist · [Portfolio](https://vernonmarubini87.github.io) · [LinkedIn](https://www.linkedin.com/in/vernon-marubini-04321a20/)
