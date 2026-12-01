# Time Series Forecasting of Bitcoin Prices with Support Vector Machines

A course-based Machine Learning with R Programming Lab project reconstructed as a Python implementation based on the submitted project report.


## Overview

This project trains a Support Vector Regression (SVR) model with an RBF kernel to predict Bitcoin's price 30 rows (daily observations) ahead using the current price as its input feature.

### Pipeline

1. Load historical daily Bitcoin prices from `bitcoin.csv`, or download BTC-USD history using Yahoo Finance if the CSV is missing.
2. Create the target column by shifting the `Price` column 30 rows into the future.
3. Split chronologically into 80% training and 20% testing (no shuffling).
4. Fit `StandardScaler` on the training inputs only; transform train and test inputs.
5. Tune SVR parameters with `GridSearchCV` and `TimeSeriesSplit`.
6. Evaluate using R-squared (R²) and Mean Absolute Error (MAE).
7. Save test predictions, forecast CSVs, and charts under `outputs/`.

## Run locally

Requires Python 3.9 or later.\n

```bash
# Clone your repository, then enter the folder
python -m venv .venv

# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
python main.py
```

If automatic data downloading fails, place a CSV file named `bitcoin.csv` beside `main.py`. It must contain date and price columns, e.g.:


```csv
Date,Price
2024-01-01,44167.33
2024-01-02,44957.97
```

`Date` and `Price` are the preferred names; `Date` plus `Close` is also accepted.

## Outputs

- `outputs/metrics.csv` — R², MAE, and selected SVR parameters
- `outputs/test_predictions.csv` — actual and predicted 30-day-ahead targets on the test split
- `outputs/30_day_forecast.csv` — generated forecast points with input and forecast dates
- `outputs/actual_vs_predicted.png` — test-set comparison chart
- `outputs/forecast_plot.png` — recent history with forecast points


## Important interpretation

The report's original pipeline used the price as its single input feature and shifted the target by 30 days. This implementation follows that setup. It is a demonstration/academic forecasting project; financial markets are uncertain, and high historical test metrics do not guarantee future performance or indicate a profitable trading strategy.


## Project credits

Course-based project, Machine Learning with R Programming Lab, GRIET (2025–2026). Original report title: *Time Series Forecasting of Bitcoin Prices with Support Vector Machines*.
