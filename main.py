"""Bitcoin 30-day-ahead price forecasting with SVR (RBF kernel).
Reconstructed lab project with lag/rolling features and time-aware evaluation.
"""
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "bitcoin.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
HORIZON = 30


def load_data(path=DATA_FILE):
    if path.exists():
        df = pd.read_csv(path)
        date_col = next((c for c in df.columns if c.lower() in {"date", "datetime", "timestamp"}), None)
        price_col = next((c for c in df.columns if c.lower() in {"price", "close", "adj close", "close price"}), None)
        if date_col is None or price_col is None:
            raise ValueError("bitcoin.csv must have a Date and Price/Close column.")
        df = df[[date_col, price_col]].rename(columns={date_col: "Date", price_col: "Price"})
    else:
        print("bitcoin.csv not found. Downloading BTC-USD daily history with yfinance...")
        import yfinance as yf
        hist = yf.download("BTC-USD", period="max", interval="1d", auto_adjust=False, progress=False)
        if hist.empty:
            raise RuntimeError("Download returned no data. Add bitcoin.csv beside main.py and rerun.")
        close = hist["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        df = pd.DataFrame({"Date": close.index, "Price": close.values})
        df.to_csv(path, index=False)
        print(f"Saved dataset: {path.name}")
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
    df = df.dropna(subset=["Date", "Price"]).sort_values("Date").drop_duplicates("Date").reset_index(drop=True)
    if len(df) < 250:
        raise ValueError("Need at least 250 daily observations for this feature setup.")
    return df


def make_features(df):
    """Features use only current/past prices; target is price 30 rows ahead."""
    f = pd.DataFrame(index=df.index)
    for lag in [1, 2, 3, 7, 14, 30, 60, 90]:
        f[f"price_lag_{lag}"] = df["Price"].shift(lag)
    for window in [7, 14, 30, 60, 90]:
        f[f"rolling_mean_{window}"] = df["Price"].rolling(window).mean()
        f[f"rolling_std_{window}"] = df["Price"].rolling(window).std()
    f["return_7d"] = df["Price"].pct_change(7)
    f["return_30d"] = df["Price"].pct_change(30)
    f["target_30d"] = df["Price"].shift(-HORIZON)
    return f.dropna()



def main():
    warnings.filterwarnings("ignore", category=UserWarning)
    OUTPUT_DIR.mkdir(exist_ok=True)
    data = load_data()
    featured = make_features(data)
    X = featured.drop(columns="target_30d")
    y = featured["target_30d"]
    dates = data.loc[featured.index, "Date"].reset_index(drop=True)

    # Chronological holdout; CV uses past folds to predict later folds.
    split = int(len(featured) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    test_dates = dates.iloc[split:].reset_index(drop=True)

    pipe = Pipeline([("scaler", StandardScaler()), ("svr", SVR(kernel="rbf"))])
    grid = {
        "svr__C": [10, 100, 1000],
        "svr__gamma": ["scale", 0.001, 0.01, 0.1],
        "svr__epsilon": [100, 500, 1000],
    }
    cv = TimeSeriesSplit(n_splits=4)
    search = GridSearchCV(pipe, grid, cv=cv, scoring="neg_mean_absolute_error", n_jobs=-1)
    search.fit(X_train, y_train)
    model = search.best_estimator_
    pred = model.predict(X_test)
    r2 = r2_score(y_test, pred)
    mae = mean_absolute_error(y_test, pred)

    best = {k.replace("svr__", ""): v for k, v in search.best_params_.items()}
    print("\n=== Bitcoin SVR Forecasting Results (Lag Features) ===")
    print("Best parameters:", best)
    print(f"Test R²: {r2:.4f}")
    print(f"Test MAE: ${mae:,.2f}")

    results = pd.DataFrame({"Date": test_dates, "Actual_Price_30d_Ahead": y_test.to_numpy(),
                           "Predicted_Price_30d_Ahead": pred})
    results.to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)
    pd.DataFrame([{"R2": r2, "MAE_USD": mae, **best}]).to_csv(OUTPUT_DIR / "metrics.csv", index=False)


    plt.figure(figsize=(12, 6))
    plt.plot(results["Date"], results["Actual_Price_30d_Ahead"], label="Actual target price")
    plt.plot(results["Date"], results["Predicted_Price_30d_Ahead"], "--", label="SVR prediction")
    plt.title("Bitcoin 30-Day-Ahead Prediction: Test Set")
    plt.xlabel("Forecast origin date")
    plt.ylabel("Price (USD)")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "actual_vs_predicted.png", dpi=160)
    plt.close()

    # Forecast a single target: the price 30 days after the final observation.
    latest_row = make_features(data).drop(columns="target_30d").iloc[[-1]]
    future_price = float(model.predict(latest_row)[0])
    forecast_date = data["Date"].iloc[-1] + pd.Timedelta(days=HORIZON)
    forecast = pd.DataFrame({"Last_Observed_Date": [data["Date"].iloc[-1]],
                           "Forecast_Date": [forecast_date], "Predicted_Price_USD": [future_price]})
    forecast.to_csv(OUTPUT_DIR / "30_day_forecast.csv", index=False)

    recent = data.tail(120)
    plt.figure(figsize=(12, 6))
    plt.plot(recent["Date"], recent["Price"], label="Historical BTC price")
    plt.scatter([forecast_date], [future_price], marker="o", label="30-day-ahead forecast")
    plt.plot([data["Date"].iloc[-1], forecast_date], [data["Price"].iloc[-1], future_price], "--", label="Forecast line")
    plt.title("Bitcoin: 30-Day-Ahead Forecast")
    plt.xlabel("Date")
    plt.ylabel("Price (USD)")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "forecast_plot.png", dpi=160)
    plt.close()

    print(f"\n30-day-ahead estimate for {forecast_date.date()}: ${future_price:,.2f}")
    print(f"\nSaved outputs in: {OUTPUT_DIR}")
    print(" - metrics.csv\n - test_predictions.csv\n - 30_day_forecast.csv\n - actual_vs_predicted.png\n - forecast_plot.png")
    print("Educational model only; not financial advice.")


if __name__ == "__main__":
    main()
