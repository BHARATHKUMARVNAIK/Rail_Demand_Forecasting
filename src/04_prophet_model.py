"""
Model 2: Prophet
WHY Prophet: it was built by Meta specifically for business time series
with (a) a clear trend, (b) strong yearly/weekly seasonality, and (c)
the ability to handle irregularities like holidays -- which is almost a
description of our patronage series. It fits trend and seasonality as
SEPARATE additive components (like the STL decomposition we did on Day 1),
which means the model's internals map directly onto the story we already
found in the data -- easy to explain, easy to defend in an interview.

WHY over classical ARIMA/SARIMA (statsmodels): ARIMA needs the analyst to
manually choose (p,d,q)(P,D,Q) orders and check stationarity assumptions --
more statistical overhead for a similar result on data this size. Prophet
automates trend-changepoint detection and seasonality fitting, trading a
little statistical rigor for speed and interpretability, which is the
right trade for a portfolio project on a monthly series with only ~4
years of clean history.

WHY it needs no lag features: unlike XGBoost, Prophet works directly on
(date, value) pairs and fits smooth trend/seasonal curves -- so it can use
the FULL 2022-2025 training window (37 months) instead of the 25 months
left over after creating lag_12.
"""
import pandas as pd
import numpy as np
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error

# Prophet needs the full (non-lag-reduced) series, since it doesn't need lag_12
df = pd.read_csv("/home/claude/vline-demand-forecasting/data/processed/regional_train_monthly.csv", parse_dates=["date"])
df = df[df["date"] >= "2022-01-01"].reset_index(drop=True)

train = df[df["date"] <= "2025-01-01"]
test = df[df["date"] > "2025-01-01"]

# Prophet requires columns named exactly 'ds' (date) and 'y' (value)
prophet_train = train.rename(columns={"date": "ds", "patronage": "y"})

model = Prophet(
    yearly_seasonality=True,   # we confirmed strong yearly seasonality on Day 1 - turn it on explicitly
    weekly_seasonality=False,  # monthly data has no weekly cycle to fit - would just add noise
    daily_seasonality=False,   # same reasoning
    seasonality_mode="additive"  # matches the STL decomposition we ran on Day 1 (additive, not multiplicative)
)
model.fit(prophet_train)

future = test[["date"]].rename(columns={"date": "ds"})
forecast = model.predict(future)
preds = forecast["yhat"].values

y_test = test["patronage"].values
mae = mean_absolute_error(y_test, preds)
rmse = np.sqrt(mean_squared_error(y_test, preds))
mape = mean_absolute_percentage_error(y_test, preds) * 100

print("=== Prophet ===")
print(f"MAE:  {mae:,.0f} boardings")
print(f"RMSE: {rmse:,.0f} boardings")
print(f"MAPE: {mape:.2f}%")

results = test[["date", "patronage"]].copy()
results["prediction"] = preds
results["model"] = "prophet"
results.to_csv("/home/claude/vline-demand-forecasting/data/processed/preds_prophet.csv", index=False)
