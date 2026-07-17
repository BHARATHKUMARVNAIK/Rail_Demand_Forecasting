"""
Model 1: Linear Regression baseline
WHY this model, and why first: every forecasting project needs a simple,
transparent baseline. If a complex model (Prophet, XGBoost) can't beat
"a straight line + seasonal pattern fitted with ordinary least squares",
the complexity isn't earning its keep. This also becomes your "sanity check"
number to quote in an interview: "our best model beat a simple trend+seasonal
baseline by X%".

WHY scikit-learn specifically: it's the standard, well-documented library
for classical ML in Python, LinearRegression is a thin wrapper around
ordinary least squares, and its .fit()/.predict() API is the same pattern
XGBoost and most other libraries copy -- so learning it here pays off
immediately when we get to XGBoost below.
"""
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error

train = pd.read_csv("/home/claude/vline-demand-forecasting/data/processed/train_features.csv", parse_dates=["date"])
test = pd.read_csv("/home/claude/vline-demand-forecasting/data/processed/test_features.csv", parse_dates=["date"])

features = ["t", "month_sin", "month_cos"]  # trend + seasonality only, no lag needed for a linear model
X_train, y_train = train[features], train["patronage"]
X_test, y_test = test[features], test["patronage"]

model = LinearRegression()
model.fit(X_train, y_train)
preds = model.predict(X_test)

mae = mean_absolute_error(y_test, preds)
rmse = np.sqrt(mean_squared_error(y_test, preds))
mape = mean_absolute_percentage_error(y_test, preds) * 100

print("=== Linear Regression Baseline ===")
print(f"MAE:  {mae:,.0f} boardings")
print(f"RMSE: {rmse:,.0f} boardings")
print(f"MAPE: {mape:.2f}%")

results = test[["date", "patronage"]].copy()
results["prediction"] = preds
results["model"] = "linear_regression"
results.to_csv("/home/claude/vline-demand-forecasting/data/processed/preds_linear.csv", index=False)
