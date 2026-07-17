"""
Model 3: XGBoost
WHY XGBoost, and where it fits relative to the other two: it's a
gradient-boosted DECISION TREE ensemble, not a curve-fitting method like
Prophet or linear regression. It doesn't assume any functional shape for
trend or seasonality at all -- it just learns splits ("if lag_12 > X and
month_sin > Y, predict Z") from the features we hand it. That makes it
strong when relationships are non-linear or when you have several
interacting features (e.g. month AND lag AND quarter together) -- but it
is NOT naturally good at extrapolating a trend past the end of training
data, because trees can only predict values they've seen split boundaries
for. That's exactly why the "t" (time index) and "lag_12" features we
engineered on Day 2 matter so much for a tree model specifically: without
them, XGBoost has no way to know the series is trending upward at all.

WHY xgboost the library, over LightGBM/CatBoost/sklearn's GradientBoosting:
- xgboost is the most widely used and most "expected on a resume" option
  in transport/data analytics job ads (matches the tech stack in your own
  project brief).
- LightGBM is faster on very large datasets (ours is 25 training rows --
  irrelevant here) and CatBoost's main advantage is native categorical
  handling (we don't have raw categoricals, we've already encoded them).
  So xgboost's main competitors don't offer a real advantage on THIS
  dataset size and feature set -- but it's worth knowing they exist and
  why you'd reach for them on a bigger, messier dataset.

Small-data caveat we must be upfront about: 25 training rows is very
little for a tree ensemble (which usually wants hundreds+ of rows to
find reliable splits). We're keeping this model in the comparison
specifically to make that point honestly in the README/report -- a
real transport analyst needs to know when a powerful model is
*not* the right tool for the data size in front of them.
"""
import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error

train = pd.read_csv("/home/claude/vline-demand-forecasting/data/processed/train_features.csv", parse_dates=["date"])
test = pd.read_csv("/home/claude/vline-demand-forecasting/data/processed/test_features.csv", parse_dates=["date"])

features = ["t", "month_sin", "month_cos", "quarter", "lag_12"]
X_train, y_train = train[features], train["patronage"]
X_test, y_test = test[features], test["patronage"]

model = XGBRegressor(
    n_estimators=100,
    max_depth=3,       # kept shallow deliberately -- deep trees overfit fast on only 25 rows
    learning_rate=0.1,
    random_state=42
)
model.fit(X_train, y_train)
preds = model.predict(X_test)

mae = mean_absolute_error(y_test, preds)
rmse = np.sqrt(mean_squared_error(y_test, preds))
mape = mean_absolute_percentage_error(y_test, preds) * 100

print("=== XGBoost ===")
print(f"MAE:  {mae:,.0f} boardings")
print(f"RMSE: {rmse:,.0f} boardings")
print(f"MAPE: {mape:.2f}%")

print("\nFeature importances:")
for feat, imp in sorted(zip(features, model.feature_importances_), key=lambda x: -x[1]):
    print(f"  {feat}: {imp:.3f}")

results = test[["date", "patronage"]].copy()
results["prediction"] = preds
results["model"] = "xgboost"
results.to_csv("/home/claude/vline-demand-forecasting/data/processed/preds_xgboost.csv", index=False)
