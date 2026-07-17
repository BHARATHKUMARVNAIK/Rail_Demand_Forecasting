"""
Day 3 - Final model training
WHY retrain here: Day 2's train/test split (25 train / 12 test) existed only
to compare models fairly. Now that XGBoost has won that comparison, we
retrain it on ALL 37 available months (train+test combined) -- holding back
12 months of real signal would only hurt a production model with nothing to
gain, since there's no more model-picking left to do.

WHY save with joblib rather than retraining inside the Streamlit app every
time it launches: separating "train once, save artifact" from "load and
serve" is standard practice -- it keeps the dashboard fast to start, and
mirrors how a real deployed forecasting system works (training pipeline and
serving app are different jobs, even if only a few seconds apart here).
"""
import pandas as pd
import numpy as np
import joblib
from xgboost import XGBRegressor

train = pd.read_csv("/home/claude/vline-demand-forecasting/data/processed/train_features.csv", parse_dates=["date"])
test = pd.read_csv("/home/claude/vline-demand-forecasting/data/processed/test_features.csv", parse_dates=["date"])
full = pd.concat([train, test]).sort_values("date").reset_index(drop=True)

features = ["t", "month_sin", "month_cos", "quarter", "lag_12"]
X, y = full[features], full["patronage"]

final_model = XGBRegressor(n_estimators=100, max_depth=3, learning_rate=0.1, random_state=42)
final_model.fit(X, y)

joblib.dump(final_model, "/home/claude/vline-demand-forecasting/models/xgboost_final.joblib")
full.to_csv("/home/claude/vline-demand-forecasting/data/processed/full_features.csv", index=False)
print(f"Trained final model on {len(full)} months ({full['date'].min().date()} to {full['date'].max().date()})")
print("Saved to models/xgboost_final.joblib")
