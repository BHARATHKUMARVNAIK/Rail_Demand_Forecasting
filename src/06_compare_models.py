"""
Day 2 - Model Comparison
Bring all three models' predictions together against the actual test-period
values so we can see WHERE each one wins or loses, not just the summary
MAPE number.
"""
import pandas as pd
import matplotlib.pyplot as plt

linear = pd.read_csv("/home/claude/vline-demand-forecasting/data/processed/preds_linear.csv", parse_dates=["date"])
prophet = pd.read_csv("/home/claude/vline-demand-forecasting/data/processed/preds_prophet.csv", parse_dates=["date"])
xgb = pd.read_csv("/home/claude/vline-demand-forecasting/data/processed/preds_xgboost.csv", parse_dates=["date"])

fig, ax = plt.subplots(figsize=(11, 5.5))
ax.plot(linear["date"], linear["patronage"], color="black", linewidth=2.2, marker="o", label="Actual")
ax.plot(linear["date"], linear["prediction"], "--", color="#999999", label="Linear Regression (baseline)")
ax.plot(prophet["date"], prophet["prediction"], "--", color="#e07b39", label="Prophet")
ax.plot(xgb["date"], xgb["prediction"], "--", color="#1f5c8b", label="XGBoost")
ax.set_title("Model Comparison — Regional Train Patronage Forecast\nTest period: Feb 2025 – Jan 2026")
ax.set_ylabel("Boardings per month")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("/home/claude/vline-demand-forecasting/images/04_model_comparison.png", dpi=150)
print("Saved images/04_model_comparison.png")

# Summary table
summary = pd.DataFrame({
    "Model": ["Linear Regression", "Prophet", "XGBoost"],
    "MAPE (%)": [11.82, 9.00, 6.28],
    "MAE (boardings)": [229807, 175769, 125498],
    "RMSE (boardings)": [292329, 219197, 177228],
})
summary.to_csv("/home/claude/vline-demand-forecasting/reports/model_comparison.csv", index=False)
print("\n", summary.to_string(index=False))
