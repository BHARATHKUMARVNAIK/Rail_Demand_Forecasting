
"""
Day 3 - Forecasting & Scenario Simulation logic
Kept separate from app.py so the "business logic" (how we forecast, how
scenarios are applied) can be tested and explained independently of the
Streamlit UI code.
"""
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# Paths relative to this file's location, NOT hardcoded to any one machine.
# This file lives in <repo_root>/src/, so repo root is one level up.
REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = REPO_ROOT / "models" / "xgboost_final.joblib"
DATA_PATH = REPO_ROOT / "data" / "processed" / "full_features.csv"


def load_model_and_data():
    model = joblib.load(MODEL_PATH)
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    return model, df


def build_future_features(df: pd.DataFrame, horizon_months: int = 12) -> pd.DataFrame:
    """
    Build features for the next `horizon_months` beyond the last known date.

    WHY this works without recursive forecasting: lag_12 for any future month
    always points at an ACTUAL historical value (12 months earlier), as long
    as horizon_months <= 12. This avoids the classic time-series ML trap of
    feeding a model's own predictions back in as inputs, which compounds
    errors the further out you forecast. That's also WHY we cap the dashboard
    at a 12-month horizon rather than letting the user ask for 24+ months.
    """
    last_date = df["date"].max()
    last_t = df["t"].max()
    future_dates = pd.date_range(last_date + pd.offsets.MonthBegin(1), periods=horizon_months, freq="MS")

    future = pd.DataFrame({"date": future_dates})
    future["t"] = np.arange(last_t + 1, last_t + 1 + horizon_months)
    future["month"] = future["date"].dt.month
    future["month_sin"] = np.sin(2 * np.pi * future["month"] / 12)
    future["month_cos"] = np.cos(2 * np.pi * future["month"] / 12)
    future["quarter"] = future["date"].dt.quarter

    # lag_12: look up patronage exactly 12 months before each future date
    lookup = df.set_index("date")["patronage"]
    future["lag_12"] = future["date"].apply(lambda d: lookup.get(d - pd.DateOffset(months=12), np.nan))

    if future["lag_12"].isna().any():
        raise ValueError("Not enough history to compute lag_12 for the requested horizon.")

    return future


def forecast_baseline(model, df, horizon_months=12):
    features = ["t", "month_sin", "month_cos", "quarter", "lag_12"]
    future = build_future_features(df, horizon_months)
    future["forecast"] = model.predict(future[features])
    return future[["date", "forecast"]]


def apply_scenario(baseline_forecast: pd.DataFrame, population_growth_pct: float,
                    frequency_change_pct: float,
                    population_elasticity: float = 0.8,
                    frequency_elasticity: float = 0.4) -> pd.DataFrame:
    """
    Apply scenario adjustments on top of the baseline ML forecast.

    WHY elasticities, and why these defaults:
    - population_elasticity=0.8: a common planning assumption is that regional
      rail demand grows SLIGHTLY SLOWER than population (not 1:1), since new
      residents don't all become rail users at the same rate as the existing
      catchment. 0.8 is a reasonable, explicitly-stated default -- the
      dashboard lets the user change it because it's an assumption, not a
      fitted parameter.
    - frequency_elasticity=0.4: transport planning literature commonly cites
      patronage elasticity to service frequency in the 0.3-0.5 range for
      regional/commuter rail (the "Mohring effect" -- more frequent services
      reduce wait time, which increases ridership, but less than
      proportionally). 0.4 sits in the middle of that range.

    Both are clearly labelled assumptions in the UI, not statistically
    derived from this dataset -- we don't have historical frequency data to
    fit that relationship, so honesty about the assumption matters more than
    false precision.
    """
    scenario = baseline_forecast.copy()
    pop_multiplier = 1 + (population_growth_pct / 100) * population_elasticity
    freq_multiplier = 1 + (frequency_change_pct / 100) * frequency_elasticity
    scenario["scenario_forecast"] = scenario["forecast"] * pop_multiplier * freq_multiplier
    return scenario


if __name__ == "__main__":
    model, df = load_model_and_data()
    baseline = forecast_baseline(model, df, horizon_months=12)
    print("Baseline 12-month forecast:")
    print(baseline.to_string(index=False))

    scenario = apply_scenario(baseline, population_growth_pct=5, frequency_change_pct=10)
    print("\nExample scenario: +5% population growth, +10% service frequency")
    print(scenario[["date", "forecast", "scenario_forecast"]].to_string(index=False))