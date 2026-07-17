"""
Day 2 - Feature Engineering
We build features that let a model learn TREND and SEASONALITY without
needing Prophet's built-in machinery -- this is what the baseline and
XGBoost models will use. Prophet needs none of this; it takes raw dates.
"""
import pandas as pd
import numpy as np

df = pd.read_csv(
    "/home/claude/vline-demand-forecasting/data/processed/regional_train_monthly.csv",
    parse_dates=["date"]
)

# Scope to the clean post-COVID regime (matches yesterday's STL analysis)
df = df[df["date"] >= "2022-01-01"].reset_index(drop=True)

# ---- Feature 1: trend index ----
# A simple integer time counter (0, 1, 2, ...). This is how a model
# "sees" the upward trend -- without it, a model has no way to know
# that patronage is growing over time, only what month/season it is.
df["t"] = np.arange(len(df))

# ---- Feature 2: calendar month, encoded cyclically ----
# We DON'T use month as a plain integer (1-12), because that implies
# December (12) and January (1) are "far apart" numerically when
# they're actually adjacent in the calendar. Sine/cosine encoding
# maps months onto a circle so the model sees Dec and Jan as neighbours.
df["month"] = df["date"].dt.month
df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

# ---- Feature 3: quarter ----
# Coarser seasonal signal, useful for tree-based models (XGBoost) which
# split on thresholds rather than smooth curves -- quarter gives it an
# easy, low-noise seasonal split point in addition to sin/cos.
df["quarter"] = df["date"].dt.quarter

# ---- Feature 4: lag_12 (same month, previous year) ----
# The single most informative feature for a strongly seasonal series:
# "what did patronage look like this same month last year". Critically,
# lag_12 for any test-set month always points at a TRAINING-set actual
# value (12 months earlier), so we can use it without needing multi-step
# recursive forecasting (where the model would have to feed its own
# earlier predictions back in as inputs -- a common trap in time series
# ML that compounds errors). We deliberately skip lag_1 for this reason.
df["lag_12"] = df["patronage"].shift(12)

# Drop the first 12 rows where lag_12 is NaN (no prior year to reference)
df_features = df.dropna(subset=["lag_12"]).reset_index(drop=True)

# ---- Train/test split ----
train = df_features[df_features["date"] <= "2025-01-01"]
test = df_features[df_features["date"] > "2025-01-01"]

print("Train period:", train["date"].min().date(), "to", train["date"].max().date(), f"({len(train)} months)")
print("Test period:", test["date"].min().date(), "to", test["date"].max().date(), f"({len(test)} months)")

train.to_csv("/home/claude/vline-demand-forecasting/data/processed/train_features.csv", index=False)
test.to_csv("/home/claude/vline-demand-forecasting/data/processed/test_features.csv", index=False)
print("\nSaved train_features.csv and test_features.csv")
print("\nFeature columns:", list(df_features.columns))
