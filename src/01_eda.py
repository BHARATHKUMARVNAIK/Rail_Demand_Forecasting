"""
Day 1 - Rail Network Demand Forecasting & Capacity Planning
Objective: Load V/Line regional train patronage data, clean it, and understand
its shape (trend, seasonality, anomalies) BEFORE picking a forecasting model.

Data source: Transport Victoria Open Data - "Monthly public transport
patronage by mode" (myki ticketing + patronage survey + V/Line conductor counts
for regional train/coach specifically).
"""
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import STL

RAW_PATH = "/home/claude/vline-demand-forecasting/data/raw/monthly_patronage_by_mode.csv"
PROCESSED_PATH = "/home/claude/vline-demand-forecasting/data/processed/regional_train_monthly.csv"
IMG_DIR = "/home/claude/vline-demand-forecasting/images"

# ---------- 1. Load ----------
df = pd.read_csv(RAW_PATH)

# ---------- 2. Clean ----------
# Build a proper datetime index from Year + Month
df["date"] = pd.to_datetime(dict(year=df["Year"], month=df["Month"], day=1))

# We only need the regional train column for this project (V/Line's own network)
reg = df[["date", "Regional train"]].rename(columns={"Regional train": "patronage"})
reg = reg.sort_values("date").reset_index(drop=True)

# Check for missing values
print("Missing values:\n", reg.isna().sum())
print("\nDate range:", reg["date"].min(), "to", reg["date"].max())
print("Number of months:", len(reg))

reg.to_csv(PROCESSED_PATH, index=False)
print(f"\nSaved cleaned series to {PROCESSED_PATH}")

# ---------- 3. EDA: raw trend ----------
fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(reg["date"], reg["patronage"], color="#1f5c8b", linewidth=1.8)
ax.axvspan(pd.Timestamp("2020-03-01"), pd.Timestamp("2021-11-01"),
           color="red", alpha=0.08, label="COVID disruption period")
ax.set_title("V/Line Regional Train Monthly Patronage (2018–2026)")
ax.set_ylabel("Boardings per month")
ax.set_xlabel("Date")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(f"{IMG_DIR}/01_raw_trend.png", dpi=150)
plt.close(fig)

# ---------- 4. EDA: seasonality by calendar month ----------
reg["month_name"] = reg["date"].dt.strftime("%b")
reg["year"] = reg["date"].dt.year
# Exclude the COVID-affected years (2020-2021) so seasonality isn't distorted
seasonal_normal = reg[~reg["year"].isin([2020, 2021])]
monthly_avg = seasonal_normal.groupby(reg["date"].dt.month)["patronage"].mean()

fig, ax = plt.subplots(figsize=(9, 5))
month_labels = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
ax.bar(month_labels, monthly_avg.values, color="#1f5c8b")
ax.set_title("Average Regional Train Patronage by Calendar Month\n(2018-19, 2022-25 — COVID years excluded)")
ax.set_ylabel("Average boardings")
ax.grid(alpha=0.3, axis="y")
fig.tight_layout()
fig.savefig(f"{IMG_DIR}/02_seasonality_by_month.png", dpi=150)
plt.close(fig)

# ---------- 5. STL decomposition (trend / seasonal / residual) ----------
# Use post-COVID recovery period onward for a cleaner decomposition (2022+)
clean_series = reg[reg["date"] >= "2022-01-01"].set_index("date")["patronage"]
stl = STL(clean_series, period=12, robust=True)
result = stl.fit()

fig, axes = plt.subplots(4, 1, figsize=(11, 9), sharex=True)
axes[0].plot(clean_series.index, clean_series.values, color="#1f5c8b"); axes[0].set_title("Observed")
axes[1].plot(clean_series.index, result.trend, color="#1f5c8b"); axes[1].set_title("Trend")
axes[2].plot(clean_series.index, result.seasonal, color="#1f5c8b"); axes[2].set_title("Seasonal")
axes[3].scatter(clean_series.index, result.resid, color="#1f5c8b", s=10); axes[3].set_title("Residual")
axes[3].axhline(0, color="grey", linewidth=0.8)
for a in axes: a.grid(alpha=0.3)
fig.suptitle("STL Decomposition — Regional Train Patronage (2022 onward)", y=1.0)
fig.tight_layout()
fig.savefig(f"{IMG_DIR}/03_stl_decomposition.png", dpi=150)
plt.close(fig)

# ---------- 6. Year-on-year growth (recovery trajectory) ----------
yearly_total = reg.groupby("year")["patronage"].sum()
yoy_growth = yearly_total.pct_change() * 100
print("\nYearly totals:\n", yearly_total)
print("\nYear-on-year growth %:\n", yoy_growth.round(1))

print("\nDone. Charts saved to images/ folder.")
