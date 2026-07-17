# V/Line Regional Rail Demand Forecasting

## Day 1 — Data & EDA (July 8, 2026)

**Data source:** Transport Victoria Open Data Portal — "Monthly public transport
patronage by mode" (myki ticketing + patronage survey; regional train/coach
patronage specifically sourced from V/Line conductor/driver counts).
https://opendata.transport.vic.gov.au/dataset/monthly-public-transport-patronage-by-mode

**Scope:** Regional train patronage only (V/Line's own network), Jan 2018 – Jan 2026, monthly.

**Key findings:**
- No missing values in the regional train column across 97 months
- COVID caused a ~90% patronage collapse (Apr 2020), full recovery + growth beyond by 2025
- Strong, stable seasonality: March peak, Dec/Jan trough (confirmed on COVID-excluded years)
- STL decomposition (2022+) shows trend + seasonality explain most variance; residuals are small
- YoY growth decelerating post-recovery (61% -> 38% -> 18% -> 7%), suggesting approach to a new steady state

**Files:**
- `data/raw/monthly_patronage_by_mode.csv` — raw data as downloaded
- `data/processed/regional_train_monthly.csv` — cleaned regional-train-only series
- `src/01_eda.py` — cleaning + EDA script
- `images/01_raw_trend.png`, `02_seasonality_by_month.png`, `03_stl_decomposition.png`

## Day 2 — Feature Engineering & Model Selection (July 10, 2026)

**Features engineered:** trend index (t), cyclical month encoding (sin/cos),
quarter, lag_12 (same month prior year). Post-COVID data (2022+) only, matching
Day 1's clean-regime finding. Train: 2023-01 to 2025-01 (25 mo). Test: 2025-02
to 2026-01 (12 mo).

**Models compared:**
| Model | Library | MAPE | Why chosen |
|---|---|---|---|
| Linear Regression | scikit-learn | 11.82% | Transparent baseline — complexity must beat this to earn its place |
| Prophet | prophet (Meta) | 9.00% | Built for trend + strong yearly seasonality; maps directly onto Day 1's STL decomposition |
| **XGBoost** | xgboost | **6.28%** (4.23% excl. Jan-2026, likely incomplete data) | Learns non-linear feature interactions; best test-set accuracy despite small-data caveat |

**Data quality note:** Jan 2026 actual patronage is anomalously low across
all three models' errors — consistent with the dataset's documented 2-month
reporting lag, not a genuine demand drop. Flagged rather than silently
absorbed into the error metric.

**Caveat:** 25 training rows is thin for a tree ensemble like XGBoost, which
typically wants far more data to find reliable splits. Keeping this honest
limitation visible rather than just reporting the winning MAPE.

**Files:** `src/02_feature_engineering.py` through `06_compare_models.py`,
`images/04_model_comparison.png`, `reports/model_comparison.csv`

## Day 3 — Dashboard & Scenario Simulation (July 11, 2026)

**Final model:** XGBoost retrained on all 37 available months (train+test
combined from Day 2) — the holdout split was only needed to compare models,
not for the deployed one. Saved to `models/xgboost_final.joblib`.

**Scenario simulation approach:** the ML model forecasts a *baseline* future
(what will happen if nothing changes). Scenario adjustments (population
growth, service frequency change) are applied on top via explicit
transport-planning elasticity assumptions, since this dataset has no
frequency data to fit that relationship statistically:
- Population → patronage elasticity: default 0.8 (regional rail demand
  typically grows slightly slower than raw population)
- Service frequency → patronage elasticity: default 0.4 (transport planning
  literature commonly cites 0.3–0.5 for regional/commuter rail — the
  "Mohring effect": more frequent services reduce wait time and lift
  ridership, but less than proportionally)

Both are user-adjustable in the dashboard and explicitly labelled as
assumptions, not fitted parameters — directly answers the job ad's
"testing future service scenarios."

**Dashboard:** Streamlit + Plotly (`dashboard/app.py`). Run with:
```
pip install -r requirements.txt
streamlit run dashboard/app.py
```
Features: KPI cards, interactive forecast chart (actual / baseline / scenario),
adjustable elasticity assumptions, forecast detail table, and an inline
warning about the Jan 2026 data anomaly propagating into the Jan 2027
forecast via lag_12.

**Known limitation (stated plainly):** 37 training months is thin for a tree
ensemble; scenario outputs should be read as directional, not precise.
