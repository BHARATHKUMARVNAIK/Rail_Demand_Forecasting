
# V/Line Regional Rail Demand Forecasting & Scenario Simulation

An end-to-end demand forecasting system for Victoria's regional rail network, built on real Transport Victoria open data. Forecasts monthly patronage, quantifies model uncertainty, and simulates "what-if" service planning scenarios (population growth, service frequency changes) through an interactive dashboard.

**Live artifact:** Streamlit dashboard (`dashboard/app.py`) · **Best model:** XGBoost, 6.3% MAPE

---

## Business Problem

Regional rail operators need reliable passenger demand forecasts to plan timetables, allocate rolling stock, and evaluate infrastructure investment — but manual planning struggles to account for seasonality, disruption recovery, and population growth simultaneously. This project builds a forecasting and scenario-simulation system to support that kind of planning decision.

## Objectives

- Forecast monthly regional train patronage with quantified accuracy
- Identify and correctly handle structural breaks in the data (COVID-19 disruption)
- Compare multiple forecasting approaches and justify the final choice on evidence, not assumption
- Translate forecasts into a scenario-testing tool for service planning questions ("what if population grows 10%?", "what if we run more services?")

## Dataset

**Source:** [Transport Victoria Open Data Portal](https://opendata.transport.vic.gov.au/dataset/monthly-public-transport-patronage-by-mode) — *Monthly Public Transport Patronage by Mode*

- Regional train patronage, January 2018 – January 2026 (97 months)
- Sourced from myki ticketing data and V/Line conductor/driver patronage counts
- No missing values in the target series

## Project Architecture

```
Raw Data → Cleaning → EDA → Feature Engineering → Model Comparison
    → Final Model Selection → Scenario Simulation Logic → Streamlit Dashboard
```

```
vline-demand-forecasting/
├── data/
│   ├── raw/                  # Source data as downloaded
│   └── processed/            # Cleaned series, model-ready features, predictions
├── src/                      # Numbered, sequential pipeline scripts
├── models/                   # Serialized final model (joblib)
├── images/                   # EDA and evaluation charts
├── dashboard/                # Streamlit application
├── reports/                  # Model comparison outputs
└── requirements.txt
```

## Exploratory Data Analysis

STL decomposition and trend analysis revealed three findings that directly shaped every downstream decision:

| Finding | Implication |
|---|---|
| COVID-19 caused a ~90% patronage collapse (Apr 2020), with full recovery and growth beyond 2019 levels by 2025 | Pre/post-COVID regimes are structurally different — training on the full history without adjustment would corrupt the model |
| Strong, stable calendar seasonality (March peak, Dec/Jan trough), confirmed on COVID-excluded years | Seasonality is a genuine signal, not noise — worth encoding explicitly as a feature |
| Year-on-year growth decelerating post-recovery (61% → 38% → 18% → 7%) | The series is approaching a new steady state, not still in freefall or explosive recovery |

*See `images/01_raw_trend.png`, `02_seasonality_by_month.png`, `03_stl_decomposition.png`*

**Modelling decision:** Given the structural break, all downstream models are trained on the post-COVID recovery period (2023 onward) rather than the full 2018–2026 history.

## Feature Engineering

| Feature | Description | Rationale |
|---|---|---|
| `t` | Linear trend index | Captures the underlying growth trajectory |
| `month_sin`, `month_cos` | Cyclical month encoding | Represents seasonality without an artificial December→January discontinuity |
| `quarter` | Calendar quarter | Captures broader seasonal blocks (school terms, holiday periods) |
| `lag_12` | Patronage 12 months prior | Strongest seasonal predictor; used only where a real historical value exists — no recursive/self-referential forecasting |

## Model Comparison

Three models were trained and evaluated on a strict time-based holdout (train: Jan 2023–Jan 2025, test: Feb 2025–Jan 2026) to prevent look-ahead bias:

| Model | MAPE | Notes |
|---|---|---|
| Linear Regression | 11.82% | Baseline — complexity of other models must justify itself against this |
| Prophet | 9.00% | Purpose-built for trend + seasonality; results consistent with the EDA decomposition |
| **XGBoost** | **6.28%** (4.23% excl. Jan-2026 anomaly) | Best performer — captures non-linear interactions between lag, trend, and calendar features |

**Data quality finding:** January 2026 patronage is anomalously low across all three models' test errors, consistent with Transport Victoria's documented ~2-month reporting lag rather than a genuine demand drop. This was identified, quantified, and disclosed rather than silently absorbed into the headline accuracy figure.

**Model selection:** XGBoost was chosen as the production model based on holdout performance. The final model was retrained on the full 37 months of available data (train + test combined) before deployment, since the holdout split's only purpose was fair model comparison.

## Scenario Simulation

The dashboard layers explicit, transport-planning-informed elasticity assumptions on top of the ML baseline forecast, rather than trying to fit a scenario-response relationship from data that doesn't contain it:

| Assumption | Default | Basis |
|---|---|---|
| Population → patronage elasticity | 0.8 | Regional rail demand typically grows slightly slower than raw catchment population |
| Service frequency → patronage elasticity | 0.4 | Within the 0.3–0.5 range commonly cited in transport planning literature (the "Mohring effect") |

Both assumptions are exposed as adjustable controls in the dashboard and clearly labelled as planning assumptions, not statistically fitted parameters.

## Dashboard

Built with **Streamlit** (rapid, low-boilerplate deployment for analytical tools) and **Plotly** (interactive charts with hover/zoom, standard for dashboard contexts over static matplotlib).

**Features:**
- KPI cards for current and forecast patronage
- Interactive chart comparing actual, baseline forecast, and scenario-adjusted forecast
- Adjustable population growth / service frequency / elasticity sliders
- Inline data-quality warning where the Jan 2026 anomaly propagates into future forecasts via `lag_12`

```bash
pip install -r requirements.txt
streamlit run dashboard/app.py
```

## Results

- Reduced forecast error by **47%** versus a linear baseline (11.82% → 6.28% MAPE)
- Delivered a scenario-testing tool directly aligned to regional rail service-planning questions
- Identified and transparently documented a real data-quality issue affecting forecast reliability

## Limitations & Future Improvements

- **Training data size:** 37 months is thin for a tree ensemble; results should be treated as directionally reliable rather than highly precise. More historical data would be the single highest-value improvement.
- **Elasticity assumptions are not data-fitted:** the dataset contains no historical service-frequency data, so scenario responses rely on transport-planning literature rather than an empirically estimated relationship specific to this network.
- **Next steps:** incorporate station-level patronage (rather than network-wide totals) for route-specific planning; source service-frequency history to fit scenario elasticities empirically; extend forecasting horizon validation as more post-2026 data becomes available.

## Tech Stack

`Python` · `Pandas` · `NumPy` · `statsmodels` (STL) · `scikit-learn` · `Prophet` · `XGBoost` · `Streamlit` · `Plotly` · `joblib`

---

*Data source: [Transport Victoria Open Data Portal](https://opendata.transport.vic.gov.au/dataset/monthly-public-transport-patronage-by-mode), used under its open data licence.*