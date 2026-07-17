
"""
V/Line Regional Train Patronage Forecast Dashboard
Run with: streamlit run app.py
"""
from pathlib import Path
import importlib.util

import streamlit as st
import pandas as pd
import plotly.graph_objects as go

# Load scenario_logic.py by exact file path rather than by module name.
# Module names starting with a digit (08_scenario_logic) aren't valid Python
# identifiers, so a plain `import` or sys.path-based import_module() is
# fragile and environment-dependent -- it happened to work locally but broke
# on deployment. spec_from_file_location sidesteps that entirely by loading
# the file directly, and REPO_ROOT is computed from this file's own location
# so it works no matter where the repo is cloned/deployed.
REPO_ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "scenario_logic", REPO_ROOT / "src" / "08_scenario_logic.py"
)
scenario_logic = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(scenario_logic)

st.set_page_config(page_title="V/Line Patronage Forecast", layout="wide")

# ---------- Load model + data (cached so it only runs once per session) ----------
@st.cache_resource
def get_model_and_data():
    return scenario_logic.load_model_and_data()

model, df = get_model_and_data()

# ---------- Header ----------
st.title("V/Line Regional Train — Demand Forecast & Scenario Simulator")
st.caption(
    "Forecasts built on Transport Victoria open patronage data (Jan 2018 – Jan 2026). "
    "Model: XGBoost, trained on post-COVID recovery period (2023 onward). Test-set accuracy: 6.3% MAPE."
)

# ---------- Sidebar: scenario controls ----------
st.sidebar.header("Scenario Simulator")
st.sidebar.markdown(
    "Adjust assumptions to test *\"what if\"* service planning scenarios — "
    "directly answering the kind of question a rail planning team asks."
)

horizon = st.sidebar.slider("Forecast horizon (months)", 3, 12, 12)
pop_growth = st.sidebar.slider("Population growth (%)", -5, 20, 0,
                                help="Assumed population growth in the regional catchment over the forecast horizon.")
freq_change = st.sidebar.slider("Service frequency change (%)", -20, 30, 0,
                                 help="e.g. +20% means running 20% more services than currently scheduled.")

with st.sidebar.expander("Elasticity assumptions (advanced)"):
    st.markdown(
        "These are **planning assumptions**, not statistically fitted from this "
        "dataset — we don't have historical service-frequency data to fit that "
        "relationship directly. Defaults are standard transport-planning "
        "rules of thumb."
    )
    pop_elasticity = st.slider("Population → patronage elasticity", 0.0, 1.5, 0.8, 0.1)
    freq_elasticity = st.slider("Service frequency → patronage elasticity", 0.0, 1.0, 0.4, 0.1)

# ---------- Forecast + scenario ----------
baseline = scenario_logic.forecast_baseline(model, df, horizon_months=horizon)
scenario = scenario_logic.apply_scenario(
    baseline, pop_growth, freq_change,
    population_elasticity=pop_elasticity, frequency_elasticity=freq_elasticity
)

# ---------- KPI row ----------
col1, col2, col3 = st.columns(3)
last_actual = df["patronage"].iloc[-1]
next_baseline = scenario["forecast"].iloc[0]
next_scenario = scenario["scenario_forecast"].iloc[0]

col1.metric("Last actual month", f"{last_actual:,.0f}", help=f"{df['date'].iloc[-1].strftime('%B %Y')}")
col2.metric("Next month — baseline forecast", f"{next_baseline:,.0f}")
col3.metric("Next month — scenario forecast", f"{next_scenario:,.0f}",
            delta=f"{(next_scenario/next_baseline - 1)*100:+.1f}%")

if df["date"].iloc[-1] == pd.Timestamp("2026-01-01"):
    st.info(
        "Note: January 2026 actual patronage appears anomalously low, consistent with "
        "Transport Victoria's documented ~2-month reporting lag rather than real demand. "
        "Any forecast 12 months ahead of an affected month (e.g. Jan 2027) inherits this "
        "via the lag_12 feature — treat that specific point with caution.",
        icon="⚠️"
    )

# ---------- Chart ----------
fig = go.Figure()
history = df[df["date"] >= "2023-01-01"]
fig.add_trace(go.Scatter(x=history["date"], y=history["patronage"], mode="lines+markers",
                          name="Actual (historical)", line=dict(color="black", width=2)))
fig.add_trace(go.Scatter(x=scenario["date"], y=scenario["forecast"], mode="lines+markers",
                          name="Baseline forecast", line=dict(color="#1f5c8b", dash="dash")))
fig.add_trace(go.Scatter(x=scenario["date"], y=scenario["scenario_forecast"], mode="lines+markers",
                          name="Scenario forecast", line=dict(color="#e07b39", dash="dash")))
fig.update_layout(
    title="Regional Train Patronage — Forecast & Scenario",
    xaxis_title="Date", yaxis_title="Monthly boardings",
    hovermode="x unified", height=500,
)
st.plotly_chart(fig, use_container_width=True)

# ---------- Table ----------
st.subheader("Forecast detail")
display_df = scenario.copy()
display_df["date"] = display_df["date"].dt.strftime("%b %Y")
display_df.columns = ["Month", "Baseline forecast", "Scenario forecast"]
st.dataframe(display_df.style.format({"Baseline forecast": "{:,.0f}", "Scenario forecast": "{:,.0f}"}),
             use_container_width=True)

st.caption(
    "Model limitation: trained on 37 months of post-COVID data — thin for a tree "
    "ensemble like XGBoost, which typically performs better with hundreds of rows. "
    "Treat scenario outputs as directional, not precise."
)