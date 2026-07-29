"""
Streamlit dashboard for the Vendor & Supply Chain Risk Auditor.

Talks to the FastAPI backend over HTTP -- same as any real client would.
Make sure the API is running first:
    uvicorn app.main:app --reload

Then run this dashboard (in a SEPARATE terminal, keep the API running):
    streamlit run app/dashboard.py
"""

import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import os

# Configurable so the same code works locally AND once deployed --
# locally it defaults to your local FastAPI server; in production, set
# API_BASE as a secret/env var pointing to your deployed Render URL.
API_BASE = os.getenv("API_BASE", "http://127.0.0.1:8000")

st.set_page_config(page_title="Vendor Risk Auditor", layout="wide")


@st.cache_data(ttl=60)  # avoid hammering the API on every widget interaction
def fetch_vendors():
    response = requests.get(f"{API_BASE}/vendors")
    response.raise_for_status()
    return pd.DataFrame(response.json())


@st.cache_data(ttl=60)
def fetch_vendor_detail(vendor_id: int):
    response = requests.get(f"{API_BASE}/vendors/{vendor_id}")
    response.raise_for_status()
    return response.json()


st.title("🔍 Vendor & Supply Chain Risk Auditor")
st.caption("Live risk scoring across real vendor shipping history, powered by XGBoost + SHAP")

try:
    df = fetch_vendors()
except requests.exceptions.ConnectionError:
    st.error("Can't reach the API. Make sure `uvicorn app.main:app --reload` is running in another terminal.")
    st.stop()

# --- Top-level alert summary ---
col1, col2, col3 = st.columns(3)
col1.metric("Total Vendors", len(df))
col2.metric("High Risk", len(df[df["risk_level"] == "high"]), delta=None)
col3.metric("Avg Health Score", f"{df['health_score'].mean():.1f}")

st.divider()

# --- Filters ---
st.subheader("Vendor Overview")
filter_col1, filter_col2, filter_col3 = st.columns(3)

with filter_col1:
    risk_filter = st.multiselect(
        "Risk level", options=["high", "medium", "low"], default=["high", "medium", "low"]
    )
with filter_col2:
    category_filter = st.multiselect(
        "Category", options=sorted(df["category"].dropna().unique()), default=[]
    )
with filter_col3:
    search = st.text_input("Search vendor name or country")

filtered = df[df["risk_level"].isin(risk_filter)]
if category_filter:
    filtered = filtered[filtered["category"].isin(category_filter)]
if search:
    mask = (
        filtered["name"].str.contains(search, case=False, na=False)
        | filtered["country"].str.contains(search, case=False, na=False)
    )
    filtered = filtered[mask]

# --- Table (already sorted riskiest-first by the API) ---
st.dataframe(
    filtered[["name", "country", "category", "health_score", "risk_level"]],
    use_container_width=True,
    hide_index=True,
)

st.divider()

# --- Vendor detail drill-down ---
st.subheader("Vendor Detail & Risk Explanation")
vendor_options = dict(zip(filtered["name"], filtered["id"]))

if vendor_options:
    selected_name = st.selectbox("Select a vendor to inspect", options=list(vendor_options.keys()))
    selected_id = vendor_options[selected_name]
    detail = fetch_vendor_detail(selected_id)

    detail_col1, detail_col2 = st.columns([1, 2])

    with detail_col1:
        st.metric("Health Score", f"{detail['health_score']:.1f} / 100")
        st.write(f"**Risk Level:** {detail['risk_level'].upper()}")
        st.write(f"**Category:** {detail['category']}")
        st.write(f"**Location:** {detail['city']}, {detail['country']}")
        st.write(f"**Total Orders:** {detail['total_orders']}")
        st.write(f"**Avg Delay:** {detail['avg_delay_days']} days")

    with detail_col2:
        top_factors = detail.get("top_factors")
        if top_factors:
            # Two possible shapes: pure SHAP values (all numeric -> bar chart)
            # or a live-adjustment summary (mixed number + text -> readable list)
            is_pure_shap = all(isinstance(v, (int, float)) for v in top_factors.values())

            if is_pure_shap:
                factors_df = pd.DataFrame(
                    list(top_factors.items()), columns=["Factor", "SHAP Impact"]
                ).sort_values("SHAP Impact")
                fig = px.bar(
                    factors_df, x="SHAP Impact", y="Factor", orientation="h",
                    title="What's driving this vendor's risk score",
                    color="SHAP Impact", color_continuous_scale=["#2ca02c", "#d62728"],
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.markdown("**Live risk breakdown**")
                if "baseline_model_score" in top_factors:
                    st.write(f"📊 Baseline model score (from historical behavior): **{top_factors['baseline_model_score']}**")
                if "weather_signal" in top_factors:
                    st.write(f"🌦️ Current weather: {top_factors['weather_signal']}")
                if "news_signal" in top_factors:
                    st.write(f"📰 Recent news: {top_factors['news_signal']}")
        else:
            st.info("No risk score computed yet for this vendor.")

    # --- Alternative vendor recommendations (only worth showing for risky vendors) ---
    if detail["risk_level"] in ("high", "medium"):
        st.markdown("#### Suggested Alternatives")
        try:
            alt_response = requests.get(f"{API_BASE}/vendors/{selected_id}/alternatives")
            alt_response.raise_for_status()
            alternatives = alt_response.json()
            if alternatives:
                alt_df = pd.DataFrame(alternatives)[["name", "country", "category", "health_score", "risk_level"]]
                st.dataframe(alt_df, use_container_width=True, hide_index=True)
            else:
                st.caption("No safer alternative found in the same category right now.")
        except requests.exceptions.RequestException:
            st.caption("Could not load alternatives (similarity data may not be computed yet).")
else:
    st.info("No vendors match the current filters.")