"""Streamlit dashboard over the processed aggregates in data/processed/.

Run: streamlit run app/streamlit_app.py
If aggregates are missing, run the pipeline first:
  python -m customer_intelligence.pipeline
"""

from pathlib import Path

import polars as pl
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"

st.set_page_config(page_title="Customer Intelligence", layout="wide")
st.title("E-commerce Customer Intelligence Platform")
st.caption(
    "Which customers are at risk of churn, what revenue is at stake, "
    "and what should retention teams do next? "
    "Data: UCI Online Retail II (CC BY 4.0)."
)

if not (PROCESSED / "kpis.csv").exists():
    st.error(
        "Processed aggregates not found. Run "
        "`python -m customer_intelligence.pipeline` first."
    )
    st.stop()

kpis = pl.read_csv(PROCESSED / "kpis.csv").row(0, named=True)
monthly = pl.read_csv(PROCESSED / "monthly_revenue.csv", try_parse_dates=True)
cohorts = pl.read_csv(PROCESSED / "cohort_retention.csv", try_parse_dates=True)
segments = pl.read_csv(PROCESSED / "rfm_segments.csv")
scores = pl.read_csv(PROCESSED / "customer_scores_sample.csv")
metrics = pl.read_csv(PROCESSED / "model_metrics.csv")
concentration = pl.read_csv(PROCESSED / "revenue_concentration.csv")

cols = st.columns(5)
cols[0].metric("Revenue", f"£{kpis['revenue_gbp']:,.0f}")
cols[1].metric("Customers", f"{kpis['customers']:,}")
cols[2].metric("Orders", f"{kpis['orders']:,}")
cols[3].metric("Avg order value", f"£{kpis['avg_order_value_gbp']:,.2f}")
cols[4].metric("Repeat-buyer rate", f"{kpis['repeat_buyer_rate']:.1%}")
st.caption(
    f"Coverage: {kpis['first_date']} to {kpis['last_date']} · "
    f"{kpis['countries']} countries · purchase lines only, "
    "cancellations excluded from revenue."
)

st.subheader("Monthly revenue")
st.line_chart(monthly.to_pandas().set_index("month")["revenue"])

left, right = st.columns(2)
with left:
    st.subheader("Revenue concentration by customer decile")
    st.bar_chart(
        concentration.to_pandas().set_index("decile")["revenue_share"]
    )
    top = concentration.filter(pl.col("decile") == 1)["revenue_share"][0]
    st.write(f"The top 10% of customers drive **{top:.1%}** of revenue.")
with right:
    st.subheader("RFM segments (test snapshot)")
    st.dataframe(segments.to_pandas(), use_container_width=True)

st.subheader("Cohort retention")
pivot = (
    cohorts.filter(pl.col("month_offset") <= 12)
    .pivot(on="month_offset", index="cohort_month", values="retention_rate")
    .sort("cohort_month")
)
st.dataframe(pivot.to_pandas().set_index("cohort_month"),
             use_container_width=True)

st.subheader("Churn models (temporal test snapshot)")
st.dataframe(metrics.to_pandas(), use_container_width=True)

st.subheader("Highest revenue-at-risk customers (sample, ids hashed)")
band = st.multiselect("Risk band", ["High", "Medium", "Low"],
                      default=["High", "Medium"])
segment = st.multiselect("Segment", sorted(scores["segment"].unique().to_list()))
view = scores.filter(pl.col("risk_band").is_in(band))
if segment:
    view = view.filter(pl.col("segment").is_in(segment))
st.dataframe(view.to_pandas(), use_container_width=True)
st.caption(
    "Revenue-at-risk proxy = churn probability × historical monetary value. "
    "It prioritises outreach; it is not a causal estimate of saved revenue."
)
