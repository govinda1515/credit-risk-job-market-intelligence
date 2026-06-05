"""
dashboard/app.py
-----------------
Interactive Streamlit dashboard for the Credit Risk Intelligence System.

Run with:
  streamlit run dashboard/app.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from config import CLEAN_CSV, OUTPUT_DIR, REPORT_DIR

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Credit Risk Job Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #F8F9FA; }
    h1, h2, h3 { color: #1B3A5C; }
    .metric-card {
        background: white;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #1B3A5C;
        box-shadow: 0 1px 4px rgba(0,0,0,0.08);
    }
    .stSelectbox > div > div { background-color: white; }
</style>
""", unsafe_allow_html=True)


# ── Data loading ──────────────────────────────────────────────────────────────
@st.cache_data
def load_data() -> pd.DataFrame:
    if not CLEAN_CSV.exists():
        st.error(f"Clean dataset not found: {CLEAN_CSV}. Run `python main.py` first.")
        st.stop()
    df = pd.read_csv(CLEAN_CSV, low_memory=False)
    df["posting_date"] = pd.to_datetime(df["posting_date"], errors="coerce")
    return df


df = load_data()
skill_cols = [c for c in df.columns if c.startswith("skill_")]


# ── Sidebar filters ───────────────────────────────────────────────────────────
st.sidebar.image("https://via.placeholder.com/200x60/1B3A5C/ffffff?text=CR+Intelligence",
                 use_column_width=True)
st.sidebar.title("Filters")

regions   = ["All"] + sorted(df["location_region"].dropna().unique().tolist())
sel_region = st.sidebar.selectbox("Region", regions)

levels    = ["All"] + sorted(df["role_level"].dropna().unique().tolist())
sel_level = st.sidebar.selectbox("Seniority Level", levels)

sources   = ["All"] + sorted(df["source"].dropna().unique().tolist())
sel_source = st.sidebar.selectbox("Data Source", sources)

sal_range = st.sidebar.slider(
    "Salary Range (USD $K)",
    min_value=0, max_value=300,
    value=(0, 300), step=10
)

# Apply filters
mask = pd.Series([True] * len(df))
if sel_region != "All":
    mask &= df["location_region"] == sel_region
if sel_level != "All":
    mask &= df["role_level"] == sel_level
if sel_source != "All":
    mask &= df["source"] == sel_source
sal_mask = (
    (df["salary_usd_mid"].isna()) |
    ((df["salary_usd_mid"] / 1000 >= sal_range[0]) &
     (df["salary_usd_mid"] / 1000 <= sal_range[1]))
)
mask &= sal_mask

fdf = df[mask].copy()

# ── Header ────────────────────────────────────────────────────────────────────
st.title("📊 Credit Risk Job Market Intelligence System")
st.markdown(
    "**AI-assisted analytics of credit risk, financial analytics, and data science job postings**"
)
st.markdown("---")

# ── KPI row ───────────────────────────────────────────────────────────────────
k1, k2, k3, k4, k5 = st.columns(5)

sal_data = fdf["salary_usd_mid"].dropna()
sal_data = sal_data[(sal_data > 20_000) & (sal_data < 500_000)]

k1.metric("Total Jobs",          f"{len(fdf):,}")
k2.metric("Unique Companies",    f"{fdf['company'].nunique():,}")
k3.metric("Unique Locations",    f"{fdf['location'].nunique():,}")
k4.metric("Median Salary (USD)", f"${sal_data.median()/1000:.0f}K" if len(sal_data) else "N/A")
k5.metric("Remote %",           f"{(fdf['location_region']=='Remote').mean()*100:.1f}%")

st.markdown("---")

# ── Row 1: Skills + Trend ─────────────────────────────────────────────────────
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("🔧 Top In-Demand Skills")
    skill_counts = fdf[skill_cols].sum().sort_values(ascending=False).head(15)
    skill_labels = [c.replace("skill_", "").replace("_", " ").title()
                    for c in skill_counts.index]
    fig = px.bar(
        x=skill_counts.values, y=skill_labels,
        orientation="h",
        color=skill_counts.values,
        color_continuous_scale="Blues",
        labels={"x": "Job Count", "y": ""},
    )
    fig.update_layout(showlegend=False, coloraxis_showscale=False,
                      margin=dict(l=0, r=0, t=10, b=0), height=420)
    fig.update_traces(hovertemplate="%{y}: %{x} jobs")
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("📈 Monthly Hiring Trend")
    trend = (
        fdf.groupby("month_year").size()
           .reset_index(name="count")
           .sort_values("month_year")
           .tail(12)
    )
    fig2 = px.area(
        trend, x="month_year", y="count",
        color_discrete_sequence=["#1B3A5C"],
        labels={"month_year": "Month", "count": "Job Postings"},
    )
    fig2.update_layout(margin=dict(l=0, r=0, t=10, b=0), height=420)
    st.plotly_chart(fig2, use_container_width=True)

# ── Row 2: Location + Seniority ───────────────────────────────────────────────
col3, col4 = st.columns([1, 1])

with col3:
    st.subheader("🌍 Location Distribution")
    region_counts = fdf["location_region"].value_counts().reset_index()
    region_counts.columns = ["region", "count"]
    fig3 = px.pie(
        region_counts, names="region", values="count",
        color_discrete_sequence=px.colors.qualitative.Set2,
        hole=0.4,
    )
    fig3.update_layout(margin=dict(l=0, r=0, t=10, b=0), height=360)
    st.plotly_chart(fig3, use_container_width=True)

with col4:
    st.subheader("👤 Seniority Level Breakdown")
    lvl_counts = fdf["role_level"].value_counts().reset_index()
    lvl_counts.columns = ["level", "count"]
    fig4 = px.bar(
        lvl_counts, x="level", y="count",
        color="level",
        color_discrete_map={
            "Junior": "#A8C8E8",
            "Mid-Level": "#1B3A5C",
            "Senior": "#E84855",
            "Executive": "#F4AC45",
        },
        labels={"level": "Role Level", "count": "Job Postings"},
    )
    fig4.update_layout(showlegend=False,
                       margin=dict(l=0, r=0, t=10, b=0), height=360)
    st.plotly_chart(fig4, use_container_width=True)

# ── Row 3: Salary analysis ────────────────────────────────────────────────────
st.subheader("💰 Salary Analysis")
col5, col6 = st.columns([1, 1])

with col5:
    sal_df = fdf[["salary_usd_mid"]].dropna()
    sal_df = sal_df[(sal_df["salary_usd_mid"] > 20_000) &
                    (sal_df["salary_usd_mid"] < 500_000)]
    if len(sal_df) > 5:
        fig5 = px.histogram(
            sal_df, x="salary_usd_mid",
            nbins=30,
            color_discrete_sequence=["#1B3A5C"],
            labels={"salary_usd_mid": "Annual Salary (USD)"},
        )
        fig5.update_layout(margin=dict(l=0, r=0, t=10, b=0), height=320)
        st.plotly_chart(fig5, use_container_width=True)
    else:
        st.info("Not enough salary data for the current filter selection.")

with col6:
    merged = fdf[["role_level", "salary_usd_mid"]].dropna()
    merged = merged[(merged["salary_usd_mid"] > 20_000) &
                    (merged["salary_usd_mid"] < 500_000)]
    if len(merged) > 5:
        fig6 = px.box(
            merged, x="role_level", y="salary_usd_mid",
            color="role_level",
            color_discrete_map={
                "Junior": "#A8C8E8", "Mid-Level": "#1B3A5C",
                "Senior": "#E84855", "Executive": "#F4AC45",
            },
            labels={"role_level": "", "salary_usd_mid": "Annual Salary (USD)"},
            category_orders={"role_level": ["Junior","Mid-Level","Senior","Executive"]},
        )
        fig6.update_layout(showlegend=False,
                           margin=dict(l=0, r=0, t=10, b=0), height=320)
        st.plotly_chart(fig6, use_container_width=True)
    else:
        st.info("Not enough data for box plot with current filters.")

# ── Raw data table ────────────────────────────────────────────────────────────
st.markdown("---")
st.subheader("🗂 Job Postings Data Explorer")

display_cols = ["title", "company", "location", "role_level",
                "salary_usd_mid", "exp_years_min", "skills_raw",
                "posting_date", "source"]
display_cols = [c for c in display_cols if c in fdf.columns]

search = st.text_input("🔍 Search job titles or companies", "")
show_df = fdf[display_cols].copy()
if search:
    mask2 = (
        fdf["title"].str.contains(search, case=False, na=False) |
        fdf["company"].str.contains(search, case=False, na=False)
    )
    show_df = fdf.loc[mask2, display_cols]

st.dataframe(
    show_df.sort_values("posting_date", ascending=False).head(200),
    use_container_width=True,
    height=420,
)
st.caption(f"Showing {min(200, len(show_df))} of {len(show_df)} records")

# ── Insights report ───────────────────────────────────────────────────────────
st.markdown("---")
insights_path = REPORT_DIR / "insights_report.md"
if insights_path.exists():
    with st.expander("📋 View Full AI Insights Report", expanded=False):
        st.markdown(insights_path.read_text(encoding="utf-8"))
