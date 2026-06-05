"""
analysis/eda.py
---------------
Exploratory Data Analysis engine.

Produces
--------
- Bar charts  : top skills, top companies, top locations
- Pie charts  : role level split, region distribution
- Histograms  : salary distribution, experience distribution
- Heatmaps    : skill co-occurrence, skill × region correlation
- Time-series : monthly job posting trend
- Word cloud  : skills
All plots saved as PNG to OUTPUT_DIR.
"""

import re
import warnings
from pathlib import Path
from itertools import combinations
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import CLEAN_CSV, OUTPUT_DIR, FINANCIAL_SKILLS
from utils.logger import get_logger

warnings.filterwarnings("ignore")
log = get_logger("eda")

# ── Consistent visual style ───────────────────────────────────────────────────
PALETTE_MAIN   = "#1B3A5C"
PALETTE_ACCENT = "#E84855"
PALETTE_SEQ    = "Blues_r"
GRID_ALPHA     = 0.3
FIG_DPI        = 150

plt.rcParams.update({
    "figure.dpi":       FIG_DPI,
    "figure.facecolor": "white",
    "axes.facecolor":   "#F8F9FA",
    "axes.grid":        True,
    "grid.alpha":       GRID_ALPHA,
    "grid.linestyle":   "--",
    "font.family":      "DejaVu Sans",
    "axes.titlesize":   14,
    "axes.labelsize":   12,
    "xtick.labelsize":  10,
    "ytick.labelsize":  10,
})


def _save(fig: plt.Figure, name: str) -> Path:
    path = OUTPUT_DIR / name
    fig.savefig(path, bbox_inches="tight", dpi=FIG_DPI)
    plt.close(fig)
    log.info("Saved plot → %s", path)
    return path


# ─────────────────────────────────────────────────────────────────────────────
# 1. Most-demanded skills
# ─────────────────────────────────────────────────────────────────────────────
def plot_top_skills(df: pd.DataFrame, top_n: int = 20) -> Path:
    skill_cols = [c for c in df.columns if c.startswith("skill_")]
    counts = df[skill_cols].sum().sort_values(ascending=False).head(top_n)
    labels = [c.replace("skill_", "").replace("_", " ").title() for c in counts.index]

    fig, ax = plt.subplots(figsize=(12, 7))
    bars = ax.barh(labels[::-1], counts.values[::-1],
                   color=sns.color_palette("Blues_r", top_n))
    ax.set_xlabel("Number of Job Postings")
    ax.set_title(f"Top {top_n} Most Demanded Skills in Credit Risk / Finance Jobs",
                 fontweight="bold", pad=12)
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))

    # Annotate bars
    for bar, val in zip(bars, counts.values[::-1]):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                str(int(val)), va="center", fontsize=9, color="#333")

    fig.tight_layout()
    return _save(fig, "01_top_skills.png")


# ─────────────────────────────────────────────────────────────────────────────
# 2. Monthly hiring trend
# ─────────────────────────────────────────────────────────────────────────────
def plot_hiring_trend(df: pd.DataFrame) -> Path:
    trend = (
        df.groupby("month_year")
          .size()
          .reset_index(name="count")
          .sort_values("month_year")
          .tail(12)   # last 12 months
    )

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.fill_between(range(len(trend)), trend["count"],
                    alpha=0.25, color=PALETTE_MAIN)
    ax.plot(range(len(trend)), trend["count"], marker="o",
            color=PALETTE_MAIN, linewidth=2.2, markersize=6)

    ax.set_xticks(range(len(trend)))
    ax.set_xticklabels(trend["month_year"], rotation=45, ha="right")
    ax.set_ylabel("Job Postings")
    ax.set_title("Monthly Job Posting Trend – Credit Risk & Financial Analytics",
                 fontweight="bold", pad=12)

    for i, v in enumerate(trend["count"]):
        ax.annotate(str(v), (i, v), textcoords="offset points",
                    xytext=(0, 7), ha="center", fontsize=9, color=PALETTE_MAIN)

    fig.tight_layout()
    return _save(fig, "02_hiring_trend.png")


# ─────────────────────────────────────────────────────────────────────────────
# 3. Location-wise distribution
# ─────────────────────────────────────────────────────────────────────────────
def plot_location_distribution(df: pd.DataFrame, top_n: int = 15) -> Path:
    top_locs = df["location"].value_counts().head(top_n)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Bar chart – cities
    axes[0].barh(top_locs.index[::-1], top_locs.values[::-1],
                 color=sns.color_palette("viridis", top_n))
    axes[0].set_xlabel("Job Count")
    axes[0].set_title(f"Top {top_n} Hiring Cities / Locations", fontweight="bold")

    # Pie – regions
    region_counts = df["location_region"].value_counts()
    colors = ["#1B3A5C", "#E84855", "#2CA58D", "#F4AC45", "#A2A2A2"]
    axes[1].pie(region_counts.values, labels=region_counts.index,
                autopct="%1.1f%%", startangle=140,
                colors=colors[:len(region_counts)],
                wedgeprops={"edgecolor": "white", "linewidth": 1.5})
    axes[1].set_title("Opportunity Distribution by Global Region", fontweight="bold")

    fig.tight_layout()
    return _save(fig, "03_location_distribution.png")


# ─────────────────────────────────────────────────────────────────────────────
# 4. Experience-level analysis
# ─────────────────────────────────────────────────────────────────────────────
def plot_experience_analysis(df: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    # Role level bar
    lvl_counts = df["role_level"].value_counts()
    axes[0].bar(lvl_counts.index, lvl_counts.values,
                color=[PALETTE_MAIN, PALETTE_ACCENT, "#2CA58D", "#F4AC45"])
    axes[0].set_title("Jobs by Role / Seniority Level", fontweight="bold")
    axes[0].set_ylabel("Count")

    # Experience histogram
    exp_data = df["exp_years_min"].dropna()
    axes[1].hist(exp_data, bins=15, color=PALETTE_MAIN, edgecolor="white",
                 linewidth=0.7, alpha=0.85)
    axes[1].axvline(exp_data.mean(), color=PALETTE_ACCENT,
                    linestyle="--", linewidth=2, label=f"Mean: {exp_data.mean():.1f} yrs")
    axes[1].set_xlabel("Minimum Experience Required (Years)")
    axes[1].set_ylabel("Frequency")
    axes[1].set_title("Distribution of Required Experience", fontweight="bold")
    axes[1].legend()

    fig.tight_layout()
    return _save(fig, "04_experience_analysis.png")


# ─────────────────────────────────────────────────────────────────────────────
# 5. Salary distribution
# ─────────────────────────────────────────────────────────────────────────────
def plot_salary_distribution(df: pd.DataFrame) -> Path:
    sal = df["salary_usd_mid"].dropna()
    sal = sal[(sal > 20_000) & (sal < 500_000)]  # sanity filter

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    # Histogram
    axes[0].hist(sal / 1000, bins=25, color=PALETTE_MAIN,
                 edgecolor="white", linewidth=0.7, alpha=0.85)
    axes[0].axvline(sal.median() / 1000, color=PALETTE_ACCENT,
                    linestyle="--", linewidth=2,
                    label=f"Median: ${sal.median()/1000:.0f}K")
    axes[0].set_xlabel("Annual Salary (USD, thousands)")
    axes[0].set_ylabel("Frequency")
    axes[0].set_title("Salary Distribution (USD, Annual Mid-Point)", fontweight="bold")
    axes[0].legend()

    # Box by region (if we have enough data)
    merged = df[["location_region", "salary_usd_mid"]].dropna()
    merged = merged[(merged["salary_usd_mid"] > 20_000) &
                    (merged["salary_usd_mid"] < 500_000)]
    if len(merged) > 10:
        order = merged.groupby("location_region")["salary_usd_mid"].median() \
                      .sort_values(ascending=False).index
        bp_data = [merged.loc[merged["location_region"] == r, "salary_usd_mid"].values / 1000
                   for r in order]
        bp = axes[1].boxplot(bp_data, patch_artist=True,
                             medianprops={"color": PALETTE_ACCENT, "linewidth": 2})
        colors = sns.color_palette("Blues", len(order))
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
        axes[1].set_xticklabels(order, rotation=25, ha="right")
        axes[1].set_ylabel("Annual Salary (USD, $K)")
        axes[1].set_title("Salary by Region", fontweight="bold")

    fig.tight_layout()
    return _save(fig, "05_salary_distribution.png")


# ─────────────────────────────────────────────────────────────────────────────
# 6. Skill × Salary correlation heatmap
# ─────────────────────────────────────────────────────────────────────────────
def plot_skill_salary_correlation(df: pd.DataFrame, top_n: int = 15) -> Path:
    skill_cols = [c for c in df.columns if c.startswith("skill_")]
    sal_df = df[skill_cols + ["salary_usd_mid"]].dropna(subset=["salary_usd_mid"])
    sal_df = sal_df[(sal_df["salary_usd_mid"] > 20_000) & (sal_df["salary_usd_mid"] < 500_000)]

    if len(sal_df) < 10:
        log.warning("Not enough salary data for heatmap – skipping")
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.text(0.5, 0.5, "Insufficient salary data",
                ha="center", va="center", transform=ax.transAxes)
        return _save(fig, "06_skill_salary_correlation.png")

    corr = sal_df.corr(numeric_only=True)["salary_usd_mid"] \
                 .drop("salary_usd_mid") \
                 .abs() \
                 .sort_values(ascending=False) \
                 .head(top_n)

    labels = [c.replace("skill_", "").replace("_", " ").title() for c in corr.index]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(labels[::-1], corr.values[::-1],
                   color=sns.color_palette("YlOrRd_r", top_n))
    ax.set_xlabel("Absolute Correlation with Salary")
    ax.set_title(f"Top {top_n} Skills Correlated with Higher Salary", fontweight="bold")

    for bar, val in zip(bars, corr.values[::-1]):
        ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=9)

    fig.tight_layout()
    return _save(fig, "06_skill_salary_correlation.png")


# ─────────────────────────────────────────────────────────────────────────────
# 7. Skill co-occurrence heatmap
# ─────────────────────────────────────────────────────────────────────────────
def plot_skill_cooccurrence(df: pd.DataFrame, top_skills: int = 12) -> Path:
    skill_cols = [c for c in df.columns if c.startswith("skill_")]
    top_cols   = df[skill_cols].sum().sort_values(ascending=False).head(top_skills).index

    co = df[top_cols].T.dot(df[top_cols]).astype(int)
    labels = [c.replace("skill_", "").replace("_", " ").title() for c in top_cols]
    co.index = co.columns = labels

    fig, ax = plt.subplots(figsize=(11, 9))
    mask = np.eye(len(co), dtype=bool)
    sns.heatmap(co, annot=True, fmt="d", cmap="Blues",
                linewidths=0.5, linecolor="#ddd",
                mask=mask, ax=ax,
                cbar_kws={"shrink": 0.75})
    ax.set_title("Skill Co-occurrence Matrix (Top Skills in Finance / Risk Jobs)",
                 fontweight="bold", pad=14)
    fig.tight_layout()
    return _save(fig, "07_skill_cooccurrence_heatmap.png")


# ─────────────────────────────────────────────────────────────────────────────
# 8. Top hiring companies
# ─────────────────────────────────────────────────────────────────────────────
def plot_top_companies(df: pd.DataFrame, top_n: int = 15) -> Path:
    counts = df["company"].value_counts().head(top_n)

    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.bar(counts.index, counts.values,
                  color=sns.color_palette("muted", top_n))
    ax.set_xticklabels(counts.index, rotation=40, ha="right")
    ax.set_ylabel("Job Postings")
    ax.set_title(f"Top {top_n} Hiring Companies – Credit Risk & Financial Analytics",
                 fontweight="bold")

    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                str(int(bar.get_height())), ha="center", fontsize=9, color="#444")

    fig.tight_layout()
    return _save(fig, "08_top_companies.png")


# ─────────────────────────────────────────────────────────────────────────────
# 9. Skills word cloud
# ─────────────────────────────────────────────────────────────────────────────
def plot_skills_wordcloud(df: pd.DataFrame) -> Path:
    try:
        from wordcloud import WordCloud
    except ImportError:
        log.warning("wordcloud not installed – skipping word cloud")
        return None

    all_skills = " ".join(
        df["skills_raw"].dropna().str.replace("|", " ").tolist()
    )

    wc = WordCloud(
        width=1200, height=600,
        background_color="white",
        colormap="Blues",
        max_words=80,
        prefer_horizontal=0.85,
    ).generate(all_skills)

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title("Skills Landscape – Credit Risk & Financial Analytics Jobs",
                 fontweight="bold", fontsize=15)
    fig.tight_layout()
    return _save(fig, "09_skills_wordcloud.png")


# ─────────────────────────────────────────────────────────────────────────────
# 10. Skill penetration by seniority
# ─────────────────────────────────────────────────────────────────────────────
def plot_skill_by_level(df: pd.DataFrame, top_skills: int = 8) -> Path:
    skill_cols = [c for c in df.columns if c.startswith("skill_")]
    top_cols   = df[skill_cols].sum().sort_values(ascending=False).head(top_skills).index
    labels     = [c.replace("skill_", "").replace("_", " ").title() for c in top_cols]

    levels = ["Junior", "Mid-Level", "Senior", "Executive"]
    data   = {
        lvl: [df[df["role_level"] == lvl][col].mean() * 100 for col in top_cols]
        for lvl in levels
        if (df["role_level"] == lvl).sum() > 0
    }

    x     = np.arange(len(labels))
    width = 0.2
    colors = [PALETTE_MAIN, "#2CA58D", PALETTE_ACCENT, "#F4AC45"]

    fig, ax = plt.subplots(figsize=(14, 6))
    for i, (lvl, vals) in enumerate(data.items()):
        ax.bar(x + i * width, vals, width, label=lvl, color=colors[i], alpha=0.85)

    ax.set_xticks(x + width * (len(data) - 1) / 2)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("% of Job Postings Requiring Skill")
    ax.set_title("Skill Requirements by Seniority Level", fontweight="bold")
    ax.legend(title="Level")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter())

    fig.tight_layout()
    return _save(fig, "10_skill_by_level.png")


# ─────────────────────────────────────────────────────────────────────────────
# Orchestrator
# ─────────────────────────────────────────────────────────────────────────────
def run_eda(df: pd.DataFrame = None) -> dict:
    """
    Run all EDA plots.

    Parameters
    ----------
    df : Optional pre-loaded DataFrame. If None, reads CLEAN_CSV.

    Returns
    -------
    dict of {plot_name: Path}
    """
    if df is None:
        log.info("Loading clean data from %s", CLEAN_CSV)
        df = pd.read_csv(CLEAN_CSV, low_memory=False)
        df["posting_date"] = pd.to_datetime(df["posting_date"], errors="coerce")

    plots: dict = {}

    log.info("Running EDA – %d rows, %d columns", *df.shape)
    plots["top_skills"]             = plot_top_skills(df)
    plots["hiring_trend"]           = plot_hiring_trend(df)
    plots["location_distribution"]  = plot_location_distribution(df)
    plots["experience_analysis"]    = plot_experience_analysis(df)
    plots["salary_distribution"]    = plot_salary_distribution(df)
    plots["skill_salary_corr"]      = plot_skill_salary_correlation(df)
    plots["skill_cooccurrence"]     = plot_skill_cooccurrence(df)
    plots["top_companies"]          = plot_top_companies(df)
    plots["skills_wordcloud"]       = plot_skills_wordcloud(df)
    plots["skill_by_level"]         = plot_skill_by_level(df)

    log.info("EDA complete – %d plots saved to %s", len(plots), OUTPUT_DIR)
    return plots


if __name__ == "__main__":
    run_eda()
