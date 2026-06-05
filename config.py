"""
config.py
---------
Central configuration for the Credit Risk Job Market Intelligence System.
All constants, paths, and tunable parameters live here.
"""

import os
from pathlib import Path

# ── Directories ──────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent
DATA_DIR   = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"
LOG_DIR    = BASE_DIR / "logs"
REPORT_DIR = BASE_DIR / "reports"

for _d in (DATA_DIR, OUTPUT_DIR, LOG_DIR, REPORT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ── File Paths ────────────────────────────────────────────────────────────────
RAW_CSV        = DATA_DIR   / "raw_jobs.csv"
CLEAN_CSV      = DATA_DIR   / "clean_jobs.csv"
ML_DATASET_CSV = DATA_DIR   / "ml_ready_dataset.csv"
EDA_REPORT     = REPORT_DIR / "eda_report.html"
INSIGHTS_REPORT= REPORT_DIR / "insights_report.md"

# ── Scraper Settings ──────────────────────────────────────────────────────────
MAX_PAGES        = 5          # pages to scrape per source
REQUEST_TIMEOUT  = 15         # seconds
RETRY_ATTEMPTS   = 3
RETRY_WAIT_MIN   = 2          # seconds
RETRY_WAIT_MAX   = 6
DELAY_BETWEEN_REQUESTS = 1.5  # polite crawl delay (seconds)

# ── Search Keywords ───────────────────────────────────────────────────────────
SEARCH_KEYWORDS = [
    "credit risk analyst",
    "financial risk analyst",
    "machine learning finance",
    "data scientist banking",
    "quantitative analyst",
    "risk model developer",
]

# ── HTTP Headers pool ─────────────────────────────────────────────────────────
HEADERS_LIST = [
    {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        ),
        "Accept-Language": "en-US,en;q=0.9",
        "Accept-Encoding": "gzip, deflate, br",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Connection": "keep-alive",
    },
    {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/605.1.15 (KHTML, like Gecko) "
            "Version/16.5 Safari/605.1.15"
        ),
        "Accept-Language": "en-GB,en;q=0.9",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    },
]

# ── Skills taxonomy ──────────────────────────────────────────────────────────
FINANCIAL_SKILLS = [
    "Python", "R", "SQL", "Excel", "VBA",
    "Machine Learning", "Deep Learning", "NLP",
    "TensorFlow", "PyTorch", "Scikit-learn", "XGBoost", "LightGBM",
    "Credit Risk", "Risk Modeling", "Stress Testing", "IFRS 9", "Basel III",
    "Pandas", "NumPy", "Spark", "Hadoop", "Tableau", "Power BI",
    "Statistics", "Time Series", "Monte Carlo", "Stochastic",
    "Bloomberg", "FactSet", "SAS", "MATLAB", "Alteryx",
    "AWS", "Azure", "GCP", "Docker", "Git",
    "Looker", "Databricks", "Snowflake", "dbt",
]

# ── Logging ───────────────────────────────────────────────────────────────────
LOG_LEVEL = "DEBUG"
LOG_FILE  = LOG_DIR / "scraper.log"
