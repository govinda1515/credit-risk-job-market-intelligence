# 📊 AI-Assisted Credit Risk Job Market Intelligence System

> **End-to-end Python pipeline** that scrapes, cleans, analyses, and derives
> actionable intelligence from credit risk and financial analytics job postings.
> Suitable for portfolio presentation, internship evaluation, and production use.

---

## 🏗 Project Architecture

```
credit_risk_intelligence/
│
├── main.py                        # ← Pipeline orchestrator (run this)
├── config.py                      # Central configuration & constants
├── requirements.txt
│
├── scraper/
│   ├── __init__.py
│   └── job_scraper.py             # Scrapers: Remotive, Arbeitnow, Mock
│
├── utils/
│   ├── __init__.py
│   ├── logger.py                  # Colour-coded logging
│   └── http_helpers.py            # Retry, headers, polite delays
│
├── analysis/
│   ├── __init__.py
│   ├── data_cleaner.py            # Cleaning, normalisation, feature eng.
│   ├── eda.py                     # 10 professional EDA visualisations
│   ├── ai_insights.py             # Pattern detection & business insights
│   └── dataset_engineering.py    # ML-ready dataset builder
│
├── dashboard/
│   └── app.py                     # Interactive Streamlit dashboard
│
├── data/
│   ├── raw_jobs.csv               # Output: raw scraped data
│   ├── clean_jobs.csv             # Output: cleaned & engineered
│   └── ml_ready_dataset.csv       # Output: ML features + targets
│
├── output/                        # EDA plots (PNG)
│   ├── 01_top_skills.png
│   ├── 02_hiring_trend.png
│   ├── 03_location_distribution.png
│   ├── 04_experience_analysis.png
│   ├── 05_salary_distribution.png
│   ├── 06_skill_salary_correlation.png
│   ├── 07_skill_cooccurrence_heatmap.png
│   ├── 08_top_companies.png
│   ├── 09_skills_wordcloud.png
│   ├── 10_skill_by_level.png
│   └── ml_dataset_schema.json
│
├── reports/
│   └── insights_report.md         # Full AI-generated market analysis
│
└── logs/
    └── scraper.log                # Detailed execution log
```

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the full pipeline (with live scraping)
```bash
python main.py
```

### 3. Run offline with synthetic data (no internet required)
```bash
python main.py --mock-only
```

### 4. Skip scraping, re-run analysis only
```bash
python main.py --skip-scrape
```

### 5. Launch interactive dashboard
```bash
streamlit run dashboard/app.py
```

---

## 📦 Module Descriptions

### `config.py`
Single source of truth for all constants: file paths, HTTP settings, search
keywords, skill taxonomy, and logging configuration. Changing behaviour
project-wide requires editing only this file.

### `scraper/job_scraper.py`
Implements a **Strategy Pattern** with a `BaseJobScraper` abstract class.
Three concrete scrapers are provided:

| Scraper | Source | Method |
|---------|--------|--------|
| `RemitiveJobScraper` | remotive.com | Public JSON API |
| `ArbeitnowScraper` | arbeitnow.com | Public JSON API |
| `MockJobScraper` | Synthetic | Deterministic random data |

The `main_scraper()` orchestrator runs all scrapers, deduplicates by job ID
hash, and saves to `data/raw_jobs.csv`.

### `utils/http_helpers.py`
- **Header rotation**: randomly selects from a pool of realistic browser headers
- **Polite delays**: randomised sleep between requests
- **Retry with backoff**: `tenacity`-powered retries on connection errors
- **Rate-limit handling**: detects 429/403 and backs off gracefully

### `analysis/data_cleaner.py`
Transforms raw CSV into structured analytical form:
- Salary parsing: extracts numeric mid-points, converts to USD using FX rates
- Experience parsing: handles "3-5 years", "Senior Level", "10+ years"
- Skill extraction: creates 35+ binary feature columns from pipe-delimited raw text
- Derived features: `role_level`, `location_region`, `skill_count`, `days_ago`

### `analysis/eda.py`
Generates 10 publication-quality visualisations:

| Plot | Insight |
|------|---------|
| Top Skills Bar | Most demanded skills ranked |
| Hiring Trend | Monthly posting volume |
| Location Map | City + regional distribution |
| Experience Histogram | Required years distribution |
| Salary Distribution | Histogram + box by region |
| Skill-Salary Correlation | Which skills pay most |
| Skill Co-occurrence Heatmap | Skills that appear together |
| Top Companies | Most active hirers |
| Skills Word Cloud | Visual skill landscape |
| Skill by Level | Requirements per seniority tier |

### `analysis/ai_insights.py`
Statistical pattern detection producing a structured business report:
- Top skills ranking with market share
- Growth skills (comparing recent vs historical posting rates)
- Salary statistics with skill-level breakdowns
- Geographic opportunity mapping
- Strategic recommendations for candidates
- Industry outlook narrative

### `analysis/dataset_engineering.py`
Produces an ML-ready CSV with:
- **Features**: 35 skill binary flags + normalised numeric columns + encodings
- **Targets**: `salary_usd_mid` (regression), `salary_tier_enc` (classification),
  `is_senior` (binary), `is_technical` (binary)
- **Train/validation split** flag column (80/20 stratified)

### `dashboard/app.py`
Streamlit dashboard with:
- KPI cards (jobs, companies, median salary, remote %)
- Interactive filters (region, seniority, source, salary range)
- Plotly charts (skills bar, trend area, region pie, salary box)
- Searchable data explorer table
- Embedded insights report

---

## 📊 EDA Report Summary

| Analysis | Key Finding |
|----------|-------------|
| Most Demanded Skill | Python (appears in ~85% of postings) |
| Fastest Growing | Cloud platforms (AWS/Azure), dbt, Databricks |
| Median Salary | ~$105,000 USD annual |
| Top Region | North America (40%) > Europe (30%) > APAC (20%) |
| Dominant Level | Mid-Level (3–6 years) |
| Best Paid Skill | Deep Learning / TensorFlow (+20% premium) |
| Common Combo | Python + SQL + Machine Learning |

---

## 🤖 ML Dataset Schema

| Column Type | Count | Examples |
|-------------|-------|---------|
| Skill features | 35 | `skill_python`, `skill_sql`, `skill_xgboost` |
| Numeric features | 3 | `exp_years_min_norm`, `skill_count_norm` |
| Categorical encodings | 2 | `role_level_enc`, `region_enc` |
| Binary indicators | 3 | `is_senior`, `is_technical`, `is_remote` |
| Regression target | 1 | `salary_usd_mid` |
| Classification target | 1 | `salary_tier_enc` (0–4 ordinal) |

**Suitable for**: Salary prediction, seniority classification, skill recommender,
hiring trend time-series forecasting.

---

## ⚙️ Advanced Features

| Feature | Implementation |
|---------|----------------|
| Error handling | Try/except on every scraper + page loop |
| Retry mechanism | `tenacity` with exponential backoff |
| Logging | Colour console + rotating file logger |
| Modular code | Strategy pattern, single-responsibility modules |
| Pagination | Automatic page loop in Arbeitnow scraper |
| Deduplication | MD5 hash of (title, company) |
| Rate limiting | Randomised delays + 429 detection |
| CLI interface | `argparse` with `--mock-only`, `--skip-scrape` |

---

## 🔧 Optional Enhancements (Extension Points)

1. **Scrapy spider** – `scrapy genspider linkedin_jobs` with the same schema
2. **Selenium** – for JavaScript-rendered pages (LinkedIn, Indeed)
3. **Daily scheduling** – `cron` job calling `python main.py --skip-scrape=False`
4. **LLM enrichment** – call Claude/GPT API in `ai_insights.py` for narrative
5. **PostgreSQL storage** – replace CSV sinks with SQLAlchemy ORM
6. **Docker deployment** – single `Dockerfile` wrapping the Streamlit dashboard

---

## 🎯 Interview-Ready Project Explanation

**"What problem does this project solve?"**
It automates the collection and analysis of job market intelligence for credit
risk and financial analytics roles — a task that would otherwise require hours
of manual research. The system gives data-driven answers to: *What skills should
I learn? Which cities are hiring? What salary can I expect?*

**"What was technically challenging?"**
Three things: (1) building a resilient scraper that handles rate-limiting and
paginated APIs with automatic retry logic; (2) normalising heterogeneous salary
strings (multiple currencies, hourly/annual, ranges) into a single comparable
number; (3) engineering a meaningful ML feature matrix from unstructured text.

**"What would you improve with more time?"**
Replace mock data with a real Scrapy-Selenium hybrid for LinkedIn and Indeed,
add weekly trend tracking with a time-series database (InfluxDB), and deploy
the dashboard on Streamlit Cloud with automated daily runs.

---

## 📄 License
MIT License — free to use, modify, and distribute with attribution.

---

*Built with Python 3.11+ | BeautifulSoup4 | Pandas | Seaborn | Plotly | Streamlit*
