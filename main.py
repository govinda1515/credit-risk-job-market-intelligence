"""
main.py
-------
End-to-end pipeline runner for the
Credit Risk Job Market Intelligence System.

Usage
-----
  python main.py                   # full pipeline (scrape → clean → EDA → insights → ML)
  python main.py --skip-scrape     # skip scraping, use existing raw CSV
  python main.py --mock-only       # use only synthetic data (fast, offline)
"""

import argparse
import sys
import time
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from utils.logger import get_logger
from config import RAW_CSV, CLEAN_CSV

log = get_logger("main")

BANNER = """
 Credit Risk Job Market Intelligence System ── AI-Assisted Web Scraping & Analytics Pipeline ──     
"""


def run_pipeline(skip_scrape: bool = False, mock_only: bool = False) -> None:
    start = time.time()
    print(BANNER)

    # ── STEP 1: Scraping 
    if skip_scrape and RAW_CSV.exists():
        log.info("⏭  Skipping scraping – using existing %s", RAW_CSV)
        import pandas as pd
        raw_df = pd.read_csv(RAW_CSV)
    else:
        log.info("━" * 60)
        log.info("STEP 1 / 5 │ Web Scraping")
        log.info("━" * 60)
        from scraper.job_scraper import main_scraper
        raw_df = main_scraper(use_live=not mock_only)
        log.info("✓ Scraped %d raw records", len(raw_df))

    # ── STEP 2: Data Cleaning 
    log.info("━" * 60)
    log.info("STEP 2 / 5 │ Data Cleaning & Feature Engineering")
    log.info("━" * 60)
    from analysis.data_cleaner import clean_data
    clean_df = clean_data()
    log.info("✓ Clean dataset: %d rows, %d columns", *clean_df.shape)

    # ── STEP 3: EDA 
    log.info("━" * 60)
    log.info("STEP 3 / 5 │ Exploratory Data Analysis")
    log.info("━" * 60)
    from analysis.eda import run_eda
    plots = run_eda(clean_df)
    log.info("✓ Generated %d EDA visualisations", len([p for p in plots.values() if p]))

    # ── STEP 4: AI Insights 
    log.info("━" * 60)
    log.info("STEP 4 / 5 │ AI-Assisted Insights Generation")
    log.info("━" * 60)
    from analysis.ai_insights import generate_insights_report
    report = generate_insights_report(clean_df)
    log.info("✓ Insights report generated (%d chars)", len(report))

    # ── STEP 5: ML Dataset 
    log.info("━" * 60)
    log.info("STEP 5 / 5 │ ML-Ready Dataset Engineering")
    log.info("━" * 60)
    from analysis.dataset_engineering import build_ml_dataset
    ml_df = build_ml_dataset(clean_df)
    log.info("✓ ML dataset: %d rows, %d columns", *ml_df.shape)

    # ── Summary 
    elapsed = time.time() - start
    log.info("═" * 60)
    log.info("  Pipeline Complete – %.1f seconds", elapsed)
    log.info("═" * 60)
    log.info("  Outputs:")
    log.info("    Raw data    : %s", RAW_CSV)
    log.info("    Clean data  : %s", CLEAN_CSV)
    from config import ML_DATASET_CSV, OUTPUT_DIR, REPORT_DIR
    log.info("    ML dataset  : %s", ML_DATASET_CSV)
    log.info("    EDA plots   : %s/", OUTPUT_DIR)
    log.info("    Report      : %s/insights_report.md", REPORT_DIR)


def main():
    parser = argparse.ArgumentParser(
        description="Credit Risk Job Market Intelligence Pipeline"
    )
    parser.add_argument("--skip-scrape", action="store_true",
                        help="Skip scraping and use existing raw CSV")
    parser.add_argument("--mock-only", action="store_true",
                        help="Use only synthetic mock data (no network calls)")
    args = parser.parse_args()
    run_pipeline(skip_scrape=args.skip_scrape, mock_only=args.mock_only)


if __name__ == "__main__":
    main()
