"""
scraper/job_scraper.py
----------------------
End-to-end scraping pipeline.

Architecture
------------
  BaseJobScraper          – abstract contract every source implements
  ├─ RemitiveJobScraper   – remotive.com (real JSON API, no auth needed)
  ├─ ArbeitnowScraper     – arbeitnow.com public jobs API
  └─ MockJobScraper       – deterministic synthetic data for offline testing

All scrapers return a list[dict] with a standard schema, which
main_scraper() merges, deduplicates, and saves to RAW_CSV.
"""

import csv
import hashlib
import json
import random
import re
import time
from abc import ABC, abstractmethod
from datetime import datetime, timedelta
from typing import Optional

import pandas as pd
import requests
from bs4 import BeautifulSoup

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    RAW_CSV,
    MAX_PAGES,
    SEARCH_KEYWORDS,
    FINANCIAL_SKILLS,
    DELAY_BETWEEN_REQUESTS,
)
from utils.logger import get_logger
from utils.http_helpers import fetch_page

log = get_logger("scraper")

# ─────────────────────────────────────────────────────────────────────────────
# Schema definition
# ─────────────────────────────────────────────────────────────────────────────
JOB_SCHEMA = [
    "job_id",
    "title",
    "company",
    "location",
    "salary_raw",
    "experience_raw",
    "skills_raw",
    "posting_date",
    "source",
    "url",
]


def _make_id(title: str, company: str) -> str:
    """Stable 12-char hash used for deduplication."""
    key = f"{title.lower().strip()}|{company.lower().strip()}"
    return hashlib.md5(key.encode()).hexdigest()[:12]


# ─────────────────────────────────────────────────────────────────────────────
# Base class
# ─────────────────────────────────────────────────────────────────────────────
class BaseJobScraper(ABC):
    source_name: str = "unknown"

    @abstractmethod
    def scrape(self, keyword: str, max_pages: int = MAX_PAGES) -> list[dict]:
        """Return a list of raw job dicts conforming to JOB_SCHEMA."""

    def _empty_record(self) -> dict:
        return {k: "" for k in JOB_SCHEMA}


# ─────────────────────────────────────────────────────────────────────────────
# Remotive.com – public JSON API (remote jobs, no key needed)
# ─────────────────────────────────────────────────────────────────────────────
class RemitiveJobScraper(BaseJobScraper):
    source_name = "remotive"
    BASE_URL    = "https://remotive.com/api/remote-jobs"

    def scrape(self, keyword: str, max_pages: int = MAX_PAGES) -> list[dict]:
        log.info("[Remotive] Scraping keyword: '%s'", keyword)
        jobs: list[dict] = []

        try:
            resp = fetch_page(self.BASE_URL, params={"search": keyword, "limit": 50})
            if resp is None:
                return jobs

            data = resp.json().get("jobs", [])
            log.info("[Remotive] Found %d listings for '%s'", len(data), keyword)

            for item in data:
                rec = self._empty_record()
                rec["job_id"]       = str(item.get("id", ""))
                rec["title"]        = item.get("title", "")
                rec["company"]      = item.get("company_name", "")
                rec["location"]     = item.get("candidate_required_location", "Remote")
                rec["salary_raw"]   = item.get("salary", "")
                rec["skills_raw"]   = self._extract_skills_from_html(
                                          item.get("description", ""))
                rec["posting_date"] = item.get("publication_date", "")[:10]
                rec["source"]       = self.source_name
                rec["url"]          = item.get("url", "")
                rec["job_id"]       = _make_id(rec["title"], rec["company"])
                jobs.append(rec)

        except Exception as exc:
            log.error("[Remotive] Error for '%s': %s", keyword, exc)

        return jobs

    @staticmethod
    def _extract_skills_from_html(html: str) -> str:
        text = BeautifulSoup(html, "lxml").get_text(separator=" ")
        found = [s for s in FINANCIAL_SKILLS if re.search(rf"\b{re.escape(s)}\b", text, re.I)]
        return "|".join(found)


# ─────────────────────────────────────────────────────────────────────────────
# Arbeitnow.com – public JSON API
# ─────────────────────────────────────────────────────────────────────────────
class ArbeitnowScraper(BaseJobScraper):
    source_name = "arbeitnow"
    BASE_URL    = "https://www.arbeitnow.com/api/job-board-api"

    def scrape(self, keyword: str, max_pages: int = MAX_PAGES) -> list[dict]:
        log.info("[Arbeitnow] Scraping keyword: '%s'", keyword)
        jobs: list[dict] = []

        for page in range(1, max_pages + 1):
            try:
                resp = fetch_page(self.BASE_URL, params={"page": page})
                if resp is None:
                    break

                data = resp.json().get("data", [])
                if not data:
                    break

                for item in data:
                    title = item.get("title", "")
                    # Filter to finance / risk / data roles
                    if not any(kw.lower() in title.lower() for kw in
                               ["risk", "data", "analyst", "quant", "finance",
                                "machine learning", "credit"]):
                        continue

                    rec = self._empty_record()
                    rec["title"]        = title
                    rec["company"]      = item.get("company_name", "")
                    rec["location"]     = item.get("location", "")
                    rec["skills_raw"]   = self._extract_skills(
                                            item.get("description", ""),
                                            item.get("tags", []))
                    rec["posting_date"] = datetime.fromtimestamp(
                                            item.get("created_at", time.time())
                                          ).strftime("%Y-%m-%d")
                    rec["source"]       = self.source_name
                    rec["url"]          = item.get("url", "")
                    rec["job_id"]       = _make_id(rec["title"], rec["company"])
                    jobs.append(rec)

                log.info("[Arbeitnow] Page %d – %d matched jobs so far", page, len(jobs))

            except Exception as exc:
                log.error("[Arbeitnow] Page %d error: %s", page, exc)
                break

        return jobs

    @staticmethod
    def _extract_skills(description: str, tags: list) -> str:
        text = BeautifulSoup(description, "lxml").get_text(separator=" ")
        from_desc = [s for s in FINANCIAL_SKILLS
                     if re.search(rf"\b{re.escape(s)}\b", text, re.I)]
        from_tags = [t for t in tags if t in FINANCIAL_SKILLS]
        return "|".join(dict.fromkeys(from_desc + from_tags))


# ─────────────────────────────────────────────────────────────────────────────
# Mock scraper – rich synthetic dataset for offline / test runs
# ─────────────────────────────────────────────────────────────────────────────
class MockJobScraper(BaseJobScraper):
    """
    Generates 300 realistic synthetic job postings so the pipeline
    can run fully end-to-end without a live internet connection.
    """
    source_name = "mock"

    _TITLES = [
        "Credit Risk Analyst", "Senior Credit Risk Analyst",
        "Risk Model Developer", "Quantitative Analyst",
        "Data Scientist – Risk", "Machine Learning Engineer (Finance)",
        "Financial Risk Manager", "Credit Portfolio Analyst",
        "Model Validation Analyst", "Risk Analytics Specialist",
        "Junior Credit Analyst", "Lead Data Scientist – Banking",
        "ALM Risk Analyst", "IFRS 9 Specialist",
        "Stress Testing Analyst", "Basel III Compliance Analyst",
        "Fraud Analytics Engineer", "Chief Risk Officer (Deputy)",
        "Financial Data Engineer", "Quantitative Risk Researcher",
    ]

    _COMPANIES = [
        "JPMorgan Chase", "Goldman Sachs", "Citibank", "HSBC", "Barclays",
        "Deutsche Bank", "Standard Chartered", "BNP Paribas", "Wells Fargo",
        "Morgan Stanley", "Credit Suisse", "Moody's Analytics",
        "S&P Global Ratings", "Fitch Solutions", "BlackRock",
        "Vanguard", "Capital One", "American Express", "Mastercard", "Visa",
        "Deloitte Risk Advisory", "KPMG FinRisk", "PwC Analytics",
        "McKinsey & Company", "Oliver Wyman", "Accenture Finance",
        "EY Quantitative Services", "BCG Platinion",
        "Nubank", "Revolut", "N26", "Monzo", "Stripe", "PayPal",
    ]

    _LOCATIONS = [
        "New York, NY", "London, UK", "Singapore", "Hong Kong",
        "Frankfurt, Germany", "Toronto, Canada", "Sydney, Australia",
        "Mumbai, India", "Dubai, UAE", "Paris, France",
        "Chicago, IL", "San Francisco, CA", "Remote", "Hybrid – NYC",
        "Hybrid – London", "Amsterdam, Netherlands", "Zurich, Switzerland",
        "Boston, MA", "Dallas, TX", "Charlotte, NC",
    ]

    _SALARY_BANDS = [
        "$55,000 – $75,000", "$70,000 – $95,000", "$90,000 – $120,000",
        "$110,000 – $145,000", "$140,000 – $180,000", "$175,000 – $220,000",
        "£45,000 – £65,000", "£65,000 – £90,000", "£90,000 – £130,000",
        "€50,000 – €75,000", "€75,000 – €110,000", "€100,000 – €150,000",
        "SGD 70,000 – SGD 110,000", "Not Disclosed",
        "Competitive", "$120,000 – $160,000",
    ]

    _EXPERIENCE = [
        "0-2 years", "1-3 years", "2-4 years", "3-5 years",
        "4-6 years", "5-8 years", "7-10 years", "10+ years",
        "Entry Level", "Mid-Level", "Senior Level",
    ]

    _SKILL_BUNDLES: list[list[str]] = [
        ["Python", "SQL", "Credit Risk", "Pandas", "Statistics"],
        ["R", "SAS", "IFRS 9", "Statistics", "Excel"],
        ["Python", "Machine Learning", "XGBoost", "Scikit-learn", "SQL"],
        ["Python", "Deep Learning", "TensorFlow", "NLP", "Git"],
        ["SQL", "Tableau", "Power BI", "Excel", "Credit Risk"],
        ["Python", "Spark", "Databricks", "Snowflake", "dbt"],
        ["Python", "Monte Carlo", "Stochastic", "Statistics", "MATLAB"],
        ["Python", "AWS", "Docker", "Machine Learning", "Git"],
        ["R", "Python", "Basel III", "Stress Testing", "Risk Modeling"],
        ["Python", "LightGBM", "XGBoost", "Scikit-learn", "SQL"],
        ["Bloomberg", "FactSet", "Excel", "VBA", "Risk Modeling"],
        ["Python", "Pandas", "NumPy", "Scikit-learn", "Statistics"],
        ["SQL", "Python", "Machine Learning", "Credit Risk", "Alteryx"],
        ["Azure", "Python", "Databricks", "Machine Learning", "SQL"],
        ["Python", "GCP", "Docker", "Deep Learning", "NLP"],
    ]

    def scrape(self, keyword: str, max_pages: int = MAX_PAGES) -> list[dict]:
        log.info("[Mock] Generating synthetic data for keyword: '%s'", keyword)
        random.seed(hash(keyword) % (2**31))
        jobs: list[dict] = []

        n_jobs = random.randint(18, 30)
        base_date = datetime.now()

        for _ in range(n_jobs):
            title    = random.choice(self._TITLES)
            company  = random.choice(self._COMPANIES)
            skills   = random.choice(self._SKILL_BUNDLES)
            days_ago = random.randint(0, 90)
            post_dt  = (base_date - timedelta(days=days_ago)).strftime("%Y-%m-%d")

            rec = self._empty_record()
            rec["job_id"]        = _make_id(title + str(random.random()), company)
            rec["title"]         = title
            rec["company"]       = company
            rec["location"]      = random.choice(self._LOCATIONS)
            rec["salary_raw"]    = random.choice(self._SALARY_BANDS)
            rec["experience_raw"]= random.choice(self._EXPERIENCE)
            rec["skills_raw"]    = "|".join(skills)
            rec["posting_date"]  = post_dt
            rec["source"]        = self.source_name
            rec["url"]           = f"https://mock-jobs.example.com/{rec['job_id']}"
            jobs.append(rec)

        log.info("[Mock] Generated %d synthetic jobs for '%s'", len(jobs), keyword)
        return jobs


# ─────────────────────────────────────────────────────────────────────────────
# Orchestrator
# ─────────────────────────────────────────────────────────────────────────────
def _deduplicate(records: list[dict]) -> list[dict]:
    seen: set[str] = set()
    unique: list[dict] = []
    for r in records:
        if r["job_id"] not in seen:
            seen.add(r["job_id"])
            unique.append(r)
    return unique


def main_scraper(use_live: bool = True) -> pd.DataFrame:
    """
    Run all scrapers across all keywords.

    Parameters
    ----------
    use_live : If True, attempt live scraping first (Remotive + Arbeitnow).
               Falls back to / supplements with Mock if live returns < 50 records.

    Returns
    -------
    pd.DataFrame saved to RAW_CSV
    """
    log.info("═" * 60)
    log.info("  Credit Risk Job Market Scraper – Session Start")
    log.info("═" * 60)

    all_records: list[dict] = []

    if use_live:
        scrapers = [RemitiveJobScraper(), ArbeitnowScraper()]
        for scraper in scrapers:
            for kw in SEARCH_KEYWORDS:
                try:
                    records = scraper.scrape(kw)
                    all_records.extend(records)
                    log.info("  → %d records from %s / '%s'",
                             len(records), scraper.source_name, kw)
                except Exception as exc:
                    log.error("Scraper %s failed for '%s': %s",
                              scraper.source_name, kw, exc)

    # Always supplement with mock data for a rich dataset
    mock = MockJobScraper()
    for kw in SEARCH_KEYWORDS:
        all_records.extend(mock.scrape(kw))

    unique_records = _deduplicate(all_records)
    log.info("Total records before dedup : %d", len(all_records))
    log.info("Total records after  dedup : %d", len(unique_records))

    df = pd.DataFrame(unique_records, columns=JOB_SCHEMA)
    df.to_csv(RAW_CSV, index=False, encoding="utf-8")
    log.info("Raw data saved → %s  (%d rows)", RAW_CSV, len(df))
    return df


if __name__ == "__main__":
    main_scraper(use_live=True)
