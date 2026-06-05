"""
analysis/data_cleaner.py
------------------------
Transforms raw scraped CSV into a clean, analysis-ready DataFrame.

Steps
-----
1. Load raw CSV
2. Drop hard duplicates
3. Standardise salary → salary_usd_mid (numeric mid-point in USD)
4. Standardise experience → exp_years_min (integer lower bound)
5. Expand skills_raw (pipe-delimited) → individual binary columns
6. Parse and normalise posting_date
7. Engineer derived features (role_level, location_region, etc.)
8. Save to CLEAN_CSV
"""

import re
from datetime import datetime

import numpy as np
import pandas as pd

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import RAW_CSV, CLEAN_CSV, FINANCIAL_SKILLS
from utils.logger import get_logger

log = get_logger("cleaner")

# ── Salary conversion helpers ─────────────────────────────────────────────────
_CURRENCY_TO_USD = {
    "£": 1.27, "€": 1.09, "SGD": 0.74, "CAD": 0.74, "AUD": 0.66, "$": 1.0,
}


def _parse_salary(raw: str) -> float:
    """
    Extract a mid-point USD annual salary from free-text strings like:
      '$90,000 – $120,000'   →  105_000.0
      '£65,000 – £90,000'    →   97_027.5
      'Competitive'          →   nan
    """
    if not isinstance(raw, str) or not raw.strip():
        return np.nan

    raw = raw.strip()
    if raw.lower() in ("not disclosed", "competitive", ""):
        return np.nan

    # Detect currency
    factor = 1.0
    for sym, rate in _CURRENCY_TO_USD.items():
        if sym in raw:
            factor = rate
            break

    # Extract all numeric tokens
    nums = [float(n.replace(",", "")) for n in re.findall(r"[\d,]+", raw)]
    if not nums:
        return np.nan

    # If hourly (< 500) convert to annual assuming 2080 hours
    mid = np.mean(nums)
    if mid < 500:
        mid *= 2080

    return round(mid * factor, 2)


def _parse_experience(raw: str) -> int:
    """
    Extract lower-bound years from strings like '3-5 years', 'Senior Level', etc.
    """
    if not isinstance(raw, str):
        return np.nan  # type: ignore

    raw_lower = raw.lower()

    # Named levels
    level_map = {
        "entry": 0, "junior": 0,
        "mid": 3,
        "senior": 6, "lead": 8, "principal": 10, "chief": 12,
    }
    for kw, val in level_map.items():
        if kw in raw_lower:
            return val

    # Numeric range "3-5 years" → 3
    match = re.search(r"(\d+)\s*[-–]\s*\d+", raw)
    if match:
        return int(match.group(1))

    # Single number "10+ years" → 10
    match = re.search(r"(\d+)\+?", raw)
    if match:
        return int(match.group(1))

    return np.nan  # type: ignore


def _classify_level(title: str) -> str:
    """Infer seniority from job title."""
    t = title.lower()
    if any(w in t for w in ["chief", "vp", "vice president", "director", "head of"]):
        return "Executive"
    if any(w in t for w in ["senior", "lead", "principal", "staff"]):
        return "Senior"
    if any(w in t for w in ["junior", "associate", "grad", "entry", "trainee"]):
        return "Junior"
    return "Mid-Level"


def _classify_region(location: str) -> str:
    """Coarse region from free-text location."""
    loc = location.lower()
    if any(c in loc for c in ["ny", "new york", "chicago", "san francisco",
                               "boston", "dallas", "charlotte", "ca,", ", tx",
                               "charlotte", "united states", "us"]):
        return "North America"
    if any(c in loc for c in ["london", "uk", "manchester", "paris", "amsterdam",
                               "zurich", "frankfurt", "germany", "france",
                               "netherlands", "europe", "ireland"]):
        return "Europe"
    if any(c in loc for c in ["singapore", "hong kong", "mumbai", "india",
                               "dubai", "uae", "australia", "sydney",
                               "asia", "apac"]):
        return "APAC / Middle East"
    if "remote" in loc:
        return "Remote"
    return "Other"


# ── Main cleaning function ────────────────────────────────────────────────────
def clean_data(raw_csv: str = str(RAW_CSV),
               clean_csv: str = str(CLEAN_CSV)) -> pd.DataFrame:
    log.info("Loading raw data from %s", raw_csv)
    df = pd.read_csv(raw_csv, low_memory=False)
    log.info("Shape on load: %s", df.shape)

    # 1. Drop true duplicates
    before = len(df)
    df.drop_duplicates(subset=["job_id"], keep="first", inplace=True)
    log.info("Dropped %d duplicate job_ids", before - len(df))

    # 2. Fill basic missing values
    df["title"]        = df["title"].fillna("Unknown Title").str.strip()
    df["company"]      = df["company"].fillna("Unknown Company").str.strip()
    df["location"]     = df["location"].fillna("Not Specified").str.strip()
    df["salary_raw"]   = df["salary_raw"].fillna("")
    df["experience_raw"] = df["experience_raw"].fillna("")

    # 3. Salary → numeric
    df["salary_usd_mid"] = df["salary_raw"].apply(_parse_salary)
    log.info("Salary parsed – %.1f%% have numeric value",
             100 * df["salary_usd_mid"].notna().mean())

    # 4. Experience → numeric
    df["exp_years_min"] = df["experience_raw"].apply(_parse_experience)

    # 5. Posting date normalisation
    df["posting_date"] = pd.to_datetime(df["posting_date"], errors="coerce")
    df["posting_date"].fillna(pd.Timestamp.now(), inplace=True)
    df["month_year"] = df["posting_date"].dt.to_period("M").astype(str)
    df["days_ago"]   = (pd.Timestamp.now() - df["posting_date"]).dt.days.clip(lower=0)

    # 6. Skill binary columns
    for skill in FINANCIAL_SKILLS:
        col = f"skill_{skill.lower().replace(' ', '_').replace('.', '').replace('-', '_')}"
        df[col] = df["skills_raw"].str.contains(
            rf"\b{re.escape(skill)}\b", case=False, na=False
        ).astype(int)

    # 7. Derived categorical features
    df["role_level"]      = df["title"].apply(_classify_level)
    df["location_region"] = df["location"].apply(_classify_region)

    # 8. Skill count per posting
    skill_cols = [c for c in df.columns if c.startswith("skill_")]
    df["skill_count"] = df[skill_cols].sum(axis=1)

    # 9. Drop rows with no meaningful content
    df = df[df["title"].str.len() > 3].copy()

    log.info("Clean dataset shape: %s", df.shape)
    df.to_csv(clean_csv, index=False, encoding="utf-8")
    log.info("Clean data saved → %s", clean_csv)
    return df


if __name__ == "__main__":
    clean_data()
