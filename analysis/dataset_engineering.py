"""
analysis/dataset_engineering.py
--------------------------------
Transforms the clean job-posting DataFrame into a machine-learning ready
dataset with:

  - Feature encoding (one-hot, ordinal, target encoding)
  - Feature normalisation
  - Target variable derivation (salary_tier, is_senior, etc.)
  - Train / validation split manifest
  - Saved to ML_DATASET_CSV

This dataset is suitable for:
  * Salary prediction (regression)
  * Seniority classification (multi-class)
  * Skill recommendation (multi-label)
  * Hiring trend forecasting (time series)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import CLEAN_CSV, ML_DATASET_CSV, OUTPUT_DIR
from utils.logger import get_logger

log = get_logger("dataset_eng")


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def _salary_tier(sal: float) -> str:
    if pd.isna(sal):
        return "Unknown"
    if sal < 60_000:
        return "Entry (<$60K)"
    if sal < 100_000:
        return "Mid ($60K–$100K)"
    if sal < 150_000:
        return "Senior ($100K–$150K)"
    return "Principal (>$150K)"


def _is_technical(title: str) -> int:
    kws = ["data scientist", "machine learning", "engineer", "developer",
           "quantitative", "model", "analytics"]
    return int(any(k in title.lower() for k in kws))


def _is_regulatory(skills: str) -> int:
    kws = ["ifrs 9", "basel", "stress testing", "sas", "regulatory"]
    text = str(skills).lower()
    return int(any(k in text for k in kws))


# ─────────────────────────────────────────────────────────────────────────────
# Main function
# ─────────────────────────────────────────────────────────────────────────────
def build_ml_dataset(df: pd.DataFrame = None) -> pd.DataFrame:
    if df is None:
        log.info("Loading clean data from %s", CLEAN_CSV)
        df = pd.read_csv(CLEAN_CSV, low_memory=False)

    ml = df.copy()

    # ── Target variables ──────────────────────────────────────────────────────
    ml["salary_tier"]   = ml["salary_usd_mid"].apply(_salary_tier)
    ml["is_senior"]     = (ml["role_level"].isin(["Senior", "Executive"])).astype(int)
    ml["is_remote"]     = (ml["location_region"] == "Remote").astype(int)
    ml["is_technical"]  = ml["title"].apply(_is_technical)
    ml["is_regulatory"] = ml["skills_raw"].apply(_is_regulatory)

    # ── Ordinal encode role level ─────────────────────────────────────────────
    level_order = {"Junior": 0, "Mid-Level": 1, "Senior": 2, "Executive": 3}
    ml["role_level_enc"] = ml["role_level"].map(level_order).fillna(1)

    # ── Label-encode region ───────────────────────────────────────────────────
    le_region = LabelEncoder()
    ml["region_enc"] = le_region.fit_transform(
        ml["location_region"].fillna("Other"))

    # ── Label-encode salary_tier ──────────────────────────────────────────────
    tier_order = {
        "Unknown": 0,
        "Entry (<$60K)": 1,
        "Mid ($60K–$100K)": 2,
        "Senior ($100K–$150K)": 3,
        "Principal (>$150K)": 4,
    }
    ml["salary_tier_enc"] = ml["salary_tier"].map(tier_order).fillna(0)

    # ── Normalise numeric features ────────────────────────────────────────────
    scaler = MinMaxScaler()
    for col in ["exp_years_min", "skill_count", "days_ago"]:
        if col in ml.columns:
            vals = ml[[col]].fillna(ml[col].median())
            ml[f"{col}_norm"] = scaler.fit_transform(vals)

    if "salary_usd_mid" in ml.columns:
        sal_vals = ml[["salary_usd_mid"]].fillna(ml["salary_usd_mid"].median())
        ml["salary_norm"] = scaler.fit_transform(sal_vals)

    # ── Select final feature set ──────────────────────────────────────────────
    skill_cols    = [c for c in ml.columns if c.startswith("skill_") and
                     not c.endswith("_norm")]
    feature_cols  = (
        skill_cols +
        ["role_level_enc", "region_enc",
         "exp_years_min_norm", "skill_count_norm", "days_ago_norm",
         "is_technical", "is_regulatory", "is_remote"]
    )
    target_cols   = ["salary_usd_mid", "salary_tier_enc", "is_senior", "salary_tier"]
    id_cols       = ["job_id", "title", "company", "location", "source"]
    keep_cols     = id_cols + feature_cols + target_cols
    keep_cols     = [c for c in keep_cols if c in ml.columns]

    ml_final = ml[keep_cols].copy()

    # ── Train/val split flag ──────────────────────────────────────────────────
    idx = ml_final.index.tolist()
    train_idx, val_idx = train_test_split(idx, test_size=0.2, random_state=42)
    ml_final["split"] = "train"
    ml_final.loc[val_idx, "split"] = "validation"

    ml_final.to_csv(ML_DATASET_CSV, index=False, encoding="utf-8")
    log.info(
        "ML dataset saved → %s  (%d rows, %d features, %d targets)",
        ML_DATASET_CSV, len(ml_final),
        len(feature_cols), len(target_cols)
    )

    # ── Schema summary ────────────────────────────────────────────────────────
    schema = {
        "total_rows": int(len(ml_final)),
        "feature_count": int(len(feature_cols)),
        "skill_features": int(len(skill_cols)),
        "targets": target_cols,
        "train_rows": int((ml_final["split"] == "train").sum()),
        "val_rows":   int((ml_final["split"] == "validation").sum()),
        "columns": list(ml_final.columns),
    }
    import json
    schema_path = OUTPUT_DIR / "ml_dataset_schema.json"
    schema_path.write_text(json.dumps(schema, indent=2))
    log.info("ML schema saved → %s", schema_path)

    return ml_final


if __name__ == "__main__":
    build_ml_dataset()
