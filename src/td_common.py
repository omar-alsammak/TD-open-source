"""Shared configuration and data preparation for all analysis scripts.

Defines the treatment (within-language median split of ``debt_ratio``), the
within-language standardized continuous treatments used by DoubleML, and the
derived covariates (``lang_java``, ``project_age``).
"""
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "final_dataset_clean.csv"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

RANDOM_STATE = 42
DID_CUTOFF_YEAR = 2017   # only used to build the unused "post" column (legacy DiD design, abandoned)

# Variable roles
OUTCOME_COL  = "label"         # raw: "success" / "failure"
DATE_COL     = "first_release_date"
TREATMENT_D1 = "debt_ratio"              # continuous treatment (Layer A binary cutoff)
TREATMENT_D2 = "technical_debt_minutes"  # second continuous treatment (DoubleML)
LANGUAGE_COL = "language"
RATING_COL   = "maintainability_rating"

CONFOUNDERS = [
    "loc",
    "complexity_avg",
    "bugs_per_kloc",
    "smells_per_kloc",
    "lang_java",          # engineered below
]

TD_METRICS = [
    "technical_debt_minutes",
    "debt_ratio",
    "bugs_per_kloc",
    "smells_per_kloc",
    "complexity_avg",
]


def load_and_prepare(path: str) -> pd.DataFrame:
    """Load CSV and engineer features."""
    df = pd.read_csv(path)

    # Binary outcome
    df["outcome"] = (df[OUTCOME_COL] == "success").astype(int)

    # Language dummy
    df["lang_java"] = (df[LANGUAGE_COL] == "Java").astype(int)

    # Parse dates
    df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")
    df["project_year"] = df[DATE_COL].dt.year
    df["project_age"]  = 2024 - df["project_year"]

    # Binary treatment for PSM/Causal Forest: above WITHIN-LANGUAGE median debt_ratio = High TD.
    # Rationale: PMD (Java) and Pylint/Radon (Python) disagree systematically on violation
    # density [Lefever et al.], so a pooled cross-language median confounds language with
    # treatment almost perfectly (~90%/90% separation). Defining treatment relative to
    # same-language peers removes this measurement confound at the source.
    df["treated"]      = df.groupby("language")[TREATMENT_D1].transform(lambda s: (s > s.median()).astype(int))
    df["post"]         = (df["project_year"] >= DID_CUTOFF_YEAR).astype(int)

    # Within-language standardized continuous treatments for DoubleML (same rationale as above,
    # applied to the continuous rather than binarized version of each treatment variable).
    df["debt_ratio_z"] = df.groupby("language")[TREATMENT_D1].transform(lambda s: (s - s.mean()) / s.std())
    df["td_minutes_z"] = df.groupby("language")[TREATMENT_D2].transform(lambda s: (s - s.mean()) / s.std())

    return df
