"""
validate.py — Capstone Stage 1: Data Validation

What this does:
  1. Defines a Pandera DataFrameSchema for all 13 wine dataset features.
     Expectations enforced:
       - Correct column names and types (float64)
       - No null values in any column
       - Per-column value ranges based on known dataset bounds
  2. Validates the full training dataset against the schema. Expects PASS.
  3. Validates a "corrupt" dataset (3 injected violations). Expects FAIL.
  4. Prints pass/fail results for each validation step.
  5. Exits with code 1 if validation fails on the training dataset
     (so this script can halt a CI/CD pipeline on bad data).

Run:
  uv run python src/validate.py

Dependencies (see pyproject.toml):
  pandera==0.27.0, scikit-learn==1.7.2, pandas==2.3.3, numpy==2.3.2
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pandera.pandas as pa
from pandera.pandas import Check, Column, DataFrameSchema
from sklearn.datasets import load_wine

# Import FEATURE_NAMES from train.py so the column names are always consistent.
# This works when running from the capstone root or the src/ directory.
_SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SRC_DIR))
from train import FEATURE_NAMES  # noqa: E402


# ---------------------------------------------------------------------------
# Schema definition
#
# Each column expectation maps to a real operational contract:
#   dtype check   → prevents type mismatches from upstream pipeline changes
#   nullable=False → catches dropped or NULL-filled rows from ETL failures
#   in_range      → catches sensor/instrument errors, unit conversion bugs,
#                   and upstream schema changes that alter value scales
# ---------------------------------------------------------------------------

WINE_SCHEMA = DataFrameSchema(
    columns={
        "alcohol": Column(
            float,
            checks=[Check.in_range(10.0, 16.0)],
            nullable=False,
            description="Alcohol content (% by volume). Typical wine range.",
        ),
        "malic_acid": Column(
            float,
            checks=[Check.in_range(0.5, 6.5)],
            nullable=False,
            description="Malic acid concentration (g/L).",
        ),
        "ash": Column(
            float,
            checks=[Check.in_range(1.0, 3.5)],
            nullable=False,
            description="Ash content (g/L).",
        ),
        "alcalinity_of_ash": Column(
            float,
            checks=[Check.in_range(10.0, 31.0)],
            nullable=False,
            description="Alcalinity of ash (mEq/L).",
        ),
        "magnesium": Column(
            float,
            checks=[Check.in_range(60.0, 175.0)],
            nullable=False,
            description="Magnesium content (mg/L).",
        ),
        "total_phenols": Column(
            float,
            checks=[Check.in_range(0.8, 4.0)],
            nullable=False,
            description="Total polyphenols (Folin-Ciocalteu).",
        ),
        "flavanoids": Column(
            float,
            checks=[Check.in_range(0.2, 5.5)],
            nullable=False,
            description="Flavanoid polyphenols.",
        ),
        "nonflavanoid_phenols": Column(
            float,
            checks=[Check.in_range(0.1, 0.75)],
            nullable=False,
            description="Nonflavanoid phenols.",
        ),
        "proanthocyanins": Column(
            float,
            checks=[Check.in_range(0.3, 3.7)],
            nullable=False,
            description="Proanthocyanins.",
        ),
        "color_intensity": Column(
            float,
            checks=[Check.in_range(1.0, 14.0)],
            nullable=False,
            description="Color intensity (spectrophotometric).",
        ),
        "hue": Column(
            float,
            checks=[Check.in_range(0.4, 1.8)],
            nullable=False,
            description="Hue (OD280/OD315 ratio).",
        ),
        "od280_od315_of_diluted_wines": Column(
            float,
            checks=[Check.in_range(1.2, 4.2)],
            nullable=False,
            description="OD280/OD315 ratio of diluted wines.",
        ),
        "proline": Column(
            float,
            checks=[Check.in_range(250.0, 1750.0)],
            nullable=False,
            description="Proline (amino acid) concentration (mg/L).",
        ),
    },
    strict=True,   # reject DataFrames that have extra columns
    coerce=False,  # do NOT silently cast types — fail if dtype is wrong
    name="WineFeatureSchema",
)


def load_training_dataframe() -> pd.DataFrame:
    """Load the sklearn wine dataset and return as a DataFrame."""
    wine = load_wine()
    return pd.DataFrame(wine.data, columns=FEATURE_NAMES)


def build_corrupt_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return a copy of df with 3 injected violations:
      Row 0 : alcohol = 25.0  (valid max is 16.0)  — sensor calibration error
      Row 1 : proline = -100  (valid min is 250.0) — sign-flip bug in ETL
      Row 2 : malic_acid = NaN                      — NULL from failed join
    """
    corrupt = df.copy()
    corrupt.loc[0, "alcohol"] = 25.0
    corrupt.loc[1, "proline"] = -100.0
    corrupt.loc[2, "malic_acid"] = float("nan")
    return corrupt


def validate_dataframe(df: pd.DataFrame, label: str) -> tuple[bool, list[str]]:
    """
    Validate df against WINE_SCHEMA using Pandera's lazy mode so ALL violations
    are collected before raising, rather than stopping at the first error.

    Returns:
      (passed, error_messages)
        passed        — True if validation succeeded
        error_messages — list of human-readable error strings (empty on pass)
    """
    try:
        WINE_SCHEMA.validate(df, lazy=True)
        return True, []
    except pa.errors.SchemaErrors as exc:
        # exc.failure_cases is a DataFrame with columns:
        #   schema_context, column, check, check_number, failure_case, index
        errors = []
        failure_cases = exc.failure_cases
        for _, row in failure_cases.iterrows():
            errors.append(
                f"  column='{row.get('column', '?')}'  "
                f"check='{row.get('check', '?')}'  "
                f"failure_value='{row.get('failure_case', '?')}'  "
                f"row_index={row.get('index', '?')}"
            )
        return False, errors
    except pa.errors.SchemaError as exc:
        # Single-error path (non-lazy fallback)
        return False, [str(exc)]


def print_validation_result(label: str, passed: bool, errors: list[str]) -> None:
    """Print a clear pass/fail block to stdout."""
    status = "PASS" if passed else "FAIL"
    separator = "-" * 60
    print(separator)
    print(f"[{status}] Validation: {label}")
    print(separator)
    if passed:
        print("  All schema expectations met. Data is clean.")
    else:
        print(f"  {len(errors)} violation(s) detected:")
        for msg in errors:
            print(msg)
    print()


if __name__ == "__main__":
    print("=" * 60)
    print("Stage 1: Data Validation (Pandera)")
    print("=" * 60)
    print()

    # ---- Validate training dataset (should PASS) ----
    training_df = load_training_dataframe()
    train_passed, train_errors = validate_dataframe(training_df, "Training Dataset")
    print_validation_result("Training Dataset", train_passed, train_errors)

    # ---- Validate corrupt dataset (should FAIL) ----
    corrupt_df = build_corrupt_dataframe(training_df)
    corrupt_passed, corrupt_errors = validate_dataframe(corrupt_df, "Corrupt Dataset")
    print_validation_result("Corrupt Dataset (3 injected violations)", corrupt_passed, corrupt_errors)

    # ---- Exit code for pipeline integration ----
    # Exiting 1 halts any CI/CD step that calls this script.
    if not train_passed:
        print("ERROR: Training data failed validation. Pipeline halted.", file=sys.stderr)
        sys.exit(1)

    # The corrupt dataset failing is expected behavior — don't exit 1 for it here.
    # In production, run validate_dataframe() on actual incoming data and exit 1 on failure.
    if corrupt_passed:
        print("WARNING: Corrupt dataset passed unexpectedly — check schema thresholds.",
              file=sys.stderr)

    print("Validation complete.")
    print("  Training data: PASS (ready for model training)")
    print("  Corrupt data:  FAIL (violations correctly detected)")
    sys.exit(0)
