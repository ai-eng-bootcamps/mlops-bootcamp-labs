"""
drift_report.py — Capstone Stage 6: Drift Detection

What this does:
  1. Loads the sklearn wine dataset as the REFERENCE dataset (training baseline).
  2. Constructs a CURRENT (production-simulation) dataset by:
       - Adding Gaussian noise to every feature (std = 0.15 × feature_std).
       - Shifting the mean of 8 out of 13 features by +25% of their mean value.
     This reliably produces a detectable distribution shift.
  3. Runs an Evidently DataDriftPreset report comparing reference vs current.
  4. Saves the HTML report to reports/drift_report.html.
  5. Parses the report JSON to extract:
       drift_detected — True/False (dataset-level drift flag)
       drift_share    — fraction of features that individually drifted
  6. Prints summary and returns values when called as a module.

Callable as a module:
  from drift_report import run_drift_analysis
  drift_detected, drift_share = run_drift_analysis()

Run standalone:
  uv run python src/drift_report.py

Dependencies (see pyproject.toml):
  evidently==0.4.28, scikit-learn==1.7.2, pandas==2.3.3, numpy==2.3.2
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_wine

# Resolve project root from this file's location
_SRC_DIR     = Path(__file__).resolve().parent
CAPSTONE_DIR = _SRC_DIR.parent
REPORTS_DIR  = CAPSTONE_DIR / "reports"

# Import shared feature names from train.py
sys.path.insert(0, str(_SRC_DIR))
from train import FEATURE_NAMES  # noqa: E402

# ---------------------------------------------------------------------------
# Evidently imports — DataDriftPreset is the highest-level API for comparing
# two dataset distributions. It runs one statistical test per column and
# aggregates them into a dataset-level drift flag.
# ---------------------------------------------------------------------------
# Note: evidently 0.4.x legacy API (pinned for reproducibility); 0.7+ restructured
# imports to `from evidently import Report` / `from evidently.presets import DataDriftPreset`.
from evidently.metric_preset import DataDriftPreset  # noqa: E402
from evidently.report import Report  # noqa: E402

# ---------------------------------------------------------------------------
# Seed for reproducibility
# ---------------------------------------------------------------------------
RNG = np.random.default_rng(seed=42)

# Fraction of features that must drift for dataset-level drift_detected=True.
# Evidently's default threshold is 0.5 (50 %). We mirror that here so the
# printed summary is consistent with the HTML report.
DRIFT_DETECTION_THRESHOLD = 0.5

# Features that will receive a deliberate mean shift to simulate concept/data drift.
# Shifting 8 of 13 features (61.5 %) guarantees dataset_drift=True.
SHIFTED_FEATURES = [
    "alcohol",
    "malic_acid",
    "total_phenols",
    "flavanoids",
    "color_intensity",
    "hue",
    "od280_od315_of_diluted_wines",
    "proline",
]
MEAN_SHIFT_FRACTION = 0.25  # shift = 25 % of the feature's mean value


def load_reference_dataset() -> pd.DataFrame:
    """Return the full sklearn wine dataset as a DataFrame (feature columns only)."""
    wine = load_wine()
    return pd.DataFrame(wine.data, columns=FEATURE_NAMES).astype(np.float64)


def build_current_dataset(reference: pd.DataFrame) -> pd.DataFrame:
    """
    Simulate a production distribution shift from the reference dataset.

    Two operations are applied:
      1. Gaussian noise — adds realistic measurement/pipeline variance.
         Scale: 15 % of each feature's standard deviation.
      2. Mean shift     — shifts SHIFTED_FEATURES by MEAN_SHIFT_FRACTION × mean.
         This mimics sensor recalibration, upstream ETL changes, or seasonal effects.
    """
    current = reference.copy()

    # 1. Add noise
    for col in FEATURE_NAMES:
        std = reference[col].std()
        noise = RNG.normal(loc=0.0, scale=0.15 * std, size=len(reference))
        current[col] = current[col] + noise

    # 2. Apply mean shift to a subset of features
    for col in SHIFTED_FEATURES:
        mean = reference[col].mean()
        current[col] = current[col] + (MEAN_SHIFT_FRACTION * mean)

    return current


def run_drift_analysis(save_html: bool = True) -> tuple[bool, float]:
    """
    Run the full drift detection pipeline.

    Parameters
    ----------
    save_html : bool
        If True, save the HTML report to REPORTS_DIR/drift_report.html.

    Returns
    -------
    drift_detected : bool
        True if the fraction of drifted features exceeds DRIFT_DETECTION_THRESHOLD.
    drift_share : float
        Fraction of features (0.0-1.0) that individually failed the drift test.
    """
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    reference_df = load_reference_dataset()
    current_df   = build_current_dataset(reference_df)

    # Build and run the Evidently report
    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=reference_df, current_data=current_df)

    # Save HTML
    if save_html:
        html_path = REPORTS_DIR / "drift_report.html"
        report.save_html(str(html_path))

    # ---------------------------------------------------------------------------
    # Parse the report JSON result.
    #
    # report.as_dict() returns a structure like:
    #   {
    #     "metrics": [
    #       {
    #         "metric": "DatasetDriftMetric",
    #         "result": {
    #           "number_of_columns": 13,
    #           "number_of_drifted_columns": 8,
    #           "share_of_drifted_columns": 0.615,
    #           "dataset_drift": true
    #         }
    #       },
    #       { "metric": "DataDriftTable", ... },  # per-column detail
    #       ...
    #     ]
    #   }
    # ---------------------------------------------------------------------------
    result_dict    = report.as_dict()
    metrics_list   = result_dict.get("metrics", [])

    drift_detected = False
    drift_share    = 0.0

    for metric_entry in metrics_list:
        if metric_entry.get("metric") == "DatasetDriftMetric":
            res = metric_entry.get("result", {})
            # Handle both naming conventions across evidently patch versions
            drift_share = float(
                res.get("share_of_drifted_columns")
                or res.get("drift_share")
                or 0.0
            )
            # Evidently sets dataset_drift=True when drift_share > 0.5 by default
            drift_detected = bool(res.get("dataset_drift", drift_share > DRIFT_DETECTION_THRESHOLD))
            break

    return drift_detected, drift_share


if __name__ == "__main__":
    print("=" * 60)
    print("Stage 6: Drift Detection (Evidently AI)")
    print("=" * 60)
    print()
    print(f"Reference dataset : sklearn wine dataset ({len(load_reference_dataset())} samples)")
    print(f"Current dataset   : reference + noise + {int(MEAN_SHIFT_FRACTION * 100)}% mean shift")
    print(f"Shifted features  : {', '.join(SHIFTED_FEATURES)}")
    print(f"Report output     : {REPORTS_DIR / 'drift_report.html'}")
    print()
    print("Running drift analysis...")

    try:
        drift_detected, drift_share = run_drift_analysis(save_html=True)
    except Exception as exc:
        print(f"ERROR: Drift analysis failed: {exc}", file=sys.stderr)
        sys.exit(1)

    print()
    print("-" * 60)
    print(f"Drift detected    : {drift_detected}")
    print(f"Drift share       : {drift_share:.1%} of features drifted")
    print("-" * 60)
    print()

    if drift_detected:
        print("ACTION: Drift detected. Consider triggering retraining.")
        print("        See reports/drift_report.html for the full breakdown.")
    else:
        print("OK: No significant drift detected.")

    print()
    print(f"HTML report saved: {REPORTS_DIR / 'drift_report.html'}")
    sys.exit(0)
