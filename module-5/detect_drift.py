# detect_drift.py
# requires: evidently==0.4.28, pandas==2.3.3, numpy==2.3.2, scipy==1.16.1
# Note: evidently 0.4.x is pinned for reproducibility; 0.7+ restructured the API
# (from evidently import Report, from evidently.presets import DataDriftPreset)
# - expect different imports on current versions.
import numpy as np
import pandas as pd
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report
from scipy import stats

# Load datasets
reference_df = pd.read_csv("reference_data.csv")
current_df = pd.read_csv("current_data.csv")

print(f"Reference data: {len(reference_df)} rows")
print(f"Current data:   {len(current_df)} rows")
print()

# ── Evidently report ──────────────────────────────────────────────────────────
# DataDriftPreset runs DatasetDriftMetric + DataDriftTable automatically.
# Evidently chooses the per-column drift test using its defaults for the
# installed version, the column type, and the sample characteristics.

# TODO 1: build an Evidently Report with the DataDriftPreset and run it with
#         reference_df as the reference data and current_df as the current data
# TODO 2: save the report as drift_report.html and print the two lines that say so
# TODO 3: get the report as a dict and take its "metrics" list
# TODO 4: walk the list: keep the "result" of the DatasetDriftMetric entry as
#         dataset_summary (None if there is none) and the "drift_by_columns" of
#         the DataDriftTable entry's result as feature_details ({} if there is none)
raise NotImplementedError("Module 5: implement evidently_report - see the lab")

# Print dataset-level summary
if dataset_summary:
    total = dataset_summary.get("number_of_columns", "n/a")
    drifted = dataset_summary.get("number_of_drifted_columns", "n/a")
    share = dataset_summary.get("share_of_drifted_columns", 0)
    detected = dataset_summary.get("dataset_drift", "n/a")
    print("=" * 65)
    print("DATASET-LEVEL DRIFT SUMMARY (Evidently)")
    print("=" * 65)
    print(f"  Total features analyzed : {total}")
    print(f"  Features with drift     : {drifted}")
    print(f"  Share drifted           : {share:.0%}")
    print(f"  Dataset drift detected  : {detected}")

# Print per-feature Evidently results
if feature_details:
    print()
    print("=" * 65)
    print("PER-FEATURE DRIFT RESULTS (Evidently)")
    print("=" * 65)
    print(f"  {'Feature':<26} {'Drift Score':>12} {'Drifted?':>10}")
    print(f"  {'-' * 52}")
    for col_name, col_data in sorted(feature_details.items()):
        score = col_data.get("drift_score", 0.0)
        drifted = col_data.get("drift_detected", False)
        flag = "  <-- DRIFT" if drifted else ""
        print(f"  {col_name:<26} {score:>12.4f} {str(drifted):>10}{flag}")

# ── Supplementary: manual KS test for numerical features ─────────────────────
# This mirrors what an alerting pipeline would run independently of Evidently.
numerical_cols = ["age", "transaction_amount", "days_since_last_login", "num_transactions_30d"]

print()
print("=" * 65)
print("SUPPLEMENTARY: KOLMOGOROV-SMIRNOV TEST (scipy)")
print("Null hypothesis: reference and current drawn from same distribution")
print("p-value < 0.05 → reject null → drift detected")
print("=" * 65)
print(f"  {'Feature':<26} {'KS Statistic':>14} {'p-value':>12} {'Drift?':>8}")
print(f"  {'-' * 63}")
for col in numerical_cols:
    ks_stat, p_value = stats.ks_2samp(
        reference_df[col].dropna().values,
        current_df[col].dropna().values,
    )
    drifted = p_value < 0.05
    flag = "  YES" if drifted else "  no"
    print(f"  {col:<26} {ks_stat:>14.4f} {p_value:>12.4e}{flag}")

# ── PSI calculation for continuous features ───────────────────────────────────
def compute_psi(reference: pd.Series, current: pd.Series, n_bins: int = 10) -> float:
    """
    Population Stability Index.
    PSI < 0.10 : no significant change
    PSI 0.10-0.20 : minor shift, monitor
    PSI > 0.20 : major shift, investigate
    """
    # TODO 1: cut the combined values of both series into n_bins quantile bins,
    #         and open the first and the last bin edge to -inf and +inf
    # TODO 2: compute the share of the reference values and the share of the
    #         current values that fall in each bin
    # TODO 3: give empty bins a small floor (1e-6) so the logarithm is defined
    # TODO 4: return the sum over the bins of
    #         (current share - reference share) * ln(current share / reference share)
    raise NotImplementedError("Module 5: implement compute_psi - see the lab")


print()
print("=" * 65)
print("POPULATION STABILITY INDEX (PSI) — numerical features only")
print("PSI < 0.10: stable  |  0.10-0.20: monitor  |  > 0.20: retrain")
print("=" * 65)
print(f"  {'Feature':<26} {'PSI':>8}  {'Status':<20}")
print(f"  {'-' * 57}")
# TODO 1: for each column in numerical_cols, compute the PSI of current_df against
#         reference_df with compute_psi(), dropping missing values first
# TODO 2: set status from the PSI: below 0.10 "STABLE", below 0.20
#         "MONITOR (WARNING tier)", otherwise "RETRAIN SIGNAL (CRITICAL tier)"
# TODO 3: print one row per column: its name, the PSI to 4 decimals and the status
raise NotImplementedError("Module 5: implement psi_alert_tiers - see the lab")

print()
print("Check drift_report.html for full visual analysis.")
