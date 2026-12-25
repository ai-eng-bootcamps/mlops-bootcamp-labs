# step5_drift_and_skew.py
# requires: pandas>=2.1, numpy>=1.26, scikit-learn>=1.4

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# ----------------------------------------------------------------
# Reconstruct training and serving distributions
# (In production, serving_features would come from serving feature logs)
# ----------------------------------------------------------------
df = pd.read_csv("data/california_housing.csv", float_precision="round_trip")
df = df.rename(columns={"MedHouseVal": "median_house_value"})

FEATURES = ["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup"]
X = df[FEATURES].copy()
y = df["median_house_value"].copy()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Simulate serving data with distribution shift on MedInc (same as Step 4)
X_serving = X_test.copy()
rng = np.random.default_rng(seed=99)
high_income_mask = rng.random(len(X_serving)) < 0.4
X_serving.loc[X_serving.index[high_income_mask], "MedInc"] += 2.5

# Normalization statistics, as in Step 4: the training stats stored with the model,
# and the stats the buggy serving path recomputes from its own window
train_means   = X_train.mean()
train_stds    = X_train.std()
serving_means = X_serving.mean()
serving_stds  = X_serving.std()

# ----------------------------------------------------------------
# PSI computation, shared by 5a and 5b
# PSI measures how much a distribution has moved relative to a reference.
# PSI = sum over bins of (current_pct - reference_pct) * ln(current_pct / reference_pct)
# ----------------------------------------------------------------

def compute_psi(reference: pd.Series, current: pd.Series, n_bins: int = 10) -> float:
    """
    Compute Population Stability Index of `current` against `reference`.
    Uses decile bins derived from the reference distribution.
    Returns PSI value: < 0.1 stable, 0.1-0.2 moderate shift, > 0.2 significant shift.
    """
    # Compute bin edges from the reference distribution
    quantiles = np.linspace(0, 100, n_bins + 1)
    bin_edges = np.unique(np.percentile(reference.dropna(), quantiles))

    # Ensure at least 2 unique edges
    if len(bin_edges) < 2:
        return 0.0

    # Bin both distributions using the reference bin edges
    reference_counts, _ = np.histogram(reference.dropna(), bins=bin_edges)
    current_counts, _ = np.histogram(current.dropna(), bins=bin_edges)

    # Convert to fractions; add small epsilon to avoid log(0)
    eps = 1e-6
    reference_pct = reference_counts / (reference_counts.sum() + eps) + eps
    current_pct   = current_counts   / (current_counts.sum()   + eps) + eps

    # PSI formula
    psi = np.sum((current_pct - reference_pct) * np.log(current_pct / reference_pct))
    return float(psi)

# ================================================================
# 5a DRIFT: raw training data vs raw serving data (same pipeline, two populations)
# ================================================================
print("=" * 70)
print("5a DRIFT - FEATURE DISTRIBUTION COMPARISON: Training vs Serving (raw values)")
print("=" * 70)

for feature in FEATURES:
    train_stats   = X_train[feature].describe()
    serving_stats = X_serving[feature].describe()
    mean_diff_pct = abs(serving_stats["mean"] - train_stats["mean"]) / abs(train_stats["mean"]) * 100

    flag = " <-- SHIFTED" if mean_diff_pct > 10 else ""
    print(f"\nFeature: {feature}{flag}")
    comparison = pd.DataFrame({
        "training": train_stats,
        "serving": serving_stats,
        "abs_diff": (serving_stats - train_stats).abs()
    }).round(4)
    print(comparison.to_string())

print()
print("=" * 70)
print("5a DRIFT - POPULATION STABILITY INDEX (PSI) PER FEATURE")
print("Thresholds: <0.10 stable | 0.10-0.20 investigate | >0.20 alert")
print("=" * 70)

# TODO 1: start an empty dict named psi_results, then loop over FEATURES
# TODO 2: compute the PSI of the raw serving values against the raw training
#         values with compute_psi and store it in psi_results
# TODO 3: turn the PSI into a status: below 0.10 stable, below 0.20 a moderate
#         shift to investigate, otherwise a significant shift that alerts
# TODO 4: print the feature, its PSI to 4 decimals and the status
raise NotImplementedError("Module 3: implement drift_check - see the lab")

print()
most_shifted = max(psi_results, key=psi_results.get)
print(f"Highest PSI feature: {most_shifted} (PSI = {psi_results[most_shifted]:.4f})")
print("The raw inputs moved: this is drift. The pipeline can be fully consistent and still see it.")

# ================================================================
# 5b SKEW: the same serving rows through both transforms (same rows, two pipelines)
# ================================================================
# TODO 1: normalize the same serving rows twice: with the training statistics
#         into X_serving_correct_norm and with the serving statistics into
#         X_serving_wrong_norm
# TODO 2: print the 5b banner
# TODO 3: start an empty list named skewed_features, then loop over FEATURES
# TODO 4: compute the mean absolute difference between the two versions of the
#         feature, and the PSI of the wrong version against the correct one
# TODO 5: add the feature to skewed_features if the difference is above 1e-9,
#         then print the feature, the difference and the PSI
raise NotImplementedError("Module 3: implement skew_check - see the lab")

# ----------------------------------------------------------------
# Summary: what a production monitoring job would report
# ----------------------------------------------------------------
print()
print("=" * 70)
print("PRODUCTION DETECTION SUMMARY")
print("=" * 70)
drift_features = [f for f, psi in psi_results.items() if psi >= 0.10]
if drift_features:
    print(f"Drift (5a) on: {drift_features}")
    print("Action: confirm the population change is real, then retrain or re-baseline on recent data.")
else:
    print("Drift (5a): all features stable.")
if skewed_features:
    print(f"Skew (5b) on: {skewed_features}")
    print("Action: fix the serving path to apply the training statistics stored with the model.")
else:
    print("Skew (5b): none. Training and serving transforms agree on the same rows.")
