# lab_full.py - Module 3 Complete Lab
# requires: pandas>=2.1, numpy>=1.26, pandera>=0.27, scikit-learn>=1.4, mlflow>=3.0, skops==0.14.0 (pinned in pyproject.toml)

import pandas as pd
import numpy as np
import pandera.pandas as pa
from pandera.pandas import Column, DataFrameSchema, Check
import mlflow
import mlflow.sklearn
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

# ================================================================
# PART 1: Load data
# ================================================================
print("\n" + "=" * 60)
print("PART 1: Loading California Housing Dataset")
print("=" * 60)

df = pd.read_csv("data/california_housing.csv", float_precision="round_trip")
df = df.rename(columns={"MedHouseVal": "median_house_value"})
print(f"Loaded {len(df)} rows, {len(df.columns)} columns.")

FEATURES = ["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup"]
TARGET = "median_house_value"

# ================================================================
# PART 2: Define Pandera schema
# ================================================================
print("\n" + "=" * 60)
print("PART 2: Define data contract (Pandera schema)")
print("=" * 60)

housing_schema = DataFrameSchema(
    columns={
        "MedInc":    Column(float, checks=[Check.greater_than(0.0), Check.less_than(20.0)], nullable=False),
        "HouseAge":  Column(float, checks=[Check.in_range(1.0, 52.0)], nullable=False),
        "AveRooms":  Column(
            float,
            checks=[
                Check.greater_than(0.5),
                Check.less_than(150.0),
                Check(lambda s: 4.0 <= s.mean() <= 7.0,
                      error="AveRooms mean outside expected range [4.0, 7.0]"),
            ],
            nullable=False,
        ),
        "AveBedrms":    Column(float, checks=[Check.greater_than(0.0), Check.less_than(35.0)], nullable=False),
        "Population":   Column(
            float,
            checks=[
                Check.greater_than(0.0),
                Check(lambda s: s.isnull().mean() < 0.01, ignore_na=False, error="Population null rate exceeds 1%"),
                Check(lambda s: s.quantile(0.99) < 40000, error="Population p99 > 40000"),
            ],
            nullable=True,
        ),
        "AveOccup":     Column(float, checks=[Check.greater_than(0.0), Check.less_than(1300.0)], nullable=False),
        "Latitude":     Column(float, checks=[Check.in_range(32.0, 42.0)], nullable=False),
        "Longitude":    Column(float, checks=[Check.in_range(-125.0, -114.0)], nullable=False),
        "median_house_value": Column(float, checks=[Check.greater_than(0.0), Check.less_than(6.0)], nullable=False),
    },
    strict=True,
    coerce=True,
)
print("Schema defined with 9 column contracts.")

# ================================================================
# PART 3: Run validation - pass and fail cases
# ================================================================
print("\n" + "=" * 60)
print("PART 3: Data Validation")
print("=" * 60)

# Case 1: Valid data
try:
    housing_schema.validate(df)
    print("Case 1 [PASS]: Clean dataset validated successfully.")
except pa.errors.SchemaError as e:
    print(f"Case 1 [UNEXPECTED FAIL]: {e}")

# Case 2: Negative MedInc (structural violation)
rng = np.random.default_rng(seed=42)
df_corrupt_1 = df.copy()
df_corrupt_1.loc[rng.choice(df_corrupt_1.index, size=50, replace=False), "MedInc"] = -1.5
try:
    housing_schema.validate(df_corrupt_1)
    print("Case 2 [UNEXPECTED PASS]")
except pa.errors.SchemaError:
    print("Case 2 [HALT]: Negative MedInc values caught — pipeline would halt here.")

# Case 3: Distributional shift (passes row-level checks, fails statistical check)
df_corrupt_2 = df.copy()
df_corrupt_2["AveRooms"] = df_corrupt_2["AveRooms"] * 0.7
try:
    housing_schema.validate(df_corrupt_2)
    print("Case 3 [UNEXPECTED PASS]")
except pa.errors.SchemaError:
    print(f"Case 3 [HALT]: AveRooms distribution shift caught (mean={df_corrupt_2['AveRooms'].mean():.2f}, expected 4.0-7.0).")

# Case 4: Null-rate violation (every null is legal on nullable Population; the aggregate rate is not)
df_corrupt_3 = df.copy()
rng = np.random.default_rng(seed=7)
null_indices = rng.choice(df_corrupt_3.index, size=int(len(df_corrupt_3) * 0.02), replace=False)
df_corrupt_3.loc[null_indices, "Population"] = np.nan
try:
    housing_schema.validate(df_corrupt_3)
    print("Case 4 [UNEXPECTED PASS]")
except pa.errors.SchemaError:
    print(f"Case 4 [HALT]: Population null rate {df_corrupt_3['Population'].isnull().mean():.2%} caught (schema tolerates nulls, gate is < 1%).")

# ================================================================
# PART 4: Train model and simulate skew
# ================================================================
print("\n" + "=" * 60)
print("PART 4: Training-Serving Skew Demonstration")
print("=" * 60)

X = df[FEATURES].copy()
y = df[TARGET].copy()
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Compute and store training normalization statistics
train_means = X_train.mean()
train_stds  = X_train.std()

# Normalize training data using training stats (correct)
X_train_norm = (X_train - train_means) / train_stds
X_test_norm  = (X_test  - train_means) / train_stds

# Train model
mlflow.set_experiment("module-3-skew-demo")
with mlflow.start_run(run_name="skew-demo-run"):
    model = GradientBoostingRegressor(n_estimators=100, max_depth=4, random_state=42)
    model.fit(X_train_norm, y_train)
    y_pred_correct = model.predict(X_test_norm)
    mae_correct = mean_absolute_error(y_test, y_pred_correct)
    mlflow.log_metric("mae_correct_normalization", mae_correct)
    mlflow.sklearn.log_model(model, name="model")

print(f"Model trained. MAE (correct normalization): {mae_correct:.4f}")

# Simulate skewed serving: MedInc shifted upward, normalization recomputed from serving data
X_serving = X_test.copy()
rng = np.random.default_rng(seed=99)   # fresh rng, same seed as the step scripts
high_income_mask = rng.random(len(X_serving)) < 0.4
X_serving.loc[X_serving.index[high_income_mask], "MedInc"] += 2.5

# Correct: shifted serving data, but normalized with the stored training stats.
# This isolates the cost of the data shift alone (drift).
X_serving_correct = (X_serving - train_means) / train_stds
y_pred_serving_correct = model.predict(X_serving_correct)
mae_correct_serving = mean_absolute_error(y_test, y_pred_serving_correct)

# Wrong: use serving-time stats instead of training stats
serving_means = X_serving.mean()
serving_stds  = X_serving.std()
X_serving_wrong = (X_serving - serving_means) / serving_stds

y_pred_skewed = model.predict(X_serving_wrong)
mae_skewed = mean_absolute_error(y_test, y_pred_skewed)
mean_abs_prediction_gap = np.mean(np.abs(y_pred_serving_correct - y_pred_skewed))

print(f"MAE (shifted serving data, correct norm):   {mae_correct_serving:.4f}")
print(f"MAE (skewed normalization):                 {mae_skewed:.4f}")
print("Decomposition of the total MAE change:")
print(f"  MAE change from data shift (drift):                           {mae_correct_serving - mae_correct:.4f}")
print(f"  MAE change from wrong normalization (training-serving skew):  {mae_skewed - mae_correct_serving:.4f}")
print(f"  Total MAE change (shift + skew):                              {mae_skewed - mae_correct:.4f}  ({((mae_skewed / mae_correct) - 1) * 100:.1f}% worse)")
print(f"Mean absolute prediction gap:              {mean_abs_prediction_gap:.4f}")
print("No errors raised. Skew is silent.")

# ================================================================
# PART 5: Separate drift (5a) from skew (5b)
# ================================================================
def compute_psi(reference, current, n_bins=10):
    bin_edges = np.unique(np.percentile(reference.dropna(), np.linspace(0, 100, n_bins + 1)))
    if len(bin_edges) < 2:
        return 0.0
    eps = 1e-6
    r_cnt, _ = np.histogram(reference.dropna(), bins=bin_edges)
    c_cnt, _ = np.histogram(current.dropna(), bins=bin_edges)
    r_pct = r_cnt / (r_cnt.sum() + eps) + eps
    c_pct = c_cnt / (c_cnt.sum() + eps) + eps
    return float(np.sum((c_pct - r_pct) * np.log(c_pct / r_pct)))

# 5a Drift: raw training data vs raw serving data (same pipeline, two populations)
print("\n" + "=" * 60)
print("PART 5a: Drift - raw training vs raw serving (PSI)")
print("Thresholds: <0.10 stable | 0.10-0.20 investigate | >0.20 ALERT")
print("=" * 60)

for feature in FEATURES:
    psi = compute_psi(X_train[feature], X_serving[feature])
    if psi < 0.10:
        status = "STABLE"
    elif psi < 0.20:
        status = "INVESTIGATE"
    else:
        status = "ALERT — significant shift"
    print(f"  {feature:<20}  PSI = {psi:.4f}   [{status}]")

# 5b Skew: the same serving rows through the training transform and the serving transform
print("\n" + "=" * 60)
print("PART 5b: Skew - same serving rows, training vs serving transform")
print("Mean |diff| in standardized units; a consistent pipeline gives 0.00")
print("=" * 60)

for feature in FEATURES:
    mean_abs_diff = (X_serving_wrong[feature] - X_serving_correct[feature]).abs().mean()
    psi = compute_psi(X_serving_correct[feature], X_serving_wrong[feature])
    print(f"  {feature:<20}  mean |diff| = {mean_abs_diff:.2f}   PSI = {psi:.2f}")

print("\nLab complete.")
