# step4_simulate_skew.py
# requires: pandas>=2.1, numpy>=1.26, scikit-learn>=1.4, mlflow>=3.0, skops==0.14.0 (pinned in pyproject.toml)

import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

# ----------------------------------------------------------------
# Load data
# ----------------------------------------------------------------
df = pd.read_csv("data/california_housing.csv", float_precision="round_trip")
df = df.rename(columns={"MedHouseVal": "median_house_value"})

FEATURES = ["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup"]
TARGET = "median_house_value"

X = df[FEATURES].copy()
y = df[TARGET].copy()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ----------------------------------------------------------------
# TRAINING VERSION: normalize using training set statistics
# This is the correct approach - normalization stats are computed
# on training data and stored for reuse at serving time.
# ----------------------------------------------------------------

# TODO 1: compute the mean and the standard deviation of every feature from
#         X_train only, as train_means and train_stds
# TODO 2: print the header line, then the training means rounded to 4 decimals
raise NotImplementedError("Module 3: implement training_stats - see the lab")

def normalize_training(X, means, stds):
    """Normalize using training set statistics. This is what the model expects."""
    return (X - means) / stds

X_train_normalized = normalize_training(X_train, train_means, train_stds)
X_test_normalized  = normalize_training(X_test,  train_means, train_stds)

# ----------------------------------------------------------------
# Train the model and log with MLflow
# ----------------------------------------------------------------
mlflow.set_experiment("module-3-skew-demo")

with mlflow.start_run(run_name="training_correct_normalization"):
    model = GradientBoostingRegressor(n_estimators=100, max_depth=4, random_state=42)
    model.fit(X_train_normalized, y_train)

    # Evaluate on correctly normalized test data
    y_pred_correct = model.predict(X_test_normalized)
    mae_correct = mean_absolute_error(y_test, y_pred_correct)

    mlflow.log_param("n_estimators", 100)
    mlflow.log_param("normalization", "training_stats")
    mlflow.log_metric("mae_correct_normalization", mae_correct)
    mlflow.sklearn.log_model(model, name="model")

    print(f"\nModel trained. MAE with correct normalization: {mae_correct:.4f}")
    print(f"MLflow run logged: experiment='module-3-skew-demo'")

# ----------------------------------------------------------------
# SERVING VERSION (SKEWED): normalize using "fresh" statistics
# computed from the serving distribution, which has shifted.
# This simulates a serving pipeline that recomputes normalization
# stats from recent traffic instead of using the training stats.
# ----------------------------------------------------------------

# Simulate a serving distribution where MedInc has shifted
# (e.g., a marketing campaign brought in higher-income applicants)
X_serving = X_test.copy()
rng = np.random.default_rng(seed=99)
# Shift MedInc upward by ~1.5 standard deviations for 40% of serving traffic
high_income_mask = rng.random(len(X_serving)) < 0.4
X_serving.loc[X_serving.index[high_income_mask], "MedInc"] += 2.5

# TODO 1: recompute the mean and the standard deviation of every feature from
#         X_serving, as serving_means and serving_stds (this is the bug: the
#         serving path should reuse train_means and train_stds)
raise NotImplementedError("Module 3: implement serving_stats - see the lab")

def normalize_serving_wrong(X, means, stds):
    """
    WRONG: normalize using freshly computed serving statistics.
    This produces different normalized values than training normalization,
    even for the same raw feature values.
    """
    return (X - means) / stds

X_serving_wrong_norm = normalize_serving_wrong(X_serving, serving_means, serving_stds)

# ----------------------------------------------------------------
# Compare predictions: correct normalization vs skewed normalization
# ----------------------------------------------------------------
# TODO 1: predict the wrongly normalized serving rows into y_pred_skewed
# TODO 2: normalize X_serving with the training statistics (normalize_training)
#         into X_serving_correct_norm and predict it into y_pred_serving_correct
# TODO 3: compute the MAE of each set of predictions against y_test, as
#         mae_skewed and mae_correct_serving
# TODO 4: compute the mean absolute difference between the two sets of
#         predictions, as mean_abs_prediction_gap
raise NotImplementedError("Module 3: implement compare_predictions - see the lab")

print()
print("=" * 60)
print("SKEW DEMONSTRATION: Prediction divergence")
print("=" * 60)
print(f"MAE with training normalization (correct): {mae_correct:.4f}")
print(f"MAE with shifted serving data + correct normalization: {mae_correct_serving:.4f}")
print(f"MAE with serving normalization (skewed):   {mae_skewed:.4f}")
print()
print("Decomposition of the total MAE change:")
print(f"  MAE change from data shift (drift):                           {mae_correct_serving - mae_correct:.4f}")
print(f"  MAE change from wrong normalization (training-serving skew):  {mae_skewed - mae_correct_serving:.4f}")
print(f"  Total MAE change (shift + skew):                              {mae_skewed - mae_correct:.4f}  ({((mae_skewed / mae_correct) - 1) * 100:.1f}% worse)")
print(f"Mean absolute prediction gap:              {mean_abs_prediction_gap:.4f}")
print()

# Show prediction distribution comparison
pred_series_correct = pd.Series(y_pred_serving_correct, name="correct_normalization")
pred_series_skewed  = pd.Series(y_pred_skewed,           name="skewed_normalization")
pred_comparison = pd.DataFrame([
    pred_series_correct.describe().rename("correct"),
    pred_series_skewed.describe().rename("skewed")
])
print("Prediction distribution comparison:")
print(pred_comparison.round(4).to_string())
print()
print("The model is the same artifact. The only difference is normalization statistics.")
print("In production, this difference would produce no errors — only worse predictions.")
