# train.py
# requires: mlflow==3.15.0, scikit-learn==1.7.2, numpy==2.3.2, skops==0.14.0

import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

TRACKING_URI = "http://127.0.0.1:5000"

# Load the wine dataset (178 samples, 13 features, 3 classes)
X, y = load_wine(return_X_y=True)

# Deliberately train on only 40% of the data (71 samples) and hold out the
# other 60% (107 samples) for evaluation. Wine is an easy dataset: with a
# conventional 80/20 split, variant B hits a perfect 1.0000 on the test set,
# leaving no headroom above the champion for Step 4's promotion exercise. The
# small training fraction keeps variant B off the ceiling and the two runs
# visibly different.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.6, random_state=42
)

# Set the experiment - creates it if it does not exist
mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment("wine-classifier")

print("Training Variant A: deliberately tiny forest (n_estimators=5, max_depth=2)")
print("-" * 60)

# TODO 1: open an MLflow run named "variant-a"; everything below happens inside it
# TODO 2: put the hyperparameters in a dict named params: 5 trees, max depth 2,
#         random_state 42, and the data version "load_wine_builtin_v1"
# TODO 3: train a RandomForestClassifier named clf_a with those values on the
#         training split and predict the test split
# TODO 4: compute accuracy and weighted precision, recall and f1 on the test
#         split into a dict named metrics_a
# TODO 5: log the params, the metrics and the model (under the name "model")
# TODO 6: keep the run's ID in run_id_a, then print it and each metric
raise NotImplementedError("Module 2: implement log_variant_a - see the lab")

print()
print("Training Variant B: large forest (n_estimators=200, max_depth=10)")
print("-" * 60)

with mlflow.start_run(run_name="variant-b"):
    params = {
        "n_estimators": 200,
        "max_depth": 10,
        "random_state": 42,
        "data_version": "load_wine_builtin_v1",
    }

    clf_b = RandomForestClassifier(
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"],
        random_state=params["random_state"],
    )
    clf_b.fit(X_train, y_train)
    y_pred_b = clf_b.predict(X_test)

    metrics_b = {
        "accuracy":  accuracy_score(y_test, y_pred_b),
        "precision": precision_score(y_test, y_pred_b, average="weighted"),
        "recall":    recall_score(y_test, y_pred_b, average="weighted"),
        "f1":        f1_score(y_test, y_pred_b, average="weighted"),
    }

    mlflow.log_params(params)
    mlflow.log_metrics(metrics_b)
    mlflow.sklearn.log_model(clf_b, name="model")

    run_id_b = mlflow.active_run().info.run_id
    print(f"  run_id:    {run_id_b}")
    for k, v in metrics_b.items():
        print(f"  {k:<12} {v:.4f}")

print()
print("Both runs logged. Open http://127.0.0.1:5000 to compare them.")
print(f"Variant A run_id: {run_id_a}")
print(f"Variant B run_id: {run_id_b}")
