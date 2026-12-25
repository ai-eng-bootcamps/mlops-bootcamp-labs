"""
train.py — Capstone Stage 2 (Model Training) + Stage 3 (Experiment Tracking)
           + Stage 4 (Model Registry)

What this does:
  1. Loads the sklearn wine dataset (178 samples, 13 features, 3 classes).
  2. Trains a RandomForestClassifier with explicit hyperparameters.
  3. Logs parameters, metrics, and the model artifact to MLflow (local SQLite).
  4. Registers the model in the MLflow Model Registry under "wine-quality-classifier".
  5. Sets the "staging" alias on the new version.

Outputs printed to stdout:
  - run_id
  - model version
  - accuracy

Run:
  uv run python src/train.py

Dependencies (see pyproject.toml):
  scikit-learn==1.7.2, mlflow==3.15.0, pandas==2.3.3, numpy==2.3.2
"""

import hashlib
import os
from pathlib import Path

import mlflow
import mlflow.sklearn
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
# Configuration — the tracking database AND the experiment's artifact store
# are anchored to absolute paths under the module directory, so the script
# works correctly regardless of which directory it is invoked from.
#
# The artifact location must be set explicitly at experiment-creation time:
# MLflow's default is ./mlruns resolved from the process CWD, and it is
# recorded in the experiment permanently — without ARTIFACT_LOCATION, running
# this script from the repo root would scatter artifacts outside the lab directory.
# ---------------------------------------------------------------------------

CAPSTONE_DIR = Path(__file__).resolve().parent.parent
MLFLOW_TRACKING_URI = os.environ.get(
    "MLFLOW_TRACKING_URI",
    f"sqlite:///{CAPSTONE_DIR / 'mlruns.db'}",
)
ARTIFACT_LOCATION = (CAPSTONE_DIR / "mlruns").as_uri()  # file://.../module-9/mlruns

# MLflow experiment and model registry names
EXPERIMENT_NAME = "wine-quality-capstone"
MODEL_REGISTRY_NAME = "wine-quality-classifier"

# Hyperparameters — change here or override via environment variables
N_ESTIMATORS = int(os.environ.get("N_ESTIMATORS", 100))
MAX_DEPTH = int(os.environ.get("MAX_DEPTH", 5))
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Feature names — "/" in the sklearn name is replaced with "_" for compatibility
# with Pandera schemas and FastAPI JSON keys.
FEATURE_NAMES = [
    "alcohol",
    "malic_acid",
    "ash",
    "alcalinity_of_ash",
    "magnesium",
    "total_phenols",
    "flavanoids",
    "nonflavanoid_phenols",
    "proanthocyanins",
    "color_intensity",
    "hue",
    "od280_od315_of_diluted_wines",
    "proline",
]

TARGET_NAME = "wine_class"

# Recorded as the dataset_source run param — where the training data came from.
DATASET_SOURCE = "sklearn.datasets.load_wine"


def dataset_fingerprint(X: pd.DataFrame) -> str:
    """
    Return the sha256 hex digest of the feature matrix bytes.

    This fingerprints the feature VALUES (in column order), not the schema.
    The wine dataset is deterministic, so the hash is stable across runs —
    a changed hash means the training data itself changed, which is a
    release event (Module 3: data is part of the release).
    """
    return hashlib.sha256(X.to_numpy().tobytes()).hexdigest()


def load_dataset() -> tuple[pd.DataFrame, pd.Series]:
    """Load and return the sklearn wine dataset as a DataFrame and Series."""
    wine = load_wine()
    X = pd.DataFrame(wine.data, columns=FEATURE_NAMES)
    y = pd.Series(wine.target, name=TARGET_NAME)
    return X, y


def get_or_create_experiment() -> str:
    """
    Return the experiment ID, creating the experiment on first use with an
    explicit absolute artifact_location (ARTIFACT_LOCATION).

    MLflow fixes an experiment's artifact_location at creation time and never
    changes it afterwards. Without this, the first `mlflow.set_experiment()`
    call would record ./mlruns relative to whatever CWD the script happened
    to run from — permanently.
    """
    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is not None:
        return experiment.experiment_id
    try:
        return mlflow.create_experiment(
            EXPERIMENT_NAME, artifact_location=ARTIFACT_LOCATION
        )
    except MlflowException:
        # Another process (e.g., the CT trigger) created it between the
        # lookup and the create — fetch the existing one.
        experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
        if experiment is None:
            raise
        return experiment.experiment_id


def run_training(
    n_estimators: int = N_ESTIMATORS,
    max_depth: int = MAX_DEPTH,
    random_state: int = RANDOM_STATE,
) -> dict:
    """
    Execute one full training run.

    Returns a dict with:
      run_id       — MLflow run ID
      model_version — registered model version number (str)
      accuracy     — test-set accuracy (float)
    """
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    experiment_id = get_or_create_experiment()

    X, y = load_dataset()
    dataset_hash = dataset_fingerprint(X)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=random_state, stratify=y
    )

    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=-1,
    )

    with mlflow.start_run(experiment_id=experiment_id) as run:
        run_id = run.info.run_id

        # ---- Train ----
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

        # ---- Compute metrics ----
        accuracy  = float(accuracy_score(y_test, y_pred))
        precision = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
        recall    = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
        f1        = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))

        # ---- Log parameters ----
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_param("random_state", random_state)
        mlflow.log_param("test_size", TEST_SIZE)

        # ---- Log dataset identity ----
        # "Which data produced this model" must be answerable from the
        # registry alone — dataset URI + content hash + row count.
        mlflow.log_param("dataset_source", DATASET_SOURCE)
        mlflow.log_param("dataset_hash", dataset_hash)
        mlflow.log_param("dataset_rows", len(X))

        # ---- Log metrics ----
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("f1", f1)

        # ---- Tags ----
        mlflow.set_tag("dataset", "sklearn-wine")
        mlflow.set_tag("model_type", "RandomForestClassifier")
        mlflow.set_tag("train_samples", len(X_train))
        mlflow.set_tag("test_samples", len(X_test))

        # ---- Log model artifact ----
        # input_example provides MLflow with schema information for the serving UI
        input_example = X_train.head(3)
        signature = infer_signature(input_example, clf.predict(input_example))
        model_info = mlflow.sklearn.log_model(
            sk_model=clf,
            name="model",
            input_example=input_example,
            signature=signature,
        )

    # ---- Register in Model Registry ----
    # Register outside the run context so the logged model is finalized first.
    # mlflow 3.x logs the model as a first-class Logged Model; model_info.model_uri
    # is its "models:/<model_id>" URI (the model is no longer stored under the run).
    model_uri = model_info.model_uri

    registered = mlflow.register_model(
        model_uri=model_uri,
        name=MODEL_REGISTRY_NAME,
    )
    version = registered.version

    # Set the "staging" alias on this version (replaces any previous holder)
    client = mlflow.tracking.MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
    client.set_registered_model_alias(
        name=MODEL_REGISTRY_NAME,
        alias="staging",
        version=version,
    )

    return {
        "run_id": run_id,
        "model_version": str(version),
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


if __name__ == "__main__":
    print("=" * 60)
    print("Stage 2-4: Training, Tracking, and Model Registration")
    print("=" * 60)
    print(f"MLflow tracking URI : {MLFLOW_TRACKING_URI}")
    print(f"Experiment name     : {EXPERIMENT_NAME}")
    print(f"Model registry name : {MODEL_REGISTRY_NAME}")
    print()

    result = run_training()

    print(f"run_id              : {result['run_id']}")
    print(f"model_version       : {result['model_version']}")
    print(f"accuracy            : {result['accuracy']:.4f}")
    print(f"precision (weighted): {result['precision']:.4f}")
    print(f"recall (weighted)   : {result['recall']:.4f}")
    print(f"f1 (weighted)       : {result['f1']:.4f}")
    print()
    print("Model registered in MLflow Model Registry:")
    print(f"  models:/{MODEL_REGISTRY_NAME}@staging")
    print()
    print("View in MLflow UI:")
    print(f"  uv run mlflow ui --backend-store-uri {MLFLOW_TRACKING_URI}")
    print("  Open: http://localhost:5000")
