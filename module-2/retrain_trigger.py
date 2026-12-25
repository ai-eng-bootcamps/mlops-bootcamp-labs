# retrain_trigger.py
# requires: mlflow==3.15.0, scikit-learn==1.7.2, numpy==2.3.2, skops==0.14.0
#
# Demonstrates: threshold-based CT trigger logic
# Pattern:  if current_accuracy < THRESHOLD: retrain() → evaluate → promote or reject

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# --- Configuration ---
ACCURACY_THRESHOLD = 0.90     # Retrain trigger fires if accuracy drops below this
MODEL_NAME = "wine-classifier"
EXPERIMENT_NAME = "wine-classifier"
TRACKING_URI = "http://127.0.0.1:5000"


def get_champion_production_accuracy(client: MlflowClient) -> float:
    """
    In production, this function would query your monitoring system for the
    current production model's measured accuracy on recent labeled traffic.

    Here we simulate a degraded accuracy to demonstrate the trigger firing.
    The champion's offline test accuracy is read from its source run in the
    registry, so the message below always matches what was actually logged
    at registration time.
    """
    try:
        champion = client.get_model_version_by_alias(MODEL_NAME, "champion")
    except Exception as err:
        raise RuntimeError(
            "Champion alias not found. Run register_best_model.py before this script."
        ) from err
    trained_accuracy = client.get_run(champion.run_id).data.metrics["accuracy"]

    simulated_production_accuracy = 0.83
    print(f"  [monitor] Champion accuracy on production traffic (last 24h): "
          f"{simulated_production_accuracy:.4f}")
    print(f"  [monitor] (Simulated: offline test accuracy at registration was "
          f"{trained_accuracy:.4f}; drift has reduced it to "
          f"{simulated_production_accuracy:.4f})")
    return simulated_production_accuracy


def get_champion_validation_accuracy(client: MlflowClient) -> tuple[str, float]:
    """
    Fetch the currently deployable champion from the registry and recover the
    logged offline validation metric from the source run that produced it.

    This keeps the evaluation gate apples-to-apples: challenger and champion
    are compared on the same held-out test metric, not on production telemetry
    versus offline evaluation.
    """
    try:
        champion = client.get_model_version_by_alias(MODEL_NAME, "champion")
    except Exception as err:
        raise RuntimeError(
            "Champion alias not found. Run register_best_model.py before this script."
        ) from err

    champion_run = client.get_run(champion.run_id)
    champion_accuracy = champion_run.data.metrics["accuracy"]

    print(f"  [registry] Champion alias currently points to v{champion.version}.")
    print(f"  [registry] Champion source-run accuracy: {champion_accuracy:.4f}")

    return champion.version, champion_accuracy


def retrain_model() -> tuple[str, float]:
    """
    Runs a full training pipeline and logs the run to MLflow.
    Returns the run_id and accuracy of the newly trained model.

    In production, this function body would be replaced by triggering
    an Airflow DAG, a Kubeflow pipeline, or a SageMaker pipeline run.
    The training logic itself lives in the pipeline, not in the trigger script.
    """
    X, y = load_wine(return_X_y=True)
    # Same fixed split as train.py, so challenger and champion are evaluated
    # on the identical held-out test set.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.6, random_state=42
    )

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(run_name="ct-triggered-retraining"):
        params = {
            "n_estimators": 200,
            "max_depth": 10,
            "random_state": 42,
            "data_version": "load_wine_builtin_v1",
            "trigger_reason": "performance_degradation",
        }

        clf = RandomForestClassifier(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            random_state=params["random_state"],
        )
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

        metrics = {
            "accuracy":  accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, average="weighted"),
            "recall":    recall_score(y_test, y_pred, average="weighted"),
            "f1":        f1_score(y_test, y_pred, average="weighted"),
        }

        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(clf, name="model")

        run_id = mlflow.active_run().info.run_id
        new_accuracy = metrics["accuracy"]

        print(f"  [retrain] Training complete.")
        print(f"  [retrain] run_id={run_id[:8]}...")
        print(f"  [retrain] New model accuracy: {new_accuracy:.4f}")

        return run_id, new_accuracy


def evaluate_and_promote(
    client: MlflowClient,
    new_run_id: str,
    new_accuracy: float,
) -> None:
    """
    Evaluation gate: compare the challenger to the champion.
    Promotes the challenger only if it exceeds the champion's recorded
    offline validation accuracy.

    In production, this gate would compare both models on a versioned held-out
    evaluation dataset. Here we approximate that by using the logged `accuracy`
    metric from each run's fixed test split.
    """
    # TODO 1: get the champion's version and its held-out accuracy with
    #         get_champion_validation_accuracy(client)
    # TODO 2: print the "[gate] EVALUATION GATE" header and both accuracies
    # TODO 3: PASS only if the challenger is strictly better than the champion:
    #         register the model that run new_run_id logged as a new version of
    #         MODEL_NAME, tag it validation_status=approved, move the "champion"
    #         alias to it, and print what changed
    # TODO 4: otherwise FAIL: leave the alias where it is and print the rejection
    #         with its possible causes and the action required
    raise NotImplementedError("Module 2: implement evaluate_and_promote - see the lab")


def main() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_registry_uri(TRACKING_URI)
    client = MlflowClient(tracking_uri=TRACKING_URI, registry_uri=TRACKING_URI)

    print("=" * 65)
    print("Continuous Training Trigger — Performance Degradation Check")
    print("=" * 65)
    print()
    print(f"Threshold: accuracy must stay >= {ACCURACY_THRESHOLD:.2f}")
    print(f"Model:     {MODEL_NAME}")
    print()

    # Step 1: Read current production model accuracy
    print("[Step 1] Reading champion model accuracy from monitoring system...")
    production_accuracy = get_champion_production_accuracy(client)
    print()

    # TODO 1: print the "[Step 2] Evaluating trigger condition..." line
    # TODO 2: if production_accuracy is at or above ACCURACY_THRESHOLD, print the
    #         "No trigger" lines and the closing rule, then return: no retraining
    # TODO 3: otherwise print the "TRIGGER FIRED" line with both numbers and a
    #         blank line, and let main() carry on to the retraining
    raise NotImplementedError("Module 2: implement trigger_condition - see the lab")

    # Step 3: Run retraining pipeline
    print("[Step 3] Initiating retraining pipeline...")
    new_run_id, new_accuracy = retrain_model()
    print()

    # Step 4: Evaluate and conditionally promote
    print("[Step 4] Running evaluation gate...")
    evaluate_and_promote(client, new_run_id, new_accuracy)

    print()
    print("=" * 65)
    print("CT run complete. Check MLflow UI for the full audit trail.")
    print("URL: http://127.0.0.1:5000")
    print("=" * 65)


if __name__ == "__main__":
    main()
