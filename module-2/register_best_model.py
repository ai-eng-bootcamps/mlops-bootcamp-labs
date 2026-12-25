# register_best_model.py
# requires: mlflow==3.15.0

import mlflow
from mlflow.tracking import MlflowClient

TRACKING_URI = "http://127.0.0.1:5000"
MODEL_NAME = "wine-classifier"

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_registry_uri(TRACKING_URI)

client = MlflowClient(tracking_uri=TRACKING_URI, registry_uri=TRACKING_URI)

# TODO 1: look up the experiment "wine-classifier" by name; if it does not exist,
#         stop with a RuntimeError that says to run train.py first
# TODO 2: search that experiment's runs with client, sorted by accuracy from
#         highest to lowest, and keep the top two in a list named runs
# TODO 3: if no run came back, stop with a RuntimeError
raise NotImplementedError("Module 2: implement find_best_runs - see the lab")

print(f"Found {len(runs)} run(s) in 'wine-classifier' experiment.")
print()

for i, run in enumerate(runs):
    print(f"  Rank {i + 1}: run_id={run.info.run_id[:8]}...")
    print(f"           name={run.data.tags.get('mlflow.runName', 'unnamed')}")
    print(f"           accuracy={run.data.metrics.get('accuracy', 0):.4f}")
    print(f"           n_estimators={run.data.params.get('n_estimators')}")
    print(f"           max_depth={run.data.params.get('max_depth')}")
    print()

best_run = runs[0]
best_accuracy = best_run.data.metrics.get("accuracy", 0)
best_run_name = best_run.data.tags.get("mlflow.runName", "unnamed")

print(f"Registering best run: {best_run_name} (accuracy={best_accuracy:.4f})")

# TODO 1: read the ID of the model that best_run logged from the run's outputs
#         and build its URI, models:/<model_id>
# TODO 2: register that model under MODEL_NAME and keep the result in registered
# TODO 3: tag the new version with validation_status=approved
# TODO 4: point the "champion" alias at the new version
raise NotImplementedError("Module 2: implement register_champion - see the lab")

print()
print(f"Registered model:")
print(f"  Name:    {registered.name}")
print(f"  Version: {registered.version}")
print(f"  Run ID:  {registered.run_id}")
print()
print(f"Tagged wine-classifier v{registered.version} with validation_status=approved.")
print(f"Champion alias now points to version {registered.version}.")
print()
print("Check the MLflow UI → 'Models' tab to see the registered model.")
print("URL: http://127.0.0.1:5000/#/models/wine-classifier")
