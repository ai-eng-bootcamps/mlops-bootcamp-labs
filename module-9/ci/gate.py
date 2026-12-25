"""
gate.py — CI Evaluation Gate

What this does:
  1. Connects to the capstone MLflow store (the same SQLite database and
     experiment that src/train.py writes to).
  2. Reads the accuracy metric from the most recent training run.
  3. Compares it against a minimum threshold (GATE_MIN_ACCURACY env var,
     default 0.90).
  4. Prints a PASS/FAIL report and exits 0 (pass) or 1 (fail), so a CI step
     that calls this script fails the build when model quality regresses.

This is the evaluation gate from Module 9's Failure 2: the step between
"training succeeded" and "artifact promoted" that confirms the new model is
actually good enough to ship. It is the model equivalent of failing the build
on a failed test — and like a test suite, it fails CLOSED: if the store, the
experiment, the run, or the metric cannot be found, the gate fails rather
than waving the build through.

Run:
  uv run python ci/gate.py
  GATE_MIN_ACCURACY=0.95 uv run python ci/gate.py

Dependencies (see pyproject.toml):
  mlflow==3.15.0
"""

import os
import sys
from pathlib import Path

import mlflow

# Import the store constants from train.py so the gate always evaluates the
# same tracking URI and experiment that training wrote to. Paths inside
# train.py are anchored to the module directory, so this works when the gate
# is invoked from the repo root or from the module directory.
_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(_SRC_DIR))
from train import EXPERIMENT_NAME, MLFLOW_TRACKING_URI  # noqa: E402

DEFAULT_MIN_ACCURACY = "0.90"


def latest_run_accuracy() -> tuple[str, float]:
    """
    Return (run_id, accuracy) for the most recent run in the capstone
    experiment.

    Raises RuntimeError with an actionable message if the experiment, the
    run, or the accuracy metric is missing — callers treat any of these as a
    gate failure (fail closed).
    """
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        raise RuntimeError(
            f"Experiment '{EXPERIMENT_NAME}' not found in {MLFLOW_TRACKING_URI}. "
            "Run src/train.py first."
        )

    client = mlflow.tracking.MlflowClient()
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    if not runs:
        raise RuntimeError(
            f"Experiment '{EXPERIMENT_NAME}' exists but has no runs. "
            "Run src/train.py first."
        )

    run = runs[0]
    accuracy = run.data.metrics.get("accuracy")
    if accuracy is None:
        raise RuntimeError(
            f"Latest run {run.info.run_id} has no 'accuracy' metric. "
            "The training run may have crashed before logging metrics."
        )
    return run.info.run_id, float(accuracy)


def main() -> int:
    """Evaluate the gate and return the process exit code (0 pass, 1 fail)."""
    raw_threshold = os.environ.get("GATE_MIN_ACCURACY", DEFAULT_MIN_ACCURACY)
    try:
        threshold = float(raw_threshold)
    except ValueError:
        print(
            f"[FAIL] Evaluation gate: GATE_MIN_ACCURACY='{raw_threshold}' "
            "is not a valid float.",
            file=sys.stderr,
        )
        return 1

    print("=" * 60)
    print("CI Evaluation Gate")
    print("=" * 60)
    print(f"MLflow tracking URI : {MLFLOW_TRACKING_URI}")
    print(f"Experiment name     : {EXPERIMENT_NAME}")
    print(f"Minimum accuracy    : {threshold:.4f}")
    print()

    try:
        run_id, accuracy = latest_run_accuracy()
    except RuntimeError as exc:
        print(f"[FAIL] Evaluation gate: {exc}", file=sys.stderr)
        return 1

    passed = accuracy >= threshold
    status = "PASS" if passed else "FAIL"

    print(f"run_id              : {run_id}")
    print(f"accuracy            : {accuracy:.4f}")
    print(f"threshold           : {threshold:.4f}")
    print()
    if passed:
        print(f"[{status}] accuracy {accuracy:.4f} >= threshold {threshold:.4f}. "
              "Model clears the gate.")
    else:
        print(f"[{status}] accuracy {accuracy:.4f} < threshold {threshold:.4f}. "
              "Model does NOT clear the gate - failing the build.")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
