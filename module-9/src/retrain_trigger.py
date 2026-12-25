"""
retrain_trigger.py — Capstone Stage 7: Retraining Trigger

What this does:
  1. Runs drift analysis (Stage 6) to get drift_share for current data.
  2. Queries the MLflow Model Registry for the model with the "staging" alias
     and retrieves its accuracy metric.
  3. Applies two trigger conditions:
       - drift_share > DRIFT_THRESHOLD (default 0.3): data distribution has shifted
       - accuracy < ACCURACY_THRESHOLD (default 0.85): model performance has degraded
  4. If either condition fires: invokes train.py as a subprocess (CT loop).
     Retraining output is streamed to stdout and to logs/retrain_trigger.log.
  5. If retraining fails: exits with code 1 (error propagates to any scheduler).
  6. If no trigger condition fires: exits 0.

Note on the capstone's drift signal: drift_report.py SIMULATES drift with a
fixed synthetic shift (~61.5% of features), so the signal does not clear after
retraining — the trigger fires on every run by design. In production, the
current dataset would be fresh serving data, and retraining on it would move
the drift share back down.

Scheduling as a cron job (no output redirect needed — this script appends to
logs/retrain_trigger.log itself via a FileHandler):
  # Run every hour — adjust path to your virtual environment and project root
    # 0 * * * * /path/to/module-9/.venv/bin/python /path/to/module-9/src/retrain_trigger.py

  # Run every 6 hours
    # 0 */6 * * * /path/to/module-9/.venv/bin/python /path/to/module-9/src/retrain_trigger.py

Run manually:
  uv run python src/retrain_trigger.py

Dependencies (see pyproject.toml):
  mlflow==3.15.0, evidently==0.4.28, scikit-learn==1.7.2, pandas==2.3.3
"""

import logging
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import mlflow

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------

_SRC_DIR     = Path(__file__).resolve().parent
CAPSTONE_DIR = _SRC_DIR.parent
LOG_DIR      = CAPSTONE_DIR / "logs"
LOG_FILE     = LOG_DIR / "retrain_trigger.log"
TRAIN_SCRIPT = _SRC_DIR / "train.py"

MLFLOW_TRACKING_URI = os.environ.get(
    "MLFLOW_TRACKING_URI",
    f"sqlite:///{CAPSTONE_DIR / 'mlruns.db'}",
)
MODEL_REGISTRY_NAME  = "wine-quality-classifier"
MODEL_REGISTRY_ALIAS = "staging"

# ---------------------------------------------------------------------------
# Trigger thresholds — override via environment variables for easy tuning
# ---------------------------------------------------------------------------

# Fraction of features that must drift to trigger retraining
DRIFT_THRESHOLD = float(os.environ.get("DRIFT_THRESHOLD", 0.3))

# Minimum acceptable model accuracy on the test set
ACCURACY_THRESHOLD = float(os.environ.get("ACCURACY_THRESHOLD", 0.85))

# ---------------------------------------------------------------------------
# Logging — write to both stdout and a log file for cron job auditability
# ---------------------------------------------------------------------------

LOG_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_FILE),
    ],
)
log = logging.getLogger("retrain_trigger")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def check_drift() -> tuple[bool, float]:
    """
    Run drift analysis and return (drift_triggered, drift_share).

    drift_triggered = True when drift_share > DRIFT_THRESHOLD.
    """
    # Import here to avoid circular import issues when this module is used
    # as a library by other scripts.
    sys.path.insert(0, str(_SRC_DIR))
    from drift_report import run_drift_analysis  # noqa: E402

    log.info("Running drift analysis...")
    drift_detected, drift_share = run_drift_analysis(save_html=True)
    log.info(
        "Drift analysis result: drift_detected=%s, drift_share=%.1f%%",
        drift_detected,
        drift_share * 100,
    )
    return drift_share > DRIFT_THRESHOLD, drift_share


def check_model_performance() -> tuple[bool, float]:
    """
    Query the MLflow Model Registry for the model with alias "staging" and
    retrieve its accuracy metric.

    Returns (performance_degraded, accuracy).
      performance_degraded = True when accuracy < ACCURACY_THRESHOLD.
      accuracy = 0.0 if no model is registered (first run scenario).
    """
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    try:
        client = mlflow.tracking.MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
        mv = client.get_model_version_by_alias(
            MODEL_REGISTRY_NAME, MODEL_REGISTRY_ALIAS
        )
    except Exception as exc:
        log.warning("Could not query model registry: %s", exc)
        log.info(
            "No model with alias='%s' for '%s'. Performance check skipped.",
            MODEL_REGISTRY_ALIAS,
            MODEL_REGISTRY_NAME,
        )
        return False, 0.0

    run_id = mv.run_id

    try:
        run = client.get_run(run_id)
        accuracy = float(run.data.metrics.get("accuracy", 0.0))
    except Exception as exc:
        log.warning("Could not retrieve run metrics for run_id=%s: %s", run_id, exc)
        return False, 0.0

    log.info(
        "Current staging model: version=%s, run_id=%s, accuracy=%.4f",
        mv.version,
        run_id,
        accuracy,
    )
    return accuracy < ACCURACY_THRESHOLD, accuracy


def trigger_retraining() -> bool:
    """
    Invoke train.py as a subprocess.

    Using a subprocess (rather than importing and calling directly) ensures:
      - A clean Python process with no state leakage from this script.
      - Retraining stdout/stderr is fully captured and logged.
      - A non-zero exit code from train.py surfaces as an error here.

    Returns True on success, False on failure.
    """
    log.info("Triggering retraining: executing %s", TRAIN_SCRIPT)

    try:
        result = subprocess.run(
            [sys.executable, str(TRAIN_SCRIPT)],
            capture_output=True,
            text=True,
            timeout=600,  # 10-minute hard cap
            env={**os.environ, "MLFLOW_TRACKING_URI": MLFLOW_TRACKING_URI},
        )
    except subprocess.TimeoutExpired:
        log.error("Retraining timed out after 600 seconds.")
        return False
    except Exception as exc:
        log.error("Failed to launch retraining subprocess: %s", exc)
        return False

    if result.returncode != 0:
        log.error("Retraining FAILED (exit code %d).", result.returncode)
        log.error("--- train.py stderr ---")
        for line in result.stderr.splitlines():
            log.error("  %s", line)
        return False

    log.info("Retraining SUCCEEDED.")
    log.info("--- train.py output ---")
    for line in result.stdout.splitlines():
        log.info("  %s", line)
    return True


def decide_and_act() -> int:
    """
    Main logic:
      1. Run drift check.
      2. Run performance check.
      3. If any trigger fires: retrain.
      4. Return exit code (0 = OK, 1 = retraining failed).
    """
    timestamp = datetime.now(tz=timezone.utc).isoformat()
    log.info("=" * 60)
    log.info("Retrain trigger check started: %s", timestamp)
    log.info("Drift threshold     : %.2f", DRIFT_THRESHOLD)
    log.info("Accuracy threshold  : %.2f", ACCURACY_THRESHOLD)
    log.info("=" * 60)

    drift_triggered, drift_share     = check_drift()
    perf_degraded, current_accuracy  = check_model_performance()

    # Determine reason
    reasons = []
    if drift_triggered:
        reasons.append(f"drift (drift_share={drift_share:.1%} > threshold={DRIFT_THRESHOLD:.0%})")
    if perf_degraded:
        reasons.append(
            f"performance (accuracy={current_accuracy:.4f} < threshold={ACCURACY_THRESHOLD:.2f})"
        )

    retrain_needed = bool(reasons)
    reason_str     = " AND ".join(reasons) if reasons else "none"

    log.info("-" * 60)
    log.info("Retraining triggered: %s", retrain_needed)
    log.info("Reason              : %s", reason_str)
    log.info("-" * 60)

    if not retrain_needed:
        log.info("No trigger conditions met. No retraining required.")
        return 0

    # Retrain
    success = trigger_retraining()
    if not success:
        log.error("Retraining failed. Manual investigation required.")
        log.error("Diagnostic steps:")
        log.error("  1. Check logs/retrain_trigger.log for the full error.")
        log.error("  2. Run 'uv run python src/train.py' manually to see the full traceback.")
        log.error("  3. Verify that MLFLOW_TRACKING_URI is accessible: %s", MLFLOW_TRACKING_URI)
        return 1

    log.info("Retrain trigger cycle complete. New model registered in MLflow.")
    return 0


if __name__ == "__main__":
    sys.exit(decide_and_act())
