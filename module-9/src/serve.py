"""
serve.py — Capstone Stage 5 (Inference API) + Stage 8 (Monitoring)

What this does:
  - Loads the model with alias "staging" from the MLflow Model Registry on startup.
  - Exposes three HTTP endpoints:
      POST /predict  — accept wine features JSON; return predicted class + probabilities
      GET  /health   — liveness check; returns model version
      GET  /metrics  — request counters and average latency (Stage 8)
  - Each request is logged to logs/inference.log (JSONL format) with:
      timestamp, features (name: value), predicted_class, latency_ms
  - All metrics counters are updated under a threading.Lock so concurrent
    requests do not corrupt shared state.

Run:
  uv run python src/serve.py
  # or equivalently:
  uvicorn src.serve:app --host 0.0.0.0 --port 8080 --reload

Test:
  curl http://localhost:8080/health
  curl -X POST http://localhost:8080/predict \\
       -H 'Content-Type: application/json' \\
    -d '{"alcohol":13.2,"malic_acid":1.78,"ash":2.14,"alcalinity_of_ash":11.2,"magnesium":100.0,"total_phenols":2.65,"flavanoids":2.76,"nonflavanoid_phenols":0.26,"proanthocyanins":1.28,"color_intensity":4.38,"hue":1.05,"od280_od315_of_diluted_wines":3.4,"proline":1050.0}'

Dependencies (see pyproject.toml):
  fastapi==0.111.0, uvicorn==0.30.1, pydantic==2.13.4,
  mlflow==3.15.0, scikit-learn==1.7.2
"""

import json
import logging
import os
import threading
import time
import warnings
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

# ---------------------------------------------------------------------------
# Configuration — paths here are resolved relative to this file, and train.py
# records an absolute artifact location for the experiment, so the server
# works from any working directory.
# ---------------------------------------------------------------------------

_SRC_DIR     = Path(__file__).resolve().parent
CAPSTONE_DIR = _SRC_DIR.parent

MLFLOW_TRACKING_URI = os.environ.get(
    "MLFLOW_TRACKING_URI",
    f"sqlite:///{CAPSTONE_DIR / 'mlruns.db'}",
)
MODEL_REGISTRY_NAME  = "wine-quality-classifier"
MODEL_REGISTRY_ALIAS = "staging"

LOG_DIR  = CAPSTONE_DIR / "logs"
LOG_FILE = LOG_DIR / "inference.log"

PORT = int(os.environ.get("SERVE_PORT", 8080))

# Wine cultivar class names (from sklearn wine dataset)
CLASS_NAMES = ["class_0", "class_1", "class_2"]

# ---------------------------------------------------------------------------
# Feature name ordering — must match the order used in train.py exactly.
# The model sees tabular data; column order is the contract.
# ---------------------------------------------------------------------------
FEATURE_ORDER = [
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

# ---------------------------------------------------------------------------
# Global state
# ---------------------------------------------------------------------------

_model        = None       # the loaded sklearn model
_model_version = "unknown"  # version string from the registry

# Metrics — protected by a threading.Lock.
# Stage 8 requirement: /metrics must not return stale data under concurrency.
_metrics_lock = threading.Lock()
_metrics: dict[str, Any] = {
    "total_requests": 0,
    "total_latency_ms": 0.0,
    "errors": 0,
}

# Application-level logger (separate from inference request log file)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("serve")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ensure_log_dir() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)


def _log_inference(
    timestamp: str,
    features: dict[str, float],
    predicted_class: int,
    latency_ms: float,
    error: str | None = None,
) -> None:
    """Append one JSONL record to the inference log file.

    This is a synchronous append — fine at lab scale; use async/buffered
    logging in production so slow disks cannot stall the request path.
    """
    record = {
        "timestamp":      timestamp,
        "features":       features,
        "predicted_class": predicted_class,
        "latency_ms":     round(latency_ms, 3),
        "error":          error,
    }
    try:
        with open(LOG_FILE, "a") as fh:
            fh.write(json.dumps(record) + "\n")
    except OSError as exc:
        logger.warning("Could not write to inference log: %s", exc)


def _update_metrics(latency_ms: float, is_error: bool) -> None:
    """Thread-safe update of shared metrics counters."""
    with _metrics_lock:
        _metrics["total_requests"] += 1
        _metrics["total_latency_ms"] += latency_ms
        if is_error:
            _metrics["errors"] += 1


def _load_model_from_registry() -> None:
    """
    Load the model with alias "staging" from the MLflow Model Registry into
    the global _model and _model_version variables.

    Failure modes:
      - MLFLOW_TRACKING_URI points to a database that doesn't exist yet
        -> train.py has not been run; clear error is printed.
      - No version has the "staging" alias
        -> the model was never promoted; run train.py first.
    """
    global _model, _model_version

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    try:
        client = mlflow.tracking.MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
        try:
            mv = client.get_model_version_by_alias(
                MODEL_REGISTRY_NAME, MODEL_REGISTRY_ALIAS
            )
        except Exception:
            raise RuntimeError(
                f"No model version with alias='{MODEL_REGISTRY_ALIAS}' "
                f"for model '{MODEL_REGISTRY_NAME}'. "
                "Run src/train.py first."
            )
        _model_version = str(mv.version)
        model_uri = f"models:/{MODEL_REGISTRY_NAME}@{MODEL_REGISTRY_ALIAS}"
        _model = mlflow.sklearn.load_model(model_uri)
        logger.info(
            "Loaded model '%s' version=%s from '%s'",
            MODEL_REGISTRY_NAME,
            _model_version,
            model_uri,
        )
    except Exception as exc:
        logger.error("Failed to load model from registry: %s", exc)
        logger.error("Serving will start but /predict will return 503.")
        _model = None
        _model_version = "unavailable"


# ---------------------------------------------------------------------------
# Lifespan — startup / shutdown hooks
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Run on server startup before the first request is handled."""
    _ensure_log_dir()
    _load_model_from_registry()
    yield
    # Shutdown: nothing to clean up for a stateless model server


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Wine Quality Classifier",
    description="MLOps Capstone — Stage 5 (Inference API) + Stage 8 (Monitoring)",
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------

class APIModel(BaseModel):
    model_config = ConfigDict(protected_namespaces=())


class WineFeatures(APIModel):
    """Input schema for POST /predict. All 13 wine feature columns required."""
    alcohol:                       float = Field(..., examples=[13.2], description="% by volume")
    malic_acid:                    float = Field(..., examples=[1.78])
    ash:                           float = Field(..., examples=[2.14])
    alcalinity_of_ash:             float = Field(..., examples=[11.2])
    magnesium:                     float = Field(..., examples=[100.0])
    total_phenols:                 float = Field(..., examples=[2.65])
    flavanoids:                    float = Field(..., examples=[2.76])
    nonflavanoid_phenols:          float = Field(..., examples=[0.26])
    proanthocyanins:               float = Field(..., examples=[1.28])
    color_intensity:               float = Field(..., examples=[4.38])
    hue:                           float = Field(..., examples=[1.05])
    od280_od315_of_diluted_wines:  float = Field(..., examples=[3.4])
    proline:                       float = Field(..., examples=[1050.0])


class PredictResponse(APIModel):
    predicted_class: int
    class_name:      str
    probabilities:   list[float]
    model_version:   str
    latency_ms:      float


class HealthResponse(APIModel):
    status:        str
    model_version: str
    model_name:    str
    model_alias:   str


class MetricsResponse(APIModel):
    total_requests:  int
    avg_latency_ms:  float
    errors:          int


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.post("/predict", response_model=PredictResponse)
def predict(features: WineFeatures) -> PredictResponse:
    """
    Run inference on a single wine sample.

    Input: JSON with all 13 wine feature fields.
    Output: predicted_class (int), class_name (str), probabilities (list[float]).

    Returns HTTP 503 if the model was not loaded on startup.
    Returns HTTP 500 for any other unexpected inference error.
    """
    if _model is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Model not loaded. "
                "Run src/train.py to train and register a model, then restart this server."
            ),
        )

    t_start = time.perf_counter()
    timestamp = datetime.now(tz=timezone.utc).isoformat()
    predicted_class = -1
    is_error = False

    # The actual input values (name: value, in FEATURE_ORDER) go into the
    # inference log, so a rolling window of that log can later serve as the
    # "current" dataset for drift detection (Stage 6/8 contract).
    feature_dict = {name: getattr(features, name) for name in FEATURE_ORDER}

    try:
        # Build a POSITIONAL feature vector: an ordered row of 13 floats.
        # This mirrors the common production serving contract where features
        # arrive as an ordered vector (protobuf field list, CSV row, feature
        # store output) - position, not name, binds a value to a feature.
        # FEATURE_ORDER is therefore the only thing keeping this correct.
        feature_vector = np.array(
            [[getattr(features, name) for name in FEATURE_ORDER]],
            dtype=np.float64,
        )

        # Predict. The model was fit on a named DataFrame, so sklearn warns
        # "X does not have valid feature names" for positional input. That is
        # expected here; suppress it narrowly. Passing a named DataFrame
        # instead would make sklearn validate names and turn a feature-order
        # mistake into a hard ValueError - see the lab's Phase 3.3 discussion.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            predicted_class = int(_model.predict(feature_vector)[0])
            probas = _model.predict_proba(feature_vector)[0].tolist()
        class_name = CLASS_NAMES[predicted_class] if predicted_class < len(CLASS_NAMES) else str(predicted_class)

    except Exception as exc:
        is_error = True
        latency_ms = (time.perf_counter() - t_start) * 1000
        _update_metrics(latency_ms, is_error=True)
        _log_inference(timestamp, feature_dict, -1, latency_ms, error=str(exc))
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}") from exc

    latency_ms = (time.perf_counter() - t_start) * 1000
    _update_metrics(latency_ms, is_error=False)
    _log_inference(timestamp, feature_dict, predicted_class, latency_ms)

    return PredictResponse(
        predicted_class=predicted_class,
        class_name=class_name,
        probabilities=[round(p, 6) for p in probas],
        model_version=_model_version,
        latency_ms=round(latency_ms, 3),
    )


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Liveness check. Returns the model version currently loaded."""
    return HealthResponse(
        status="healthy" if _model is not None else "degraded",
        model_version=_model_version,
        model_name=MODEL_REGISTRY_NAME,
        model_alias=MODEL_REGISTRY_ALIAS,
    )


@app.get("/metrics", response_model=MetricsResponse)
def get_metrics() -> MetricsResponse:
    """
    Return aggregate serving metrics since the server started.

    Stage 8 requirement: metrics are updated under a threading.Lock so
    concurrent requests cannot produce torn reads.
    """
    with _metrics_lock:
        total   = _metrics["total_requests"]
        total_l = _metrics["total_latency_ms"]
        errors  = _metrics["errors"]

    avg_latency = (total_l / total) if total > 0 else 0.0

    return MetricsResponse(
        total_requests=total,
        avg_latency_ms=round(avg_latency, 3),
        errors=errors,
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print(f"Starting Wine Quality Classifier API on port {PORT}")
    print(f"MLflow tracking URI : {MLFLOW_TRACKING_URI}")
    print(f"Model               : {MODEL_REGISTRY_NAME}@{MODEL_REGISTRY_ALIAS}")
    print(f"Inference log       : {LOG_FILE}")
    print()
    print("Endpoints:")
    print(f"  POST http://localhost:{PORT}/predict")
    print(f"  GET  http://localhost:{PORT}/health")
    print(f"  GET  http://localhost:{PORT}/metrics")
    print(f"  GET  http://localhost:{PORT}/docs    (Swagger UI)")
    print()
    # Pass the app object directly (not a string) so this works regardless
    # of which directory uvicorn is invoked from.
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=PORT,
        reload=False,
    )
