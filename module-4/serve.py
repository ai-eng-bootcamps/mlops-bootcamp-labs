# serve.py
# requires: fastapi==0.111.0, uvicorn==0.30.1, scikit-learn==1.7.2, joblib==1.4.2, pydantic==2.13.4

import time
import logging
import os
import joblib
import threading
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict
from typing import List, Optional

# Configure structured request logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S"
)
logger = logging.getLogger("serving")

# ---------------------------------------------------------------------------
# Model state
# Module-level variables hold the active model and its version identifier.
# A threading.Lock protects swaps: readers acquire shared access implicitly
# (GIL guarantees atomic reference reads in CPython), but we use a lock
# during the write to be explicit and safe under asyncio + thread pools.
# ---------------------------------------------------------------------------
_model_lock = threading.Lock()
_model = None
_model_version: Optional[str] = None
_model_load_time: Optional[float] = None


def load_model(version: str) -> None:
    """
    Load a model artifact from disk and swap it into the active model slot.
    Thread-safe: holds the lock only during the reference swap, not during I/O.
    The disk read happens before acquiring the lock so requests are not blocked
    during a potentially slow artifact download in production.
    """
    # TODO 1: find models/model_<version>.joblib; raise FileNotFoundError if it is missing
    # TODO 2: load it and run one warm-up prediction, both outside the lock
    # TODO 3: under _model_lock, swap _model, _model_version and _model_load_time
    raise NotImplementedError("Module 4: implement load_model - see the lab")


# ---------------------------------------------------------------------------
# Application lifespan: load the default model at startup
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    initial_version = os.environ.get("MODEL_VERSION", "v1")
    logger.info(f"Startup: loading model version={initial_version}")
    try:
        load_model(initial_version)
        logger.info(f"Startup complete. Serving version={_model_version}")
    except FileNotFoundError as e:
        logger.error(f"Startup failed: {e}")
        raise
    yield
    logger.info("Shutdown: serving process exiting")


app = FastAPI(
    title="Module 4 Model Server",
    description="FastAPI model serving with hot-swap versioning",
    version="1.0.0",
    lifespan=lifespan
)


# ---------------------------------------------------------------------------
# Request / Response schemas
# Pydantic 2 reserves the "model_" attribute namespace for its own methods.
# Our response fields (model_version, model_loaded_at) collide with it, so
# every schema that uses them sets protected_namespaces=() - without it,
# pydantic 2.6 emits a UserWarning per field at import time.
# ---------------------------------------------------------------------------
class PredictRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "features": [
                    [5.1, 3.5, 1.4, 0.2],
                    [6.8, 2.8, 4.8, 1.4],
                    [6.3, 2.9, 5.6, 1.8]
                ]
            }
        }
    )

    features: List[List[float]]


class PredictResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    predictions: List[int]
    model_version: str
    latency_ms: float
    n_inputs: int


class ReloadRequest(BaseModel):
    version: str


class ReloadResponse(BaseModel):
    status: str
    previous_version: Optional[str]
    new_version: str


class HealthResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: str
    model_version: Optional[str]
    model_loaded_at: Optional[float]


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/health", response_model=HealthResponse)
def health():
    """
    Readiness check. Returns 503 if no model is loaded.
    In production: configure this as the Kubernetes readiness probe endpoint.
    The probe should only pass after artifact load + warm-up completes.
    """
    if _model is None:
        raise HTTPException(status_code=503, detail="No model loaded")
    return HealthResponse(
        status="ok",
        model_version=_model_version,
        model_loaded_at=_model_load_time
    )


@app.get("/version")
def get_version():
    """Return the currently active model version."""
    return {"model_version": _model_version}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    """
    Run inference on the provided feature vectors.
    Logs: version served, input count, predictions, latency.
    """
    # TODO 1: return 503 if no model is loaded and 422 if features is empty
    # TODO 2: under _model_lock, copy the model and version references
    # TODO 3: run inference outside the lock and time it
    # TODO 4: log one PREDICT line and return a PredictResponse
    raise NotImplementedError("Module 4: implement predict - see the lab")


@app.post("/reload", response_model=ReloadResponse)
def reload_model(request: ReloadRequest):
    """
    Hot-swap the active model version without restarting the server.
    The previous version continues serving requests during the artifact load.
    The swap is atomic: requests either see old version or new version, never partial.
    """
    # TODO 1: remember the current version and log the request
    # TODO 2: call load_model(); return 404 if the artifact is missing, 500 on any other error
    # TODO 3: log completion and return a ReloadResponse
    raise NotImplementedError("Module 4: implement reload_model - see the lab")
