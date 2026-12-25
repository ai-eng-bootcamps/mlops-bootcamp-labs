"""
Optimized fraud scoring service: Redis pipelining for feature retrieval.

The only change from server.py is in the feature retrieval section:
7 sequential GETs become 1 pipelined batch.
"""
import time
import pickle
import numpy as np
import redis
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

with open("model.pkl", "rb") as f:
    model = pickle.load(f)

pool = redis.ConnectionPool(host="localhost", port=6379, db=0)

FEATURE_KEYS = [
    "txn_count_1h",
    "txn_count_24h",
    "spend_amount_1h",
    "spend_amount_7d",
    "unique_merchants_1h",
    "unique_countries_24h",
    "declined_count_24h",
]


class ScoringRequest(BaseModel):
    user_id: int
    transaction_amount: float
    merchant_category: int
    card_present: bool


class ScoringResponse(BaseModel):
    fraud_score: float
    decision: str
    timing_ms: dict


@app.post("/score", response_model=ScoringResponse)
def score_transaction(req: ScoringRequest):
    timings = {}
    total_start = time.perf_counter()

    # TODO 1: start the clock and open a pipeline, without a transaction, on a
    #         client from the shared connection pool
    # TODO 2: queue one GET per key of FEATURE_KEYS on the pipeline, then send
    #         them all to Redis in a single round-trip
    # TODO 3: turn the results into the velocity_features list of floats (0.0 for
    #         a missing key) and store the elapsed milliseconds as
    #         timings["feature_retrieval_ms"]
    raise NotImplementedError("Module 8: implement pipelined_retrieval - see the lab")

    # --- Component 2: Feature Assembly ---
    t0 = time.perf_counter()
    transaction_features = [
        req.transaction_amount,
        float(req.merchant_category),
        float(req.card_present),
    ]
    feature_vector = np.array(velocity_features + transaction_features).reshape(1, -1)
    timings["feature_assembly_ms"] = (time.perf_counter() - t0) * 1000

    # --- Component 3: Model Inference ---
    t0 = time.perf_counter()
    fraud_probability = model.predict_proba(feature_vector)[0][1]
    timings["model_inference_ms"] = (time.perf_counter() - t0) * 1000

    # --- Component 4: Decision Logic ---
    t0 = time.perf_counter()
    if fraud_probability > 0.85:
        decision = "block"
    elif fraud_probability > 0.60:
        decision = "review"
    else:
        decision = "approve"
    timings["decision_logic_ms"] = (time.perf_counter() - t0) * 1000

    # --- Total ---
    timings["total_ms"] = (time.perf_counter() - total_start) * 1000

    return ScoringResponse(
        fraud_score=round(fraud_probability, 4),
        decision=decision,
        timing_ms=timings,
    )
