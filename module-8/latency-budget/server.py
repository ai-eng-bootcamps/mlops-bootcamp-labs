"""
Fraud scoring service with per-component latency instrumentation.

Each response includes a timing breakdown showing exactly where
the latency budget is spent.
"""
import time
import pickle
import numpy as np
import redis
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

# Load model at startup (not per-request).
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

# Redis connection pool (shared across requests).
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
    # TODO 1: start an empty timings dict and a clock for the whole request
    # TODO 2: feature retrieval - read the user's seven velocity features from Redis,
    #         one GET per key of FEATURE_KEYS (0.0 for a missing key), and store
    #         the elapsed milliseconds as timings["feature_retrieval_ms"]
    # TODO 3: feature assembly - append the three request fields to the velocity
    #         features as one row for the model; time it as "feature_assembly_ms"
    # TODO 4: model inference - get the fraud probability from the model; time it
    #         as "model_inference_ms"
    # TODO 5: decision logic - "block" above 0.85, "review" above 0.60, otherwise
    #         "approve"; time it as "decision_logic_ms"
    # TODO 6: store the whole request's time as timings["total_ms"] and return a
    #         ScoringResponse with the score rounded to 4 places, the decision
    #         and the timings
    raise NotImplementedError("Module 8: implement score_transaction - see the lab")
