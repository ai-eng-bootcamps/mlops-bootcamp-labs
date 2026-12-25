"""Collect timing breakdowns from the service under moderate load."""
import requests
import random
import statistics

timings = {"feature_retrieval_ms": [], "model_inference_ms": [], "total_ms": []}

for _ in range(500):
    payload = {
        "user_id": random.randint(0, 9999),
        "transaction_amount": round(random.uniform(1.0, 5000.0), 2),
        "merchant_category": random.choice([5411, 5812, 5999, 7011, 4111]),
        "card_present": random.choice([True, False]),
    }
    resp = requests.post("http://localhost:8000/score", json=payload)
    data = resp.json()
    for key in timings:
        timings[key].append(data["timing_ms"][key])

print("Component Latency (500 requests):")
print(f"{'Component':<25} {'p50':>8} {'p95':>8} {'p99':>8}")
print("-" * 50)
for key, values in timings.items():
    values_sorted = sorted(values)
    p50 = values_sorted[int(len(values_sorted) * 0.50)]
    p95 = values_sorted[int(len(values_sorted) * 0.95)]
    p99 = values_sorted[int(len(values_sorted) * 0.99)]
    print(f"{key:<25} {p50:>7.2f}ms {p95:>7.2f}ms {p99:>7.2f}ms")
