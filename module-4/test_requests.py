# test_requests.py
# requires: httpx==0.27.0

import httpx
import json

BASE_URL = "http://localhost:8080"

test_cases = [
    {"features": [[5.1, 3.5, 1.4, 0.2]]},           # single input
    {"features": [[6.8, 2.8, 4.8, 1.4], [6.3, 2.9, 5.6, 1.8]]},  # batch of 2
    {"features": [[4.6, 3.1, 1.5, 0.2], [5.9, 3.0, 5.1, 1.8], [6.1, 2.8, 4.7, 1.2]]},  # batch of 3
]

print(f"{'Request':<10} {'Version':<10} {'Predictions':<20} {'Latency (ms)':<15}")
print("-" * 60)

for i, payload in enumerate(test_cases, 1):
    response = httpx.post(f"{BASE_URL}/predict", json=payload)
    data = response.json()
    print(
        f"{i:<10} "
        f"{data['model_version']:<10} "
        f"{str(data['predictions']):<20} "
        f"{data['latency_ms']:<15}"
    )
