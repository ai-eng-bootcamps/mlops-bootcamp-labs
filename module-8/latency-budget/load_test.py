"""Locust load test for the fraud scoring service."""
import random
from locust import HttpUser, task, between


class FraudScoringUser(HttpUser):
    wait_time = between(0.01, 0.05)  # Aggressive load

    @task
    def score_transaction(self):
        payload = {
            "user_id": random.randint(0, 9999),
            "transaction_amount": round(random.uniform(1.0, 5000.0), 2),
            "merchant_category": random.choice([5411, 5812, 5999, 7011, 4111]),
            "card_present": random.choice([True, False]),
        }
        self.client.post("/score", json=payload)
