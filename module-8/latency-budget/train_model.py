"""Train a small GradientBoostingClassifier and save it."""
import numpy as np
import pickle
from sklearn.ensemble import GradientBoostingClassifier

# Generate synthetic training data: 7 velocity features + 3 transaction features = 10 features.
# Feature scales match what the server feeds at request time:
# velocity features from Redis are 0-100 (see seed_redis.py), and the payload
# features are transaction_amount (1-5000), merchant_category (MCC code),
# and card_present (0/1) - see load_test.py.
np.random.seed(42)
n_samples = 10_000
velocity = np.random.uniform(0, 100, (n_samples, 7))
transaction_amount = np.random.uniform(1.0, 5000.0, (n_samples, 1))
merchant_category = np.random.choice(
    [5411, 5812, 5999, 7011, 4111], (n_samples, 1)
).astype(float)
card_present = np.random.randint(0, 2, (n_samples, 1)).astype(float)
X = np.hstack([velocity, transaction_amount, merchant_category, card_present])
# Simulate: fraud is more likely when velocity features are high.
# Velocity features are on a 0-100 scale, so divide by 100 to normalize.
fraud_score = (X[:, 0] * 0.3 + X[:, 1] * 0.2 + X[:, 4] * 0.3) / 100 + np.random.normal(0, 0.1, n_samples)
y = (fraud_score > 0.5).astype(int)

model = GradientBoostingClassifier(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.1,
    random_state=42,
)
model.fit(X, y)

with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

print(f"Model trained: {model.n_estimators} trees, {X.shape[1]} features")
print(f"Training accuracy: {model.score(X, y):.3f}")
