"""Populate Redis with simulated velocity features for 10,000 users."""
import redis
import random

r = redis.Redis(host="localhost", port=6379, db=0)

# Clear any existing data.
r.flushdb()

# For each user, store 7 velocity features as separate keys.
# This mirrors the fraud case study: txn_count_1h, txn_count_24h,
# spend_amount_1h, spend_amount_7d, unique_merchants_1h,
# unique_countries_24h, declined_count_24h.
FEATURE_KEYS = [
    "txn_count_1h",
    "txn_count_24h",
    "spend_amount_1h",
    "spend_amount_7d",
    "unique_merchants_1h",
    "unique_countries_24h",
    "declined_count_24h",
]

num_users = 10_000
pipe = r.pipeline()
for user_id in range(num_users):
    for key in FEATURE_KEYS:
        redis_key = f"user:{user_id}:{key}"
        value = round(random.uniform(0, 100), 2)
        pipe.set(redis_key, value)
    # Execute in batches to avoid memory issues.
    if user_id % 1000 == 0:
        pipe.execute()
        pipe = r.pipeline()

pipe.execute()
print(f"Seeded {num_users} users x {len(FEATURE_KEYS)} features = {num_users * len(FEATURE_KEYS)} keys")
