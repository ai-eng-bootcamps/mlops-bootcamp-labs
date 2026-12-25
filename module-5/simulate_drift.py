# simulate_drift.py
# requires: pandas==2.3.3, numpy==2.3.2
import numpy as np
import pandas as pd

np.random.seed(99)
N = 800  # smaller production window sample

# TODO 1: age, minimal drift: a normal distribution whose mean moved only from
#         40 to 40.5, with the same spread, clip and integer cast as in train.py
# TODO 2: transaction_amount, major drift: an exponential with about twice the
#         training scale (310 instead of 150), clipped to 1.0-5000.0
# TODO 3: days_since_last_login, major drift: replace the exponential with two
#         groups, 45% who logged in within the last few days and 55% who have
#         been away for 30 to 90 days
# TODO 4: num_transactions_30d, moderate drift: a Poisson with a slightly higher
#         rate (16.5 instead of 15), clipped to 0-100
# TODO 5: merchant_categories, moderate drift: the same five categories, with the
#         gas_station share raised from 0.10 to 0.24
raise NotImplementedError("Module 5: implement drifted_features - see the lab")

current_df = pd.DataFrame(
    {
        "age": age,
        "transaction_amount": transaction_amount,
        "days_since_last_login": days_since_last_login,
        "num_transactions_30d": num_transactions_30d,
        "merchant_category": merchant_categories,
    }
)
current_df.to_csv("current_data.csv", index=False)
print(f"Production dataset: {len(current_df)} rows saved to current_data.csv")

# Print distribution comparison
reference_df = pd.read_csv("reference_data.csv")
print("\nMean value comparison (reference vs current):")
print(
    f"  {'Feature':<28} {'Reference':>12} {'Current':>12} {'Change':>10}"
)
print(f"  {'-' * 65}")
for col in ["age", "transaction_amount", "days_since_last_login", "num_transactions_30d"]:
    ref_mean = reference_df[col].mean()
    cur_mean = current_df[col].mean()
    pct = (cur_mean - ref_mean) / ref_mean * 100
    print(f"  {col:<28} {ref_mean:>12.2f} {cur_mean:>12.2f} {pct:>+9.1f}%")

print("\nMerchant category distribution (reference vs current):")
print(f"  {'Category':<18} {'Reference %':>12} {'Current %':>12} {'Change':>10}")
print(f"  {'-' * 55}")
ref_cats = reference_df["merchant_category"].value_counts(normalize=True)
cur_cats = current_df["merchant_category"].value_counts(normalize=True)
for cat in ["grocery", "gas_station", "restaurant", "online_retail", "travel"]:
    ref_pct = ref_cats.get(cat, 0) * 100
    cur_pct = cur_cats.get(cat, 0) * 100
    print(f"  {cat:<18} {ref_pct:>11.1f}% {cur_pct:>11.1f}% {cur_pct - ref_pct:>+9.1f}pp")
