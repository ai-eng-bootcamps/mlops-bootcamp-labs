"""
Generate simulated champion/challenger evaluation data.

Simulates 7 days of predictions from both models with eventual ground-truth
labels (confirmed fraud or confirmed legitimate).
"""
import numpy as np
import pandas as pd

np.random.seed(42)

# Simulation parameters.
transactions_per_day = 50_000
fraud_rate = 0.001  # 0.1% of transactions are fraud
evaluation_days = 7
total_transactions = transactions_per_day * evaluation_days

# Ground truth: which transactions are actually fraudulent.
is_fraud = np.random.binomial(1, fraud_rate, total_transactions)
print(f"Total transactions: {total_transactions:,}")
print(f"Actual fraud events: {is_fraud.sum():,} ({is_fraud.mean()*100:.2f}%)")

# Champion model (v2.0): established, well-calibrated.
# Precision ~0.95, Recall ~0.72
champion_threshold = 0.5
champion_scores = np.where(
    is_fraud == 1,
    np.random.beta(4.5, 3, total_transactions),   # fraud: scores tend high
    np.random.beta(1.5, 16.5, total_transactions), # legit: scores tend low
)
champion_predicts_fraud = (champion_scores > champion_threshold).astype(int)

# Challenger model (v2.1): higher recall, slightly lower precision.
# Precision ~0.91, Recall ~0.78
challenger_threshold = 0.45
challenger_scores = np.where(
    is_fraud == 1,
    np.random.beta(4.1, 2.8, total_transactions),  # fraud: more mass above threshold (better recall)
    np.random.beta(1.8, 19, total_transactions),   # legit: slightly more false positives
)
challenger_predicts_fraud = (challenger_scores > challenger_threshold).astype(int)

# Assign each transaction to a day (for windowed analysis).
day = np.repeat(np.arange(1, evaluation_days + 1), transactions_per_day)

# Build the evaluation dataframe.
df = pd.DataFrame({
    "day": day,
    "is_fraud": is_fraud,
    "champion_predicts_fraud": champion_predicts_fraud,
    "challenger_predicts_fraud": challenger_predicts_fraud,
    "champion_score": champion_scores,
    "challenger_score": challenger_scores,
})

df.to_csv("evaluation_data.csv", index=False)
print(f"\nSaved evaluation_data.csv ({len(df):,} rows)")
print(f"\nChampion predictions: {champion_predicts_fraud.sum():,} flagged as fraud")
print(f"Challenger predictions: {challenger_predicts_fraud.sum():,} flagged as fraud")
