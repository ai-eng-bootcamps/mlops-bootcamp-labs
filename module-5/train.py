# train.py
# requires: scikit-learn==1.7.2, pandas==2.3.3, numpy==2.3.2
import pickle

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

np.random.seed(42)
N = 2000

# Synthetic credit transaction features
age = np.random.normal(40, 12, N).clip(18, 80).astype(int)
transaction_amount = np.random.exponential(scale=150, size=N).clip(1.0, 5000.0)
days_since_last_login = np.random.exponential(scale=7, size=N).clip(0, 90).astype(int)
num_transactions_30d = np.random.poisson(lam=15, size=N).clip(0, 100)
merchant_categories = np.random.choice(
    ["grocery", "gas_station", "restaurant", "online_retail", "travel"],
    size=N,
    p=[0.35, 0.10, 0.25, 0.20, 0.10],
)

# Numeric encoding for training (Evidently uses original string column for drift)
category_map = {
    "grocery": 0,
    "gas_station": 1,
    "restaurant": 2,
    "online_retail": 3,
    "travel": 4,
}
merchant_cat_encoded = np.array([category_map[c] for c in merchant_categories])

# Fraud probability: high amounts + recent login + gas station → higher risk
fraud_logit = (
    -3.0
    + 0.008 * transaction_amount
    - 0.04 * days_since_last_login
    + 0.4 * (merchant_cat_encoded == 1)  # gas station flag
    + 0.015 * num_transactions_30d
)
fraud_prob = 1.0 / (1.0 + np.exp(-fraud_logit))
is_fraud = (np.random.uniform(size=N) < fraud_prob).astype(int)

# TODO 1: build reference_df, a DataFrame of the five features only (no label):
#         age, transaction_amount, days_since_last_login, num_transactions_30d
#         and merchant_category, which keeps its original strings
#         (merchant_categories), not the numeric encoding
# TODO 2: save it as reference_data.csv, without the index
# TODO 3: print the "Reference dataset: ... rows saved to reference_data.csv"
#         line with the row count
raise NotImplementedError("Module 5: implement save_reference - see the lab")

# Train model on numeric features
X = pd.DataFrame(
    {
        "age": age,
        "transaction_amount": transaction_amount,
        "days_since_last_login": days_since_last_login,
        "num_transactions_30d": num_transactions_30d,
        "merchant_cat_encoded": merchant_cat_encoded,
    }
)
y = is_fraud

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced")
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("\nModel evaluation on test set:")
print(classification_report(y_test, y_pred, target_names=["legitimate", "fraud"]))

with open("model.pkl", "wb") as f:
    pickle.dump(model, f)
print("Model saved to model.pkl")

# Print baseline feature statistics for reference
print("\nReference feature statistics (training baseline):")
print(reference_df.describe().round(2))
