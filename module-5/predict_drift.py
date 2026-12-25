# predict_drift.py
# requires: scikit-learn==1.7.2, pandas==2.3.3, numpy==2.3.2, scipy==1.16.1
import pickle

import pandas as pd
from scipy import stats

CATEGORY_MAP = {"grocery": 0, "gas_station": 1, "restaurant": 2, "online_retail": 3, "travel": 4}
NUMERIC_COLS = ["age", "transaction_amount", "days_since_last_login", "num_transactions_30d"]

with open("model.pkl", "rb") as f:
    model = pickle.load(f)


def fraud_scores(path: str) -> pd.Series:
    df = pd.read_csv(path)
    X = df[NUMERIC_COLS].copy()
    X["merchant_cat_encoded"] = df["merchant_category"].map(CATEGORY_MAP)
    return pd.Series(model.predict_proba(X)[:, 1])


# TODO 1: score reference_data.csv and current_data.csv with fraud_scores(), as
#         ref_scores and cur_scores
# TODO 2: print the comparison table: the mean score, then the share of rows
#         scored above 0.5, each for the reference and for the current data
# TODO 3: compute the two-sample KS statistic of the two sets of scores and print
#         it, followed by the DRIFT-004 thresholds to compare it against
raise NotImplementedError("Module 5: implement compare_scores - see the lab")
