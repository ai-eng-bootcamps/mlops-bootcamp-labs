"""
Analyze how evaluation window length affects promotion decision stability.

This demonstrates why rare-event evaluation requires longer windows.
"""
import pandas as pd
import numpy as np

df = pd.read_csv("evaluation_data.csv")

FP_COST = 50
FN_COST = 600


def expected_cost_for_window(df_window, model_col):
    """Compute expected cost for a model over a data window."""
    predictions = df_window[model_col].values
    actuals = df_window["is_fraud"].values
    fp = ((predictions == 1) & (actuals == 0)).sum()
    fn = ((predictions == 0) & (actuals == 1)).sum()
    return (fp * FP_COST) + (fn * FN_COST)


print("Promotion decision by evaluation window length:")
print(f"{'Window':<12} {'Champion Cost':>14} {'Challenger Cost':>16} {'Decision':>10} {'Fraud Events':>14}")
print("-" * 70)

# TODO 1: for each window length of 1, 2, 3, 5 and 7 days, take the rows of df
#         whose day is within the window and count its fraud events
# TODO 2: compute the expected cost of the champion and of the challenger over
#         that window with expected_cost_for_window()
# TODO 3: decide "PROMOTE" if the challenger's cost is lower, otherwise "REJECT",
#         and print one table row: window, both costs, decision, fraud events
raise NotImplementedError("Module 8: implement window_decisions - see the lab")

print("\n--- Key Insight ---")
print("With only ~46 fraud events per day (323 over 7 days with seed 42;")
print("38 on day 1, from a 0.1% fraud rate on 50K transactions),")
print("a single day's evaluation is dominated by noise. The promotion")
print("decision may flip between days because a few extra fraud events")
print("landing in one day vs another changes the FN count significantly.")
print("\nThis is why the interview answer emphasizes that evaluation")
print("window length depends on the event rate.")
