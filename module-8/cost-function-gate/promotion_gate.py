"""
Complete champion/challenger promotion gate.

This function encapsulates the full decision logic that would run
at the end of an evaluation window in production.
"""
import pandas as pd
import numpy as np


def promotion_gate(
    champion_predictions: np.ndarray,
    challenger_predictions: np.ndarray,
    actuals: np.ndarray,
    fp_cost: float = 50.0,
    fn_cost: float = 600.0,
    fn_rate_ceiling: float = 0.05,
    min_fraud_events: int = 200,
) -> dict:
    """
    Evaluate whether the challenger should be promoted to champion.

    Args:
        champion_predictions: Binary predictions from champion model.
        challenger_predictions: Binary predictions from challenger model.
        actuals: Ground-truth labels (1 = fraud, 0 = legitimate).
        fp_cost: Dollar cost per false positive.
        fn_cost: Dollar cost per false negative.
        fn_rate_ceiling: Maximum allowed absolute increase in FN rate
            (0.05 = +5 percentage points, not +5% relative). Hard constraint.
        min_fraud_events: Minimum fraud events required for a valid evaluation.

    Returns:
        dict with keys: decision, reason, champion_cost, challenger_cost,
        cost_improvement, fn_rate_change, fraud_events.
    """
    # TODO 1: count the actual fraud events into fraud_events
    # TODO 2: if there are fewer than min_fraud_events, return the result dict
    #         now: decision "INSUFFICIENT_DATA", a reason giving both numbers,
    #         None for the two costs, the cost improvement and the FN rate
    #         change, and fraud_events as an int
    raise NotImplementedError("Module 8: implement min_events_guard - see the lab")

    # Compute confusion matrices.
    champ_tp = ((champion_predictions == 1) & (actuals == 1)).sum()
    champ_fp = ((champion_predictions == 1) & (actuals == 0)).sum()
    champ_fn = ((champion_predictions == 0) & (actuals == 1)).sum()

    chall_tp = ((challenger_predictions == 1) & (actuals == 1)).sum()
    chall_fp = ((challenger_predictions == 1) & (actuals == 0)).sum()
    chall_fn = ((challenger_predictions == 0) & (actuals == 1)).sum()

    # TODO 1: compute champion_cost and challenger_cost: false positives times
    #         fp_cost plus false negatives times fn_cost; cost_improvement is
    #         the champion's cost minus the challenger's
    # TODO 2: compute each model's FN rate, FN / (FN + TP), or 0 when there is
    #         no fraud; fn_rate_change is the challenger's minus the champion's
    raise NotImplementedError("Module 8: implement expected_costs - see the lab")

    # Every result dict has the seven keys the docstring lists.
    # TODO 1: criterion 1 - if the cost did not improve (cost_improvement is zero
    #         or negative), return decision "REJECT" with a reason giving both
    #         costs
    # TODO 2: criterion 2 - if fn_rate_change is above fn_rate_ceiling, return
    #         "REJECT" with a reason giving the increase, the ceiling and the
    #         cost improvement that was not enough
    # TODO 3: otherwise return "PROMOTE" with a reason giving the saving and the
    #         FN rate change
    raise NotImplementedError("Module 8: implement promotion_criteria - see the lab")


# --- Run the gate ---
if __name__ == "__main__":
    df = pd.read_csv("evaluation_data.csv")

    result = promotion_gate(
        champion_predictions=df["champion_predicts_fraud"].values,
        challenger_predictions=df["challenger_predicts_fraud"].values,
        actuals=df["is_fraud"].values,
    )

    print("\n" + "=" * 60)
    print("  PROMOTION GATE RESULT")
    print("=" * 60)
    for key, value in result.items():
        if isinstance(value, float):
            print(f"  {key:<20}: {value:,.2f}")
        else:
            print(f"  {key:<20}: {value}")
