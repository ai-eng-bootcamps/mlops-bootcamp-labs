"""
Evaluate champion vs challenger using expected dollar cost.

Your task: implement the cost function and promotion decision logic.
"""
import pandas as pd
import numpy as np

# Load the evaluation data.
df = pd.read_csv("evaluation_data.csv")

# Cost parameters (from the business).
FP_COST = 50    # Cost of blocking a legitimate transaction
FN_COST = 600   # Cost of missing a fraudulent transaction


def compute_confusion_matrix(predictions, actuals):
    """Compute TP, FP, TN, FN counts."""
    tp = ((predictions == 1) & (actuals == 1)).sum()
    fp = ((predictions == 1) & (actuals == 0)).sum()
    tn = ((predictions == 0) & (actuals == 0)).sum()
    fn = ((predictions == 0) & (actuals == 1)).sum()
    return tp, fp, tn, fn


def compute_expected_cost(fp_count, fn_count):
    """
    Compute the total expected dollar cost.

    This is the promotion criterion: the model with lower expected cost wins.
    """
    # TODO: Implement this function.
    # The cost function is: (false positives x $50) + (false negatives x $600)
    raise NotImplementedError(
        "Implement the TODO in compute_expected_cost: "
        "return (fp_count * FP_COST) + (fn_count * FN_COST)"
    )


def compute_metrics(predictions, actuals, model_name):
    """Compute all relevant metrics for a model."""
    tp, fp, tn, fn = compute_confusion_matrix(predictions, actuals)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    fn_rate = fn / (fn + tp) if (fn + tp) > 0 else 0
    fp_rate = fp / (fp + tn) if (fp + tn) > 0 else 0

    cost = compute_expected_cost(fp, fn)

    print(f"\n{'='*50}")
    print(f"  {model_name}")
    print(f"{'='*50}")
    print(f"  True Positives (fraud caught):    {tp:>6,}")
    print(f"  False Positives (legit blocked):  {fp:>6,}")
    print(f"  False Negatives (fraud missed):   {fn:>6,}")
    print(f"  True Negatives (legit approved):  {tn:>6,}")
    print(f"  ---")
    print(f"  Precision:                        {precision:.4f}")
    print(f"  Recall:                           {recall:.4f}")
    print(f"  FN Rate (miss rate):              {fn_rate:.4f}")
    print(f"  ---")
    print(f"  Expected Cost:                    ${cost:,.0f}")

    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": precision, "recall": recall,
        "fn_rate": fn_rate, "cost": cost,
    }


# --- Evaluate both models on the full 7-day window ---
print("\n" + "=" * 60)
print("  FULL 7-DAY EVALUATION")
print("=" * 60)

champion = compute_metrics(
    df["champion_predicts_fraud"].values,
    df["is_fraud"].values,
    "Champion (v2.0)",
)

challenger = compute_metrics(
    df["challenger_predicts_fraud"].values,
    df["is_fraud"].values,
    "Challenger (v2.1)",
)

# --- Promotion Decision ---
print("\n" + "=" * 60)
print("  PROMOTION DECISION")
print("=" * 60)

# TODO: Implement the promotion decision.
# Criteria:
# 1. Challenger expected cost must be LOWER than champion expected cost.
# 2. Hard ceiling: challenger FN rate must not exceed champion FN rate by more
#    than 0.05 in absolute terms (+5 percentage points, not +5% relative).
#    (Even if cost improves, we reject if FN rate increases too much.)
# 3. Print the decision with justification.

cost_improvement = champion["cost"] - challenger["cost"]
fn_rate_change = challenger["fn_rate"] - champion["fn_rate"]

print(f"\n  Cost difference: ${cost_improvement:,.0f} (positive = challenger is cheaper)")
print(f"  FN rate change:  {fn_rate_change:+.4f} (negative = challenger catches more fraud)")

# TODO: Apply both criteria and print "PROMOTE" or "REJECT" with reason.
