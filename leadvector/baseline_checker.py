# ==============================================================================
# Baseline Checks for Classification
# ==============================================================================
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    log_loss,
)

def baseline_checks(
    df: pd.DataFrame,
    target_col: str,
    test_size: float = 0.2,
    random_state: int = 42,
    monte_carlo_trials: int = 200,
):
    """
    Computes leakage-safe baselines for a multi-class classification task.
    - Majority-class baseline (train-set majority, evaluated on test-set)
    - Random-guess baseline using train-set class distribution
      (expected accuracy = sum_i p_i^2 + a Monte Carlo range)
    - Prior-only probabilistic baseline (same train priors for every sample):
      reports log loss + Brier score as reference

    Returns a dict of results and prints a compact report.
    """

    # 1) Train / Test split on target only (no features needed for baselines)
    y = df[target_col].copy()
    # Keep stratify to preserve class proportions
    y_train, y_test = train_test_split(
        y, test_size=test_size, random_state=random_state, stratify=y
    )

    # Ensure labels are treated consistently
    classes = sorted(y_train.unique().tolist(), key=lambda x: str(x))
    class_to_index = {c: i for i, c in enumerate(classes)}
    n_classes = len(classes)

    # 2) Class priors from TRAIN (to avoid leakage)
    prior_counts = y_train.value_counts().reindex(classes, fill_value=0)
    priors = (prior_counts / prior_counts.sum()).values # array aligned to `classes`

    # 3) Majority-class baseline (learned from TRAIN)
    majority_class = prior_counts.idxmax()
    maj_pred = np.full_like(y_test.values, fill_value=majority_class)
    maj_acc = accuracy_score(y_test, maj_pred)
    maj_bal_acc = balanced_accuracy_score(y_test, maj_pred)
    maj_report = classification_report(
        y_test, maj_pred, labels=classes, zero_division=0
    )
    maj_cm = confusion_matrix(y_test, maj_pred, labels=classes)

    # 4) Random-guess baseline using TRAIN priors
    # Expected accuracy (analytical): sum_i p_i^2
    expected_random_acc = float(np.sum(priors ** 2))

    # Monte Carlo to show variability (still no leakage; priors from TRAIN)
    rng = np.random.default_rng(random_state)
    mc_accs = []
    for _ in range(monte_carlo_trials):
        rand_pred = rng.choice(classes, size=len(y_test), p=priors)
        mc_accs.append(accuracy_score(y_test, rand_pred))
    mc_accs = np.array(mc_accs)
    mc_mean = mc_accs.mean()
    mc_q05, mc_q95 = np.quantile(mc_accs, [0.05, 0.95])

    # 5) Prior-only probabilistic baseline
    # Predict the same probability vector (the priors) for every sample.
    prob_matrix = np.tile(priors, (len(y_test), 1))
    ll = log_loss(y_test, prob_matrix, labels=classes)

    # Multi-class Brier score: average squared error over all classes
    y_onehot = pd.get_dummies(y_test).reindex(columns=classes, fill_value=0).values
    brier = np.mean(np.sum((prob_matrix - y_onehot) ** 2, axis=1))


    # 6) Print a compact report
    print("\n============================")
    print("Leakage-Safe Baseline Report")
    print("============================")
    print(f"Classes: {classes}")
    print("\nTrain Priors (used for baselines):")
    for c, p in zip(classes, priors):
        print(f" {c}: {p:.4f}")

    print("\n--- Majority-Class Baseline (from TRAIN, eval on TEST) ---")
    print(f"Majority class: {majority_class}")
    print(f"Accuracy: {maj_acc:.4f}")
    print(f"Balanced Accuracy: {maj_bal_acc:.4f}")
    print("\nPer-class precision/recall/F1 (TEST):")
    print(maj_report)
    print("Confusion Matrix [rows=true, cols=pred]:")
    print(pd.DataFrame(maj_cm, index=[f"true_{c}" for c in classes],
    columns=[f"pred_{c}" for c in classes]))

    print("\n--- Random-Guess Baseline (TRAIN priors) ---")
    print(f"Expected Accuracy (sum p_i^2): {expected_random_acc:.4f}")
    print(f"Monte Carlo mean accuracy: {mc_mean:.4f}")
    print(f"Monte Carlo 5%-95% range: [{mc_q05:.4f}, {mc_q95:.4f}]")

    print("\n--- Prior-Only Probabilistic Baseline ---")
    print(f"Log Loss: {ll:.4f} (lower is better)")
    print(f"Brier Score: {brier:.4f} (lower is better)")
    print("\nUse these as benchmarks. Your model should beat:")
    print("- Majority-class accuracy (ideally by a healthy margin)")
    print("- Expected random accuracy")
    print("- And achieve lower log loss / Brier than prior-only probabilities")

    return {
        "classes": classes,
        "train_priors": priors,
        "majority_class": majority_class,
        "majority_accuracy": maj_acc,
        "majority_balanced_accuracy": maj_bal_acc,
        "majority_classification_report": maj_report,
        "majority_confusion_matrix": maj_cm,
        "random_expected_accuracy": expected_random_acc,
        "random_mc_mean_accuracy": mc_mean,
        "random_mc_interval_5_95": (mc_q05, mc_q95),
        "prior_only_log_loss": ll,
        "prior_only_brier": brier,
    }
