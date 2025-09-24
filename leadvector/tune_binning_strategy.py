import numpy as np
import pandas as pd
from typing import Any, Dict, Literal, Optional, Sequence, Union

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
from xgboost import XGBClassifier
import argparse
import os

# ==============================================================================
# HELPER FUNCTIONS (Adapted from your notebook)
# ==============================================================================

def winsorize(series: pd.Series, upper_q=0.99):
    """Caps the upper tail of a series to handle extreme outliers."""
    return series.clip(upper=series.quantile(upper_q))

def make_edges(
    y_train: pd.Series,
    bins: int,
    mode: Literal["quantile", "log_width"],
    winsorize_upper_q: Optional[float] = 0.99,
) -> np.ndarray:
    """Return monotonically increasing bin edges (length = bins+1)."""
    y = y_train.dropna()
    if winsorize_upper_q is not None:
        y = winsorize(y, upper_q=winsorize_upper_q)
    
    y_min, y_max = float(y.min()), float(y.max())

    if mode == "quantile":
        qs = np.linspace(0, 1, bins + 1)
        edges = y.quantile(qs).to_numpy()
        edges[0] = -np.inf # Ensure the lowest values are included
        edges[-1] = np.inf # Keep last open-ended for stability
        # Ensure edges are unique
        edges = np.unique(edges)
        return edges

    if mode == "log_width":
        eps = 1e-6
        lo = max(eps, y[y > 0].min() if (y > 0).any() else eps)
        hi = max(lo * 10, y_max)
        # We create bins-1 edges, then add the start and end
        edges = np.geomspace(lo, hi, bins)
        edges = np.concatenate(([-np.inf], edges, [np.inf]))
        edges = np.unique(edges)
        return edges

    raise ValueError("Unknown edges mode")

def bin_target_with_edges(y: pd.Series, edges: np.ndarray) -> pd.Series:
    """Creates string labels for bins based on edges."""
    # FIX: Robustly create labels, handling -inf and +inf explicitly to prevent OverflowError.
    labels = []
    for i in range(len(edges) - 1):
        lower = edges[i]
        upper = edges[i+1]

        if lower == -np.inf:
            # First bin label (e.g., "<= 50")
            label = f"<= {int(upper)}"
        elif upper == np.inf:
            # Last bin label (e.g., "> 100")
            label = f"> {int(lower)}"
        else:
            # Middle bin labels (e.g., "51-100")
            label = f"{int(lower) + 1}-{int(upper)}"
        labels.append(label)

    cats = pd.cut(y, bins=edges, labels=labels, include_lowest=True, right=True)
    return cats.astype(str)

def compute_sample_weights(y_labels: pd.Series):
    """Calculates balanced class weights."""
    classes = np.unique(y_labels)
    weights = compute_class_weight("balanced", classes=classes, y=y_labels)
    return y_labels.map(dict(zip(classes, weights))).values

# ==============================================================================
# MAIN EXPERIMENT RUNNER
# ==============================================================================

def run_binning_experiment(
    df: pd.DataFrame,
    target_col: str,
    numerical_features: list,
    categorical_features: list,
    strategies_to_test: list,
    n_splits: int = 5,
    random_state: int = 42,
):
    """
    Runs a CV experiment to test different binning strategies.
    """
    # Use only labeled data for this experiment
    work = df.dropna(subset=[target_col]).copy()
    
    # FIX: Filter feature lists to only use columns that exist in the dataframe
    existing_numerical = [f for f in numerical_features if f in work.columns]
    existing_categorical = [f for f in categorical_features if f in work.columns]
    
    X_full = work[existing_numerical + existing_categorical]
    y_full = work[target_col]

    # Define the feature preprocessor once using the filtered lists
    preprocessor = ColumnTransformer([
            ("num", StandardScaler(), existing_numerical),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=True), existing_categorical)
        ], remainder="drop")

    results = []

    print(f"Starting experiment with {len(strategies_to_test)} strategies...")
    for i, strategy in enumerate(strategies_to_test):
        mode = strategy["mode"]
        
        # --- Determine binning strategy ---
        if mode == 'explicit':
            bins = len(strategy['edges']) - 1
            print(f"\n({i+1}/{len(strategies_to_test)}) Testing Strategy: explicit with {bins} bins")
            temp_edges = np.array(strategy['edges'])
        else: # quantile or log_width
            bins = strategy["bins"]
            print(f"\n({i+1}/{len(strategies_to_test)}) Testing Strategy: {mode} with {bins} bins")
            temp_edges = make_edges(y_full, bins=bins, mode=mode)

        y_binned_for_split = bin_target_with_edges(y_full, temp_edges)
        
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        fold_metrics = []

        for fold, (train_idx, valid_idx) in enumerate(skf.split(X_full, y_binned_for_split)):
            X_train, X_valid = X_full.iloc[train_idx], X_full.iloc[valid_idx]
            y_train_cont, y_valid_cont = y_full.iloc[train_idx], y_full.iloc[valid_idx]

            if mode == 'explicit':
                edges = temp_edges
            else:
                edges = make_edges(y_train_cont, bins=bins, mode=mode)
            
            y_train_str = bin_target_with_edges(y_train_cont, edges)
            y_valid_str = bin_target_with_edges(y_valid_cont, edges)

            le = LabelEncoder()
            y_train = le.fit_transform(y_train_str)
            valid_classes_in_train = [c for c in np.unique(y_valid_str) if c in le.classes_]
            y_valid = le.transform([c for c in y_valid_str if c in valid_classes_in_train])
            
            # Filter validation set to only include classes seen during training
            X_valid = X_valid[[c in valid_classes_in_train for c in y_valid_str]]

            clf = XGBClassifier(random_state=random_state, tree_method="hist", n_jobs=4)
            pipe = Pipeline([("preprocessor", preprocessor), ("classifier", clf)])
            
            w_train = compute_sample_weights(y_train_str)
            pipe.fit(X_train, y_train, classifier__sample_weight=w_train)

            y_pred = pipe.predict(X_valid)
            f1_w = f1_score(y_valid, y_pred, average="weighted", zero_division=0)
            fold_metrics.append(f1_w)
            print(f"  Fold {fold+1}/{n_splits}, F1-Weighted: {f1_w:.4f}")

        mean_f1 = np.mean(fold_metrics)
        
        strategy_name = f"{mode}_{bins}_bins"
        if mode == 'explicit':
            strategy_name = f"explicit_{bins}_bins"

        results.append({
            "Strategy": strategy_name,
            "F1_Weighted_CV": mean_f1,
            "Bins": bins,
            "Mode": mode,
            "Final_Edges": str(np.round(edges, 2).tolist())
        })

    summary_df = pd.DataFrame(results).sort_values("F1_Weighted_CV", ascending=False).reset_index(drop=True)
    return summary_df

# ==============================================================================
# MAIN EXECUTION BLOCK
# ==============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Find the best binning strategy for fleet size prediction.")
    parser.add_argument('--csv_path', type=str, default="notebooks/output/com_dnb_polk_havill.csv",
                        help='Path to the input CSV file.')
    args = parser.parse_args()

    # --- Configuration ---
    TARGET_COL = "fleet_size"
    RESULTS_DIR = "results"
    
    NUMERICAL_FEATURES = [
        "employees_here", "employees_total", "sales_volume_dollars",
        "sales_volume_local", "year_started", "is_subsidiary", "is_active",
        "tac_latitude", "tac_longitude"
    ]
    CATEGORICAL_FEATURES = [
        "country_name", "naics1", "sic_1", "line_of_business",
        "legal_status_code", "status_code", "state_code"
    ]

    # --- DEFINE STRATEGIES TO TEST ---
    STRATEGIES = [
        # Quantile strategies
        {"mode": "quantile", "bins": 3},
        {"mode": "quantile", "bins": 5},
        {"mode": "quantile", "bins": 7},
        {"mode": "quantile", "bins": 10},
        # Logarithmic strategies
        {"mode": "log_width", "bins": 3},
        {"mode": "log_width", "bins": 5},
        {"mode": "log_width", "bins": 7},
        {"mode": "log_width", "bins": 10},
        # Explicit (custom) strategies based on domain knowledge
        {"mode": "explicit", "edges": [-np.inf, 10, 50, np.inf]},
        {"mode": "explicit", "edges": [-np.inf, 5, 15, 50, 100, np.inf]},
    ]

    # --- Load Data ---
    print(f"Loading data from {args.csv_path}...")
    df = pd.read_csv(args.csv_path, low_memory=False)

    # --- Run Experiment ---
    summary_results = run_binning_experiment(
        df=df,
        target_col=TARGET_COL,
        numerical_features=NUMERICAL_FEATURES,
        categorical_features=CATEGORICAL_FEATURES,
        strategies_to_test=STRATEGIES
    )

    # --- Save and Print Results ---
    os.makedirs(RESULTS_DIR, exist_ok=True)
    output_path = os.path.join(RESULTS_DIR, "binning_strategy_results.csv")
    summary_results.to_csv(output_path, index=False)

    print("\n======================================")
    print("      Binning Strategy Results      ")
    print("======================================")
    print(summary_results)
    print(f"\nFull results saved to '{output_path}'")

