import pandas as pd
import numpy as np
import argparse
import os
import sys

# --- Add project root to Python path ---
# This allows for imports from other modules in the project (e.g., utils)
try:
    # Get the directory where this script is located (e.g., /path/to/project_root/leadvector)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    # Assuming the script is in a subdirectory (like 'leadvector'), go one level up to get the project root.
    project_root = os.path.dirname(script_dir)
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
        print(f"Added '{project_root}' to Python path.")
except NameError:
    # This block is for interactive environments like notebooks where __file__ is not defined.
    print("Running in an interactive environment. Assuming project root is the current working directory.")
    project_root = os.getcwd()
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
        print(f"Added '{project_root}' to Python path.")


from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import make_scorer, f1_score, roc_auc_score
from xgboost import XGBClassifier

# ==============================================================================
# 1. HELPER FUNCTIONS
# ==============================================================================

def to_sector(code):
    """Converts a detailed NAICS code to its 2-digit sector code for grouping."""
    c = str(code).strip()
    if not c.isdigit() or len(c) < 2:
        return "UNK"  # Unknown or invalid format
    
    two = int(c[:2])
    if 31 <= two <= 33: return "31-33 (Manufacturing)"
    if 44 <= two <= 45: return "44-45 (Retail Trade)"
    if 48 <= two <= 49: return "48-49 (Transportation and Warehousing)"
    return f"{two:02d}"

# ==============================================================================
# 2. BINNING STRATEGY DEFINITIONS
# ==============================================================================

def quantile_bins(df, naics_col, n_bins=20):
    """
    Strategy A: Quantile Binning (Equal Counts)
    Groups NAICS codes into bins with a roughly equal number of companies.
    """
    print(f"Applying Quantile Binning with {n_bins} bins...")
    counts = df[naics_col].value_counts().reset_index()
    counts.columns = ["naics", "cnt"]
    counts["cum"] = counts["cnt"].cumsum()
    total = counts["cnt"].sum()
    
    # Assign bin ID based on cumulative count
    counts["bin"] = np.floor(n_bins * counts["cum"] / (total + 1e-9)).clip(0, n_bins - 1).astype(int)
    mapper = counts.set_index("naics")["bin"].to_dict()
    return df[naics_col].map(mapper)

def topk_tail_bins(df, naics_col, n_bins=20, k=5):
    """
    Strategy B: Top-K + Tail
    Isolates the top K most frequent NAICS codes into their own bins and
    bins the remaining "tail" codes.
    """
    print(f"Applying Top-K + Tail Binning with k={k} and {n_bins - k} tail bins...")
    df = df.copy()
    counts = df[naics_col].value_counts()
    topk = counts.index[:k]
    
    # Assign top-k codes to bins 0 to k-1
    topk_map = {code: i for i, code in enumerate(topk)}
    df["bin"] = df[naics_col].map(topk_map)
    
    # Identify and bin the tail
    tail_mask = df["bin"].isna()
    if tail_mask.any():
        tail_df = df[tail_mask]
        tail_counts = tail_df[naics_col].value_counts().reset_index()
        tail_counts.columns = ["naics", "cnt"]
        tail_counts["cum"] = tail_counts["cnt"].cumsum()
        total = tail_counts["cnt"].sum()
        
        # Bin the tail codes into the remaining bins
        tail_counts["bin"] = np.floor((n_bins - k) * tail_counts["cum"] / (total + 1e-9)).clip(0, n_bins - k - 1).astype(int) + k
        tail_map = tail_counts.set_index("naics")["bin"].to_dict()
        df.loc[tail_mask, "bin"] = df.loc[tail_mask, naics_col].map(tail_map)
        
    return df["bin"]

def supervised_bins(train_df, naics_col, target_col, n_bins=20, min_count=30):
    """
    Strategy C: Supervised Binning (Target-Aware)
    Groups NAICS codes based on their average target value. This must be done
    within each fold of cross-validation to prevent data leakage.
    """
    df = train_df.copy()
    df["naics_str"] = df[naics_col].astype(str)
    
    # For rare NAICS codes, fall back to their 3-digit subsector
    df["naics3"] = df["naics_str"].str[:3]
    counts6 = df["naics_str"].value_counts()
    use6 = df["naics_str"].map(counts6) >= min_count
    df["grp"] = np.where(use6, df["naics_str"], df["naics3"])

    # Group by the NAICS code (or subsector) and calculate the mean target value
    agg = df.groupby("grp").agg(n=("grp", "size"), ybar=(target_col, "mean")).reset_index()
    agg = agg.sort_values(["ybar", "n"], ascending=[True, False])
    
    # Create bins based on sorted target means
    agg["cum_n"] = agg["n"].cumsum()
    total = agg["n"].sum()
    agg["bin_id"] = np.floor(n_bins * agg["cum_n"] / (total + 1e-9)).clip(0, n_bins - 1).astype(int)
    
    # Create a mapping from naics_code to the new bin_id
    grp_to_bin = agg.set_index("grp")["bin_id"]
    mapper = df.set_index('grp')['naics_str'].map(grp_to_bin)
    return mapper.to_dict()


# ==============================================================================
# 3. EVALUATION AND SUMMARY FUNCTIONS
# ==============================================================================

def evaluate_strategy(df, numerical_cols, categorical_cols, target_col, bin_func, name, is_supervised=False):
    """
    Evaluates a binning strategy using stratified k-fold cross-validation.
    """
    print(f"\n--- Evaluating: {name} ---")
    df = df.copy()
    
    # Define feature sets for the pipeline
    X = df[numerical_cols + categorical_cols]
    y = df[target_col]

    # All categorical features for the final model will include the new bin
    # and exclude the original naics1.
    categorical_features_for_model = ["naics_bin"] + [c for c in categorical_cols if c != 'naics1']

    preprocessor = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features_for_model)],
        remainder="passthrough"  # This will pass through all other columns (i.e., numerical_cols)
    )

    model = Pipeline([
        ("prep", preprocessor),
        ("clf", XGBClassifier(
            objective="multi:softprob",
            eval_metric="mlogloss",
            random_state=42
        ))
    ])
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    if not is_supervised:
        # For unsupervised methods, binning can be done once before CV
        X_binned = X.copy()
        X_binned["naics_bin"] = bin_func(df, "naics1").astype(str)
        X_model = X_binned.drop(columns=["naics1"])
        
        f1_scores = cross_val_score(model, X_model, y, cv=cv, scoring=make_scorer(f1_score, average="weighted"))
        auc_scores = cross_val_score(model, X_model, y, cv=cv, scoring="roc_auc_ovr_weighted")
        
    else:
        # For supervised methods, binning MUST be done inside each CV fold
        f1_scores, auc_scores = [], []
        for train_idx, test_idx in cv.split(X, y):
            X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
            
            train_df_fold = pd.concat([X_train, y_train], axis=1)
            binner = bin_func(train_df_fold, "naics1", target_col)
            
            X_train["naics_bin"] = X_train["naics1"].map(binner).astype(str)
            X_test["naics_bin"] = X_test["naics1"].map(binner).astype(str)
            X_train.drop(columns=["naics1"], inplace=True)
            X_test.drop(columns=["naics1"], inplace=True)
            
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_proba = model.predict_proba(X_test)
            
            f1_scores.append(f1_score(y_test, y_pred, average="weighted"))
            auc_scores.append(roc_auc_score(y_test, y_proba, multi_class="ovr", average="weighted"))

    f1 = np.mean(f1_scores)
    auc = np.mean(auc_scores)
    
    print(f"  Weighted F1-score: {f1:.4f}")
    print(f"  Weighted ROC AUC:  {auc:.4f}")
    return f1, auc

def bin_summary(df, naics_col, target_col, bin_series, name):
    """Generates a summary table for a given binning strategy."""
    df_summary = df.copy()
    df_summary["bin"] = bin_series
    total = len(df_summary)

    summary = df_summary.groupby("bin").agg(
        count=(naics_col, "size"),
        target_mean=(target_col, "mean"),
        unique_codes=(naics_col, "nunique")
    ).reset_index()
    summary["pct_of_total"] = (summary["count"] / total * 100).round(2)

    top_codes = (
        df_summary.groupby(["bin", naics_col])
        .size().reset_index(name="cnt")
        .sort_values(["bin", "cnt"], ascending=[True, False])
        .groupby("bin").head(3)
        .groupby("bin")[naics_col]
        .apply(lambda x: ", ".join(x.astype(str)))
    )
    summary = summary.merge(top_codes.rename("top_naics"), on="bin", how="left")
    
    print(f"\n--- Bin Summary: {name} ---")
    print(summary.to_string())
    return summary

# ==============================================================================
# 4. MAIN EXECUTION BLOCK
# ==============================================================================

def main(csv_path):
    """
    Main function to load data, run comparisons, and generate summaries.
    """
    print("Loading data...")
    try:
        df = pd.read_csv(csv_path, low_memory=False)
        print(f"Successfully loaded {csv_path} with {len(df)} rows.")
    except FileNotFoundError:
        print(f"Error: File not found at '{csv_path}'.")
        return  # Stop execution if file is not found

    # --- Create fleet_size_bucket from fleet_size ---
    if 'fleet_size' not in df.columns:
        raise ValueError("Critical Error: 'fleet_size' column not found in the DataFrame.")
    
    # Drop rows where fleet_size is missing
    df.dropna(subset=['fleet_size'], inplace=True)
    
    # Define bins and labels
    fleet_bins = [-np.inf, 10.0, 50.0, np.inf]
    fleet_labels = ['<=10', '11-50', '>50']
    
    # Create the 'fleet_size_bucket' column
    df['fleet_size_bucket'] = pd.cut(df['fleet_size'], bins=fleet_bins, labels=fleet_labels, right=True)
    print(f"Created 'fleet_size_bucket' column with {len(df)} rows remaining after dropping NaNs.")


    # Define features and target based on user input
    NUMERICAL_FEATURES = [
        "employees_here", "employees_total", "sales_volume_dollars",
        "sales_volume_local", "year_started", "is_subsidiary", "is_active",
        "tac_latitude", "tac_longitude"
    ]
    CATEGORICAL_FEATURES = [
        "country_name", "naics1", "legal_status_code", "status_code", "state_code"
    ]
    TARGET_COL = "fleet_size_bucket"
    
    # Filter for columns that actually exist in the dataframe
    numerical_cols = [c for c in NUMERICAL_FEATURES if c in df.columns]
    categorical_cols = [c for c in CATEGORICAL_FEATURES if c in df.columns]
    
    if 'naics1' not in df.columns:
        raise ValueError("Critical Error: 'naics1' column not found in the DataFrame.")
    
    # Data cleaning and preparation
    for col in numerical_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
    for col in categorical_cols:
        df[col] = df[col].astype(str).fillna('missing')
    
    # Convert the categorical target column to numerical codes for the model
    if isinstance(df[TARGET_COL].dtype, pd.CategoricalDtype) or pd.api.types.is_object_dtype(df[TARGET_COL].dtype):
       df[TARGET_COL] = pd.factorize(df[TARGET_COL])[0]
    
    # --- Run Evaluations ---
    results = {}
    results["Quantile"] = evaluate_strategy(
        df, numerical_cols, categorical_cols, TARGET_COL, quantile_bins, "Quantile Binning"
    )
    results["TopK+Tail"] = evaluate_strategy(
        df, numerical_cols, categorical_cols, TARGET_COL, topk_tail_bins, "Top-K + Tail Binning"
    )
    results["Supervised"] = evaluate_strategy(
        df, numerical_cols, categorical_cols, TARGET_COL,
        lambda d, nc, tc: supervised_bins(d, nc, tc), 
        "Supervised Target-Aware",
        is_supervised=True
    )
    
    # --- Generate Summaries ---
    df["qbin"] = quantile_bins(df, "naics1")
    summary_q = bin_summary(df, "naics1", TARGET_COL, df["qbin"], "Quantile Binning")

    df["tbin"] = topk_tail_bins(df, "naics1")
    summary_t = bin_summary(df, "naics1", TARGET_COL, df["tbin"], "Top-K + Tail")

    # For inspection, run supervised binning once on the full dataset
    supervised_mapper = supervised_bins(df, "naics1", TARGET_COL)
    df["sbin"] = df['naics1'].map(supervised_mapper)
    summary_s = bin_summary(df, "naics1", TARGET_COL, df["sbin"], "Supervised Target-Aware")
    
    # --- Final Results ---
    print("\n\n--- Final Performance Comparison ---")
    results_df = pd.DataFrame(results, index=["F1-Score", "ROC-AUC"]).T
    print(results_df.round(4))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NAICS Code Binning Strategy Evaluation")
    parser.add_argument(
        "--csv_path", 
        type=str, 
        default="../stage/final_merged_data_20.csv", 
        help="Path to the input CSV file."
    )
    args = parser.parse_args()
    main(args.csv_path)

