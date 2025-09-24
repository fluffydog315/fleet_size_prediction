# ==============================================================================
# Fleet Size Classification & Median Value Imputation Pipeline
#
# Description:
# This script trains a classifier to predict fleet size buckets based on various
# business features. It then uses the trained model to predict buckets for
# unlabeled data and imputes a final fleet size value using the median
# of the predicted bucket (derived from the training set).
#
# Workflow:
# 1.  Configuration: Set file paths, feature lists, and model parameters.
# 2.  Data Loading & Cleaning: Load data, apply robust type conversions.
# 3.  Feature Engineering: Create new, more informative features from existing data.
# 4.  Preprocessing: Split data, create target buckets, and define a feature
#     transformation pipeline (OneHotEncoder for categoricals, KBinsDiscretizer
#     for specific numeric features).
# 5.  Hyperparameter Tuning & Training: Use RandomizedSearchCV to find the best
#     model settings and train the final model.
# 6.  Model Saving: Save the trained pipeline to a file for later use.
# 7.  Evaluation: Assess model performance using classification reports,
#     confusion matrices, and ROC curves on a validation set.
# 8.  Interpretation: Visualize feature importances and SHAP values to
#     understand model behavior.
# 9.  Prediction: Score unlabeled data and save the results.
# ==============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from datetime import datetime
import joblib
import argparse

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import OneHotEncoder, KBinsDiscretizer, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize
from sklearn.utils.class_weight import compute_sample_weight
from scipy.stats import randint, uniform

# Import the new baseline checking function
from baseline_checker import baseline_checks

# --- Attempt to import optional libraries ---
try:
    from xgboost import XGBClassifier
    USE_XGB = True
except ImportError:
    from sklearn.ensemble import HistGradientBoostingClassifier
    USE_XGB = False
    print("[Info] XGBoost not found. Falling back to HistGradientBoostingClassifier.")

try:
    import shap
    SHAP_OK = True
except ImportError:
    SHAP_OK = False
    print("[Info] SHAP library not installed. To enable SHAP plots, run: pip install shap")

# ==============================================================================
# 1. CONFIGURATION
# ==============================================================================
TARGET_COL = "fleet_size"
RESULTS_DIR = "results" # Directory to save all output files

# --- Feature Definitions ---
NUMERICAL_FEATURES = [
    "employees_here", "employees_total", "sales_volume_dollars",
    "sales_volume_local", "year_started", "is_subsidiary", "is_active",
    "tac_latitude", "tac_longitude"
]
CATEGORICAL_FEATURES = [
    "country_name", "naics1", "sic_1", "line_of_business",
    "legal_status_code", "status_code", "state_code"
]
# Features to be discretized into quantiles instead of being treated as continuous
BINNED_FEATURES = ["outstanding_cards_count"]

# --- Data Integrity ---
# Columns that could leak target information and should be removed
LEAKAGE_COLS = ["cards_per_fleet"]

# --- Target Bucketing ---
# Define the edges for fleet size buckets and their corresponding labels
FLEET_BINS = [-np.inf, 5, 10, 15, 20, 31, 50, np.inf]
FLEET_LABELS = ['<=5', '6-10', '11-15', '16-20', '21-30','31-50','>51-100']

# --- Model & Evaluation Parameters ---
RANDOM_STATE = 42
TEST_SIZE = 0.2

# ==============================================================================
# 2. HELPER FUNCTIONS
# ==============================================================================
def to_numeric_safe(series: pd.Series) -> pd.Series:
    """
    Robustly converts a pandas Series to a numeric type.
    Strips common non-numeric characters like commas and percent signs.
    Errors during conversion are coerced into NaNs.
    """
    if series.dtype == "O":  # Only process object types for efficiency
        s = series.astype(str).str.replace(",", "", regex=False).str.replace("%", "", regex=False).str.strip()
        return pd.to_numeric(s, errors="coerce")
    # If already numeric or another type, just ensure it's numeric with coercion
    return pd.to_numeric(series, errors="coerce") if not pd.api.types.is_numeric_dtype(series) else series

def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineers new features from the existing data to improve model performance.
    """
    print("Engineering new features...")
    df_out = df.copy()
    
    # --- Date-based features ---
    # Calculate the age of the company. Using a fixed year for reproducibility.
    if 'year_started' in df_out.columns:
        current_year = pd.to_datetime('today').year
        df_out['company_age'] = current_year - df_out['year_started']
        # Cap age at a reasonable max and handle potential future dates or bad data
        df_out['company_age'] = df_out['company_age'].clip(lower=0, upper=150)

    # --- Ratio features (handle division by zero) ---
    # Ratio of employees at the current location to total employees
    if 'employees_here' in df_out.columns and 'employees_total' in df_out.columns:
        denominator = df_out['employees_total'].replace(0, np.nan)
        df_out['employees_here_ratio'] = df_out['employees_here'] / denominator
        # If total employees was 0 or NaN, the ratio is meaningless, so fill with 0
        df_out['employees_here_ratio'] = df_out['employees_here_ratio'].fillna(0)
        # A location cannot have more local than total employees
        df_out['employees_here_ratio'] = df_out['employees_here_ratio'].clip(0, 1)

    # Sales volume per employee, a measure of efficiency
    if 'sales_volume_dollars' in df_out.columns and 'employees_total' in df_out.columns:
        denominator = df_out['employees_total'].replace(0, np.nan)
        df_out['sales_per_employee'] = df_out['sales_volume_dollars'] / denominator
        df_out['sales_per_employee'] = df_out['sales_per_employee'].fillna(0)

    print("Feature engineering complete.")
    return df_out

def run_pipeline(csv_path: str):
    """
    Main function to run the entire classification and prediction pipeline.
    """
    # ==============================================================================
    # 3. DATA LOADING AND CLEANING
    # ==============================================================================
    print(f"Loading data from {csv_path}...")
    try:
        df = pd.read_csv(csv_path ,low_memory=False)
    except FileNotFoundError:
        print(f"Error: The file '{csv_path}' was not found. Please provide a valid path using the --csv_path argument.")
        exit()

    # --- Create results directory if it doesn't exist ---
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print(f"Results will be saved to the '{RESULTS_DIR}' directory.")

    # --- Remove potential data leakage columns ---
    df = df.drop(columns=[c for c in LEAKAGE_COLS if c in df.columns], errors="ignore")

    # --- Apply Robust Type Conversions ---
    print("Applying data type conversions...")
    all_numeric_cols = NUMERICAL_FEATURES + BINNED_FEATURES
    for col in all_numeric_cols:
        if col in df.columns:
            df[col] = to_numeric_safe(df[col])

    for col in CATEGORICAL_FEATURES:
        if col in df.columns:
            df[col] = df[col].astype("string")

    if TARGET_COL in df.columns:
        df[TARGET_COL] = to_numeric_safe(df[TARGET_COL])
    else:
        df[TARGET_COL] = np.nan

    # ==============================================================================
    # 3a. FEATURE ENGINEERING
    # ==============================================================================
    df = create_features(df)

    ENGINEERED_FEATURES = ['company_age', 'employees_here_ratio', 'sales_per_employee']
    for feat in ENGINEERED_FEATURES:
        if feat in df.columns and feat not in NUMERICAL_FEATURES:
            NUMERICAL_FEATURES.append(feat)

    labeled = df[~df[TARGET_COL].isna()].copy()
    unlabeled = df[df[TARGET_COL].isna()].copy()
    print(f"Found {len(labeled)} labeled rows for training/validation.")
    print(f"Found {len(unlabeled)} unlabeled rows for prediction.")

    labeled["fleet_bucket"] = pd.cut(
        labeled[TARGET_COL],
        bins=FLEET_BINS,
        labels=FLEET_LABELS,
        right=True,
        include_lowest=True
    ).astype("string")
    labeled.dropna(subset=["fleet_bucket"], inplace=True)

    # ==============================================================================
    # 3b. BASELINE PERFORMANCE CHECKS
    # ==============================================================================
    print("\n--- Running Baseline Checks ---")
    baseline_results = baseline_checks(
        df=labeled,
        target_col="fleet_bucket",
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )

    y = labeled["fleet_bucket"].astype(str).values
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    declared_feats = [c for c in (NUMERICAL_FEATURES + CATEGORICAL_FEATURES + BINNED_FEATURES) if c in labeled.columns]
    X = labeled[declared_feats].copy()

    # ==============================================================================
    # 4. PREPROCESSING & MODEL PIPELINE
    # ==============================================================================
    print("\n--- Setting up preprocessing and model pipeline ---")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_encoded
    )

    active_numerical = [c for c in NUMERICAL_FEATURES if c in X.columns]
    active_categorical = [c for c in CATEGORICAL_FEATURES if c in X.columns]
    active_binned = [c for c in BINNED_FEATURES if c in X.columns]

    transformers = []
    if active_numerical:
        transformers.append(("numerical", "passthrough", active_numerical))
    if active_categorical:
        transformers.append(("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=True), active_categorical))
    if active_binned:
        binned_pipeline = Pipeline([
            ("kbins", KBinsDiscretizer(n_bins=5, strategy="quantile", encode="onehot-dense"))
        ])
        transformers.append(("binned", binned_pipeline, active_binned))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    model_name = "XGBoost" if USE_XGB else "HistGradientBoostingClassifier"

    if USE_XGB:
        clf = XGBClassifier(
            objective="multi:softprob",
            eval_metric="mlogloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            tree_method="hist",
        )
    else:
        clf = HistGradientBoostingClassifier(random_state=RANDOM_STATE)

    pipe = Pipeline([("preprocessor", preprocessor), ("classifier", clf)])

    # ==============================================================================
    # 5. HYPERPARAMETER TUNING & MODEL TRAINING
    # ==============================================================================
    sample_weights = compute_sample_weight(class_weight='balanced', y=y_train)

    if USE_XGB:
        print(f"\n--- Starting hyperparameter tuning for {model_name} ---")
        param_dist = {
            'classifier__n_estimators': randint(200, 800),
            'classifier__max_depth': randint(3, 8),
            'classifier__learning_rate': uniform(0.01, 0.2),
            'classifier__subsample': uniform(0.7, 0.3),
            'classifier__colsample_bytree': uniform(0.7, 0.3),
            'classifier__gamma': uniform(0, 0.5),
            'classifier__reg_lambda': uniform(1, 2)
        }
        random_search = RandomizedSearchCV(
            pipe,
            param_distributions=param_dist,
            n_iter=25,
            cv=3,
            scoring='f1_weighted',
            n_jobs=1,
            random_state=RANDOM_STATE,
            verbose=1
        )
        random_search.fit(X_train, y_train, classifier__sample_weight=sample_weights)
        print("\nHyperparameter tuning complete.")
        print(f"Best F1-weighted score found: {random_search.best_score_:.4f}")
        print("Best parameters found:")
        print(random_search.best_params_)
        pipe = random_search.best_estimator_
    else:
        print(f"\n--- Training the model ({model_name}) ---")
        pipe.fit(X_train, y_train, classifier__sample_weight=sample_weights)
        print("Training complete.")
    
    # ==============================================================================
    # 6. MODEL SAVING
    # ==============================================================================
    print("\n--- Saving the trained model ---")
    model_filename = f"fleet_classification_model_{model_name}.pkl"
    model_filepath = os.path.join(RESULTS_DIR, model_filename)
    joblib.dump(pipe, model_filepath)
    print(f"Model saved successfully to '{model_filepath}'")

    # ==============================================================================
    # 7. MODEL EVALUATION & METRIC LOGGING
    # ==============================================================================
    print("\n--- Model Evaluation on Validation Set ---")
    proba = pipe.predict_proba(X_test)
    y_pred = pipe.classes_[np.argmax(proba, axis=1)]

    y_test_labels = label_encoder.inverse_transform(y_test)
    y_pred_labels = label_encoder.inverse_transform(y_pred)
    string_labels = label_encoder.classes_

    print("\n=== Classification Report ===")
    report_str = classification_report(y_test_labels, y_pred_labels, digits=4)
    print(report_str)

    cm = confusion_matrix(y_test_labels, y_pred_labels, labels=string_labels)
    cm_df = pd.DataFrame(cm, index=string_labels, columns=string_labels)
    print("\n=== Confusion Matrix ===")
    print(cm_df)

    # --- Log Metrics to CSV ---
    print("\n--- Logging performance metrics ---")
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    report_dict = classification_report(y_test_labels, y_pred_labels, digits=4, output_dict=True)

    # Flatten the report dictionary for easy logging
    metrics = {
        'timestamp': timestamp,
        'model_name': model_name,
        'accuracy': report_dict['accuracy'],
        **{f"macro_avg_{k}": v for k, v in report_dict['macro avg'].items()},
        **{f"weighted_avg_{k}": v for k, v in report_dict['weighted avg'].items()}
    }
    metrics_df = pd.DataFrame([metrics])
    metrics_log_path = os.path.join(RESULTS_DIR, "model_performance_log.csv")

    if os.path.exists(metrics_log_path):
        # Append to existing log without headers
        metrics_df.to_csv(metrics_log_path, mode='a', header=False, index=False)
        print(f"Appended metrics to {metrics_log_path}")
    else:
        # Create new log with headers
        metrics_df.to_csv(metrics_log_path, mode='w', header=True, index=False)
        print(f"Created new metrics log at {metrics_log_path}")

    # Save the confusion matrix with a unique filename
    cm_filename = f"confusion_matrix_{model_name}_{timestamp.replace(' ', '_').replace(':', '-')}.csv"
    cm_filepath = os.path.join(RESULTS_DIR, cm_filename)
    cm_df.to_csv(cm_filepath)
    print(f"Saved confusion matrix to {cm_filepath}")


    # --- Plot ROC Curves (One-vs-Rest) ---
    classes = label_encoder.classes_
    y_test_bin = label_binarize(y_test, classes=pipe.classes_)

    fpr, tpr, roc_auc = {}, {}, {}
    for i, cls in enumerate(classes):
        fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], proba[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    fpr["micro"], tpr["micro"], _ = roc_curve(y_test_bin.ravel(), proba.ravel())
    roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])

    plt.figure(figsize=(8, 6))
    plt.plot(fpr["micro"], tpr["micro"], label=f"Micro-average ROC (AUC = {roc_auc['micro']:.3f})", color='deeppink', linestyle=':', linewidth=4)
    for i, cls in enumerate(classes):
        plt.plot(fpr[i], tpr[i], label=f"ROC for {cls} (AUC = {roc_auc[i]:.3f})")

    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic (ROC) Curves")
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # ==============================================================================
    # 8. MODEL INTERPRETATION
    # ==============================================================================
    print("\n--- Model Interpretation ---")
    feat_names = pipe.named_steps["preprocessor"].get_feature_names_out()
    classifier = pipe.named_steps["classifier"]

    if hasattr(classifier, "feature_importances_"):
        importances = classifier.feature_importances_
        topk = pd.Series(importances, index=feat_names).sort_values(ascending=False).head(25)
        plt.figure(figsize=(10, 8))
        topk.iloc[::-1].plot(kind="barh", color='skyblue')
        plt.title("Top 25 Feature Importances")
        plt.xlabel("Importance")
        plt.ylabel("Feature")
        plt.grid(axis='x', linestyle='--', alpha=0.7)
        plt.tight_layout()
        plt.show()
    else:
        print("\n[Info] This classifier does not expose a 'feature_importances_' attribute.")

    if SHAP_OK:
        print("Calculating SHAP values on a sample of 500 records to improve performance...")
        X_test_transformed = pipe.named_steps["preprocessor"].transform(X_test)
        try:
            X_test_transformed_df = pd.DataFrame(X_test_transformed.toarray(), columns=feat_names)
        except AttributeError:
            X_test_transformed_df = pd.DataFrame(X_test_transformed, columns=feat_names)
        sample_size = min(500, len(X_test_transformed_df))
        X_test_sampled = X_test_transformed_df.sample(n=sample_size, random_state=RANDOM_STATE)
        explainer = shap.Explainer(classifier, X_test_sampled)
        shap_values = explainer(X_test_sampled)
        print("Displaying SHAP summary bar plot...")
        plt.title("SHAP Feature Importance (Mean Absolute Value)")
        shap.summary_plot(shap_values, plot_type="bar", feature_names=feat_names, show=True)
        print("Displaying SHAP beeswarm plot...")
        plt.title("SHAP Beeswarm Plot")
        shap.summary_plot(shap_values, features=X_test_sampled, show=True)

    # ==============================================================================
    # 9. BUCKET-TO-MEDIAN MAPPING & FINAL PREDICTION
    # ==============================================================================
    print("\n--- Generating Predictions for Unlabeled Data ---")
    train_df = pd.DataFrame({
        "bucket": label_encoder.inverse_transform(y_train),
        TARGET_COL: labeled.loc[X_train.index, TARGET_COL].values
    }).dropna()
    bucket_medians = train_df.groupby("bucket")[TARGET_COL].median().to_dict()
    print("\nBucket -> Median Fleet Size Mapping (derived from training data):")
    for bucket, median in bucket_medians.items():
        print(f"- {bucket}: {median:.1f}")

    if not unlabeled.empty:
        missing_feats = [c for c in declared_feats if c not in unlabeled.columns]
        X_unlabeled = unlabeled.copy()
        for c in missing_feats:
            X_unlabeled[c] = np.nan
        X_unlabeled = X_unlabeled[declared_feats]
        proba_unlabeled = pipe.predict_proba(X_unlabeled)
        pred_bucket_unlabeled_encoded = pipe.classes_[np.argmax(proba_unlabeled, axis=1)]
        pred_confidence = np.max(proba_unlabeled, axis=1)
        pred_bucket_unlabeled = label_encoder.inverse_transform(pred_bucket_unlabeled_encoded)
        pred_median_fleet_size = [bucket_medians.get(b) for b in pred_bucket_unlabeled]

        output_df = unlabeled.copy()
        output_df["pred_fleet_bucket"] = pred_bucket_unlabeled
        output_df["pred_fleet_size_median"] = pred_median_fleet_size
        output_df["pred_confidence"] = pred_confidence

        output_filename = f"predicted_fleet_sizes_{model_name}.csv"
        output_filepath = os.path.join(RESULTS_DIR, output_filename)
        output_df.to_csv(output_filepath, index=False)
        print(f"\nSuccessfully saved predictions to '{output_filepath}'")
    else:
        print("\n[Info] No unlabeled rows were found to score.")

    print("\n--- Pipeline execution finished successfully. ---")
    
    # Optionally, return key objects for interactive use
    return pipe, labeled, unlabeled

if __name__ == "__main__":
    # This block runs only when the script is executed directly
    parser = argparse.ArgumentParser(description="Fleet Size Classification Pipeline")
    parser.add_argument(
        "--csv_path",
        type=str,
        default="notebooks/output/com_dnb_polk_havill.csv",
        help="Path to the input CSV file."
    )
    args = parser.parse_args()
    
    run_pipeline(csv_path=args.csv_path)

