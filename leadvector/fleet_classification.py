import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from datetime import datetime
import joblib
import argparse
import json
from typing import Literal, Optional

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import OneHotEncoder, LabelEncoder, label_binarize
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, roc_curve, auc
import sklearn.utils.class_weight as sk_cw
from scipy.stats import randint, uniform
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_sample_weight

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

# Import the baseline checking function
from baseline_checker import baseline_checks
from utils.naics_binning_module import get_naics_bin,create_naics_bins

# --- Attempt to import optional libraries ---
try:
    from xgboost import XGBClassifier
    import xgboost as xgb
    XGB_OK = True
except ImportError:
    XGB_OK = False

try:
    from lightgbm import LGBMClassifier
    LGBM_OK = True
except ImportError:
    LGBM_OK = False

try:
    import shap
    SHAP_OK = True
except ImportError:
    SHAP_OK = False
    
try:
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline # <-- Correct import for imblearn pipeline
    IMBLEARN_OK = True
except ImportError:
    IMBLEARN_OK = False

# ==============================================================================
# 1. CONFIGURATION
# ==============================================================================

# --- Define paths relative to the project root ---
# Get the directory where this script (fleet_classification.py) is located
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# Get the project root directory (one level up from 'leadvector')
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
# Define the results directory based on the project root
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

TARGET_COL = "fleet_size"
RANDOM_STATE = 42
TEST_SIZE = 0.2

# --- Column Drop Definitions ---
EMPTY_COLS = [
    'filler', 'physical_address_location_type', 'mailing_address_location_type',
    'dsf_physical_address', 'dsf_mailing_address', 'dpv_code_phys_addr',
    'phys_resident_bus_loc_code', 'dpv_code_phys_addr_branches', 'new_code',
    'wex_vs_flex', 'mail_resident_bus_loc_code', 'dsf_phys_address_loc_type',
    'dsf_mail_address_loc_type', 'cmra_physical_address', 'cmra_mailing_address',
    'dbt_valid_to', 'population_code', 'filler2', 'filler1', 'facsimile_number'
]
HIGH_CARDINALITY_COLS = [
    'first_cust_key_dnb', 'dbt_scd_id', 'company_polk', 'company_dnb',
    'first_cust_key_polk', 'business_name', 'company_name_polk',
    'company_name_dnb', 'street_address', 'postal_code_y', 'postal_code',
    'postal_code_x', 'chief_executive_officer_name', 'national_id_num',
    'email', 'tradestyle_name', 'lastname', 'hq_parent_business_name', 
    'hq_parent_street_address', 'dom_ult_business_name', 'dom_ult_street_address', 
    'global_ult_business_name', 'hq_parent_postal_code', 'global_ult_street_address', 
    'dom_ult_postal_code', 'global_ult_postal_code', 'city_dnb', 'city_polk',
    'mailing_address', 'mailing_city_name', 'hq_parent_city_name',
    'global_ult_city_name', 'dom_ult_city_name', 'firstname',
    'mailing_county_name','dbt_updated_at'
]

# --- Define source columns that MUST be kept for feature engineering ---
SOURCE_COLUMNS_TO_KEEP = [
    'year_started',
    'sales_volume_dollars',
    'employees_total',
    'employees_here',
    'state_code', 
    'legal_status_code',
    'naics1',
    'state_code_dnb',
    'state_code_polk'
]

# Combine lists, then subtract the essential source columns from the drop list
all_cols_to_drop = set(EMPTY_COLS + HIGH_CARDINALITY_COLS + ['sic_1'])
final_cols_to_drop = all_cols_to_drop.difference(set(SOURCE_COLUMNS_TO_KEEP))
COLUMNS_TO_DROP = list(final_cols_to_drop)

# --- Feature Definitions ---
NUMERICAL_FEATURES = [
    "employees_here", "employees_total", "sales_volume_dollars",
    "sales_volume_local", "is_subsidiary", "is_active",
    "tac_latitude", "tac_longitude", "company_age",
    "sales_per_employee", "employee_concentration_ratio"
]
CATEGORICAL_FEATURES = [
    "country_name", "naics_bin", "legal_status_code", "status_code", "state_code",
    "mailing_postal_code", "city_name",
    "state_legal_status"
]
LEAKAGE_COLS = ["cards_per_fleet"]

# ==============================================================================
# 2. HELPER FUNCTIONS
# ==============================================================================
def to_numeric_safe(series: pd.Series) -> pd.Series:
    if series.dtype == "O":
        s = series.astype(str).str.replace(",", "", regex=False).str.replace("%", "", regex=False).str.strip()
        return pd.to_numeric(s, errors="coerce")
    return pd.to_numeric(series, errors="coerce") if not pd.api.types.is_numeric_dtype(series) else series


def create_features(df: pd.DataFrame, naics_bin_map: dict, fallback_map: dict) -> pd.DataFrame:
    """
    Engineers new features for the fleet_classification model.
    """
    print("Engineering new features...")
    df_out = df.copy()

    # --- Feature Engineering Block ---

    # 1. Company Age
    if 'year_started' in df_out.columns:
        current_year = datetime.now().year
        df_out['company_age'] = current_year - df_out['year_started']
        df_out['company_age'] = df_out['company_age'].clip(lower=0, upper=150)
    
    # 2. Sales Per Employee
    if 'sales_volume_dollars' in df_out.columns and 'employees_total' in df_out.columns:
        # Replace 0s in denominator with NaN to avoid division by zero errors
        employees_total_safe = df_out['employees_total'].replace(0, np.nan)
        df_out['sales_per_employee'] = df_out['sales_volume_dollars'] / employees_total_safe
        # Fill resulting NaNs (from 0 division or original NaNs) with 0
        df_out['sales_per_employee'].fillna(0)

    # 3. Employee Concentration Ratio
    if 'employees_here' in df_out.columns and 'employees_total' in df_out.columns:
        employees_total_safe = df_out['employees_total'].replace(0, np.nan)
        df_out['employee_concentration_ratio'] = df_out['employees_here'] / employees_total_safe
        df_out['employee_concentration_ratio'].fillna(0)

    # 4. State and Legal Status Interaction
    if 'state_code' in df_out.columns and 'legal_status_code' in df_out.columns:
        df_out['state_legal_status'] = df_out['state_code'].astype(str) + "_" + df_out['legal_status_code'].astype(str)

    # 5. NAICS Binning
    if 'naics1' in df_out.columns:
        df_out['naics_bin'] = df_out['naics1'].apply(
            lambda x: get_naics_bin(x, naics_bin_map, fallback_map)
        )
        df_out['naics_bin'] = df_out['naics_bin'].astype('category')
        print("NAICS binning complete.")
    
    print("Feature engineering complete.")
    return df_out


def winsorize(series: pd.Series, upper_q=0.99):
    return series.clip(upper=series.quantile(upper_q))

def make_edges(
    y_train: pd.Series,
    n_bins: int,
    mode: Literal["quantile", "log_width"],
    winsorize_upper_q: Optional[float] = 0.99,
) -> np.ndarray:
    y = y_train.dropna()
    if winsorize_upper_q is not None:
        y = winsorize(y, upper_q=winsorize_upper_q)
    
    y_max = float(y.max())

    if mode == "quantile":
        qs = np.linspace(0, 1, n_bins + 1)
        edges = y.quantile(qs).to_numpy()
        edges[0] = -np.inf
        edges[-1] = np.inf
        return np.unique(edges)

    if mode == "log_width":
        eps = 1e-6
        lo = max(eps, y[y > 0].min() if (y > 0).any() else eps)
        hi = max(lo * 10, y_max)
        edges = np.geomspace(lo, hi, n_bins)
        edges = np.concatenate(([-np.inf], edges, [np.inf]))
        return np.unique(edges)
    
    raise ValueError(f"Unknown mode for make_edges: {mode}")

# automatically computes weights that are inversely proportional to class frequencies 
# reduce 80% of original output 
def calculate_class_weights(y_train, class_weight_strategy):
    """
    Calculates or retrieves class weights to handle imbalanced datasets.

    Args:
        y_train (pd.Series): The binned target variable.
        class_weight_strategy (str): The strategy to use.

    Returns:
        dict: A dictionary of class weights.
    """
    classes = np.unique(y_train)

    if class_weight_strategy == 'balanced':
        # This will return the standard, un-scaled balanced weights
        weights = sk_cw.compute_class_weight(class_weight='balanced', classes=classes, y=y_train)
        return {cls: weight for cls, weight in zip(classes, weights)}

    elif class_weight_strategy == 'custom':
        # This now performs the custom logic, which is the scaled balanced weights
        weights = sk_cw.compute_class_weight(class_weight='balanced', classes=classes, y=y_train)
        scaled_weights = {cls: weight * 0.8 for cls, weight in zip(classes, weights)}
        return scaled_weights

    elif class_weight_strategy == 'simple_manual':
        # The simple manual weights 1.0:1.1:3.0
        return {'<= 10': 1.0, '11-50': 1.1, '> 50': 3.0}

    else:
        # Fallback for any other strategy
        return None
# ==============================================================================
# 3. MAIN PIPELINE FUNCTION
# ==============================================================================
def run_pipeline(
    csv_path: str,  
    bin_strategy_name: str,  
    naics_bin_strategy: str,
    model_name: str,  
    class_weight_strategy: Optional[str] = 'balanced',  
    imbalance_strategy: Optional[str] = 'none',
    to_plot: bool = False,
    note: Optional[str] = None,  # Add this new optional parameter
    n_iter: int = 10
):


    print(f"--- Starting Pipeline: Model={model_name}, Binning={bin_strategy_name}, n_iter={n_iter}, csv_path={csv_path}  ---")

    df = pd.read_csv(csv_path ,low_memory=False)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # --- Corrected Order of Operations ---
    
    # 1. Drop unwanted columns
    print(f"Dropping {len(COLUMNS_TO_DROP)} specified columns...")
    df = df.drop(columns=COLUMNS_TO_DROP, errors='ignore')

    # 2. Coalesce source columns to create unified features
    print("Coalescing state_code_dnb and state_code_polk into state_code...")
    df['state_code'] = df['state_code_dnb'].fillna(df['state_code_polk'])

    # 3. Create all engineered features
    naics_bin_map, fallback_map = create_naics_bins(
        df=df, naics_column='naics1', fleet_size_column='fleet_size', num_bins=20
    )
    df = create_features(df, naics_bin_map, fallback_map)

    # 4. Convert data types for all feature columns
    for col in NUMERICAL_FEATURES:
        if col in df.columns: df[col] = to_numeric_safe(df[col])
    for col in CATEGORICAL_FEATURES:
        if col in df.columns: df[col] = df[col].astype("string")
    if TARGET_COL in df.columns: df[TARGET_COL] = to_numeric_safe(df[TARGET_COL])
    
    # 5. Handle missing values in categorical features
    df[CATEGORICAL_FEATURES] = df[CATEGORICAL_FEATURES].fillna("missing")
    
    # --- End of Corrected Order ---

    binning_strategies = {
        "log3": {"mode": "log_width", "n_bins": 3, "name": "log_width_3_bins"},
        "log4": {"mode": "log_width", "n_bins": 4, "name": "log_width_4_bins"},
        "explicit3": {"mode": "explicit", "edges": [-np.inf, 10.0, 50.0, np.inf], "name": "explicit_3_bins"},
        "explicit4": {"mode": "explicit", "edges": [-np.inf, 10.0, 50.0, 100.0, np.inf], "name": "explicit_4_bins"}
    }
    strategy = binning_strategies[bin_strategy_name]
    strategy_file_name = strategy["name"]
    print(f"Using binning strategy: {strategy_file_name}")
    
    # Drop leakage columns first
    df = df.drop(columns=[c for c in LEAKAGE_COLS if c in df.columns], errors="ignore")

    # --- FIX 2: MOVE FEATURE CREATION BEFORE TYPE CONVERSION ---
    # Create the NAICS binning maps from the training data once.
    naics_bin_map, fallback_map = create_naics_bins(
        df=df,
        naics_column='naics1',
        fleet_size_column='fleet_size',
        num_bins=20
    )

    # Now create all engineered features
    df = create_features(df, naics_bin_map, fallback_map)
    
    # Now, with all columns present, convert their types
    for col in NUMERICAL_FEATURES:
        if col in df.columns: df[col] = to_numeric_safe(df[col])
    for col in CATEGORICAL_FEATURES:
        if col in df.columns: df[col] = df[col].astype("string")
    if TARGET_COL in df.columns: df[TARGET_COL] = to_numeric_safe(df[TARGET_COL])
    
    # Fill any NA values in categorical columns with the string "missing"
    df[CATEGORICAL_FEATURES] = df[CATEGORICAL_FEATURES].fillna("missing")
    
    labeled = df[~df[TARGET_COL].isna()].copy()
    unlabeled = df[df[TARGET_COL].isna()].copy()
    
    X = labeled.drop(columns=[TARGET_COL], errors='ignore')
    y = labeled[TARGET_COL]
    
    try:
        y_stratify = pd.qcut(y, 10, duplicates='drop', labels=False)
    except (ValueError, IndexError):
        y_stratify = y
    X_train_full, X_test_full, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_stratify)

    if strategy['mode'] == 'explicit':
        FLEET_BINS = strategy['edges']
    else:
        FLEET_BINS = make_edges(y_train, n_bins=strategy['n_bins'], mode=strategy['mode'])
    
    labels = []
    for i in range(len(FLEET_BINS) - 1):
        lower, upper = FLEET_BINS[i], FLEET_BINS[i+1]
        if lower == -np.inf: label = f"<= {int(upper)}"
        elif upper == np.inf: label = f"> {int(lower)}"
        else: label = f"{int(lower) + 1}-{int(upper)}"
        labels.append(label)
    FLEET_LABELS = labels
    
    y_train_binned = pd.cut(y_train, bins=FLEET_BINS, labels=FLEET_LABELS, right=True, include_lowest=True).astype("string")
    y_test_binned = pd.cut(y_test, bins=FLEET_BINS, labels=FLEET_LABELS, right=True, include_lowest=True).astype("string")

    labeled_binned = X.copy()
    labeled_binned['fleet_bucket'] = pd.cut(y, bins=FLEET_BINS, labels=FLEET_LABELS, right=True, include_lowest=True).astype("string")
    labeled_binned.dropna(subset=['fleet_bucket'], inplace=True)
    baseline_checks(df=labeled_binned, target_col="fleet_bucket", test_size=TEST_SIZE, random_state=RANDOM_STATE)

    label_encoder = LabelEncoder()
    y_train_encoded = label_encoder.fit_transform(y_train_binned)
    y_test_encoded = label_encoder.transform(y_test_binned)
    
    active_numerical = [c for c in NUMERICAL_FEATURES if c in X_train_full.columns]
    active_categorical = [c for c in CATEGORICAL_FEATURES if c in X_train_full.columns]
    X_train = X_train_full[active_numerical + active_categorical]
    X_test = X_test_full[active_numerical + active_categorical]
    
    declared_feats = X_train.columns.tolist()
    
    if model_name == 'xgboost':
        if not XGB_OK: raise ImportError("XGBoost is not installed.")
        clf = XGBClassifier(objective="multi:softprob",
                             eval_metric="mlogloss", 
                             random_state=RANDOM_STATE, 
                             n_jobs=-1, 
                             tree_method="hist")
        param_dist = { 'classifier__n_estimators': randint(200, 800), 
                             'classifier__max_depth': randint(3, 8), 
                             'classifier__learning_rate': uniform(0.01, 0.2),
                             'classifier__reg_alpha': uniform(0, 1), 
                             'classifier__reg_lambda': uniform(0, 1)    
                        }
    elif model_name == 'lightgbm':
        if not LGBM_OK: raise ImportError("LightGBM is not installed.")
        clf = LGBMClassifier(objective="multiclass", 
                             random_state=RANDOM_STATE, 
                             n_jobs=-1, 
                             verbose=-1)
        param_dist = { 'classifier__n_estimators': randint(200, 800), 
                             'classifier__num_leaves': randint(20, 50), 
                             'classifier__learning_rate': uniform(0.01, 0.2),
                             'classifier__reg_alpha': uniform(0, 1), 
                             'classifier__reg_lambda': uniform(0, 1)    
                        }
    elif model_name == 'randomforest':
        clf = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)
        param_dist = { 'classifier__n_estimators': randint(100, 500), 
                             'classifier__max_depth': randint(5, 20),
                             'classifier__max_features': ['sqrt', 'log2', 0.5, 0.75, None]
                        }
    else:
        raise ValueError("Model not supported.")

    fit_params = {}

    # --- Create a dedicated pipeline for numerical features ---
    numeric_pipeline = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')), # Step 1: Fill missing values
        ('scaler', StandardScaler())                  # Step 2: Scale the data
    ])
    
    # --- Build the main pipeline steps ---
    steps = [
        ('preprocessor', ColumnTransformer(
            transformers=[
                # Use the numeric_pipeline for numerical columns
                ('num', numeric_pipeline, active_numerical),
                # OneHotEncoder remains for categorical columns
                ('cat', OneHotEncoder(handle_unknown="ignore", sparse_output=True), active_categorical)
            ],
            remainder="drop"))
    ]

    # Handle SMOTE or Class Weights
    if imbalance_strategy == 'SMOTE':
        print("\nApplying SMOTE oversampling as part of the pipeline...")
        if not IMBLEARN_OK:
            raise ImportError("The 'imblearn' library is required for SMOTE. Please install it.")
        # Add SMOTE as a step *before* the classifier
        steps.append(('oversampler', SMOTE(random_state=RANDOM_STATE)))
    
    elif imbalance_strategy == 'none' and class_weight_strategy in ['custom', 'simple_manual', 'balanced']:
        print("\nApplying class weights via sample_weight...")
        # Get the weights from the helper function
        class_weights_dict = calculate_class_weights(y_train_binned, class_weight_strategy)
        
        if class_weights_dict is not None:
            print("\nUsing specified class weights (showing first 5):")
            for key, value in list(class_weights_dict.items())[:5]:
                print(f"  {key}: {value}")
            if len(class_weights_dict) > 5:
                print("  ...")
            
            # Create a sample weight array and pass it to fit_params
            sample_weights = pd.Series(y_train_binned).map(class_weights_dict).values
            fit_params = {'classifier__sample_weight': sample_weights}
        else:
            print("\nWarning: class_weights_dict is None. No sample weights will be applied.")

    # Add the final classifier to the pipeline
    steps.append(('classifier', clf))
    
    # CORRECTED LINE: Use the imblearn pipeline imported as ImbPipeline
    pipe = ImbPipeline(steps)

    random_search = RandomizedSearchCV(pipe, param_distributions=param_dist, n_iter=n_iter, cv=3, scoring='f1_weighted', n_jobs=1,random_state=RANDOM_STATE, verbose=1)
    
    # The **fit_params dictionary passes the sample weights only when they exist
    random_search.fit(X_train, y_train_encoded, **fit_params)

    pipe = random_search.best_estimator_

    model_filename = f"model_{model_name}_{strategy_file_name}.pkl"
    joblib.dump(pipe, os.path.join(RESULTS_DIR, model_filename))
    
    y_pred_encoded = pipe.predict(X_test)
    y_pred_proba = pipe.predict_proba(X_test)
    report_dict = classification_report(y_test_encoded, 
                                        y_pred_encoded, 
                                        labels=range(len(FLEET_LABELS)), 
                                        target_names=FLEET_LABELS, 
                                        digits=4, 
                                        output_dict=True, 
                                        zero_division=0)
    report_df = pd.DataFrame(report_dict).transpose()
    print("\n=== Classification Report ===")
    print(report_df)

    # ---MONITORING LOG STARTS HERE ---
    log_columns = [
        'timestamp', 'model_name', 'bin_strategy', 'naics_bin_strategy', 'n_iter', 'accuracy',
        'weighted_avg_f1-score', 'classification_report_json',
        'class_weight_strategy', 'csv_path', 'note'
    ]
    report_json_string = json.dumps(report_dict)
    metrics = {
        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'model_name': model_name,
        'bin_strategy': strategy_file_name,
        'naics_bin_strategy': naics_bin_strategy,
        'n_iter': n_iter,
        'accuracy': report_dict.get('accuracy'),
        'weighted_avg_f1-score': report_dict.get('weighted avg', {}).get('f1-score'),
        'classification_report_json': report_json_string,
        'class_weight_strategy': class_weight_strategy,
        'csv_path': csv_path,
        'note': note,
    }
    
    # --- ADDED DEBUGGING BLOCK ---
    print("--- DEBUGGING: VERIFYING VALUES BEFORE LOGGING ---")
    print(f"model_name: {model_name}")
    print(f"n_iter: {n_iter}")
    print(f"accuracy: {report_dict.get('accuracy')}")
    print(f"weighted_avg_f1-score: {report_dict.get('weighted avg', {}).get('f1-score')}")
    print(f"csv_path: {csv_path}")
    print("--------------------------------------------------")
    
    metrics_df = pd.DataFrame([metrics], columns=log_columns)
    metrics_log_path = os.path.join(RESULTS_DIR, "model_performance_log.csv")
    
    # --- ROBUST APPEND LOGIC WITH FORCED WRITE ---
    try:
        header = not os.path.exists(metrics_log_path)
        with open(metrics_log_path, 'a') as f:
            metrics_df.to_csv(f, header=header, index=False)
            f.flush() # Force write of file buffer to the OS
            os.fsync(f.fileno()) # Force write of OS buffer to disk
    except IOError as e:
        print(f"Error: Could not write to log file at {metrics_log_path}. Reason: {e}")
    
    
    print(f"\nSuccessfully logged summary and full report to '{metrics_log_path}'")
    # ---MONITORING LOG ENDS HERE ---
    # ---- PLOTTING  ----
    if to_plot:
        print("\n--- Generating Model Interpretation Plots ---")
        
        # --- ROC Curve ---
        print("\nPlotting ROC Curve...")
        y_test_bin = label_binarize(y_test_encoded, classes=range(len(FLEET_LABELS)))
        fpr, tpr, roc_auc = {}, {}, {}
        for i, cls_name in enumerate(FLEET_LABELS):
            fpr[cls_name], tpr[cls_name], _ = roc_curve(y_test_bin[:, i], y_pred_proba[:, i])
            roc_auc[cls_name] = auc(fpr[cls_name], tpr[cls_name])

        plt.figure(figsize=(8, 6))
        for cls_name in FLEET_LABELS:
            plt.plot(fpr[cls_name], tpr[cls_name], label=f'ROC for {cls_name} (AUC = {roc_auc[cls_name]:.2f})')
        plt.plot([0, 1], [0, 1], 'k--')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curves')
        plt.legend(loc="lower right")
        plt.grid(True)
        plt.tight_layout()
        plt.show()

        # --- Feature Importance ---
        print("\nPlotting Feature Importances...")
        classifier = pipe.named_steps['classifier']
        if hasattr(classifier, 'feature_importances_'):
            preprocessor = pipe.named_steps['preprocessor']
            feature_names = preprocessor.get_feature_names_out()
            importances = classifier.feature_importances_
            
            feat_imp_df = pd.DataFrame({'feature': feature_names, 'importance': importances})
            top_25 = feat_imp_df.sort_values(by='importance', ascending=False).head(25)
            
            plt.figure(figsize=(10, 8))
            plt.barh(top_25['feature'], top_25['importance'])
            plt.xlabel('Importance')
            plt.ylabel('Feature')
            plt.title('Top 25 Feature Importances')
            plt.gca().invert_yaxis()
            plt.tight_layout()
            plt.show()
        # --- SHAP Analysis ---
        if SHAP_OK and model_name == 'xgboost':
            print("\n--- Starting Robust SHAP Analysis for XGBoost ---")
            
            # ---- Config ----
            out_dir = os.path.join(RESULTS_DIR, "shap_outputs")
            top_k_display = 25
            os.makedirs(out_dir, exist_ok=True)
            
            # ---- Inputs from the pipeline ----
            model = pipe.named_steps['classifier']
            preprocessor = pipe.named_steps['preprocessor']
            
            # Get feature names from the preprocessor
            feature_names = preprocessor.get_feature_names_out().tolist()
            
            # ---- Transform data ----
            X_train_transformed = preprocessor.transform(X_train)
            X_test_transformed = preprocessor.transform(X_test)
            
            # ---- FIX: Combine train and test data to analyze the full dataset ----
            print("Combining training and test sets for full dataset SHAP analysis...")
            if hasattr(X_train_transformed, "toarray"):
                # Handle sparse matrices by converting to dense
                X_train_dense = X_train_transformed.toarray()
                X_test_dense = X_test_transformed.toarray()
                X_all_dense = np.vstack((X_train_dense, X_test_dense))
                background_sample = shap.sample(X_train_dense, 100, random_state=RANDOM_STATE)
            else:
                # Handle dense arrays
                X_all_dense = np.vstack((X_train_transformed, X_test_transformed))
                background_sample = shap.sample(X_train_transformed, 100, random_state=RANDOM_STATE)
            
            # ---- Calculate SHAP values for the ENTIRE combined dataset ----
            print(f"⚠️ Calculating SHAP values for all {X_all_dense.shape[0]} data points. This may take a while...")
            explainer = shap.Explainer(model, background_sample, feature_names=feature_names)
            shap_values = explainer(X_all_dense)
            
            # ---- Global mean |SHAP| (calculated over all data) ----
            global_mean_abs = np.mean(np.abs(shap_values.values), axis=(0, 2))
            
            # ---- Save CSV ----
            df_global = pd.DataFrame({
                "feature": feature_names,
                "mean_abs_shap": global_mean_abs
            }).sort_values("mean_abs_shap", ascending=False)
            
            csv_path = os.path.join(out_dir, "global_mean_abs_shap.csv")
            df_global.to_csv(csv_path, index=False)
            print(f"Saved global mean |SHAP| CSV to {csv_path}")
            
            # ---- Plotting ----
            class_names = FLEET_LABELS
            
            # ---- Beeswarm per class (now includes ALL data points) ----
            for k, cname in enumerate(class_names):
                print(f"Generating SHAP beeswarm plot for class: {cname}")
                shap.summary_plot(
                    shap_values[:, :, k],
                    features=X_all_dense, # <-- Use the combined data for plotting
                    feature_names=feature_names,
                    max_display=top_k_display,
                    show=False
                )
                plt.title(f"SHAP Beeswarm — Class: {cname}")
                plt.tight_layout()
            
                safe_name = cname.replace('>','gt').replace('<=','le').replace('-','_')
                png_path = os.path.join(out_dir, f"beeswarm_class_{k}_{safe_name}.png")
                plt.savefig(png_path, dpi=200)
                plt.show()
                print(f"Saved beeswarm to {png_path}")
            
            # ---- Global top-k bar chart ----
            print("Generating overall SHAP summary bar plot...")
            shap.summary_plot(
                shap_values, 
                plot_type="bar",
                max_display=top_k_display,
                show=False
            )
            plt.title(f"Global Feature Importance (Top {top_k_display} Features)")
            plt.xlabel("Mean |SHAP Value| (average impact on model output magnitude)")
            plt.tight_layout()
            
            bar_path = os.path.join(out_dir, "global_topk_mean_abs_shap.png")
            plt.savefig(bar_path, dpi=200)
            plt.show()
            print(f"Saved global bar chart to {bar_path}")
        
        elif SHAP_OK:
            print("\n[Warning] SHAP analysis is currently only implemented for the 'xgboost' model in this script.")

    # ==============================================================================
    # 9. BUCKET-TO-MEDIAN MAPPING & FINAL PREDICTION
    # ==============================================================================
    print("\n--- Generating Predictions for Unlabeled Data ---")
    
    train_df = pd.DataFrame({
        "bucket": y_train_binned,
        TARGET_COL: y_train
    }).dropna()
    bucket_medians = train_df.groupby("bucket", observed=False)[TARGET_COL].median().to_dict()
    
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
        pred_bucket_unlabeled_encoded = np.argmax(proba_unlabeled, axis=1)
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
    
    return pipe, labeled, unlabeled

# ==============================================================================
# 4. COMMAND-LINE INTERFACE
# ==============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fleet Size Classification Pipeline")
    parser.add_argument("--csv_path", type=str, default="stage/final_merged_data_20.csv", help="Path to the input CSV file.")
    parser.add_argument("--bin_strategy", type=str, required=True, choices=["log3", "explicit3", "log4", "explicit4"], help="The binning strategy to use.")
    parser.add_argument("--model", type=str, default="xgboost", choices=["xgboost", "lightgbm", "randomforest"], help="The classification model to use.")
    parser.add_argument(
        "--naics_bin_strategy",
        type=str,
        default="target_driven", # Target-Variable-Driven Binning
        choices=["target_driven", "quantile", "topk_tail", "supervised"],
        help="The binning strategy for NAICS codes."
    )
    parser.add_argument("--plot", action="store_true", help="If set, generates and shows interpretation plots.")
    # Add the new 'note' argument here
    parser.add_argument("--note", type=str, default=None, help="An optional note to add to the performance log.")
    parser.add_argument("--n_iter", type=int, default=10, help="Number of iterations for RandomizedSearchCV.")
    parser.add_argument("--class_weight_strategy", type=str, default='balanced', help="Setup weight for groups.")
    parser.add_argument("--imbalance_strategy", type=str, default='none', choices=['none', 'SMOTE'], help="Strategy to handle class imbalance.")
    args = parser.parse_args()
    
    run_pipeline(
        csv_path=args.csv_path,  
        bin_strategy_name=args.bin_strategy,  
        naics_bin_strategy=args.naics_bin_strategy,
        model_name=args.model,  
        to_plot=args.plot,
        note=args.note,  
        n_iter=args.n_iter,
        class_weight_strategy=args.class_weight_strategy,
        imbalance_strategy=args.imbalance_strategy
    )