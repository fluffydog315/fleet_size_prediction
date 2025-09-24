import pandas as pd
import numpy as np
import os
from datetime import datetime
from imblearn.under_sampling import RandomUnderSampler

def random_undersample_and_save(
    df: pd.DataFrame,
    continuous_target_col: str,
    bins: list,
    output_path: str
):
    """
    Creates a binned target, then performs random undersampling to balance the classes.
    The output has the exact same columns as the input.

    Args:
        df (pd.DataFrame): The input DataFrame.
        continuous_target_col (str): The name of the continuous target column (e.g., "fleet_size").
        bins (list): A list of bin edges for binning the target.
        output_path (str): The full path to save the resulting CSV file.
    """
    # --- 1. Clean and Bin the Target Column ---
    print(f"Cleaning and binning target column '{continuous_target_col}'...")
    
    df[continuous_target_col] = pd.to_numeric(df[continuous_target_col], errors='coerce')
    df.dropna(subset=[continuous_target_col], inplace=True)

    binned_target_col_name = f"{continuous_target_col}_binned"
    labels = [f"<= {int(bins[1])}", f"{int(bins[1])+1}-{int(bins[2])}", f"> {int(bins[2])}"]
    df[binned_target_col_name] = pd.cut(df[continuous_target_col], bins=bins, labels=labels)
    df.dropna(subset=[binned_target_col_name], inplace=True)
    
    print("--- Original Class Distribution ---")
    print(df[binned_target_col_name].value_counts())
    print("-" * 35)

    # --- 2. Separate Features (X) and Target (y) ---
    # We keep all original columns in X for now
    X = df.drop(columns=[binned_target_col_name]) 
    y = df[binned_target_col_name]

    # --- 3. Apply Random Undersampling ---
    print("Applying Random Undersampling...")
    # This sampler does not require numeric data, so no one-hot encoding is needed.
    rus = RandomUnderSampler(sampling_strategy='auto', random_state=42)
    X_resampled, y_resampled = rus.fit_resample(X, y)

    print("\n--- Resampled Class Distribution After Random Undersampling ---")
    print(y_resampled.value_counts())
    print("-" * 35)

    # --- 4. Combine and Save ---
    # X_resampled now contains the subset of rows with the original columns
    final_df = X_resampled.copy()
    final_df[binned_target_col_name] = y_resampled

    output_dir = os.path.dirname(output_path)
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    final_df.to_csv(output_path, index=False)
    print(f"\n✅ Successfully saved resampled data to: {output_path}")
    print(f"The new dataset has the same columns and a more even distribution.")


# ==============================================================================
# --- Main Execution Block ---
# ==============================================================================
if __name__ == "__main__":
    try:
        print("Loading data from '../stage/final_merged_data_10.csv.gz'...")
        my_df = pd.read_csv('../stage/final_merged_data_10.csv.gz', low_memory=False)

        # You can still drop columns you know are irrelevant if you wish
        # For example: id_columns_to_drop = ['first_cust_key_dnb', ...]
        # my_df.drop(columns=id_columns_to_drop, inplace=True, errors='ignore')

        # --- Define parameters ---
        CONTINUOUS_TARGET_COL = "fleet_size"
        BINS = [-np.inf, 10, 50, np.inf]

        # --- Create a nicer, dynamic output path ---
        # 1. Get today's date as a string (e.g., '20250909')
        today_str = datetime.now().strftime('%Y%m%d')
        
        # 2. Create a descriptive filename with the date
        output_filename = f"balanced_subset_10_{today_str}.csv"
        
        # 3. Join the directory and filename to create the full path
        output_path = os.path.join("../stage", output_filename)
        
        print(f"Output will be saved to: {output_path}")

        # --- Run the main function ---
        random_undersample_and_save(
            df=my_df,
            continuous_target_col=CONTINUOUS_TARGET_COL,
            bins=BINS,
            output_path=output_path
        )

    except Exception as e:
        print(f"\nAn unexpected error occurred: {e}")