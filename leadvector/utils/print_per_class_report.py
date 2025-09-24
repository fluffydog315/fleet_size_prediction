import pandas as pd
import json

def expand_json_column(df: pd.DataFrame, json_column_name: str) -> pd.DataFrame:
    """
    Parses a column of JSON strings and expands it into new columns.

    This function handles dynamic JSON structures where each row might have
    different keys.

    Args:
        df: The input DataFrame.
        json_column_name: The name of the column containing JSON strings.

    Returns:
        A new DataFrame with the JSON data expanded into new columns.
    """
    # Create a list to hold the parsed dictionaries from each row
    parsed_data = []

    # Iterate through the JSON column and safely parse each string
    for json_string in df[json_column_name]:
        try:
            # json.loads() converts a single JSON string into a Python dictionary
            parsed_data.append(json.loads(json_string))
        except (json.JSONDecodeError, TypeError):
            # If a value is not a valid JSON string or is not a string,
            # append an empty dictionary to avoid errors.
            parsed_data.append({})

    # Use json_normalize to convert the list of dictionaries into a DataFrame.
    # This automatically handles dynamic keys and varying structures.
    normalized_df = pd.json_normalize(parsed_data)

    # For clarity, you can add a prefix to the new columns
    normalized_df = normalized_df.add_prefix(f"{json_column_name}.")

    # Drop the original, raw JSON column
    df_without_json = df.drop(columns=[json_column_name])

    # Concatenate the original data with the new, expanded JSON columns
    final_df = pd.concat([df_without_json.reset_index(drop=True), normalized_df], axis=1)

    return final_df

# --- Main Execution ---
if __name__ == "__main__":
    # Set display options to see all columns of the wide DataFrame
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 200)

    # 1. Load your log file
    # Replace 'model_performance_log.csv' with the actual path to your file
    try:
        log_df = pd.read_csv('../result/model_performance_log.csv')
        print("--- Original DataFrame ---")
        print(log_df.head())
        print("\n")

        # 2. Call the function to expand the JSON column
        expanded_df = expand_json_column(df=log_df, json_column_name='classification_report_json')

        # 3. Print the final, expanded DataFrame
        print("--- Expanded DataFrame with Dynamic JSON Columns ---")
        print(expanded_df)

    except FileNotFoundError:
        print("Error: 'model_performance_log.csv' not found. Please ensure the file is in the correct directory.")
