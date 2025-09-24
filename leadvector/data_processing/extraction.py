# =============================================================================
# Data Extraction and Processing Module
# =============================================================================
# This module contains functions to extract, process, and enrich marketing data
# from Snowflake. It supports command-line arguments for customization.
#
# Example Usage:
#   python data_processing_pipeline.py --card-count 50 --output-dir 'results'
# =============================================================================

import pandas as pd
import sys
import os
import argparse
import numpy as np
from typing import List, Optional


def test_snowflake_import():
    """
    A diagnostic function to test if the snowflake_utils module can be imported.
    Call this function from your notebook to verify your project path is set up correctly.
    """
    print("--- Running import test for snowflake_utils ---")
    try:
        from leadvector.snowflake_utils import fetch_snowflake_data
        print("✅ SUCCESS: 'fetch_snowflake_data' imported correctly.")
        print("Your environment is set up properly.")
        return True
    except ImportError as e:
        print("❌ FAILURE: Could not import 'fetch_snowflake_data'.")
        print(f"Error details: {e}")
        print("\n--- How to Fix ---")
        print("This usually means you are not running your script or Jupyter server")
        print("from the project's root directory (the folder that contains 'leadvector').")
        print("Please restart your Jupyter server from that root directory and try again.")
        return False

# Attempt to import the critical function. If it fails, create a dummy function
# so the module can still be imported for testing purposes.
try:
    from leadvector.snowflake_utils import fetch_snowflake_data
except ImportError:
    print("WARNING: Could not import 'fetch_snowflake_data'. Creating a dummy function.")
    print("Run 'test_snowflake_import()' to diagnose the problem.")
    def fetch_snowflake_data(query: str) -> pd.DataFrame:
        """Dummy function for fetching data. This is a fallback."""
        print(f"DUMMY FETCH: The real snowflake function was not imported.")
        # Return a dummy dataframe for testing the script logic
        query_upper = query.upper()
        if "MA_CUSTOMERS" in query_upper:
            return pd.DataFrame({
                'CUST_KEY': ['CUST1', 'CUST2'],
                'CUSTOMER_ACCOUNTS': [1, 2],
                'OUTSTANDING_CARDS_COUNT': [25, 30]
            })
        if "MA_ACCOUNTS" in query_upper:
            return pd.DataFrame({
                'GTM_CUSTOMER_NAME': ['CustName1', 'CustName2'],
                'PROGRAM_ID': ['Prog1', 'Prog2'],
                'SOURCE_ACCOUNT_ID': ['ACC1', 'ACC2'],
                'MACC_CUST_KEY': ['CUST1', 'CUST2'],
                'ACCOUNT_HIST_KEY': ['H1', 'H2'],
                'ACCOUNT_STATUS_DESC': ['Active', 'Active'],
                'macc_outstanding_cards_count': [25, 30]
            })
        if "DIM_ACCOUNT" in query_upper:
            return pd.DataFrame({
                'COMPANY_PK': ['COMP1', 'COMP2'],
                'ACCOUNT_NUMBER': ['ACC1', 'ACC2'],
                'COMPANY': ['Company A', 'Company B']
            })
        if "DIM_MARKETINGCOMPANYSITE" in query_upper:
            return pd.DataFrame({
                'COMPANY_PK': ['COMP1', 'COMP2'],
                'COMPANY_NAME': ['Company A', 'Company B'],
                'pipe_fleet_size': [10, 50],
                'DUNS_NMBR': ['123456789', '987654321'],
                'DBT_UPDATED_AT': pd.to_datetime(['2023-01-01', '2023-01-02']),
                'ISACTFLG': ['Y', 'Y']
            })
        if "DIM_POLK" in query_upper:
            return pd.DataFrame({
                'COMPANY_PK': ['COMP1', 'COMP2'],
                'polk_fleet_size': [12, 55]
            })
        if "DIM_HAVILL" in query_upper:
            return pd.DataFrame({
                'COMPANY_PK': ['COMP1', 'COMP2'],
                'havill_tot_veh': [15, 48]
            })
        if "DIM_DNB" in query_upper:
             return pd.DataFrame({
                'company_pk': ['COMP1', 'COMP2'],
                'duns_number': ['123456789', '987654321'],
                'hq_parent_duns_number': [None, '987654321'],
                'dom_ult_duns_number': ['123456789', '987654321'],
                'global_ult_duns_num': ['123456789', '987654321']
            })
        # Return an empty DataFrame if no query matches
        return pd.DataFrame()


def get_significant_customers(card_threshold: int = 20) -> pd.DataFrame:
    """
    Fetches customers with a number of outstanding cards greater than or
    equal to the specified threshold.

    Args:
        card_threshold (int): The minimum number of outstanding cards for a
                              customer to be considered significant.

    Returns:
        pd.DataFrame: A DataFrame containing CUST_KEY, CUSTOMER_ACCOUNTS,
                      and OUTSTANDING_CARDS_COUNT for significant customers.
    """
    print(f"--- Fetching significant customers (>= {card_threshold} cards) ---")
    query = f"""
        SELECT
            mac.CUST_KEY,
            mac.CUSTOMER_ACCOUNTS,
            mac.OUTSTANDING_CARDS_COUNT
        FROM GLOBAL_FLEET_ANALYTICS.MARKETING.ma_customers AS mac
        WHERE mac.OUTSTANDING_CARDS_COUNT >= {card_threshold}
    """
    df_customer = fetch_snowflake_data(query)
    print(f"Fetched {len(df_customer)} significant customers.")
    return df_customer

def get_filtered_accounts(customer_keys: List[str]) -> pd.DataFrame:
    """
    Fetches active account information for a given list of customer keys.

    Args:
        customer_keys (List[str]): A list of customer keys (CUST_KEY) to
                                   filter the accounts table.

    Returns:
        pd.DataFrame: A DataFrame with account details for the specified customers.
    """
    if not customer_keys:
        print("No customer keys provided. Skipping account fetch.")
        return pd.DataFrame()

    print(f"--- Fetching accounts for {len(customer_keys)} customers ---")
    # Escape single quotes in keys to prevent SQL errors
    escaped_keys = [key.replace("'", "''") for key in customer_keys]
    cust_keys_str = ", ".join([f"'{key}'" for key in escaped_keys])

    query = f"""
        SELECT
            GTM_CUSTOMER_NAME,
            PROGRAM_ID,
            SOURCE_ACCOUNT_ID,
            ACCOUNT_HIST_KEY,
            ACCOUNT_STATUS_DESC,
            CONCAT(GTM_CUSTOMER_NAME, PROGRAM_ID) as MACC_CUST_KEY,
            OUTSTANDING_CARDS_COUNT as macc_outstanding_cards_count
        FROM GLOBAL_FLEET_ANALYTICS.MARKETING.ma_accounts
        WHERE ACCOUNT_STATUS_DESC <> 'Terminated'
        AND (GTM_CUSTOMER_NAME || PROGRAM_ID) IN ({cust_keys_str})
    """
    df_accounts = fetch_snowflake_data(query)
    print(f"Fetched {len(df_accounts)} filtered active accounts.")
    return df_accounts

def get_dim_account_data(source_account_ids: List[str]) -> pd.DataFrame:
    """
    Fetches distinct account dimension data based on a list of source account IDs.

    Args:
        source_account_ids (List[str]): A list of SOURCE_ACCOUNT_ID values.

    Returns:
        pd.DataFrame: A DataFrame with COMPANY_PK, ACCOUNT_NUMBER, and COMPANY.
    """
    if not source_account_ids:
        print("No source account IDs provided. Skipping dimension account fetch.")
        return pd.DataFrame()

    print(f"--- Fetching dimension data for {len(source_account_ids)} accounts ---")
    acc_keys_str = ", ".join([f"'{key}'" for key in source_account_ids])

    query = f"""
        SELECT DISTINCT
            COMPANY_PK,
            ACCOUNT_NUMBER,
            COMPANY
        FROM GLOBAL_FLEET_ANALYTICS.MARKETING_PIPELINE.dim_account
        WHERE ACCOUNT_NUMBER IN ({acc_keys_str})
    """
    df_dim_account = fetch_snowflake_data(query)
    print(f"Fetched {len(df_dim_account)} unique dimension account records.")
    return df_dim_account

def create_base_mapping(df_customer: pd.DataFrame, df_accounts: pd.DataFrame, df_dim_account: pd.DataFrame) -> pd.DataFrame:
    """
    Merges customer, accounts, and dimension data to create a base mapping.

    Args:
        df_customer (pd.DataFrame): DataFrame of significant customers.
        df_accounts (pd.DataFrame): DataFrame of filtered accounts.
        df_dim_account (pd.DataFrame): DataFrame of dimension account data.

    Returns:
        pd.DataFrame: A DataFrame mapping COMPANY_PK to CUST_KEY.
    """
    print("--- Creating base mapping by merging data ---")
    # Ensure join keys are of the same type
    df_accounts['SOURCE_ACCOUNT_ID'] = df_accounts['SOURCE_ACCOUNT_ID'].astype(str)
    df_dim_account['ACCOUNT_NUMBER'] = df_dim_account['ACCOUNT_NUMBER'].astype(str)

    # Merge customers with accounts
    df_merged = pd.merge(
        left=df_customer,
        right=df_accounts,
        left_on='CUST_KEY',
        right_on='MACC_CUST_KEY',
        how='inner'
    )

    # Merge the result with dimension account data
    df_merged = pd.merge(
        left=df_merged,
        right=df_dim_account,
        left_on='SOURCE_ACCOUNT_ID',
        right_on='ACCOUNT_NUMBER',
        how='inner'
    )

    # Select, deduplicate, and sort the final mapping
    df_dim_acc = df_merged[['COMPANY_PK', 'ACCOUNT_NUMBER', 'CUST_KEY', 'COMPANY', 'OUTSTANDING_CARDS_COUNT']] \
        .drop_duplicates() \
        .sort_values(by='COMPANY_PK') \
        .reset_index(drop=True)

    print(f"Created the core 'dim_acc' mapping with {len(df_dim_acc)} rows.")
    return df_dim_acc

def remove_abnormal_customers(df_dim_acc: pd.DataFrame) -> pd.DataFrame:
    """
    Removes customers that are linked to more than one company.

    Args:
        df_dim_acc (pd.DataFrame): The base mapping DataFrame.

    Returns:
        pd.DataFrame: A cleaned DataFrame with abnormal customers removed.
    """
    print("--- Identifying and removing abnormal customers ---")
    # Find customers linked to multiple companies
    s_abnormal_customer = df_dim_acc.groupby('CUST_KEY')['COMPANY_PK'].nunique()
    abnormal_cust_keys = s_abnormal_customer[s_abnormal_customer > 1].index

    # Filter out the abnormal customers
    df_fixed = df_dim_acc[~df_dim_acc['CUST_KEY'].isin(abnormal_cust_keys)]
    print(f"Removed {len(abnormal_cust_keys)} customers linked to multiple companies.")
    print(f"Resulting DataFrame has {len(df_fixed)} rows.")
    return df_fixed

def create_final_mapping(df_fixed_dim_acc: pd.DataFrame) -> pd.DataFrame:
    """
    Creates the final mapping by selecting the first CUST_KEY for each COMPANY_PK.

    Args:
        df_fixed_dim_acc (pd.DataFrame): The cleaned mapping DataFrame.

    Returns:
        pd.DataFrame: A final DataFrame with a single CUST_KEY per COMPANY_PK.
    """
    print("--- Creating final one-to-one company-customer mapping ---")
    # Sort to ensure consistent "first" key selection
    df_sorted = df_fixed_dim_acc.sort_values(by=['COMPANY_PK', 'CUST_KEY'])

    # Drop duplicates to get the first 'CUST_KEY' for each 'COMPANY_PK'
    df_collapsed = df_sorted.drop_duplicates(subset=['COMPANY_PK'], keep='first')

    # Rename column for clarity and standardize to lowercase
    df_collapsed = df_collapsed.rename(columns={'CUST_KEY': 'first_cust_key'})
    df_collapsed.columns = df_collapsed.columns.str.lower()

    print(f"Final mapping created with {len(df_collapsed)} unique companies.")
    return df_collapsed

def get_company_site_data(company_pks: List[str], output_dir: str = 'output', card_count: int = 20) -> Optional[pd.DataFrame]:
    """
    Fetches and processes company site information for a given list of company_pks.

    Args:
        company_pks (List[str]): A list of COMPANY_PK values to filter the query.
        output_dir (str): The directory where the output CSV file will be saved.
        card_count (int): The card threshold, used for naming the output file.

    Returns:
        Optional[pd.DataFrame]: A processed DataFrame with unique company site data,
                                or None if no data is found.
    """
    if not company_pks:
        print("No company PKs provided. Skipping company site data fetch.")
        return None

    print(f"--- Fetching company site data for {len(company_pks)} companies ---")
    formatted_keys = ", ".join([f"'{key}'" for key in company_pks])

    query_marketingcompanysite = f"""
        SELECT distinct COMPANY_PK
        , COMPANY_NAME
        , FLEET_SIZE as pipe_fleet_size
        , DUNS_NMBR
        , MFS_FLEETSEEK_TOTALVEH as pipe_fleetseek_totalveh
        , MFS_HAVILL_TOT_VEHICLES as pipe_havill_totalveh
        , MFS_POLK_FLEETSIZE as pipe_polk_fleetsize
        , NAICS_CODE
        , FLEET_SIZE_BIN
        , TAC_LATITUDE
        , TAC_LONGITUDE
        , NUM_OF_EMPLOYEES
        , STATE_CODE
        , CITY
        , COUNTRY
        , POSTAL_CODE
        , DBT_UPDATED_AT
        , ISACTFLG
        FROM GLOBAL_FLEET_ANALYTICS.MARKETING_PIPELINE.DIM_MARKETINGCOMPANYSITE
        WHERE COMPANY_PK IN ({formatted_keys})
        and ISACTFLG = 'Y'
    """

    df_companysite = fetch_snowflake_data(query_marketingcompanysite)
    if df_companysite.empty:
        print("No company site data returned from Snowflake.")
        return None

    df_companysite.columns = df_companysite.columns.str.lower()
    
    print("--- Processing company site data ---")
    df_companysite_unique = (
        df_companysite
        .sort_values('dbt_updated_at', ascending=False)
        .drop_duplicates(subset=['company_pk'], keep='first')
        .dropna(subset=['company_name'])
    )
    
    # Create the output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    output_filename = os.path.join(output_dir, f'df_companysite_{card_count}.csv')
    df_companysite_unique.to_csv(output_filename, index=False)

    print(f"Processed {len(df_companysite_unique)} unique company records.")
    print(f"Company site data saved to '{output_filename}'")
    
    return df_companysite_unique

def merge_customer_and_site_data(df_customer_data: pd.DataFrame, df_site_data: pd.DataFrame, output_dir: str = 'output', card_count: int = 20) -> pd.DataFrame:
    """
    Merges the final customer mapping data with the company site data.

    Args:
        df_customer_data (pd.DataFrame): The DataFrame from create_final_mapping.
        df_site_data (pd.DataFrame): The DataFrame from get_company_site_data.
        output_dir (str): The directory to save the final merged CSV.
        card_count (int): The card threshold, used for naming the output file.

    Returns:
        pd.DataFrame: The final merged DataFrame.
    """
    print("--- Merging customer and company site data ---")
    
    # Ensure the join key is of the same type
    df_customer_data['company_pk'] = df_customer_data['company_pk'].astype(str)
    df_site_data['company_pk'] = df_site_data['company_pk'].astype(str)

    df_merged = pd.merge(
        df_customer_data,
        df_site_data,
        on='company_pk',
        how='inner'
    )
    
    print(f"Number of companies in customer dataframe: {len(df_customer_data)}")
    print(f"Number of companies after merging with companysite table: {len(df_merged)}")
    
    # Create the output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    output_filename = os.path.join(output_dir, f'merged_customer_companysite_{card_count}.csv')
    df_merged.to_csv(output_filename, index=False)
    
    print(f"Final merged data saved to '{output_filename}'")
    
    return df_merged

def enrich_with_polk_and_havill(df_merged_data: pd.DataFrame, output_dir: str = 'output', card_count: int = 20) -> pd.DataFrame:
    """
    Enriches the merged customer and site data with Polk and Havill fleet information.

    Args:
        df_merged_data (pd.DataFrame): The merged DataFrame of customer and site data.
        output_dir (str): The directory to save the final enriched CSV.
        card_count (int): The card threshold, used for naming the output file.

    Returns:
        pd.DataFrame: The final enriched DataFrame.
    """
    print("\n--- Enriching with Polk and Havill Data ---")
    company_pks = df_merged_data['company_pk'].unique().tolist()
    formatted_keys = ", ".join([f"'{key}'" for key in company_pks])

    # Fetch DIM_POLK
    query_polk = f"""
        SELECT COMPANY_PK, max(FLEET_SIZE) as polk_fleet_size
        FROM GLOBAL_FLEET_ANALYTICS.MARKETING_PIPELINE.DIM_POLK
        WHERE COMPANY_PK IN ({formatted_keys})
        GROUP BY 1
    """
    df_polk = fetch_snowflake_data(query_polk)
    df_polk.columns = df_polk.columns.str.lower()
    print(f"Fetched {len(df_polk)} rows from DIM_POLK.")

    # Fetch DIM_HAVILL
    query_havill = f"""
        SELECT COMPANY_PK, max(TOT_VEHICLES) as havill_tot_veh
        FROM GLOBAL_FLEET_ANALYTICS.MARKETING_PIPELINE.DIM_HAVILL
        WHERE COMPANY_PK IN ({formatted_keys})
        GROUP BY 1
    """
    df_havill = fetch_snowflake_data(query_havill)
    df_havill.columns = df_havill.columns.str.lower()
    print(f"Fetched {len(df_havill)} rows from DIM_HAVILL.")

    # Ensure key columns are strings for consistent merging
    df_merged_data['company_pk'] = df_merged_data['company_pk'].astype(str)
    if not df_polk.empty:
        df_polk['company_pk'] = df_polk['company_pk'].astype(str)
    if not df_havill.empty:
        df_havill['company_pk'] = df_havill['company_pk'].astype(str)

    # Perform left joins
    df_enriched = df_merged_data
    if not df_polk.empty:
        df_enriched = pd.merge(df_enriched, df_polk, on='company_pk', how='left')
    if not df_havill.empty:
        df_enriched = pd.merge(df_enriched, df_havill, on='company_pk', how='left')

    # Create the new max_external_fleet_size column
    fleet_cols = []
    if 'polk_fleet_size' in df_enriched.columns:
        df_enriched['polk_fleet_size'] = pd.to_numeric(df_enriched['polk_fleet_size'], errors='coerce')
        fleet_cols.append('polk_fleet_size')
    if 'havill_tot_veh' in df_enriched.columns:
        df_enriched['havill_tot_veh'] = pd.to_numeric(df_enriched['havill_tot_veh'], errors='coerce')
        fleet_cols.append('havill_tot_veh')
    
    if fleet_cols:
        df_enriched['max_external_fleet_size'] = df_enriched[fleet_cols].max(axis=1)

    print("Merges completed.")
    
    # Save the final enriched file
    os.makedirs(output_dir, exist_ok=True)
    output_filename = os.path.join(output_dir, f'companysite_polk_havill_{card_count}.csv')
    df_enriched.to_csv(output_filename, index=False)
    
    print(f"Final enriched data with {len(df_enriched)} rows saved to '{output_filename}'")
    
    return df_enriched


def get_dnb_data(pipe_df: pd.DataFrame, output_dir: str = 'output', card_count: int = 20) -> pd.DataFrame:
    """
    Fetches, cleans, and merges Dun & Bradstreet (D&B) data with the provided
    pipeline DataFrame, then filters for qualified matches.

    Args:
        pipe_df (pd.DataFrame): The input DataFrame which must contain 'company_pk',
                                'duns_nmbr', and 'isactflg' columns.
        output_dir (str): The directory where the output CSV file will be saved.
        card_count (int): The card threshold, used for naming the output file.

    Returns:
        pd.DataFrame: A DataFrame containing the final, qualified rows.
    """
    print("\n--- Running Enhanced D&B Data Processing and Qualification ---")

    # --- 1. VALIDATE INPUT AND FETCH DATA ---
    required_cols = ['company_pk', 'duns_nmbr', 'isactflg']
    if not all(col in pipe_df.columns for col in required_cols):
        missing = set(required_cols) - set(pipe_df.columns)
        raise ValueError(f"Input DataFrame is missing required columns: {missing}")

    company_pks = pipe_df['company_pk'].unique().tolist()
    if not company_pks:
        print("No company PKs found in the provided DataFrame. Skipping D&B fetch.")
        return pd.DataFrame()

    print(f"Querying D&B data for {len(company_pks)} unique companies.")
    formatted_keys = ", ".join([f"'{key}'" for key in company_pks])
    query_dnb_duplicate = f"""
        SELECT *
        FROM GLOBAL_FLEET_ANALYTICS.MARKETING_PIPELINE.DIM_DNB
        WHERE COMPANY_PK IN ({formatted_keys})
    """
    dnb_duplicate = fetch_snowflake_data(query_dnb_duplicate)

    if dnb_duplicate.empty:
        print("No matching data found in DIM_DNB table.")
        return pd.DataFrame()

    dnb_duplicate.columns = dnb_duplicate.columns.str.lower()
    df_dnb = dnb_duplicate.sort_values(by='company_pk').reset_index(drop=True)
    print(f"Fetched {len(df_dnb)} D&B records from Snowflake.")

    # --- 2. CLEAN DATA / STANDARDIZE DUNS NUMBER FORMATS ---
    print("--- Cleaning and standardizing all DUNS number columns... ---")
    duns_cols_to_clean = [
        'duns_number', 'hq_parent_duns_number',
        'dom_ult_duns_number', 'global_ult_duns_num'
    ]

    for col in duns_cols_to_clean:
        if col in df_dnb.columns:
            mask = df_dnb[col].notna()
            df_dnb[col] = df_dnb[col].astype(object)
            df_dnb.loc[mask, col] = (pd.to_numeric(df_dnb.loc[mask, col], errors='coerce')
                                      .astype('Int64').astype(str).str.zfill(9))

    if 'duns_nmbr' in pipe_df.columns:
        mask = pipe_df['duns_nmbr'].notna()
        pipe_df['duns_nmbr'] = pipe_df['duns_nmbr'].astype(object)
        pipe_df.loc[mask, 'duns_nmbr'] = (pd.to_numeric(pipe_df.loc[mask, 'duns_nmbr'], errors='coerce')
                                           .astype('Int64').astype(str).str.zfill(9))
    print("--- Data cleaning complete. ---")

    # --- 3. MERGE, ANALYZE, AND QUALIFY ---
    print("--- Merging pipeline data with cleaned D&B data... ---")
    df_dnb['company_pk'] = df_dnb['company_pk'].astype(str)
    pipe_df['company_pk'] = pipe_df['company_pk'].astype(str)

    merged_df = pd.merge(df_dnb, pipe_df[pipe_df['isactflg'] == 'Y'], on='company_pk', how='inner')
    print(f"Merged DataFrame has {len(merged_df)} rows.")

    parent_duns_cols = ['duns_nmbr', 'global_ult_duns_num', 'dom_ult_duns_number', 'hq_parent_duns_number']
    merged_df['parent_duns_coalesced'] = merged_df[parent_duns_cols].bfill(axis=1).iloc[:, 0]
    merged_df['most_frequent_parent_duns'] = merged_df.groupby('company_pk')['parent_duns_coalesced'].transform(
        lambda x: x.mode()[0] if not x.mode().empty else np.nan
    )

    print("--- Filtering for qualified rows... ---")
    cond1 = merged_df['duns_nmbr'] == merged_df['duns_number']
    cond2 = merged_df['most_frequent_parent_duns'] == merged_df['duns_number']
    qualified_df = merged_df[cond1 | cond2].copy()

    print(f"Found {len(qualified_df)} qualified rows after filtering.")

    # --- 4. SAVE AND RETURN RESULT ---
    if not qualified_df.empty:
        os.makedirs(output_dir, exist_ok=True)
        output_filename = os.path.join(output_dir, f'qualified_dnb_data_{card_count}.csv')
        qualified_df.to_csv(output_filename, index=False)
        print(f"Successfully saved qualified data to '{output_filename}'")
    else:
        print("No qualified rows to save.")

    return qualified_df

def main(output_dir: str = '.', card_count: int = 20) -> Optional[pd.DataFrame]:
    """
    Main function to run the entire data extraction and processing pipeline.

    This function executes the following steps:
    1. Fetches significant customers based on a card threshold.
    2. Gathers associated active accounts for those customers.
    3. Retrieves account dimension data.
    4. Creates a base mapping of companies to customers.
    5. Cleans the data by removing customers linked to multiple companies.
    6. Creates a final, one-to-one mapping between company and customer.
    7. Fetches company site data for the mapped companies.
    8. Merges customer and site data, then enriches it with Polk and Havill data.
    9. Fetches and qualifies Dun & Bradstreet (D&B) data for the enriched companies.
    10. Merges the qualified D&B data with the Polk/Havill data.

    Returns:
        Optional[pd.DataFrame]: The final merged DataFrame, or None if
                                the pipeline fails at any step.
    """
    print("Starting the data extraction pipeline...")

    # Step 1: Get significant customers
    df_customer = get_significant_customers(card_threshold=card_count)
    if df_customer.empty:
        print("No significant customers found. Exiting pipeline.")
        return None

    # Step 2: Get filtered accounts based on customers
    cust_keys = df_customer['CUST_KEY'].unique().tolist()
    df_accounts = get_filtered_accounts(cust_keys)
    if df_accounts.empty:
        print("No associated accounts found. Exiting pipeline.")
        return None

    # Step 3: Get dimension data based on accounts
    source_ids = df_accounts['SOURCE_ACCOUNT_ID'].unique().tolist()
    df_dim_account = get_dim_account_data(source_ids)
    if df_dim_account.empty:
        print("No dimension account data found. Exiting pipeline.")
        return None

    # Step 4: Create the initial mapping
    df_dim_acc = create_base_mapping(df_customer, df_accounts, df_dim_account)

    # Step 5: Clean the mapping by removing abnormal customers
    df_fixed_dim_acc = remove_abnormal_customers(df_dim_acc)

    # Step 6: Create the final one-to-one mapping
    df_final_mapping = create_final_mapping(df_fixed_dim_acc)

    # Step 7: Fetch company site data for the final list of companies
    company_pks = df_final_mapping['company_pk'].unique().tolist()
    df_site_data = get_company_site_data(company_pks, output_dir=output_dir, card_count=card_count)
    if df_site_data is None or df_site_data.empty:
        print("No company site data found. Exiting pipeline.")
        return None

    # Intermediate Step: Merge the mapping and site data before enrichment
    df_merged = merge_customer_and_site_data(df_final_mapping, df_site_data, output_dir=output_dir, card_count=card_count)
    if df_merged.empty:
        print("Data merge resulted in an empty DataFrame. Exiting pipeline.")
        return None

    # Step 8: Enrich with Polk and Havill data
    polk_df = enrich_with_polk_and_havill(df_merged, output_dir=output_dir, card_count=card_count)
    if polk_df.empty:
        print("Enrichment with Polk and Havill data failed or returned no data. Exiting.")
        return None
    
    # Step 9: Enrich with D&B data
    dnb_df = get_dnb_data(df_merged, output_dir=output_dir, card_count=card_count)
    if dnb_df.empty:
        print("D&B data processing returned no qualified records. Exiting.")
        return None

    # Step 10: Final merge of D&B and Polk dataframes
    print("\n--- Merging final D&B and Polk/Havill dataframes ---")
    # Note: dnb_df is derived from polk_df, so this merge adds redundant columns
    # which pandas will handle by adding suffixes (_x, _y).
    final_df = pd.merge(dnb_df, polk_df, on='company_pk', how='inner', suffixes=('_dnb', '_polk'))
    print(f"Final merge complete. Resulting DataFrame has {len(final_df)} rows.")

    # Save the final merged file
    os.makedirs(output_dir, exist_ok=True)
    output_filename = os.path.join(output_dir, f'final_merged_data_{card_count}.csv')

    # Handle potential duplicate columns from the merge before renaming
    if 'max_external_fleet_size_polk' in final_df.columns:
         final_df.rename(columns={'max_external_fleet_size_polk': 'fleet_size'}, inplace=True)
    elif 'max_external_fleet_size' in final_df.columns:
         final_df.rename(columns={'max_external_fleet_size': 'fleet_size'}, inplace=True)

    final_df.to_csv(output_filename, index=False)

    print(f"\nPipeline finished successfully!")
    print(f"Final merged data saved to '{output_filename}'")
    print("Preview of the final data:")
    print(final_df.head())

    return final_df


if __name__ == '__main__':
    # This block allows the script to be run directly from the command line.
    
    # 1. Create the parser
    parser = argparse.ArgumentParser(description="Run the data extraction and enrichment pipeline.")
    
    # 2. Add arguments
    parser.add_argument(
        '--card-count',
        type=int,
        default=20,
        help='The minimum number of outstanding cards for a customer to be considered significant. (Default: 20)'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='stage',
        help="The directory to save the output CSV files. (Default: 'stage')"
    )
    
    # 3. Parse the arguments from the command line
    args = parser.parse_args()
    
    # 4. Call the main function with the parsed arguments
    print(f"Running pipeline with Card Count Threshold: {args.card_count} and Output Directory: '{args.output_dir}'")
    final_df = main(output_dir=args.output_dir, card_count=args.card_count)
    
    if final_df is not None:
        print("\nScript executed successfully. DataFrame returned.")
    else:
        print("\nScript finished with errors or no data was processed.")

