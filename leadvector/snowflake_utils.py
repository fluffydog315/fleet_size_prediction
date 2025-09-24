# src/snowflake_utils.py

import os
import pandas as pd
import snowflake.connector
from configparser import ConfigParser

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
        return pd.DataFrame()


# --- NEW: Helper function to find the project root ---
def get_project_root() -> str:
    """Returns the absolute path to the project root directory."""
    # The path of the current file (src/snowflake_utils.py)
    current_file_path = os.path.abspath(__file__)
    # The directory of the current file (src/)
    src_dir = os.path.dirname(current_file_path)
    # The project root is one level up from src/
    return os.path.dirname(src_dir)

def fetch_snowflake_data(sql_query: str, config_file: str = None) -> pd.DataFrame:
    """
    Connects to Snowflake, executes a query, and returns a DataFrame.
    Automatically finds the config file in the project's 'config' directory.

    Args:
        sql_query (str): The SQL query to be executed.
        config_file (str): The path to the configuration file. 
                           Defaults to 'config.ini'.

    Returns:
        pd.DataFrame: A pandas DataFrame containing the query results.
                      Returns an empty DataFrame if an error occurs.
    """
    # Read connection parameters from the config file
    if config_file is None:
        # If no path is provided, construct the default path from the project root
        project_root = get_project_root()
        config_file = os.path.join(project_root, 'config', 'config.ini')

    if not os.path.exists(config_file):
        raise FileNotFoundError(f"Configuration file not found at: {config_file}")

    # Read connection parameters from the config file
    parser = ConfigParser()
    parser.read(config_file)
    
    conn_params = {}
    if parser.has_section('snowflake'):
        params = parser.items('snowflake')
        for param in params:
            conn_params[param[0]] = param[1]
    else:
        raise Exception(f'Section [snowflake] not found in the {config_file} file.')

    conn = None
    try:
        # Establish the connection
        conn = snowflake.connector.connect(**conn_params)
        #print("Connection to Snowflake successful!")

        # Execute query and fetch into a DataFrame
        
        cursor = conn.cursor()
        cursor.execute(sql_query)
        df = cursor.fetch_pandas_all()
        
        #print(f"Data fetched successfully! Found {len(df)} rows.")
        return df

    except Exception as e:
        print(f"An error occurred: {e}")
        # Return an empty DataFrame in case of an error
        return pd.DataFrame()

    finally:
        # Always close the connection
        if conn:
            conn.close()
            print("Snowflake connection closed.")
# src/snowflake_utils.py (Class version)



class SnowflakeConnector:
    """
    A robust Snowflake connector class that can be used as a context manager.
    """
    def __init__(self, config_file: str = 'config.ini'):
        if config_file is None:
            project_root = get_project_root() # Use the same helper function
            config_file = os.path.join(project_root, 'config', 'config.ini')
        
        if not os.path.exists(config_file):
            raise FileNotFoundError(f"Configuration file not found at: {config_file}")
        
        parser = ConfigParser()
        parser.read(config_file)
        
        self.conn_params = {}
        if parser.has_section('snowflake'):
            params = parser.items('snowflake')
            for param in params:
                self.conn_params[param[0]] = param[1]
        else:
            raise Exception(f'Section [snowflake] not found in the {config_file} file.')
            
        self.conn = None
        self.cursor = None

    def __enter__(self):
        """Establish the connection when entering the 'with' block."""
        try:
            self.conn = snowflake.connector.connect(**self.conn_params)
            self.cursor = self.conn.cursor()
            print("Connection to Snowflake successful!")
            return self
        except Exception as e:
            print(f"Failed to connect to Snowflake: {e}")
            raise

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Close the connection when exiting the 'with' block."""
        if self.cursor:
            self.cursor.close()
        if self.conn:
            self.conn.close()
        print("Snowflake connection closed.")

    def query_to_df(self, sql_query: str) -> pd.DataFrame:
        """Executes a query and returns results as a pandas DataFrame."""
        if not self.conn:
            raise Exception("Connection is not established. Use within a 'with' block.")
        try:
            df = self.cursor.execute(sql_query).fetch_pandas_all()
            print(f"Query executed successfully! Found {len(df)} rows.")
            return df
        except Exception as e:
            print(f"Failed to execute query: {e}")
            return pd.DataFrame()
    
    def execute_sql_file(filepath: str) -> pd.DataFrame:
        """
        Reads a SQL query from a file, executes it, and returns a DataFrame.
    
        Args:
            filepath (str): The full path to the .sql file.
    
        Returns:
            pd.DataFrame: A pandas DataFrame with the query results.
                          Returns an empty DataFrame if the file is not found or an error occurs.
        """
        print(f"Attempting to execute SQL from file: {filepath}")
        try:
            with open(filepath, 'r') as file:
                sql_query = file.read()
            
            # Reuse the existing function to connect and fetch data
            return fetch_snowflake_data(sql_query)
    
        except FileNotFoundError:
            print(f"❌ ERROR: The file was not found at '{filepath}'")
            return pd.DataFrame()
        except Exception as e:
            print(f"❌ An unexpected error occurred: {e}")
            return pd.DataFrame()