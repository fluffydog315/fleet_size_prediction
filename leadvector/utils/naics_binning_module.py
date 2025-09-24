import pandas as pd
import numpy as np
import math
from collections import defaultdict
from typing import Literal, Optional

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

def analyze_naics_bins(naics_avg_fleet_size: pd.DataFrame, naics_column: str, fleet_size_column: str):
    """
    Analyzes and prints a summary of the NAICS bins created.
    """
    analysis = naics_avg_fleet_size.groupby('bin', observed=False).agg(
        naics_codes_count=(naics_column, 'count'),
        avg_fleet_size=(fleet_size_column, 'mean')
    ).sort_index()

    print("\n--- NAICS Bin Analysis ---")
    print(analysis.to_string())
    print("--------------------------\n")

def create_naics_bins(df: pd.DataFrame, naics_column: str, fleet_size_column: str, num_bins: int = 20):
    """
    Creates NAICS bins based on average fleet size using a robust binning strategy.
    
    This function handles the problem of duplicate values at bin boundaries by using
    make_edges to create well-defined bins, and then applies them with pd.cut.
    """
    if df.empty:
        raise ValueError("Input DataFrame is empty.")
    
    # Calculate the average fleet size for each NAICS code
    #naics_avg_fleet_size = df.groupby(naics_column)[fleet_size_column].mean().reset_index()
    naics_avg_fleet_size = df.groupby(naics_column, observed=False)[fleet_size_column].mean().reset_index()
    
    # Create bin edges using the make_edges function for robust binning
    naics_fleet_sizes_for_binning = naics_avg_fleet_size[fleet_size_column]
    edges = make_edges(y_train=naics_fleet_sizes_for_binning, n_bins=num_bins, mode="quantile")
    print(f"naics bin edge:{edges}")

    # Use pd.cut to assign NAICS codes to the new bins
    naics_avg_fleet_size['bin'] = pd.cut(
        naics_avg_fleet_size[fleet_size_column],
        bins=edges,
        labels=np.arange(len(edges) - 1),
        include_lowest=True
    )
    
    # Analyze the created bins
    analyze_naics_bins(naics_avg_fleet_size, naics_column, fleet_size_column)
    
    # Create the NAICS to bin map
    naics_bin_map = naics_avg_fleet_size.set_index(naics_column)['bin'].to_dict()
    
    # Create the fallback map for new NAICS codes
    fallback_map = defaultdict(lambda: -1)
    for naics_code, bin_id in naics_bin_map.items():
        if not pd.isna(bin_id):
            for i in range(len(str(naics_code)), 1, -1):
                partial_naics = str(naics_code)[:i]
                if partial_naics not in fallback_map or i > len(str(list(fallback_map.keys())[0])):
                    fallback_map[partial_naics] = bin_id
                    
    return naics_bin_map, fallback_map

def get_naics_bin(naics_code: int, naics_bin_map: dict, fallback_map: dict):
    if naics_code in naics_bin_map:
        return naics_bin_map[naics_code]
    str_naics = str(naics_code)
    for i in range(len(str_naics), 1, -1):
        partial_naics = str_naics[:i]
        if partial_naics in fallback_map:
            return fallback_map[partial_naics]
    return -1

if __name__ == '__main__':
    # --- Example Usage ---
    # Create a dummy DataFrame with NAICS codes and fleet sizes
    data = {
        'naics_code': [111110, 111120, 111130, 236115, 236116, 236117, 
                        441310, 441320, 511110, 511120, 511130, 
                        721110, 721120, 721191, 721199, 
                        811111, 811118, 811121, 811122, 811191, 
                        999999, 111110, 236116, 441310, 721110, 
                        999999, 111120, 236115, 441320, 721191, 
                        811111, 811191, 111110],
        'fleet_size': [10, 15, 12, 50, 60, 55, 
                        5, 8, 20, 25, 22,
                        100, 110, 95, 105,
                        2, 4, 3, 6, 7,
                        1000, 11, 62, 7, 98,
                        1000, 16, 51, 9, 92,
                        3, 8, 13]
    }
    df = pd.DataFrame(data)

    # Set the desired number of bins
    number_of_bins = 5

    print("Creating NAICS bins...")
    naics_bin_map, fallback_map = create_naics_bins(
        df=df,
        naics_column='naics_code',
        fleet_size_column='fleet_size',
        num_bins=number_of_bins
    )
    print("NAICS bins created successfully.")

    # Print the resulting maps for inspection
    print("\n--- NAICS Bin Map ---")
    print(naics_bin_map)

    print("\n--- Fallback Map ---")
    print(fallback_map)

    # Test the get_naics_bin function with known and new NAICS codes
    print("\n--- Testing `get_naics_bin` ---")

    # Known NAICS codes
    known_naics = 111110
    bin_known = get_naics_bin(known_naics, naics_bin_map, fallback_map)
    print(f"NAICS Code {known_naics} -> Bin {bin_known}")

    # New NAICS code with a partial match (e.g., 2361XX)
    new_naics_with_fallback = 236199
    bin_fallback = get_naics_bin(new_naics_with_fallback, naics_bin_map, fallback_map)
    print(f"New NAICS Code {new_naics_with_fallback} -> Bin {bin_fallback}")

    # New NAICS code with no match (e.g., 611110)
    new_naics_no_match = 611110
    bin_unknown = get_naics_bin(new_naics_no_match, naics_bin_map, fallback_map)
    print(f"New NAICS Code {new_naics_no_match} -> Bin {bin_unknown}")
