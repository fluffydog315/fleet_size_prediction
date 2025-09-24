import pandas as pd
import numpy as np
from typing import Literal, Optional, Dict, Any

class NAICSBinner:
    """
    A class to handle various strategies for binning NAICS codes to reduce cardinality.

    This class supports unsupervised strategies ('sector', 'quantile', 'topk_tail') 
    and a supervised strategy ('supervised') that uses a target column to create bins.

    Attributes:
        strategy (str): The name of the binning strategy.
        n_bins (int): The number of bins to create (not used by 'sector' strategy).
        mapper (dict): The learned mapping from NAICS code to bin ID.
        params (dict): Additional parameters for specific strategies.
    """
    def __init__(
        self,
        strategy: Literal["sector", "quantile", "topk_tail", "supervised"] = "sector",
        n_bins: int = 20,
        **kwargs: Any,
    ):
        """
        Initializes the NAICSBinner.

        Args:
            strategy: The binning method to use.
                - 'sector': Unsupervised, domain-based binning into official industry sectors. Recommended.
                - 'quantile': Unsupervised binning based on frequency quantiles.
                - 'topk_tail': Unsupervised binning that isolates top K codes and bins the rest.
                - 'supervised': Supervised binning based on the target mean. Prone to leakage.
            n_bins: The desired number of bins (ignored for 'sector' strategy).
            **kwargs: Strategy-specific parameters:
                - for 'topk_tail': 'k' (int) -> number of top codes to isolate.
                - for 'supervised': 'min_count' (int) -> min obs to use 6-digit NAICS.
        """
        if strategy not in ["sector", "quantile", "topk_tail", "supervised"]:
            raise ValueError(f"Strategy '{strategy}' is not supported.")
        
        self.strategy = strategy
        self.n_bins = n_bins
        self.mapper: Optional[Dict[Any, int]] = None
        self.params = kwargs

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None, naics_col: str = "naics1") -> "NAICSBinner":
        """
        Learns the binning mapping from the data. For the 'sector' strategy, 
        this step is a formality as the mapping is predefined.

        Args:
            X: DataFrame containing the NAICS column.
            y: Target series, required for 'supervised' strategy.
            naics_col: The name of the column containing NAICS codes.

        Returns:
            The fitted instance of the binner.
        """
        missing_count = X[naics_col].isna().sum()
        total_count = len(X)
        if total_count > 0:
            missing_pct = (missing_count / total_count) * 100
            print(f"NAICSBinner Info: Found {missing_count} missing '{naics_col}' values out of {total_count} records ({missing_pct:.2f}%).")

        print(f"Fitting NAICSBinner with strategy: '{self.strategy}'...")
        if self.strategy == "sector":
            # For 'sector', no data-dependent fitting is needed.
            # We set a dummy mapper to indicate the binner has been "fitted".
            self.mapper = {} 
        elif self.strategy == "quantile":
            self._fit_quantile(X[naics_col])
        elif self.strategy == "topk_tail":
            k = self.params.get("k", 5)
            self._fit_topk_tail(X[naics_col], k=k)
        elif self.strategy == "supervised":
            if y is None:
                raise ValueError("'y' target series is required for supervised binning.")
            min_count = self.params.get("min_count", 30)
            self._fit_supervised(X[naics_col], y, min_count=min_count)
        else:
            raise NotImplementedError(f"Fit method for '{self.strategy}' not implemented.")
            
        return self

    def transform(self, X: pd.DataFrame, naics_col: str = "naics1") -> pd.Series:
        """
        Applies the chosen binning strategy to the data.

        For the 'sector' strategy, it maps NAICS codes to official sector names.
        For other strategies, it applies the learned numerical mapping.

        Args:
            X: DataFrame containing the NAICS column.
            naics_col: The name of the column containing NAICS codes.

        Returns:
            A pandas Series with the binned NAICS codes (strings).
        """
        print(f"Transforming NAICS column '{naics_col}' with strategy '{self.strategy}'...")
        
        if self.mapper is None:
            raise RuntimeError("The binner has not been fitted yet. Call .fit() first.")
        
        # The 'sector' strategy uses its own logic and does not use the mapper dict.
        if self.strategy == 'sector':
            return self._transform_sector(X[naics_col])

        # All other strategies use the learned mapper.
        binned_series = X[naics_col].astype(str).map(self.mapper).fillna('-1')
        return binned_series

    def fit_transform(self, X: pd.DataFrame, y: Optional[pd.Series] = None, naics_col: str = "naics1") -> pd.Series:
        """Fits the binner and transforms the data in one step."""
        self.fit(X, y, naics_col)
        return self.transform(X, naics_col)
        
    def _transform_sector(self, naics_series: pd.Series) -> pd.Series:
        """Applies the domain-based mapping for the 'sector' strategy."""
        naics_codes = naics_series.astype(str)
        sector_map = {
            '11': 'Agriculture, Forestry, Fishing & Hunting', '21': 'Mining, Quarrying, & Oil & Gas Extraction',
            '22': 'Utilities', '23': 'Construction', '31': 'Manufacturing', '32': 'Manufacturing',
            '33': 'Manufacturing', '42': 'Wholesale Trade', '44': 'Retail Trade', '45': 'Retail Trade',
            '48': 'Transportation & Warehousing', '49': 'Transportation & Warehousing', '51': 'Information',
            '52': 'Finance & Insurance', '53': 'Real Estate & Rental & Leasing',
            '54': 'Professional, Scientific, & Technical Services', '55': 'Management of Companies & Enterprises',
            '56': 'Administrative & Support & Waste Management', '61': 'Educational Services',
            '62': 'Health Care & Social Assistance', '71': 'Arts, Entertainment, & Recreation',
            '72': 'Accommodation & Food Services', '81': 'Other Services', '92': 'Public Administration'
        }
        binned_series = naics_codes.str[:2].map(sector_map)
        binned_series.fillna('Other or Unclassified', inplace=True)
        return binned_series

    def _fit_quantile(self, series: pd.Series):
        series_clean = series.dropna().astype(str)
        counts = series_clean.value_counts().reset_index()
        counts.columns = ["naics", "cnt"]
        counts["cum"] = counts["cnt"].cumsum()
        total = counts["cnt"].sum()
        
        counts["bin"] = np.floor(self.n_bins * counts["cum"] / (total + 1e-9)).clip(0, self.n_bins - 1)
        self.mapper = counts.set_index("naics")["bin"].astype(str).to_dict()

    def _fit_topk_tail(self, series: pd.Series, k: int):
        series_clean = series.dropna().astype(str)
        counts = series_clean.value_counts()
        topk = counts.index[:k]
        
        topk_map = {code: str(i) for i, code in enumerate(topk)}
        
        tail_codes = counts.index[k:]
        tail_df = pd.DataFrame({"naics": tail_codes, "cnt": counts.iloc[k:]})
        tail_df["cum"] = tail_df["cnt"].cumsum()
        total_tail = tail_df["cnt"].sum()
        
        n_tail_bins = self.n_bins - k
        tail_df["bin"] = np.floor(n_tail_bins * tail_df["cum"] / (total_tail + 1e-9)).clip(0, n_tail_bins - 1) + k
        
        tail_map = tail_df.set_index("naics")["bin"].astype(str).to_dict()
        self.mapper = {**topk_map, **tail_map}

    def _fit_supervised(self, naics_series: pd.Series, target_series: pd.Series, min_count: int):
        df = pd.DataFrame({"naics": naics_series, "target": target_series})
        df.dropna(subset=["naics"], inplace=True)
        
        df["naics_str"] = df["naics"].astype(str)
        df["naics3"] = df["naics_str"].str[:3]
        
        counts6 = df["naics_str"].value_counts()
        use6 = df["naics_str"].map(counts6) >= min_count
        df["grp"] = np.where(use6, df["naics_str"], df["naics3"])

        agg = df.groupby("grp").agg(n=("grp", "size"), ybar=("target", "mean")).reset_index()
        agg = agg.sort_values(["ybar", "n"], ascending=[True, False])
        
        agg["cum_n"] = agg["n"].cumsum()
        total = agg["n"].sum()
        agg["bin_id"] = np.floor(self.n_bins * agg["cum_n"] / (total + 1e-9)).clip(0, self.n_bins - 1)
        
        grp_to_bin = agg.set_index("grp")["bin_id"].astype(str).to_dict()
        
        naics_str_to_grp = df.set_index('naics_str')['grp'].to_dict()
        
        self.mapper = {
            naics_str: grp_to_bin.get(grp, '-1') 
            for naics_str, grp in naics_str_to_grp.items()
        }

# --- Example Usage ---

# # Create a sample DataFrame
# data = {
#     'company_name': ['AeroForge Inc.', 'ShopMart', 'City Builders', 'DataSystems', 'Unknown Co.'],
#     'naics1': [336411, 445110, 236115, 541512, 999999] 
# }
# company_df = pd.DataFrame(data)

# # 1. Initialize the binner with the recommended 'sector' strategy
# binner = NAICSBinner(strategy='sector')

# # 2. Fit and transform the data
# # The output is a Series of strings (sector names) ready for one-hot encoding
# binned_series = binner.fit_transform(company_df, naics_col='naics1')

# print("\n--- Binned Series (Ready for One-Hot Encoding) ---")
# print(binned_series)

# # 3. (Next Step) One-Hot Encode the result for the model
# encoded_df = pd.get_dummies(binned_series, prefix='sector')
# print("\n--- Final One-Hot Encoded DataFrame ---")
# print(encoded_df)
