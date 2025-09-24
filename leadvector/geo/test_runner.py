# ===== test_runner.py =====
import pandas as pd
import geopandas as gpd
import geo_features as gf # Import your module

print("--- Geo-Features Test Runner ---")

# --- 1. Define LOCAL PATHS for the organized geographic data ---
PATH_COUNTIES = "data/tl_2022_us_county/tl_2022_us_county.shp"
PATH_URBAN_AREAS = "data/tl_2020_us_uac20/tl_2020_us_uac20.shp"
PATH_FREIGHT_CORRIDORS = "data/National_Highway_Freight_Network_(NHFN)/National_Highway_Freight_Network_(NHFN).shp"


# --- 2. Create Sample Data ---
# A few points to test: a major city, a large metro, and a rural area.
sample_data = {
    'location_id': ['loc_vegas', 'loc_la', 'loc_rural_nv'],
    # --- Location corrected in the comment below ---
    'latitude': [36.1716, 34.0522, 39.1638],    # Las Vegas, NV; Los Angeles, CA; Yerington, NV
    'longitude': [-115.14, -118.2437, -119.1654]
}
df = pd.DataFrame(sample_data)
print("\n--- Created Sample DataFrame ---")
print(df)


# --- 3. Load External Geographic Layers from local files ---
print("\n--- Loading Geographic Layers from local files... ---")
counties_gdf = gf.load_us_counties(PATH_COUNTIES)
print(f"Loaded {len(counties_gdf)} U.S. counties.")

urban_areas_gdf = gf.load_us_urban_areas(PATH_URBAN_AREAS)
print(f"Loaded {len(urban_areas_gdf)} U.S. urban areas.")

freight_corridors_gdf = gpd.read_file(PATH_FREIGHT_CORRIDORS)
print(f"Loaded {len(freight_corridors_gdf)} freight corridor segments.")


# --- 4. Fetch Highways from OpenStreetMap (OSM) ---
print("\n--- Fetching highways from OpenStreetMap (this can be slow)... ---")
highways_gdf = gf.fetch_osm_highways_around_points(df, pad_km=100)
print(f"Fetched {len(highways_gdf)} highway segments from OSM.")


# --- 5. Run the Main Orchestrator ---
print("\n--- Augmenting DataFrame with all geo-features... ---")
augmented_df = gf.augment_geo_features(
    df,
    counties=counties_gdf,
    urban_areas=urban_areas_gdf,
    highways=highways_gdf,
    corridors=freight_corridors_gdf,
    highway_radius_km=25,
)


# --- 6. Display Results ---
print("\n\n--- FINAL AUGMENTED DATAFRAME ---")
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)
print(augmented_df)