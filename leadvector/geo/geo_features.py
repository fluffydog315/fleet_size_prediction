# ===== geo_features.py (Final Version with All Fixes) =====
from __future__ import annotations
import os
from typing import Optional, Tuple
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
import osmnx as ox

# --------------------------
# Helpers
# --------------------------
def _to_points_gdf(
    df: pd.DataFrame,
    lon_col: str = "longitude",
    lat_col: str = "latitude",
    epsg_in: int = 4326,
) -> gpd.GeoDataFrame:
    """Convert DataFrame with lon/lat to a GeoDataFrame."""
    if lon_col not in df.columns or lat_col not in df.columns:
        raise ValueError(f"Missing {lon_col}/{lat_col} in df")
    gdf = gpd.GeoDataFrame(
        df.copy(),
        geometry=gpd.points_from_xy(df[lon_col], df[lat_col]),
        crs=f"EPSG:{epsg_in}",
    )
    return gdf

def _project_for_distance(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Project to a metric CRS for distance calcs."""
    return gdf.to_crs(3857)

def _ensure_projected_pair(a: gpd.GeoDataFrame, b: gpd.GeoDataFrame) -> Tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Project both to 3857 for consistent distance/buffer."""
    return _project_for_distance(a), _project_for_distance(b)

# --------------------------
# County feature
# --------------------------
def load_us_counties(counties_path_or_url: str) -> gpd.GeoDataFrame:
    """Load US counties polygons."""
    gdf = gpd.read_file(counties_path_or_url)
    rename_map = {}
    if "NAME" in gdf.columns: rename_map["NAME"] = "county_name"
    if "STATEFP" in gdf.columns: rename_map["STATEFP"] = "state_fips"
    if "COUNTYFP" in gdf.columns: rename_map["COUNTYFP"] = "county_fips"
    if "GEOID" in gdf.columns: rename_map["GEOID"] = "county_geoid"
    if rename_map: gdf = gdf.rename(columns=rename_map)
    return gdf

def add_county_from_latlon(
    df: pd.DataFrame,
    counties_gdf: gpd.GeoDataFrame,
    lon_col: str = "longitude",
    lat_col: str = "latitude",
) -> pd.DataFrame:
    """Spatially join points to counties."""
    pts = _to_points_gdf(df, lon_col, lat_col)
    counties = counties_gdf.to_crs(pts.crs)
    joined = gpd.sjoin(pts, counties[["geometry", "county_name", "state_fips", "county_fips", "county_geoid"]], how="left", predicate="within")
    
    if 'index_right' in joined.columns:
        joined = joined.drop(columns='index_right')
    
    for c in ["county_name", "state_fips", "county_fips", "county_geoid"]:
        if c not in joined.columns: joined[c] = pd.NA
    return pd.DataFrame(joined.drop(columns="geometry"))

# --------------------------
# Urban / Rural features
# --------------------------
def load_us_urban_areas(urban_path_or_url: str) -> gpd.GeoDataFrame:
    """Load Census Urban Areas polygons."""
    gdf = gpd.read_file(urban_path_or_url)
    rename_map = {}
    if "UATYP20" in gdf.columns: rename_map["UATYP20"] = "ua_type"
    if "NAME20" in gdf.columns: rename_map["NAME20"] = "ua_name"
    if rename_map: gdf = gdf.rename(columns=rename_map)
    return gdf

def add_urban_rural_tag(
    df: pd.DataFrame,
    urban_areas_gdf: gpd.GeoDataFrame,
    lon_col: str = "longitude",
    lat_col: str = "latitude",
) -> pd.DataFrame:
    """Tag each point as 'urban','cluster','rural'."""
    pts = _to_points_gdf(df, lon_col, lat_col)
    uas = urban_areas_gdf.to_crs(pts.crs)[["geometry", "ua_type"]]
    joined = gpd.sjoin(pts, uas, how="left", predicate="within")
    
    if 'index_right' in joined.columns:
        joined = joined.drop(columns='index_right')
        
    def _map_ua(t):
        if pd.isna(t): return "rural"
        return "urban" if str(t).upper() == "U" else "cluster"
    joined["urban_class"] = joined["ua_type"].map(_map_ua)
    return pd.DataFrame(joined.drop(columns=["geometry", "ua_type"]))

# --------------------------
# Highways / Freeways via OSM
# --------------------------
def fetch_osm_highways_around_points(
    df: pd.DataFrame,
    lon_col: str = "longitude",
    lat_col: str = "latitude",
    pad_km: float = 50.0,
    highway_tags: Optional[list] = None,
) -> gpd.GeoDataFrame:
    """Download OSM highway geometries around points."""
    if highway_tags is None:
        highway_tags = ["motorway", "trunk", "primary"]
    
    pts = _to_points_gdf(df, lon_col, lat_col)
    tags = {"highway": highway_tags}
    
    points_geom = pts.unary_union
    if points_geom.geom_type == 'Point':
        convex_hull = points_geom
    else:
        convex_hull = points_geom.convex_hull
    
    hull_proj = gpd.GeoSeries([convex_hull], crs=pts.crs).to_crs(epsg=3857)
    buffered_proj = hull_proj.buffer(pad_km * 1000)
    query_polygon = buffered_proj.to_crs(crs=pts.crs).iloc[0]
    
    hw = ox.features_from_polygon(query_polygon, tags)
    
    hw = hw.reset_index(drop=True)
    hw = hw.loc[hw.geometry.type.isin(["LineString", "MultiLineString"])].copy()
    
    hw["highway_class"] = hw.get("highway", None)
    if isinstance(hw["highway_class"].iloc[0], list) if len(hw) else False:
        hw["highway_class"] = hw["highway_class"].apply(lambda v: v[0] if isinstance(v, list) and v else None)
    return hw


def add_distance_and_counts_to_highways(
    df: pd.DataFrame,
    highways_gdf: gpd.GeoDataFrame,
    lon_col: str = "longitude",
    lat_col: str = "latitude",
    radius_km: float = 10.0,
) -> pd.DataFrame:
    """Adds distance to nearest highway and count of highways within a radius."""
    pts = _to_points_gdf(df, lon_col, lat_col)
    pts_m, hw_m = _ensure_projected_pair(pts, highways_gdf)
    
    nearest = gpd.sjoin_nearest(pts_m, hw_m[["geometry"]], distance_col="dist_m", how="left")
    
    if 'index_right' in nearest.columns:
        nearest = nearest.drop(columns='index_right')
    
    nearest["dist_to_highway_km"] = nearest["dist_m"].fillna(pd.NA) / 1000.0
    
    buf = pts_m.copy()
    buf["geometry"] = buf.buffer(radius_km * 1000.0)
    within = gpd.sjoin(hw_m[["geometry"]], buf[["geometry"]], how="inner", predicate="intersects")
    count_col = f"freeway_count_within_{int(radius_km)}km"

    # --- THIS IS THE CORRECTED LINE ---
    # OLD LINE: counts = within.groupby(level=1).size().rename(count_col)
    # NEW LINE: Group by the 'index_right' column which holds the original point indices.
    counts = within.groupby("index_right").size().rename(count_col)
    # --- END OF CORRECTION ---
    
    # The 'counts' Series is indexed by the original indices of 'pts_m'.
    # We can join it directly.
    out = pd.DataFrame(nearest.drop(columns=["geometry", "dist_m"]))
    out = out.join(counts) # Join directly on the index
    out[count_col] = out[count_col].fillna(0).astype(int)
    return out

# --------------------------
# Freight corridors
# --------------------------
def add_distance_to_freight_corridor(
    df: pd.DataFrame,
    corridors_gdf: gpd.GeoDataFrame,
    lon_col: str = "longitude",
    lat_col: str = "latitude",
    out_col: str = "dist_to_freight_corridor_km",
) -> pd.DataFrame:
    """Compute nearest distance to any provided corridor."""
    pts = _to_points_gdf(df, lon_col, lat_col)
    pts_m, crds_m = _ensure_projected_pair(pts, corridors_gdf)
    nearest = gpd.sjoin_nearest(pts_m, crds_m[["geometry"]], distance_col="dist_m", how="left")

    if 'index_right' in nearest.columns:
        nearest = nearest.drop(columns='index_right')
        
    nearest[out_col] = nearest["dist_m"].fillna(pd.NA) / 1000.0
    return pd.DataFrame(nearest.drop(columns=["geometry", "dist_m"]))

# --------------------------
# Orchestrator
# --------------------------
def augment_geo_features(
    df: pd.DataFrame,
    *,
    counties: Optional[gpd.GeoDataFrame] = None,
    urban_areas: Optional[gpd.GeoDataFrame] = None,
    highways: Optional[gpd.GeoDataFrame] = None,
    corridors: Optional[gpd.GeoDataFrame] = None,
    lon_col: str = "longitude",
    lat_col: str = "latitude",
    highway_radius_km: float = 10.0,
) -> pd.DataFrame:
    """Attach all requested geo features present in provided layers."""
    out = df.copy()

    if counties is not None:
        out = add_county_from_latlon(out, counties, lon_col, lat_col)

    if urban_areas is not None:
        out = add_urban_rural_tag(out, urban_areas, lon_col, lat_col)

    if highways is not None:
        hw_feats = add_distance_and_counts_to_highways(out, highways, lon_col, lat_col, highway_radius_km)
        new_cols = [c for c in hw_feats.columns if c not in out.columns]
        out = out.join(hw_feats[new_cols])

    if corridors is not None:
        crd_feats = add_distance_to_freight_corridor(out, corridors, lon_col, lat_col)
        new_cols = [c for c in crd_feats.columns if c not in out.columns]
        out = out.join(crd_feats[new_cols])

    return out