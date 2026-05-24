#!/usr/bin/env python3
"""
Step 1.5 — OpenStreetMap (OSM) Feature Enrichment.

This script enriches our real estate transactions with spatial accessibility metrics:
  • dist_metro: distance to the nearest metro/tram/railway station (meters)
  • dist_park: distance to the nearest park or public garden (meters)
  • dist_boulangerie: distance to the nearest bakery (meters)
  • dist_supermarche: distance to the nearest supermarket or grocery (meters)
  • dist_pharmacie: distance to the nearest pharmacy (meters)
  • dist_maternelle: distance to the nearest kindergarten/nursery (meters)
  • dist_college: distance to the nearest middle school/college (meters)
  • dist_lycee: distance to the nearest high school/lycée (meters)
  • nb_restos_50m: number of restaurants/fast foods within 50m
  • nb_bars_cafes_50m: number of bars/cafes/pubs within 50m
  • nb_food_shops_50m: number of food shops (butcher, baker, deli...) within 50m
  • nb_culture_sport_300m: number of sports/cultural facilities within 300m
  • date_vente_exacte: days elapsed since a baseline date (continuous time metric)

To avoid getting rate-limited by OpenStreetMap's Overpass API, we:
  1. Calculate the bounding box of the entire dataset.
  2. Perform a single bulk Overpass query for each POI category.
  3. Cache the downloaded POI data locally in `data/osm_cache_{stem}.json`
  4. Perform vectorized Haversine distance computations in NumPy.

Usage:
    python 1.5_enrich_osm.py --csv data/annotated/Nice-appartement_annoted.csv
    python 1.5_enrich_osm.py --csv data/city/nice_appartement.csv
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

try:
    from config import DVF_DATA_FOLDER
except ImportError:
    DVF_DATA_FOLDER = "data/raw"

OVERPASS_URL = "https://overpass-api.de/api/interpreter"

# Bounding box pad (approx. 1 km in degrees)
PAD = 0.01


# ---------------------------------------------------------------------------
# Haversine Distance Calculation
# ---------------------------------------------------------------------------

def haversine_distances(lat1: float, lon1: float, lats2: np.ndarray, lons2: np.ndarray) -> np.ndarray:
    """Vectorized haversine distance in meters from one point to an array of points."""
    R = 6371000.0  # Earth radius in meters
    phi1 = np.radians(lat1)
    phi2 = np.radians(lats2)
    delta_phi = np.radians(lats2 - lat1)
    delta_lambda = np.radians(lons2 - lon1)

    a = (np.sin(delta_phi / 2.0) ** 2 +
         np.cos(phi1) * np.cos(phi2) * np.sin(delta_lambda / 2.0) ** 2)
    c = 2.0 * np.arcsin(np.sqrt(a))
    return R * c


# ---------------------------------------------------------------------------
# Overpass Fetching
# ---------------------------------------------------------------------------

def fetch_poi_locations(bbox: tuple[float, float, float, float], query_body: str) -> list[tuple[float, float, str]]:
    """Query Overpass API and return list of (lat, lon, name)."""
    min_lat, min_lon, max_lat, max_lon = bbox
    full_query = f"""
    [out:json][timeout:180];
    (
      {query_body.format(min_lat=min_lat, min_lon=min_lon, max_lat=max_lat, max_lon=max_lon)}
    );
    out center;
    """
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Referer": "https://overpass-turbo.eu/"
    }
    try:
        r = requests.post(OVERPASS_URL, data={"data": full_query}, headers=headers, timeout=200)
        r.raise_for_status()
        data = r.json()
    except Exception as e:
        print(f"  [Warning] Overpass connection issue: {e}. Retrying in 10s...")
        time.sleep(10)
        r = requests.post(OVERPASS_URL, data={"data": full_query}, headers=headers, timeout=200)
        r.raise_for_status()
        data = r.json()

    pois = []
    for elem in data.get("elements", []):
        lat, lon = None, None
        if "lat" in elem and "lon" in elem:
            lat, lon = elem["lat"], elem["lon"]
        elif "center" in elem:
            lat, lon = elem["center"]["lat"], elem["center"]["lon"]

        if lat is not None and lon is not None:
            name = elem.get("tags", {}).get("name", "unnamed")
            pois.append((lat, lon, name))
    return pois


# ---------------------------------------------------------------------------
# POI Categories definition
# ---------------------------------------------------------------------------
POI_QUERIES = {
    "metro": """
        nwr["railway"="station"]({min_lat},{min_lon},{max_lat},{max_lon});
        nwr["railway"="halt"]({min_lat},{min_lon},{max_lat},{max_lon});
        nwr["station"="subway"]({min_lat},{min_lon},{max_lat},{max_lon});
    """,
    "park": """
        nwr["leisure"="park"]({min_lat},{min_lon},{max_lat},{max_lon});
        nwr["leisure"="garden"]({min_lat},{min_lon},{max_lat},{max_lon});
        nwr["landuse"="grass"]({min_lat},{min_lon},{max_lat},{max_lon});
        nwr["landuse"="recreation_ground"]({min_lat},{min_lon},{max_lat},{max_lon});
    """,
    "boulangerie": """
        nwr["shop"="bakery"]({min_lat},{min_lon},{max_lat},{max_lon});
    """,
    "supermarche": """
        nwr["shop"="supermarket"]({min_lat},{min_lon},{max_lat},{max_lon});
        nwr["shop"="convenience"]({min_lat},{min_lon},{max_lat},{max_lon});
    """,
    "pharmacie": """
        nwr["amenity"="pharmacy"]({min_lat},{min_lon},{max_lat},{max_lon});
    """,
    "maternelle": """
        nwr["amenity"="kindergarten"]({min_lat},{min_lon},{max_lat},{max_lon});
        nwr["amenity"="school"]["name"~"maternelle|nursery",i]({min_lat},{min_lon},{max_lat},{max_lon});
    """,
    "school": """
        nwr["amenity"="school"]({min_lat},{min_lon},{max_lat},{max_lon});
    """,
    "restaurant": """
        nwr["amenity"="restaurant"]({min_lat},{min_lon},{max_lat},{max_lon});
        nwr["amenity"="fast_food"]({min_lat},{min_lon},{max_lat},{max_lon});
    """,
    "bar": """
        nwr["amenity"="bar"]({min_lat},{min_lon},{max_lat},{max_lon});
        nwr["amenity"="cafe"]({min_lat},{min_lon},{max_lat},{max_lon});
        nwr["amenity"="pub"]({min_lat},{min_lon},{max_lat},{max_lon});
    """,
    "food_shop": """
        nwr["shop"="bakery"]({min_lat},{min_lon},{max_lat},{max_lon});
        nwr["shop"="supermarket"]({min_lat},{min_lon},{max_lat},{max_lon});
        nwr["shop"="convenience"]({min_lat},{min_lon},{max_lat},{max_lon});
        nwr["shop"="butcher"]({min_lat},{min_lon},{max_lat},{max_lon});
        nwr["shop"="greengrocer"]({min_lat},{min_lon},{max_lat},{max_lon});
        nwr["shop"="deli"]({min_lat},{min_lon},{max_lat},{max_lon});
    """,
    "culture_sport": """
        nwr["amenity"="cinema"]({min_lat},{min_lon},{max_lat},{max_lon});
        nwr["amenity"="theatre"]({min_lat},{min_lon},{max_lat},{max_lon});
        nwr["amenity"="museum"]({min_lat},{min_lon},{max_lat},{max_lon});
        nwr["amenity"="arts_centre"]({min_lat},{min_lon},{max_lat},{max_lon});
        nwr["leisure"="sports_centre"]({min_lat},{min_lon},{max_lat},{max_lon});
        nwr["leisure"="stadium"]({min_lat},{min_lon},{max_lat},{max_lon});
        nwr["leisure"="pitch"]({min_lat},{min_lon},{max_lat},{max_lon});
        nwr["leisure"="swimming_pool"]({min_lat},{min_lon},{max_lat},{max_lon});
    """
}


# ---------------------------------------------------------------------------
# Main enrichment
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Step 1.5 — Enrich DVF dataset with OSM details.")
    parser.add_argument("--csv", required=True, help="Path to CSV file to enrich.")
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        print(f"[Error] File not found: {csv_path}")
        return

    df = pd.read_csv(csv_path)

    # Required coordinates check
    if "latitude" not in df.columns or "longitude" not in df.columns:
        print("[Error] CSV file does not contain latitude/longitude coordinates.")
        return

    # Calculate bounding box
    min_lat = df["latitude"].min() - PAD
    max_lat = df["latitude"].max() + PAD
    min_lon = df["longitude"].min() - PAD
    max_lon = df["longitude"].max() + PAD
    bbox = (min_lat, min_lon, max_lat, max_lon)

    print(f"\n{'='*65}")
    print(f" STEP 1.5 — OpenStreetMap Enrichment  |  {csv_path.name}")
    print(f"{'='*65}")
    print(f"  Rows to process  : {len(df):,}")
    print(f"  Bounding Box     : Lat [{min_lat:.4f}, {max_lat:.4f}] | Lon [{min_lon:.4f}, {max_lon:.4f}]")

    # OSM caching setup
    cache_dir = Path("data/osm_cache")
    cache_dir.mkdir(exist_ok=True, parents=True)
    cache_file = cache_dir / f"pois_{csv_path.stem}.json"

    pois_data = {}
    if cache_file.exists():
        print(f"  [Cache] Loading POIs from local cache: {cache_file}")
        with open(cache_file, "r", encoding="utf-8") as f:
            pois_data = json.load(f)
    else:
        print("  [OSM] Fetching spatial assets from OpenStreetMap (Overpass API) ...")
        for key, query_body in POI_QUERIES.items():
            print(f"     fetching '{key}'...")
            pois_data[key] = fetch_poi_locations(bbox, query_body)
            # Sleep briefly to respect API limits
            time.sleep(1.0)
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(pois_data, f, ensure_ascii=False, indent=2)
        print(f"  [Cache] Cached spatial assets to: {cache_file}")

    # Process lists into numpy arrays
    poi_coords = {}
    for key, p_list in pois_data.items():
        if p_list:
            poi_coords[key] = {
                "lats": np.array([p[0] for p in p_list], dtype=float),
                "lons": np.array([p[1] for p in p_list], dtype=float),
                "names": [p[2] for p in p_list]
            }
        else:
            poi_coords[key] = {
                "lats": np.array([], dtype=float),
                "lons": np.array([], dtype=float),
                "names": []
            }

    # Vectorized continuous transaction date calculation (days from minimum date)
    if "date_mutation" in df.columns:
        dates = pd.to_datetime(df["date_mutation"], errors="coerce")
        min_date = dates.min()
        if pd.notna(min_date):
            df["date_vente_exacte"] = (dates - min_date).dt.days.fillna(0).astype(float)
            print(f"  [Date] Calculated 'date_vente_exacte' (days since baseline: {min_date.strftime('%Y-%m-%d')})")
        else:
            df["date_vente_exacte"] = 0.0
    else:
        df["date_vente_exacte"] = 0.0

    print("  [Metrics] Enriching rows (vectorized spatial calculation) ...")
    lats = df["latitude"].values
    lons = df["longitude"].values

    # Pre-allocate dictionary arrays for new columns
    metrics = {
        "dist_metro": np.zeros(len(df)),
        "dist_park": np.zeros(len(df)),
        "dist_boulangerie": np.zeros(len(df)),
        "dist_supermarche": np.zeros(len(df)),
        "dist_pharmacie": np.zeros(len(df)),
        "dist_maternelle": np.zeros(len(df)),
        "dist_college": np.zeros(len(df)),
        "dist_lycee": np.zeros(len(df)),
        "nb_restos_50m": np.zeros(len(df), dtype=int),
        "nb_bars_cafes_50m": np.zeros(len(df), dtype=int),
        "nb_food_shops_50m": np.zeros(len(df), dtype=int),
        "nb_culture_sport_300m": np.zeros(len(df), dtype=int)
    }

    # Distance helper
    def get_min_dist(key: str, lat: float, lon: float) -> float:
        c = poi_coords.get(key)
        if c is None or len(c["lats"]) == 0:
            return 99999.0
        d = haversine_distances(lat, lon, c["lats"], c["lons"])
        return float(d.min())

    # Count helper
    def get_count_within(key: str, lat: float, lon: float, radius: float) -> int:
        c = poi_coords.get(key)
        if c is None or len(c["lats"]) == 0:
            return 0
        d = haversine_distances(lat, lon, c["lats"], c["lons"])
        return int((d <= radius).sum())

    # Sort schools into collège and lycée by name keywords where available
    schools = poi_coords.get("school", {"lats": np.array([]), "lons": np.array([]), "names": []})
    col_lats, col_lons = [], []
    lyc_lats, lyc_lons = [], []

    for lat, lon, name in zip(schools["lats"], schools["lons"], schools["names"]):
        n_lower = name.lower()
        if "lycée" in n_lower or "lycee" in n_lower:
            lyc_lats.append(lat)
            lyc_lons.append(lon)
        else:
            col_lats.append(lat)
            col_lons.append(lon)

    poi_coords["college"] = {
        "lats": np.array(col_lats if col_lats else schools["lats"]),
        "lons": np.array(col_lons if col_lons else schools["lons"])
    }
    poi_coords["lycee"] = {
        "lats": np.array(lyc_lats if lyc_lats else schools["lats"]),
        "lons": np.array(lyc_lons if lyc_lons else schools["lons"])
    }

    # Compute row-by-row using vectorized arrays (very fast in python for thousands of rows)
    for i in range(len(df)):
        lat, lon = lats[i], lons[i]
        metrics["dist_metro"][i] = get_min_dist("metro", lat, lon)
        metrics["dist_park"][i] = get_min_dist("park", lat, lon)
        metrics["dist_boulangerie"][i] = get_min_dist("boulangerie", lat, lon)
        metrics["dist_supermarche"][i] = get_min_dist("supermarche", lat, lon)
        metrics["dist_pharmacie"][i] = get_min_dist("pharmacie", lat, lon)
        metrics["dist_maternelle"][i] = get_min_dist("maternelle", lat, lon)
        metrics["dist_college"][i] = get_min_dist("college", lat, lon)
        metrics["dist_lycee"][i] = get_min_dist("lycee", lat, lon)

        metrics["nb_restos_50m"][i] = get_count_within("restaurant", lat, lon, 50.0)
        metrics["nb_bars_cafes_50m"][i] = get_count_within("bar", lat, lon, 50.0)
        metrics["nb_food_shops_50m"][i] = get_count_within("food_shop", lat, lon, 50.0)
        metrics["nb_culture_sport_300m"][i] = get_count_within("culture_sport", lat, lon, 300.0)

    # Insert into dataframe
    for col_name, arr in metrics.items():
        df[col_name] = arr

    # Save enriched dataset
    df.to_csv(csv_path, index=False)
    print(f"\n[Saved] Enriched CSV saved in-place -> {csv_path}")
    print(f"{'='*65}\n")


if __name__ == "__main__":
    main()
