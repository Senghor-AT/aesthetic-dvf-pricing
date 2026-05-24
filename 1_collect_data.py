#!/usr/bin/env python3
"""
Step 1 — Collect & filter DVF data for a given city.

Usage (terminal):
    python 1_collect_data.py --city "Paris 20e Arrondissement" --type appartement
    python 1_collect_data.py --city "Nice" --type appartement

The script reads raw DVF CSV/TXT files from data/raw/, filters for the
requested city and property type, and saves a clean CSV to data/city/.

Final columns in the output CSV:
    id, image_name, nombre_pieces, taille_m2, latitude, longitude,
    prix_vendu, prix_m2, code_postal, nom_commune, annee, date_mutation
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import string
import random
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuration — loaded from config.py (copy config_template.py → config.py)
# ---------------------------------------------------------------------------
try:
    from config import DVF_DATA_FOLDER, CITY_DATA_FOLDER
except ImportError:
    DVF_DATA_FOLDER  = "data/raw"
    CITY_DATA_FOLDER = "data/city"

# ---------------------------------------------------------------------------
# DVF column mapping (handles both French raw headers and already-renamed ones)
# ---------------------------------------------------------------------------
COLUMN_MAP = {
    # Raw DVF headers
    "Valeur fonciere"          : "valeur_fonciere",
    "Surface reelle bati"      : "surface_bati",
    "Nombre pieces principales": "nombre_pieces",
    "Code postal"              : "code_postal",
    "No voie"                  : "num_voie",
    "Type de voie"             : "type_voie",
    "Voie"                     : "nom_voie",
    "Commune"                  : "nom_commune",
    "Date mutation"            : "date_mutation",
    "Type local"               : "type_local",
    "Longitude"                : "longitude",
    "Latitude"                 : "latitude",
    # Already-renamed variants (some DVF exports use these)
    "valeur_fonciere"          : "valeur_fonciere",
    "surface_reelle_bati"      : "surface_bati",
    "nombre_pieces_principales": "nombre_pieces",
    "code_postal"              : "code_postal",
    "type_local"               : "type_local",
    "longitude"                : "longitude",
    "latitude"                 : "latitude",
}

TYPE_ALIASES: dict[str, list[str]] = {
    "appartement": ["appartement"],
    "maison"     : ["maison"],
    "terrain"    : ["terrain"],
    "local"      : ["local industriel. commercial ou assimilé"],
}

# Filtering bounds
PRICE_MIN    = 25_000
PRICE_MAX    = 50_000_000
SURFACE_MIN  = 5
SURFACE_MAX  = 800
PIECES_MIN   = 1
PIECES_MAX   = 20
PRIX_M2_MAX  = 30_000
MAD_MULT     = 3


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _rand_id(n: int = 8) -> str:
    return "".join(random.choices(string.ascii_letters + string.digits, k=n))


def _normalize(value: object) -> str:
    """Lowercase + strip accents + keep alphanum/spaces/hyphens."""
    text = unicodedata.normalize("NFKD", str(value))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s\-_]", "", text)
    return text.strip()


def _make_image_name(row: pd.Series) -> str:
    """Stable address key — also used as the Street View image filename."""
    parts = [
        str(row.get("code_postal", "")),
        str(row.get("num_voie", "")).replace(".0", "").strip(),
        _normalize(row.get("type_voie", "")),
        _normalize(row.get("nom_voie", "")),
        _normalize(row.get("nom_commune", "")),
    ]
    name = "_".join(p for p in parts if p and p != "nan")
    name = re.sub(r"_+", "_", name).strip("_")
    return name


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_dvf_files(folder: str) -> pd.DataFrame:
    """Load all CSV/TXT files from `folder`."""
    files = glob.glob(os.path.join(folder, "*.csv")) + \
            glob.glob(os.path.join(folder, "*.txt"))

    if not files:
        raise FileNotFoundError(
            f"\n[Error] No DVF files found in '{folder}'.\n"
            "   Download from: https://www.data.gouv.fr/fr/datasets/demandes-de-valeurs-foncieres/\n"
            "   and place them in data/raw/"
        )

    frames = []
    for fp in sorted(files):
        sep = "," if fp.endswith(".csv") else "|"
        try:
            df = pd.read_csv(fp, sep=sep, low_memory=False, dtype=str)
            df.rename(columns={k: v for k, v in COLUMN_MAP.items() if k in df.columns}, inplace=True)
            frames.append(df)
            print(f"  [OK] {os.path.basename(fp)}: {len(df):,} rows")
        except Exception as exc:
            print(f"  [Warning] {fp}: {exc}")

    if not frames:
        raise ValueError("Could not load any DVF file.")
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# Cleaning & filtering
# ---------------------------------------------------------------------------

def clean_and_filter(df: pd.DataFrame, city: str, property_type: str) -> pd.DataFrame:
    """Clean, filter, and build the final standardised columns."""

    # Ensure essential columns exist
    required = ["valeur_fonciere", "surface_bati", "nombre_pieces",
                 "latitude", "longitude", "nom_commune"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(
            f"Missing columns {missing}.\n"
            "Check that your DVF file uses standard French headers."
        )

    # Numeric conversion
    for col in ["valeur_fonciere", "surface_bati", "nombre_pieces", "latitude", "longitude"]:
        df[col] = df[col].astype(str).str.replace(",", ".").pipe(pd.to_numeric, errors="coerce")

    df.dropna(subset=["valeur_fonciere", "surface_bati", "nombre_pieces",
                      "latitude", "longitude", "nom_commune"], inplace=True)

    # City filter (fuzzy normalized)
    city_norm        = _normalize(city)
    df["_comm_norm"] = df["nom_commune"].apply(_normalize)
    df               = df[df["_comm_norm"].str.contains(city_norm, na=False)].copy()
    if df.empty:
        raise ValueError(
            f"No rows for city='{city}'. "
            "Try a partial name, e.g. 'Paris' matches all arrondissements."
        )
    print(f"  City '{city}': {len(df):,} rows")

    # Property-type filter
    if property_type.lower() != "any":
        aliases          = TYPE_ALIASES.get(property_type.lower(), [property_type.lower()])
        df["_type_norm"] = df.get("type_local", pd.Series(["appartement"] * len(df), index=df.index)).apply(_normalize)
        df               = df[df["_type_norm"].isin(aliases)].copy()
        if df.empty:
            raise ValueError(f"No rows for type='{property_type}' in '{city}'.")
        print(f"  Type '{property_type}': {len(df):,} rows")

    # Integer floors
    df["valeur_fonciere"] = np.floor(df["valeur_fonciere"]).astype(int)
    df["surface_bati"]    = np.floor(df["surface_bati"]).astype(int)
    df["nombre_pieces"]   = np.floor(df["nombre_pieces"]).astype(int)

    # Code postal formatting
    if "code_postal" in df.columns:
        df["code_postal"] = (
            pd.to_numeric(df["code_postal"].astype(str).str.replace(",", "."), errors="coerce")
            .dropna().astype(int).apply(lambda x: f"{x:05d}")
        )
        df.dropna(subset=["code_postal"], inplace=True)
    else:
        df["code_postal"] = "00000"

    # Range filters
    df = df[df["valeur_fonciere"].between(PRICE_MIN, PRICE_MAX)]
    df = df[df["surface_bati"].between(SURFACE_MIN, SURFACE_MAX)]
    df = df[df["nombre_pieces"].between(PIECES_MIN, PIECES_MAX)]
    print(f"  [Range] After range filters: {len(df):,} rows")

    # Street number filter (if column exists)
    if "num_voie" in df.columns:
        df = df[pd.to_numeric(df["num_voie"], errors="coerce").between(1, 999)]

    # Prix/m² + MAD outlier removal
    df["prix_m2"] = df["valeur_fonciere"] / df["surface_bati"]
    df = df[df["prix_m2"] <= PRIX_M2_MAX]
    med = df.groupby("code_postal")["prix_m2"].transform("median")
    mad = (df["prix_m2"] - med).abs().groupby(df["code_postal"]).transform("median")
    df  = df[(df["prix_m2"] >= med - MAD_MULT * mad) & (df["prix_m2"] <= med + MAD_MULT * mad)]
    print(f"  [MAD] After MAD outlier removal: {len(df):,} rows")

    # Date & year
    df["date_mutation"] = pd.to_datetime(df.get("date_mutation"), errors="coerce")
    df["annee"]         = df["date_mutation"].dt.year.fillna(0).astype(int)

    # Image name (stable address key)
    for col in ["num_voie", "type_voie", "nom_voie", "nom_commune"]:
        df[col] = df.get(col, pd.Series([""] * len(df), index=df.index)).fillna("").astype(str)
    df["image_name"] = df.apply(_make_image_name, axis=1) + ".jpg"
    df = df[~df["image_name"].str.contains("lotissement|_lot_", case=False, na=False)]

    # Unique random id
    df["id"] = [_rand_id() for _ in range(len(df))]

    # Final column selection & rename
    final = {
        "id"              : "id",
        "image_name"      : "image_name",
        "nombre_pieces"   : "nombre_pieces",
        "surface_bati"    : "taille_m2",
        "latitude"        : "latitude",
        "longitude"       : "longitude",
        "valeur_fonciere" : "prix_vendu",
        "prix_m2"         : "prix_m2",
        "code_postal"     : "code_postal",
        "nom_commune"     : "nom_commune",
        "annee"           : "annee",
        "date_mutation"   : "date_mutation",
    }
    cols_present = {k: v for k, v in final.items() if k in df.columns}
    df = df[list(cols_present.keys())].rename(columns=cols_present)
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Step 1 — Collect & filter DVF data for a given city."
    )
    parser.add_argument("--city", required=True,
                        help='e.g. "Nice", "Paris 20e Arrondissement", "Toulouse"')
    parser.add_argument("--type", dest="property_type", default="appartement",
                        choices=list(TYPE_ALIASES.keys()) + ["any"],
                        help="Property type (default: appartement)")
    args = parser.parse_args()

    os.makedirs(DVF_DATA_FOLDER,  exist_ok=True)
    os.makedirs(CITY_DATA_FOLDER, exist_ok=True)

    print(f"\n{'='*60}")
    print(f" STEP 1 — Data collection")
    print(f"  City : {args.city}")
    print(f"  Type : {args.property_type}")
    print(f"{'='*60}\n")

    print("Loading DVF files...")
    df_raw = load_dvf_files(DVF_DATA_FOLDER)
    print(f"  Total rows: {len(df_raw):,}\n")

    print("Filtering...")
    df_city = clean_and_filter(df_raw, args.city, args.property_type)

    slug     = re.sub(r"\s+", "_", args.city.lower().replace("é", "e").replace("è", "e"))
    out_name = f"{slug}_{args.property_type}.csv"
    out_path = os.path.join(CITY_DATA_FOLDER, out_name)
    df_city.to_csv(out_path, index=False)

    print(f"\nSaved {len(df_city):,} rows -> {out_path}")
    print(df_city.head(3).to_string())
    print(f"\n{'='*60}")
    print(f" Next: python 2_streetview.py --city-csv {out_path}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
