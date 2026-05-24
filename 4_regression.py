#!/usr/bin/env python3
"""
Step 4 — OLS regression: does the look of a building affect its price?

That is the core question. We control for the obvious stuff — size, number of
rooms, location, and the year of the sale — then ask: once all that is
accounted for, do aesthetic details (stone façade, sculpted balcony, graffiti,
palm tree in front...) move the needle?

The answer is found in the coefficient table. A coefficient of +200 on
'decorated_cornice' means that — all else equal — properties in front of a
building with a decorated cornice sold for 200 €/m² more.

Usage:
    python 4_regression.py --dataset nice
    python 4_regression.py --dataset paris
    python 4_regression.py --annotated-csv data/annotated/your_city.csv

    # Choose what to predict:
    python 4_regression.py --dataset nice --target prix_m2     (price per m²)
    python 4_regression.py --dataset nice --target prix_vendu  (total sale price)

How variable selection works:
    We start with all features and iteratively drop the least significant one
    (highest p-value) until every remaining variable is significant at the
    chosen threshold (default p <= 0.20). This is backward stepwise elimination.

To exclude a feature from the model without removing it from the CSV,
add its name to the EXCLUDE_FEATURES list below.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.preprocessing import StandardScaler

try:
    from config import OUTPUTS_OLS
except ImportError:
    OUTPUTS_OLS = "outputs/ols"

# ---------------------------------------------------------------------------
# Paths to the pre-annotated Nice and Paris datasets
# ---------------------------------------------------------------------------
_ROOT = Path(__file__).resolve().parent.parent   # …/Advisory/
BUILTIN_DATASETS = {
    "nice" : _ROOT / "final-annoted" / "Nice-appartement_annoted.csv",
    "paris": _ROOT / "final-annoted" / "Paris-20e-Arrondissement-appartement_annoted.csv",
}

# ---------------------------------------------------------------------------
# Column renaming
#
# The raw CSVs from the old pipeline use French shorthand that is not obvious.
# We rename once on load so the rest of the code uses clear, consistent names.
#
#   prix_reel       → prix_vendu     (actual transaction price in €)
#   taille          → taille_m2      (floor area in m²)
#   nombre_de_piece → nombre_pieces  (number of main rooms)
#   Year            → annee
#
# We deliberately DROP all pre-computed price-per-m² columns
# (prix_m2, prix_m2_reel, prix_m2_ajuste_2023, prix_theorique) and recompute
# prix_m2 = prix_vendu / taille_m2 ourselves. This way there is one source of
# truth and no ambiguity about which column means what.
# ---------------------------------------------------------------------------
COL_RENAME = {
    "prix_reel"       : "prix_vendu",
    "taille"          : "taille_m2",
    "surface_bati"    : "taille_m2",
    "nombre_de_piece" : "nombre_pieces",
    "Year"            : "annee",
    "commune"         : "nom_commune",
    "Commune"         : "nom_commune",
    "Code postal"     : "code_postal",
}

# Columns that carry price information — never used as predictors
PRICE_COLS = {
    "prix_reel", "prix_vendu", "prix_m2", "prix_m2_reel",
    "prix_theorique", "prix_m2_ajuste_2023", "coefficient_ajustement_2023",
}

# All metadata columns that must never become predictors
# Enriched OSM and timing columns
ENRICHED_COLS = [
    "dist_metro", "dist_park", "dist_boulangerie", "dist_supermarche",
    "dist_pharmacie", "dist_maternelle", "dist_college", "dist_lycee",
    "nb_restos_50m", "nb_bars_cafes_50m", "nb_food_shops_50m",
    "nb_culture_sport_300m", "date_vente_exacte"
]

NON_FEATURE_COLS = PRICE_COLS | {
    "id", "image_name", "taille_m2", "nombre_pieces",
    "m2_commune", "aesthetic_score",
    "code_postal", "nom_commune", "annee", "date_mutation",
    "latitude", "longitude", "join_key", "rue",
    # Raw names (pre-rename) kept here as a safety net
    "taille", "nombre_de_piece", "Year", "commune", "Commune", "Code postal",
    # Near-constant columns that are 1 for every row (no discriminating power)
    "building", "building facade",
}

# Variables always in the model — location (lat/lon) + size + rooms
# These are standardised before fitting so their coefficients are in
# units of "€/m² per standard deviation", comparable across features.
STRUCTURAL_COLS = ["nombre_pieces", "taille_m2", "latitude", "longitude"]

# ----------------------------------------------------------
# Aesthetic features to exclude from this run.
# Comment/uncomment individual lines to turn features on/off.
# ----------------------------------------------------------
EXCLUDE_FEATURES: list[str] = [
    # "graffiti",
    # "crack patterns",
    # "peeling paint",
]

P_THRESHOLD = 0.20   # p-value cutoff for backward elimination


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load(path: str | Path) -> pd.DataFrame:
    """
    Load a DVF annotated CSV, clean up column names, and compute a fresh
    price-per-m² column from scratch.
    """
    df = pd.read_csv(path)

    # Drop every pre-computed price/m² variant — we recompute below
    stale = [c for c in ["prix_m2", "prix_m2_reel", "prix_theorique",
                          "prix_m2_ajuste_2023", "coefficient_ajustement_2023"]
             if c in df.columns]
    if stale:
        df.drop(columns=stale, inplace=True)

    df.rename(columns={k: v for k, v in COL_RENAME.items() if k in df.columns},
              inplace=True)
    df = df.loc[:, ~df.columns.duplicated()]

    # Recompute prix_m2 = prix_vendu / taille_m2 (always clean, always fresh)
    if "prix_vendu" in df.columns and "taille_m2" in df.columns:
        df["prix_m2"] = (
            pd.to_numeric(df["prix_vendu"], errors="coerce") /
            pd.to_numeric(df["taille_m2"],  errors="coerce")
        )

    return df


# ---------------------------------------------------------------------------
# Feature detection
# ---------------------------------------------------------------------------

def detect_aesthetic(df: pd.DataFrame) -> list[str]:
    """
    Pick up binary (0/1) columns that represent aesthetic features.
    Excludes metadata, price columns, enriched OSM columns, and near-constant features.
    """
    out = []
    for col in df.columns:
        if col in NON_FEATURE_COLS or col in EXCLUDE_FEATURES or col in ENRICHED_COLS:
            continue
        s = df[col]
        if not pd.api.types.is_numeric_dtype(s) or s.nunique() > 2:
            continue
        prevalence = s.mean()
        if 0.01 <= prevalence <= 0.99:
            out.append(col)
    return sorted(out)


# ---------------------------------------------------------------------------
# OLS helpers
# ---------------------------------------------------------------------------

def stepwise_ols(X: pd.DataFrame, y: pd.Series, p_threshold: float):
    """Backward elimination: drop the least significant feature at each step."""
    features = list(X.columns)
    model    = None
    while features:
        Xc    = sm.add_constant(X[features])
        model = sm.OLS(y, Xc).fit()
        pvals = model.pvalues.drop("const", errors="ignore")
        worst = pvals.max()
        if worst > p_threshold:
            drop = pvals.idxmax()
            features.remove(drop)
            print(f"   [Stepwise] dropped '{drop}' (p = {worst:.3f})")
        else:
            break
    return model, features


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="OLS regression — does façade aesthetics affect apartment prices?"
    )
    grp = parser.add_mutually_exclusive_group(required=True)
    grp.add_argument("--dataset", choices=list(BUILTIN_DATASETS.keys()),
                     help="'nice' or 'paris' — use the pre-annotated dataset")
    grp.add_argument("--annotated-csv",
                     help="Path to your own annotated CSV from step 3")
    parser.add_argument(
        "--target",
        default="prix_m2",
        choices=["prix_m2", "prix_vendu"],
        help=(
            "What to predict.\n"
            "  prix_m2    — price per m² (removes the size effect, cleaner for comparing buildings)\n"
            "  prix_vendu — total sale price in €"
        ),
    )
    parser.add_argument("--p-threshold", type=float, default=P_THRESHOLD,
                        help="p-value cutoff for backward elimination (default 0.20)")
    args = parser.parse_args()

    os.makedirs(OUTPUTS_OLS, exist_ok=True)

    path = BUILTIN_DATASETS[args.dataset] if args.dataset else args.annotated_csv
    stem = args.dataset or Path(args.annotated_csv).stem
    tgt  = args.target

    # --- Load ---
    df = load(path)
    print(f"\n{'='*65}")
    print(f" STEP 4 — OLS  |  {stem}  |  predicting: {tgt}")
    print(f"{'='*65}")
    print(f"  Loaded {len(df):,} transactions")

    # Dynamically discover which enriched OSM features are present
    enriched_present = [c for c in ENRICHED_COLS if c in df.columns]
    active_structural = STRUCTURAL_COLS + enriched_present

    required = [tgt] + active_structural
    missing  = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Missing columns: {missing}. Available: {list(df.columns)}")

    for col in required:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df.dropna(subset=required, inplace=True)
    print(f"  After dropping NaN: {len(df):,} usable rows")
    if enriched_present:
        print(f"  [OSM] Found {len(enriched_present)} OSM/timing enrichment columns to use as predictors!")

    # --- Aesthetic features ---
    aesthetic = detect_aesthetic(df)
    if EXCLUDE_FEATURES:
        print(f"  Excluded by user: {EXCLUDE_FEATURES}")
    print(f"  Aesthetic features: {len(aesthetic)}\n")

    for col in aesthetic:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

    # --- Year dummies ---
    if "annee" in df.columns and df["annee"].nunique() > 1:
        year_dummies = pd.get_dummies(df["annee"].astype(str), prefix="Year",
                                      drop_first=True, dtype=int)
        df           = pd.concat([df, year_dummies], axis=1)
        year_cols    = year_dummies.columns.tolist()
    else:
        year_cols = []

    # --- Build feature matrix ---
    feature_cols = active_structural + year_cols + aesthetic
    X_raw        = df[feature_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
    y            = df[tgt]

    # Standardise structural and OSM features only to ensure OLS coefficients are interpretable
    scaler             = StandardScaler()
    X                  = X_raw.copy()
    X[active_structural] = scaler.fit_transform(X_raw[active_structural])

    unit = "€/m²" if tgt == "prix_m2" else "€"
    print(f"  Model: {len(X):,} rows  ×  {len(feature_cols)} features")
    print(f"  Target mean: {y.mean():,.0f} {unit}   std: {y.std():,.0f} {unit}")
    print(f"  Structural + OSM (standardised): {active_structural}")
    print(f"  Year dummies: {len(year_cols)}   Aesthetic binary: {len(aesthetic)}\n")

    # --- Backward stepwise OLS ---
    print(f"Backward elimination  (p ≤ {args.p_threshold}) …")
    model, kept = stepwise_ols(X, y, args.p_threshold)
    base        = y.mean()

    # --- Results table ---
    label = "coef_eur_m2" if tgt == "prix_m2" else "coef_eur"
    res   = pd.DataFrame({
        label    : model.params,
        "p_value": model.pvalues,
    }).drop("const", errors="ignore")
    res["impact_pct"] = (res[label] / base) * 100
    res["n_obs"]      = [
        int(df[c].sum()) if c in aesthetic else None
        for c in res.index
    ]
    res = res.sort_values("impact_pct")

    print(f"\n{'='*75}")
    print(f" OLS RESULTS  |  R² adj = {model.rsquared_adj:.3f}  |  N = {len(y):,}")
    print(f" Predicting: {tgt}   Mean = {base:,.0f} {unit}")
    print(f"{'='*75}")
    print(res[[label, "impact_pct", "n_obs", "p_value"]].to_string(
        formatters={
            label        : "{:+,.0f}".format,
            "impact_pct" : "{:+.2f}%".format,
            "n_obs"      : lambda x: f"{x:,.0f}" if pd.notna(x) else "—",
            "p_value"    : "{:.3f}".format,
        }
    ))

    # --- Aesthetic score ---
    visual_kept = [f for f in kept if f in aesthetic]
    if visual_kept:
        df["aesthetic_score"] = (
            df[visual_kept].multiply(model.params[visual_kept], axis=1)
            .sum(axis=1).round(0).astype(int)
        )
        print(f"\n  Aesthetic score range: "
              f"{df['aesthetic_score'].min():+,.0f} -> {df['aesthetic_score'].max():+,.0f} {unit}")
    else:
        df["aesthetic_score"] = 0
        print("\n  No aesthetic feature survived variable selection.")

    # --- Save ---
    scores_path = os.path.join(OUTPUTS_OLS, f"{stem}_ols_scores.csv")
    table_path  = os.path.join(OUTPUTS_OLS, f"{stem}_ols_results.csv")
    df[["image_name", "aesthetic_score"]].to_csv(scores_path, index=False)
    res.to_csv(table_path)

    print(f"\n  Scores saved -> {scores_path}")
    print(f"  Table saved  -> {table_path}")
    print(f"\n  Next: python 5_xgboost.py --dataset {stem} --target {tgt}")


if __name__ == "__main__":
    main()
