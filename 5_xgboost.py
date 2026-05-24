#!/usr/bin/env python3
"""
Step 5 — XGBoost regression with SHAP interpretability.

Unlike classical linear regression (OLS), gradient boosted trees can capture
complex non-linear interactions (e.g., how the impact of size changes based on
location). We use XGBoost here to predict property prices and employ SHAP (SHapley
Additive exPlanations) values to explain exactly why the model makes its decisions.

With SHAP, we can see:
  • Which features are the most important overall (Bar plot).
  • How individual features shift the predicted price up or down (Beeswarm plot).
  • Non-linear relationships between specific aesthetics and price (Dependence plot).

Usage:
    python 5_xgboost.py --dataset nice
    python 5_xgboost.py --dataset paris
    python 5_xgboost.py --annotated-csv data/annotated/your_city.csv

    # Choose what to predict:
    python 5_xgboost.py --dataset nice --target prix_m2     (price per m²)
    python 5_xgboost.py --dataset nice --target prix_vendu  (total sale price)
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

try:
    from config import OUTPUTS_XGB
except ImportError:
    OUTPUTS_XGB = "outputs/xgb"

# ---------------------------------------------------------------------------
# Built-in dataset paths (Nice & Paris)
# ---------------------------------------------------------------------------
_ROOT = Path(__file__).resolve().parent.parent   # …/Advisory/
BUILTIN_DATASETS = {
    "nice" : _ROOT / "final-annoted" / "Nice-appartement_annoted.csv",
    "paris": _ROOT / "final-annoted" / "Paris-20e-Arrondissement-appartement_annoted.csv",
}

# ---------------------------------------------------------------------------
# Column Renaming & Standardisation (must match Step 4)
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

PRICE_COLS = {
    "prix_reel", "prix_vendu", "prix_m2", "prix_m2_reel",
    "prix_theorique", "prix_m2_ajuste_2023", "coefficient_ajustement_2023",
}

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
    # Raw names
    "taille", "nombre_de_piece", "Year", "commune", "Commune", "Code postal",
    "building", "building facade",
}

# Structural continuous columns always in the model
STRUCTURAL_COLS = ["nombre_pieces", "taille_m2", "latitude", "longitude"]

EXCLUDE_FEATURES: list[str] = []

# Base hyperparameters
XGB_BASE = dict(
    learning_rate         = 0.05,
    subsample             = 0.8,
    colsample_bytree      = 0.8,
    reg_alpha             = 0.1,    # L1 regularization
    reg_lambda            = 1.0,    # L2 regularization
    random_state          = 42,
    n_jobs                = -1,
    early_stopping_rounds = 20,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load(path: str | Path) -> pd.DataFrame:
    """Load a DVF CSV, clean column names, and compute fresh price-per-m²."""
    df = pd.read_csv(path)

    # Drop pre-computed price/m² columns to prevent leakage or confusion
    stale = [c for c in ["prix_m2", "prix_m2_reel", "prix_theorique",
                          "prix_m2_ajuste_2023", "coefficient_ajustement_2023"]
             if c in df.columns]
    if stale:
        df.drop(columns=stale, inplace=True)

    df.rename(columns={k: v for k, v in COL_RENAME.items() if k in df.columns},
              inplace=True)
    df = df.loc[:, ~df.columns.duplicated()]

    # Recompute prix_m2 = prix_vendu / taille_m2
    if "prix_vendu" in df.columns and "taille_m2" in df.columns:
        df["prix_m2"] = (
            pd.to_numeric(df["prix_vendu"], errors="coerce") /
            pd.to_numeric(df["taille_m2"],  errors="coerce")
        )
    return df


def detect_aesthetic(df: pd.DataFrame) -> list[str]:
    """Pick up binary features with sufficient variance (1% to 99% prevalence)."""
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


def _medape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.where(np.abs(y_true) < 1e-9, np.nan, y_true)
    return float(np.nanmedian(np.abs((y_true - y_pred) / denom) * 100.0))


def _report(name: str, y_true, y_pred, unit: str) -> None:
    print(f"  {name:12s}  R²={r2_score(y_true, y_pred):.3f}  "
          f"MAE={mean_absolute_error(y_true, y_pred):,.0f} {unit}  "
          f"RMSE={np.sqrt(mean_squared_error(y_true, y_pred)):,.0f}  "
          f"MedAPE={_medape(np.array(y_true), np.array(y_pred)):.1f}%")


def _build_model(n_rows: int) -> XGBRegressor:
    """Adapt max_depth and n_estimators based on dataset size to mitigate overfitting."""
    if n_rows >= 20_000:
        params = dict(max_depth=6, n_estimators=500)
    else:
        params = dict(max_depth=4, n_estimators=300)
    print(f"  XGBoost settings: max_depth={params['max_depth']}, "
          f"n_estimators={params['n_estimators']} (early stopping limit: 20)")
    return XGBRegressor(**{**XGB_BASE, **params})


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Step 5 — XGBoost + SHAP.")
    grp = parser.add_mutually_exclusive_group(required=True)
    grp.add_argument("--annotated-csv")
    grp.add_argument("--dataset", choices=list(BUILTIN_DATASETS.keys()))
    parser.add_argument("--target", default="prix_m2", choices=["prix_m2", "prix_vendu"])
    args = parser.parse_args()

    os.makedirs(OUTPUTS_XGB, exist_ok=True)

    path = BUILTIN_DATASETS[args.dataset] if args.dataset else args.annotated_csv
    stem = args.dataset or Path(args.annotated_csv).stem
    tgt  = args.target

    # Load & clean
    df = load(path)

    # Dynamically discover which enriched OSM features are present
    enriched_present = [c for c in ENRICHED_COLS if c in df.columns]
    active_structural = STRUCTURAL_COLS + enriched_present

    required = [tgt] + active_structural
    df = df.dropna(subset=required)

    aesthetic = detect_aesthetic(df)
    tgt_series = df[tgt]
    cov = tgt_series.std() / tgt_series.mean()
    unit = "€/m²" if tgt == "prix_m2" else "€"

    print(f"\n{'='*65}")
    print(f" STEP 5 — XGBoost   |  {stem}   |  predicting: {tgt}")
    print(f"{'='*65}")
    print(f"  Loaded {len(df):,} rows")
    if enriched_present:
        print(f"  [OSM] Found {len(enriched_present)} OSM/timing enrichment columns to use as predictors!")
    print(f"  Target mean       : {tgt_series.mean():,.0f} {unit}   std: {tgt_series.std():,.0f} {unit}")
    print(f"  Coefficient of Var: {cov:.2f} ({'high dispersion' if cov > 0.25 else 'low dispersion'})")

    # Numeric conversion
    for col in active_structural + aesthetic:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    # Year dummies
    if "annee" in df.columns and df["annee"].nunique() > 1:
        year_dummies = pd.get_dummies(df["annee"].astype(str), prefix="Year",
                                      drop_first=True, dtype=int)
        df           = pd.concat([df, year_dummies], axis=1)
        year_cols    = year_dummies.columns.tolist()
    else:
        year_cols = []

    feature_cols = active_structural + year_cols + aesthetic
    X            = df[feature_cols].fillna(0)
    y            = df[tgt]

    # Standardise active structural and OSM features
    scaler             = StandardScaler()
    X                  = X.copy()
    X[active_structural] = scaler.fit_transform(X[active_structural])

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=42)
    print(f"  Train: {len(X_tr):,}  |  Test: {len(X_te):,}  |  Total features: {len(feature_cols)}")
    print(f"  Structural + OSM (standardised): {active_structural}")

    # Train model
    model = _build_model(len(df))
    model.fit(X_tr, y_tr, eval_set=[(X_te, y_te)], verbose=False)
    best_iter = model.best_iteration if hasattr(model, "best_iteration") else "?"
    print(f"  Model converged at tree: {best_iter}")

    print("\nModel Performance:")
    _report("Train Set", y_tr, model.predict(X_tr), unit)
    _report("Test Set",  y_te, model.predict(X_te), unit)

    # Feature Importance breakdown
    imp_df = pd.DataFrame({
        "feature"   : X.columns,
        "importance": model.feature_importances_,
    })
    imp_df["type"] = imp_df["feature"].apply(
        lambda c: "structural" if c in STRUCTURAL_COLS
        else ("year" if c.startswith("Year_") else "aesthetic")
    )
    aes_pct = imp_df[imp_df.type == "aesthetic"]["importance"].sum() * 100
    print(f"\nAesthetic features account for {aes_pct:.1f}% of total feature importance")

    aes_imp = imp_df[imp_df.type == "aesthetic"].sort_values("importance", ascending=False)
    print("\nTop 10 aesthetic features by importance:")
    print(aes_imp.head(10).to_string(index=False))

    # SHAP explaining
    sample_size = min(1_000, len(X_te))
    X_shap      = X_te.sample(n=sample_size, random_state=42)

    print(f"\nComputing SHAP values on {sample_size} test samples...")
    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_shap)

    def _save_fig(fig_func, suffix: str, title: str) -> None:
        plt.figure(figsize=(12, 9))
        fig_func()
        plt.title(title, fontweight="bold")
        plt.tight_layout()
        p = os.path.join(OUTPUTS_XGB, f"{stem}_{suffix}.png")
        plt.savefig(p, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  [Plot] Saved -> {p}")

    _save_fig(
        lambda: shap.summary_plot(shap_values, X_shap, plot_type="dot", show=False, max_display=25),
        "shap_beeswarm", f"SHAP Summary (Beeswarm) - {stem} - {tgt}"
    )
    _save_fig(
        lambda: shap.summary_plot(shap_values, X_shap, plot_type="bar", show=False, max_display=25),
        "shap_bar", f"SHAP Feature Importance - {stem} - {tgt}"
    )

    # Top aesthetic dependency plots
    shap_imp = pd.DataFrame({
        "feature"  : X_shap.columns,
        "shap_mean": np.abs(shap_values).mean(axis=0),
    })
    top_aes = (
        shap_imp[shap_imp["feature"].isin(aesthetic)]
        .sort_values("shap_mean", ascending=False)
        .head(6)["feature"].tolist()
    )
    if top_aes:
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        for ax, feat in zip(axes.flatten(), top_aes):
            shap.dependence_plot(feat, shap_values, X_shap,
                                 interaction_index=None, show=False, ax=ax)
            ax.set_title(feat, fontsize=10, fontweight="bold")
        for ax in axes.flatten()[len(top_aes):]:
            ax.axis("off")
        plt.suptitle(f"SHAP Dependence for Top Aesthetics - {stem} - {tgt}",
                     fontweight="bold", y=1.01)
        plt.tight_layout()
        p = os.path.join(OUTPUTS_XGB, f"{stem}_shap_aesthetic_dep.png")
        plt.savefig(p, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  [Plot] Saved -> {p}")

    # Save outputs
    model.get_booster().save_model(os.path.join(OUTPUTS_XGB, f"{stem}_xgb_model.json"))
    imp_df.to_csv(os.path.join(OUTPUTS_XGB, f"{stem}_importance.csv"), index=False)

    print(f"\n  Pipeline complete! Model outputs, importance metrics, and SHAP plots saved in {OUTPUTS_XGB}/")


if __name__ == "__main__":
    main()
