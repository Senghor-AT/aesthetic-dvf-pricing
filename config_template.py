# =============================================================================
# config_template.py  ->  Copy this to config.py and fill in your keys.
# config.py is in .gitignore so your secrets never leave your machine.
# =============================================================================

# ── API Keys ──────────────────────────────────────────────────────────────────
GOOGLE_STREETVIEW_KEY = "YOUR_GOOGLE_STREETVIEW_KEY_HERE"
OPENAI_KEY            = "YOUR_OPENAI_KEY_HERE"

# ── Street View parameters ────────────────────────────────────────────────────
# pitch=20  -> vertical tilt upward (shows facade, not street)
# fov=90    -> field of view in degrees
# heading   -> NOT set here: Google auto-rotates to face the building
STREETVIEW_SIZE  = "600x600"
STREETVIEW_PITCH = 20          # 20° upward tilt to capture the facade
STREETVIEW_FOV   = 90

# ── Safety limits (set to None to disable) ───────────────────────────────────
# Can be an integer count (e.g. 500), a decimal fraction (e.g. 0.10 for 10%),
# a percentage string (e.g. "10%"), or None to process all.
# If a limit is set, selection is made randomly to maintain spatial representation.
MAX_STREETVIEW_DOWNLOADS = None
MAX_OPENAI_ANNOTATIONS   = None

# ── Data source ───────────────────────────────────────────────────────────────
# DVF (Demandes de Valeurs Foncières) - French government open data
# Download at: https://www.data.gouv.fr/fr/datasets/demandes-de-valeurs-foncieres/
# Place raw .txt or .csv files in data/raw/
DVF_DATA_FOLDER = "data/raw"

# ── Output paths (relative to this file) ─────────────────────────────────────
CITY_DATA_FOLDER    = "data/city"       # Filtered city-level CSVs
ANNOTATED_FOLDER    = "data/annotated"  # CSVs enriched with aesthetic vector
IMAGES_FOLDER       = "images"          # Street View images, one per address
OUTPUTS_OLS         = "outputs/ols"
OUTPUTS_XGB         = "outputs/xgb"
