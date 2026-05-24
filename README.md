# French Real Estate Aesthetic Pricing Pipeline

A portable and reproducible research pipeline designed to investigate a simple question: **does the visual appearance of a building's façade influence its market value?** 

By combining French government real estate transactions (DVF) with Google Street View imagery, OpenStreetMap accessibility details, and automated AI visual annotation (GPT-4o-mini), this pipeline extracts aesthetic and locational indicators and fits predictive models to assess their marginal impact.

We evaluate the models on two distinct datasets:
- **Nice** — ~34,000 transactions, 29 aesthetic features.
- **Paris (20e Arrondissement)** — ~9,400 transactions, 23 aesthetic features.

---

## Pipeline Overview

```
DVF raw data         Step 1      city CSV     Step 1.5      Enriched CSV
(open data)        ─────────►  (filtered)   ──────────►  (OSM amenities)
                                                                │
                                                                ▼
                                                             Step 2
                                                                │
                                                                ▼
                                                           Street View
                                                                │
                                                                ▼
                                                             Step 3
                                                                │
                                                                ▼
    ┌───────────────────────────────────────────────────────────┤
    ▼                                                           ▼
 Step 4 OLS                                                  Step 5 XGBoost
(stepwise)                                                   (SHAP analysis)
```

### Key Design Choices
- **Zero Spatial Leakage:** The model relies purely on structural data (`taille_m2`, `nombre_pieces`), temporal data (`annee` dummies / continuous `date_vente_exacte`), geographic coordinates (`latitude`, `longitude`), and building aesthetics. It explicitly **avoids spatial target leakage** (such as utilizing the average price of neighbouring sales to predict the index sale price).
- **Façade-Optimized Angle:** Google Street View downloads are configured with `pitch=20` and **no explicit `heading`**. This prompts the Google API to auto-rotate and face the nearest building façade directly, which is the most reliable way to obtain clean building frontage images.
- **Address-Level Cache:** Visual annotation is run once per physical address rather than per sale. Multiple transactions at the same address inherit the same aesthetic traits, saving API costs.
- **Configurable Targets:** Every modeling step allows you to switch between predicting **price per square meter** (`prix_m2`) or **total sale price** (`prix_vendu`).

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure API Keys
Copy the configuration template and fill in your keys:
```bash
cp config_template.py config.py
```
Open `config.py` and supply your `GOOGLE_STREETVIEW_KEY` and `OPENAI_KEY`.

---

## Running the Models on Built-in Datasets

You can run Steps 4 and 5 immediately using the pre-annotated Nice and Paris datasets bundled in the repository. No API keys are required for these steps.

### Step 4: Classical OLS Regression
Runs a stepwise backward elimination (dropping features above $p = 0.20$) and standardizes structural + OSM columns so that coefficients represent comparable shifts in currency.
```bash
# Predict price per square meter
python 4_regression.py --dataset nice --target prix_m2
python 4_regression.py --dataset paris --target prix_m2

# Predict total sale price
python 4_regression.py --dataset nice --target prix_vendu
```

### Step 5: XGBoost & SHAP Explanations
Trains gradient boosted trees with early stopping and outputs feature importances along with SHAP beeswarm, bar, and dependence plots to `outputs/xgb/`.
```bash
# Predict price per square meter
python 5_xgboost.py --dataset nice --target prix_m2
python 5_xgboost.py --dataset paris --target prix_m2

# Predict total sale price
python 5_xgboost.py --dataset nice --target prix_vendu
```

---

## Running the Full Pipeline From Scratch

If you wish to collect and annotate data for a brand-new city:

1. **Download Raw DVF Files:** Place annual DVF `.txt` or `.csv` files from [data.gouv.fr](https://www.data.gouv.fr/fr/datasets/demandes-de-valeurs-foncieres/) into `data/raw/`.
2. **Collect & Filter:** Extract transactions for your chosen municipality:
   ```bash
   python 1_collect_data.py --city "Nice" --type appartement
   ```
3. **OSM Enrichment:** Fetch local transport, commercial, educational, and leisure locations using OpenStreetMap Overpass queries (with local caching):
   ```bash
   python 1.5_enrich_osm.py --csv data/city/nice_appartement.csv
   ```
4. **Fetch Images:** Download Street View facade pictures:
   ```bash
   python 2_streetview.py --city-csv data/city/nice_appartement.csv
   ```
5. **Annotate Aesthetics:** Score the facades using GPT-4o-mini:
   ```bash
   python 3_annotate.py --city-csv data/city/nice_appartement.csv
   ```
6. **Model:** Run steps 4 and 5 on the resulting `nice_appartement_annotated.csv`.

---

## Project Structure

```
Sharing/
├── config.py               ← Active keys and local folders (gitignored)
├── config_template.py      ← Shared configuration structure template
├── requirements.txt
├── .gitignore
│
├── 1_collect_data.py       ← DVF raw parser & filter
├── 1.5_enrich_osm.py       ← OSM Overpass POI & accessibility enrichment
├── 2_streetview.py         ← Street View image downloader
├── 3_annotate.py           ← GPT-4o-mini structured aesthetic annotator
├── 4_regression.py         ← Stepwise OLS & transaction scoring
├── 5_xgboost.py            ← XGBoost and SHAP plotting
│
├── data/
│   ├── raw/                ← Input raw DVF files
│   ├── city/               ← Filtered city files (Step 1 output)
│   └── annotated/          ← AI-annotated datasets (Step 3 output)
│
├── images/                 ← Downloaded façade images (600x600 JPEGs)
│
├── outputs/
│   ├── ols/                ← OLS coefficients and OLS-scored CSVs
│   └── xgb/                ← Model, importance CSV, SHAP PNGs
└── keys/
    └── README_keys.md      ← API key generation instructions
```

---

## Aesthetic Features Vector

The feature set is defined as a list of binary indicators in `3_annotate.py`. In Steps 4 and 5, you can dynamically exclude specific features from model training using the `EXCLUDE_FEATURES` list.

| Category | Example Features |
|---|---|
| **Materials** | `brick_facade`, `stone_facade`, `concrete_facade`, `wood_cladding` |
| **Windows** | `arched_windows`, `bow_window`, `decorative_window_frames` |
| **Ornaments** | `balcony`, `pilasters_or_columns`, `decorated_cornice`, `sculpted_elements` |
| **Vegetation** | `plants_on_balcony`, `tree_in_front`, `ivy_on_facade` |
| **Style / Wear** | `curved_architecture`, `peeling_paint`, `graffiti`, `crack_patterns` |

---

## Summary of Baseline OLS Results (prix_m2)

When predicting **price per square meter** (`prix_m2`), after standardizing structural inputs and excluding degenerate columns, OLS yields:

- **Nice** ($R^2_{\text{adj}} = 0.152$, $N = 33,350$, Mean = $4,543\text{ \euro/m}^2$):
  - *Positive premiums:* Palm trees ($+281\text{ \euro/m}^2$), sculpted elements ($+260\text{ \euro/m}^2$), arches ($+239\text{ \euro/m}^2$), decorated cornices ($+201\text{ \euro/m}^2$).
  - *Negative impacts:* Sculptures/graffiti (likely picking up specific dense older/newer areas: $-433\text{ \euro/m}^2$), peeling paint ($-179\text{ \euro/m}^2$), concrete ($-149\text{ \euro/m}^2$).
- **Paris 20e** ($R^2_{\text{adj}} = 0.132$, $N = 9,222$, Mean = $9,236\text{ \euro/m}^2$):
  - *Positive premiums:* Stone buildings ($+259\text{ \euro/m}^2$), ornamental balustrades ($+162\text{ \euro/m}^2$), molded window frames ($+126\text{ \euro/m}^2$).
  - *Negative impacts:* Metal cladding ($-211\text{ \euro/m}^2$), weathered finish ($-71\text{ \euro/m}^2$).

---

## Estimated Running Costs

| Pipeline Step | API Endpoint | Pricing Model |
|---|---|---|
| **Step 2 (Images)** | Google Street View Static API | ~$7.00 per 1,000 requests |
| **Step 3 (AI Annotation)** | OpenAI GPT-4o-mini | ~$0.001 - $0.003 per image |

*Tip: Use the `--max` parameter in Steps 2 and 3 to limit execution costs (e.g. `--max 50` for 50 random addresses, `--max 0.10` or `--max 10%` for a 10% random sample). The subset is selected randomly to maintain spatial representation.*

---

## License
MIT
