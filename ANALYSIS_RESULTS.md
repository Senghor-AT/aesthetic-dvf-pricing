# Real Estate Visual Aesthetics & Accessibility Analysis: Nice vs. Paris

---

## Executive Summary

Does the visual appearance of a building's façade influence its market value? 

This report presents the findings, empirical results, and methodological critiques of the real estate pricing pipeline applied to two major French markets: **Nice** (~34,000 transactions) and **Paris 20e Arrondissement** (~9,400 transactions).

By controlling for standard structural characteristics, geographic coordinates, and neighborhood accessibility metrics, we isolate the marginal price contribution of visual building features (such as stone walls, molded window frames, peeling paint, and surrounding greenery).

---

## Empirical Model Performance

We train and evaluate two complementary modeling frameworks:
1. **Ordinary Least Squares (OLS) Regression:** Backward stepwise variable selection ($p \le 0.20$) to isolate linear elasticities. Continuous features are standardized to ensure directly comparable coefficients.
2. **XGBoost Regressor:** A non-linear gradient-boosted decision tree pipeline with early stopping. Feature contributions are interpreted via SHAP (SHapley Additive exPlanations) values.

### 1. Predicting Total Transaction Value (`prix_vendu`)
*This configuration evaluates the model's overall pricing power, where structural size acts as a strong linear anchor.*

| Market | Usable Rows ($N$) | OLS Adjusted $R^2$ | XGBoost Test $R^2$ | Median APE |
| :--- | :---: | :---: | :---: | :---: |
| **Paris 20e** | 9,222 | **0.885** | **0.898** | **9.6%** |
| **Nice** | 33,350 | **0.704** | **0.794** | **14.7%** |

### 2. Predicting Price per Square Meter (`prix_m2`)
*This configuration filters out size scaling to isolate pure geographic, temporal, and aesthetic premiums.*

| Market | Usable Rows ($N$) | OLS Adjusted $R^2$ | XGBoost Test $R^2$ | Median APE |
| :--- | :---: | :---: | :---: | :---: |
| **Paris 20e** | 9,222 | **0.132** | **0.174** | **9.6%** |
| **Nice** | 33,350 | **0.193** | **0.462** | **14.4%** |

> **Key Takeaway:** Predicting total transaction price (`prix_vendu`) yields high explanatory power ($R^2 \approx 0.70 - 0.90$) due to the strong linear scaling of apartment size (`taille_m2`) and room count. For isolating the pure visual and locational premiums, unit price (`prix_m2`) acts as the more rigorous target.

---

## Aesthetic Feature Contributions

Visual characteristics represent a substantial portion of the models' non-structural predictive power. In the XGBoost model predicting `prix_m2`, aesthetic features account for **71.2%** of the total feature importance in Nice and **50.3%** in Paris.

### Positive Aesthetic Premiums (OLS Marginal Effects)

* **Noble & Historic Materials:**
  * **Paris 20e:** Stone buildings (`stone building`) command a premium of **`+259 €/m²`** ($p < 0.001$).
  * **Nice:** Stone buildings command a premium of **`+135 €/m²`** ($p = 0.002$).
* **Classical Architectural Ornamentation:**
  * **Molded Window Frames:** Adds **`+129 €/m²`** in Nice and **`+126 €/m²`** in Paris.
  * **Sculpted Elements:** Highly valued in Nice, yielding a premium of **`+254 €/m²`**.
  * **Arches (`arch`):** Adds **`+196 €/m²`** in Nice.
  * **Decorated Cornices:** Adds **`+204 €/m²`** in Nice.
* **Urban Landscaping & Greenery:**
  * **Palm Trees (`palm`):** The presence of palm trees in front of Nice facades yields a premium of **`+220 €/m²`** ($p < 0.001$), capturing microclimatic appeal and high-end boulevard placements.

### Negative Aesthetic Discounts (OLS Marginal Effects)

* **Physical Depreciation & Lack of Upkeep:**
  * **Peeling Paint:** Penalized in both cities: **`-206 €/m²`** in Nice and **`-179 €/m²`** in Paris.
  * **Weathered Finishes:** Results in a discount of **`-164 €/m²`** in Nice and **`-71 €/m²`** in Paris.
* **Brutalist or Modernist Materials:**
  * **Concrete (`concrete`):** Heavily penalized relative to historic plaster/stone in Nice: **`-110 €/m²`**.
  * **Metal Cladding:** Shows a significant discount in Paris 20e of **`-211 €/m²`**, picking up industrial conversions or poorly integrated mid-century builds.

---

## Spatial & Accessibility (OSM) Dynamics

Integrating OpenStreetMap (OSM) spatial metrics improves OLS and XGBoost models by capturing neighborhood amenities:

* **Transit Accessibility (`dist_metro`):** Proximity to subway/tram stations is highly significant in both cities. Every standard deviation increase in distance *away* from a station results in a downward pricing adjustment.
* **Cultural & Recreation Density:**
  * In Nice, the density of cultural/sports facilities within 300m (`nb_culture_sport_300m`) is the **#1 most important non-structural feature** in XGBoost, highlighting the high premium placed on active, central urban quarters.
  * Proximity to public parks (`dist_park`) commands a clear premium in both cities.
* **Temporal Drift Adjustment (`date_vente_exacte`):**
  * Treating transaction date as a continuous variable (days elapsed since baseline) captures real-estate inflation waves with much higher fidelity than simple annual dummies.

---

## Concerns, Critics & Methodological Limits

While the model achieves strong statistical results, several classical econometric and data limitations must be addressed before drawing causal conclusions:

### 1. Omitted Variable Bias (OVB): The "Black Box" Interior
The single largest limit of façade-based pricing is that we do not observe the **internal condition** of the apartments.
* **The Mechanism:** Buildings with beautiful, well-maintained stone façades and active co-ownerships are highly likely to contain apartments with premium interior renovations (e.g., parquet floors, high ceilings, modern kitchens).
* **The Consequence:** The aesthetic premiums captured by the model likely conflate the visual appeal of the exterior with the unobserved interior luxury.

### 2. Endogeneity and Spatial Sorting
Aesthetic building features are not randomly distributed.
* **The Mechanism:** Historic stone buildings, molded window frames, and sculpted elements are clustered in central, high-demand historic quarters (e.g., Vieux-Nice, Libération, or historic parts of Paris). Brutalist concrete buildings are clustered in post-war peripheral zones.
* **The Consequence:** Although we control for coordinates (`latitude`, `longitude`), spatial sorting is so strong that the aesthetic features may act as proxies for hyper-local neighborhood prestige (street-level reputation) rather than the physical look of the facade itself.

### 3. Selection Bias in Google Street View
* **The Mechanism:** The pipeline only processes transactions where a Google Street View image is successfully retrieved. This requires the property to face a public, drivable street.
* **The Consequence:** Properties set back in private courtyards, gated communities, pedestrian alleys, or rural areas are systematically excluded. These excluded properties often command distinct pricing dynamics (e.g. quiet courtyard apartments in Paris often sell at a premium, whereas gated estates in Nice are highly exclusive).

### 4. API Error and Noise in Facade Detection
* **The Mechanism:** The facade download script queries the nearest coordinates with a fixed `pitch=20` and no heading, letting Google's API auto-face the facade.
* **The Consequence:** This heuristic is highly effective but imperfect. In dense urban streets, the camera may capture a passing bus, a large tree, scaffolding, or the building across the street instead of the target facade. This introduces classical measurement error (attenuation bias), which tends to bias OLS coefficients toward zero.

### 5. Multicollinearity of Aesthetic Features
* **The Mechanism:** Classical architectural styles share sets of features. A building with `stone building` is also highly likely to feature `molded window frames`, `sculpted elements`, and `ornamental balustrades`.
* **The Consequence:** In OLS, high multicollinearity inflates the standard errors of the coefficients, making individual feature premiums unstable. While XGBoost handles collinearity well for prediction, it makes individual SHAP attributions harder to isolate cleanly.
