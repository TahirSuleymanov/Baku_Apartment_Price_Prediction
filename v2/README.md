# Baku Apartment Price Prediction — v2

**🔗 Live app: [baku-apartment-prices.streamlit.app](https://baku-apartment-prices.streamlit.app)**: estimate an apartment's price or check a listing's price on a map (English / Azerbaijani).

A machine-learning model that predicts the **asking price (AZN)** of apartments for sale in Baku, Khirdalan and Sumgait. v2 is built on a new snapshot of ~82,000 public apartment listings (sale and rent) from a major real-estate classifieds website in Azerbaijan (8–11 December 2026); after cleaning, **~43,000 sale listings** were used for modelling (34,464 for training, 8,609 for testing). Unlike [v1](../v1/README.md), it uses the **coordinates** of each apartment. It was tested on listings posted after the training snapshot.

The methodology of v1 is kept and extended: near-duplicate handling, group-based validation, leak-free encoding, model selection without touching the test set, decision rules defined before seeing the results, and a live test with production-style acceptance criteria.

## Key results

| | Test set (8,609 listings) | Live test (478 new, unseen apartments) |
|---|---|---|
| **MdAPE** (typical error) | **6.4%** | **7.4%** (95% CI 6.5–8.3%) |
| **PPE20** (within ±20%) | **90.5%** | **85.4%** (95% CI 82.2–88.5%) |
| PPE10 (within ±10%) | 67.8% | 61.7% |
| MAPE | 9.1% | 10.4% |
| Bias | +1.1% | +0.5% |

- **Final model:** a weighted ensemble of Optuna-tuned XGBoost (0.56), CatBoost (0.40) and LightGBM (0.04), 41 MB.
- **Acceptance decision:** ✅ **deploy**. Predictions above 1M AZN keep a *low confidence* status (MdAPE 14.2%, close to the 15% segment limit).
- **Without an exact position** (only the location name), the typical error is 8.3% on the test set and 9.5% in the live test: pinning the building on the map is where most of v2's gain comes from.

In business terms: *for a typical apartment the estimate is within ~6% of the asking price; for a 200K AZN apartment that is about ±13K AZN.*

### v1 → v2

| | v1 | v2 |
|---|---|---|
| MdAPE (test) | 7.86% | **6.38%** |
| PPE20 (test) | 85.6% | **90.5%** |
| PPE10 (test) | 59.7% | **67.8%** |
| MdAPE (live test) | 9.40% | **7.36%** |
| PPE20 (live test) | 83.5% | **85.4%** |
| Median width of the 80% prediction interval | 33% | **26%** |

The test sets and live tests are different snapshots, so this is an indicative comparison. On the same data, adding coordinates lowers the CV MAPE from 11.75% to 10.09% (notebook 01, section 4.2).

## Repository structure

```
v2/
├── 01_model_development.ipynb   # cleaning, features, models, tuning, ensembles, SHAP, error analysis,
│                                # acceptance, prediction intervals, app model
├── 02_deep_models.ipynb         # RealMLP and TabM (deep learning for tabular data), same data and folds
├── 03_live_test.ipynb           # the final model on newly posted listings
├── bina_features.py             # shared preprocessing, ensemble class and prediction with guardrails
├── run_all.sh                   # runs the three notebooks in the required order
├── app/
│   ├── streamlit_app.py               # web app with a map (English / Azerbaijani)
│   ├── bina_price_model_app.joblib    # final model + guardrails + intervals + location centres (41 MB)
│   └── requirements.txt               # app dependencies (exact versions)
├── results/
│   ├── best_params.json         # Optuna search result (cache, see notebook 01 section 6)
│   ├── deep_preds.npz           # out-of-fold and test predictions of RealMLP and TabM
│   ├── live_metrics.json        # live-test metrics (read by notebook 01, section 12)
│   └── model_summary.json       # final model metrics
└── requirements.txt             # exact library versions used for training
```

The notebooks are published **with their outputs**, so they can be read without running anything. Data values are in Azerbaijani, as in the source listings; a glossary is at the top of `01_model_development.ipynb`.

## What is new in v2

1. **Coordinates.** The exact position of the apartment instead of only the location name. Large districts have very different prices inside them; v1 could not see this. Coordinates are the largest single improvement of the project (CV MAPE −1.67 pp).
2. **Stricter validation.** With coordinates a model could memorise buildings. As in v1, the split and CV are grouped by physical apartment; in addition, the features are checked on buildings the model has never seen (MAPE 10.43% vs. 10.09%, so the gain comes from knowing the area, not from memorising buildings).
3. **More models, chosen after a benchmark review.** Besides the v1 models: ExtraTrees and two modern deep-learning models for tabular data, **RealMLP** and **TabM** (TabArena, NeurIPS 2025). Ensembles: voting, **greedy ensemble selection** (Caruana et al.) and stacking, with cross-fitted weights.
4. **Tested and rejected additions.** "Comparable listings" features (price level of the nearest listings) made the model slightly worse; keywords from listing descriptions added nothing on top of coordinates.
5. **Two app modes.** The app works with or without a pin on the map; each mode has its own calibrated prediction intervals.

## Methodology

1. **Data cleaning.** Sale listings in Baku, Khirdalan and Sumgait. Listings with coordinates far outside the area are removed. **Near duplicates** (the same apartment re-posted with another price, by another agency or with a slightly different map pin) are removed by keeping the most recently updated listing; ties are broken by the listing ID, so the result does not depend on the sort algorithm or the pandas string backend (a reproducibility issue found and fixed before the release run). Erroneous listings are removed with global thresholds and a relative price-per-m² filter.
2. **Group-based split and cross-validation** by physical apartment (80/20 split, 3-fold group CV on the training set), plus a robustness check grouped by building.
3. **Leak-free target encoding** of the location inside the sklearn pipeline (out-of-fold for training rows, hierarchical prior), as in v1.
4. **Feature blocks** are kept only if they improve the CV MAPE by at least 0.1 pp (rule defined in advance).
5. **Models:** Linear Regression, KNN, Random Forest, ExtraTrees, XGBoost, LightGBM, CatBoost, RealMLP, TabM; Optuna tuning (TPE, 30 trials, group CV) for the gradient-boosting models.
6. **Ensembles** from out-of-fold predictions; ensemble weights are cross-fitted, so their CV score is honest.
7. **Model selection by group CV**, not by the test set. The selected greedy ensemble (386 MB, mostly ExtraTrees) exceeded the 100 MB limit for the app, so by a rule defined in advance it was replaced by a compact ensemble of the boosting models (+0.007 pp CV MAPE, 41 MB).
8. **Explainability.** SHAP values: area (32%) and location (39% together: location price level, coordinates, distance to the centre) dominate. A map of the location effect shows that the same apartment can differ by a factor of about 3 depending only on where it is.
9. **Error analysis** by price, city, building type, renovation, location type and distance from the centre, and an error map.
10. **Model acceptance** with standard Automated Valuation Model (AVM) metrics (MdAPE, PPE10/PPE20), on the test set and in the live test, with segment checks. A guardrail function returns a status with every prediction: `ok`, `low_confidence` or `out_of_scope`.
11. **Prediction intervals:** split conformal prediction by predicted-price segment, separately calibrated for predictions with and without a map pin (80% target; test coverage 81.8% and 80.9%).
12. **Live test** on listings posted after the snapshot. Apartments already present in the training data under a new listing ID (51% of the new listings) are evaluated separately.

## Model comparison (group CV on the training set)

| Model | CV MAPE | Test MAPE | Test MdAPE |
|---|---|---|---|
| Greedy ensemble (selected) | **9.41%** | 9.03% | 6.36% |
| **Greedy compact (XGB + Cat + LGBM), final** | 9.42% | 9.06% | 6.38% |
| Voting (tuned GBDTs) | 9.46% | 9.10% | 6.46% |
| XGBoost (Optuna) | 9.56% | 9.17% | 6.31% |
| Stacking (Ridge) | 9.57% | 9.18% | 6.56% |
| CatBoost (Optuna) | 9.66% | 9.28% | 6.62% |
| LightGBM (Optuna) | 9.84% | 9.44% | 6.83% |
| ExtraTrees | 10.13% | 9.40% | 6.29% |
| Random Forest | 10.35% | 9.69% | 6.55% |
| RealMLP | 11.25% | 10.83% | 7.77% |
| TabM | 11.33% | 10.75% | 8.00% |
| KNN (k=10) | 13.93% | 12.93% | 8.83% |
| Linear Regression | 16.04% | 15.70% | 11.45% |
| Baseline (mean) | 50.21% | 50.35% | 36.62% |

The deep-learning models were run with their tuned defaults (hyperparameter search was too expensive on a laptop) and received no weight in the greedy ensemble: on this data size, gradient-boosted trees remain the stronger choice.

**Error by predicted price** (test set): MdAPE 5.8–6.8% between 100K and 500K AZN, 8.5% for 500K–1M, 14.2% above 1M.

## Web app

**[baku-apartment-prices.streamlit.app](https://baku-apartment-prices.streamlit.app)**:
- the user chooses the location and can **pin the building on the map**; without a pin, the centre of the location is used, with a wider interval and a hint to pin the building;
- estimates the asking price with an **80% prediction interval** and the guardrail status;
- **checks a listing's price** against the estimate and its interval;
- warns when the pin is far from the chosen location, and gives no estimate outside the model area;
- keeps the inputs (including the pin) in the page address, so a result can be shared as a link.

Estimates are for standard cash sale terms (no developer installment plan). The "what if renovated" comparison is not shown: for 6.6% of test apartments the model gave the renovated version a lower price, above the 1% limit set in advance (notebook 01, section 11.1).

```bash
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py
```

## Data

The raw data (a one-time snapshot of public listings, 8–11 December 2026) is not included in this repository, and neither is the data-collection code. Listing IDs and links are not displayed in the notebooks. No seller names or phone numbers were collected.

## How to run

```bash
pip install -r requirements.txt
```

1. Place the listings snapshot at `data/bina_listings.csv` (not included).
2. `bash run_all.sh` runs the notebooks in the required order: `02_deep_models` → `01_model_development` → `03_live_test` → `01_model_development` again (so that its acceptance section reads the live-test result). With the Optuna search the full run takes about 2.5 hours on a laptop.
3. The live test reads new listings from `data/live_listings_v2.csv`, collected with a separate module (not included).

Set `RUN_OPTUNA = False` in notebook 01 (section 6) to reuse the saved search result in `results/best_params.json`; the run then takes about 15 minutes. The published notebooks were run with `RUN_OPTUNA = True`.

### Predicting a price

```python
import joblib
from bina_features import predict_with_guardrails

bundle = joblib.load('app/bina_price_model_app.joblib')

apartment = {
    'building_type': 'yeni tikili',              # new building ('köhnə tikili' = old building)
    'area_m2': 117, 'rooms': 3, 'floor': 8, 'floors': 16,
    'city': 'Bakı', 'location': 'Nəriman Nərimanov m.',
    'latitude': 40.4030, 'longitude': 49.8711,   # the building's position
    'has_mortgage': 0, 'has_bill_of_sale': 1,    # title deed
    'has_repair': 1, 'has_internal_loan': 0,     # renovated, developer installment plan
}

predict_with_guardrails(bundle['model'], [apartment])
#    pred_azn  status  reasons
# 0  448000.0  ok
```

Without coordinates, use the centre of the location: `bundle['location_centres'][location]`.

## Limitations

- **Single snapshot** of asking prices; no transaction prices and no time dimension.
- **Luxury segment** (> 1M AZN) remains the weakest: few listings, and prices depend on information that is not in the data (view, project, level of finish).
- **Old buildings in the historic centre** (Icheri Sheher, Sahil) have the largest errors: their price depends on the condition of the building.
- **Prediction intervals** covered 74.7% of the unseen apartments in the live test (target 80%). The sample is small (±4 pp), so the intervals were kept; they should be recalibrated if later live tests confirm the gap.
- The coordinates are entered by sellers; about 4% of listings keep a default pin of their location.

## Next steps

1. **Repeated snapshots and monitoring** to track drift and recalibrate the intervals with live data.
2. **The luxury segment:** project names and richer description features.
3. **Rental listings** with the same pipeline.

## Tech stack

Python · pandas · NumPy · scikit-learn · XGBoost · LightGBM · CatBoost · PyTorch (RealMLP, TabM via pytabkit) · Optuna · Matplotlib · Streamlit · Folium

---

### Qısa xülasə (Azərbaycan dilində)

Layihənin ikinci versiyasında Bakı, Xırdalan və Sumqayıtda satılan mənzillərin elan qiymətini proqnozlaşdıran model yeni data (~82 min toplanmış elan, təmizləmədən sonra modelləşdirmədə ~43 min satış elanı, dekabr 2026) və hər mənzilin **koordinatları** ilə yenidən qurulub. Test datasında tipik xəta (MdAPE) **6.4%**-dir (v1-də 7.9% idi), proqnozların **90.5%**-i ±20% daxilindədir. Train snapshot-undan sonra yerləşdirilmiş 478 yeni mənzildə (canlı test) MdAPE **7.4%**, PPE20 **85.4%**-dir. Yekun qərar **deploy**-dur; 1 milyon AZN-dən bahalı proqnozlar ehtiyat üçün "aşağı etibarlılıq" statusu alır.

Yekun model Optuna ilə tənzimlənmiş XGBoost, CatBoost və LightGBM-in çəkili ansamblıdır (41 MB). Müasir deep-learning modelləri (RealMLP, TabM) də sınanıb, amma ansambla töhfə vermədi. Saytda istifadəçi binanı xəritədə qeyd edə bilər: dəqiq mövqe ilə xəta ~2 pp azalır və proqnoz intervalı daralır.
