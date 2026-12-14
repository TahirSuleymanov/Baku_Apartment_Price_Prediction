# Baku Apartment Price Prediction

> **This is version 1 of the project.** The live app now runs [version 2](../v2/README.md) (coordinates and a map). This folder is kept as it was released, for comparison.

A machine-learning model that predicts the **asking price (AZN)** of apartments for sale in Baku, Khirdalan and Sumgait. It was built on ~42,000 sale listings (after cleaning a snapshot of ~58,000 public listings) from a major real-estate classifieds website in Azerbaijan, and tested on listings posted after the training snapshot.

The project focuses on **honest evaluation**: handling near-duplicate listings, leak-free encoding, model selection without touching the test set, decision rules defined in advance, and a live test with production-style acceptance criteria.

## Key results

| | Test set (8,499 listings) | Live test (315 new, unseen apartments) |
|---|---|---|
| **MdAPE** (typical error) | **7.9%** | **9.4%** (95% CI 8.2–10.5%) |
| **PPE20** (within ±20%) | **85.6%** | **83.5%** (95% CI 79.4–87.6%) |
| PPE10 (within ±10%) | 59.7% | 52.4% |
| MAPE | 11.0% | 12.6% |
| Bias | +1.0% | −0.9% |

- **Final model:** Voting ensemble of Random Forest, XGBoost, LightGBM and CatBoost (Optuna-tuned).
- **Baseline** (predicting the mean): MAPE 49.6%. The model reduces it by 78%.
- **Acceptance decision:** ⚠️ **conditional deploy**. Predictions above 1M AZN are flagged as *low confidence* (few listings, MdAPE 17.7%).

In business terms: *for a typical apartment the model's estimate is within ~8% of the asking price; for a 200K AZN apartment that is about ±16K AZN.*

## Repository structure

```
├── 01_model_development.ipynb   # cleaning, features, models, tuning, ensembles, error analysis, acceptance
├── 02_live_test.ipynb           # the final model on newly posted listings
├── bina_features.py             # shared preprocessing (pipeline step) and prediction with guardrails
├── app/
│   ├── streamlit_app.py                     # web app (English / Azerbaijani)
│   ├── bina_price_model_app.joblib          # model used by the app (18 MB)
│   └── requirements.txt                     # app dependencies
├── results/
│   ├── live_metrics.json                # live-test metrics (read by notebook 01, section 11)
│   ├── live_metrics_run1_10pages.json   # first (smaller) live run, kept for transparency
│   └── model_info.json                  # model metadata: locations, guardrails, metrics, library versions
├── requirements.txt             # exact library versions used for training
└── README.md
```

The notebooks are published **with their outputs**, so they can be read without running anything. Data values are in Azerbaijani, as in the source listings; a glossary is at the top of `01_model_development.ipynb`.

## Methodology

1. **Data cleaning.** Exact duplicates removed (8,348). **Near duplicates** (the same apartment re-posted with a different price or by several agencies) removed by keeping only the most recently updated listing (7,109). Erroneous listings removed with global thresholds and a **relative price-per-m² filter** (below 40% of the median for the location and building type), designed after manually checking listings where the down payment was entered as the price or a terrace was included in the area.
2. **Group-based split and cross-validation.** The same physical apartment never appears in both train and test, or in both parts of a CV fold. In an earlier iteration with a random split, ~19% of test listings had a near-duplicate "twin" in the training set, which made the score look better than it was (MAPE 9.72% → 10.97% after the fix).
3. **Leak-free target encoding.** Location price level is target-encoded inside the sklearn pipeline, out-of-fold for training rows, with smoothing and a **hierarchical prior** (city + location type) for rare locations.
4. **Feature selection.** Listing and seller attributes (agency, paid promotion) are excluded: the value of an apartment should not depend on its listing package. Verified with group CV.
5. **Models.** Linear Regression, KNN, Random Forest, XGBoost, LightGBM, CatBoost (also with native categorical handling), Optuna tuning (TPE, group CV), Voting and Stacking ensembles.
6. **Model selection by group CV**, not by the test set. Decision rules (feature selection, encoding prior, monotonic constraints, model size) were defined before looking at the respective results.
7. **Explainability.** Feature importance and SHAP. Area and location account for ~83% of the importance; renovation adds ~11.5% on average.
8. **Monotonic constraints.** The unconstrained model sometimes gives a *lower* price to the renovated version of an apartment, especially in the luxury segment. A monotonic version removes this completely, at a small cost in accuracy (sections 8.5, 12, 14).
9. **Live test.** The saved model is applied to listings posted after the training snapshot. Apartments already present in the training data under a new listing ID (about half of the "new" listings) are evaluated separately.
10. **Model acceptance** with standard Automated Valuation Model (AVM) metrics (MdAPE, PPE10/PPE20) in two stages: an **offline gate** (test set, including segment checks) and a **live gate** (minimum 300 unseen apartments). A guardrail function returns a status with every prediction: `ok`, `low_confidence` or `out_of_scope`.

The acceptance rules were refined after a first live run produced too small a sample (111 apartments, statistically inconclusive). This change and its reason are documented in the notebooks. The thresholds themselves were not changed, and the live test was then re-run once with a larger sample.

## Model comparison (test set)

| Model | Test MAPE | CV MAPE (group, 3-fold) |
|---|---|---|
| **Voting (RF+XGB+LGBM+Cat)**, final | **10.97%** | **11.51%** |
| XGBoost (Optuna) | 11.00% | 11.64% |
| Stacking (RidgeCV) | 11.09% | – |
| Voting compact (XGB+LGBM+Cat) | 11.09% | 11.61% |
| Random Forest (Optuna) | 11.21% | 11.83% |
| Voting monotonic (XGB+LGBM+Cat) | 11.49% | 11.84% |
| Linear Regression | 16.43% | – |
| Baseline (mean) | 49.57% | – |

**Error by predicted price** (test set): MdAPE 6.7–8.5% between 100K and 500K AZN (~85% of listings), 12.6% for 500K–1M, 17.7% above 1M.

## Two model files

| File | Use | Size | Test MdAPE / PPE20 |
|---|---|---|---|
| `bina_price_model.joblib` | Final model: most accurate market-price estimate | 248 MB | 7.9% / 85.6% |
| `bina_price_model_app.joblib` | Web app: compact ensemble without Random Forest (XGB+LGBM+Cat), chosen against a bias-corrected monotonic model by group CV (notebook section 14) | 18 MB | 8.0% / 85.5% |

The app model is included in `app/` because the web app uses it. The final model (248 MB) is not included; running `01_model_development.ipynb` creates both.

## Web app

**[baku-apartment-prices.streamlit.app](https://baku-apartment-prices.streamlit.app)** — an interactive Streamlit app (English / Azerbaijani):
- estimates the asking price from an apartment's parameters, with an **80% prediction interval** (conformal prediction by price segment, 82% coverage on the test set) and the guardrail status;
- **checks a listing's price** against the estimate and its interval (in line with the market / above / below / well above or below);
- keeps the inputs in the page address, so a result can be shared as a link.

It uses a compact ensemble (XGBoost + LightGBM + CatBoost, 18 MB), the most accurate model that fits free hosting: test MdAPE 8.0% and 9.6% on 404 new listings, close to the final model. It replaced a monotonic model that underestimated prices (60% of estimates too low), after real users reported estimates 30–50K AZN below known prices (notebook section 14). Estimates are for standard cash sale terms: mortgage eligibility has a negligible effect (~1%), and the developer-installment flag describes payment terms rather than the apartment, with an unstable effect because only ~1% of listings have it.

```bash
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py
```

## Data

The raw data set (a one-time snapshot of active listings, 22 November 2026) is not included in this repository. Listing IDs and links are not displayed in the notebooks.

## How to run

```bash
pip install -r requirements.txt
```

1. Place the listings snapshot at `data/listings.csv` (not included).
2. Run `01_model_development.ipynb`. It saves the models to `models/`, `results/model_info.json` and pinned `requirements.txt`. Optuna tuning makes the full run take roughly 30 minutes on a laptop.
3. Run `02_live_test.ipynb`. It fetches new listings with a separate data-collection module (not included) or reads a saved snapshot at `data/live_listings.csv`.
4. Re-run section 11 of `01_model_development.ipynb` to include the live-test results in the acceptance decision.

Loading a saved model requires `bina_features.py` on the Python path and the library versions from `requirements.txt`.

### Predicting a price

```python
import joblib
from bina_features import predict_with_guardrails

bundle = joblib.load('models/bina_price_model.joblib')

apartment = {
    'building_type': 'yeni tikili',            # new building ('köhnə tikili' = old building)
    'area_m2': 117, 'rooms': 3, 'floor': 8, 'floors': 16,
    'city': 'Bakı', 'location': 'Nəriman Nərimanov m.',
    'has_mortgage': 0, 'has_bill_of_sale': 1,  # title deed
    'has_repair': 1, 'has_internal_loan': 0,   # renovated, developer installment plan
}

predict_with_guardrails(bundle['model'], [apartment])
#    pred_azn  status  reasons
# 0  412200.0  ok
```

The list of known locations with their city is in `results/model_info.json` (`locations`).

## Limitations

- **Single snapshot** of asking prices; no transaction prices and no time dimension.
- **Luxury segment** (> 1M AZN) is weak: few listings, and its prices depend on information that is not in the data (view, project, level of finish). The live test showed that a guardrail based on the predicted price cannot catch luxury apartments that the model *under*predicts.
- **Missing information:** listing descriptions, photos, project names and coordinates were not collected.
- The final model is large (248 MB) because of Random Forest. A compact version without it was 0.10 pp worse in CV, just above the rule's threshold.

## Next steps

1. **Descriptions, project names and coordinates**: the strongest missing signals, also useful for detecting wrong labels.
2. **Repeated snapshots and monitoring** to grow the luxury segment and track drift.
3. **A monotonic app model without the accuracy cost**, e.g. constraining only renovation and title deed, to bring back the renovation what-if comparison in the app (notebook sections 12, 14).

## Tech stack

Python · pandas · NumPy · scikit-learn · XGBoost · LightGBM · CatBoost · Optuna · SHAP · Matplotlib · seaborn

---

### Qısa xülasə (Azərbaycan dilində)

Layihədə Bakı, Xırdalan və Sumqayıtda satılan mənzillərin elan qiymətini proqnozlaşdıran model qurulub. Model Azərbaycanın böyük daşınmaz əmlak elan saytlarından birindəki ~58 min elanlıq snapshot-dan təmizləmədən sonra qalan ~42 min satış elanı əsasında qurulub. Test datasında tipik xəta (MdAPE) **7.9%**-dir, proqnozların **85.6%**-i ±20% daxilindədir. Train snapshot-undan sonra yerləşdirilmiş 315 yeni mənzildə (canlı test) MdAPE **9.4%**, PPE20 **83.5%**-dir. Yekun qərar **şərti deploy**-dur: 1 milyon AZN-dən bahalı proqnozlar "aşağı etibarlılıq" statusu alır.

Əsas diqqət dürüst qiymətləndirməyə yönəlib: təkrar elanların silinməsi, qrup əsaslı split, pipeline daxilində target encoding, test set-ə toxunmadan model seçimi, əvvəlcədən müəyyən edilmiş qərar qaydaları və canlı test.
