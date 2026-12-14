# Baku Apartment Price Prediction

**🔗 Live app: [baku-apartment-prices.streamlit.app](https://baku-apartment-prices.streamlit.app)**: estimate an apartment's price or check a listing's price on a map (English / Azerbaijani).

Machine-learning models that predict the **asking price (AZN)** of apartments for sale in Baku, Khirdalan and Sumgait, built on public listings from a major real-estate classifieds website in Azerbaijan. The project focuses on **honest evaluation**: near-duplicate handling, group-based validation, leak-free encoding, model selection without touching the test set, decision rules defined in advance, and live tests on listings posted after the training data.

## Versions

| | [v1](v1/README.md) (November 2026) | [**v2**](v2/README.md) (December 2026, current) |
|---|---|---|
| Listings collected | ~58,000 (sale), search-result fields | ~82,000 (sale and rent), with details and **coordinates** |
| Listings used after cleaning | ~42,000 (sale) | ~43,000 (sale) |
| Final model | Voting ensemble (RF + XGB + LGBM + CatBoost) | Weighted ensemble (XGB + CatBoost + LGBM), chosen among 11 models incl. RealMLP and TabM |
| MdAPE, test set | 7.86% | **6.38%** |
| PPE20, test set | 85.6% | **90.5%** |
| MdAPE, live test (unseen apartments) | 9.40% | **7.36%** |
| PPE20, live test | 83.5% | **85.4%** |
| Acceptance decision | ⚠️ conditional deploy | ✅ deploy |
| Web app | location from a list | location from a list + **pin on a map** |

MdAPE is the typical (median) percentage error; PPE20 is the share of estimates within ±20% of the asking price. The live app runs **v2**. Each folder is self-contained, with its own notebooks, README and requirements.

## Tech stack

Python · pandas · NumPy · scikit-learn · XGBoost · LightGBM · CatBoost · PyTorch (RealMLP, TabM) · Optuna · SHAP · Matplotlib · Streamlit · Folium
