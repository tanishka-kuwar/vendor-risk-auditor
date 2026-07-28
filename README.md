# Vendor & Supply Chain Risk Auditor

An ML-powered system that scores supplier/vendor risk using real historical
shipping performance data, with explainable predictions (SHAP) and a live
dashboard.

## Problem

Companies rely on global vendor networks that are vulnerable to disruption,
but typically manage supplier risk reactively -- manual reviews, spreadsheets,
no predictive signal. This project builds an automated Vendor Health Score
(0-100) that flags at-risk vendors before problems occur, with a clear
explanation of *why* a vendor is flagged.

## Data

Built on the real, anonymized **DataCo Smart Supply Chain** dataset
(~180,000 real shipping records). Since public vendor-level risk data doesn't
exist (it's commercially sensitive), (Product Category x Order Region) pairs
are used as proxy "vendor" entities -- documented explicitly, not hidden.

## ML approach

- **Task**: predict whether a vendor's *next* order will be late, using only
  features available *before* that order's outcome (no data leakage)
- **Model**: XGBoost classifier, tuned via `RandomizedSearchCV`
- **Result**: ROC AUC 0.747 vs a 0.573 naive baseline
- **Explainability**: SHAP values expose the top factors behind every
  individual vendor's score

## Live risk signals

The XGBoost model provides a **baseline** score from real historical
behavior. Live weather (OpenWeatherMap) and news (GNews) signals then apply a
transparent, rule-based **adjustment** on top -- they are intentionally NOT
fed into the trained model, since no historical weather/news data exists
paired with past outcomes to train on legitimately. Weather severity is
derived from real condition codes; news severity uses a keyword heuristic
(no labeled dataset exists to train a classifier on this signal either).

## Alternative vendor recommendations

For any medium/high risk vendor, the system suggests alternatives using
cosine similarity over a scaled vendor performance profile (category, delay,
defect rate, health score) -- filtered to only recommend vendors that are
BOTH similar AND meaningfully, absolutely safer (not just relatively better
than an already-bad vendor). Live health scores are fetched fresh from the
database at request time, not cached, since scores change every time
external signals are refreshed.

## Architecture

```
Real CSV data -> PostgreSQL/SQLite -> feature engineering -> XGBoost + SHAP
                                                                    |
                                                                    v
                                            Live weather/news signals (adjustment layer)
                                                                    |
                                                                    v
                                                     FastAPI backend (REST API)
                                                                    |
                                                                    v
                                                        Streamlit dashboard
```

## Tech stack

Python, FastAPI, SQLAlchemy, PostgreSQL/SQLite, XGBoost, scikit-learn, SHAP,
httpx (async external API calls), Streamlit, Plotly.

## Running locally

```bash
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt

# One-time: load data, engineer features, train model, compute scores
python -m app.ml.load_dataco_data
python -m app.ml.feature_engineering
python -m app.ml.train_model
python -m app.ml.compute_risk_scores
python -m app.ml.vendor_similarity
python -m app.ml.fetch_external_signals   # requires OpenWeatherMap + GNews API keys in .env

# Run the app (two terminals)
uvicorn app.main:app --reload
streamlit run app/dashboard.py
```

## Known limitations

- "Vendors" are category-region proxies, not literal supplier entities
  (real supplier-level data is not publicly available)
- News severity uses a keyword heuristic, not a trained classifier -- no
  labeled dataset exists mapping headlines to real vendor disruptions
- GNews free tier caps at 100 requests/day, 1 request/second -- a production
  system would need a paid tier or a caching layer between fetches
- Trained on a single real dataset; would need broader data for production use