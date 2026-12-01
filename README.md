# TelcoChurn Studio — Customer Churn Prediction Web App

An interactive machine learning web application and 9-slide presentation built from `Telco_Churn_Prediction.ipynb` and the **IBM Telco Customer Churn** dataset (7,043 customers, 20 features).

## Deploy on Vercel (Zero-Config Static Site)

This repository is structured as a zero-config static web app (`index.html`, `styles.css`, `app.js`, `model_artifact.json`, `vendor/chart.umd.min.js`) with client-side inference matching the trained `scikit-learn` Logistic Regression and Decision Tree models bit-for-bit.

Deploy directly from GitHub on Vercel with default settings (**Framework Preset: Other**, no build command required).

## Run Locally

### Option 1: Full Python ML Server
```bash
pip install -r requirements-local.txt
python local_server.py
```

### Option 2: Static HTTP Server
```bash
python -m http.server 4173 --bind 127.0.0.1
```

Then open **http://localhost:4173/** or **http://127.0.0.1:4173/** in your browser.

## Features

- **Live Churn Predictor:** Score any customer profile in real time with both **Logistic Regression (Balanced)** and **Decision Tree (Balanced)**, inspect per-feature log-odds drivers, view the exact Decision Tree split path, and get targeted retention recommendations.
- **Batch CSV Scoring:** Upload a Telco-formatted CSV (or test with the built-in 25-customer sample) and export risk-sorted predictions as CSV.
- **Customer Explorer:** Search and filter the 1,409 held-out test customers, compare model predictions vs. actual churn, and load any customer directly into the Live Predictor.
- **Model & Data Insights:** Interactive benchmark table, 2×2 confusion matrix heatmaps, recall comparison, Logistic Regression feature weights, Decision Tree rules, and segment churn-rate charts.
- **9-Slide Presentation Deck:** Accessible from the top navigation bar or at `/presentation.html`.

## Project Structure

- `index.html`, `styles.css`, `app.js` — Interactive web application with client-side `ClientML` engine (`model_artifact.json`) and optional `/api/*` support
- `model_artifact.json` — Exported `StandardScaler`, Logistic Regression weights, Decision Tree nodes, evaluation metrics, and 1,409 test records
- `local_server.py` — Multi-threaded local Python ML server (`scikit-learn` + `pandas`) reproducing the notebook pipeline
- `requirements-local.txt` — Local Python dependencies (`numpy`, `pandas`, `scikit-learn`)
- `Telco-Customer-Churn.csv` — Local IBM Telco Customer Churn dataset (7,043 rows)
- `presentation.html`, `presentation.css`, `presentation.js` — 9-slide Risk Analytics presentation deck
- `Telco_Churn_Prediction.ipynb` — Source Jupyter notebook
- `vendor/chart.umd.min.js` — Bundled Chart.js library
