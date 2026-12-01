# TelcoChurn Studio — Customer Churn Prediction Web App

An interactive machine learning web application and 9-slide presentation built from `Telco_Churn_Prediction.ipynb` and the **IBM Telco Customer Churn** dataset (7,043 customers, 20 features).

## Run the Website

From this directory, run:

```bash
python server.py
```

Then open **http://127.0.0.1:4173/** in your browser.

*(Optional flags: `python server.py --port 8080 --host 127.0.0.1`)*

## Features

- **Live Churn Predictor:** Score any customer profile in real time with both **Logistic Regression (Balanced)** and **Decision Tree (Balanced)**, inspect per-feature log-odds drivers, view the exact Decision Tree split path, and get targeted retention recommendations.
- **Batch CSV Scoring:** Upload a Telco-formatted CSV (or test with the built-in 25-customer sample) and export scored results sorted by churn risk.
- **Customer Explorer:** Search and filter the 1,409 held-out test customers, compare model predictions vs. actual churn, and load any customer directly into the Live Predictor.
- **Model & Data Insights:** Interactive benchmark table, 2×2 confusion matrix heatmaps, recall comparison, Logistic Regression feature weights, Decision Tree rules, and segment churn-rate charts.
- **9-Slide Presentation Deck:** Still accessible from the top navigation bar or at `/presentation.html`.

## Project Structure

- `server.py` — Multi-threaded Python ML server (`scikit-learn` + `pandas`) reproducing the notebook pipeline and serving `/api/*` + static assets
- `Telco-Customer-Churn.csv` — Local IBM Telco Customer Churn dataset (7,043 rows)
- `index.html`, `styles.css`, `app.js` — Interactive web application
- `presentation.html`, `presentation.css`, `presentation.js` — 9-slide Risk Analytics presentation deck
- `Telco_Churn_Prediction.ipynb` — Source Jupyter notebook
- `vendor/chart.umd.min.js` — Bundled Chart.js library
