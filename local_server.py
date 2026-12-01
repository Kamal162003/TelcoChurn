"""Telco Customer Churn Prediction web server and ML inference API.

Reproduces the exact preprocessing, train/test split, StandardScaler,
Logistic Regression, and Decision Tree pipeline from Telco_Churn_Prediction.ipynb
and serves the interactive web application plus JSON endpoints.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import mimetypes
import os
import socket
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "Telco-Customer-Churn.csv"
FALLBACK_DATA_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
YES_NO_COLS = ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]
MULTI_CAT_COLS = [
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaymentMethod",
]

FEATURE_LABELS = {
    "gender": "Gender (Male)",
    "SeniorCitizen": "Senior Citizen",
    "Partner": "Has Partner",
    "Dependents": "Has Dependents",
    "tenure": "Tenure (months)",
    "PhoneService": "Phone Service",
    "PaperlessBilling": "Paperless Billing",
    "MonthlyCharges": "Monthly Charges ($)",
    "TotalCharges": "Total Charges ($)",
    "MultipleLines_No phone service": "Multiple Lines: No phone service",
    "MultipleLines_Yes": "Multiple Lines: Yes",
    "InternetService_Fiber optic": "Internet: Fiber optic",
    "InternetService_No": "Internet: No internet service",
    "OnlineSecurity_No internet service": "Online Security: No internet",
    "OnlineSecurity_Yes": "Online Security: Yes",
    "OnlineBackup_No internet service": "Online Backup: No internet",
    "OnlineBackup_Yes": "Online Backup: Yes",
    "DeviceProtection_No internet service": "Device Protection: No internet",
    "DeviceProtection_Yes": "Device Protection: Yes",
    "TechSupport_No internet service": "Tech Support: No internet",
    "TechSupport_Yes": "Tech Support: Yes",
    "StreamingTV_No internet service": "Streaming TV: No internet",
    "StreamingTV_Yes": "Streaming TV: Yes",
    "StreamingMovies_No internet service": "Streaming Movies: No internet",
    "StreamingMovies_Yes": "Streaming Movies: Yes",
    "Contract_One year": "Contract: One year",
    "Contract_Two year": "Contract: Two year",
    "PaymentMethod_Credit card (automatic)": "Payment: Credit card (auto)",
    "PaymentMethod_Electronic check": "Payment: Electronic check",
    "PaymentMethod_Mailed check": "Payment: Mailed check",
}

DEFAULT_CUSTOMER: dict[str, Any] = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 3,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 84.5,
    "TotalCharges": 253.5,
}


def _parse_yes_no(val: Any) -> int:
    if isinstance(val, (int, float, np.integer, np.floating)):
        return int(float(val) > 0)
    s = str(val).strip().lower()
    return 1 if s in {"yes", "1", "true", "y"} else 0


class TelcoChurnEngine:
    """Holds dataset, fitted models, evaluation artifacts, and inference methods."""

    def __init__(self) -> None:
        if DATA_FILE.exists():
            raw = pd.read_csv(DATA_FILE)
        else:
            raw = pd.read_csv(FALLBACK_DATA_URL)
            raw.to_csv(DATA_FILE, index=False)

        raw["TotalCharges"] = pd.to_numeric(raw["TotalCharges"], errors="coerce").fillna(0.0)
        self.raw = raw

        df = raw.drop(columns=["customerID"]).copy()
        df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
        for col in YES_NO_COLS:
            df[col] = df[col].map({"Yes": 1, "No": 0})
        df["gender"] = (df["gender"] == "Male").astype(int)
        df = pd.get_dummies(df, drop_first=True, dtype=int)

        self.X = df.drop(columns=["Churn"])
        self.y = df["Churn"]
        self.feature_columns = list(self.X.columns)

        self.X_tr, self.X_te, self.y_tr, self.y_te = train_test_split(
            self.X, self.y, test_size=0.2, stratify=self.y, random_state=42
        )

        self.scaler = StandardScaler().fit(self.X_tr[NUMERIC_COLS])
        self.X_tr_s = self.X_tr.copy()
        self.X_te_s = self.X_te.copy()
        self.X_tr_s[NUMERIC_COLS] = self.scaler.transform(self.X_tr[NUMERIC_COLS])
        self.X_te_s[NUMERIC_COLS] = self.scaler.transform(self.X_te[NUMERIC_COLS])

        self.models: dict[tuple[str, str], Any] = {}
        self.metrics_rows: list[dict[str, Any]] = []
        self.confusion_matrices: dict[str, list[list[int]]] = {}

        always_no = np.zeros(len(self.y_te), dtype=int)
        self.metrics_rows.append(
            {
                "model": "Always predict 'No'",
                "setting": "-",
                "accuracy": round(float(accuracy_score(self.y_te, always_no)), 3),
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
            }
        )

        configs = [
            ("Logistic Regression", False, "Before", "lr-before"),
            ("Logistic Regression", True, "After (balanced)", "lr-after"),
            ("Decision Tree", False, "Before", "dt-before"),
            ("Decision Tree", True, "After (balanced)", "dt-after"),
        ]
        for name, balanced, tag, cm_key in configs:
            cw = "balanced" if balanced else None
            if name == "Logistic Regression":
                estimator = LogisticRegression(max_iter=1000, class_weight=cw)
                tr_x, te_x = self.X_tr_s, self.X_te_s
            else:
                estimator = DecisionTreeClassifier(
                    max_depth=4, min_samples_leaf=50, class_weight=cw, random_state=42
                )
                tr_x, te_x = self.X_tr, self.X_te

            estimator.fit(tr_x, self.y_tr)
            pred = estimator.predict(te_x)
            self.models[(name, tag)] = estimator
            self.metrics_rows.append(
                {
                    "model": name,
                    "setting": tag,
                    "accuracy": round(float(accuracy_score(self.y_te, pred)), 3),
                    "precision": round(float(precision_score(self.y_te, pred)), 3),
                    "recall": round(float(recall_score(self.y_te, pred)), 3),
                    "f1": round(float(f1_score(self.y_te, pred)), 3),
                }
            )
            self.confusion_matrices[cm_key] = confusion_matrix(self.y_te, pred).tolist()

        self.lr_before = self.models[("Logistic Regression", "Before")]
        self.lr_balanced = self.models[("Logistic Regression", "After (balanced)")]
        self.dt_before = self.models[("Decision Tree", "Before")]
        self.dt_balanced = self.models[("Decision Tree", "After (balanced)")]

        # Precompute test-set explorer records
        self.test_records = self._build_test_explorer()
        self.overview_payload = self._build_overview_payload()

    def _build_test_explorer(self) -> list[dict[str, Any]]:
        probs = self.lr_balanced.predict_proba(self.X_te_s)[:, 1]
        lr_preds = self.lr_balanced.predict(self.X_te_s)
        dt_preds = self.dt_balanced.predict(self.X_te)

        records: list[dict[str, Any]] = []
        for idx, row_idx in enumerate(self.X_te.index):
            raw_row = self.raw.loc[row_idx]
            prob = float(probs[idx])
            records.append(
                {
                    "customerID": str(raw_row["customerID"]),
                    "actualChurn": str(raw_row["Churn"]),
                    "lrProbability": round(prob * 100, 1),
                    "lrPredicted": "Yes" if int(lr_preds[idx]) == 1 else "No",
                    "dtPredicted": "Yes" if int(dt_preds[idx]) == 1 else "No",
                    "riskTier": self._risk_tier(prob),
                    "features": {
                        "gender": str(raw_row["gender"]),
                        "SeniorCitizen": int(raw_row["SeniorCitizen"]),
                        "Partner": str(raw_row["Partner"]),
                        "Dependents": str(raw_row["Dependents"]),
                        "tenure": int(raw_row["tenure"]),
                        "PhoneService": str(raw_row["PhoneService"]),
                        "MultipleLines": str(raw_row["MultipleLines"]),
                        "InternetService": str(raw_row["InternetService"]),
                        "OnlineSecurity": str(raw_row["OnlineSecurity"]),
                        "OnlineBackup": str(raw_row["OnlineBackup"]),
                        "DeviceProtection": str(raw_row["DeviceProtection"]),
                        "TechSupport": str(raw_row["TechSupport"]),
                        "StreamingTV": str(raw_row["StreamingTV"]),
                        "StreamingMovies": str(raw_row["StreamingMovies"]),
                        "Contract": str(raw_row["Contract"]),
                        "PaperlessBilling": str(raw_row["PaperlessBilling"]),
                        "PaymentMethod": str(raw_row["PaymentMethod"]),
                        "MonthlyCharges": round(float(raw_row["MonthlyCharges"]), 2),
                        "TotalCharges": round(float(raw_row["TotalCharges"]), 2),
                    },
                }
            )
        return records

    def _build_overview_payload(self) -> dict[str, Any]:
        coef_series = pd.Series(self.lr_balanced.coef_[0], index=self.feature_columns).sort_values()
        top_coef = pd.concat([coef_series.head(7), coef_series.tail(7)])
        coefficients = [
            {
                "feature": feat,
                "label": FEATURE_LABELS.get(feat, feat),
                "coefficient": round(float(val), 4),
            }
            for feat, val in top_coef.items()
        ]

        raw = self.raw.copy()
        raw["ChurnFlag"] = (raw["Churn"] == "Yes").astype(int)
        raw["Tenure band"] = pd.cut(
            raw["tenure"],
            [-1, 6, 12, 24, 48, 72],
            labels=["0-6 mo", "7-12 mo", "13-24 mo", "25-48 mo", "49-72 mo"],
        )
        raw["Charge band"] = pd.cut(
            raw["MonthlyCharges"],
            [0, 35, 70, 90, 120],
            labels=["<$35", "$35-70", "$70-90", "$90+"],
        )

        def group_rates(col: str, order: list[str] | None = None) -> list[dict[str, Any]]:
            grouped = raw.groupby(col, observed=True).agg(
                churnRate=("ChurnFlag", "mean"),
                count=("ChurnFlag", "size"),
            )
            if order is not None:
                grouped = grouped.reindex(order).dropna()
            return [
                {
                    "label": str(idx),
                    "churnRate": round(float(row["churnRate"]) * 100, 1),
                    "count": int(row["count"]),
                }
                for idx, row in grouped.iterrows()
            ]

        return {
            "dataset": {
                "totalCustomers": int(len(self.raw)),
                "trainSize": int(len(self.X_tr)),
                "testSize": int(len(self.X_te)),
                "featureCount": int(len(self.feature_columns)),
                "churnCount": int((self.y == 1).sum()),
                "stayCount": int((self.y == 0).sum()),
                "churnRate": round(float(self.y.mean()) * 100, 1),
                "blankTotalCharges": int(
                    (pd.to_numeric(pd.read_csv(DATA_FILE)["TotalCharges"], errors="coerce").isna()).sum()
                ),
            },
            "metrics": self.metrics_rows,
            "confusionMatrices": self.confusion_matrices,
            "coefficients": coefficients,
            "treeText": export_text(self.dt_balanced, feature_names=self.feature_columns),
            "segments": {
                "contract": group_rates("Contract", ["Month-to-month", "One year", "Two year"]),
                "tenure": group_rates(
                    "Tenure band", ["0-6 mo", "7-12 mo", "13-24 mo", "25-48 mo", "49-72 mo"]
                ),
                "charges": group_rates("Charge band", ["<$35", "$35-70", "$70-90", "$90+"]),
                "techSupport": group_rates("TechSupport", ["No", "Yes", "No internet service"]),
                "internetService": group_rates("InternetService", ["Fiber optic", "DSL", "No"]),
                "paymentMethod": group_rates("PaymentMethod"),
            },
        }

    @staticmethod
    def _risk_tier(prob: float) -> str:
        if prob >= 0.65:
            return "High Risk"
        if prob >= 0.40:
            return "Moderate Risk"
        return "Low Risk"

    def encode_dataframe(self, input_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Normalize raw customer fields and produce raw-encoded + scaled feature matrices."""
        df = input_df.copy()

        # Fill missing columns from DEFAULT_CUSTOMER so partial payloads still work cleanly
        for key, default_val in DEFAULT_CUSTOMER.items():
            if key not in df.columns:
                df[key] = default_val

        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
        df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce").fillna(
            DEFAULT_CUSTOMER["MonthlyCharges"]
        )
        df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce").fillna(0).clip(lower=0)
        df["SeniorCitizen"] = df["SeniorCitizen"].apply(_parse_yes_no)
        df["gender"] = df["gender"].apply(
            lambda v: 1 if str(v).strip().lower() in {"male", "1", "m"} else 0
        )

        for col in YES_NO_COLS:
            df[col] = df[col].apply(_parse_yes_no)

        # Synchronize no-internet-service dependent fields if InternetService == "No"
        no_net = df["InternetService"].astype(str).str.strip().str.lower() == "no"
        internet_addons = [
            "OnlineSecurity",
            "OnlineBackup",
            "DeviceProtection",
            "TechSupport",
            "StreamingTV",
            "StreamingMovies",
        ]
        for col in internet_addons:
            df.loc[no_net, col] = "No internet service"

        no_phone = df["PhoneService"] == 0
        df.loc[no_phone, "MultipleLines"] = "No phone service"

        keep_cols = ["gender", "SeniorCitizen", *YES_NO_COLS, *NUMERIC_COLS, *MULTI_CAT_COLS]
        df = df[keep_cols]
        dummies = pd.get_dummies(df, columns=MULTI_CAT_COLS, drop_first=False, dtype=int)
        X_raw = dummies.reindex(columns=self.feature_columns, fill_value=0)

        X_scaled = X_raw.copy()
        X_scaled[NUMERIC_COLS] = self.scaler.transform(X_raw[NUMERIC_COLS])
        return X_raw, X_scaled

    def _explain_tree_path(self, x_raw_df: pd.DataFrame) -> list[dict[str, Any]]:
        tree = self.dt_balanced.tree_
        node_indicator = self.dt_balanced.decision_path(x_raw_df)
        node_index = node_indicator.indices[node_indicator.indptr[0] : node_indicator.indptr[1]]
        x_raw_row = x_raw_df.iloc[0].to_numpy(dtype=float)

        steps: list[dict[str, Any]] = []
        for pos, node_id in enumerate(node_index):
            if pos == len(node_index) - 1:
                counts = tree.value[node_id][0]
                total = float(counts.sum())
                churn_rate = float(counts[1] / total) if total > 0 else 0.0
                steps.append(
                    {
                        "type": "leaf",
                        "prediction": "Churn" if churn_rate >= 0.5 else "Stay",
                        "leafChurnShare": round(churn_rate * 100, 1),
                        "samples": int(tree.n_node_samples[node_id]),
                    }
                )
                break

            feat_idx = int(tree.feature[node_id])
            feat_name = self.feature_columns[feat_idx]
            threshold = float(tree.threshold[node_id])
            val = float(x_raw_row[feat_idx])
            went_left = val <= threshold

            if feat_name in NUMERIC_COLS:
                unit = "months" if feat_name == "tenure" else "$"
                op = "<=" if went_left else ">"
                rule_text = f"{FEATURE_LABELS.get(feat_name, feat_name)} {op} {threshold:.2f}"
                actual_text = (
                    f"{int(val)} {unit}" if feat_name == "tenure" else f"${val:.2f}"
                )
            else:
                state = "No" if went_left else "Yes"
                rule_text = f"{FEATURE_LABELS.get(feat_name, feat_name)} = {state}"
                actual_text = "Yes" if val > 0.5 else "No"

            steps.append(
                {
                    "type": "split",
                    "feature": feat_name,
                    "rule": rule_text,
                    "actual": actual_text,
                }
            )
        return steps

    def _recommendations(self, customer: dict[str, Any], prob: float) -> list[dict[str, str]]:
        recs: list[dict[str, str]] = []
        contract = str(customer.get("Contract", ""))
        internet = str(customer.get("InternetService", ""))
        tech_support = str(customer.get("TechSupport", ""))
        online_sec = str(customer.get("OnlineSecurity", ""))
        payment = str(customer.get("PaymentMethod", ""))
        tenure = float(customer.get("tenure", 0))
        monthly = float(customer.get("MonthlyCharges", 0))

        if contract == "Month-to-month":
            recs.append(
                {
                    "title": "Offer 1-Year / 2-Year Contract Upgrade",
                    "detail": "Month-to-month customers churn at 42.7% vs. 11.3% (1-yr) and 2.8% (2-yr). Pitch a 10–15% loyalty discount for locking in an annual plan.",
                    "priority": "high",
                }
            )
        if internet == "Fiber optic" and tech_support == "No":
            recs.append(
                {
                    "title": "Bundle Free Tech Support Trial",
                    "detail": "Fiber customers without Tech Support show elevated churn (41.6% overall without support). Include 2–3 months of complimentary priority support.",
                    "priority": "high",
                }
            )
        if tenure <= 6:
            recs.append(
                {
                    "title": "Early-Tenure Onboarding Check-In",
                    "detail": "Customers in months 0–6 have the highest churn rate (52.9%). Trigger a proactive onboarding call and billing clarity check.",
                    "priority": "high",
                }
            )
        if internet != "No" and online_sec == "No":
            recs.append(
                {
                    "title": "Add Online Security Bundle",
                    "detail": "Security add-ons strengthen stickiness and reduce churn risk in Logistic Regression.",
                    "priority": "medium",
                }
            )
        if payment == "Electronic check":
            recs.append(
                {
                    "title": "Incentivize Auto-Pay Migration",
                    "detail": "Electronic check correlates with higher churn. Offer a one-time $10 bill credit for switching to automatic card or bank transfer.",
                    "priority": "medium",
                }
            )
        if monthly >= 70 and prob >= 0.40:
            recs.append(
                {
                    "title": "Targeted Bill-Relief Credit",
                    "detail": "Monthly charges >= $70 carry 32.8%–37.8% churn. With ~50% balanced precision, cap incentives below expected LTV loss.",
                    "priority": "medium",
                }
            )
        if not recs:
            recs.append(
                {
                    "title": "No Immediate Intervention Needed",
                    "detail": "Customer profile shows strong retention signals. Keep on standard loyalty communications without discounting margin.",
                    "priority": "low",
                }
            )
        return recs

    def predict_single(self, payload: dict[str, Any]) -> dict[str, Any]:
        merged = {**DEFAULT_CUSTOMER, **payload}
        row_df = pd.DataFrame([merged])
        X_raw, X_scaled = self.encode_dataframe(row_df)

        lr_bal_prob = float(self.lr_balanced.predict_proba(X_scaled)[0, 1])
        lr_bal_pred = int(self.lr_balanced.predict(X_scaled)[0])

        lr_unb_prob = float(self.lr_before.predict_proba(X_scaled)[0, 1])
        lr_unb_pred = int(self.lr_before.predict(X_scaled)[0])

        dt_bal_prob = float(self.dt_balanced.predict_proba(X_raw)[0, 1])
        dt_bal_pred = int(self.dt_balanced.predict(X_raw)[0])

        dt_unb_prob = float(self.dt_before.predict_proba(X_raw)[0, 1])
        dt_unb_pred = int(self.dt_before.predict(X_raw)[0])

        # Compute per-feature log-odds contribution for this customer
        scaled_vals = X_scaled.iloc[0].to_numpy(dtype=float)
        raw_vals = X_raw.iloc[0].to_numpy(dtype=float)
        coefs = self.lr_balanced.coef_[0]
        contributions = []
        for idx, feat in enumerate(self.feature_columns):
            if feat not in NUMERIC_COLS and raw_vals[idx] == 0:
                continue
            contrib = float(coefs[idx] * scaled_vals[idx])
            contributions.append(
                {
                    "feature": feat,
                    "label": FEATURE_LABELS.get(feat, feat),
                    "contribution": round(contrib, 3),
                    "direction": "risk" if contrib >= 0 else "retain",
                }
            )
        contributions.sort(key=lambda item: abs(item["contribution"]), reverse=True)

        return {
            "riskTier": self._risk_tier(lr_bal_prob),
            "lrBalanced": {
                "probability": round(lr_bal_prob * 100, 1),
                "prediction": "Churn" if lr_bal_pred == 1 else "Stay",
            },
            "lrUnbalanced": {
                "probability": round(lr_unb_prob * 100, 1),
                "prediction": "Churn" if lr_unb_pred == 1 else "Stay",
            },
            "dtBalanced": {
                "probability": round(dt_bal_prob * 100, 1),
                "prediction": "Churn" if dt_bal_pred == 1 else "Stay",
                "path": self._explain_tree_path(X_raw),
            },
            "dtUnbalanced": {
                "probability": round(dt_unb_prob * 100, 1),
                "prediction": "Churn" if dt_unb_pred == 1 else "Stay",
            },
            "drivers": contributions[:10],
            "recommendations": self._recommendations(merged, lr_bal_prob),
        }

    def predict_csv(self, csv_text: str) -> dict[str, Any]:
        reader_df = pd.read_csv(io.StringIO(csv_text))
        if reader_df.empty:
            raise ValueError("Uploaded CSV contains no rows.")
        if len(reader_df) > 10000:
            raise ValueError("CSV exceeds maximum 10,000 rows per request.")

        ids = (
            reader_df["customerID"].astype(str).tolist()
            if "customerID" in reader_df.columns
            else [f"Row-{i + 1}" for i in range(len(reader_df))]
        )
        actual_churn = (
            reader_df["Churn"].astype(str).tolist()
            if "Churn" in reader_df.columns
            else None
        )

        X_raw, X_scaled = self.encode_dataframe(reader_df)
        lr_probs = self.lr_balanced.predict_proba(X_scaled)[:, 1]
        lr_preds = self.lr_balanced.predict(X_scaled)
        dt_preds = self.dt_balanced.predict(X_raw)

        rows: list[dict[str, Any]] = []
        high_cnt = mod_cnt = low_cnt = churn_flag_cnt = 0
        for i in range(len(reader_df)):
            prob = float(lr_probs[i])
            tier = self._risk_tier(prob)
            if tier == "High Risk":
                high_cnt += 1
            elif tier == "Moderate Risk":
                mod_cnt += 1
            else:
                low_cnt += 1

            lr_label = "Churn" if int(lr_preds[i]) == 1 else "Stay"
            dt_label = "Churn" if int(dt_preds[i]) == 1 else "Stay"
            if lr_label == "Churn":
                churn_flag_cnt += 1

            item = {
                "customerID": ids[i],
                "contract": str(reader_df.iloc[i].get("Contract", "N/A")),
                "tenure": int(pd.to_numeric(reader_df.iloc[i].get("tenure", 0), errors="coerce") or 0),
                "monthlyCharges": round(
                    float(pd.to_numeric(reader_df.iloc[i].get("MonthlyCharges", 0), errors="coerce") or 0),
                    2,
                ),
                "internetService": str(reader_df.iloc[i].get("InternetService", "N/A")),
                "lrProbability": round(prob * 100, 1),
                "lrPrediction": lr_label,
                "dtPrediction": dt_label,
                "riskTier": tier,
            }
            if actual_churn is not None:
                item["actualChurn"] = actual_churn[i]
            rows.append(item)

        rows.sort(key=lambda r: r["lrProbability"], reverse=True)
        return {
            "summary": {
                "totalRows": len(rows),
                "predictedChurners": churn_flag_cnt,
                "predictedChurnRate": round((churn_flag_cnt / len(rows)) * 100, 1),
                "highRisk": high_cnt,
                "moderateRisk": mod_cnt,
                "lowRisk": low_cnt,
                "avgProbability": round(float(np.mean(lr_probs)) * 100, 1),
            },
            "rows": rows,
        }

    def query_customers(
        self, search: str, filter_mode: str, limit: int, offset: int
    ) -> dict[str, Any]:
        items = self.test_records
        q = search.strip().lower()
        if q:
            items = [
                r
                for r in items
                if q in r["customerID"].lower()
                or q in r["features"]["Contract"].lower()
                or q in r["features"]["InternetService"].lower()
                or q in r["features"]["PaymentMethod"].lower()
            ]
        if filter_mode == "high_risk":
            items = [r for r in items if r["riskTier"] == "High Risk"]
        elif filter_mode == "actual_churn":
            items = [r for r in items if r["actualChurn"] == "Yes"]
        elif filter_mode == "actual_stay":
            items = [r for r in items if r["actualChurn"] == "No"]
        elif filter_mode == "caught":
            items = [r for r in items if r["actualChurn"] == "Yes" and r["lrPredicted"] == "Yes"]
        elif filter_mode == "missed":
            items = [r for r in items if r["actualChurn"] == "Yes" and r["lrPredicted"] == "No"]

        total = len(items)
        return {
            "total": total,
            "offset": offset,
            "limit": limit,
            "customers": items[offset : offset + limit],
        }

    @staticmethod
    def _serialize_tree(dt_model: DecisionTreeClassifier) -> dict[str, Any]:
        tree = dt_model.tree_
        return {
            "childrenLeft": tree.children_left.tolist(),
            "childrenRight": tree.children_right.tolist(),
            "feature": tree.feature.tolist(),
            "threshold": [round(float(x), 6) for x in tree.threshold.tolist()],
            "value": [
                [round(float(v[0]), 6), round(float(v[1]), 6)]
                for v in tree.value[:, 0, :].tolist()
            ],
            "nNodeSamples": tree.n_node_samples.tolist(),
        }

    def export_artifact(self, output_path: Path | str) -> Path:
        sample_buf = io.StringIO()
        self.raw.sample(n=25, random_state=42).to_csv(
            sample_buf, index=False, quoting=csv.QUOTE_MINIMAL
        )
        artifact = {
            "featureColumns": self.feature_columns,
            "featureLabels": FEATURE_LABELS,
            "numericCols": NUMERIC_COLS,
            "yesNoCols": YES_NO_COLS,
            "multiCatCols": MULTI_CAT_COLS,
            "defaultCustomer": DEFAULT_CUSTOMER,
            "scaler": {
                "mean": [float(x) for x in self.scaler.mean_.tolist()],
                "scale": [float(x) for x in self.scaler.scale_.tolist()],
            },
            "lrBalanced": {
                "intercept": float(self.lr_balanced.intercept_[0]),
                "coef": [float(x) for x in self.lr_balanced.coef_[0].tolist()],
            },
            "lrUnbalanced": {
                "intercept": float(self.lr_before.intercept_[0]),
                "coef": [float(x) for x in self.lr_before.coef_[0].tolist()],
            },
            "dtBalanced": self._serialize_tree(self.dt_balanced),
            "dtUnbalanced": self._serialize_tree(self.dt_before),
            "overview": self.overview_payload,
            "testRecords": self.test_records,
            "sampleCsv": sample_buf.getvalue(),
        }
        out = Path(output_path)
        out.write_text(json.dumps(artifact, separators=(",", ":")), encoding="utf-8")
        return out


ENGINE = TelcoChurnEngine()


class ChurnRequestHandler(BaseHTTPRequestHandler):
    """Serves static web files and Telco Churn ML JSON endpoints."""

    server_version = "TelcoChurnHTTP/1.0"

    def log_message(self, format: str, *args: Any) -> None:
        print(f"[{self.address_string()}] {format % args}", flush=True)

    def _send_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def do_OPTIONS(self) -> None:
        try:
            self.send_response(HTTPStatus.NO_CONTENT)
            self._send_cors_headers()
            self.end_headers()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_json(self, payload: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self._send_cors_headers()
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_file(self, file_path: Path) -> None:
        if not file_path.exists() or not file_path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return
        mime, _ = mimetypes.guess_type(str(file_path))
        content_type = mime or "application/octet-stream"
        if content_type.startswith("text/") or content_type in {
            "application/javascript",
            "application/json",
        }:
            content_type += "; charset=utf-8"

        data = file_path.read_bytes()
        try:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw_bytes = self.rfile.read(length)
        return json.loads(raw_bytes.decode("utf-8"))

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/health":
            self._send_json({"status": "ok", "rowsLoaded": len(ENGINE.raw)})
            return

        if path == "/api/overview":
            self._send_json(ENGINE.overview_payload)
            return

        if path == "/api/sample-csv":
            sample_rows = ENGINE.raw.sample(n=25, random_state=42)
            buf = io.StringIO()
            sample_rows.to_csv(buf, index=False, quoting=csv.QUOTE_MINIMAL)
            data = buf.getvalue().encode("utf-8")
            try:
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/csv; charset=utf-8")
                self.send_header(
                    "Content-Disposition", 'attachment; filename="telco_sample_25.csv"'
                )
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass
            return

        if path == "/api/customers":
            qs = parse_qs(parsed.query)
            search = qs.get("search", [""])[0]
            filter_mode = qs.get("filter", ["all"])[0]
            limit = min(100, max(1, int(qs.get("limit", ["20"])[0])))
            offset = max(0, int(qs.get("offset", ["0"])[0]))
            self._send_json(ENGINE.query_customers(search, filter_mode, limit, offset))
            return

        if path == "/":
            self._send_file(BASE_DIR / "index.html")
            return

        rel = path.lstrip("/")
        target = (BASE_DIR / rel).resolve()
        if not str(target).startswith(str(BASE_DIR.resolve())):
            self.send_error(HTTPStatus.FORBIDDEN, "Forbidden")
            return
        self._send_file(target)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        try:
            body = self._read_json_body()
        except Exception as exc:
            self._send_json({"error": f"Invalid JSON body: {exc}"}, HTTPStatus.BAD_REQUEST)
            return

        if path == "/api/predict":
            try:
                result = ENGINE.predict_single(body)
                self._send_json(result)
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        if path == "/api/predict-csv":
            csv_text = body.get("csv", "")
            if not isinstance(csv_text, str) or not csv_text.strip():
                self._send_json({"error": "CSV content is empty."}, HTTPStatus.BAD_REQUEST)
                return
            try:
                result = ENGINE.predict_csv(csv_text)
                self._send_json(result)
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        self._send_json({"error": "Endpoint not found"}, HTTPStatus.NOT_FOUND)


handler = ChurnRequestHandler


class ThreadingHTTPServerV6(ThreadingHTTPServer):
    address_family = socket.AF_INET6


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Telco Churn Prediction web app")
    parser.add_argument("--host", default="127.0.0.1", help="Primary IPv4 bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=4173, help="Bind port (default: 4173)")
    args = parser.parse_args()

    servers: list[ThreadingHTTPServer] = []
    httpd_v4 = ThreadingHTTPServer((args.host, args.port), ChurnRequestHandler)
    httpd_v4.daemon_threads = True
    servers.append(httpd_v4)

    # Also bind ::1 when binding loopback so http://localhost:PORT works on Windows IPv6-first resolution
    if args.host == "127.0.0.1":
        try:
            httpd_v6 = ThreadingHTTPServerV6(("::1", args.port), ChurnRequestHandler)
            httpd_v6.daemon_threads = True
            servers.append(httpd_v6)
            threading.Thread(target=httpd_v6.serve_forever, daemon=True).start()
        except OSError:
            pass

    print(
        f"Telco Churn Web App running at http://localhost:{args.port}/ "
        f"and http://{args.host}:{args.port}/ "
        f"({len(ENGINE.raw)} customers, {len(ENGINE.feature_columns)} encoded features)",
        flush=True,
    )
    try:
        httpd_v4.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for srv in servers:
            srv.server_close()


if __name__ == "__main__":
    main()
