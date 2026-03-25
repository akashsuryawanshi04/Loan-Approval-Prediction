"""
predict.py
Inference utilities — load saved artefacts and predict on new data.
"""

import os
import numpy as np
import pandas as pd
import joblib

from src.preprocess import engineer_features

ROOT      = os.path.dirname(os.path.dirname(__file__))
MODEL_DIR = os.path.join(ROOT, "models")


def load_artifacts():
    model        = joblib.load(os.path.join(MODEL_DIR, "logistic_model.pkl"))
    le_education = joblib.load(os.path.join(MODEL_DIR, "le_education.pkl"))
    le_self_employed = joblib.load(os.path.join(MODEL_DIR, "le_self_employed.pkl"))
    le_target    = joblib.load(os.path.join(MODEL_DIR, "le_target.pkl"))
    scaler       = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
    return model, le_education, le_self_employed, le_target, scaler


def predict_single(input_dict: dict) -> dict:
    """
    Predict loan approval for a single applicant.

    Parameters
    ----------
    input_dict : dict with keys matching raw feature names
        no_of_dependents, education, self_employed, income_annum,
        loan_amount, loan_term, cibil_score,
        residential_assets_value, commercial_assets_value,
        luxury_assets_value, bank_asset_value

    Returns
    -------
    dict with 'label' (Approved/Rejected), 'probability', and 'confidence'
    """
    model, le_education, le_self_employed, le_target, scaler = load_artifacts()

    df = pd.DataFrame([input_dict])

    # Engineer features
    df = engineer_features(df)

    # Encode
    df["education"]    = le_education.transform(df["education"])
    df["self_employed"] = le_self_employed.transform(df["self_employed"])

    FEATURE_COLS = [
        "no_of_dependents", "education", "self_employed",
        "income_annum", "loan_amount", "loan_term", "cibil_score",
        "residential_assets_value", "commercial_assets_value",
        "luxury_assets_value", "bank_asset_value",
        "loan_to_income_ratio", "total_assets", "asset_to_loan_ratio", "cibil_band",
    ]

    X = df[[c for c in FEATURE_COLS if c in df.columns]]
    X_scaled = scaler.transform(X)

    proba = model.predict_proba(X_scaled)[0]
    pred  = model.predict(X_scaled)[0]
    label = le_target.inverse_transform([pred])[0]

    approved_idx = list(le_target.classes_).index("Approved")

    return {
        "label"      : label,
        "probability": round(float(proba[approved_idx]), 4),
        "confidence" : round(float(max(proba)), 4),
    }
