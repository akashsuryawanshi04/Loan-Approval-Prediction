"""
preprocess.py
Data cleaning and feature engineering for the Loan Approval dataset.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler


# ─────────────────────────────────────────────
# Column name map  (raw → clean)
# ─────────────────────────────────────────────
RENAME_MAP = {
    "loan_id": "loan_id",
    " no_of_dependents": "no_of_dependents",
    " education": "education",
    " self_employed": "self_employed",
    " income_annum": "income_annum",
    " loan_amount": "loan_amount",
    " loan_term": "loan_term",
    " cibil_score": "cibil_score",
    " residential_assets_value": "residential_assets_value",
    " commercial_assets_value": "commercial_assets_value",
    " luxury_assets_value": "luxury_assets_value",
    " bank_asset_value": "bank_asset_value",
    " loan_status": "loan_status",
}

FEATURE_COLS = [
    "no_of_dependents",
    "education",
    "self_employed",
    "income_annum",
    "loan_amount",
    "loan_term",
    "cibil_score",
    "residential_assets_value",
    "commercial_assets_value",
    "luxury_assets_value",
    "bank_asset_value",
    # engineered
    "loan_to_income_ratio",
    "total_assets",
    "asset_to_loan_ratio",
    "cibil_band",
]

TARGET_COL = "loan_status"


def load_raw(path: str) -> pd.DataFrame:
    """Load CSV and normalise column names."""
    df = pd.read_csv(path)
    df = df.rename(columns=RENAME_MAP)
    df.columns = df.columns.str.strip()
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicates, handle nulls, strip strings."""
    df = df.drop_duplicates()
    df = df.dropna()
    for col in df.select_dtypes("object").columns:
        df[col] = df[col].str.strip()
    return df.reset_index(drop=True)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create derived features that improve model signal."""
    df = df.copy()

    # Ratio of loan to annual income
    df["loan_to_income_ratio"] = df["loan_amount"] / (df["income_annum"] + 1)

    # Total asset wealth
    df["total_assets"] = (
        df["residential_assets_value"]
        + df["commercial_assets_value"]
        + df["luxury_assets_value"]
        + df["bank_asset_value"]
    )

    # Asset-to-loan coverage ratio
    df["asset_to_loan_ratio"] = df["total_assets"] / (df["loan_amount"] + 1)

    # CIBIL score band (ordinal)
    bins = [0, 500, 600, 700, 750, 900]
    labels = [0, 1, 2, 3, 4]
    df["cibil_band"] = pd.cut(
        df["cibil_score"], bins=bins, labels=labels, right=True
    ).astype(float)

    return df


def encode_and_scale(
    df: pd.DataFrame,
    fit: bool = True,
    le_education=None,
    le_self_employed=None,
    le_target=None,
    scaler=None,
):
    """
    Label-encode categoricals, standard-scale numerics.

    Parameters
    ----------
    df : cleaned + feature-engineered DataFrame
    fit : True when building on training data; False for inference
    le_* : pre-fitted encoders (used when fit=False)
    scaler : pre-fitted StandardScaler (used when fit=False)

    Returns
    -------
    X : feature matrix (pd.DataFrame)
    y : target series (pd.Series) or None if absent
    encoders_and_scaler : dict with fitted objects
    """
    df = df.copy()

    # ── Encode categoricals ──────────────────
    if fit:
        le_education = LabelEncoder()
        le_self_employed = LabelEncoder()
        le_target = LabelEncoder()

    df["education"] = le_education.fit_transform(df["education"]) if fit else le_education.transform(df["education"])
    df["self_employed"] = le_self_employed.fit_transform(df["self_employed"]) if fit else le_self_employed.transform(df["self_employed"])

    # ── Target ──────────────────────────────
    y = None
    if TARGET_COL in df.columns:
        y = le_target.fit_transform(df[TARGET_COL]) if fit else le_target.transform(df[TARGET_COL])
        y = pd.Series(y, name=TARGET_COL)

    # ── Features ────────────────────────────
    X = df[[c for c in FEATURE_COLS if c in df.columns]].copy()

    # ── Scale ───────────────────────────────
    if fit:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
    else:
        X_scaled = scaler.transform(X)

    X = pd.DataFrame(X_scaled, columns=X.columns)

    artifacts = {
        "le_education": le_education,
        "le_self_employed": le_self_employed,
        "le_target": le_target,
        "scaler": scaler,
    }

    return X, y, artifacts


def full_pipeline(path: str):
    """One-shot: load → clean → engineer → encode → scale."""
    df = load_raw(path)
    df = clean(df)
    df = engineer_features(df)
    X, y, artifacts = encode_and_scale(df, fit=True)
    return X, y, artifacts, df
