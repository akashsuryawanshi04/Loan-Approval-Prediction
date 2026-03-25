"""
train.py
Train a Logistic Regression model for Loan Approval Prediction.

Run:
    python src/train.py
"""

import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report, confusion_matrix, roc_curve,
)

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.preprocess import full_pipeline

# ── Paths ──────────────────────────────────────────────────────────────────
ROOT      = os.path.dirname(os.path.dirname(__file__))
DATA_PATH = os.path.join(ROOT, "data", "loan_approval_dataset.csv")
MODEL_DIR = os.path.join(ROOT, "models")
ASSET_DIR = os.path.join(ROOT, "assets")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(ASSET_DIR, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE    = 0.20


def train():
    print("=" * 60)
    print("  LOAN APPROVAL PREDICTION — TRAINING PIPELINE")
    print("=" * 60)

    # ── 1. Load & preprocess ───────────────────────────────────────
    print("\n[1/5] Loading & preprocessing data …")
    X, y, artifacts, df_full = full_pipeline(DATA_PATH)
    print(f"      Dataset shape : {X.shape}")
    print(f"      Class balance : {dict(pd.Series(y).value_counts())}")

    # ── 2. Train / test split ─────────────────────────────────────
    print("\n[2/5] Splitting data …")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"      Train : {X_train.shape[0]} rows  |  Test : {X_test.shape[0]} rows")

    # ── 3. Train Logistic Regression ──────────────────────────────
    print("\n[3/5] Training Logistic Regression …")
    model = LogisticRegression(
        C=1.0,
        max_iter=1000,
        solver="lbfgs",
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)

    # Cross-validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")
    print(f"      5-Fold CV AUC : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # ── 4. Evaluate on test set ───────────────────────────────────
    print("\n[4/5] Evaluating on test set …")
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy" : round(accuracy_score(y_test, y_pred),  4),
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall"   : round(recall_score(y_test, y_pred),    4),
        "f1_score" : round(f1_score(y_test, y_pred),        4),
        "roc_auc"  : round(roc_auc_score(y_test, y_proba),  4),
        "cv_auc_mean": round(cv_scores.mean(), 4),
        "cv_auc_std" : round(cv_scores.std(),  4),
    }

    print(f"\n      {'Metric':<14}  {'Value':>8}")
    print("      " + "-" * 24)
    for k, v in metrics.items():
        print(f"      {k:<14}  {v:>8.4f}")

    print("\n      Classification Report:")
    le_target = artifacts["le_target"]
    labels = le_target.inverse_transform([0, 1])
    print(classification_report(y_test, y_pred, target_names=labels))

    # ── 5. Save artefacts ─────────────────────────────────────────
    print("\n[5/5] Saving artefacts …")

    joblib.dump(model,                       os.path.join(MODEL_DIR, "logistic_model.pkl"))
    joblib.dump(artifacts["le_education"],   os.path.join(MODEL_DIR, "le_education.pkl"))
    joblib.dump(artifacts["le_self_employed"],os.path.join(MODEL_DIR, "le_self_employed.pkl"))
    joblib.dump(artifacts["le_target"],      os.path.join(MODEL_DIR, "le_target.pkl"))
    joblib.dump(artifacts["scaler"],         os.path.join(MODEL_DIR, "scaler.pkl"))

    with open(os.path.join(MODEL_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    # Feature importance (coefficients)
    coef_df = pd.DataFrame({
        "feature"    : X.columns,
        "coefficient": model.coef_[0],
    }).sort_values("coefficient", key=abs, ascending=False)
    coef_df.to_csv(os.path.join(MODEL_DIR, "feature_importance.csv"), index=False)

    # ── Plots ─────────────────────────────────────────────────────
    _plot_confusion_matrix(y_test, y_pred, labels)
    _plot_roc_curve(y_test, y_proba)
    _plot_feature_importance(coef_df)

    print("\n✅  All artefacts saved to /models  and  /assets")
    print("=" * 60)
    return metrics


def _plot_confusion_matrix(y_test, y_pred, labels):
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels, ax=ax,
                linewidths=0.5, linecolor="white", annot_kws={"size": 14})
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual",    fontsize=12)
    ax.set_title("Confusion Matrix", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(ASSET_DIR, "confusion_matrix.png"), dpi=150)
    plt.close()


def _plot_roc_curve(y_test, y_proba):
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    auc = roc_auc_score(y_test, y_proba)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="#4361ee", lw=2.5, label=f"AUC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1.2)
    ax.fill_between(fpr, tpr, alpha=0.08, color="#4361ee")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate",  fontsize=12)
    ax.set_title("ROC Curve",            fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(ASSET_DIR, "roc_curve.png"), dpi=150)
    plt.close()


def _plot_feature_importance(coef_df):
    top = coef_df.head(14)
    colors = ["#ef233c" if c < 0 else "#4361ee" for c in top["coefficient"]]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top["feature"][::-1], top["coefficient"][::-1], color=colors[::-1], edgecolor="none")
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Coefficient Value", fontsize=12)
    ax.set_title("Feature Importance (Logistic Regression Coefficients)",
                 fontsize=13, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(ASSET_DIR, "feature_importance.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    train()
