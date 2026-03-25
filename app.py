"""
app.py  —  Loan Approval Prediction — Streamlit UI
Run: streamlit run app.py
"""

import os
import sys
import json
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import joblib
import streamlit as st

# ── Path setup ─────────────────────────────────────────────────────────────
ROOT = os.path.dirname(__file__)
sys.path.insert(0, ROOT)
from src.preprocess import load_raw, clean, engineer_features

DATA_PATH  = os.path.join(ROOT, "data",   "loan_approval_dataset.csv")
MODEL_DIR  = os.path.join(ROOT, "models")
ASSET_DIR  = os.path.join(ROOT, "assets")

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Loan Approval Predictor",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Global ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* ── Top banner ── */
.top-banner {
    background: linear-gradient(135deg, #4361ee 0%, #3a0ca3 100%);
    padding: 2.2rem 2rem 1.8rem;
    border-radius: 16px;
    margin-bottom: 1.6rem;
    color: white;
}
.top-banner h1 { margin: 0; font-size: 2.2rem; font-weight: 700; }
.top-banner p  { margin: 0.3rem 0 0; font-size: 1.05rem; opacity: 0.88; }

/* ── Metric card ── */
.metric-card {
    background: white;
    border-radius: 14px;
    padding: 1.2rem 1.4rem;
    text-align: center;
    box-shadow: 0 2px 14px rgba(67,97,238,.10);
    border-top: 4px solid #4361ee;
    margin-bottom: 0.6rem;
}
.metric-card .value { font-size: 2rem; font-weight: 700; color: #4361ee; }
.metric-card .label { font-size: 0.82rem; color: #6c757d; margin-top: 0.2rem; }

/* ── Result boxes ── */
.result-approved {
    background: linear-gradient(135deg, #06d6a0, #118ab2);
    color: white; border-radius: 16px; padding: 1.8rem 2rem;
    text-align: center; font-size: 1.5rem; font-weight: 700;
    box-shadow: 0 4px 20px rgba(6,214,160,.30);
}
.result-rejected {
    background: linear-gradient(135deg, #ef233c, #b5179e);
    color: white; border-radius: 16px; padding: 1.8rem 2rem;
    text-align: center; font-size: 1.5rem; font-weight: 700;
    box-shadow: 0 4px 20px rgba(239,35,60,.30);
}

/* ── Section header ── */
.section-header {
    font-size: 1.25rem; font-weight: 600;
    color: #212529; margin: 1.2rem 0 0.6rem;
    border-left: 4px solid #4361ee;
    padding-left: 0.7rem;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] { background: #f0f2ff; }

/* ── Tab styling ── */
.stTabs [data-baseweb="tab"] { font-weight: 500; font-size: 0.95rem; }

/* ── Gauge bar ── */
.gauge-wrap { margin: 0.6rem 0; }
.gauge-bar-bg {
    background: #e9ecef; border-radius: 50px;
    height: 22px; width: 100%; overflow: hidden;
}
.gauge-bar-fill {
    height: 100%; border-radius: 50px;
    transition: width 0.5s ease;
}
.gauge-label { font-size: 0.82rem; color: #6c757d; margin-bottom: 0.2rem; }
</style>
""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════
# Helper: load model artefacts (cached)
# ════════════════════════════════════════════════════════
@st.cache_resource
def load_model():
    model          = joblib.load(os.path.join(MODEL_DIR, "logistic_model.pkl"))
    le_education   = joblib.load(os.path.join(MODEL_DIR, "le_education.pkl"))
    le_self_emp    = joblib.load(os.path.join(MODEL_DIR, "le_self_employed.pkl"))
    le_target      = joblib.load(os.path.join(MODEL_DIR, "le_target.pkl"))
    scaler         = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
    with open(os.path.join(MODEL_DIR, "metrics.json")) as f:
        metrics = json.load(f)
    coef_df = pd.read_csv(os.path.join(MODEL_DIR, "feature_importance.csv"))
    return model, le_education, le_self_emp, le_target, scaler, metrics, coef_df


@st.cache_data
def load_data():
    df = load_raw(DATA_PATH)
    df = clean(df)
    df = engineer_features(df)
    return df


def gauge_html(label, value, max_val, color):
    pct = min(value / max_val, 1.0) * 100
    return f"""
    <div class="gauge-wrap">
        <div class="gauge-label">{label}: <b>{value:,.0f}</b></div>
        <div class="gauge-bar-bg">
            <div class="gauge-bar-fill"
                 style="width:{pct:.1f}%; background:{color};"></div>
        </div>
    </div>
    """


FEATURE_COLS = [
    "no_of_dependents", "education", "self_employed",
    "income_annum", "loan_amount", "loan_term", "cibil_score",
    "residential_assets_value", "commercial_assets_value",
    "luxury_assets_value", "bank_asset_value",
    "loan_to_income_ratio", "total_assets", "asset_to_loan_ratio", "cibil_band",
]


def predict(input_dict, model, le_edu, le_se, le_target, scaler):
    df = pd.DataFrame([input_dict])
    df = engineer_features(df)
    df["education"]    = le_edu.transform(df["education"])
    df["self_employed"] = le_se.transform(df["self_employed"])
    X = df[[c for c in FEATURE_COLS if c in df.columns]]
    X_scaled = scaler.transform(X)
    proba = model.predict_proba(X_scaled)[0]
    pred  = model.predict(X_scaled)[0]
    label = le_target.inverse_transform([pred])[0]
    approved_idx = list(le_target.classes_).index("Approved")
    return label, proba[approved_idx], max(proba)


# ════════════════════════════════════════════════════════
# SIDEBAR
# ════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🏦 Loan Predictor")
    st.markdown("---")
    st.markdown("**Navigation**")
    page = st.radio("", ["🔮 Predict", "📊 EDA Dashboard", "📈 Model Performance"], label_visibility="collapsed")
    st.markdown("---")
    st.markdown("**About this App**")
    st.info("Built with **Logistic Regression** on 4,269 loan records.\n\nModel AUC: **0.9753**")
    st.markdown("---")
    st.caption("📁 [GitHub](https://github.com/) • Made by a Data Science student")


# ════════════════════════════════════════════════════════
# Load artefacts
# ════════════════════════════════════════════════════════
model, le_edu, le_se, le_target, scaler, metrics, coef_df = load_model()
df = load_data()


# ════════════════════════════════════════════════════════
# PAGE 1 — PREDICT
# ════════════════════════════════════════════════════════
if page == "🔮 Predict":
    st.markdown("""
    <div class="top-banner">
        <h1>🏦 Loan Approval Prediction</h1>
        <p>Enter applicant details below and get an instant prediction powered by Machine Learning</p>
    </div>
    """, unsafe_allow_html=True)

    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown('<div class="section-header">👤 Personal Info</div>', unsafe_allow_html=True)
            education     = st.selectbox("Education Level", ["Graduate", "Not Graduate"])
            self_employed = st.selectbox("Self Employed?",  ["No", "Yes"])
            dependents    = st.slider("No. of Dependents", 0, 5, 2)

        with col2:
            st.markdown('<div class="section-header">💰 Financial Details</div>', unsafe_allow_html=True)
            income_annum = st.number_input("Annual Income (₹)", 100_000, 10_000_000, 5_000_000, step=100_000,
                                           format="%d")
            loan_amount  = st.number_input("Loan Amount (₹)", 100_000, 40_000_000, 10_000_000, step=100_000,
                                           format="%d")
            loan_term    = st.selectbox("Loan Term (years)", [2, 4, 6, 8, 10, 12, 16, 20])
            cibil_score  = st.slider("CIBIL Score", 300, 900, 700)

        with col3:
            st.markdown('<div class="section-header">🏠 Asset Details</div>', unsafe_allow_html=True)
            residential = st.number_input("Residential Assets (₹)",  0, 30_000_000, 5_000_000, step=100_000, format="%d")
            commercial  = st.number_input("Commercial Assets (₹)",   0, 30_000_000, 2_000_000, step=100_000, format="%d")
            luxury      = st.number_input("Luxury Assets (₹)",       0, 40_000_000, 3_000_000, step=100_000, format="%d")
            bank_asset  = st.number_input("Bank Assets (₹)",         0, 15_000_000, 1_000_000, step=100_000, format="%d")

        submitted = st.form_submit_button("🔮 Predict Loan Status", use_container_width=True, type="primary")

    if submitted:
        input_dict = {
            "no_of_dependents"        : dependents,
            "education"               : education,
            "self_employed"           : self_employed,
            "income_annum"            : income_annum,
            "loan_amount"             : loan_amount,
            "loan_term"               : loan_term,
            "cibil_score"             : cibil_score,
            "residential_assets_value": residential,
            "commercial_assets_value" : commercial,
            "luxury_assets_value"     : luxury,
            "bank_asset_value"        : bank_asset,
        }

        label, prob_approved, confidence = predict(input_dict, model, le_edu, le_se, le_target, scaler)

        st.markdown("---")
        res_col, detail_col = st.columns([1, 1.6])

        with res_col:
            if label == "Approved":
                st.markdown(f"""
                <div class="result-approved">
                    ✅ APPROVED<br>
                    <span style="font-size:1rem;font-weight:400;opacity:0.9">
                    Approval Probability: {prob_approved*100:.1f}%</span>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="result-rejected">
                    ❌ REJECTED<br>
                    <span style="font-size:1rem;font-weight:400;opacity:0.9">
                    Approval Probability: {prob_approved*100:.1f}%</span>
                </div>""", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            # Probability gauge
            color = "#06d6a0" if label == "Approved" else "#ef233c"
            pct   = prob_approved * 100
            st.markdown(f"""
            <div class="gauge-wrap">
                <div class="gauge-label">Approval Probability: <b>{pct:.1f}%</b></div>
                <div class="gauge-bar-bg">
                    <div class="gauge-bar-fill" style="width:{pct:.1f}%; background:{color};"></div>
                </div>
            </div>""", unsafe_allow_html=True)

        with detail_col:
            st.markdown("**📋 Application Summary**")
            total_assets = residential + commercial + luxury + bank_asset
            lti = loan_amount / (income_annum + 1)
            atl = total_assets / (loan_amount + 1)

            summary_df = pd.DataFrame({
                "Feature": [
                    "Annual Income", "Loan Amount", "Total Assets",
                    "Loan-to-Income Ratio", "Asset-to-Loan Ratio",
                    "CIBIL Score", "Loan Term (yrs)", "Dependents",
                ],
                "Value": [
                    f"₹{income_annum:,.0f}", f"₹{loan_amount:,.0f}", f"₹{total_assets:,.0f}",
                    f"{lti:.2f}x",  f"{atl:.2f}x",
                    str(cibil_score), str(loan_term), str(dependents),
                ],
            })
            st.dataframe(summary_df, use_container_width=True, hide_index=True)

            # CIBIL rating
            cibil_rating = (
                "🔴 Poor"      if cibil_score < 500 else
                "🟠 Fair"      if cibil_score < 600 else
                "🟡 Good"      if cibil_score < 700 else
                "🟢 Very Good" if cibil_score < 750 else
                "⭐ Excellent"
            )
            st.info(f"**CIBIL Rating:** {cibil_rating}  |  **Confidence:** {confidence*100:.1f}%")


# ════════════════════════════════════════════════════════
# PAGE 2 — EDA DASHBOARD
# ════════════════════════════════════════════════════════
elif page == "📊 EDA Dashboard":
    st.markdown("""
    <div class="top-banner">
        <h1>📊 Exploratory Data Analysis</h1>
        <p>Deep-dive into the Loan Approval dataset — 4,269 records across 12 features</p>
    </div>
    """, unsafe_allow_html=True)

    # ── KPI row ──────────────────────────────────────────────
    k1, k2, k3, k4 = st.columns(4)
    total    = len(df)
    approved = (df["loan_status"] == "Approved").sum()
    rejected = total - approved
    avg_cibil = df["cibil_score"].mean()

    for col, label, val in zip(
        [k1, k2, k3, k4],
        ["Total Applications", "✅ Approved", "❌ Rejected", "Avg CIBIL Score"],
        [f"{total:,}", f"{approved:,}", f"{rejected:,}", f"{avg_cibil:.0f}"],
    ):
        col.markdown(f"""
        <div class="metric-card">
            <div class="value">{val}</div>
            <div class="label">{label}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")

    tab1, tab2, tab3, tab4 = st.tabs(
        ["📌 Overview", "🔢 Distributions", "🔗 Correlations", "🛠 Engineered Features"]
    )

    with tab1:
        c1, c2 = st.columns(2)

        # Target distribution
        with c1:
            fig, ax = plt.subplots(figsize=(6, 4))
            vc = df["loan_status"].value_counts()
            colors = ["#4361ee", "#ef233c"]
            bars = ax.bar(vc.index, vc.values, color=colors, edgecolor="white", width=0.45)
            for bar, v in zip(bars, vc.values):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 15,
                        f"{v}\n({v/total*100:.1f}%)", ha="center", fontsize=10, fontweight="bold")
            ax.set_title("Loan Status Distribution", fontweight="bold", fontsize=13)
            ax.set_ylabel("Count")
            sns.despine()
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close()

        # Categorical breakdown
        with c2:
            fig, axes = plt.subplots(1, 2, figsize=(8, 4))
            for ax, col in zip(axes, ["education", "self_employed"]):
                ct = df.groupby([col, "loan_status"]).size().unstack(fill_value=0)
                ct.plot(kind="bar", ax=ax, color=["#4361ee","#ef233c"],
                        edgecolor="white", rot=0, width=0.5)
                ax.set_title(col.replace("_", " ").title(), fontweight="bold")
                ax.set_ylabel("Count"); ax.set_xlabel("")
                ax.legend(title="", fontsize=8)
            sns.despine()
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close()

        # CIBIL & income by status
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for ax, col, title in zip(
            axes,
            ["cibil_score", "income_annum"],
            ["CIBIL Score", "Annual Income (₹)"],
        ):
            sns.boxplot(data=df, x="loan_status", y=col,
                        palette={"Approved": "#4361ee", "Rejected": "#ef233c"},
                        ax=ax, width=0.4)
            ax.set_title(f"{title} by Loan Status", fontweight="bold")
            ax.set_xlabel(""); ax.set_ylabel(title)
        sns.despine()
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

    with tab2:
        NUM_COLS = [
            "income_annum", "loan_amount", "loan_term",
            "cibil_score", "residential_assets_value",
            "commercial_assets_value", "luxury_assets_value", "bank_asset_value",
        ]
        selected = st.selectbox("Select feature", NUM_COLS)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        # Histogram
        for status, color in zip(["Approved","Rejected"], ["#4361ee","#ef233c"]):
            axes[0].hist(df[df["loan_status"]==status][selected], bins=30,
                         alpha=0.6, color=color, label=status, edgecolor="none")
        axes[0].set_title(f"{selected.replace('_',' ').title()} — Histogram", fontweight="bold")
        axes[0].legend()
        axes[0].xaxis.set_major_formatter(
            mticker.FuncFormatter(lambda x, _: f"{x/1e6:.1f}M" if abs(x) >= 1e6 else f"{x:.0f}")
        )

        # KDE
        for status, color in zip(["Approved","Rejected"], ["#4361ee","#ef233c"]):
            subset = df[df["loan_status"]==status][selected]
            subset.plot.kde(ax=axes[1], color=color, label=status, lw=2)
        axes[1].set_title(f"{selected.replace('_',' ').title()} — KDE", fontweight="bold")
        axes[1].legend()

        sns.despine()
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

        # Descriptive stats
        st.markdown("**Descriptive Statistics by Loan Status**")
        st.dataframe(
            df.groupby("loan_status")[selected].describe().T.style.background_gradient(cmap="Blues"),
            use_container_width=True,
        )

    with tab3:
        num_df = df.select_dtypes("number").drop(columns=["loan_id"], errors="ignore")
        corr = num_df.corr()

        fig, ax = plt.subplots(figsize=(11, 8))
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
                    center=0, ax=ax, square=True, linewidths=0.5,
                    cbar_kws={"shrink": 0.8}, annot_kws={"size": 9})
        ax.set_title("Correlation Matrix", fontsize=14, fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

    with tab4:
        c1, c2 = st.columns(2)
        for col_ui, feat, title in [
            (c1, "loan_to_income_ratio", "Loan-to-Income Ratio"),
            (c2, "asset_to_loan_ratio",  "Asset-to-Loan Ratio"),
        ]:
            fig, ax = plt.subplots(figsize=(6, 4))
            for status, color in zip(["Approved","Rejected"], ["#4361ee","#ef233c"]):
                ax.hist(df[df["loan_status"]==status][feat], bins=30,
                        alpha=0.6, color=color, label=status, edgecolor="none")
            ax.set_title(title, fontweight="bold")
            ax.legend()
            sns.despine(); plt.tight_layout()
            col_ui.pyplot(fig, use_container_width=True)
            plt.close()

        # CIBIL band breakdown
        fig, ax = plt.subplots(figsize=(10, 4))
        cibil_ct = df.groupby(["cibil_band","loan_status"]).size().unstack(fill_value=0)
        cibil_ct.index = ["<500","500-600","600-700","700-750","750+"][:len(cibil_ct)]
        cibil_ct.plot(kind="bar", ax=ax, color=["#4361ee","#ef233c"],
                      edgecolor="white", rot=0, width=0.55)
        ax.set_title("Loan Outcome by CIBIL Band", fontweight="bold")
        ax.set_xlabel("CIBIL Band"); ax.set_ylabel("Count")
        ax.legend(title="Loan Status")
        sns.despine(); plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()


# ════════════════════════════════════════════════════════
# PAGE 3 — MODEL PERFORMANCE
# ════════════════════════════════════════════════════════
elif page == "📈 Model Performance":
    st.markdown("""
    <div class="top-banner">
        <h1>📈 Model Performance</h1>
        <p>Logistic Regression evaluation metrics, ROC curve, confusion matrix, and feature importance</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Metric cards ─────────────────────────────────────
    cols = st.columns(5)
    metric_info = [
        ("accuracy",  "Accuracy",  "#4361ee"),
        ("precision", "Precision", "#7209b7"),
        ("recall",    "Recall",    "#f72585"),
        ("f1_score",  "F1-Score",  "#4cc9f0"),
        ("roc_auc",   "ROC-AUC",   "#06d6a0"),
    ]
    for col, (key, label, color) in zip(cols, metric_info):
        val = metrics.get(key, 0)
        col.markdown(f"""
        <div class="metric-card" style="border-top-color:{color};">
            <div class="value" style="color:{color};">{val:.4f}</div>
            <div class="label">{label}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown(f"""
    <div style="text-align:center; color:#6c757d; font-size:0.88rem; margin:-0.4rem 0 1rem;">
        5-Fold CV AUC: <b>{metrics['cv_auc_mean']:.4f}</b> ± {metrics['cv_auc_std']:.4f}
    </div>""", unsafe_allow_html=True)

    # ── Charts row ───────────────────────────────────────
    img_col1, img_col2 = st.columns(2)

    cm_path  = os.path.join(ASSET_DIR, "confusion_matrix.png")
    roc_path = os.path.join(ASSET_DIR, "roc_curve.png")

    if os.path.exists(cm_path):
        img_col1.markdown("**Confusion Matrix**")
        img_col1.image(cm_path, use_container_width=True)

    if os.path.exists(roc_path):
        img_col2.markdown("**ROC Curve**")
        img_col2.image(roc_path, use_container_width=True)

    # ── Feature importance ───────────────────────────────
    st.markdown("---")
    st.markdown("**🔑 Feature Importance (Logistic Regression Coefficients)**")

    top_coef = coef_df.head(14)
    colors   = ["#06d6a0" if c > 0 else "#ef233c" for c in top_coef["coefficient"]]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top_coef["feature"][::-1], top_coef["coefficient"][::-1],
            color=colors[::-1], edgecolor="none")
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Coefficient Value", fontsize=12)
    ax.set_title("Feature Importance — Logistic Regression", fontsize=14, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(color="#06d6a0", label="Increases approval probability"),
        Patch(color="#ef233c", label="Decreases approval probability"),
    ], loc="lower right")
    sns.despine(); plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()

    # ── Raw data table ───────────────────────────────────
    st.markdown("---")
    with st.expander("📋 View Raw Dataset"):
        df_display = load_raw(DATA_PATH)
        df_display = clean(df_display)
        st.dataframe(df_display, use_container_width=True, height=350)
        st.caption(f"Showing all {len(df_display):,} records — {df_display.shape[1]} columns")
