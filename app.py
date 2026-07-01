import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

# ---------------------------------------------------------------------------
# Page config + theme
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="CreditIQ · Loan Approval Intelligence",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODELS_DIR = Path(__file__).parent / "models"

NAVY = "#0B1B2B"
NAVY_LIGHT = "#16293D"
AMBER = "#E8A33D"
AMBER_DIM = "#9C7333"
PAPER = "#F4EFE3"
GREEN = "#3FA66B"
RED = "#D1554A"
MUTED = "#7E8DA0"

CUSTOM_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500&family=Source+Sans+3:wght@400;500;600&display=swap');

html, body, [class*="css"] {{
    font-family: "Source Sans 3", "Segoe UI", Arial, sans-serif;
}}

.stApp {{
    background-color: {NAVY};
    color: {PAPER};
}}

section[data-testid="stSidebar"] {{
    background-color: {NAVY_LIGHT};
    border-right: 1px solid rgba(232,163,61,0.15);
}}

h1, h2, h3 {{
    font-family: 'Space Grotesk', sans-serif !important;
    color: {PAPER} !important;
    letter-spacing: -0.01em;
}}

.cw-eyebrow {{
   font-family: "IBM Plex Mono", Consolas, monospace;
    font-size: 0.72rem;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: {AMBER};
    margin-bottom: 0.2rem;
}}

.cw-hero-title {{
    font-family: "Space Grotesk", "Segoe UI", Arial, sans-serif;
    font-size: 2.6rem;
    font-weight: 700;
    color: {PAPER};
    line-height: 1.05;
    margin: 0;
}}

.cw-hero-sub {{
    color: {MUTED};
    font-size: 1.02rem;
    max-width: 640px;
    margin-top: 0.6rem;
}}

.cw-card {{
    background-color: {NAVY_LIGHT};
    border: 1px solid rgba(232,163,61,0.12);
    border-radius: 6px;
    padding: 1.25rem 1.4rem;
}}

.cw-metric-label {{
    font-family: "IBM Plex Mono", Consolas, monospace;
    font-size: 0.68rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: {MUTED};
}}

.cw-metric-value {{
    font-family: "Space Grotesk", "Segoe UI", Arial, sans-serif;
    font-size: 2.1rem;
    font-weight: 600;
    color: {PAPER};
}}

.cw-divider {{
    height: 1px;
    background: linear-gradient(90deg, {AMBER} 0%, transparent 60%);
    margin: 1.6rem 0 1.6rem 0;
    opacity: 0.5;
}}

.cw-verdict-approve {{
    border-left: 4px solid {GREEN};
    background: rgba(63,166,107,0.08);
    padding: 1.1rem 1.4rem;
    border-radius: 4px;
}}

.cw-verdict-reject {{
    border-left: 4px solid {RED};
    background: rgba(209,85,74,0.08);
    padding: 1.1rem 1.4rem;
    border-radius: 4px;
}}

.cw-verdict-title {{
    font-family: "Space Grotesk", "Segoe UI", Arial, sans-serif;
    font-size: 1.4rem;
    font-weight: 700;
}}

.cw-mono {{
    font-family: "IBM Plex Mono", Consolas, monospace;
}}

div[data-testid="stMetricValue"] {{
    font-family: "Space Grotesk", "Segoe UI", Arial, sans-serif;
}}

button[kind="primary"] {{
    background-color: {AMBER} !important;
    color: {NAVY} !important;
    border: none !important;
    font-weight: 600 !important;
}}

button[kind="primary"]:hover {{
    background-color: {AMBER_DIM} !important;
}}

.stTabs [data-baseweb="tab-list"] {{
    gap: 1.5rem;
}}

.stTabs [data-baseweb="tab"] {{
    font-family: "IBM Plex Mono", Consolas, monospace;
    font-size: 0.85rem;
    letter-spacing: 0.04em;
}}

footer {{visibility: hidden;}}
#MainMenu {{visibility: hidden;}}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

PLOTLY_TEMPLATE = dict(
    layout=go.Layout(
        paper_bgcolor=NAVY_LIGHT,
        plot_bgcolor=NAVY_LIGHT,
        font=dict(color=PAPER, family="Source Sans 3, sans-serif"),
        xaxis=dict(gridcolor="rgba(255,255,255,0.06)", zerolinecolor="rgba(255,255,255,0.1)"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.06)", zerolinecolor="rgba(255,255,255,0.1)"),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        margin=dict(t=40, b=40, l=40, r=20),
    )
)


# ---------------------------------------------------------------------------
# Load artifacts
# ---------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    all_models = joblib.load(MODELS_DIR / "all_models.pkl")
    scaler = joblib.load(MODELS_DIR / "scaler.pkl")
    num_imp = joblib.load(MODELS_DIR / "num_imputer.pkl")
    cat_imp = joblib.load(MODELS_DIR / "cat_imputer.pkl")
    ohe = joblib.load(MODELS_DIR / "onehot_encoder.pkl")
    with open(MODELS_DIR / "metadata.json") as f:
        meta = json.load(f)
    return all_models, scaler, num_imp, cat_imp, ohe, meta


@st.cache_data
def load_json(name):
    with open(MODELS_DIR / name) as f:
        return json.load(f)


all_models, scaler, num_imp, cat_imp, ohe, meta = load_artifacts()
single_split = pd.DataFrame(load_json("single_split_results.json")).set_index("Model")
cv_results = pd.DataFrame(load_json("cv_results.json")).set_index("Model")
tuning_summary = pd.DataFrame(load_json("tuning_summary.json"))
tuning_comparison = pd.DataFrame(load_json("tuning_comparison.json")).set_index("Model")
confusion_matrices = load_json("confusion_matrices.json")
viz_data = load_json("viz_data.json")

NUMERICAL_COLS = meta["numerical_col"]
OHE_COLS = meta["ohe_cols"]
EDU_MAP = meta["edu_map"]
FINAL_COLUMNS = meta["final_columns"]

# Categories pulled straight from the training data (ohe.categories_), so the
# dropdowns can never diverge from what the encoder actually knows.
CATEGORY_OPTIONS = {col: list(cats) for col, cats in zip(OHE_COLS, ohe.categories_)}

BEST_MODEL_NAME = single_split["F1"].idxmax()


def build_feature_row(form_values: dict) -> pd.DataFrame:
    """Take raw form inputs and produce the exact scaled feature row the
    models expect, replicating the notebook's preprocessing order."""
    row = {col: form_values[col] for col in meta["raw_columns"]}
    df_row = pd.DataFrame([row])

    # impute step is a no-op here since the form always supplies values,
    # but we run it for structural parity with training
    df_row[NUMERICAL_COLS] = num_imp.transform(df_row[NUMERICAL_COLS])
    cat_cols = meta["categorical_col"]
    df_row[cat_cols] = cat_imp.transform(df_row[cat_cols])

    df_row["Education_Level"] = df_row["Education_Level"].map(EDU_MAP)

    encoded = pd.DataFrame(
        ohe.transform(df_row[OHE_COLS]),
        columns=ohe.get_feature_names_out(OHE_COLS),
        index=df_row.index,
    )
    df_row = pd.concat([df_row.drop(columns=OHE_COLS), encoded], axis=1)
    df_row = df_row[FINAL_COLUMNS]

    scaled = scaler.transform(df_row)
    return scaled


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="cw-eyebrow">SecureTrust Bank · Internal Tool</div>', unsafe_allow_html=True)
    st.markdown("### CreditIQ")
    st.caption("Loan approval intelligence, built on 11 trained models with cross-validated benchmarking.")
    st.markdown("---")
    st.markdown(f"**Best model (by F1):** {BEST_MODEL_NAME}")
    st.markdown(f"**Models trained:** {len(all_models)}")
    st.markdown(f"**Training rows:** 950 (after cleaning)")
    st.markdown("---")
    st.caption("Built with scikit-learn + Streamlit · Source on GitHub")

# ---------------------------------------------------------------------------
# Hero
# ---------------------------------------------------------------------------
st.markdown('<div class="cw-eyebrow">MACHINE LEARNING · LOAN UNDERWRITING</div>', unsafe_allow_html=True)
st.markdown('<p class="cw-hero-title">CreditIQ</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="cw-hero-sub">An intelligent loan approval system trained on historical applicant data — '
    'predicting approval likelihood in real time and benchmarking eleven classifiers '
    'side by side, so the model behind every decision is never a black box.</p>',
    unsafe_allow_html=True,
)
st.markdown('<div class="cw-divider"></div>', unsafe_allow_html=True)

tab_predict, tab_insights = st.tabs(["⚡ PREDICT", "📊 MODEL INSIGHTS"])

# ---------------------------------------------------------------------------
# TAB 1 — Predict
# ---------------------------------------------------------------------------
with tab_predict:
    left, right = st.columns([1.1, 1], gap="large")

    with left:
        st.markdown("#### Applicant details")
        with st.form("predict_form"):
            c1, c2 = st.columns(2)
            with c1:
                applicant_income = st.number_input("Applicant monthly income (₹)", 2000, 10000000, 10000, step=500)
                coapplicant_income = st.number_input("Co-applicant monthly income (₹)", 0, 10000000, 5000, step=500)
                age = st.slider("Age", 21, 65, 35)
                dependents = st.selectbox("Dependents", [0, 1, 2, 3], index=1)
                credit_score = st.slider("Credit score", 300, 850, 680)
                existing_loans = st.selectbox("Existing loans", [0, 1, 2, 3, 4], index=1)
            with c2:
                dti_ratio = st.slider("Debt-to-income ratio", 0.0, 1.0, 0.35, step=0.01)
                savings = st.number_input("Savings balance (₹)", 0, 1500000, 10000, step=500)
                collateral_value = st.number_input("Collateral value (₹)", 0, 5500000, 25000, step=500)
                loan_amount = st.number_input("Loan amount requested (₹)", 1000, 100000000, 20000, step=500)
                loan_term = st.selectbox("Loan term (months)", [12, 24, 36, 48, 60, 72, 84, 96 , 108 , 120], index=4)
                education = st.selectbox("Education level", ["Graduate", "Not Graduate"])

            st.markdown("---")
            c3, c4, c5 = st.columns(3)
            with c3:
                employment_status = st.selectbox("Employment status", CATEGORY_OPTIONS["Employment_Status"])
                gender = st.selectbox("Gender", CATEGORY_OPTIONS["Gender"])
            with c4:
                marital_status = st.selectbox("Marital status", CATEGORY_OPTIONS["Marital_Status"])
                employer_category = st.selectbox("Employer category", CATEGORY_OPTIONS["Employer_Category"])
            with c5:
                loan_purpose = st.selectbox("Loan purpose", CATEGORY_OPTIONS["Loan_Purpose"])
                property_area = st.selectbox("Property area", CATEGORY_OPTIONS["Property_Area"])

            st.markdown("")
            model_choice = st.selectbox(
                "Model to use for prediction",
                options=list(single_split.sort_values("F1", ascending=False).index),
                index=0,
                help="Ranked by F1 score on the held-out test set. Top of the list = best performer.",
            )
            submitted = st.form_submit_button("Run prediction", type="primary", use_container_width=True)

    with right:
        st.markdown("#### Result")
        if not submitted:
            st.markdown(
                '<div class="cw-card">Fill in the applicant details and click '
                '<strong>Run prediction</strong> to see the model\'s decision and confidence.</div>',
                unsafe_allow_html=True,
            )
        else:
            form_values = {
                "Applicant_Income": applicant_income,
                "Coapplicant_Income": coapplicant_income,
                "Employment_Status": employment_status,
                "Age": age,
                "Marital_Status": marital_status,
                "Dependents": dependents,
                "Credit_Score": credit_score,
                "Existing_Loans": existing_loans,
                "DTI_Ratio": dti_ratio,
                "Savings": savings,
                "Collateral_Value": collateral_value,
                "Loan_Amount": loan_amount,
                "Loan_Term": loan_term,
                "Loan_Purpose": loan_purpose,
                "Property_Area": property_area,
                "Education_Level": education,
                "Gender": gender,
                "Employer_Category": employer_category,
            }
            features = build_feature_row(form_values)
            model = all_models[model_choice]
            pred = model.predict(features)[0]
            proba = model.predict_proba(features)[0][1] if hasattr(model, "predict_proba") else None

            if pred == 1:
                st.markdown(
                    f'<div class="cw-verdict-approve"><div class="cw-verdict-title">✅ Likely Approved</div>'
                    f'<div class="cw-mono" style="margin-top:0.4rem;color:{MUTED};">'
                    f'Model: {model_choice}'
                    + (f' &nbsp;·&nbsp; Confidence: {proba*100:.1f}%' if proba is not None else "")
                    + "</div></div>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<div class="cw-verdict-reject"><div class="cw-verdict-title">❌ Likely Rejected</div>'
                    f'<div class="cw-mono" style="margin-top:0.4rem;color:{MUTED};">'
                    f'Model: {model_choice}'
                    + (f' &nbsp;·&nbsp; Confidence: {(1-proba)*100:.1f}%' if proba is not None else "")
                    + "</div></div>",
                    unsafe_allow_html=True,
                )

            if proba is not None:
                st.markdown("")
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=proba * 100,
                    number={"suffix": "%", "font": {"color": PAPER, "family": "Space Grotesk"}},
                    gauge={
                        "axis": {"range": [0, 100], "tickcolor": MUTED},
                        "bar": {"color": AMBER},
                        "bgcolor": NAVY_LIGHT,
                        "steps": [
                            {"range": [0, 50], "color": "rgba(209,85,74,0.25)"},
                            {"range": [50, 100], "color": "rgba(63,166,107,0.2)"},
                        ],
                    },
                    title={"text": "Approval probability", "font": {"color": MUTED, "size": 14}},
                ))
                fig.update_layout(**PLOTLY_TEMPLATE["layout"].to_plotly_json(), height=260)
                st.plotly_chart(fig, use_container_width=True)

            st.caption(
                "This tool supports — not replaces — human underwriting judgment. "
                "Predictions reflect patterns in historical data and should be reviewed alongside full documentation."
            )

# ---------------------------------------------------------------------------
# TAB 2 — Model Insights
# ---------------------------------------------------------------------------
with tab_insights:
    st.markdown("#### Performance across eleven models")
    st.caption("Held-out test set · best hyperparameters applied where tuning was run")

    m1, m2, m3, m4 = st.columns(4)
    top = single_split.sort_values("F1", ascending=False).iloc[0]
    with m1:
        st.markdown(f'<div class="cw-metric-label">Top Model</div><div class="cw-metric-value" style="font-size:1.5rem;">{single_split["F1"].idxmax()}</div>', unsafe_allow_html=True)
    with m2:
        st.markdown(f'<div class="cw-metric-label">Best F1</div><div class="cw-metric-value">{top["F1"]:.3f}</div>', unsafe_allow_html=True)
    with m3:
        st.markdown(f'<div class="cw-metric-label">Best ROC-AUC</div><div class="cw-metric-value">{top["ROC_AUC"]:.3f}</div>', unsafe_allow_html=True)
    with m4:
        st.markdown(f'<div class="cw-metric-label">Models Compared</div><div class="cw-metric-value">{len(single_split)}</div>', unsafe_allow_html=True)

    st.markdown('<div class="cw-divider"></div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("##### F1 score by model")
        sorted_df = single_split.sort_values("F1", ascending=True)
        fig = go.Figure(go.Bar(
            x=sorted_df["F1"], y=sorted_df.index, orientation="h",
            marker_color=AMBER,
            text=[f"{v:.3f}" for v in sorted_df["F1"]], textposition="outside",
        ))
        fig.update_layout(**PLOTLY_TEMPLATE["layout"].to_plotly_json(), height=420, xaxis_title="F1 score", yaxis_title="")
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.markdown("##### Accuracy vs ROC-AUC")
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=single_split["Accuracy"], y=single_split["ROC_AUC"],
            mode="markers+text", text=single_split.index, textposition="top center",
            marker=dict(size=12, color=AMBER, line=dict(width=1, color=PAPER)),
        ))
        fig.update_layout(**PLOTLY_TEMPLATE["layout"].to_plotly_json(), height=420,
                           xaxis_title="Accuracy", yaxis_title="ROC-AUC")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("##### Full metrics table (held-out test set)")
    st.dataframe(
        single_split.sort_values("F1", ascending=False).style.format(
            {"Accuracy": "{:.3f}", "Precision": "{:.3f}", "Recall": "{:.3f}", "F1": "{:.3f}", "ROC_AUC": "{:.3f}"}
        ),
        use_container_width=True,
    )

    st.markdown('<div class="cw-divider"></div>', unsafe_allow_html=True)

    st.markdown("#### 5-fold cross-validation")
    st.caption("Mean ± std across 5 stratified folds — guards against a lucky single train/test split")
    cv_display = cv_results[["f1_mean", "f1_std", "roc_auc_mean", "roc_auc_std", "accuracy_mean"]].sort_values("f1_mean", ascending=False)
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=cv_display.index, y=cv_display["f1_mean"],
        error_y=dict(type="data", array=cv_display["f1_std"], color=MUTED),
        marker_color=AMBER, name="F1 (mean ± std)",
    ))
    fig.update_layout(**PLOTLY_TEMPLATE["layout"].to_plotly_json(), height=400, yaxis_title="F1 score", xaxis_tickangle=-30)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown('<div class="cw-divider"></div>', unsafe_allow_html=True)

    st.markdown("#### Hyperparameter tuning impact")
    st.caption("GridSearchCV — default vs tuned, on the held-out test set")
    fig = go.Figure()
    fig.add_trace(go.Bar(x=tuning_comparison.index, y=tuning_comparison["Tuned F1"], name="Tuned F1", marker_color=AMBER))
    fig.update_layout(**PLOTLY_TEMPLATE["layout"].to_plotly_json(), height=380, yaxis_title="F1 score (test set)")
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("Best hyperparameters found per model"):
        st.dataframe(tuning_summary, use_container_width=True)

    st.markdown('<div class="cw-divider"></div>', unsafe_allow_html=True)

    st.markdown("#### Confusion matrix explorer")
    cm_model = st.selectbox("Choose a model", options=list(confusion_matrices.keys()), key="cm_select")
    cm = np.array(confusion_matrices[cm_model])
    fig = px.imshow(
        cm, text_auto=True,
        labels=dict(x="Predicted", y="Actual", color="Count"),
        x=["Rejected", "Approved"], y=["Rejected", "Approved"],
        color_continuous_scale=[[0, NAVY_LIGHT], [1, AMBER]],
    )
    fig.update_layout(**PLOTLY_TEMPLATE["layout"].to_plotly_json(), height=400)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown('<div class="cw-divider"></div>', unsafe_allow_html=True)

    st.markdown("#### Per-applicant prediction confidence")
    st.caption("Each point is a test-set applicant — colored by whether the model got it right")
    viz_model = st.selectbox("Choose a model", options=list(viz_data["models"].keys()), key="viz_select")
    mdata = viz_data["models"][viz_model]
    if mdata["proba"] is not None:
        sample_idx = np.array(viz_data["sample_idx"])
        proba = np.array(mdata["proba"])
        correct = np.array(mdata["correct"])
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=sample_idx[correct], y=proba[correct], mode="markers", name="Correct",
            marker=dict(color=GREEN, size=7, opacity=0.75),
        ))
        fig.add_trace(go.Scatter(
            x=sample_idx[~correct], y=proba[~correct], mode="markers", name="Incorrect",
            marker=dict(color=RED, size=9, symbol="x", opacity=0.9),
        ))
        fig.add_hline(y=0.5, line_dash="dash", line_color=MUTED)
        fig.update_layout(**PLOTLY_TEMPLATE["layout"].to_plotly_json(), height=420,
                           xaxis_title="Test sample index", yaxis_title="Predicted probability of approval")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info(f"{viz_model} does not expose predicted probabilities.")
