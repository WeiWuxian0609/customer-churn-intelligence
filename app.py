import io
import pandas as pd
import streamlit as st
import plotly.express as px
from src.inference import load_bundle, predict_frame, REQUIRED_INPUTS, MODEL_PATH

st.set_page_config(page_title="ChurnLens | Customer Intelligence", page_icon="📊", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1250px;}
.hero {padding: 1.5rem 1.8rem; border-radius: 18px; background: linear-gradient(120deg,#101b35,#173b63); color: white; margin-bottom: 1.2rem;}
.hero h1 {font-size: 2.25rem; margin: 0 0 .35rem 0;}
.hero p {color:#d7e7f7; margin:0; font-size:1.02rem;}
div[data-testid="stMetric"] {background:#000000; padding:1rem; border-radius:12px; border:1px solid #333333;}
div[data-testid="stMetricLabel"], div[data-testid="stMetricValue"] {color:#ffffff !important;}
</style>
<div class="hero">
<h1>Customer Churn Intelligence</h1>
<h2>Author: Chirantan Chakraborty | Made with Love</h2>
<p>Bank customer churn intelligence · Machine learning inference workspace</p>
</div>
""", unsafe_allow_html=True)

@st.cache_resource
def get_bundle():
    return load_bundle()

if not MODEL_PATH.exists():
    st.warning("The trained model is not installed yet. Train it locally with `python train_model.py --data train.csv`, then restart this app.")
    st.code("pip install -r requirements.txt\npython train_model.py --data train.csv\nstreamlit run app.py", language="bash")
    st.stop()

bundle = get_bundle()
threshold_default = float(bundle.get("threshold", 0.5))


def prepare_batch_input(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """
    Prevent NaN-to-integer failures during feature engineering.

    Missing numeric values are filled with the uploaded batch median; missing
    categorical values are filled with the batch mode (or "Unknown" if the
    whole column is empty). The original uploaded data remains unchanged.
    """
    clean = frame.copy()
    required = [col for col in REQUIRED_INPUTS if col in clean.columns]
    missing_count = int(clean[required].isna().sum().sum())

    for col in required:
        if not clean[col].isna().any():
            continue

        if pd.api.types.is_numeric_dtype(clean[col]):
            median = clean[col].median()
            # An entirely empty numeric column has no median.
            fill_value = 0 if pd.isna(median) else median
            clean[col] = clean[col].fillna(fill_value)
        else:
            modes = clean[col].mode(dropna=True)
            fill_value = modes.iloc[0] if not modes.empty else "Unknown"
            clean[col] = clean[col].fillna(fill_value)

    return clean, missing_count

with st.sidebar:
    st.header("Prediction settings")
    threshold = st.slider("Churn alert threshold", 0.05, 0.95, threshold_default, 0.01,
                          help="Lower thresholds flag more customers; tune against business capacity and validation results.")
    st.caption("This is a decision-support demo, not an automated banking decision system.")
    st.divider()
    st.markdown("**Model**")
    st.write(bundle.get("model_name", "LightGBM"))
    st.write(f"Validation F1: {bundle.get('metrics', {}).get('f1', float('nan')):.3f}")

tab_single, tab_batch, tab_about = st.tabs(["Single customer", "Batch scoring", "Project & model"])

with tab_single:
    st.subheader("Assess an individual customer")
    st.write("Enter the customer's observable profile. ChurnLens will estimate risk and suggest a human-reviewed next step.")
    with st.form("single_prediction"):
        c1, c2, c3 = st.columns(3)
        with c1:
            credit_score = st.number_input("Credit score", 300, 900, 650)
            country = st.selectbox("Country", ["France", "Germany", "Spain"])
            gender = st.selectbox("Gender", ["Female", "Male"])
            age = st.number_input("Age", 18, 100, 40)
        with c2:
            tenure = st.number_input("Tenure (years)", 0, 20, 5)
            acc_balance = st.number_input("Account balance", min_value=0.0, value=75000.0, step=1000.0)
            prod_count = st.number_input("Number of products", 1, 10, 2)
            has_card = st.selectbox("Has bank card?", [1, 0], format_func=lambda x: "Yes" if x else "No")
        with c3:
            is_active = st.selectbox("Active member?", [1, 0], format_func=lambda x: "Yes" if x else "No")
            estimated_salary = st.number_input("Estimated annual salary", min_value=0.0, value=80000.0, step=1000.0)
        submitted = st.form_submit_button("Predict churn risk", type="primary", use_container_width=True)

    if submitted:
        row = pd.DataFrame([{
            "credit_score": credit_score, "country": country, "gender": gender, "age": age,
            "tenure": tenure, "acc_balance": acc_balance, "prod_count": prod_count,
            "has_card": has_card, "is_active": is_active, "estimated_salary": estimated_salary
        }])
        result = predict_frame(row, bundle, threshold)
        prob = float(result.loc[0, "churn_probability"])
        pred = int(result.loc[0, "predicted_churn"])
        left, right = st.columns([1, 2])
        with left:
            st.metric("Estimated churn probability", f"{prob:.1%}")
            st.metric("Model decision", "Flag for review" if pred else "No alert")
        with right:
            st.progress(min(max(prob, 0.0), 1.0), text="Churn probability")
            if pred:
                st.error("Elevated predicted churn risk. A human-led retention review is recommended.")
            else:
                st.success("Below the current alert threshold.")
            st.markdown("**Suggested next step**")
            st.write(result.loc[0, "suggested_retention_action"])
            st.caption("Review context: " + str(result.loc[0, "review_context"]))
        st.caption("The probability is a model estimate. Suggested actions are transparent rules-based prompts, not causal explanations or automated decisions.")

with tab_batch:
    st.subheader("Score a customer portfolio")
    st.write("Upload a CSV containing the customer columns below. Extra columns are ignored; missing required columns are reported.")
    st.code(", ".join(REQUIRED_INPUTS))
    uploaded = st.file_uploader("Upload customer CSV", type=["csv"])
    if uploaded:
        try:
            data = pd.read_csv(uploaded)
            st.write(f"Loaded **{len(data):,}** customer records.")
            st.dataframe(data.head(10), use_container_width=True)
            if st.button("Score uploaded customers", type="primary"):
                scoring_data, imputed_cells = prepare_batch_input(data)
                if imputed_cells:
                    st.info(
                        f"Filled {imputed_cells:,} missing input cells before "
                        "feature engineering (numeric: median, categorical: mode)."
                    )
                scored = predict_frame(scoring_data, bundle, threshold)
                if "id" in data.columns:
                    scored.insert(0, "id", data["id"].values)
                st.success("Scoring complete.")
                k1, k2, k3 = st.columns(3)
                k1.metric("Customers scored", f"{len(scored):,}")
                k2.metric("Flagged customers", f"{int(scored['predicted_churn'].sum()):,}")
                k3.metric("Flag rate", f"{scored['predicted_churn'].mean():.1%}")
                st.markdown("#### Retention action queue")
                action_counts = (scored[scored["predicted_churn"] == 1]
                                 ["suggested_retention_action"].value_counts()
                                 .rename_axis("Suggested action").reset_index(name="Customers"))
                if not action_counts.empty:
                    st.dataframe(action_counts, use_container_width=True, hide_index=True)
                else:
                    st.info("No customers crossed the current alert threshold.")
                fig = px.histogram(scored, x="churn_probability", nbins=30,
                                   title="Distribution of predicted churn probabilities")
                st.plotly_chart(fig, use_container_width=True)
                st.dataframe(scored.head(100), use_container_width=True)
                st.download_button("Download scored customers", scored.to_csv(index=False).encode(),
                                   "churn_predictions.csv", "text/csv")
        except Exception as exc:
            st.error(f"Could not read or score this file: {exc}")

with tab_about:
    st.subheader("Project overview")
    st.markdown("""
**Problem:** Estimate whether a bank customer is likely to exit (`exit_status`).

**Competition-to-product changes**
- Uses behavioural/customer profile inputs rather than competition row IDs or direct identity fields.
- Keeps preprocessing and feature engineering inside the saved inference pipeline.
- Supports both interactive single-customer inference and batch portfolio scoring.
- Converts elevated-risk predictions into a transparent, rules-based retention action queue.
- Exposes a configurable alert threshold and downloadable scored records.
- Includes a separate FastAPI prediction endpoint for integration with other clients.

**Model:** LightGBM classifier with fold-safe preprocessing and engineered ratios/interactions. The app loads the fitted model bundle; it does not retrain on every page refresh.

**Retention workflow:** ChurnLens pairs risk estimates with suggested next steps such as a service check-in, onboarding support, product-fit conversation, or relationship-manager review. These are inspectable business rules—not explanations of why a customer will churn or proof that an intervention will prevent it.

**Responsible use:** This is a portfolio demonstration using a competition dataset, not a validated banking risk system. Before real deployment, establish lawful data use, temporal validation, calibration, subgroup fairness checks, drift monitoring, intervention testing, security controls, and human review.
""")
    metrics = bundle.get("metrics", {})
    st.markdown("#### Holdout metrics")
    cols = st.columns(4)
    for col, key, label in zip(cols, ["f1", "precision", "recall", "roc_auc"],
                               ["F1", "Precision", "Recall", "ROC-AUC"]):
        value = metrics.get(key)
        col.metric(label, f"{value:.3f}" if value is not None else "N/A")
