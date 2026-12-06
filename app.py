"""
Streamlit Web App for E-Commerce Purchase Prediction
Run locally: streamlit run app.py
"""

import json
import os
import joblib
import pandas as pd
import streamlit as st

from train_model import train_and_save, MODEL_FILE, METRICS_FILE, DATA_FILE

st.set_page_config(
    page_title="E-Commerce Purchase Predictor",
    page_icon="🛒",
    layout="wide",
)

FEATURE_COLUMNS = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
    "Weekend",
]

MONTHS = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
VISITOR_TYPES = ["Returning_Visitor", "New_Visitor", "Other"]


@st.cache_resource
def load_model():
    """Load pre-trained pipeline; if missing or version-mismatched, retrain cleanly."""
    if os.path.exists(MODEL_FILE):
        try:
            return joblib.load(MODEL_FILE)
        except Exception:
            pass
    return train_and_save(DATA_FILE, MODEL_FILE, METRICS_FILE)


@st.cache_data
def load_metrics():
    if os.path.exists(METRICS_FILE):
        with open(METRICS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


model = load_model()
metrics_data = load_metrics()

# --- Header ---
st.title("🛒 E-Commerce Purchase Prediction")
st.markdown(
    "Predict whether an online shopping session will end in a **Purchase (`Revenue = True`)** "
    "based on customer browsing and session behavior."
)

tab1, tab2, tab3 = st.tabs([
    "🔮 Single Session Predictor",
    "📂 Batch CSV Prediction",
    "📊 Model Performance & Team",
])

# --- TAB 1: SINGLE SESSION PREDICTOR ---
with tab1:
    st.subheader("Enter Session Details")

    # Quick preset buttons for live demos
    preset_col1, preset_col2, preset_col3 = st.columns([1, 1, 2])
    if "preset" not in st.session_state:
        st.session_state.preset = "default"

    if preset_col1.button("🔥 Load High-Intent Shopper"):
        st.session_state.preset = "high"
    if preset_col2.button("👀 Load Casual Browser"):
        st.session_state.preset = "low"

    if st.session_state.preset == "high":
        defaults = dict(
            admin=4, admin_dur=120.0, info=1, info_dur=45.0,
            prod=35, prod_dur=1450.0, bounce=0.005, exit_rate=0.015,
            page_val=38.5, special_day=0.0, month="Nov",
            os_id=2, browser=2, region=1, traffic=2,
            visitor="Returning_Visitor", weekend=False,
        )
    elif st.session_state.preset == "low":
        defaults = dict(
            admin=0, admin_dur=0.0, info=0, info_dur=0.0,
            prod=2, prod_dur=18.0, bounce=0.12, exit_rate=0.15,
            page_val=0.0, special_day=0.0, month="May",
            os_id=2, browser=2, region=1, traffic=3,
            visitor="Returning_Visitor", weekend=False,
        )
    else:
        defaults = dict(
            admin=2, admin_dur=60.0, info=0, info_dur=0.0,
            prod=18, prod_dur=600.0, bounce=0.01, exit_rate=0.03,
            page_val=10.0, special_day=0.0, month="Nov",
            os_id=2, browser=2, region=1, traffic=2,
            visitor="Returning_Visitor", weekend=False,
        )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Page Views & Time**")
        admin = st.number_input("Administrative Pages", min_value=0, max_value=50, value=defaults["admin"])
        admin_dur = st.number_input("Administrative Duration (sec)", min_value=0.0, max_value=5000.0, value=defaults["admin_dur"])
        info = st.number_input("Informational Pages", min_value=0, max_value=50, value=defaults["info"])
        info_dur = st.number_input("Informational Duration (sec)", min_value=0.0, max_value=5000.0, value=defaults["info_dur"])
        prod = st.number_input("Product-Related Pages", min_value=0, max_value=800, value=defaults["prod"])
        prod_dur = st.number_input("Product-Related Duration (sec)", min_value=0.0, max_value=70000.0, value=defaults["prod_dur"])

    with col2:
        st.markdown("**Engagement Metrics**")
        page_val = st.number_input("PageValues (Avg Value Before Checkout)", min_value=0.0, max_value=400.0, value=defaults["page_val"], step=1.0)
        bounce = st.slider("BounceRates", min_value=0.0, max_value=0.20, value=defaults["bounce"], step=0.005, format="%.3f")
        exit_rate = st.slider("ExitRates", min_value=0.0, max_value=0.20, value=defaults["exit_rate"], step=0.005, format="%.3f")
        special_day = st.slider("SpecialDay (Closeness to Holiday)", min_value=0.0, max_value=1.0, value=defaults["special_day"], step=0.2)
        threshold = st.slider(
            "Decision Threshold",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.05,
            help="Lower threshold = higher Recall (catch more buyers). Higher threshold = higher Precision (fewer false alarms).",
        )

    with col3:
        st.markdown("**Session & Visitor Context**")
        month = st.selectbox("Month", MONTHS, index=MONTHS.index(defaults["month"]))
        visitor = st.selectbox("VisitorType", VISITOR_TYPES, index=VISITOR_TYPES.index(defaults["visitor"]))
        weekend = st.checkbox("Weekend Session", value=defaults["weekend"])
        os_id = st.number_input("OperatingSystems (ID 1–8)", min_value=1, max_value=8, value=defaults["os_id"])
        browser = st.number_input("Browser (ID 1–13)", min_value=1, max_value=13, value=defaults["browser"])
        region = st.number_input("Region (ID 1–9)", min_value=1, max_value=9, value=defaults["region"])
        traffic = st.number_input("TrafficType (ID 1–20)", min_value=1, max_value=20, value=defaults["traffic"])

    st.divider()

    if st.button("Predict Purchase Intent", type="primary", use_container_width=True):
        input_df = pd.DataFrame([{
            "Administrative": admin,
            "Administrative_Duration": admin_dur,
            "Informational": info,
            "Informational_Duration": info_dur,
            "ProductRelated": prod,
            "ProductRelated_Duration": prod_dur,
            "BounceRates": bounce,
            "ExitRates": exit_rate,
            "PageValues": page_val,
            "SpecialDay": special_day,
            "Month": month,
            "OperatingSystems": os_id,
            "Browser": browser,
            "Region": region,
            "TrafficType": traffic,
            "VisitorType": visitor,
            "Weekend": weekend,
        }])

        prob = float(model.predict_proba(input_df)[0, 1])
        pred = 1 if prob >= threshold else 0

        res_col1, res_col2 = st.columns(2)
        with res_col1:
            st.metric("Predicted Purchase Probability", f"{prob * 100:.1f}%")
            st.progress(min(max(prob, 0.0), 1.0))

        with res_col2:
            if pred == 1:
                st.success("✅ **Likely to Purchase** (Revenue = True)")
                st.caption(f"Probability ({prob:.2f}) is at or above threshold ({threshold:.2f}).")
            else:
                st.warning("🚫 **Unlikely to Purchase** (Revenue = False)")
                st.caption(f"Probability ({prob:.2f}) is below threshold ({threshold:.2f}).")

# --- TAB 2: BATCH CSV PREDICTION ---
with tab2:
    st.subheader("Upload a CSV File for Batch Predictions")
    st.markdown(
        "Upload a CSV containing the 17 session feature columns (an extra `Revenue` column is automatically ignored)."
    )

    uploaded_csv = st.file_uploader("Choose a CSV file", type=["csv"])
    if uploaded_csv is not None:
        batch_df = pd.read_csv(uploaded_csv)
        missing_cols = [c for c in FEATURE_COLUMNS if c not in batch_df.columns]
        if missing_cols:
            st.error(f"Missing required columns: {missing_cols}")
        else:
            X_batch = batch_df[FEATURE_COLUMNS]
            probs = model.predict_proba(X_batch)[:, 1]
            preds = (probs >= 0.50).astype(int)

            out_df = batch_df.copy()
            out_df["Purchase_Probability"] = probs.round(4)
            out_df["Predicted_Purchase"] = preds

            st.success(f"Scored {len(out_df):,} sessions. Predicted purchases: {int(preds.sum()):,} ({preds.mean()*100:.1f}%).")
            st.dataframe(out_df.head(20), use_container_width=True)

            csv_bytes = out_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️ Download Predictions CSV",
                data=csv_bytes,
                file_name="ecommerce_predictions.csv",
                mime="text/csv",
            )

# --- TAB 3: MODEL PERFORMANCE & TEAM ---
with tab3:
    st.subheader("Model Comparison Results")
    if metrics_data:
        st.info(
            f"**Deployed Model:** {metrics_data['best_model']} | "
            f"**Clean Dataset:** {metrics_data['dataset_rows']:,} sessions | "
            f"**Purchase Rate:** {metrics_data['purchase_rate_pct']}%"
        )
        comp_df = pd.DataFrame(metrics_data["models"])[
            ["Model", "Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]
        ]
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

    st.subheader("Project Team")
    st.markdown(
        """
        - **Khyati Chaudhary (Lead)**
        - Kanak Gupta, Khushboo, Lakshya Singh Sikarwar, Lipika, Maher Chhabra, Mandeep Singh, Garv Verma
        """
    )
