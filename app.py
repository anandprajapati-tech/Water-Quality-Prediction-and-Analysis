"""
Water Quality Prediction System - Streamlit Application
======================================================
Interactive front-end for the Water Quality Prediction and Analysis project.

The application loads the pre-trained pipeline (water_quality_model.pkl) and
predicts whether a water sample is Potable (1) or Non-Potable (0) from nine
physical and chemical parameters. The model is loaded once and never retrained.

Run locally with:
    streamlit run app.py
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODEL_PATH = "water_quality_model.pkl"
META_PATH = "model_metadata.json"

FEATURES = [
    "ph", "Hardness", "Solids", "Chloramines", "Sulfate",
    "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity",
]

# Reasonable default values (approximate dataset means) and slider ranges.
DEFAULTS = {
    "ph": (7.0, 0.0, 14.0),
    "Hardness": (196.0, 0.0, 400.0),
    "Solids": (22000.0, 0.0, 60000.0),
    "Chloramines": (7.1, 0.0, 14.0),
    "Sulfate": (333.0, 0.0, 500.0),
    "Conductivity": (426.0, 0.0, 800.0),
    "Organic_carbon": (14.2, 0.0, 30.0),
    "Trihalomethanes": (66.0, 0.0, 130.0),
    "Turbidity": (3.9, 0.0, 7.0),
}

st.set_page_config(page_title="Water Quality Prediction System",
                   page_icon="💧", layout="centered")


# ---------------------------------------------------------------------------
# Model loading (cached so it is loaded only once)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model():
    """Load the saved scikit-learn pipeline from disk."""
    if not os.path.exists(MODEL_PATH):
        return None
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metadata():
    """Load the model metadata JSON if available."""
    if os.path.exists(META_PATH):
        with open(META_PATH) as f:
            return json.load(f)
    return {}


model = None
model_load_error = None
try:
    model = load_model()
except Exception as exc:  # pragma: no cover - defensive (e.g. version mismatch)
    # Unpickling a scikit-learn model saved by a different scikit-learn version
    # raises here (TypeError/ValueError in sklearn.tree._tree.Tree.__setstate__).
    model_load_error = f"{type(exc).__name__}: {exc}"
metadata = load_metadata()

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("💧 Water Quality Prediction System")
st.markdown(
    "Predict whether a water sample is **Potable** or **Non-Potable** using a "
    "Machine Learning model trained on nine physical and chemical water quality "
    "parameters."
)

with st.expander("ℹ️ About this project", expanded=False):
    st.markdown(
        """
        This application is part of the project **"Water Quality Prediction and
        Analysis Using Machine Learning"** (VOIS AICTE Batch 2, 2026-2027).

        **Workflow:** data exploration → cleaning (median imputation) →
        preprocessing (`StandardScaler`) → model training → evaluation →
        deployment.

        **Models compared:** Logistic Regression, Decision Tree and Random Forest.
        The best-performing model (by F1-score) is saved and used here.
        """
    )

st.divider()

if model is None:
    if model_load_error:
        st.error(
            f"The model file `{MODEL_PATH}` exists but could not be loaded.\n\n"
            f"`{model_load_error}`\n\n"
            "This is almost always a **scikit-learn version mismatch**: a model "
            "saved with one version cannot be loaded by another. Install the "
            "pinned versions from `requirements.txt` (scikit-learn 1.9.1) or "
            "re-run `Water_Quality_Prediction.ipynb` to retrain and re-save it."
        )
    else:
        st.error(
            f"Model file `{MODEL_PATH}` was not found. Please run the notebook "
            "`Water_Quality_Prediction.ipynb` first to train and save the model."
        )
    st.stop()

# ---------------------------------------------------------------------------
# Model information panel
# ---------------------------------------------------------------------------
st.subheader("Model Information")
col1, col2, col3 = st.columns(3)
col1.metric("Selected Model", metadata.get("selected_model", "N/A"))
metrics = metadata.get("metrics", {}).get(metadata.get("selected_model", ""), {})
col2.metric("Test Accuracy", f"{metrics.get('Accuracy', float('nan')):.3f}"
            if metrics else "N/A")
col3.metric("Test F1-Score", f"{metrics.get('F1-Score', float('nan')):.3f}"
            if metrics else "N/A")

st.divider()

# ---------------------------------------------------------------------------
# Input form
# ---------------------------------------------------------------------------
st.subheader("Enter Water Quality Parameters")
st.caption("Adjust the values below and press Predict.")

input_values = {}
cols = st.columns(3)
for i, feature in enumerate(FEATURES):
    default, lo, hi = DEFAULTS[feature]
    with cols[i % 3]:
        input_values[feature] = st.number_input(
            label=feature,
            min_value=float(lo),
            max_value=float(hi),
            value=float(default),
            step=float(max((hi - lo) / 200.0, 0.01)),
            format="%.4f",
        )

st.divider()

# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
if st.button("🔍 Predict Water Potability", type="primary", width="stretch"):
    input_df = pd.DataFrame([input_values], columns=FEATURES)
    prediction = int(model.predict(input_df)[0])

    st.subheader("Prediction Result")
    if prediction == 1:
        st.success("✅ **POTABLE (1)** — The model classifies this sample as potable.")
    else:
        st.error("⚠️ **NON-POTABLE (0)** — The model classifies this sample as not potable.")

    if hasattr(model, "predict_proba"):
        try:
            proba = model.predict_proba(input_df)[0]
            st.write("**Prediction Probability**")
            proba_df = pd.DataFrame(
                {"Class": ["Non-Potable (0)", "Potable (1)"],
                 "Probability": [round(float(proba[0]), 4), round(float(proba[1]), 4)]}
            )
            st.dataframe(proba_df, hide_index=True, width="stretch")
            st.progress(float(proba[1]))
            st.caption(f"Probability of being Potable: **{proba[1]:.2%}**")
        except Exception as exc:  # pragma: no cover - defensive
            st.warning(f"Probability could not be computed: {exc}")

    with st.expander("View input parameters"):
        st.dataframe(input_df.T.rename(columns={0: "Value"}), width="stretch")

# ---------------------------------------------------------------------------
# Disclaimer
# ---------------------------------------------------------------------------
st.divider()
st.warning(
    "**Disclaimer:** This Machine Learning model provides an educational "
    "prediction based on the supplied dataset. It does not replace certified "
    "laboratory testing or official drinking water quality standards."
)
