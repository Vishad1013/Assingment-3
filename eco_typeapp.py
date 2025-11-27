import streamlit as st
import joblib
import pandas as pd
import numpy as np
import json

# -----------------------------------
# LOAD ARTIFACTS
# -----------------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load("final_cover_type_model.pkl")          # Pipeline model
    label_encoder = joblib.load("label_encoder.pkl")
    with open("feature_list.json", "r") as f:
        feature_list = json.load(f)                            # 54 features
    return model, label_encoder, feature_list

model, label_encoder, feature_list = load_artifacts()


# -----------------------------------
# STREAMLIT UI
# -----------------------------------
st.set_page_config(page_title="Forest Cover Type Prediction", layout="centered")

st.title("🌲 Forest Cover Type Prediction (Pipeline Model)")
st.write("Enter environmental features below to predict forest cover type.")


# -----------------------------------
# USER INPUTS
# -----------------------------------
elevation = st.number_input("Elevation", 0, 5000, 2000)
slope = st.number_input("Slope", 0, 90, 15)
aspect = st.number_input("Aspect", 0, 360, 90)

soil_type = st.selectbox("Soil Type (0–39)", options=list(range(40)), index=0)


# -----------------------------------
# BUILD FULL ROW OF 54 FEATURES
# -----------------------------------
def build_full_feature_df():
    # Start with all zeros
    data = {col: [0] for col in feature_list}

    # Set numeric inputs
    data["Elevation"] = [elevation]
    data["Slope"] = [slope]
    data["Aspect"] = [aspect]

    # One-hot encode soil type
    soil_col = f"Soil_Type_{soil_type}"
    if soil_col in feature_list:
        data[soil_col] = [1]

    # Convert to DataFrame
    return pd.DataFrame(data)


# -----------------------------------
# --- Prediction Output Section ---
st.subheader("Predicted Forest Cover Type")

predicted_label = label_encoder.inverse_transform([prediction])[0]

# List of all possible cover types from label encoder
all_cover_types = list(label_encoder.classes_)

# Searchable dropdown for viewing cover types
selected_type = st.selectbox(
    "Search or browse all Cover Types:",
    options=all_cover_types,
    index=all_cover_types.index(predicted_label)  # auto-select predicted one
)

st.success(f"🌲 Model Predicted Cover Type: **{predicted_label}**")


