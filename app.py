import os
import joblib
import pandas as pd
import streamlit as st


# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide"
)


# =========================================================
# PATHS
# =========================================================

MODEL_PATH = os.path.join(
    "artifacts",
    "best_model.pkl"
)

PREPROCESSOR_PATH = os.path.join(
    "artifacts",
    "preprocessor.pkl"
)


# =========================================================
# LOAD MODEL AND PREPROCESSOR
# =========================================================

@st.cache_resource
def load_artifacts():

    model = joblib.load(
        MODEL_PATH
    )

    preprocessor = joblib.load(
        PREPROCESSOR_PATH
    )

    return model, preprocessor


try:

    model, preprocessor = load_artifacts()

except Exception as e:

    st.error(
        f"Unable to load model files: {e}"
    )

    st.stop()


# =========================================================
# FEATURE ENGINEERING
# =========================================================

def feature_engineering(data):

    data = data.copy()

    # -----------------------------------------------------
    # Age Group
    # -----------------------------------------------------

    age = data["Age"].iloc[0]

    if age < 40:

        data["Age Group"] = "Young"

    elif age <= 59:

        data["Age Group"] = "Middle"

    else:

        data["Age Group"] = "Senior"

    # -----------------------------------------------------
    # BP Category
    # -----------------------------------------------------

    bp = data["RestingBP"].iloc[0]

    if bp < 90:

        data["BP_Category"] = "Low"

    elif bp <= 119:

        data["BP_Category"] = "Normal"

    elif bp <= 129:

        data["BP_Category"] = "Elevated"

    else:

        data["BP_Category"] = "High"

    # -----------------------------------------------------
    # Cholesterol Category
    # -----------------------------------------------------

    cholesterol = data[
        "Cholesterol"
    ].iloc[0]

    if cholesterol < 200:

        data["Cholesterol_Category"] = "Normal"

    elif cholesterol <= 239:

        data["Cholesterol_Category"] = "BorderLine"

    else:

        data["Cholesterol_Category"] = "High"

    # -----------------------------------------------------
    # MaxHR / Age Ratio
    # -----------------------------------------------------

    data["MaxHR_Age_Ratio"] = (
        data["MaxHR"] /
        data["Age"]
    )

    return data


# =========================================================
# HEADER
# =========================================================

st.title(
    "❤️ Heart Disease Prediction System"
)

st.write(
    "Enter the patient's information "
    "to predict the possibility of heart disease."
)

st.divider()


# =========================================================
# INPUT FORM
# =========================================================

with st.form("prediction_form"):

    st.subheader(
        "Patient Information"
    )

    # -----------------------------------------------------
    # Row 1
    # -----------------------------------------------------

    col1, col2, col3 = st.columns(3)

    with col1:

        age = st.number_input(
            "Age",
            min_value=1,
            max_value=120,
            value=50
        )

    with col2:

        sex = st.selectbox(
            "Sex",
            ["M", "F"]
        )

    with col3:

        chest_pain = st.selectbox(
            "Chest Pain Type",
            [
                "ATA",
                "NAP",
                "TA",
                "ASY"
            ]
        )

    # -----------------------------------------------------
    # Row 2
    # -----------------------------------------------------

    col1, col2, col3 = st.columns(3)

    with col1:

        resting_bp = st.number_input(
            "Resting Blood Pressure",
            min_value=0,
            max_value=300,
            value=120
        )

    with col2:

        cholesterol = st.number_input(
            "Cholesterol",
            min_value=0,
            max_value=700,
            value=200
        )

    with col3:

        fasting_bs = st.selectbox(
            "Fasting Blood Sugar",
            [0, 1]
        )

    # -----------------------------------------------------
    # Row 3
    # -----------------------------------------------------

    col1, col2, col3 = st.columns(3)

    with col1:

        resting_ecg = st.selectbox(
            "Resting ECG",
            [
                "Normal",
                "ST",
                "LVH"
            ]
        )

    with col2:

        max_hr = st.number_input(
            "Maximum Heart Rate",
            min_value=1,
            max_value=250,
            value=150
        )

    with col3:

        exercise_angina = st.selectbox(
            "Exercise Angina",
            [
                "N",
                "Y"
            ]
        )

    # -----------------------------------------------------
    # Row 4
    # -----------------------------------------------------

    col1, col2 = st.columns(2)

    with col1:

        oldpeak = st.number_input(
            "Oldpeak",
            min_value=0.0,
            max_value=20.0,
            value=0.0,
            step=0.1
        )

    with col2:

        st_slope = st.selectbox(
            "ST Slope",
            [
                "Down",
                "Flat",
                "Up"
            ]
        )

    # -----------------------------------------------------
    # Submit
    # -----------------------------------------------------

    submit = st.form_submit_button(
        "🔍 Predict"
    )


# =========================================================
# PREDICTION
# =========================================================

if submit:

    # =====================================================
    # VALIDATION
    # =====================================================

    if age <= 0:

        st.error(
            "Age must be greater than 0."
        )

        st.stop()

    if max_hr <= 0:

        st.error(
            "Maximum Heart Rate must be greater than 0."
        )

        st.stop()

    # =====================================================
    # INPUT DATA
    # =====================================================

    input_data = {

        "Age": age,

        "Sex": sex,

        "ChestPainType": chest_pain,

        "RestingBP": resting_bp,

        "Cholesterol": cholesterol,

        "FastingBS": fasting_bs,

        "RestingECG": resting_ecg,

        "MaxHR": max_hr,

        "ExerciseAngina": exercise_angina,

        "Oldpeak": oldpeak,

        "ST_Slope": st_slope
    }

    input_df = pd.DataFrame(
        [input_data]
    )

    # =====================================================
    # HANDLE INVALID ZERO VALUES
    # =====================================================

    if resting_bp == 0:

        input_df["RestingBP"] = (
            input_df["RestingBP"]
            .replace(0, float("nan"))
        )

    if cholesterol == 0:

        input_df["Cholesterol"] = (
            input_df["Cholesterol"]
            .replace(0, float("nan"))
        )

    # =====================================================
    # FEATURE ENGINEERING
    # =====================================================

    input_df = feature_engineering(
        input_df
    )

    # =====================================================
    # TRANSFORMATION
    # =====================================================

    try:

        transformed_data = (
            preprocessor.transform(
                input_df
            )
        )

    except Exception as e:

        st.error(
            f"Preprocessing Error: {e}"
        )

        st.stop()

    # =====================================================
    # MODEL PREDICTION
    # =====================================================

    try:

        prediction = model.predict(
            transformed_data
        )[0]

    except Exception as e:

        st.error(
            f"Prediction Error: {e}"
        )

        st.stop()

    # =====================================================
    # PROBABILITY
    # =====================================================

    probability = None

    if hasattr(
        model,
        "predict_proba"
    ):

        probability = (
            model.predict_proba(
                transformed_data
            )[0][1]
        )

    # =====================================================
    # DISPLAY RESULT
    # =====================================================

    st.divider()

    st.subheader(
        "Prediction Result"
    )

    if prediction == 1:

        st.error(
            "⚠️ High Risk: Heart Disease"
        )

    else:

        st.success(
            "✅ Low Risk: No Heart Disease"
        )

    # =====================================================
    # PROBABILITY
    # =====================================================

    if probability is not None:

        probability_percent = (
            probability * 100
        )

        st.metric(
            "Heart Disease Probability",
            f"{probability_percent:.2f}%"
        )

        st.progress(
            float(probability)
        )

    # =====================================================
    # INPUT SUMMARY
    # =====================================================

    with st.expander(
        "View Patient Information"
    ):

        st.dataframe(
            input_df,
            use_container_width=True
        )