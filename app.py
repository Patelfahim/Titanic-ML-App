import os
import joblib
import pandas as pd
import streamlit as st

FEATURES = ["pclass", "sex", "age", "fare"]
MODEL_PATH = "model.joblib"

st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered"
)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

st.title("🚢 Titanic Survival Predictor")
st.write(
    "Enter passenger details to see the prediction from the "
    "Decision Tree model trained in Project 04."
)
st.info(
    "Educational demonstration only. The prediction is based on "
    "historical Titanic data and is not a guarantee."
)

st.subheader("Passenger Details")

with st.form("passenger_form"):
    pclass = st.selectbox(
        "Passenger class",
        options=[1, 2, 3],
        format_func=lambda value: {
            1: "1st Class",
            2: "2nd Class",
            3: "3rd Class"
        }[value]
    )

    sex_label = st.radio("Sex", ["Female", "Male"], horizontal=True)
    age = st.slider("Age", min_value=1, max_value=80, value=30)
    fare = st.number_input(
        "Fare",
        min_value=0.0,
        max_value=600.0,
        value=32.0,
        step=1.0
    )

    submitted = st.form_submit_button(
        "Predict survival",
        use_container_width=True
    )

if submitted:
    if not os.path.isfile(MODEL_PATH):
        st.error(
            "The model file 'model.joblib' is missing. "
            "Place it in the same folder as app.py."
        )
    else:
        try:
            model = load_model()

            # Project 04 encoding: Female = 1, Male = 0
            sex_value = 1 if sex_label == "Female" else 0

            # Keep the exact feature order used to train the model.
            input_data = pd.DataFrame(
                [[pclass, sex_value, age, fare]],
                columns=FEATURES
            )

            prediction = int(model.predict(input_data)[0])
            probabilities = model.predict_proba(input_data)[0]
            survived_probability = float(probabilities[list(model.classes_).index(1)])

            st.subheader("Prediction")
            st.metric(
                "Estimated survival probability",
                f"{survived_probability:.1%}"
            )
            st.progress(survived_probability)

            if prediction == 1:
                st.success("The model predicts: Survived")
            else:
                st.warning("The model predicts: Did not survive")

            with st.expander("View submitted passenger data"):
                st.dataframe(input_data, use_container_width=True)

        except Exception as error:
            st.error(
                "The prediction could not be generated. "
                "Check that model.joblib is the Project 04 model "
                "and that the required package versions are installed."
            )
            st.caption(f"Technical details: {error}")

st.divider()
st.caption("InternCircle | Project 05 | Data Science & AI")
