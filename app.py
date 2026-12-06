
import streamlit as st
import pandas as pd
import joblib

FEATURES = [
    'Pclass',
    'Sex',
    'Age',
    'SibSp',
    'Parch',
    'Fare',
    'Embarked'
]

@st.cache_resource
def load_model():
    return joblib.load("model.joblib")

st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢"
)

st.title("🚢 Titanic Survival Prediction")

st.write(
    "Enter passenger details to predict "
    "the estimated survival probability."
)

st.subheader("Passenger Information")

pclass = st.selectbox(
    "Ticket Class",
    [1, 2, 3]
)

sex = st.radio(
    "Sex",
    ["female", "male"]
)

age = st.slider(
    "Age",
    1, 80, 30
)

sibsp = st.slider(
    "Number of Siblings/Spouses",
    0, 8, 0
)

parch = st.slider(
    "Number of Parents/Children",
    0, 6, 0
)

fare = st.slider(
    "Ticket Fare",
    0.0, 500.0, 30.0
)

embarked = st.selectbox(
    "Port of Embarkation",
    ["S", "C", "Q"]
)

if st.button("Predict Survival"):

    try:
        model = load_model()

        data = pd.DataFrame(
            [[pclass, sex, age, sibsp,
              parch, fare, embarked]],
            columns=FEATURES
        )

        prediction = model.predict(data)[0]

        probability = model.predict_proba(data)[0][1]

        st.metric(
            "Estimated Survival Probability",
            f"{probability:.1%}"
        )

        if prediction == 1:
            st.success("Prediction: Survived")
        else:
            st.error("Prediction: Did Not Survive")

    except FileNotFoundError:
        st.error("Model file is missing.")

    except Exception as e:
        st.error(f"Prediction error: {e}")

st.caption(
    "Educational project using the historical Titanic dataset. "
    "Predictions are estimates, not facts."
)
