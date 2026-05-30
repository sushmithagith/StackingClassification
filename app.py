import streamlit as st
import joblib
import numpy as np

model = joblib.load("stack_classifier.pkl")

st.title("Stacking Classification - Iris Dataset")

sepal_length = st.number_input(
    "Sepal Length"
)

sepal_width = st.number_input(
    "Sepal Width"
)

petal_length = st.number_input(
    "Petal Length"
)

petal_width = st.number_input(
    "Petal Width"
)

if st.button("Predict"):

    data = np.array([
        [
            sepal_length,
            sepal_width,
            petal_length,
            petal_width
        ]
    ])

    prediction = model.predict(data)

    classes = {
        0:"Setosa",
        1:"Versicolor",
        2:"Virginica"
    }

    st.success(
        f"Predicted Flower : {classes[prediction[0]]}"
    )