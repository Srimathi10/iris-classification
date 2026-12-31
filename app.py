
import streamlit as st
import joblib
import numpy as np

# Load trained model
saved_data = joblib.load("model.pkl")

model = saved_data["model"]
target_names = saved_data["target_names"]

# Page title
st.title("Iris Flower Classification")
st.write("Enter flower measurements to predict its species.")

# User inputs
sepal_length = st.number_input(
    "Sepal Length (cm)", 0.0, 10.0, 5.1
)

sepal_width = st.number_input(
    "Sepal Width (cm)", 0.0, 10.0, 3.5
)

petal_length = st.number_input(
    "Petal Length (cm)", 0.0, 10.0, 1.4
)

petal_width = st.number_input(
    "Petal Width (cm)", 0.0, 10.0, 0.2
)

# Prediction button
if st.button("Predict Flower"):

    input_data = np.array([[
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
    ]])

    prediction = model.predict(input_data)

    result = target_names[prediction[0]]

    st.success(f"Predicted Flower: {result}")
