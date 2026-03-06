import streamlit as st
import pickle
import pandas as pd


# Load model and transformers
@st.cache_resource
def load_models():
    with open("streamlit\\svm_model.pkl", "rb") as f:
        model = pickle.load(f)

    with open("streamlit\\le_transformer.pkl", "rb") as f:
        le = pickle.load(f)

    with open("streamlit\\scaler_transformer.pkl", "rb") as f:
        scaler = pickle.load(f)

    return model, le, scaler


model, le, scaler = load_models()


# Prediction function
def predict_purchase(gender, age, salary):

    input_df = pd.DataFrame([{"Gender": gender, "Age": age, "EstimatedSalary": salary}])

    input_df["Gender"] = le.transform(input_df["Gender"])

    scaled = scaler.transform(input_df[["Age", "EstimatedSalary"]])

    scaled_df = pd.DataFrame(scaled, columns=["Age", "EstimatedSalary"])

    final_input = pd.concat([input_df[["Gender"]], scaled_df], axis=1)

    prediction = model.predict(final_input)

    return "Purchased" if prediction[0] == 1 else "Not Purchased"


# Streamlit UI
st.title("Customer Purchase Prediction")

st.write("This app predicts whether a customer will purchase a product.")

gender = st.selectbox("Select Gender", ["Male", "Female"])

age = st.slider("Select Age", 18, 60, 30)

salary = st.number_input(
    "Estimated Salary", min_value=10000, max_value=200000, value=50000
)


if st.button("Predict"):

    result = predict_purchase(gender, age, salary)

    st.subheader("Prediction Result")

    if result == "Purchased":
        st.success(result)
    else:
        st.error(result)
