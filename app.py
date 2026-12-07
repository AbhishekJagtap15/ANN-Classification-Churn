import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
import tensorflow as tf
import pickle

model = tf.keras.models.load_model('model.h5')

with open('label_encoder_gender.pkl', 'rb') as f:
    label_encoder_gender = pickle.load(f)

with open('onehot_encoder_geography.pkl', 'rb') as f:
    onehot_encoder_geography = pickle.load(f)

with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

st.title("Bank Customer Churn Prediction")

geography = st.selectbox("Select Geography", ["France", "Spain", "Germany"])
gender = st.selectbox("Select Gender", ["Male", "Female"])
age = st.number_input("Enter Age", min_value=18, max_value=100, value=30)
balance = st.number_input("Enter Balance", min_value=0.0, value=1000.0)
credit_score = st.number_input("Enter Credit Score", min_value=300, max_value=850, value=600)
estimated_salary = st.number_input("Enter Estimated Salary", min_value=0.0, value=50000.0)
tenure = st.number_input("Enter Tenure (in years)", min_value=0, max_value=10, value=3)
num_of_products = st.number_input("Enter Number of Products", min_value=1, max_value=4, value=1)
has_cr_card = st.selectbox("Has Credit Card?", [0,1])
is_active_member = st.selectbox("Is Active Member?", [0,1])

input_data = pd.DataFrame({
    'Geography': [geography],
    'Gender': [gender],
    'Age': [age],
    'Balance': [balance],
    'CreditScore': [credit_score],
    'EstimatedSalary': [estimated_salary],
    'Tenure': [tenure],
    'NumOfProducts': [num_of_products],
    'HasCrCard': [has_cr_card],
    'IsActiveMember': [is_active_member]
})

geography_encoded = onehot_encoder_geography.transform(input_data[['Geography']]).toarray()
geography_encoded_df = pd.DataFrame(geography_encoded, columns=onehot_encoder_geography.get_feature_names_out(['Geography']))


input_data['Gender'] = label_encoder_gender.transform(input_data['Gender'])

input_data = pd.concat([input_data.drop('Geography', axis=1), geography_encoded_df], axis=1)

# Match the column order the scaler was fitted with
input_data = input_data[scaler.feature_names_in_]

input_data_scaled = scaler.transform(input_data)

prediction = model.predict(input_data_scaled)
prediction_probability = prediction[0][0]

if prediction_probability > 0.5:
    st.write("The customer is likely to leave the bank.")
else:
    st.write("The customer is likely to stay with the bank.")


st.write("Prediction Probability: {:.2f}".format(prediction_probability))   