import streamlit as st
import joblib
import pandas as pd

st.set_page_config(
    page_title="Smart Customer Segmentation",
    page_icon="🛍️",
    layout="centered"
)

model = joblib.load("customer_segmentation_kmeans.pkl")
cluster_names = joblib.load("cluster_names.pkl")

st.title("🛍️ Smart Customer Segmentation")
st.write("Identify customer segments using AI-powered K-Means clustering.")

income = st.number_input(
    "Annual Income (k$)",
    min_value=0,
    max_value=150,
    value=60
)

spending = st.slider(
    "Spending Score (1-100)",
    min_value=1,
    max_value=100,
    value=50
)

if st.button("Predict Segment"):

    input_data = pd.DataFrame({
        "Annual Income (k$)": [income],
        "Spending Score (1-100)": [spending]
    })

    cluster = model.predict(input_data)[0]
    segment = cluster_names[cluster]

    st.success(f"Customer Segment: {segment}")

    recommendations = {
        "Premium Customer": "Offer VIP rewards, premium products and exclusive discounts.",
        "Average Customer": "Recommend popular products and seasonal offers.",
        "High-Spending Budget Customer": "Provide loyalty rewards and bundle offers.",
        "High-Income Low-Spending Customer": "Target with personalized promotions to increase spending.",
        "Budget Customer": "Offer discounts and value-for-money products."
    }

    st.info(recommendations[segment])