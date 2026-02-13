import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import numpy as np

# Load dataset
df = pd.read_csv(r'C:\Users\Faisal\Desktop\vishesh\HPM\house_dataset.csv')

# Streamlit App Title
st.title("HOUSE PRICE PREDICTION MODEL")

# Check if 'area' and 'price' columns exist
if 'area' in df.columns and 'price' in df.columns:
    # Create new columns for 'bedrooms', 'bathrooms', 'living_area', 'basement' if they don't exist
    if 'bedrooms' not in df.columns:
        df['bedrooms'] = np.random.randint(1, 6, size=len(df)) 
    if 'bathrooms' not in df.columns:
        df['bathrooms'] = np.random.randint(1, 4, size=len(df))  
    if 'living_area' not in df.columns:
        df['living_area'] = np.random.randint(500, 3000, size=len(df))  # Add 'living_area' as a random value
    if 'basement' not in df.columns:
        df['basement'] = np.random.randint(0, 2, size=len(df))  # Binary value for 'basement' (0 or 1)

    # Define features and target
    features = df[['area', 'bedrooms', 'bathrooms', 'living_area', 'basement']]
    target = df['price']

    # Split the dataset into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(features, target, test_size=0.2, random_state=42)
    
    # Train a Linear Regression model
    reg = LinearRegression()
    reg.fit(X_train, y_train)

    # User input section
    area_input = st.number_input("Enter area (sqft):", min_value=0)
    bedrooms_input = st.number_input("Enter number of bedrooms:", min_value=1, max_value=9)
    bathrooms_input = st.number_input("Enter number of bathrooms:", min_value=1, max_value=5)
    living_area_input = st.number_input("Enter living area (sqft):", min_value=50, max_value=3000)
    basement_input = st.selectbox("Basement (1: Yes, 0: No):", (1, 0))

    # Prediction button
    if st.button("Predict"):
        prediction = reg.predict([[area_input, bedrooms_input, bathrooms_input, living_area_input, basement_input]])
        prediction=prediction*11
        st.write(f"Predicted price: ₹{prediction[0]:,.2f}")
else:
    st.error("The dataset does not contain the required columns 'area' and 'price'.")
