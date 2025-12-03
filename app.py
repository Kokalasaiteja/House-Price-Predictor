import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import PolynomialFeatures

# Load the trained model and features
model = joblib.load('ridge_model.pkl')
features = joblib.load('features.pkl')

# Load original data for reference
df = pd.read_csv('Housing.csv')

# Custom CSS for premium UI
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&display=swap');

* {
    font-family: 'Poppins', sans-serif;
}

.main {
    background: linear-gradient(135deg, #f8fafc 0%, #e2e8f0 100%);
    min-height: 100vh;
    padding: 0 !important;
}

.stApp {
    max-width: 100%;
    margin: 0;
    background: transparent;
}

.header {
    background: linear-gradient(135deg, #3478f7 0%, #f8fafc 100%);
    border-radius: 20px;
    padding: 2rem;
    margin: 2rem auto;
    max-width: 1000px;
    box-shadow: 0 10px 30px rgba(0,0,0,0.08);
    border: 1px solid rgba(255,255,255,0.8);
    display: flex;
    align-items: center;
    justify-content: space-between;
    backdrop-filter: blur(10px);
}

.header-content {
    display: flex;
    align-items: center;
    gap: 1.5rem;
}

.header-icon {
    font-size: 2.5rem;
    color: #3478f7;
}

.header-text h1 {
    font-size: 1.8rem;
    font-weight: 700;
    color: #1e293b;
    margin: 0;
    line-height: 1.2;
}

.header-text p {
    font-size: 0.95rem;
    color: white;
    margin: 0.25rem 0 0 0;
    font-weight: 400;
}

.header-actions {
    display: flex;
    gap: 1rem;
    align-items: center;
}

.hero-card {
    background: white;
    border-radius: 24px;
    overflow: hidden;
    box-shadow: 0 20px 40px rgba(0,0,0,0.1);
    margin: 2rem auto;
    max-width: 1000px;
}

.hero-image {
    width: 100%;
    height: 400px;
    object-fit: cover;
    position: relative;
}

.hero-overlay {
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    bottom: 0;
    background: linear-gradient(45deg, rgba(52, 120, 247, 0.15), rgba(52, 120, 247, 0.25));
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
    text-align: center;
    padding: 2rem;
}

.hero-title {
    font-size: 3rem;
    font-weight: 700;
    color: white;
    margin-bottom: 1rem;
    text-shadow: 0 2px 4px rgba(0,0,0,0.3);
    line-height: 1.1;
}

.hero-subtitle {
    font-size: 1.3rem;
    font-weight: 400;
    color: white;
    text-shadow: 0 2px 4px rgba(0,0,0,0.3);
    max-width: 600px;
    line-height: 1.4;
}

.form-card {
    background: white;
    border-radius: 24px;
    padding: 3rem;
    box-shadow: 0 20px 40px rgba(0,0,0,0.1);
    margin: 2rem auto;
    max-width: 1000px;
    border: 1px solid rgba(255,255,255,0.8);
}

.form-title {
    font-size: 2rem;
    font-weight: 600;
    color: #1e293b;
    text-align: center;
    margin-bottom: 2.5rem;
}

.input-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 1.5rem;
    margin-bottom: 2rem;
}

.input-group {
    display: flex;
    flex-direction: column;
}

.input-label {
    display: flex;
    align-items: center;
    font-weight: 500;
    color: #374151;
    margin-bottom: 0.5rem;
    font-size: 0.95rem;
}

.input-icon {
    margin-right: 0.5rem;
    color: #3478f7;
    font-size: 1.1rem;
}

.stNumberInput input, .stSelectbox select {
    border: 2px solid #e2e8f0;
    border-radius: 12px;
    padding: 0.875rem 1rem;
    font-size: 1rem;
    font-weight: 400;
    transition: all 0.3s ease;
    background: #f8fafc;
    height: 48px;
}

.stNumberInput input:focus, .stSelectbox select:focus {
    border-color: #3478f7;
    box-shadow: 0 0 0 3px rgba(52, 120, 247, 0.1);
    background: white;
}

.stNumberInput, .stSelectbox {
    margin-bottom: 0;
}

.full-width-input {
    grid-column: 1 / -1;
}

button:not(:disabled), [role="button"]:not(:disabled) {
    cursor: pointer;
    background-color: darkorange;
    color: white;
    border-radius: 10px;
    box-shadow: 0 0 5px 2px;
}

.predict-btn {
    background: blue;
    color: white;
    border: none;
    border-radius: 16px;
    padding: 1.25rem 3rem;
    font-size: 1.1rem;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.3s ease;
    width: 100%;
    margin-top: 1rem;
    box-shadow: 0 8px 25px rgba(99, 102, 241, 0.4), 0 4px 10px rgba(0, 0, 0, 0.1);
    text-shadow: 0 1px 2px rgba(0, 0, 0, 0.2);
}

.predict-btn:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 20px rgba(52, 120, 247, 0.4);
}

.result-card {
    background: linear-gradient(135deg, #10b981 0%, #059669 100%);
    color: white;
    border-radius: 20px;
    padding: 3rem;
    text-align: center;
    margin: 2rem auto;
    max-width: 600px;
    box-shadow: 0 20px 40px rgba(16, 185, 129, 0.3);
    animation: slideIn 0.6s ease-out;
}

.result-title {
    font-size: 1.2rem;
    font-weight: 500;
    margin-bottom: 1rem;
    opacity: 0.9;
}

.result-price {
    font-size: 3.5rem;
    font-weight: 700;
    margin-bottom: 0.5rem;
    line-height: 1;
}

.result-description {
    font-size: 1rem;
    font-weight: 400;
    opacity: 0.9;
}

@keyframes slideIn {
    from {
        opacity: 0;
        transform: translateY(30px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

.dataset-card {
    background: white;
    border-radius: 20px;
    padding: 2.5rem;
    margin: 2rem auto;
    max-width: 1000px;
    box-shadow: 0 15px 35px rgba(0,0,0,0.08);
}

.section-title {
    color: #1e293b;
    font-size: 1.8rem;
    font-weight: 600;
    margin-bottom: 1.5rem;
    text-align: center;
}

.stDataFrame {
    border-radius: 12px;
    box-shadow: 0 4px 12px rgba(0,0,0,0.05);
}

.stDataFrame > div {
    overflow: visible !important;
}

.stDataFrame thead th {
    background: #f1f5f9;
    font-weight: 600;
    color: #374151;
    padding: 1rem;
}

.stDataFrame tbody td {
    padding: 0.875rem 1rem;
    border-bottom: 1px solid #e2e8f0;
}

/* Hide Streamlit elements */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
.stDeployButton {display: none;}

/* Remove white containers */
[data-testid="stElementContainer"] {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
    margin: 0 !important;
}

/* Dark mode support */
[data-theme="dark"] .hero-card,
[data-theme="dark"] .form-card,
[data-theme="dark"] .dataset-card {
    background: #1e1e1e !important;
    border: 1px solid #333 !important;
}

[data-theme="dark"] .hero-title,
[data-theme="dark"] .hero-subtitle {
    color: #ffffff !important;
}

[data-theme="dark"] .form-title,
[data-theme="dark"] .section-title {
    color: #ffffff !important;
}

[data-theme="dark"] .input-label {
    color: #e2e8f0 !important;
}

[data-theme="dark"] .stNumberInput input,
[data-theme="dark"] .stSelectbox select {
    background: #2d3748 !important;
    border-color: #4a5568 !important;
    color: #ffffff !important;
}

[data-theme="dark"] .stNumberInput input:focus,
[data-theme="dark"] .stSelectbox select:focus {
    background: #1a202c !important;
    border-color: #3478f7 !important;
}

[data-theme="dark"] .stDataFrame thead th {
    background: #2d3748 !important;
    color: #ffffff !important;
}

[data-theme="dark"] .stDataFrame tbody td {
    color: #e2e8f0 !important;
    border-bottom-color: #4a5568 !important;
}

[data-theme="dark"] .main {
    background: linear-gradient(135deg, #1a202c 0%, #2d3748 100%) !important;
}

@media (max-width: 768px) {
    .input-grid {
        grid-template-columns: 1fr;
        gap: 1rem;
    }

    .hero-title {
        font-size: 2.5rem;
    }

    .hero-subtitle {
        font-size: 1.1rem;
    }

    .form-card {
        padding: 2rem;
        margin: 1rem;
    }

    .result-card {
        padding: 2rem;
        margin: 1rem;
    }

    .dataset-card {
        padding: 2rem;
        margin: 1rem;
    }
}
</style>
""", unsafe_allow_html=True)

# Header Section
st.markdown("""
<div class="header">
    <div class="header-content">
        <div class="header-icon">🏠</div>
        <div class="header-text">
            <h1>Smart Property Valuer</h1>
            <p>AI-Powered Real Estate Intelligence</p>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# Hero Section
st.markdown("""
<div class="hero-card">
    <div style="position: relative;">
        <img src="https://images.unsplash.com/photo-1564013799919-ab600027ffc6?ixlib=rb-4.0.3&auto=format&fit=crop&w=1200&q=80" class="hero-image" alt="Modern House">
        <div class="hero-overlay">
            <div class="hero-title">House Price Predictor</div>
            <div class="hero-subtitle">Get accurate AI-powered price estimates for your dream home</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# Form Section
st.markdown('<div class="form-title">Property Details</div>', unsafe_allow_html=True)

# Input Grid
st.markdown('<div class="input-grid">', unsafe_allow_html=True)

# Area
st.markdown('<div class="input-group full-width-input">', unsafe_allow_html=True)
st.markdown('<label class="input-label"><span class="input-icon">📐</span> Area (sq ft)</label>', unsafe_allow_html=True)
area = st.number_input("", min_value=1000, max_value=20000, value=5000, key="area", label_visibility="collapsed")
st.markdown('</div>', unsafe_allow_html=True)

# Bedrooms and Bathrooms
st.markdown('<div class="input-group">', unsafe_allow_html=True)
st.markdown('<label class="input-label"><span class="input-icon">🛏️</span> Bedrooms</label>', unsafe_allow_html=True)
bedrooms = st.number_input("", min_value=1, max_value=6, value=3, key="bedrooms", label_visibility="collapsed")
st.markdown('</div>', unsafe_allow_html=True)

st.markdown('<div class="input-group">', unsafe_allow_html=True)
st.markdown('<label class="input-label"><span class="input-icon">🚿</span> Bathrooms</label>', unsafe_allow_html=True)
bathrooms = st.number_input("", min_value=1, max_value=4, value=2, key="bathrooms", label_visibility="collapsed")
st.markdown('</div>', unsafe_allow_html=True)

# Stories and Parking
st.markdown('<div class="input-group">', unsafe_allow_html=True)
st.markdown('<label class="input-label"><span class="input-icon">🏠</span> Stories</label>', unsafe_allow_html=True)
stories = st.number_input("", min_value=1, max_value=4, value=2, key="stories", label_visibility="collapsed")
st.markdown('</div>', unsafe_allow_html=True)

st.markdown('<div class="input-group">', unsafe_allow_html=True)
st.markdown('<label class="input-label"><span class="input-icon">🚗</span> Parking</label>', unsafe_allow_html=True)
parking = st.number_input("", min_value=0, max_value=3, value=1, key="parking", label_visibility="collapsed")
st.markdown('</div>', unsafe_allow_html=True)

# Main Road and Guest Room
st.markdown('<div class="input-group">', unsafe_allow_html=True)
st.markdown('<label class="input-label"><span class="input-icon">🛣️</span> Main Road</label>', unsafe_allow_html=True)
mainroad = st.selectbox("", ["yes", "no"], key="mainroad", label_visibility="collapsed")
st.markdown('</div>', unsafe_allow_html=True)

st.markdown('<div class="input-group">', unsafe_allow_html=True)
st.markdown('<label class="input-label"><span class="input-icon">🏡</span> Guest Room</label>', unsafe_allow_html=True)
guestroom = st.selectbox("", ["yes", "no"], key="guestroom", label_visibility="collapsed")
st.markdown('</div>', unsafe_allow_html=True)

# Basement and Hot Water Heating
st.markdown('<div class="input-group">', unsafe_allow_html=True)
st.markdown('<label class="input-label"><span class="input-icon">🏗️</span> Basement</label>', unsafe_allow_html=True)
basement = st.selectbox("", ["yes", "no"], key="basement", label_visibility="collapsed")
st.markdown('</div>', unsafe_allow_html=True)

st.markdown('<div class="input-group">', unsafe_allow_html=True)
st.markdown('<label class="input-label"><span class="input-icon">🔥</span> Hot Water Heating</label>', unsafe_allow_html=True)
hotwaterheating = st.selectbox("", ["yes", "no"], key="hotwaterheating", label_visibility="collapsed")
st.markdown('</div>', unsafe_allow_html=True)

# Air Conditioning and Preferred Area
st.markdown('<div class="input-group">', unsafe_allow_html=True)
st.markdown('<label class="input-label"><span class="input-icon">❄️</span> Air Conditioning</label>', unsafe_allow_html=True)
airconditioning = st.selectbox("", ["yes", "no"], key="airconditioning", label_visibility="collapsed")
st.markdown('</div>', unsafe_allow_html=True)

st.markdown('<div class="input-group">', unsafe_allow_html=True)
st.markdown('<label class="input-label"><span class="input-icon">⭐</span> Preferred Area</label>', unsafe_allow_html=True)
prefarea = st.selectbox("", ["yes", "no"], key="prefarea", label_visibility="collapsed")
st.markdown('</div>', unsafe_allow_html=True)

# Furnishing Status (full width)
st.markdown('<div class="input-group full-width-input">', unsafe_allow_html=True)
st.markdown('<label class="input-label"><span class="input-icon">🪑</span> Furnishing Status</label>', unsafe_allow_html=True)
furnishingstatus = st.selectbox("", ["unfurnished", "semi-furnished", "furnished"], key="furnishingstatus", label_visibility="collapsed")
st.markdown('</div>', unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)  # Close input-grid

# Predict Button
if st.button("Get Price Estimate", key="predict", help="Click to get your property price prediction"):
    # Encode inputs
    mainroad_enc = 1 if mainroad == "yes" else 0
    guestroom_enc = 1 if guestroom == "yes" else 0
    basement_enc = 1 if basement == "yes" else 0
    hotwaterheating_enc = 1 if hotwaterheating == "yes" else 0
    airconditioning_enc = 1 if airconditioning == "yes" else 0
    prefarea_enc = 1 if prefarea == "yes" else 0
    furnishing_map = {"unfurnished": 0, "semi-furnished": 1, "furnished": 2}
    furnishingstatus_enc = furnishing_map[furnishingstatus]

    # Feature engineering
    numeric_cols = ['area', 'bedrooms', 'bathrooms', 'stories', 'parking']
    poly = PolynomialFeatures(degree=2, include_bias=False)
    poly_features = poly.fit_transform([[area, bedrooms, bathrooms, stories, parking]])
    poly_feature_names = poly.get_feature_names_out(numeric_cols)
    area_bedrooms = area * bedrooms
    area_bathrooms = area * bathrooms

    # Create input array
    input_data = [area, bedrooms, bathrooms, stories, mainroad_enc, guestroom_enc, basement_enc,
                  hotwaterheating_enc, airconditioning_enc, parking, prefarea_enc, furnishingstatus_enc] + \
                 list(poly_features[0]) + [area_bedrooms, area_bathrooms]

    prediction = model.predict([input_data])

    # Display result
    st.markdown(f"""
    <div class="result-card">
        <div class="result-title">Estimated Property Value</div>
        <div class="result-price">₹{prediction[0]:,.0f}</div>
        <div class="result-description">Based on current market analysis and property features</div>
    </div>
    """, unsafe_allow_html=True)

# Dataset Overview Section
st.markdown('<div class="section-title">📊 Dataset Overview</div>', unsafe_allow_html=True)
st.dataframe(df.head(10), use_container_width=True)
st.markdown('</div>', unsafe_allow_html=True)

# Model Performance Section
st.markdown('<div class="section-title">🤖 Model Performance</div>', unsafe_allow_html=True)
st.markdown("""
<div style="color: #64748b; font-size: 1rem; line-height: 1.6; text-align: center;">
The model uses Ridge Regression with polynomial features and interaction terms for accurate predictions.
Trained on the Housing dataset with features engineered for better accuracy.
</div>
""", unsafe_allow_html=True)
st.markdown('</div>', unsafe_allow_html=True)

# NOTE
st.markdown('<div class="section-title">📝 NOTE</div>', unsafe_allow_html=True)
st.markdown("""
<div style="color: #64748b; font-size: 1rem; line-height: 1.6; text-align: center;">
The website should be displayed in light mode, be careful that the website doesn't look good in dark mode.
</div>
""", unsafe_allow_html=True)
st.markdown('</div>', unsafe_allow_html=True)
