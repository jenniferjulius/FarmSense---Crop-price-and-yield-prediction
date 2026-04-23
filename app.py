"""
INTEGRATED STREAMLIT APP: Crop Yield Prediction + Price Forecasting
Combines model.py (yield) and pmodel.py (price) into one unified dashboard.
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import json
import os
import sys
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')
from pathlib import Path
import base64

# Import custom model classes
try:
    from model import CropYieldPredictor
    YIELD_MODEL_AVAILABLE = True
except ImportError:
    YIELD_MODEL_AVAILABLE = False
    st.error("CropYieldPredictor not found. Make sure model.py is in the same directory.")

# For price model we'll load saved artifacts directly (similar to papp.py)
# but we also need to import the class for potential retraining?
# We'll follow papp.py's approach: load from saved_models folder.

# Page config
st.set_page_config(
    page_title="🌾 FarmSense Pro - Yield & Price",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS (combined from both apps)
st.markdown("""
<style>
    .main-header { font-size: 2.5rem; color: #2E7D32; text-align: center; margin-bottom: 1rem; }
    .sub-header { font-size: 1.5rem; color: #388E3C; margin-top: 2rem; margin-bottom: 1rem; }
    .metric-card { background-color: #f9f9f9; padding: 1rem; border-radius: 10px; border-left: 5px solid #4CAF50; margin-bottom: 1rem; }
    .prediction-card { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 2rem; border-radius: 15px; text-align: center; margin: 1rem 0; }
    .price-tag { font-size: 2.5rem; font-weight: bold; }
    .stButton>button { background-color: #4CAF50; color: white; font-weight: bold; border-radius: 5px; padding: 0.5rem 2rem; transition: all 0.3s; }
    .stButton>button:hover { background-color: #388E3C; transform: translateY(-2px); box-shadow: 0 5px 15px rgba(0,0,0,0.2); }
    .feature-importance { padding: 1rem; border-radius: 10px; background-color: #f0f2f6; margin: 0.5rem 0; }
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------
# Model Loaders
# ------------------------------------------------------------
@st.cache_resource
def load_yield_model():
    """Load CropYieldPredictor with trained models from 'models/'"""
    if not YIELD_MODEL_AVAILABLE:
        return None
    predictor = CropYieldPredictor()
    success = predictor.load_models('models/')
    if success:
        return predictor
    else:
        return None

@st.cache_resource
def load_price_models():
    """Load price prediction models from 'saved_models/' (latest folder)"""
    model_dir = Path("saved_models")
    if not model_dir.exists():
        return None
    model_folders = list(model_dir.glob("farmsense_*"))
    if not model_folders:
        return None
    latest_model = max(model_folders, key=lambda x: x.stat().st_mtime)
    
    models = {}
    try:
        with open(latest_model / "farmsense_high_accuracy.pkl", 'rb') as f:
            models['model'] = pickle.load(f)
        with open(latest_model / "scaler.pkl", 'rb') as f:
            models['scaler'] = pickle.load(f)
        with open(latest_model / "label_encoders.pkl", 'rb') as f:
            models['encoders'] = pickle.load(f)
        with open(latest_model / "feature_names.json", 'r') as f:
            models['feature_names'] = json.load(f)
        with open(latest_model / "metadata.json", 'r') as f:
            models['metadata'] = json.load(f)
        
        # Optional price regression model
        price_model_path = latest_model / "price_prediction_model.pkl"
        if price_model_path.exists():
            with open(price_model_path, 'rb') as f:
                models['price_model'] = pickle.load(f)
            with open(latest_model / "price_scaler.pkl", 'rb') as f:
                models['price_scaler'] = pickle.load(f)
        return models
    except Exception as e:
        st.error(f"Error loading price models: {e}")
        return None

# ------------------------------------------------------------
# Helper functions (from papp.py)
# ------------------------------------------------------------
def get_trend_meaning(trend_value):
    trend_map = {
        0: {'name': 'Low', 'description': '📉 Decreasing trend', 'recommendation': 'Consider selling now', 'color': '#4CAF50', 'action': 'Sell', 'confidence_text': 'Prices expected to decrease'},
        1: {'name': 'Medium', 'description': '➡️ Stable trend', 'recommendation': 'Monitor market', 'color': '#FF9800', 'action': 'Hold', 'confidence_text': 'Prices expected to remain stable'},
        2: {'name': 'High', 'description': '📈 Increasing trend', 'recommendation': 'Good time to hold', 'color': '#F44336', 'action': 'Buy/Hold', 'confidence_text': 'Prices expected to increase'}
    }
    return trend_map.get(trend_value, {'name': 'Unknown', 'description': '', 'recommendation': '', 'color': '#808080', 'action': 'Wait', 'confidence_text': ''})

def calculate_price_estimate(input_data, trend_value):
    base_price = input_data['previous_price']
    demand_factor = input_data['demand_index'] / (input_data['supply_index'] + 0.001)
    temp_optimal = 1 - abs(input_data['temperature_c'] - 25) / 40
    rain_optimal = 1 - abs(input_data['rainfall_mm'] - 700) / 1500
    weather_factor = (temp_optimal + rain_optimal) / 2
    month = input_data['month']
    if month in [6,7,8]:
        seasonal_factor = 1.15
    elif month in [12,1,2]:
        seasonal_factor = 0.9
    else:
        seasonal_factor = 1.05
    trend_adjustment = {0:0.85, 1:1.0, 2:1.15}[trend_value]
    estimated_price = base_price * demand_factor * weather_factor * seasonal_factor * trend_adjustment
    confidence = 0.15
    lower = estimated_price * (1 - confidence)
    upper = estimated_price * (1 + confidence)
    return {
        'estimated_price': round(estimated_price,2),
        'price_range': (round(lower,2), round(upper,2)),
        'lower_bound': round(lower,2),
        'upper_bound': round(upper,2)
    }

# ------------------------------------------------------------
# Main App
# ------------------------------------------------------------
def main():
    st.markdown('<h1 class="main-header">🌾 FarmSense Pro: Yield & Price Intelligence</h1>', unsafe_allow_html=True)
    
    # Sidebar navigation
    with st.sidebar:
        st.image("https://cdn-icons-png.flaticon.com/512/3135/3135715.png", width=100)
        st.markdown("---")
        app_mode = st.radio("Navigate to", ["🏠 Dashboard", "🌱 Yield Prediction", "💰 Price Forecasting", "📊 Market Insights", "⚙️ Model Info"])
        st.markdown("---")
        st.caption("© 2025 FarmSense AI")
    
    # Load models (cached)
    yield_model = load_yield_model()
    price_models = load_price_models()
    
    # Display model status in sidebar
    with st.sidebar:
        st.markdown("### Model Status")
        if yield_model:
            st.success("✅ Yield model loaded")
        else:
            st.warning("⚠️ Yield model not loaded")
        if price_models:
            st.success("✅ Price model loaded")
        else:
            st.warning("⚠️ Price model not loaded")
    
    # Route to selected page
    if app_mode == "🏠 Dashboard":
        show_dashboard(yield_model, price_models)
    elif app_mode == "🌱 Yield Prediction":
        show_yield_prediction(yield_model)
    elif app_mode == "💰 Price Forecasting":
        show_price_forecasting(price_models)
    elif app_mode == "📊 Market Insights":
        show_market_insights(price_models)
    elif app_mode == "⚙️ Model Info":
        show_model_info(yield_model, price_models)

# ------------------------------------------------------------
# Dashboard (overview)
# ------------------------------------------------------------
def show_dashboard(yield_model, price_models):
    st.markdown('<h2 class="sub-header">Dashboard</h2>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Yield Model Ready", "✅" if yield_model else "❌")
    with col2:
        st.metric("Price Model Ready", "✅" if price_models else "❌")
    with col3:
        st.metric("Features", "9 (yield) / 9+ (price)")
    st.markdown("---")
    st.markdown("""
    ### Welcome to the integrated platform!
    - **🌱 Yield Prediction**: Predict crop yield (tons/hectare) based on soil, weather, and management.
    - **💰 Price Forecasting**: Forecast price trends (Low/Medium/High) and estimate future prices.
    - **📊 Market Insights**: View market analysis, seasonality, and opportunities.
    - **⚙️ Model Info**: Check model performance and details.
    """)

# ------------------------------------------------------------
# Yield Prediction (from app.py)
# ------------------------------------------------------------
def show_yield_prediction(yield_model):
    st.markdown('<h2 class="sub-header">🌱 Crop Yield Prediction</h2>', unsafe_allow_html=True)
    if not yield_model:
        st.error("Yield model not loaded. Please train models first using model.py.")
        return
    
    tab1, tab2 = st.tabs(["Single Prediction", "Batch Prediction"])
    
    with tab1:
        # Single prediction form (adapted from app.py)
        with st.form("yield_form"):
            col1, col2, col3 = st.columns(3)
            with col1:
                region = st.selectbox("Region", ['North', 'East', 'South', 'West'])
                soil_type = st.selectbox("Soil Type", ['Clay', 'Sandy', 'Loam', 'Silt', 'Peaty', 'Chalky'], index=2)
                crop_type = st.selectbox("Crop Type", ['Wheat', 'Rice', 'Maize', 'Barley', 'Soybean', 'Cotton'], index=0)
            with col2:
                rainfall = st.number_input("Rainfall (mm)", 0.0, 2000.0, 450.0, 10.0)
                temperature = st.number_input("Temperature (°C)", 0.0, 50.0, 25.0, 0.5)
                weather = st.selectbox("Weather Condition", ['Sunny', 'Rainy', 'Cloudy'])
            with col3:
                days = st.number_input("Days to Harvest", 30, 365, 120)
                fertilizer = st.radio("Fertilizer Used", ['Yes', 'No'], horizontal=True)
                irrigation = st.radio("Irrigation Used", ['Yes', 'No'], horizontal=True)
            submitted = st.form_submit_button("Predict Yield", type="primary", use_container_width=True)
        
        if submitted:
            input_data = {
                'Region': region,
                'Soil_Type': soil_type,
                'Crop': crop_type,
                'Rainfall_mm': rainfall,
                'Temperature_Celsius': temperature,
                'Fertilizer_Used': 1 if fertilizer == 'Yes' else 0,
                'Irrigation_Used': 1 if irrigation == 'Yes' else 0,
                'Weather_Condition': weather,
                'Days_to_Harvest': days
            }
            try:
                ensemble_pred, individual_preds = yield_model.predict_single(input_data)
                st.markdown(f"""
                <div class="prediction-card">
                    <h3>Predicted Yield</h3>
                    <div class="price-tag">{ensemble_pred:.2f} t/ha</div>
                </div>
                """, unsafe_allow_html=True)
                # Individual model predictions
                cols = st.columns(len(individual_preds))
                for i, (name, pred) in enumerate(individual_preds.items()):
                    cols[i].metric(name, f"{pred:.2f} t/ha")
            except Exception as e:
                st.error(f"Prediction failed: {e}")
    
    with tab2:
        st.info("Batch prediction: Upload a CSV with the required columns.")
        # Simple batch upload (similar to app.py)
        uploaded = st.file_uploader("Choose CSV", type="csv")
        if uploaded:
            df = pd.read_csv(uploaded)
            st.write("Preview:", df.head())
            if st.button("Run Batch Prediction"):
                results = []
                for _, row in df.iterrows():
                    try:
                        pred, _ = yield_model.predict_single(row.to_dict())
                        results.append(pred)
                    except:
                        results.append(None)
                df['Predicted_Yield'] = results
                st.dataframe(df)
                csv = df.to_csv(index=False)
                st.download_button("Download Results", csv, "yield_predictions.csv")

# ------------------------------------------------------------
# Price Forecasting (from papp.py, simplified)
# ------------------------------------------------------------
def show_price_forecasting(price_models):
    st.markdown('<h2 class="sub-header">💰 Price Forecasting</h2>', unsafe_allow_html=True)
    if not price_models:
        st.error("Price model not loaded. Please train models using pmodel.py first.")
        return
    
    # Reuse the form from papp.py (single prediction with trend)
    with st.form("price_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            crop_type = st.selectbox("Crop Type", ["Wheat","Rice","Corn","Soybean","Cotton","Sugarcane"], key="price_crop")
            region = st.selectbox("Region", ["North","South","East","West"], key="price_region")
            soil_quality = st.selectbox("Soil Quality", ["Poor","Average","Good"], key="price_soil")
        with col2:
            temperature = st.slider("Temperature (°C)", 15.0, 40.0, 25.0, 0.5, key="price_temp")
            rainfall = st.slider("Rainfall (mm)", 200.0, 1500.0, 700.0, 10.0, key="price_rain")
            month = st.selectbox("Month", list(range(1,13)), format_func=lambda x: datetime(2024,x,1).strftime("%B"), key="price_month")
        with col3:
            demand = st.slider("Demand Index", 0.5, 1.5, 1.0, 0.05, key="price_demand")
            supply = st.slider("Supply Index", 0.5, 1.5, 1.0, 0.05, key="price_supply")
            prev_price = st.number_input("Previous Price (₹)", 800, 5000, 2000, 50, key="price_prev")
        submitted = st.form_submit_button("Forecast Price Trend", use_container_width=True)
    
    if submitted:
        # Prepare input for price model (needs to be preprocessed)
        # This mimics the preprocessing in papp.py's preprocess_input
        try:
            input_dict = {
                'crop_type': crop_type,
                'region': region,
                'soil_quality': soil_quality,
                'temperature_c': temperature,
                'rainfall_mm': rainfall,
                'month': month,
                'demand_index': demand,
                'supply_index': supply,
                'previous_price': prev_price
            }
            # Convert to DataFrame
            df = pd.DataFrame([input_dict])
            # Encode categoricals
            for col, encoder in price_models['encoders'].items():
                if col in df.columns:
                    val = df[col].iloc[0]
                    if val in encoder.classes_:
                        df[col] = encoder.transform([val])[0]
                    else:
                        df[col] = encoder.transform([encoder.classes_[0]])[0]
            # Add engineered features (simplified)
            df['demand_supply_ratio'] = df['demand_index'] / (df['supply_index'] + 0.001)
            df['weather_stress'] = abs(df['temperature_c'] - 25)/25 + abs(df['rainfall_mm'] - 700)/700
            df['month_sin'] = np.sin(2*np.pi*df['month']/12)
            df['month_cos'] = np.cos(2*np.pi*df['month']/12)
            # Ensure all feature names exist
            for f in price_models['feature_names']:
                if f not in df.columns:
                    df[f] = 0
            df = df[price_models['feature_names']]
            # Scale
            X_scaled = price_models['scaler'].transform(df)
            # Predict trend
            trend = price_models['model'].predict(X_scaled)[0]
            proba = price_models['model'].predict_proba(X_scaled)[0] if hasattr(price_models['model'], 'predict_proba') else None
            trend_info = get_trend_meaning(trend)
            # Price estimate
            price_est = calculate_price_estimate(input_dict, trend)
            
            # Display results
            st.markdown(f"""
            <div class="prediction-card">
                <h3>Price Trend: {trend_info['name']}</h3>
                <div class="price-tag">₹{price_est['estimated_price']:,.0f}</div>
                <p>{trend_info['description']}</p>
                <p>Range: ₹{price_est['lower_bound']:,.0f} - ₹{price_est['upper_bound']:,.0f}</p>
            </div>
            """, unsafe_allow_html=True)
            
            if proba is not None:
                st.subheader("Confidence")
                fig = px.bar(x=['Low','Medium','High'], y=proba, color=['#4CAF50','#FF9800','#F44336'])
                st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.error(f"Forecast failed: {e}")

# ------------------------------------------------------------
# Market Insights (from papp.py)
# ------------------------------------------------------------
def show_market_insights(price_models):
    st.markdown('<h2 class="sub-header">📊 Market Insights</h2>', unsafe_allow_html=True)
    if not price_models:
        st.warning("Price models not loaded, insights may be limited.")
    
    # Simplified market insights (could expand)
    st.markdown("### Current Market Overview")
    crops = ['Wheat','Rice','Corn','Soybean','Cotton','Sugarcane']
    current_prices = [2150, 2620, 1890, 2310, 3120, 2910]
    predicted_prices = [2280, 2710, 1950, 2480, 3350, 3020]
    trends = ['Increasing','Stable','Increasing','Increasing','Stable','Decreasing']
    
    df_market = pd.DataFrame({
        'Crop': crops,
        'Current Price (₹)': current_prices,
        'Predicted Price (₹)': predicted_prices,
        'Trend': trends
    })
    st.dataframe(df_market, use_container_width=True)
    
    # Seasonality chart
    st.markdown("### Seasonal Price Patterns")
    months = list(range(1,13))
    month_names = [datetime(2024,m,1).strftime('%b') for m in months]
    seasonality = {
        'Wheat': [0.85,0.80,0.95,1.10,1.15,1.05,0.95,0.90,1.00,1.05,1.00,0.90],
        'Rice': [0.90,0.85,1.00,1.15,1.20,1.25,1.30,1.25,1.15,1.05,1.00,0.95],
        'Corn': [0.80,0.85,1.00,1.10,1.15,1.20,1.15,1.10,1.05,0.95,0.90,0.85]
    }
    fig = go.Figure()
    for crop, mult in seasonality.items():
        fig.add_trace(go.Scatter(x=month_names, y=mult, mode='lines+markers', name=crop))
    fig.update_layout(title="Seasonal Price Multipliers", xaxis_title="Month", yaxis_title="Multiplier")
    st.plotly_chart(fig, use_container_width=True)

# ------------------------------------------------------------
# Model Info
# ------------------------------------------------------------
def show_model_info(yield_model, price_models):
    st.markdown('<h2 class="sub-header">⚙️ Model Information</h2>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("🌱 Yield Prediction Model")
        if yield_model:
            st.write("**Models:**", list(yield_model.models.keys()))
            st.write("**Ensemble weights:**", yield_model.ensemble_weights)
            if hasattr(yield_model, 'metrics') and yield_model.metrics:
                st.write("**Performance:**")
                st.json(yield_model.metrics)
        else:
            st.warning("Not loaded")
    
    with col2:
        st.subheader("💰 Price Forecasting Model")
        if price_models:
            st.write("**Metadata:**", price_models.get('metadata', {}))
            st.write("**Features:**", len(price_models.get('feature_names', [])))
            if 'model' in price_models:
                st.write("**Model type:**", type(price_models['model']).__name__)
        else:
            st.warning("Not loaded")

if __name__ == "__main__":
    main()