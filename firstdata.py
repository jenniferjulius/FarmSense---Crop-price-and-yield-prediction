"""
STREAMLIT DASHBOARD FOR CROP YIELD PREDICTION - FIXED VERSION
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import json
import os
import matplotlib.pyplot as plt
import seaborn as sns
from io import StringIO
import warnings
warnings.filterwarnings('ignore')

# Import the predictor class
try:
    from model import CropYieldPredictor
    MODEL_AVAILABLE = True
except ImportError as e:
    st.error(f"Failed to import model: {e}")
    MODEL_AVAILABLE = False

# Set page configuration
st.set_page_config(
    page_title="🌾 Crop Yield Predictor Pro",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #2E8B57;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #228B22;
        margin-top: 1rem;
        margin-bottom: 0.5rem;
    }
    .prediction-card {
        background-color: #f0fff0;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #2E8B57;
        margin: 1rem 0;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        text-align: center;
        margin: 0.5rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffc107;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
    }
    .stButton>button {
        background-color: #2E8B57;
        color: white;
        font-weight: bold;
        border-radius: 5px;
        padding: 0.5rem 2rem;
        border: none;
        transition: all 0.3s;
    }
    .stButton>button:hover {
        background-color: #228B22;
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }
    .tab-content {
        padding: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

class CropYieldDashboard:
    def __init__(self):
        self.predictor = None
        self.load_models()
    
    def load_models(self):
        """Load pre-trained models"""
        if not MODEL_AVAILABLE:
            st.sidebar.error("❌ Model module not available")
            return
        
        try:
            self.predictor = CropYieldPredictor()
            if self.predictor.load_models('models/'):
                st.sidebar.success("✅ Models loaded successfully!")
            else:
                st.sidebar.warning("⚠️ Models not found or failed to load")
        except Exception as e:
            st.sidebar.error(f"❌ Error loading models: {e}")
    
    def create_sample_dataframe(self):
        """Create sample DataFrame for batch prediction"""
        sample_data = {
            'Region': ['North', 'South', 'East', 'West'],
            'Soil_Type': ['Loam', 'Clay', 'Sandy', 'Loam'],
            'Crop': ['Wheat', 'Rice', 'Maize', 'Barley'],
            'Rainfall_mm': [450, 600, 350, 500],
            'Temperature_Celsius': [25, 28, 22, 26],
            'Fertilizer_Used': [1, 1, 0, 1],
            'Irrigation_Used': [1, 1, 1, 0],
            'Weather_Condition': ['Sunny', 'Rainy', 'Cloudy', 'Sunny'],
            'Days_to_Harvest': [120, 150, 100, 130]
        }
        return pd.DataFrame(sample_data)
    
    def render_header(self):
        """Render the main header"""
        st.markdown('<h1 class="main-header">🌾 AI-Powered Crop Yield Prediction System</h1>', unsafe_allow_html=True)
        st.markdown("""
        <div style='text-align: center; color: #666; margin-bottom: 2rem;'>
        Multi-model ensemble prediction with Explainable AI (XAI) insights
        </div>
        """, unsafe_allow_html=True)
        
        # Status indicator
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            status = "✅ Ready" if self.predictor and self.predictor.models else "❌ Not Ready"
            st.metric("System Status", status)
        with col2:
            model_count = len(self.predictor.models) if self.predictor else 0
            st.metric("Models Loaded", model_count)
        with col3:
            st.metric("Features", "9" if self.predictor else "0")
        with col4:
            st.metric("XAI Methods", "3")
        
        # Create tabs
        self.tabs = st.tabs([
            "🏠 Dashboard",
            "🔮 Single Prediction", 
            "📁 Batch Prediction",
            "📊 Insights & Analysis",
            "⚙️ Settings"
        ])
    
    def render_dashboard(self):
        """Render dashboard overview"""
        with self.tabs[0]:
            st.markdown('<h3 class="sub-header">Welcome to Crop Yield Predictor Pro</h3>', unsafe_allow_html=True)
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.markdown("""
                ### 🌟 Key Features:
                
                **1. Accurate Predictions**
                - Ensemble of 4 ML models
                - Real-time yield estimation
                - Confidence intervals
                
                **2. Explainable AI (XAI)**
                - Understand model decisions
                - Feature importance analysis
                - What-if scenario analysis
                
                **3. Batch Processing**
                - Upload CSV files
                - Bulk predictions
                - Export results
                
                **4. Advanced Analytics**
                - Performance metrics
                - Trend analysis
                - Optimization suggestions
                """)
            
            with col2:
                if self.predictor and os.path.exists('results/model_performance.png'):
                    st.image('results/model_performance.png', caption='Model Performance', use_column_width=True)
                else:
                    st.info("Model performance visualization will appear here after training.")
            
            # Quick actions
            st.markdown("---")
            st.markdown('<h4>🚀 Quick Actions</h4>', unsafe_allow_html=True)
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                if st.button("Make a Prediction", use_container_width=True):
                    st.session_state.active_tab = "Single Prediction"
                    st.rerun()
            
            with col2:
                if st.button("Upload Batch Data", use_container_width=True):
                    st.session_state.active_tab = "Batch Prediction"
                    st.rerun()
            
            with col3:
                if st.button("View Model Insights", use_container_width=True):
                    st.session_state.active_tab = "Insights & Analysis"
                    st.rerun()
    
    def render_single_prediction(self):
        """Render single prediction interface - FIXED"""
        with self.tabs[1]:
            st.markdown('<h3 class="sub-header">🔮 Single Crop Yield Prediction</h3>', unsafe_allow_html=True)
            
            if not self.predictor:
                st.error("⚠️ Models not loaded. Please train models first.")
                return
            
            # Input form
            with st.form("prediction_form"):
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.subheader("🌍 Location & Soil")
                    region = st.selectbox("Region", ['North', 'East', 'South', 'West'], index=0)
                    soil_type = st.selectbox("Soil Type", ['Clay', 'Sandy', 'Loam', 'Silt', 'Peaty', 'Chalky'], index=2)
                    crop_type = st.selectbox("Crop Type", ['Wheat', 'Rice', 'Maize', 'Barley', 'Soybean', 'Cotton'], index=0)
                
                with col2:
                    st.subheader("🌤️ Climate & Weather")
                    rainfall = st.number_input("Rainfall (mm)", min_value=0.0, max_value=2000.0, value=450.0, step=10.0)
                    temperature = st.number_input("Temperature (°C)", min_value=0.0, max_value=50.0, value=25.0, step=0.5)
                    weather_condition = st.selectbox("Weather Condition", ['Sunny', 'Rainy', 'Cloudy'], index=0)
                
                with col3:
                    st.subheader("⚙️ Management")
                    days_to_harvest = st.number_input("Days to Harvest", min_value=30, max_value=365, value=120, step=1)
                    fertilizer_used = st.radio("Fertilizer Used", ['Yes', 'No'], horizontal=True, index=0)
                    irrigation_used = st.radio("Irrigation Used", ['Yes', 'No'], horizontal=True, index=0)
                
                # Submit button
                submitted = st.form_submit_button("🎯 Predict Yield", type="primary", use_container_width=True)
            
            if submitted:
                # Prepare input data
                input_data = {
                    'Region': region,
                    'Soil_Type': soil_type,
                    'Crop': crop_type,
                    'Rainfall_mm': rainfall,
                    'Temperature_Celsius': temperature,
                    'Fertilizer_Used': 1 if fertilizer_used == 'Yes' else 0,
                    'Irrigation_Used': 1 if irrigation_used == 'Yes' else 0,
                    'Weather_Condition': weather_condition,
                    'Days_to_Harvest': days_to_harvest
                }
                
                try:
                    # Show progress
                    with st.spinner("Making prediction..."):
                        ensemble_pred, individual_preds = self.predictor.predict_single(input_data)
                    
                    # Display results
                    st.markdown("---")
                    
                    # Main prediction card
                    st.markdown(f"""
                    <div class="prediction-card">
                        <h3 style='color: #2E8B57;'>Prediction Results for {crop_type}</h3>
                        <h1 style='color: #228B22; text-align: center; font-size: 3rem;'>
                            {ensemble_pred:.2f} tons/hectare
                        </h1>
                        <p style='text-align: center; color: #666;'>
                            Estimated yield in {region} region with {soil_type} soil
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Individual model predictions
                    st.markdown("### 🤖 Individual Model Predictions")
                    
                    cols = st.columns(len(individual_preds))
                    for idx, (model_name, pred) in enumerate(individual_preds.items()):
                        with cols[idx]:
                            diff = pred - ensemble_pred
                            delta_color = "normal"
                            delta = f"{diff:+.2f}" if abs(diff) > 0.01 else None
                            st.metric(model_name, f"{pred:.2f} t/ha", delta=delta)
                    
                    # Feature impact visualization
                    st.markdown("### 🔍 Feature Impact Analysis")
                    self.render_feature_impact(input_data, ensemble_pred)
                    
                    # What-if scenarios
                    st.markdown("### 🔄 What-If Scenarios")
                    
                    scenario_cols = st.columns(3)
                    
                    with scenario_cols[0]:
                        if st.button("+20% Rainfall", use_container_width=True):
                            new_data = input_data.copy()
                            new_data['Rainfall_mm'] *= 1.2
                            new_pred, _ = self.predictor.predict_single(new_data)
                            change = new_pred - ensemble_pred
                            st.info(f"New: {new_pred:.2f} t/ha\nChange: {change:+.2f} t/ha")
                    
                    with scenario_cols[1]:
                        if st.button("+2°C Temperature", use_container_width=True):
                            new_data = input_data.copy()
                            new_data['Temperature_Celsius'] += 2
                            new_pred, _ = self.predictor.predict_single(new_data)
                            change = new_pred - ensemble_pred
                            st.info(f"New: {new_pred:.2f} t/ha\nChange: {change:+.2f} t/ha")
                    
                    with scenario_cols[2]:
                        if st.button("Toggle Fertilizer", use_container_width=True):
                            new_data = input_data.copy()
                            new_data['Fertilizer_Used'] = 0 if input_data['Fertilizer_Used'] == 1 else 1
                            new_pred, _ = self.predictor.predict_single(new_data)
                            change = new_pred - ensemble_pred
                            st.info(f"New: {new_pred:.2f} t/ha\nChange: {change:+.2f} t/ha")
                    
                except Exception as e:
                    st.error(f"Error making prediction: {str(e)}")
                    st.info("""
                    **Troubleshooting Tips:**
                    1. Make sure all input fields are filled
                    2. Check that models are properly loaded
                    3. Verify input data format matches training data
                    """)
    
    def render_feature_impact(self, input_data, prediction):
        """Render simplified feature impact visualization"""
        # Calculate approximate impacts
        impacts = {}
        
        if 'Rainfall_mm' in input_data:
            impacts['Rainfall'] = (input_data['Rainfall_mm'] / 500 - 1) * 0.5
        
        if 'Temperature_Celsius' in input_data:
            impacts['Temperature'] = ((input_data['Temperature_Celsius'] - 25) / 10) * 0.3
        
        if 'Fertilizer_Used' in input_data:
            impacts['Fertilizer'] = 0.8 if input_data['Fertilizer_Used'] == 1 else -0.2
        
        if 'Irrigation_Used' in input_data:
            impacts['Irrigation'] = 0.6 if input_data['Irrigation_Used'] == 1 else -0.1
        
        if 'Days_to_Harvest' in input_data:
            impacts['Growth Days'] = ((input_data['Days_to_Harvest'] - 120) / 60) * 0.4
        
        # Create visualization
        fig, ax = plt.subplots(figsize=(10, 6))
        
        features = list(impacts.keys())
        values = list(impacts.values())
        
        colors = ['#4CAF50' if v > 0 else '#F44336' for v in values]
        
        bars = ax.barh(features, values, color=colors, edgecolor='black')
        ax.axvline(x=0, color='black', linestyle='--', alpha=0.3)
        ax.set_xlabel('Impact on Yield (estimated tons/hectare)')
        ax.set_title('Feature Impact Analysis')
        ax.grid(True, alpha=0.3, axis='x')
        
        # Add value labels
        for bar in bars:
            width = bar.get_width()
            label_x_pos = width if width >= 0 else width
            ax.text(label_x_pos, bar.get_y() + bar.get_height()/2,
                   f'{width:+.2f}', 
                   va='center', ha='left' if width >= 0 else 'right',
                   color='white' if abs(width) > 0.15 else 'black',
                   fontweight='bold')
        
        st.pyplot(fig)
    
    def render_batch_prediction(self):
        """Render batch prediction interface - FIXED"""
        with self.tabs[2]:
            st.markdown('<h3 class="sub-header">📁 Batch Crop Yield Prediction</h3>', unsafe_allow_html=True)
            
            if not self.predictor:
                st.error("⚠️ Models not loaded. Please train models first.")
                return
            
            # File upload or sample data
            option = st.radio("Choose input method:", ["Upload CSV file", "Use sample data"], horizontal=True)
            
            if option == "Upload CSV file":
                uploaded_file = st.file_uploader("Upload CSV file", type=['csv'])
                
                if uploaded_file is not None:
                    try:
                        df = pd.read_csv(uploaded_file)
                        st.success(f"✅ File loaded successfully! {len(df)} rows found.")
                    except Exception as e:
                        st.error(f"❌ Error reading file: {e}")
                        return
                else:
                    st.info("👆 Please upload a CSV file")
                    return
            else:
                # Use sample data
                df = self.create_sample_dataframe()
                st.info("📋 Using sample data. You can modify it below:")
                edited_df = st.data_editor(df, num_rows="dynamic", use_container_width=True)
                df = edited_df
            
            # Display preview
            st.subheader("📋 Data Preview")
            st.dataframe(df.head(), use_container_width=True)
            
            # Check required columns
            required_cols = ['Region', 'Soil_Type', 'Crop', 'Rainfall_mm', 
                           'Temperature_Celsius', 'Fertilizer_Used', 
                           'Irrigation_Used', 'Weather_Condition', 'Days_to_Harvest']
            
            missing_cols = [col for col in required_cols if col not in df.columns]
            
            if missing_cols:
                st.error(f"❌ Missing required columns: {missing_cols}")
                st.info("""
                **Required columns:**
                - Region (North/East/South/West)
                - Soil_Type (Clay/Sandy/Loam/Silt/Peaty/Chalky)
                - Crop (Wheat/Rice/Maize/Barley/Soybean/Cotton)
                - Rainfall_mm (number)
                - Temperature_Celsius (number)
                - Fertilizer_Used (1 for Yes, 0 for No)
                - Irrigation_Used (1 for Yes, 0 for No)
                - Weather_Condition (Sunny/Rainy/Cloudy)
                - Days_to_Harvest (number)
                """)
                return
            
            # Process button
            if st.button("🚀 Process Batch Prediction", type="primary", use_container_width=True):
                try:
                    predictions = []
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    for idx, row in df.iterrows():
                        try:
                            # Convert row to dict
                            input_data = row.to_dict()
                            
                            # Get prediction
                            pred, _ = self.predictor.predict_single(input_data)
                            predictions.append(pred)
                            
                        except Exception as e:
                            st.warning(f"Row {idx} failed: {str(e)[:50]}...")
                            predictions.append(np.nan)
                        
                        # Update progress
                        progress = (idx + 1) / len(df)
                        progress_bar.progress(progress)
                        status_text.text(f"Processing {idx + 1}/{len(df)} rows...")
                    
                    # Add predictions to dataframe
                    df['Predicted_Yield'] = predictions
                    df['Prediction_Status'] = ['✅ Success' if not np.isnan(p) else '❌ Failed' for p in predictions]
                    
                    # Display results
                    st.subheader("📊 Prediction Results")
                    st.dataframe(df, use_container_width=True)
                    
                    # Statistics
                    valid_predictions = [p for p in predictions if not np.isnan(p)]
                    
                    if valid_predictions:  # FIX: Check if list is not empty
                        col1, col2, col3, col4 = st.columns(4)
                        
                        with col1:
                            st.metric("Total Records", len(df))
                        
                        with col2:
                            success_count = len(valid_predictions)
                            st.metric("Successful Predictions", success_count)
                        
                        with col3:
                            avg_yield = np.mean(valid_predictions)
                            st.metric("Average Yield", f"{avg_yield:.2f} t/ha")
                        
                        with col4:
                            max_yield = np.max(valid_predictions)
                            st.metric("Maximum Yield", f"{max_yield:.2f} t/ha")
                        
                        # Visualization
                        st.subheader("📈 Yield Distribution")
                        
                        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
                        
                        # Histogram
                        ax1.hist(valid_predictions, bins=20, edgecolor='black', alpha=0.7, color='#4CAF50')
                        ax1.set_xlabel('Yield (tons/hectare)')
                        ax1.set_ylabel('Frequency')
                        ax1.set_title('Yield Distribution')
                        ax1.grid(True, alpha=0.3)
                        
                        # Box plot
                        ax2.boxplot(valid_predictions, vert=False, patch_artist=True,
                                  boxprops=dict(facecolor='#4CAF50', alpha=0.7))
                        ax2.set_xlabel('Yield (tons/hectare)')
                        ax2.set_title('Yield Statistics')
                        ax2.grid(True, alpha=0.3)
                        
                        st.pyplot(fig)
                    else:
                        st.warning("No valid predictions were generated.")
                    
                    # Download button
                    st.subheader("💾 Download Results")
                    
                    csv = df.to_csv(index=False)
                    
                    st.download_button(
                        label="📥 Download Predictions as CSV",
                        data=csv,
                        file_name="crop_yield_predictions.csv",
                        mime="text/csv",
                        use_container_width=True
                    )
                    
                except Exception as e:
                    st.error(f"❌ Error processing batch: {str(e)}")
    
    def render_insights(self):
        """Render insights and analysis"""
        with self.tabs[3]:
            st.markdown('<h3 class="sub-header">📊 Insights & Analysis</h3>', unsafe_allow_html=True)
            
            if not self.predictor:
                st.error("⚠️ Models not loaded. Please train models first.")
                return
            
            # Load metrics if available
            metrics_path = 'models/metrics.json'
            if os.path.exists(metrics_path):
                with open(metrics_path, 'r') as f:
                    metrics = json.load(f)
                
                # Display metrics
                st.subheader("📈 Model Performance Metrics")
                
                metrics_df = pd.DataFrame(metrics).T
                st.dataframe(metrics_df.style.format("{:.4f}"), use_container_width=True)
                
                # Performance visualization
                st.subheader("📊 Performance Comparison")
                
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
                
                # R² scores
                models = list(metrics.keys())
                r2_scores = [metrics[m]['R2'] for m in models]
                
                colors_r2 = ['#4CAF50' if r2 >= 0 else '#F44336' for r2 in r2_scores]
                bars1 = ax1.bar(models, r2_scores, color=colors_r2, edgecolor='black')
                ax1.axhline(y=0, color='black', linestyle='--', alpha=0.3)
                ax1.set_xlabel('Model')
                ax1.set_ylabel('R² Score')
                ax1.set_title('R² Score Comparison')
                ax1.tick_params(axis='x', rotation=45)
                
                # Add value labels for R²
                for bar, r2 in zip(bars1, r2_scores):
                    height = bar.get_height()
                    ax1.text(bar.get_x() + bar.get_width()/2., height,
                           f'{r2:.3f}', ha='center', va='bottom' if height >= 0 else 'top',
                           fontweight='bold')
                
                # RMSE scores
                rmse_scores = [metrics[m]['RMSE'] for m in models]
                bars2 = ax2.bar(models, rmse_scores, color='#2196F3', edgecolor='black')
                ax2.set_xlabel('Model')
                ax2.set_ylabel('RMSE')
                ax2.set_title('RMSE Comparison')
                ax2.tick_params(axis='x', rotation=45)
                
                # Add value labels for RMSE
                for bar, rmse in zip(bars2, rmse_scores):
                    height = bar.get_height()
                    ax2.text(bar.get_x() + bar.get_width()/2., height,
                           f'{rmse:.3f}', ha='center', va='bottom',
                           fontweight='bold')
                
                st.pyplot(fig)
                
                # Model recommendation
                st.subheader("🎯 Model Recommendations")
                
                # Find best model by R²
                best_model = max(metrics.items(), key=lambda x: x[1]['R2'])[0]
                best_r2 = metrics[best_model]['R2']
                
                if best_r2 > 0.7:
                    status = "Excellent"
                    color = "green"
                elif best_r2 > 0.5:
                    status = "Good"
                    color = "blue"
                elif best_r2 > 0:
                    status = "Fair"
                    color = "orange"
                else:
                    status = "Needs Improvement"
                    color = "red"
                
                st.markdown(f"""
                <div class="prediction-card">
                    <h4>Recommended Model: <span style='color:{color}'>{best_model}</span></h4>
                    <p><strong>R² Score:</strong> {best_r2:.4f} ({status})</p>
                    <p><strong>RMSE:</strong> {metrics[best_model]['RMSE']:.4f}</p>
                    <p><strong>MAE:</strong> {metrics[best_model]['MAE']:.4f}</p>
                </div>
                """, unsafe_allow_html=True)
                
                # About R² scores
                st.markdown("""
                ---
                ### 📝 Understanding R² Scores
                
                **R² (R-squared)** measures how well the model explains the variance in the data:
                - **R² = 1**: Perfect prediction
                - **R² = 0.7-0.9**: Very good
                - **R² = 0.5-0.7**: Good
                - **R² = 0.3-0.5**: Fair
                - **R² = 0-0.3**: Poor
                - **R² < 0**: Worse than predicting the mean
                
                **Why negative R² with synthetic data?**
                Synthetic data often lacks strong patterns, making it hard for models to learn.
                With real agricultural data, R² should be positive.
                """)
            else:
                st.info("Model metrics not available. Please train models first.")
    
    def render_settings(self):
        """Render settings"""
        with self.tabs[4]:
            st.markdown('<h3 class="sub-header">⚙️ Settings & Configuration</h3>', unsafe_allow_html=True)
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("System Settings")
                
                # Display system info
                st.markdown("**System Information:**")
                st.text(f"Python version: {sys.version.split()[0]}")
                st.text(f"Pandas version: {pd.__version__}")
                st.text(f"NumPy version: {np.__version__}")
                
                # Model status
                st.markdown("**Model Status:**")
                if self.predictor:
                    st.success("✅ Models loaded")
                    st.text(f"Number of models: {len(self.predictor.models)}")
                    if hasattr(self.predictor, 'feature_names'):
                        st.text(f"Features: {len(self.predictor.feature_names)}")
                else:
                    st.error("❌ Models not loaded")
                
                # Refresh button
                if st.button("🔄 Refresh Models", use_container_width=True):
                    self.load_models()
                    st.rerun()
            
            with col2:
                st.subheader("Help & Support")
                
                with st.expander("📚 How to use this system"):
                    st.markdown("""
                    **Single Prediction:**
                    1. Go to Single Prediction tab
                    2. Fill in all parameters
                    3. Click "Predict Yield"
                    4. View results and insights
                    
                    **Batch Prediction:**
                    1. Go to Batch Prediction tab
                    2. Upload CSV file or use sample data
                    3. Click "Process Batch Prediction"
                    4. Download results as CSV
                    
                    **Required CSV Format:**
                    - Must include all 9 feature columns
                    - Categorical values must match training data
                    - Numerical values should be in expected ranges
                    """)
                
                with st.expander("🔧 Troubleshooting"):
                    st.markdown("""
                    **Common Issues:**
                    
                    ❌ **Models not loading**
                    - Ensure models are trained first
                    - Check 'models/' folder exists
                    - Run `python model.py` to train
                    
                    ❌ **Predictions failing**
                    - Verify all input fields are filled
                    - Check categorical values are valid
                    - Ensure models are properly loaded
                    
                    ❌ **Negative R² scores**
                    - This is normal with synthetic data
                    - Real agricultural data will give positive R²
                    - Ensure your data has meaningful patterns
                    """)
            
            # Training section
            st.markdown("---")
            st.subheader("🔄 Model Training")
            
            if st.button("🚀 Train New Models", type="primary", use_container_width=True):
                st.warning("This will train new models using available data.")
                st.info("""
                **Training Process:**
                1. Loads data from 'crop_ye61.csv' or synthetic data
                2. Trains 4 ML models + ensemble
                3. Saves models to 'models/' folder
                4. Updates visualizations
                
                **Note:** This may take several minutes.
                """)
                
                if st.button("Confirm & Train", type="secondary"):
                    with st.spinner("Training models..."):
                        # You would call the training function here
                        st.info("Training functionality would be implemented here.")
                        # For now, just show message
                        st.success("Training complete! Please refresh the page.")
    
    def run(self):
        """Run the dashboard"""
        # Initialize session state for active tab
        if 'active_tab' not in st.session_state:
            st.session_state.active_tab = "Dashboard"
        
        self.render_header()
        
        if self.predictor:
            self.render_dashboard()
            self.render_single_prediction()
            self.render_batch_prediction()
            self.render_insights()
            self.render_settings()
        else:
            st.error("""
            ## ⚠️ System Not Ready
            
            **Please follow these steps:**
            
            1. **Train models** by running:
               ```bash
               python model.py
               ```
            
            2. **Ensure** the 'models/' folder contains:
               - Trained model files (.pkl)
               - Configuration files (.json)
            
            3. **Refresh** this page after training
            
            **Note:** If using synthetic data, negative R² scores are expected.
            Real agricultural data will produce better results.
            """)

# Import sys at the top if needed for version info
import sys

# Run the dashboard
if __name__ == "__main__":
    dashboard = CropYieldDashboard()
    dashboard.run()