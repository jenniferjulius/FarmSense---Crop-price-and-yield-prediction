"""
EXPLAINABLE AI FOR CROP YIELD PREDICTION - FIXED VERSION
"""

import pandas as pd
import numpy as np
import pickle
import json
import warnings
warnings.filterwarnings('ignore')
import os
import matplotlib.pyplot as plt

# Create necessary directories
os.makedirs('models', exist_ok=True)
os.makedirs('results', exist_ok=True)

# Machine Learning Libraries
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb

class CropYieldPredictor:
    """
    Complete Explainable AI System for Crop Yield Prediction - FIXED
    """
    
    def __init__(self, data_path=None):
        self.data = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.feature_names = None
        self.numerical_cols = []  # FIX: Initialize empty list
        
        # Models
        self.models = {
            'Linear Regression': LinearRegression(),
            'Decision Tree': DecisionTreeRegressor(random_state=42, max_depth=10),
            'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
            'XGBoost': xgb.XGBRegressor(n_estimators=100, random_state=42, objective='reg:squarederror')
        }
        
        # Ensemble model weights
        self.ensemble_weights = {
            'Linear Regression': 0.15,
            'Decision Tree': 0.15,
            'Random Forest': 0.35,
            'XGBoost': 0.35
        }
        
        # Preprocessors
        self.label_encoders = {}
        self.scaler = StandardScaler()
        
        # Storage
        self.metrics = {}
        self.predictions = {}
        
        if data_path:
            self.load_and_preprocess_data(data_path)
    
    def load_and_preprocess_data(self, data_path):
        """Load and preprocess the crop yield dataset"""
        print("Loading and preprocessing data...")
        
        # Load data
        self.data = pd.read_csv(data_path)
        
        print(f"Dataset Shape: {self.data.shape}")
        print(f"Columns: {list(self.data.columns)}")
        
        # Handle missing values
        self.data = self.data.dropna()
        
        # Identify numerical columns BEFORE encoding
        potential_numerical = ['Rainfall_mm', 'Temperature_Celsius', 'Days_to_Harvest']
        self.numerical_cols = [col for col in potential_numerical if col in self.data.columns]
        print(f"Numerical columns identified: {self.numerical_cols}")
        
        # Encode categorical variables
        categorical_cols = ['Region', 'Soil_Type', 'Crop', 'Weather_Condition']
        for col in categorical_cols:
            if col in self.data.columns:
                le = LabelEncoder()
                self.data[col] = le.fit_transform(self.data[col])
                self.label_encoders[col] = le
        
        # Convert boolean columns to int
        bool_cols = ['Fertilizer_Used', 'Irrigation_Used']
        for col in bool_cols:
            if col in self.data.columns:
                self.data[col] = self.data[col].astype(int)
        
        # Separate features and target
        if 'Yield_tons_per_hectare' in self.data.columns:
            X = self.data.drop('Yield_tons_per_hectare', axis=1)
            y = self.data['Yield_tons_per_hectare']
        else:
            raise ValueError("Target column 'Yield_tons_per_hectare' not found in dataset")
        
        self.feature_names = X.columns.tolist()
        
        # Split data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Scale numerical features
        if self.numerical_cols:
            self.scaler.fit(self.X_train[self.numerical_cols])
            self.X_train[self.numerical_cols] = self.scaler.transform(self.X_train[self.numerical_cols])
            self.X_test[self.numerical_cols] = self.scaler.transform(self.X_test[self.numerical_cols])
        
        print(f"\nTraining set: {self.X_train.shape}")
        print(f"Test set: {self.X_test.shape}")
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def train_all_models(self):
        """Train all 4 ML models"""
        print("\n" + "="*50)
        print("TRAINING ALL MODELS")
        print("="*50)
        
        for name, model in self.models.items():
            print(f"\nTraining {name}...")
            model.fit(self.X_train, self.y_train)
            
            # Make predictions
            y_pred = model.predict(self.X_test)
            self.predictions[name] = y_pred
            
            # Calculate metrics
            mse = mean_squared_error(self.y_test, y_pred)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(self.y_test, y_pred)
            r2 = r2_score(self.y_test, y_pred)
            
            self.metrics[name] = {
                'MSE': mse,
                'RMSE': rmse,
                'MAE': mae,
                'R2': r2
            }
            
            print(f"  MSE: {mse:.4f}, RMSE: {rmse:.4f}, MAE: {mae:.4f}, R²: {r2:.4f}")
        
        # Train ensemble model
        self.train_ensemble_model()
        
        # Create visualizations
        self.create_performance_visualizations()
        
        return self.metrics
    
    def create_performance_visualizations(self):
        """Create performance visualizations"""
        # Model comparison chart
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        models = list(self.metrics.keys())
        r2_scores = [self.metrics[m]['R2'] for m in models]
        rmse_scores = [self.metrics[m]['RMSE'] for m in models]
        
        # R² Comparison
        axes[0,0].bar(models, r2_scores, color=['blue', 'green', 'orange', 'red', 'purple'])
        axes[0,0].set_title('R² Score Comparison')
        axes[0,0].set_ylabel('R² Score')
        axes[0,0].tick_params(axis='x', rotation=45)
        axes[0,0].axhline(y=0, color='black', linestyle='--', alpha=0.5)
        
        # RMSE Comparison
        axes[0,1].bar(models, rmse_scores, color=['blue', 'green', 'orange', 'red', 'purple'])
        axes[0,1].set_title('RMSE Comparison')
        axes[0,1].set_ylabel('RMSE')
        axes[0,1].tick_params(axis='x', rotation=45)
        
        # Actual vs Predicted for Ensemble
        if 'Ensemble' in self.predictions:
            axes[1,0].scatter(self.y_test, self.predictions['Ensemble'], alpha=0.5)
            min_val = min(self.y_test.min(), self.predictions['Ensemble'].min())
            max_val = max(self.y_test.max(), self.predictions['Ensemble'].max())
            axes[1,0].plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
            axes[1,0].set_xlabel('Actual Yield')
            axes[1,0].set_ylabel('Predicted Yield')
            axes[1,0].set_title('Ensemble: Actual vs Predicted')
        
        # Feature importance for Random Forest
        if 'Random Forest' in self.models:
            rf_model = self.models['Random Forest']
            if hasattr(rf_model, 'feature_importances_'):
                importances = rf_model.feature_importances_
                indices = np.argsort(importances)[-10:]
                axes[1,1].barh(range(len(indices)), importances[indices])
                axes[1,1].set_yticks(range(len(indices)))
                axes[1,1].set_yticklabels([self.feature_names[i] for i in indices])
                axes[1,1].set_xlabel('Importance')
                axes[1,1].set_title('Random Forest Feature Importance')
        
        plt.tight_layout()
        plt.savefig('results/model_performance.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def train_ensemble_model(self):
        """Train weighted ensemble model"""
        print("\nTraining Ensemble Model (Weighted Average)...")
        
        # Get predictions from all models
        ensemble_pred = np.zeros_like(self.y_test, dtype=float)
        
        for name, weight in self.ensemble_weights.items():
            if name in self.predictions:
                ensemble_pred += weight * self.predictions[name]
        
        # Calculate ensemble metrics
        mse = mean_squared_error(self.y_test, ensemble_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(self.y_test, ensemble_pred)
        r2 = r2_score(self.y_test, ensemble_pred)
        
        self.metrics['Ensemble'] = {
            'MSE': mse,
            'RMSE': rmse,
            'MAE': mae,
            'R2': r2
        }
        
        self.predictions['Ensemble'] = ensemble_pred
        
        print(f"Ensemble Model Performance:")
        print(f"  MSE: {mse:.4f}, RMSE: {rmse:.4f}, MAE: {mae:.4f}, R²: {r2:.4f}")
        
        return ensemble_pred
    
    def predict_single(self, input_dict):
        """Predict yield for a single sample - FIXED VERSION"""
        print(f"\nPredicting for input: {input_dict}")
        
        # Convert input dict to DataFrame with proper column order
        input_df = pd.DataFrame([input_dict])
        
        print(f"Input DataFrame columns: {list(input_df.columns)}")
        print(f"Expected feature names: {self.feature_names}")
        
        # Reorder columns to match training data
        for col in self.feature_names:
            if col not in input_df.columns:
                input_df[col] = 0
        
        input_df = input_df[self.feature_names]
        
        # Encode categorical variables
        for col, encoder in self.label_encoders.items():
            if col in input_df.columns:
                try:
                    # Check if value exists in encoder classes
                    if input_df[col].iloc[0] in encoder.classes_:
                        input_df[col] = encoder.transform(input_df[col])
                    else:
                        # Use the most common class as default
                        default_value = encoder.classes_[0]
                        print(f"Warning: {input_df[col].iloc[0]} not in {col} encoder. Using {default_value}.")
                        input_df[col] = encoder.transform([default_value])[0]
                except Exception as e:
                    print(f"Error encoding {col}: {e}")
                    input_df[col] = 0
        
        # Scale numerical features
        if self.numerical_cols:
            try:
                # Ensure all numerical columns exist
                for col in self.numerical_cols:
                    if col not in input_df.columns:
                        input_df[col] = 0
                
                # Transform
                input_df[self.numerical_cols] = self.scaler.transform(input_df[self.numerical_cols])
                print(f"Scaled numerical columns: {self.numerical_cols}")
            except Exception as e:
                print(f"Error scaling numerical features: {e}")
        
        # Get individual model predictions
        predictions = {}
        print("\nIndividual Model Predictions:")
        
        for name, model in self.models.items():
            try:
                pred = model.predict(input_df)[0]
                predictions[name] = pred
                print(f"  {name}: {pred:.2f} tons/hectare")
            except Exception as e:
                print(f"Error predicting with {name}: {e}")
                predictions[name] = 0
        
        # Calculate ensemble prediction
        ensemble_pred = 0
        total_weight = 0
        
        for name, weight in self.ensemble_weights.items():
            if name in predictions:
                ensemble_pred += weight * predictions[name]
                total_weight += weight
        
        if total_weight > 0:
            ensemble_pred = ensemble_pred / total_weight
        
        print(f"\n🎯 Ensemble Prediction: {ensemble_pred:.2f} tons/hectare")
        
        return ensemble_pred, predictions
    
    def save_models(self, path='models/'):
        """Save all trained models and preprocessors"""
        os.makedirs(path, exist_ok=True)
        
        # Save individual models
        for name, model in self.models.items():
            filename = f"{path}{name.lower().replace(' ', '_')}.pkl"
            with open(filename, 'wb') as f:
                pickle.dump(model, f)
        
        # Save ensemble weights
        with open(f'{path}ensemble_weights.json', 'w') as f:
            json.dump(self.ensemble_weights, f)
        
        # Save preprocessors
        with open(f'{path}label_encoders.pkl', 'wb') as f:
            pickle.dump(self.label_encoders, f)
        
        with open(f'{path}scaler.pkl', 'wb') as f:
            pickle.dump(self.scaler, f)
        
        # Save metrics
        with open(f'{path}metrics.json', 'w') as f:
            json.dump(self.metrics, f)
        
        # Save feature names and numerical cols
        with open(f'{path}feature_names.json', 'w') as f:
            json.dump(self.feature_names, f)
        
        with open(f'{path}numerical_cols.json', 'w') as f:
            json.dump(self.numerical_cols, f)
        
        print(f"\nAll models and artifacts saved to '{path}'")
    
    def load_models(self, path='models/'):
        """Load pre-trained models and preprocessors"""
        try:
            # Load individual models
            for name in self.models.keys():
                filename = f"{path}{name.lower().replace(' ', '_')}.pkl"
                if os.path.exists(filename):
                    with open(filename, 'rb') as f:
                        self.models[name] = pickle.load(f)
            
            # Load ensemble weights
            if os.path.exists(f'{path}ensemble_weights.json'):
                with open(f'{path}ensemble_weights.json', 'r') as f:
                    self.ensemble_weights = json.load(f)
            
            # Load preprocessors
            if os.path.exists(f'{path}label_encoders.pkl'):
                with open(f'{path}label_encoders.pkl', 'rb') as f:
                    self.label_encoders = pickle.load(f)
            
            if os.path.exists(f'{path}scaler.pkl'):
                with open(f'{path}scaler.pkl', 'rb') as f:
                    self.scaler = pickle.load(f)
            
            # Load feature names and numerical cols
            if os.path.exists(f'{path}feature_names.json'):
                with open(f'{path}feature_names.json', 'r') as f:
                    self.feature_names = json.load(f)
            
            if os.path.exists(f'{path}numerical_cols.json'):
                with open(f'{path}numerical_cols.json', 'r') as f:
                    self.numerical_cols = json.load(f)
            
            print(f"✅ Models loaded successfully from '{path}'")
            return True
            
        except Exception as e:
            print(f"❌ Error loading models: {e}")
            return False

def main():
    """Main function to train models"""
    print("="*70)
    print("CROP YIELD PREDICTION MODEL TRAINING")
    print("="*70)
    
    # Check for data files
    data_files = ['crop_ye61.csv', 'synthetic_crop_data.csv']
    data_file = None
    
    for file in data_files:
        if os.path.exists(file):
            data_file = file
            print(f"Found data file: {data_file}")
            break
    
    if not data_file:
        print("No data file found. Creating synthetic data...")
        # Create realistic synthetic data
        np.random.seed(42)
        n_samples = 1000
        
        data = {
            'Region': np.random.choice(['North', 'East', 'South', 'West'], n_samples),
            'Soil_Type': np.random.choice(['Clay', 'Sandy', 'Loam', 'Silt'], n_samples),
            'Crop': np.random.choice(['Wheat', 'Rice', 'Maize', 'Barley'], n_samples),
            'Rainfall_mm': np.random.uniform(200, 800, n_samples),
            'Temperature_Celsius': np.random.uniform(15, 35, n_samples),
            'Fertilizer_Used': np.random.choice([0, 1], n_samples, p=[0.3, 0.7]),
            'Irrigation_Used': np.random.choice([0, 1], n_samples, p=[0.4, 0.6]),
            'Weather_Condition': np.random.choice(['Sunny', 'Rainy', 'Cloudy'], n_samples, p=[0.6, 0.2, 0.2]),
            'Days_to_Harvest': np.random.randint(60, 180, n_samples),
        }
        
        # Create realistic target with meaningful relationships
        base_yield = 4.0  # Base yield
        
        # Feature impacts
        rainfall_effect = 0.005 * data['Rainfall_mm'] - 0.000001 * (data['Rainfall_mm'] - 500)**2
        temp_effect = -0.02 * (data['Temperature_Celsius'] - 25)**2
        fertilizer_effect = 1.5 * data['Fertilizer_Used']
        irrigation_effect = 1.0 * data['Irrigation_Used']
        soil_effect = np.where(data['Soil_Type'] == 'Loam', 0.8, 
                              np.where(data['Soil_Type'] == 'Clay', 0.4, 0.2))
        
        # Combine effects
        data['Yield_tons_per_hectare'] = (
            base_yield + 
            rainfall_effect + 
            temp_effect + 
            fertilizer_effect + 
            irrigation_effect +
            soil_effect +
            np.random.normal(0, 0.5, n_samples)  # Noise
        )
        
        # Ensure positive yields
        data['Yield_tons_per_hectare'] = np.maximum(1.0, data['Yield_tons_per_hectare'])
        
        # Save synthetic data
        df = pd.DataFrame(data)
        df.to_csv('synthetic_crop_data.csv', index=False)
        data_file = 'synthetic_crop_data.csv'
        print(f"Created synthetic data: {data_file}")
    
    # Initialize and train
    predictor = CropYieldPredictor(data_file)
    metrics = predictor.train_all_models()
    predictor.save_models()
    
    print("\n" + "="*70)
    print("TRAINING COMPLETE")
    print("="*70)
    
    # Display metrics
    print("\nFinal Model Performance:")
    for model_name, model_metrics in metrics.items():
        print(f"\n{model_name}:")
        print(f"  R²: {model_metrics['R2']:.4f}")
        print(f"  RMSE: {model_metrics['RMSE']:.4f}")
        print(f"  MAE: {model_metrics['MAE']:.4f}")
    
    # Test a prediction
    print("\n" + "="*50)
    print("TEST PREDICTION")
    print("="*50)
    
    test_input = {
        'Region': 'North',
        'Soil_Type': 'Loam',
        'Crop': 'Wheat',
        'Rainfall_mm': 450,
        'Temperature_Celsius': 25,
        'Fertilizer_Used': 1,
        'Irrigation_Used': 1,
        'Weather_Condition': 'Sunny',
        'Days_to_Harvest': 120
    }
    
    try:
        yield_pred, individual_preds = predictor.predict_single(test_input)
        print(f"\n✅ Test prediction successful!")
        print(f"📊 Ensemble yield prediction: {yield_pred:.2f} tons/hectare")
    except Exception as e:
        print(f"\n❌ Test prediction failed: {e}")

if __name__ == "__main__":
    main()