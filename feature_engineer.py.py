import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

class FeatureEngineer:
    """Handles feature engineering and creation"""
    
    def __init__(self):
        self.label_encoders = {}
    
    def create_smart_features(self, data):
        """Create smart features based on data analysis"""
        print("\n🔧 Smart Feature Engineering...")
        
        df = data.copy()
        
        # 1. Handle categorical variables
        categorical_cols = ['crop_type', 'region', 'soil_quality']
        for col in categorical_cols:
            if col in df.columns:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col])
                self.label_encoders[col] = le
                print(f"✅ Encoded {col}")
        
        # 2. Demand-Supply features
        if 'demand_index' in df.columns and 'supply_index' in df.columns:
            df['demand_supply_ratio'] = df['demand_index'] / (df['supply_index'] + 0.001)
            df['demand_supply_diff'] = df['demand_index'] - df['supply_index']
            df['market_imbalance'] = abs(df['demand_index'] - df['supply_index'])
            print("✅ Created demand-supply features")
        
        # 3. Previous price features
        if 'previous_price' in df.columns:
            price_q1 = df['previous_price'].quantile(0.25)
            price_q3 = df['previous_price'].quantile(0.75)
            df['price_band'] = pd.cut(df['previous_price'], 
                                      bins=[0, price_q1, price_q3, float('inf')],
                                      labels=[0, 1, 2]).astype(int)
            
            if 'crop_type' in df.columns:
                df['price_relative_to_crop'] = df.groupby('crop_type')['previous_price'].transform(
                    lambda x: (x - x.mean()) / x.std()
                )
            print("✅ Created price features")
        
        # 4. Weather interactions
        if 'temperature_c' in df.columns and 'rainfall_mm' in df.columns:
            df['temp_optimal'] = ((df['temperature_c'] >= 20) & (df['temperature_c'] <= 30)).astype(int)
            df['rain_optimal'] = ((df['rainfall_mm'] >= 500) & (df['rainfall_mm'] <= 900)).astype(int)
            df['weather_stress'] = abs(df['temperature_c'] - 25) / 25 + abs(df['rainfall_mm'] - 700) / 700
            df['temp_rain_interaction'] = df['temperature_c'] * df['rainfall_mm'] / 1000
            print("✅ Created weather features")
        
        # 5. Month/season features
        if 'month' in df.columns:
            df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
            df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
            df['is_growing_season'] = df['month'].apply(lambda x: 1 if x in [3, 4, 5, 6, 7, 8, 9] else 0)
            print("✅ Created temporal features")
        
        # 6. Soil quality impact
        if 'soil_quality' in df.columns and 'rainfall_mm' in df.columns:
            df['soil_impact'] = df['soil_quality'] * df['rainfall_mm'] / 1000
            print("✅ Created soil features")
        
        # 7. Crop-specific features
        if 'crop_type' in df.columns:
            def crop_suitability(crop_code, temp, rain):
                if crop_code == 0:  # Wheat
                    return 1 if (15 <= temp <= 25) and (400 <= rain <= 800) else 0
                elif crop_code == 1:  # Rice
                    return 1 if (20 <= temp <= 35) and (800 <= rain <= 1500) else 0
                elif crop_code == 2:  # Corn
                    return 1 if (18 <= temp <= 30) and (500 <= rain <= 1000) else 0
                else:
                    return 1 if (20 <= temp <= 35) and (400 <= rain <= 1200) else 0
            
            if 'temperature_c' in df.columns and 'rainfall_mm' in df.columns:
                df['crop_suitability'] = df.apply(
                    lambda row: crop_suitability(row['crop_type'], row['temperature_c'], row['rainfall_mm']), 
                    axis=1
                )
            print("✅ Created crop-specific features")
        
        # 8. Polynomial and log features
        for col in ['demand_index', 'supply_index', 'previous_price']:
            if col in df.columns:
                df[f'{col}_squared'] = df[col] ** 2
        
        for col in ['rainfall_mm', 'previous_price']:
            if col in df.columns:
                df[f'{col}_log'] = np.log1p(df[col])
        
        print(f"✅ Feature engineering completed! New shape: {df.shape}")
        print(f"📊 Total features: {len(df.columns)}")
        
        return df
    
    def get_label_encoders(self):
        """Return the label encoders"""
        return self.label_encoders