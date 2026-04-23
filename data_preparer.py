import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

class DataPreparer:
    """Handles data preparation for training"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.feature_names = []
    
    def prepare_data(self, data, target_col='price_trend', test_size=0.2, apply_smote=True):
        """Prepare data for training"""
        print(f"\n🎯 Preparing data (target: {target_col})...")
        
        # Separate features and target
        X = data.drop(columns=[target_col])
        y = data[target_col]
        
        print(f"📊 Original class distribution: {pd.Series(y).value_counts().to_dict()}")
        
        # Apply SMOTE if class imbalance is severe
        if apply_smote:
            class_counts = y.value_counts()
            if min(class_counts) < max(class_counts) * 0.5:
                print("⚖️ Applying SMOTE for class imbalance...")
                smote = SMOTE(random_state=42)
                X, y = smote.fit_resample(X, y)
                print(f"📊 Resampled class distribution: {pd.Series(y).value_counts().to_dict()}")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        # Scale features
        self.scaler.fit(X_train)
        X_train_scaled = self.scaler.transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Store feature names
        self.feature_names = X.columns.tolist()
        
        print(f"✅ Data preparation completed:")
        print(f"   Training set: {X_train_scaled.shape}")
        print(f"   Test set: {X_test_scaled.shape}")
        print(f"   Features: {len(self.feature_names)}")
        
        return X_train_scaled, X_test_scaled, y_train, y_test, self.feature_names
    
    def get_scaler(self):
        """Return the fitted scaler"""
        return self.scaler