import pandas as pd
import numpy as np
from datetime import datetime

class DataAnalyzer:
    """Handles data analysis and exploration"""
    
    @staticmethod
    def analyze_data(data):
        """Analyze the dataset"""
        print("📊 Data Analysis:")
        print(f"Dataset shape: {data.shape}")
        print(f"\n📋 Columns: {list(data.columns)}")
        print(f"\n🎯 Target distribution:")
        print(data['price_trend'].value_counts())
        print(f"\n🔗 Correlation with price_trend:")
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if col != 'price_trend':
                corr = data['price_trend'].corr(data[col])
                print(f"  {col}: {corr:.4f}")
        
        # Class balance
        class_balance = data['price_trend'].value_counts(normalize=True)
        print(f"\n⚖️ Class balance:")
        for cls, prop in class_balance.items():
            print(f"  Class {cls}: {prop:.2%}")
        
        return data