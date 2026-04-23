import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score
import xgboost as xgb
import lightgbm as lgb

class ModelTrainer:
    """Handles model training and evaluation"""
    
    def __init__(self):
        self.model_results = {}
        self.feature_names = []
    
    def train_high_accuracy_models(self, X_train, y_train, feature_names, X_val=None, y_val=None):
        """Train models optimized for high accuracy"""
        print("\n🤖 Training High-Accuracy Models...")
        print("=" * 70)
        
        self.feature_names = feature_names
        
        # Use validation set if provided, otherwise use part of training set
        if X_val is None:
            X_train_final, X_val, y_train_final, y_val = train_test_split(
                X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
            )
        else:
            X_train_final, y_train_final = X_train, y_train
        
        model_results = {}
        
        # 1. XGBoost
        print("\n🚀 Training XGBoost...")
        try:
            xgb_model = xgb.XGBClassifier(
                n_estimators=300,
                max_depth=7,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
                random_state=42,
                use_label_encoder=False,
                eval_metric='mlogloss',
                n_jobs=-1
            )
            xgb_model.fit(X_train_final, y_train_final)
            y_val_pred = xgb_model.predict(X_val)
            val_accuracy = accuracy_score(y_val, y_val_pred)
            
            model_results['xgboost'] = {
                'model': xgb_model,
                'val_accuracy': val_accuracy,
                'val_predictions': y_val_pred
            }
            print(f"✅ Validation Accuracy: {val_accuracy:.4f}")
            self._print_feature_importance(xgb_model.feature_importances_, "XGBoost")
            
        except Exception as e:
            print(f"❌ XGBoost failed: {str(e)}")
        
        # 2. Random Forest
        print("\n🚀 Training Random Forest...")
        try:
            rf_model = RandomForestClassifier(
                n_estimators=200,
                max_depth=20,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1,
                class_weight='balanced'
            )
            rf_model.fit(X_train_final, y_train_final)
            y_val_pred = rf_model.predict(X_val)
            val_accuracy = accuracy_score(y_val, y_val_pred)
            
            model_results['random_forest'] = {
                'model': rf_model,
                'val_accuracy': val_accuracy,
                'val_predictions': y_val_pred
            }
            print(f"✅ Validation Accuracy: {val_accuracy:.4f}")
            self._print_feature_importance(rf_model.feature_importances_, "Random Forest")
            
        except Exception as e:
            print(f"❌ Random Forest failed: {str(e)}")
        
        # 3. LightGBM
        print("\n🚀 Training LightGBM...")
        try:
            lgb_model = lgb.LGBMClassifier(
                n_estimators=300,
                max_depth=10,
                learning_rate=0.05,
                num_leaves=50,
                random_state=42,
                n_jobs=-1
            )
            lgb_model.fit(X_train_final, y_train_final)
            y_val_pred = lgb_model.predict(X_val)
            val_accuracy = accuracy_score(y_val, y_val_pred)
            
            model_results['lightgbm'] = {
                'model': lgb_model,
                'val_accuracy': val_accuracy,
                'val_predictions': y_val_pred
            }
            print(f"✅ Validation Accuracy: {val_accuracy:.4f}")
            
        except Exception as e:
            print(f"❌ LightGBM failed: {str(e)}")
        
        # 4. Gradient Boosting
        print("\n🚀 Training Gradient Boosting...")
        try:
            gb_model = GradientBoostingClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=5,
                random_state=42
            )
            gb_model.fit(X_train_final, y_train_final)
            y_val_pred = gb_model.predict(X_val)
            val_accuracy = accuracy_score(y_val, y_val_pred)
            
            model_results['gradient_boosting'] = {
                'model': gb_model,
                'val_accuracy': val_accuracy,
                'val_predictions': y_val_pred
            }
            print(f"✅ Validation Accuracy: {val_accuracy:.4f}")
            
        except Exception as e:
            print(f"❌ Gradient Boosting failed: {str(e)}")
        
        self.model_results = model_results
        return model_results
    
    def _print_feature_importance(self, importances, model_name):
        """Print top feature importances"""
        if len(importances) > 0 and len(self.feature_names) > 0:
            feature_importance = pd.DataFrame({
                'feature': self.feature_names,
                'importance': importances
            }).sort_values('importance', ascending=False).head(10)
            
            print(f"\n📊 {model_name} - Top 10 Feature Importances:")
            for i, (_, row) in enumerate(feature_importance.iterrows(), 1):
                print(f"  {i:2d}. {row['feature']:25s}: {row['importance']:.4f}")
    
    def get_model_results(self):
        """Return the model results"""
        return self.model_results