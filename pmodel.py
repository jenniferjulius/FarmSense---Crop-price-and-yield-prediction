import pandas as pd
import numpy as np
import pickle
import json
import warnings
from datetime import datetime
from pathlib import Path
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.feature_selection import SelectKBest, f_classif
import xgboost as xgb
import lightgbm as lgb
warnings.filterwarnings('ignore')

class HighAccuracyFarmSenseModel:
    def __init__(self, data_path=None):
        """Initialize the High Accuracy FarmSense Model"""
        self.models = {}
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = []
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.model_dir = Path("saved_models")
        self.results_dir = Path("model_results")
        self.model_dir.mkdir(exist_ok=True)
        self.results_dir.mkdir(exist_ok=True)
        
        if data_path:
            self.data = pd.read_csv(data_path)
    
    def analyze_data(self):
        """Analyze the dataset"""
        print("📊 Data Analysis:")
        print(f"Dataset shape: {self.data.shape}")
        print(f"\n📋 Columns: {list(self.data.columns)}")
        print(f"\n🎯 Target distribution:")
        print(self.data['price_trend'].value_counts())
        print(f"\n🔗 Correlation with price_trend:")
        numeric_cols = self.data.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if col != 'price_trend':
                corr = self.data['price_trend'].corr(self.data[col])
                print(f"  {col}: {corr:.4f}")
        
        # Class balance
        class_balance = self.data['price_trend'].value_counts(normalize=True)
        print(f"\n⚖️ Class balance:")
        for cls, prop in class_balance.items():
            print(f"  Class {cls}: {prop:.2%}")
        
        return self.data
    
    def smart_feature_engineering(self):
        """Create smart features based on data analysis"""
        print("\n🔧 Smart Feature Engineering...")
        
        df = self.data.copy()
        
        # 1. Handle categorical variables
        categorical_cols = ['crop_type', 'region', 'soil_quality']
        for col in categorical_cols:
            if col in df.columns:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col])
                self.label_encoders[col] = le
                print(f"✅ Encoded {col}")
        
        # 2. Key features from correlation analysis
        # Demand-Supply features (high correlation: 0.8987 and -0.8836)
        if 'demand_index' in df.columns and 'supply_index' in df.columns:
            df['demand_supply_ratio'] = df['demand_index'] / (df['supply_index'] + 0.001)
            df['demand_supply_diff'] = df['demand_index'] - df['supply_index']
            df['market_imbalance'] = abs(df['demand_index'] - df['supply_index'])
            print("✅ Created demand-supply features")
        
        # 3. Previous price features (high correlation: 0.7854)
        if 'previous_price' in df.columns:
            # Price bands
            price_q1 = df['previous_price'].quantile(0.25)
            price_q3 = df['previous_price'].quantile(0.75)
            df['price_band'] = pd.cut(df['previous_price'], 
                                      bins=[0, price_q1, price_q3, float('inf')],
                                      labels=[0, 1, 2]).astype(int)
            
            # Price relative to mean by crop
            if 'crop_type' in df.columns:
                df['price_relative_to_crop'] = df.groupby('crop_type')['previous_price'].transform(
                    lambda x: (x - x.mean()) / x.std()
                )
            print("✅ Created price features")
        
        # 4. Weather interactions (low correlation but important for farming)
        if 'temperature_c' in df.columns and 'rainfall_mm' in df.columns:
            # Optimal ranges for most crops
            df['temp_optimal'] = ((df['temperature_c'] >= 20) & (df['temperature_c'] <= 30)).astype(int)
            df['rain_optimal'] = ((df['rainfall_mm'] >= 500) & (df['rainfall_mm'] <= 900)).astype(int)
            df['weather_stress'] = abs(df['temperature_c'] - 25) / 25 + abs(df['rainfall_mm'] - 700) / 700
            df['temp_rain_interaction'] = df['temperature_c'] * df['rainfall_mm'] / 1000
            print("✅ Created weather features")
        
        # 5. Month/season features
        if 'month' in df.columns:
            # Cyclical encoding
            df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
            df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
            
            # Growing seasons
            df['is_growing_season'] = df['month'].apply(lambda x: 1 if x in [3, 4, 5, 6, 7, 8, 9] else 0)
            print("✅ Created temporal features")
        
        # 6. Soil quality impact
        if 'soil_quality' in df.columns:
            # Already encoded, but we can create interaction
            df['soil_impact'] = df['soil_quality'] * df['rainfall_mm'] / 1000
            print("✅ Created soil features")
        
        # 7. Crop-specific features
        if 'crop_type' in df.columns:
            # Create crop-weather interaction
            def crop_suitability(crop_code, temp, rain):
                # Simple heuristic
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
        
        # 8. Polynomial features for important variables
        for col in ['demand_index', 'supply_index', 'previous_price']:
            if col in df.columns:
                df[f'{col}_squared'] = df[col] ** 2
        
        # 9. Log transformations for skewed data
        for col in ['rainfall_mm', 'previous_price']:
            if col in df.columns:
                df[f'{col}_log'] = np.log1p(df[col])
        
        self.data = df
        print(f"✅ Feature engineering completed! New shape: {self.data.shape}")
        print(f"📊 Total features: {len(self.data.columns)}")
        
        return self.data
    
    def prepare_data(self, target_col='price_trend', test_size=0.2):
        """Prepare data for training"""
        print(f"\n🎯 Preparing data (target: {target_col})...")
        
        # Separate features and target
        X = self.data.drop(columns=[target_col])
        y = self.data[target_col]
        
        # Handle class imbalance (resample if needed)
        from imblearn.over_sampling import SMOTE
        
        print(f"📊 Original class distribution: {pd.Series(y).value_counts().to_dict()}")
        
        # Apply SMOTE if class imbalance is severe
        class_counts = y.value_counts()
        if min(class_counts) < max(class_counts) * 0.5:  # If minority class < 50% of majority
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
        
        return X_train_scaled, X_test_scaled, y_train, y_test
    
    def train_high_accuracy_models(self, X_train, y_train, X_val=None, y_val=None):
        """Train models optimized for high accuracy"""
        print("\n🤖 Training High-Accuracy Models...")
        print("=" * 70)
        
        # Use validation set if provided, otherwise use part of training set
        if X_val is None:
            X_train_final, X_val, y_train_final, y_val = train_test_split(
                X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
            )
        else:
            X_train_final, y_train_final = X_train, y_train
        
        model_results = {}
        
        # 1. XGBoost (usually best for tabular data)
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
            
            # Feature importance
            importances = xgb_model.feature_importances_
            self._print_feature_importance(importances, "XGBoost")
            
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
            
            # Feature importance
            importances = rf_model.feature_importances_
            self._print_feature_importance(importances, "Random Forest")
            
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
        if len(importances) > 0:
            feature_importance = pd.DataFrame({
                'feature': self.feature_names,
                'importance': importances
            }).sort_values('importance', ascending=False).head(10)
            
            print(f"\n📊 {model_name} - Top 10 Feature Importances:")
            for i, (_, row) in enumerate(feature_importance.iterrows(), 1):
                print(f"  {i:2d}. {row['feature']:25s}: {row['importance']:.4f}")
    
    def create_super_ensemble(self, X_train, y_train):
        """Create a super ensemble model"""
        print("\n🤝 Creating Super Ensemble...")
        
        # Collect best models
        estimators = []
        for name, result in self.model_results.items():
            if 'model' in result and result['val_accuracy'] > 0.8:  # Only use good models
                estimators.append((name, result['model']))
        
        if len(estimators) >= 2:
            # Create weighted ensemble based on validation accuracy
            weights = []
            for name in [e[0] for e in estimators]:
                weights.append(self.model_results[name]['val_accuracy'])
            
            # Normalize weights
            weights = [w/sum(weights) for w in weights]
            
            print(f"✅ Ensemble components: {[e[0] for e in estimators]}")
            print(f"✅ Ensemble weights: {[f'{w:.2f}' for w in weights]}")
            
            # Create Voting Classifier
            from sklearn.ensemble import VotingClassifier
            self.ensemble_model = VotingClassifier(
                estimators=estimators,
                voting='soft',
                weights=weights,
                n_jobs=-1
            )
            
            # Train ensemble
            self.ensemble_model.fit(X_train, y_train)
            
            print("✅ Super Ensemble created and trained!")
            return self.ensemble_model
        else:
            # Use best single model
            best_model_name = max(self.model_results.items(), 
                                 key=lambda x: x[1]['val_accuracy'])[0]
            self.ensemble_model = self.model_results[best_model_name]['model']
            print(f"✅ Using best single model: {best_model_name}")
            return self.ensemble_model
    
    def evaluate_model(self, model, X_test, y_test, model_name="Final Model"):
        """Evaluate model performance"""
        print(f"\n📈 Evaluating {model_name}...")
        print("=" * 70)
        
        # Predictions
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test) if hasattr(model, 'predict_proba') else None
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='weighted')
        
        print(f"✅ Test Accuracy: {accuracy:.4f}")
        print(f"✅ Test F1-Score: {f1:.4f}")
        
        # Detailed classification report
        print(f"\n📋 Classification Report:")
        print(classification_report(y_test, y_pred, target_names=['Low', 'Medium', 'High']))
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        print(f"\n🎯 Confusion Matrix:")
        print("     Predicted")
        print("      Low  Med  High")
        print("Act Low  {:4d} {:4d} {:4d}".format(cm[0,0], cm[0,1], cm[0,2]))
        print("    Med  {:4d} {:4d} {:4d}".format(cm[1,0], cm[1,1], cm[1,2]))
        print("    High {:4d} {:4d} {:4d}".format(cm[2,0], cm[2,1], cm[2,2]))
        
        # Class-wise accuracy
        class_accuracies = []
        for i in range(3):
            if cm[i,:].sum() > 0:
                class_accuracies.append(cm[i,i] / cm[i,:].sum())
        
        print(f"\n📊 Class-wise Accuracy:")
        print(f"   Low Price: {class_accuracies[0]:.3f}")
        print(f"   Medium Price: {class_accuracies[1]:.3f}")
        print(f"   High Price: {class_accuracies[2]:.3f}")
        
        # Store results
        results = {
            'accuracy': float(accuracy),
            'f1_score': float(f1),
            'classification_report': classification_report(y_test, y_pred, output_dict=True),
            'confusion_matrix': cm.tolist(),
            'predictions': y_pred.tolist(),
            'actual': y_test.tolist()
        }
        
        if y_proba is not None:
            results['probabilities'] = y_proba.tolist()
        
        return results
    
    def save_model(self, model, model_name="farmsense_model"):
        """Save trained model and artifacts"""
        print(f"\n💾 Saving {model_name}...")
        
        # Create save directory
        save_dir = self.model_dir / f"{model_name}_{self.timestamp}"
        save_dir.mkdir(exist_ok=True)
        
        # 1. Save model
        model_path = save_dir / f"{model_name}.pkl"
        with open(model_path, 'wb') as f:
            pickle.dump(model, f)
        
        # 2. Save scaler
        scaler_path = save_dir / "scaler.pkl"
        with open(scaler_path, 'wb') as f:
            pickle.dump(self.scaler, f)
        
        # 3. Save label encoders
        encoders_path = save_dir / "label_encoders.pkl"
        with open(encoders_path, 'wb') as f:
            pickle.dump(self.label_encoders, f)
        
        # 4. Save feature names
        features_path = save_dir / "feature_names.json"
        with open(features_path, 'w') as f:
            json.dump(self.feature_names, f, indent=4)
        
        # 5. Save metadata
        metadata = {
            'timestamp': self.timestamp,
            'model_name': model_name,
            'model_type': type(model).__name__,
            'feature_count': len(self.feature_names),
            'features': self.feature_names,
            'accuracy': self.final_accuracy if hasattr(self, 'final_accuracy') else 0
        }
        
        metadata_path = save_dir / "metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=4)
        
        print(f"✅ Model saved to: {save_dir}")
        return str(save_dir)
    
    def run_pipeline(self, data_path, target_col='price_trend'):
        """Run complete training pipeline"""
        print("=" * 70)
        print("🚀 HIGH-ACCURACY FARMSENSE TRAINING PIPELINE")
        print("=" * 70)
        
        try:
            # Step 1: Load data
            if not hasattr(self, 'data'):
                self.data = pd.read_csv(data_path)
            
            # Step 2: Analyze data
            self.analyze_data()
            
            # Step 3: Feature engineering
            self.smart_feature_engineering()
            
            # Step 4: Prepare data
            X_train, X_test, y_train, y_test = self.prepare_data(target_col)
            
            # Step 5: Train models
            model_results = self.train_high_accuracy_models(X_train, y_train)
            
            # Step 6: Create ensemble
            final_model = self.create_super_ensemble(X_train, y_train)
            
            # Step 7: Evaluate
            print("\n" + "=" * 70)
            print("🏆 FINAL MODEL EVALUATION")
            print("=" * 70)
            test_results = self.evaluate_model(final_model, X_test, y_test, "Super Ensemble")
            
            # Store final accuracy
            self.final_accuracy = test_results['accuracy']
            
            # Step 8: Save model if accuracy is good
            if self.final_accuracy >= 0.85:
                saved_path = self.save_model(final_model, "farmsense_high_accuracy")
            else:
                print(f"\n⚠️  Accuracy ({self.final_accuracy:.2%}) below threshold. Model not saved.")
                saved_path = None
            
            # Step 9: Generate report
            self.generate_report(test_results, saved_path)
            
            print("\n" + "=" * 70)
            print("🎉 PIPELINE COMPLETED!")
            print("=" * 70)
            
            return saved_path, self.final_accuracy
            
        except Exception as e:
            print(f"\n❌ ERROR: {str(e)}")
            import traceback
            traceback.print_exc()
            return None, 0
    
    def generate_report(self, test_results, saved_path):
        """Generate training report"""
        print("\n📋 GENERATING FINAL REPORT")
        print("=" * 70)
        
        report = {
            'timestamp': self.timestamp,
            'final_accuracy': test_results['accuracy'],
            'final_f1': test_results['f1_score'],
            'model_count': len(self.model_results),
            'feature_count': len(self.feature_names),
            'model_path': saved_path,
            'individual_models': {}
        }
        
        # Add individual model results
        for name, result in self.model_results.items():
            if 'val_accuracy' in result:
                report['individual_models'][name] = {
                    'validation_accuracy': float(result['val_accuracy'])
                }
        
        # Save report
        report_path = self.results_dir / f"training_report_{self.timestamp}.json"
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=4)
        
        # Print summary
        accuracy = test_results['accuracy']
        print(f"\n🏆 RESULTS SUMMARY")
        print(f"   Final Accuracy: {accuracy:.2%}")
        
        if accuracy >= 0.95:
            print("   🎉 OUTSTANDING! >95% accuracy achieved!")
        elif accuracy >= 0.90:
            print("   🎉 EXCELLENT! Target achieved (90%+)")
        elif accuracy >= 0.85:
            print("   👍 VERY GOOD! Strong performance")
        elif accuracy >= 0.80:
            print("   👌 GOOD! Meets requirements")
        else:
            print("   ⚠️  Needs improvement")
        
        print(f"\n📊 Report saved to: {report_path}")
        
        return report


def main():
    """Main function"""
    print("🤖 FarmSense High-Accuracy Model Trainer")
    print("=" * 70)
    
    # Find dataset
    import glob
    dataset_files = glob.glob("*dataset*.csv")
    
    if not dataset_files:
        print("❌ No dataset files found!")
        print("Please run gendata.py first to generate data")
        return
    
    # Use most recent dataset
    data_file = dataset_files[0]
    print(f"📂 Using dataset: {data_file}")
    
    # Create and run model
    model = HighAccuracyFarmSenseModel(data_file)
    saved_path, accuracy = model.run_pipeline(data_file, target_col='price_trend')
    
    if saved_path:
        print(f"\n✅ Model saved successfully!")
        print(f"📁 Location: {saved_path}")
        print(f"🎯 Final Accuracy: {accuracy:.2%}")
    
    print("=" * 70)


if __name__ == "__main__":
    main()