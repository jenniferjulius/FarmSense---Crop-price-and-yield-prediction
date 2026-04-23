import pickle
import json
from datetime import datetime
from pathlib import Path

class ModelSaver:
    """Handles model saving and report generation"""
    
    def __init__(self):
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.model_dir = Path("saved_models")
        self.results_dir = Path("model_results")
        self.model_dir.mkdir(exist_ok=True)
        self.results_dir.mkdir(exist_ok=True)
    
    def save_model(self, model, scaler, label_encoders, feature_names, 
                   model_name="farmsense_model", accuracy=0):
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
            pickle.dump(scaler, f)
        
        # 3. Save label encoders
        encoders_path = save_dir / "label_encoders.pkl"
        with open(encoders_path, 'wb') as f:
            pickle.dump(label_encoders, f)
        
        # 4. Save feature names
        features_path = save_dir / "feature_names.json"
        with open(features_path, 'w') as f:
            json.dump(feature_names, f, indent=4)
        
        # 5. Save metadata
        metadata = {
            'timestamp': self.timestamp,
            'model_name': model_name,
            'model_type': type(model).__name__,
            'feature_count': len(feature_names),
            'features': feature_names,
            'accuracy': accuracy
        }
        
        metadata_path = save_dir / "metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=4)
        
        print(f"✅ Model saved to: {save_dir}")
        return str(save_dir)
    
    def generate_report(self, test_results, model_results, feature_names, 
                       saved_path, accuracy):
        """Generate training report"""
        print("\n📋 GENERATING FINAL REPORT")
        print("=" * 70)
        
        report = {
            'timestamp': self.timestamp,
            'final_accuracy': test_results['accuracy'],
            'final_f1': test_results['f1_score'],
            'model_count': len(model_results),
            'feature_count': len(feature_names),
            'model_path': saved_path,
            'individual_models': {}
        }
        
        # Add individual model results
        for name, result in model_results.items():
            if 'val_accuracy' in result:
                report['individual_models'][name] = {
                    'validation_accuracy': float(result['val_accuracy'])
                }
        
        # Save report
        report_path = self.results_dir / f"training_report_{self.timestamp}.json"
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=4)
        
        # Print summary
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
    
    def get_timestamp(self):
        """Return the timestamp"""
        return self.timestamp