import numpy as np
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

class EnsembleCreator:
    """Handles ensemble creation and evaluation"""
    
    def __init__(self):
        self.ensemble_model = None
    
    def create_super_ensemble(self, model_results, X_train, y_train):
        """Create a super ensemble model"""
        print("\n🤝 Creating Super Ensemble...")
        
        # Collect best models
        estimators = []
        for name, result in model_results.items():
            if 'model' in result and result['val_accuracy'] > 0.8:
                estimators.append((name, result['model']))
        
        if len(estimators) >= 2:
            # Create weighted ensemble based on validation accuracy
            weights = []
            for name in [e[0] for e in estimators]:
                weights.append(model_results[name]['val_accuracy'])
            
            # Normalize weights
            weights = [w/sum(weights) for w in weights]
            
            print(f"✅ Ensemble components: {[e[0] for e in estimators]}")
            print(f"✅ Ensemble weights: {[f'{w:.2f}' for w in weights]}")
            
            # Create Voting Classifier
            self.ensemble_model = VotingClassifier(
                estimators=estimators,
                voting='soft',
                weights=weights,
                n_jobs=-1
            )
            
            # Train ensemble
            self.ensemble_model.fit(X_train, y_train)
            
            print("✅ Super Ensemble created and trained!")
        else:
            # Use best single model
            best_model_name = max(model_results.items(), 
                                 key=lambda x: x[1]['val_accuracy'])[0]
            self.ensemble_model = model_results[best_model_name]['model']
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
    
    def get_ensemble_model(self):
        """Return the ensemble model"""
        return self.ensemble_model