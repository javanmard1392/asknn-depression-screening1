# ============================================
# ASKNN for Depression Screening - Complete Code
# Author: Ameneh Javanmard
# ============================================

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import time
import warnings
warnings.filterwarnings('ignore')

# ============================================
# 1. Synthetic Data Generation
# ============================================

def generate_synthetic_data(n_samples=500, random_seed=42):
    """
    Generate synthetic depression screening data
    Based on DAIC-WOZ distribution
    """
    np.random.seed(random_seed)
    
    # Parameters for depressed group (250 samples)
    depressed_mean = [2.5, 2.7, 2.3, 2.4, 2.2, 2.6, 2.3, 1.9, 1.8]
    depressed_std = [0.5, 0.4, 0.6, 0.5, 0.7, 0.5, 0.6, 0.8, 0.9]
    
    # Parameters for non-depressed group (250 samples)
    non_depressed_mean = [0.8, 0.9, 1.2, 1.1, 0.7, 0.5, 1.0, 0.6, 0.3]
    non_depressed_std = [0.5, 0.5, 0.7, 0.6, 0.6, 0.4, 0.6, 0.5, 0.4]
    
    # Generate data
    depressed_data = np.array([np.random.normal(m, s, n_samples//2) 
                               for m, s in zip(depressed_mean, depressed_std)]).T
    non_depressed_data = np.array([np.random.normal(m, s, n_samples//2) 
                                   for m, s in zip(non_depressed_mean, non_depressed_std)]).T
    
    # Clip values to [0, 3] range (PHQ-9 range)
    depressed_data = np.clip(depressed_data, 0, 3)
    non_depressed_data = np.clip(non_depressed_data, 0, 3)
    
    # Combine data
    X = np.vstack([depressed_data, non_depressed_data])
    y = np.hstack([np.ones(n_samples//2), np.zeros(n_samples//2)])
    
    # Shuffle
    indices = np.random.permutation(n_samples)
    X, y = X[indices], y[indices]
    
    # Feature names
    feature_names = [
        'Anhedonia', 'Depressed_mood', 'Sleep_disturbance', 'Fatigue',
        'Appetite_change', 'Guilt', 'Concentration', 'Psychomotor', 'Suicidal_ideation'
    ]
    
    return X, y, feature_names

# ============================================
# 2. Model Training and Evaluation
# ============================================

def evaluate_models(X, y):
    """
    Train and evaluate all models
    """
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Standardize
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Define models
    models = {
        'KNN (K=5, uniform)': KNeighborsClassifier(n_neighbors=5, weights='uniform'),
        'ASKNN (K=7, distance)': KNeighborsClassifier(n_neighbors=7, weights='distance'),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'SVM (RBF)': SVC(kernel='rbf', C=1.0, random_state=42)
    }
    
    results = []
    
    for name, model in models.items():
        # Training time
        start_time = time.time()
        model.fit(X_train_scaled, y_train)
        train_time = time.time() - start_time
        
        # Predictions
        y_pred = model.predict(X_test_scaled)
        
        # Metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        # Cross-validation
        cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5)
        
        results.append({
            'Model': name,
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1-Score': f1,
            'Training_Time': train_time,
            'CV_Mean': cv_scores.mean(),
            'CV_Std': cv_scores.std()
        })
        
        print(f"\n{name}:")
        print(f"  Accuracy: {acc:.3f}")
        print(f"  Precision: {prec:.3f}")
        print(f"  Recall: {rec:.3f}")
        print(f"  F1-Score: {f1:.3f}")
        print(f"  Training Time: {train_time:.3f} sec")
        print(f"  CV (5-fold): {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
    
    return pd.DataFrame(results), scaler, models

# ============================================
# 3. Explainability Function
# ============================================

def explain_prediction(model, X_train, y_train, scaler, sample, feature_names, k=5):
    """
    Explain a prediction by showing k nearest neighbors
    """
    # Standardize the sample
    sample_scaled = scaler.transform(sample.reshape(1, -1))
    
    # Get distances and indices of k nearest neighbors
    distances, indices = model.kneighbors(sample_scaled, n_neighbors=k)
    
    # Get the predictions of neighbors
    neighbor_labels = y_train[indices[0]]
    prediction = 1 if np.sum(neighbor_labels) > k/2 else 0
    
    # Create explanation
    explanation = {
        'prediction': 'Depressed' if prediction == 1 else 'Not Depressed',
        'confidence': np.sum(neighbor_labels) / k,
        'neighbors': []
    }
    
    for i, (idx, dist) in enumerate(zip(indices[0], distances[0])):
        explanation['neighbors'].append({
            'index': idx,
            'distance': dist,
            'label': 'Depressed' if y_train[idx] == 1 else 'Not Depressed',
            'features': X_train[idx]
        })
    
    return explanation

# ============================================
# 4. Main Execution
# ============================================

if __name__ == "__main__":
    print("=" * 60)
    print("ASKNN Depression Screening - Proof of Concept")
    print("=" * 60)
    
    # Generate synthetic data
    print("\n[1] Generating synthetic data...")
    X, y, feature_names = generate_synthetic_data(n_samples=500)
    print(f"    Generated {len(X)} samples with {len(feature_names)} features each")
    print(f"    Depressed: {np.sum(y)} samples")
    print(f"    Non-depressed: {len(y) - np.sum(y)} samples")
    
    # Evaluate models
    print("\n[2] Evaluating models...")
    results_df, scaler, models = evaluate_models(X, y)
    
    # Show results table
    print("\n[3] Results Summary:")
    print("-" * 80)
    print(results_df.to_string(index=False))
    
    # Explain a sample prediction
    print("\n[4] Explainability Demo:")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler_demo = StandardScaler()
    X_train_scaled = scaler_demo.fit_transform(X_train)
    
    # Get ASKNN model
    asknn = KNeighborsClassifier(n_neighbors=7, weights='distance')
    asknn.fit(X_train_scaled, y_train)
    
    # Pick a random test sample
    sample_idx = 5
    sample = X_test[sample_idx]
    true_label = y_test[sample_idx]
    
    explanation = explain_prediction(asknn, X_train, y_train, scaler_demo, sample, feature_names)
    
    print(f"\n    Sample {sample_idx} - True label: {'Depressed' if true_label == 1 else 'Not Depressed'}")
    print(f"    Model prediction: {explanation['prediction']}")
    print(f"    Confidence: {explanation['confidence']*100:.1f}%")
    print("\n    5 Nearest Neighbors:")
    for neighbor in explanation['neighbors']:
        print(f"      - Neighbor {neighbor['index']}: {neighbor['label']} (distance: {neighbor['distance']:.3f})")
    
    print("\n" + "=" * 60)
    print("Code execution completed successfully!")
    print("=" * 60)