"""
Credit Risk Analysis - Model Training Script
Trains multiple ML models and saves the best one
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_auc_score, roc_curve, precision_recall_curve, f1_score
)
from sklearn.pipeline import Pipeline
import joblib
import json
import os
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

def generate_credit_dataset(n_samples=1500):
    """Generate a realistic synthetic credit risk dataset"""
    
    ages = np.random.normal(38, 12, n_samples).clip(18, 75).astype(int)
    incomes = np.random.lognormal(10.8, 0.6, n_samples).clip(15000, 300000).astype(int)
    employment_years = np.random.exponential(5, n_samples).clip(0, 40).round(1)
    loan_amounts = np.random.lognormal(9.5, 0.8, n_samples).clip(1000, 100000).astype(int)
    loan_duration = np.random.choice([12, 24, 36, 48, 60, 72, 84], n_samples, p=[0.1, 0.2, 0.3, 0.2, 0.1, 0.05, 0.05])
    credit_score = np.random.normal(670, 80, n_samples).clip(300, 850).astype(int)
    num_credit_lines = np.random.poisson(4, n_samples).clip(0, 20)
    num_delinquencies = np.random.poisson(0.5, n_samples).clip(0, 10)
    debt_to_income = (loan_amounts / incomes).clip(0, 1)
    savings_balance = np.random.lognormal(8, 1.2, n_samples).clip(0, 200000).astype(int)
    checking_balance = np.random.lognormal(7.5, 1.0, n_samples).clip(0, 50000).astype(int)
    
    employment_status = np.random.choice(
        ['employed', 'self_employed', 'unemployed', 'retired'],
        n_samples, p=[0.65, 0.20, 0.08, 0.07]
    )
    purpose = np.random.choice(
        ['car', 'furniture', 'education', 'business', 'home_improvement', 'personal', 'medical'],
        n_samples, p=[0.25, 0.15, 0.10, 0.15, 0.15, 0.12, 0.08]
    )
    housing = np.random.choice(['own', 'rent', 'free'], n_samples, p=[0.50, 0.40, 0.10])
    marital_status = np.random.choice(['married', 'single', 'divorced'], n_samples, p=[0.55, 0.35, 0.10])
    
    # Risk score calculation (higher = more risk)
    risk_score = (
        (850 - credit_score) / 550 * 0.30 +
        np.where(employment_status == 'unemployed', 0.3, 
         np.where(employment_status == 'self_employed', 0.15, 0.0)) * 0.20 +
        debt_to_income * 0.25 +
        num_delinquencies / 10 * 0.15 +
        (1 - np.minimum(employment_years, 10) / 10) * 0.05 +
        np.where(housing == 'rent', 0.1, 0.0) * 0.05
    )
    risk_score += np.random.normal(0, 0.05, n_samples)
    risk_score = risk_score.clip(0, 1)
    
    default = (risk_score > 0.30).astype(int)
    
    df = pd.DataFrame({
        'age': ages,
        'income': incomes,
        'employment_years': employment_years,
        'employment_status': employment_status,
        'loan_amount': loan_amounts,
        'loan_duration_months': loan_duration,
        'purpose': purpose,
        'credit_score': credit_score,
        'num_credit_lines': num_credit_lines,
        'num_delinquencies': num_delinquencies,
        'debt_to_income_ratio': debt_to_income.round(3),
        'savings_balance': savings_balance,
        'checking_balance': checking_balance,
        'housing': housing,
        'marital_status': marital_status,
        'default': default
    })
    
    return df

def train_and_evaluate():
    print("=" * 60)
    print("  CREDIT RISK ANALYSIS - MODEL TRAINING")
    print("=" * 60)
    
    # Generate dataset
    print("\n[1/6] Generating dataset...")
    df = generate_credit_dataset(1500)
    df.to_csv('credit_data.csv', index=False)
    print(f"      Dataset shape: {df.shape}")
    print(f"      Default rate: {df['default'].mean():.1%}")
    
    # Preprocessing
    print("\n[2/6] Preprocessing data...")
    cat_cols = ['employment_status', 'purpose', 'housing', 'marital_status']
    le = LabelEncoder()
    df_encoded = df.copy()
    label_encoders = {}
    for col in cat_cols:
        label_encoders[col] = LabelEncoder()
        df_encoded[col] = label_encoders[col].fit_transform(df[col])
    
    feature_cols = [c for c in df_encoded.columns if c != 'default']
    X = df_encoded[feature_cols]
    y = df_encoded['default']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"      Train: {len(X_train)}, Test: {len(X_test)}")
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train models
    print("\n[3/6] Training models...")
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=150, max_depth=10, random_state=42, n_jobs=-1),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=150, max_depth=5, learning_rate=0.1, random_state=42),
    }
    
    results = {}
    for name, model in models.items():
        if name == 'Logistic Regression':
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            y_prob = model.predict_proba(X_test_scaled)[:, 1]
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)[:, 1]
        
        acc = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)
        f1 = f1_score(y_test, y_pred)
        cv_scores = cross_val_score(model, X_train if name != 'Logistic Regression' else X_train_scaled, 
                                     y_train, cv=5, scoring='roc_auc')
        
        results[name] = {
            'model': model,
            'accuracy': round(acc, 4),
            'auc_roc': round(auc, 4),
            'f1_score': round(f1, 4),
            'cv_mean': round(cv_scores.mean(), 4),
            'cv_std': round(cv_scores.std(), 4),
            'y_pred': y_pred,
            'y_prob': y_prob
        }
        print(f"      {name}: Acc={acc:.4f}, AUC={auc:.4f}, F1={f1:.4f}")
    
    # Best model selection
    print("\n[4/6] Selecting best model...")
    best_name = max(results, key=lambda k: results[k]['auc_roc'])
    best = results[best_name]
    print(f"      Best model: {best_name} (AUC={best['auc_roc']})")
    
    # Feature importance (Random Forest)
    rf_model = results['Random Forest']['model']
    feature_importance = dict(zip(feature_cols, rf_model.feature_importances_.round(4)))
    feature_importance_sorted = dict(sorted(feature_importance.items(), key=lambda x: x[1], reverse=True))
    
    # Save artifacts
    print("\n[5/6] Saving model artifacts...")
    os.makedirs('.', exist_ok=True)
    
    best_model = best['model']
    joblib.dump(best_model, 'best_model.pkl')
    joblib.dump(scaler, 'scaler.pkl')
    joblib.dump(label_encoders, 'label_encoders.pkl')
    
    # Compute confusion matrix for best model
    cm = confusion_matrix(y_test, best['y_pred']).tolist()
    fpr, tpr, _ = roc_curve(y_test, best['y_prob'])
    
    # Save metrics JSON
    metrics = {
        'best_model': best_name,
        'feature_columns': feature_cols,
        'categorical_columns': cat_cols,
        'categorical_values': {
            'employment_status': ['employed', 'self_employed', 'unemployed', 'retired'],
            'purpose': ['car', 'furniture', 'education', 'business', 'home_improvement', 'personal', 'medical'],
            'housing': ['own', 'rent', 'free'],
            'marital_status': ['married', 'single', 'divorced']
        },
        'model_comparison': {
            name: {k: v for k, v in data.items() if k not in ['model', 'y_pred', 'y_prob']}
            for name, data in results.items()
        },
        'best_model_metrics': {
            'accuracy': best['accuracy'],
            'auc_roc': best['auc_roc'],
            'f1_score': best['f1_score'],
            'cv_mean': best['cv_mean'],
            'cv_std': best['cv_std'],
        },
        'confusion_matrix': cm,
        'roc_curve': {
            'fpr': fpr[:50].tolist(),
            'tpr': tpr[:50].tolist()
        },
        'feature_importance': feature_importance_sorted,
        'dataset_stats': {
            'total_records': len(df),
            'default_rate': round(df['default'].mean(), 4),
            'avg_loan_amount': int(df['loan_amount'].mean()),
            'avg_credit_score': int(df['credit_score'].mean()),
            'avg_income': int(df['income'].mean()),
        }
    }
    
    with open('metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print("\n[6/6] Training complete!")
    print(f"\n{'='*60}")
    print(f"  FINAL RESULTS")
    print(f"{'='*60}")
    for name, data in results.items():
        print(f"  {name}:")
        print(f"    Accuracy: {data['accuracy']:.4f} | AUC-ROC: {data['auc_roc']:.4f} | F1: {data['f1_score']:.4f}")
    print(f"\n  Best Model: {best_name}")
    print(f"  All artifacts saved to /models/")
    print(f"{'='*60}")
    
    return metrics

if __name__ == '__main__':
    train_and_evaluate()
