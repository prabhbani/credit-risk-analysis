"""
Credit Risk Analysis - Flask Backend API
Author: Credit Risk ML Project
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import json
import numpy as np
import pandas as pd
import os

app = Flask(__name__)
CORS(app)

# Load model artifacts
MODELS_DIR = os.path.dirname(os.path.abspath(__file__))

model = joblib.load(os.path.join(MODELS_DIR, 'best_model.pkl'))
scaler = joblib.load(os.path.join(MODELS_DIR, 'scaler.pkl'))
label_encoders = joblib.load(os.path.join(MODELS_DIR, 'label_encoders.pkl'))

with open(os.path.join(MODELS_DIR, 'metrics.json')) as f:
    metrics = json.load(f)

feature_columns = metrics['feature_columns']
cat_cols = metrics['categorical_columns']


def preprocess_input(data):
    """Preprocess input data for prediction"""
    df = pd.DataFrame([data])
    for col in cat_cols:
        if col in df.columns:
            le = label_encoders[col]
            df[col] = le.transform(df[col])
    df = df[feature_columns]
    return df


@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'model': metrics['best_model']})


@app.route('/api/metrics', methods=['GET'])
def get_metrics():
    """Return model metrics and stats"""
    return jsonify({
        'best_model': metrics['best_model'],
        'best_model_metrics': metrics['best_model_metrics'],
        'model_comparison': metrics['model_comparison'],
        'confusion_matrix': metrics['confusion_matrix'],
        'roc_curve': metrics['roc_curve'],
        'feature_importance': metrics['feature_importance'],
        'dataset_stats': metrics['dataset_stats'],
        'categorical_values': metrics['categorical_values']
    })


@app.route('/api/predict', methods=['POST'])
def predict():
    """Predict credit risk for a single applicant"""
    try:
        data = request.json

        # Validate required fields
        required = feature_columns
        for field in required:
            if field not in data:
                return jsonify({'error': f'Missing field: {field}'}), 400

        df = preprocess_input(data)
        X_scaled = scaler.transform(df)
        
        prob = model.predict_proba(X_scaled)[0]
        pred = model.predict(X_scaled)[0]

        default_prob = float(prob[1])
        
        # Risk tier assignment
        if default_prob < 0.20:
            risk_tier = 'LOW'
            risk_color = '#10b981'
            recommendation = 'APPROVE'
            message = 'Strong creditworthiness. Recommend full approval at standard rates.'
        elif default_prob < 0.45:
            risk_tier = 'MEDIUM'
            risk_color = '#f59e0b'
            recommendation = 'REVIEW'
            message = 'Moderate risk profile. Consider approval with adjusted terms or additional documentation.'
        elif default_prob < 0.70:
            risk_tier = 'HIGH'
            risk_color = '#ef4444'
            recommendation = 'CONDITIONAL'
            message = 'High risk detected. Requires collateral or co-signer before approval.'
        else:
            risk_tier = 'VERY HIGH'
            risk_color = '#7f1d1d'
            recommendation = 'DECLINE'
            message = 'Very high default probability. Application does not meet minimum criteria.'

        # Key risk factors
        risk_factors = []
        if data.get('credit_score', 700) < 580:
            risk_factors.append('Poor credit score')
        if data.get('num_delinquencies', 0) > 2:
            risk_factors.append('Multiple delinquencies on record')
        if data.get('debt_to_income_ratio', 0) > 0.5:
            risk_factors.append('High debt-to-income ratio')
        if data.get('employment_status') == 'unemployed':
            risk_factors.append('Currently unemployed')
        if data.get('employment_years', 5) < 1:
            risk_factors.append('Less than 1 year of employment')
        if data.get('loan_amount', 0) > data.get('income', 1) * 0.8:
            risk_factors.append('Loan amount exceeds 80% of annual income')

        return jsonify({
            'prediction': int(pred),
            'default_probability': round(default_prob, 4),
            'no_default_probability': round(float(prob[0]), 4),
            'risk_tier': risk_tier,
            'risk_color': risk_color,
            'recommendation': recommendation,
            'message': message,
            'risk_factors': risk_factors,
            'credit_score_input': data.get('credit_score'),
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/batch-predict', methods=['POST'])
def batch_predict():
    """Predict for multiple applicants"""
    try:
        applicants = request.json.get('applicants', [])
        if not applicants:
            return jsonify({'error': 'No applicants provided'}), 400

        results = []
        for applicant in applicants:
            df = preprocess_input(applicant)
            X_scaled = scaler.transform(df)
            prob = model.predict_proba(X_scaled)[0]
            pred = model.predict(X_scaled)[0]
            default_prob = float(prob[1])

            risk_tier = (
                'LOW' if default_prob < 0.20 else
                'MEDIUM' if default_prob < 0.45 else
                'HIGH' if default_prob < 0.70 else 'VERY HIGH'
            )
            results.append({
                'name': applicant.get('name', 'Unknown'),
                'prediction': int(pred),
                'default_probability': round(default_prob, 4),
                'risk_tier': risk_tier,
                'recommendation': 'APPROVE' if default_prob < 0.20 else
                                  'REVIEW' if default_prob < 0.45 else
                                  'CONDITIONAL' if default_prob < 0.70 else 'DECLINE'
            })

        return jsonify({'results': results, 'total': len(results)})

    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    print(f"\n{'='*50}")
    print(f"  Credit Risk Analysis API")
    print(f"  Model: {metrics['best_model']}")
    print(f"  AUC-ROC: {metrics['best_model_metrics']['auc_roc']}")
    print(f"  Running on http://localhost:5000")
    print(f"{'='*50}\n")
    app.run(debug=True, port=5000)
