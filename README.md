# 🏦 CreditSense AI — Credit Risk Analysis

> A full-stack Machine Learning project for credit risk prediction using ensemble methods, served via a Flask REST API with an interactive frontend dashboard.

---

## 📌 Project Overview

This project builds an end-to-end ML pipeline to predict whether a loan applicant is likely to **default on credit**. It covers data generation, preprocessing, model training, evaluation, and deployment — all accessible via a modern web interface.

| Metric | Value |
|--------|-------|
| Best Model | Logistic Regression |
| AUC-ROC Score | **0.9437** |
| Accuracy | 88.33% |
| F1 Score | 0.7586 |
| Dataset Size | 1,500 records |

---

## 🗂️ Project Structure

```
credit-risk-analysis/
│
├── backend/
│   ├── train_model.py       # ML training pipeline
│   └── app.py               # Flask REST API
│
├── frontend/
│   └── index.html           # Full dashboard UI
│
├── data/
│   └── credit_data.csv      # Generated dataset
│
├── models/
│   ├── best_model.pkl       # Trained ML model
│   ├── scaler.pkl           # StandardScaler
│   ├── label_encoders.pkl   # Categorical encoders
│   └── metrics.json         # Performance metrics
│
├── requirements.txt
└── README.md
```

---

## 🚀 Setup & Run

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the Model
```bash
python backend/train_model.py
```

### 3. Start the Flask API
```bash
python backend/app.py
```

### 4. Open the Frontend
```
Open frontend/index.html in your browser
```

> **Note**: The frontend works in demo mode even without the Flask server running. Connect the server for live predictions.

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/health` | Check API status |
| GET | `/api/metrics` | Model metrics & stats |
| POST | `/api/predict` | Single prediction |
| POST | `/api/batch-predict` | Batch predictions |

### Example: Single Prediction
```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 35,
    "income": 65000,
    "employment_years": 5,
    "employment_status": "employed",
    "loan_amount": 15000,
    "loan_duration_months": 36,
    "purpose": "car",
    "credit_score": 680,
    "num_credit_lines": 4,
    "num_delinquencies": 0,
    "debt_to_income_ratio": 0.25,
    "savings_balance": 8000,
    "checking_balance": 3000,
    "housing": "own",
    "marital_status": "married"
  }'
```

### Example Response
```json
{
  "prediction": 0,
  "default_probability": 0.1234,
  "no_default_probability": 0.8766,
  "risk_tier": "LOW",
  "risk_color": "#10b981",
  "recommendation": "APPROVE",
  "message": "Strong creditworthiness. Recommend full approval at standard rates.",
  "risk_factors": []
}
```

---

## 🤖 Models Trained

| Model | Accuracy | AUC-ROC | F1 |
|-------|----------|---------|-----|
| Logistic Regression | 88.33% | **0.9437** ✅ | 0.7586 |
| Random Forest | 89.67% | 0.9236 | 0.7801 |
| Gradient Boosting | 85.67% | 0.9171 | 0.7114 |

Best model selected by **AUC-ROC** (best for imbalanced classification).

---

## 📊 Features Used

| Feature | Type | Description |
|---------|------|-------------|
| `age` | Numeric | Applicant age (18–75) |
| `income` | Numeric | Annual income ($) |
| `employment_years` | Numeric | Years at current job |
| `employment_status` | Categorical | employed / self_employed / unemployed / retired |
| `loan_amount` | Numeric | Requested loan amount ($) |
| `loan_duration_months` | Numeric | Loan term (months) |
| `purpose` | Categorical | car / furniture / education / business / etc |
| `credit_score` | Numeric | FICO score (300–850) |
| `num_credit_lines` | Numeric | Active credit lines |
| `num_delinquencies` | Numeric | Past payment failures |
| `debt_to_income_ratio` | Numeric | Total debt / annual income |
| `savings_balance` | Numeric | Savings account balance ($) |
| `checking_balance` | Numeric | Checking account balance ($) |
| `housing` | Categorical | own / rent / free |
| `marital_status` | Categorical | married / single / divorced |

---

## 🏷️ Risk Tiers

| Tier | Probability Range | Action |
|------|------------------|--------|
| 🟢 LOW | 0–20% | APPROVE |
| 🟡 MEDIUM | 20–45% | REVIEW |
| 🔴 HIGH | 45–70% | CONDITIONAL |
| ⛔ VERY HIGH | 70–100% | DECLINE |

---

## 🧰 Tech Stack

- **Python 3.12** — Core language
- **scikit-learn** — ML models & preprocessing
- **Flask + Flask-CORS** — REST API
- **Pandas + NumPy** — Data manipulation
- **joblib** — Model serialization
- **HTML/CSS/JS** — Frontend dashboard
- **Google Fonts (Syne, DM Mono, DM Sans)** — Typography

---

## 👨‍💻 Author

Developed as a full-stack ML project for credit risk analysis.

---

*CreditSense AI — Intelligent Credit Risk Prediction*
