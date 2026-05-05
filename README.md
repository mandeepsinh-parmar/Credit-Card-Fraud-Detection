# 🛡️ Credit Card Fraud Detection

**AI-Powered Fraud Detection using Machine Learning — Imbalanced Data & Anomaly Detection**

> 🎓 **Major Project** — Built during internship at [**Internwave Edtech**](https://internwave.com)

![Model Comparison](output/model_comparison.png)

---

## 📋 Project Overview

This major project, developed as part of an internship at **Internwave Edtech**, tackles **credit card fraud detection** on a highly imbalanced dataset (only **0.39% fraud rate**). It implements multiple **class-balancing techniques** and compares **three ML models** with a premium **web dashboard** for visualization and real-time predictions.

### Key Challenges Addressed
- ⚖️ **Highly Imbalanced Dataset** — 553,574 legitimate vs 2,145 fraud transactions
- 🔬 **Anomaly Detection** — Isolation Forest for unsupervised fraud flagging
- 📊 **Model Comparison** — Systematic evaluation across techniques and models

---

## 🏗️ Architecture

```
Credit-Card-Fraud-Detection/
├── train_models.py          # ML training pipeline
├── app.py                   # Flask backend API
├── requirements.txt         # Python dependencies
├── templates/
│   └── index.html           # Web dashboard UI
├── static/
│   └── style.css            # Premium dark-mode styling
├── models/                  # Saved trained models (generated)
│   ├── best_model.pkl
│   ├── isolation_forest.pkl
│   ├── scaler.pkl
│   └── ...
├── output/                  # Visualizations & results
│   ├── results.json
│   ├── model_comparison.png
│   ├── roc_curves.png
│   ├── confusion matrices (9)
│   ├── feature importance (6)
│   └── ...
└── fraudTest.csv            # Dataset (not included, see below)
```

---

## ⚙️ Techniques Used

### Handling Imbalanced Data
| Technique | Description |
|-----------|-------------|
| **SMOTE** | Synthetic Minority Over-sampling Technique — generates synthetic fraud samples |
| **Random Undersampling** | Reduces majority class to balance the dataset |
| **Isolation Forest** | Unsupervised anomaly detection — isolates outliers without labels |

### Models Trained
| Model | Description |
|-------|-------------|
| **Logistic Regression** | Baseline linear classifier with balanced class weights |
| **Random Forest** | Ensemble of decision trees with balanced class weights |
| **XGBoost** | Gradient boosting with scale_pos_weight for imbalance |

### Feature Engineering
- **Transaction amount** (`amt`)
- **Merchant category** (label encoded, 14 categories)
- **Gender** (label encoded)
- **City population** (`city_pop`)
- **Time features** — hour, day of week, month
- **Distance** — between cardholder and merchant locations
- **Age** — derived from date of birth

---

## 📊 Results

| Model | Dataset | F1 Score | AUC-ROC |
|-------|---------|----------|---------|
| **Random Forest** | **Original** | **81.23%** | **98.13%** |
| Random Forest | SMOTE | 80.39% | 99.01% |
| XGBoost | Original | 72.61% | 99.81% |
| XGBoost | SMOTE | 42.47% | 99.16% |
| Logistic Regression | Original | 8.81% | 85.68% |
| Isolation Forest | — | Acc: 99.32% | Recall: 11.66% |

**🏆 Best Model: Random Forest (Original) — F1: 81.23%**

### ROC Curves
![ROC Curves](output/roc_curves.png)

### Class Distribution After Balancing
![Class Distribution](output/class_distribution.png)

---

## 🚀 Setup & Usage

### 1. Clone & Install
```bash
git clone https://github.com/<your-username>/Credit-Card-Fraud-Detection.git
cd Credit-Card-Fraud-Detection
pip install -r requirements.txt
```

### 2. Download Dataset
Download `fraudTest.csv` from [Kaggle — Credit Card Fraud Detection](https://www.kaggle.com/datasets/kartik2112/fraud-detection) and place it in the project root.

### 3. Train Models
```bash
python train_models.py
```
This will:
- Preprocess data & engineer features
- Apply SMOTE, Undersampling, and Isolation Forest
- Train Logistic Regression, Random Forest, and XGBoost
- Generate all evaluation plots in `output/`
- Save trained models in `models/`

### 4. Run Web Dashboard
```bash
python app.py
```
Open **http://localhost:5000** in your browser.

### Dashboard Features
- 📊 **Overview** — Dataset statistics, class imbalance visualization, methodology
- 🤖 **Models** — Full comparison table with metric bars, Isolation Forest results
- 📈 **Visualizations** — ROC curves, confusion matrices, feature importance, fraud patterns
- 🔍 **Predict** — Real-time fraud prediction form with risk level assessment

---

## 🛠️ Tech Stack

- **Python 3.10+**
- **Scikit-learn** — ML models, preprocessing, evaluation
- **XGBoost** — Gradient boosting classifier
- **Imbalanced-learn** — SMOTE, Random Undersampling
- **Flask** — Web backend API
- **Chart.js** — Interactive dashboard charts
- **Matplotlib / Seaborn** — Static visualizations

---

## 📄 Dataset

**Source:** [Kaggle — Credit Card Fraud Detection Dataset](https://www.kaggle.com/datasets/kartik2112/fraud-detection)

| Property | Value |
|----------|-------|
| Total Transactions | 555,719 |
| Fraud Cases | 2,145 (0.39%) |
| Legitimate Cases | 553,574 |
| Features | 23 columns |
| File Size | ~150 MB |

> **Note:** The CSV file is not included in the repository due to its size. Download it from Kaggle.

---

## 📝 License

This project was developed for educational purposes as a **major internship project** at **Internwave Edtech**.
