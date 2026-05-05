"""
Credit Card Fraud Detection - ML Training Pipeline
Major Project: Imbalanced Data + Anomaly Detection
Models: Logistic Regression, Random Forest, XGBoost
Techniques: SMOTE, Undersampling, Isolation Forest
"""

import pandas as pd
import numpy as np
import json
import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, roc_curve
)
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# ─── Configuration ───
DATA_PATH = 'fraudTest.csv'
OUTPUT_DIR = 'output'
MODEL_DIR = 'models'
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# ─── 1. Data Loading & Exploration ───
print("=" * 60)
print("CREDIT CARD FRAUD DETECTION - TRAINING PIPELINE")
print("=" * 60)

print("\n[1/8] Loading dataset...")
df = pd.read_csv(DATA_PATH)
print(f"  Dataset shape: {df.shape}")
print(f"  Fraud cases: {df['is_fraud'].sum()} ({df['is_fraud'].mean()*100:.2f}%)")
print(f"  Legitimate cases: {(df['is_fraud']==0).sum()}")

# Save dataset stats
dataset_stats = {
    'total_transactions': int(len(df)),
    'fraud_count': int(df['is_fraud'].sum()),
    'legit_count': int((df['is_fraud'] == 0).sum()),
    'fraud_percentage': round(df['is_fraud'].mean() * 100, 4),
    'avg_amount': round(df['amt'].mean(), 2),
    'max_amount': round(df['amt'].max(), 2),
    'categories': df['category'].nunique(),
    'category_list': df['category'].unique().tolist()
}

# ─── 2. Feature Engineering ───
print("\n[2/8] Feature Engineering...")

# Parse datetime
df['trans_date_trans_time'] = pd.to_datetime(df['trans_date_trans_time'])
df['hour'] = df['trans_date_trans_time'].dt.hour
df['day_of_week'] = df['trans_date_trans_time'].dt.dayofweek
df['month'] = df['trans_date_trans_time'].dt.month

# Distance between cardholder and merchant
df['distance'] = np.sqrt(
    (df['lat'] - df['merch_lat'])**2 + (df['long'] - df['merch_long'])**2
)

# Age from DOB
df['dob'] = pd.to_datetime(df['dob'])
df['age'] = (df['trans_date_trans_time'] - df['dob']).dt.days // 365

# Encode categoricals
le_category = LabelEncoder()
df['category_enc'] = le_category.fit_transform(df['category'])
le_gender = LabelEncoder()
df['gender_enc'] = le_gender.fit_transform(df['gender'])

# Save encoders
joblib.dump(le_category, os.path.join(MODEL_DIR, 'le_category.pkl'))
joblib.dump(le_gender, os.path.join(MODEL_DIR, 'le_gender.pkl'))

# Select features
feature_cols = ['amt', 'category_enc', 'gender_enc', 'city_pop', 'hour',
                'day_of_week', 'month', 'distance', 'age']
X = df[feature_cols].copy()
y = df['is_fraud'].copy()

print(f"  Features: {feature_cols}")
print(f"  Feature matrix shape: {X.shape}")

# ─── 3. Train/Test Split ───
print("\n[3/8] Splitting data (80/20)...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"  Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")
print(f"  Train fraud: {y_train.sum()} | Test fraud: {y_test.sum()}")

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
joblib.dump(scaler, os.path.join(MODEL_DIR, 'scaler.pkl'))

# ─── 4. Handling Imbalanced Data ───
print("\n[4/8] Handling Imbalanced Data...")

# 4a. SMOTE
print("  [4a] Applying SMOTE oversampling...")
smote = SMOTE(random_state=42, sampling_strategy=0.5)
X_smote, y_smote = smote.fit_resample(X_train_scaled, y_train)
print(f"    SMOTE result: {len(X_smote)} samples (Fraud: {y_smote.sum()})")

# 4b. Random Undersampling
print("  [4b] Applying Random Undersampling...")
rus = RandomUnderSampler(random_state=42, sampling_strategy=0.5)
X_under, y_under = rus.fit_resample(X_train_scaled, y_train)
print(f"    Undersampled result: {len(X_under)} samples (Fraud: {y_under.sum()})")

# 4c. Isolation Forest (Anomaly Detection)
print("  [4c] Training Isolation Forest for anomaly detection...")
iso_forest = IsolationForest(n_estimators=100, contamination=0.004, random_state=42, n_jobs=-1)
iso_forest.fit(X_train_scaled)
iso_preds = iso_forest.predict(X_test_scaled)
iso_preds_binary = np.where(iso_preds == -1, 1, 0)  # -1 = anomaly = fraud
iso_scores = iso_forest.decision_function(X_test_scaled)

iso_metrics = {
    'accuracy': round(accuracy_score(y_test, iso_preds_binary) * 100, 2),
    'precision': round(precision_score(y_test, iso_preds_binary, zero_division=0) * 100, 2),
    'recall': round(recall_score(y_test, iso_preds_binary, zero_division=0) * 100, 2),
    'f1': round(f1_score(y_test, iso_preds_binary, zero_division=0) * 100, 2),
}
print(f"    Isolation Forest - Acc: {iso_metrics['accuracy']}% | Recall: {iso_metrics['recall']}%")
joblib.dump(iso_forest, os.path.join(MODEL_DIR, 'isolation_forest.pkl'))

# Save balancing stats
balancing_stats = {
    'original': {'total': int(len(X_train)), 'fraud': int(y_train.sum()), 'legit': int((y_train==0).sum())},
    'smote': {'total': int(len(X_smote)), 'fraud': int(y_smote.sum()), 'legit': int((y_smote==0).sum())},
    'undersampled': {'total': int(len(X_under)), 'fraud': int(y_under.sum()), 'legit': int((y_under==0).sum())}
}

# ─── 5. Model Training ───
print("\n[5/8] Training Models...")

all_results = {}

datasets = {
    'SMOTE': (X_smote, y_smote),
    'Undersampled': (X_under, y_under),
    'Original': (X_train_scaled, y_train)
}

models_config = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced'),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced', n_jobs=-1),
    'XGBoost': XGBClassifier(n_estimators=100, random_state=42, scale_pos_weight=250,
                             eval_metric='logloss', use_label_encoder=False)
}

best_f1 = 0
best_model_name = ""

for ds_name, (X_tr, y_tr) in datasets.items():
    print(f"\n  --- Dataset: {ds_name} ---")
    for model_name, model in models_config.items():
        key = f"{model_name} ({ds_name})"
        print(f"    Training {key}...", end=" ")

        import copy
        m = copy.deepcopy(model)
        m.fit(X_tr, y_tr)

        y_pred = m.predict(X_test_scaled)
        y_proba = m.predict_proba(X_test_scaled)[:, 1] if hasattr(m, 'predict_proba') else None

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        auc = roc_auc_score(y_test, y_proba) if y_proba is not None else 0

        metrics = {
            'accuracy': round(acc * 100, 2),
            'precision': round(prec * 100, 2),
            'recall': round(rec * 100, 2),
            'f1': round(f1 * 100, 2),
            'auc_roc': round(auc * 100, 2),
            'dataset': ds_name,
            'model': model_name
        }
        all_results[key] = metrics
        print(f"F1: {metrics['f1']}% | AUC: {metrics['auc_roc']}%")

        if f1 > best_f1:
            best_f1 = f1
            best_model_name = key
            best_model = m

        # Save confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=['Legit', 'Fraud'], yticklabels=['Legit', 'Fraud'])
        ax.set_title(f'Confusion Matrix\n{key}', fontsize=12)
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        plt.tight_layout()
        safe_name = key.replace(' ', '_').replace('(', '').replace(')', '')
        plt.savefig(os.path.join(OUTPUT_DIR, f'cm_{safe_name}.png'), dpi=100)
        plt.close()

        # Save ROC curve data
        if y_proba is not None:
            fpr, tpr, _ = roc_curve(y_test, y_proba)
            all_results[key]['roc_fpr'] = fpr[::max(1, len(fpr)//100)].tolist()
            all_results[key]['roc_tpr'] = tpr[::max(1, len(tpr)//100)].tolist()

        # Save model
        safe_fname = key.replace(' ', '_').replace('(', '').replace(')', '')
        joblib.dump(m, os.path.join(MODEL_DIR, f'{safe_fname}.pkl'))

# ─── 6. Save Best Model ───
print(f"\n[6/8] Best model: {best_model_name} (F1: {best_f1*100:.2f}%)")
joblib.dump(best_model, os.path.join(MODEL_DIR, 'best_model.pkl'))

# ─── 7. Generate Comparison Plots ───
print("\n[7/8] Generating comparison plots...")

# Model comparison bar chart
fig, axes = plt.subplots(1, 4, figsize=(20, 5))
metrics_names = ['accuracy', 'precision', 'recall', 'f1']
colors = ['#6366f1', '#8b5cf6', '#a78bfa', '#c4b5fd', '#818cf8',
          '#6d28d9', '#7c3aed', '#4f46e5', '#4338ca']

for idx, metric in enumerate(metrics_names):
    names = []
    vals = []
    for k, v in all_results.items():
        short = k.replace('Logistic Regression', 'LR').replace('Random Forest', 'RF')
        names.append(short)
        vals.append(v[metric])
    bars = axes[idx].barh(names, vals, color=colors[:len(names)])
    axes[idx].set_title(metric.upper(), fontsize=13, fontweight='bold')
    axes[idx].set_xlim(0, 105)
    for bar, val in zip(bars, vals):
        axes[idx].text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
                      f'{val}%', va='center', fontsize=8)
plt.suptitle('Model Comparison Across All Techniques', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'model_comparison.png'), dpi=120)
plt.close()

# ROC curves overlay
fig, ax = plt.subplots(figsize=(8, 6))
for key, metrics in all_results.items():
    if 'roc_fpr' in metrics:
        ax.plot(metrics['roc_fpr'], metrics['roc_tpr'],
               label=f"{key} (AUC={metrics['auc_roc']}%)")
ax.plot([0, 1], [0, 1], 'k--', alpha=0.5)
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curves - All Models', fontsize=14, fontweight='bold')
ax.legend(fontsize=7, loc='lower right')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'roc_curves.png'), dpi=120)
plt.close()

# Class distribution plot
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for idx, (name, data) in enumerate(balancing_stats.items()):
    axes[idx].bar(['Legit', 'Fraud'], [data['legit'], data['fraud']],
                  color=['#6366f1', '#ef4444'])
    axes[idx].set_title(f'{name.upper()} Distribution', fontsize=12, fontweight='bold')
    axes[idx].set_ylabel('Count')
    for j, v in enumerate([data['legit'], data['fraud']]):
        axes[idx].text(j, v + max(data['legit'], data['fraud'])*0.02, str(v),
                      ha='center', fontsize=9)
plt.suptitle('Class Distribution After Balancing Techniques', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'class_distribution.png'), dpi=120)
plt.close()

# Fraud by category
fraud_by_cat = df.groupby('category')['is_fraud'].mean().sort_values(ascending=False) * 100
fig, ax = plt.subplots(figsize=(10, 5))
fraud_by_cat.plot(kind='barh', color='#6366f1', ax=ax)
ax.set_title('Fraud Rate by Category (%)', fontsize=14, fontweight='bold')
ax.set_xlabel('Fraud Rate (%)')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'fraud_by_category.png'), dpi=120)
plt.close()

# Fraud by hour
fraud_by_hour = df.groupby('hour')['is_fraud'].mean() * 100
fig, ax = plt.subplots(figsize=(10, 4))
ax.fill_between(fraud_by_hour.index, fraud_by_hour.values, alpha=0.3, color='#6366f1')
ax.plot(fraud_by_hour.index, fraud_by_hour.values, color='#6366f1', linewidth=2)
ax.set_title('Fraud Rate by Hour of Day', fontsize=14, fontweight='bold')
ax.set_xlabel('Hour')
ax.set_ylabel('Fraud Rate (%)')
ax.set_xticks(range(0, 24))
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'fraud_by_hour.png'), dpi=120)
plt.close()

# ─── 8. Save All Results ───
print("\n[8/8] Saving results...")

# Clean ROC data for JSON (keep only summary)
results_json = {}
for k, v in all_results.items():
    results_json[k] = {key: val for key, val in v.items() if key not in ['roc_fpr', 'roc_tpr']}

output_data = {
    'dataset_stats': dataset_stats,
    'balancing_stats': balancing_stats,
    'model_results': results_json,
    'isolation_forest': iso_metrics,
    'best_model': best_model_name,
    'feature_columns': feature_cols,
    'categories': le_category.classes_.tolist(),
    'genders': le_gender.classes_.tolist()
}

with open(os.path.join(OUTPUT_DIR, 'results.json'), 'w') as f:
    json.dump(output_data, f, indent=2)

# Save feature importance for RF and XGB
for key in all_results:
    if 'Random Forest' in key or 'XGBoost' in key:
        safe_fname = key.replace(' ', '_').replace('(', '').replace(')', '')
        m = joblib.load(os.path.join(MODEL_DIR, f'{safe_fname}.pkl'))
        imp = m.feature_importances_
        fig, ax = plt.subplots(figsize=(8, 5))
        sorted_idx = np.argsort(imp)
        ax.barh([feature_cols[i] for i in sorted_idx], imp[sorted_idx], color='#6366f1')
        ax.set_title(f'Feature Importance - {key}', fontsize=13, fontweight='bold')
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, f'fi_{safe_fname}.png'), dpi=100)
        plt.close()

print("\n" + "=" * 60)
print("TRAINING COMPLETE!")
print(f"  Best Model: {best_model_name}")
print(f"  Models saved in: {MODEL_DIR}/")
print(f"  Plots saved in: {OUTPUT_DIR}/")
print(f"  Results JSON: {OUTPUT_DIR}/results.json")
print("=" * 60)
