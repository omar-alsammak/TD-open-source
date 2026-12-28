"""
Complete ML Pipeline for Software Project Success Prediction
Includes:
1. Data preprocessing (scaling, encoding, outlier handling)
2. Class imbalance handling (SMOTE)
3. Multiple models (RF, XGBoost, SVM, LR, KNN)
4. Cross-validation and evaluation
5. Feature importance analysis
6. Results export
"""

import pandas as pd
import numpy as np
import warnings
import os
warnings.filterwarnings('ignore')

# ============================================================
# INSTALL REQUIRED PACKAGES
# ============================================================
import subprocess
packages = ['scikit-learn', 'imbalanced-learn', 'xgboost', 'matplotlib', 'seaborn']
for pkg in packages:
    subprocess.run(['pip', 'install', '-q', pkg], check=True)
print("✅ Packages ready\n")

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                              roc_auc_score, f1_score, precision_score,
                              recall_score, accuracy_score, make_scorer)
from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import xgboost as xgb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# CONFIGURATION
# ============================================================
DATA_FILE   = '/content/final_dataset_clean.csv'
OUTPUT_DIR  = '/content/ml_results'
os.makedirs(OUTPUT_DIR, exist_ok=True)

RANDOM_STATE = 42
CV_FOLDS     = 5

# ============================================================
# STEP 1: LOAD DATA
# ============================================================
print("="*60)
print("STEP 1: LOADING DATA")
print("="*60)

df = pd.read_csv(DATA_FILE)
print(f"Loaded: {len(df)} rows, {len(df.columns)} columns")

from collections import Counter
print(f"Labels: {dict(Counter(df['label'].tolist()))}")
print(f"Languages: {dict(Counter(df['language'].tolist()))}")
print()

# ============================================================
# STEP 2: PREPROCESSING
# ============================================================
print("="*60)
print("STEP 2: PREPROCESSING")
print("="*60)

# 2.1 Encode label
df['label_num'] = (df['label'] == 'success').astype(int)
print(f"Label encoded: success=1, failure=0")

# 2.2 Encode language
df['language_num'] = (df['language'] == 'Java').astype(int)
print(f"Language encoded: Java=1, Python=0")

# 2.3 Encode maintainability rating
rating_map = {'A': 5, 'B': 4, 'C': 3, 'D': 2, 'E': 1}
df['rating_num'] = df['maintainability_rating'].map(rating_map)
print(f"Rating encoded: A=5, B=4, C=3, D=2, E=1")

# 2.4 Cap outliers using IQR method (3x IQR)
numeric_features = ['bugs_per_kloc', 'smells_per_kloc', 'total_issues_per_kloc',
                    'complexity_avg', 'technical_debt_minutes', 'debt_ratio', 'loc',
                    'bugs_count', 'code_smells_count']

outliers_total = 0
for col in numeric_features:
    q1  = df[col].quantile(0.25)
    q3  = df[col].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 3 * iqr
    upper = q3 + 3 * iqr
    before = len(df)
    outliers = ((df[col] < lower) | (df[col] > upper)).sum()
    df[col] = df[col].clip(lower=lower, upper=upper)
    outliers_total += outliers

print(f"Outliers capped: {outliers_total} total across all features")

# 2.5 Define feature sets
# Full feature set
FEATURES_FULL = [
    'bugs_per_kloc', 'smells_per_kloc', 'total_issues_per_kloc',
    'complexity_avg', 'technical_debt_minutes', 'debt_ratio',
    'loc', 'rating_num', 'language_num'
]

# Significant features only (based on correlation analysis)
FEATURES_SIG = [
    'smells_per_kloc', 'total_issues_per_kloc',
    'debt_ratio', 'loc', 'rating_num', 'language_num'
]

TARGET = 'label_num'

X_full = df[FEATURES_FULL].values
X_sig  = df[FEATURES_SIG].values
y      = df[TARGET].values

print(f"Full feature set: {len(FEATURES_FULL)} features")
print(f"Significant feature set: {len(FEATURES_SIG)} features")
print(f"Class distribution: {dict(Counter(y.tolist()))}")
print()

# ============================================================
# STEP 3: MODEL DEFINITIONS
# ============================================================
print("="*60)
print("STEP 3: DEFINING MODELS")
print("="*60)

models = {
    'Random Forest': RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=2,
        class_weight='balanced',
        random_state=RANDOM_STATE
    ),
    'XGBoost': xgb.XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        scale_pos_weight=len(y[y==0]) / len(y[y==1]),
        use_label_encoder=False,
        eval_metric='logloss',
        random_state=RANDOM_STATE
    ),
    'SVM': SVC(
        kernel='rbf',
        C=10,
        gamma='scale',
        class_weight='balanced',
        probability=True,
        random_state=RANDOM_STATE
    ),
    'Logistic Regression': LogisticRegression(
        C=1.0,
        class_weight='balanced',
        max_iter=1000,
        random_state=RANDOM_STATE
    ),
    'KNN': KNeighborsClassifier(
        n_neighbors=7,
        weights='distance',
        metric='euclidean'
    ),
    'Gradient Boosting': GradientBoostingClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        random_state=RANDOM_STATE
    )
}

print(f"Models defined: {list(models.keys())}")
print()

# ============================================================
# STEP 4: CROSS-VALIDATION WITH SMOTE
# ============================================================
print("="*60)
print("STEP 4: CROSS-VALIDATION (5-Fold Stratified + SMOTE)")
print("="*60)

def evaluate_model(model, X, y, feature_names, model_name):
    """Run 5-fold stratified CV with SMOTE inside each fold"""
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    fold_results = {
        'accuracy': [], 'precision': [], 'recall': [],
        'f1': [], 'auc': [], 'f1_macro': []
    }

    all_y_true = []
    all_y_pred = []
    all_y_prob = []

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled  = scaler.transform(X_test)

        # Apply SMOTE only on training data
        smote = SMOTE(random_state=RANDOM_STATE, k_neighbors=min(5, sum(y_train==0)-1))
        X_train_res, y_train_res = smote.fit_resample(X_train_scaled, y_train)

        # Train model
        model.fit(X_train_res, y_train_res)

        # Predict
        y_pred = model.predict(X_test_scaled)
        y_prob = model.predict_proba(X_test_scaled)[:, 1] if hasattr(model, 'predict_proba') else y_pred

        # Metrics
        fold_results['accuracy'].append(accuracy_score(y_test, y_pred))
        fold_results['precision'].append(precision_score(y_test, y_pred, zero_division=0))
        fold_results['recall'].append(recall_score(y_test, y_pred, zero_division=0))
        fold_results['f1'].append(f1_score(y_test, y_pred, zero_division=0))
        fold_results['f1_macro'].append(f1_score(y_test, y_pred, average='macro', zero_division=0))
        fold_results['auc'].append(roc_auc_score(y_test, y_prob))

        all_y_true.extend(y_test)
        all_y_pred.extend(y_pred)
        all_y_prob.extend(y_prob)

    # Average results
    results = {
        'Model': model_name,
        'Accuracy':  f"{np.mean(fold_results['accuracy']):.4f} ± {np.std(fold_results['accuracy']):.4f}",
        'Precision': f"{np.mean(fold_results['precision']):.4f} ± {np.std(fold_results['precision']):.4f}",
        'Recall':    f"{np.mean(fold_results['recall']):.4f} ± {np.std(fold_results['recall']):.4f}",
        'F1-Score':  f"{np.mean(fold_results['f1']):.4f} ± {np.std(fold_results['f1']):.4f}",
        'F1-Macro':  f"{np.mean(fold_results['f1_macro']):.4f} ± {np.std(fold_results['f1_macro']):.4f}",
        'AUC-ROC':   f"{np.mean(fold_results['auc']):.4f} ± {np.std(fold_results['auc']):.4f}",
        # Raw means for comparison
        '_acc':  np.mean(fold_results['accuracy']),
        '_f1':   np.mean(fold_results['f1']),
        '_f1m':  np.mean(fold_results['f1_macro']),
        '_auc':  np.mean(fold_results['auc']),
    }

    return results, np.array(all_y_true), np.array(all_y_pred), np.array(all_y_prob)

# Run all models
all_results  = []
all_preds    = {}

print(f"{'Model':<22} {'Accuracy':>10} {'F1':>10} {'F1-Macro':>10} {'AUC':>10}")
print("-"*65)

best_model_name = None
best_auc        = 0

for model_name, model in models.items():
    result, y_true, y_pred, y_prob = evaluate_model(
        model, X_full, y, FEATURES_FULL, model_name
    )
    all_results.append(result)
    all_preds[model_name] = (y_true, y_pred, y_prob)

    print(f"{model_name:<22} {result['_acc']:>10.4f} {result['_f1']:>10.4f} "
          f"{result['_f1m']:>10.4f} {result['_auc']:>10.4f}")

    if result['_auc'] > best_auc:
        best_auc        = result['_auc']
        best_model_name = model_name

print()
print(f"🏆 Best model: {best_model_name} (AUC={best_auc:.4f})")
print()

# ============================================================
# STEP 5: RESULTS TABLE
# ============================================================
print("="*60)
print("STEP 5: FULL RESULTS TABLE")
print("="*60)

results_df = pd.DataFrame(all_results)
display_cols = ['Model', 'Accuracy', 'Precision', 'Recall', 'F1-Score', 'F1-Macro', 'AUC-ROC']
print(results_df[display_cols].to_string(index=False))
results_df[display_cols].to_csv(f'{OUTPUT_DIR}/model_results.csv', index=False)
print(f"\n✅ Saved: {OUTPUT_DIR}/model_results.csv")
print()

# ============================================================
# STEP 6: CONFUSION MATRIX FOR BEST MODEL
# ============================================================
print("="*60)
print(f"STEP 6: CONFUSION MATRIX — {best_model_name}")
print("="*60)

y_true_best, y_pred_best, y_prob_best = all_preds[best_model_name]
cm = confusion_matrix(y_true_best, y_pred_best)
print(f"\n{classification_report(y_true_best, y_pred_best, target_names=['Failure', 'Success'])}")

# Plot confusion matrix
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Failure', 'Success'],
            yticklabels=['Failure', 'Success'], ax=ax)
ax.set_title(f'Confusion Matrix — {best_model_name}', fontsize=13, fontweight='bold')
ax.set_ylabel('Actual', fontsize=11)
ax.set_xlabel('Predicted', fontsize=11)
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/confusion_matrix.png', dpi=150)
plt.close()
print(f"✅ Saved: {OUTPUT_DIR}/confusion_matrix.png")

# ============================================================
# STEP 7: FEATURE IMPORTANCE
# ============================================================
print()
print("="*60)
print("STEP 7: FEATURE IMPORTANCE")
print("="*60)

# Train best model on full data with SMOTE
scaler_final = StandardScaler()
X_scaled     = scaler_final.fit_transform(X_full)
smote_final  = SMOTE(random_state=RANDOM_STATE)
X_res, y_res = smote_final.fit_resample(X_scaled, y)

best_model = models[best_model_name]
best_model.fit(X_res, y_res)

# Get feature importance
if hasattr(best_model, 'feature_importances_'):
    importances = best_model.feature_importances_
    fi_df = pd.DataFrame({
        'Feature': FEATURES_FULL,
        'Importance': importances
    }).sort_values('Importance', ascending=False)

    print(fi_df.to_string(index=False))
    fi_df.to_csv(f'{OUTPUT_DIR}/feature_importance.csv', index=False)

    # Plot
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ['#2E75B6' if i == 0 else '#4BACC6' if i < 3 else '#9DC3E6'
              for i in range(len(fi_df))]
    ax.barh(fi_df['Feature'][::-1], fi_df['Importance'][::-1], color=colors[::-1])
    ax.set_title(f'Feature Importance — {best_model_name}', fontsize=13, fontweight='bold')
    ax.set_xlabel('Importance Score', fontsize=11)
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/feature_importance.png', dpi=150)
    plt.close()
    print(f"\n✅ Saved: {OUTPUT_DIR}/feature_importance.png")

# ============================================================
# STEP 8: MODEL COMPARISON CHART
# ============================================================
print()
print("="*60)
print("STEP 8: MODEL COMPARISON CHART")
print("="*60)

model_names  = [r['Model'] for r in all_results]
auc_scores   = [r['_auc']  for r in all_results]
f1_scores    = [r['_f1']   for r in all_results]
f1m_scores   = [r['_f1m']  for r in all_results]
acc_scores   = [r['_acc']  for r in all_results]

x     = np.arange(len(model_names))
width = 0.2

fig, ax = plt.subplots(figsize=(12, 6))
ax.bar(x - 1.5*width, acc_scores,  width, label='Accuracy',  color='#2E75B6')
ax.bar(x - 0.5*width, f1_scores,   width, label='F1-Score',  color='#ED7D31')
ax.bar(x + 0.5*width, f1m_scores,  width, label='F1-Macro',  color='#A9D18E')
ax.bar(x + 1.5*width, auc_scores,  width, label='AUC-ROC',   color='#FF0000')

ax.set_xticks(x)
ax.set_xticklabels(model_names, rotation=15, ha='right', fontsize=10)
ax.set_ylim(0, 1.05)
ax.set_ylabel('Score', fontsize=11)
ax.set_title('Model Comparison — All Metrics', fontsize=13, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/model_comparison.png', dpi=150)
plt.close()
print(f"✅ Saved: {OUTPUT_DIR}/model_comparison.png")

# ============================================================
# STEP 9: SIGNIFICANT FEATURES EXPERIMENT
# ============================================================
print()
print("="*60)
print("STEP 9: SIGNIFICANT FEATURES ONLY EXPERIMENT")
print("="*60)

sig_results = []
print(f"{'Model':<22} {'Accuracy':>10} {'F1':>10} {'AUC':>10}")
print("-"*55)

for model_name, model in models.items():
    result, _, _, _ = evaluate_model(
        model, X_sig, y, FEATURES_SIG, model_name
    )
    sig_results.append({
        'Model': model_name,
        'Accuracy_sig': result['_acc'],
        'F1_sig': result['_f1'],
        'AUC_sig': result['_auc'],
    })
    print(f"{model_name:<22} {result['_acc']:>10.4f} {result['_f1']:>10.4f} {result['_auc']:>10.4f}")

print()

# ============================================================
# FINAL SUMMARY
# ============================================================
print("="*60)
print("FINAL SUMMARY")
print("="*60)
print(f"Dataset        : {len(df)} projects (Java={len(df[df['language']=='Java'])}, Python={len(df[df['language']=='Python'])})")
print(f"Features used  : {len(FEATURES_FULL)}")
print(f"CV Strategy    : {CV_FOLDS}-Fold Stratified + SMOTE")
print(f"Best Model     : {best_model_name}")
print(f"Best AUC-ROC   : {best_auc:.4f}")
print()
print("Results saved to:", OUTPUT_DIR)
print("Files:")
print("  - model_results.csv")
print("  - feature_importance.csv")
print("  - confusion_matrix.png")
print("  - feature_importance.png")
print("  - model_comparison.png")
print()
print("✅ PIPELINE COMPLETE!")
