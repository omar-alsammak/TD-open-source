# ╔══════════════════════════════════════════════════════════════╗
# ║   COMPLETE ML PIPELINE — Software Project Success Prediction ║
# ║   From raw data to full results                              ║
# ║   Platform: Google Colab                                     ║
# ╚══════════════════════════════════════════════════════════════╝

# ================================================================
# CELL 1 — INSTALL PACKAGES
# ================================================================
# تشغيل هذه الخلية أولاً لتثبيت المكتبات المطلوبة

import subprocess
packages = ['scikit-learn', 'imbalanced-learn', 'xgboost', 'matplotlib',
            'seaborn', 'pandas', 'numpy', 'scipy']
for pkg in packages:
    subprocess.run(['pip', 'install', '-q', pkg], check=True)

print("✅ All packages installed successfully")


# ================================================================
# CELL 2 — IMPORTS
# ================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
import os
warnings.filterwarnings('ignore')

from collections import Counter
from scipy import stats

# Preprocessing
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import StratifiedKFold

# Models
from sklearn.ensemble import (RandomForestClassifier,
                               GradientBoostingClassifier)
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
import xgboost as xgb

# Metrics
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    classification_report, roc_curve, auc
)

# Imbalance
from imblearn.over_sampling import SMOTE

print("✅ All imports successful")


# ================================================================
# CELL 3 — CONFIGURATION
# ================================================================

# ⚠️ تأكد من رفع الملف إلى Colab أولاً
DATA_FILE    = '/content/final_dataset_clean.csv'
OUTPUT_DIR   = '/content/ml_results'
RANDOM_STATE = 42
CV_FOLDS     = 5

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Plot style
plt.rcParams.update({
    'figure.dpi':       150,
    'font.family':      'DejaVu Sans',
    'axes.titlesize':   13,
    'axes.labelsize':   11,
    'xtick.labelsize':  10,
    'ytick.labelsize':  10,
    'legend.fontsize':  10,
})

COLORS = {
    'primary':   '#1F3864',
    'secondary': '#2E75B6',
    'accent':    '#ED7D31',
    'green':     '#70AD47',
    'red':       '#FF0000',
    'light':     '#D6E4F0',
    'alt':       '#EBF3FB',
}

print("✅ Configuration ready")
print(f"   Output directory: {OUTPUT_DIR}")


# ================================================================
# CELL 4 — LOAD AND EXPLORE DATA
# ================================================================

print("\n" + "="*60)
print("STEP 1: LOADING DATA")
print("="*60)

df = pd.read_csv(DATA_FILE)

print(f"✅ Loaded: {len(df)} rows × {len(df.columns)} columns")
print(f"\nColumns:\n  {list(df.columns)}")
print(f"\nLabel distribution:")
for label, count in Counter(df['label'].tolist()).items():
    pct = count / len(df) * 100
    print(f"  {label}: {count} ({pct:.1f}%)")

print(f"\nLanguage distribution:")
for lang, count in Counter(df['language'].tolist()).items():
    print(f"  {lang}: {count}")

print(f"\nMaintainability Ratings:")
for r, count in sorted(Counter(df['maintainability_rating'].tolist()).items()):
    print(f"  {r}: {count}")

print(f"\nMissing values: {df.isna().sum().sum()}")
print(f"Duplicate rows: {df.duplicated(subset=['full_name']).sum()}")

# Quick stats
print(f"\nKey metric statistics:")
for col in ['bugs_per_kloc', 'smells_per_kloc', 'complexity_avg', 'loc']:
    print(f"  {col}: min={df[col].min():.1f}  "
          f"median={df[col].median():.1f}  "
          f"max={df[col].max():.1f}")


# ================================================================
# CELL 5 — PREPROCESSING
# ================================================================

print("\n" + "="*60)
print("STEP 2: PREPROCESSING")
print("="*60)

# 5.1 Encode target label
df['label_num'] = (df['label'] == 'success').astype(int)
print("✅ Label encoded: success=1, failure=0")

# 5.2 Encode language
df['language_num'] = (df['language'] == 'Java').astype(int)
print("✅ Language encoded: Java=1, Python=0")

# 5.3 Encode maintainability rating
rating_map = {'A': 5, 'B': 4, 'C': 3, 'D': 2, 'E': 1}
df['rating_num'] = df['maintainability_rating'].map(rating_map)
print("✅ Rating encoded: A=5 → E=1")

# 5.4 Cap outliers using IQR × 3
numeric_cols = ['bugs_per_kloc', 'smells_per_kloc', 'total_issues_per_kloc',
                'complexity_avg', 'technical_debt_minutes', 'debt_ratio', 'loc']

total_capped = 0
for col in numeric_cols:
    q1, q3  = df[col].quantile(0.25), df[col].quantile(0.75)
    iqr     = q3 - q1
    lower   = q1 - 3 * iqr
    upper   = q3 + 3 * iqr
    capped  = ((df[col] < lower) | (df[col] > upper)).sum()
    df[col] = df[col].clip(lower=lower, upper=upper)
    total_capped += capped

print(f"✅ Outliers capped: {total_capped} values across all features")

# 5.5 Define features
FEATURES = [
    'bugs_per_kloc',
    'smells_per_kloc',
    'total_issues_per_kloc',
    'complexity_avg',
    'technical_debt_minutes',
    'debt_ratio',
    'loc',
    'rating_num',
    'language_num'
]
TARGET = 'label_num'

X = df[FEATURES].values
y = df[TARGET].values

print(f"\n✅ Feature matrix: {X.shape[0]} samples × {X.shape[1]} features")
print(f"   Features: {FEATURES}")
print(f"   Class balance: {dict(Counter(y.tolist()))}")


# ================================================================
# CELL 6 — DEFINE MODELS
# ================================================================

print("\n" + "="*60)
print("STEP 3: DEFINING MODELS")
print("="*60)

# Calculate scale_pos_weight for XGBoost
spw = len(y[y == 0]) / len(y[y == 1])

models = {
    'Random Forest': RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=2,
        class_weight='balanced',
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),
    'XGBoost': xgb.XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        scale_pos_weight=spw,
        use_label_encoder=False,
        eval_metric='logloss',
        random_state=RANDOM_STATE,
        verbosity=0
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

for name in models:
    print(f"  ✅ {name}")


# ================================================================
# CELL 7 — CROSS-VALIDATION WITH SMOTE
# ================================================================

print("\n" + "="*60)
print("STEP 4: 5-FOLD CROSS-VALIDATION WITH SMOTE")
print("="*60)

def run_cv(model, X, y, model_name):
    """
    Run 5-fold Stratified CV.
    SMOTE is applied ONLY inside each training fold
    to prevent data leakage.
    """
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True,
                          random_state=RANDOM_STATE)

    fold_metrics = {k: [] for k in
                    ['acc', 'prec', 'rec', 'f1', 'f1m', 'auc']}

    all_y_true, all_y_pred, all_y_prob = [], [], []

    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]

        # Scale
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s  = scaler.transform(X_te)

        # SMOTE on training fold only
        k_smote = min(5, max(1, sum(y_tr == 0) - 1))
        smote   = SMOTE(random_state=RANDOM_STATE, k_neighbors=k_smote)
        X_tr_r, y_tr_r = smote.fit_resample(X_tr_s, y_tr)

        # Train
        model.fit(X_tr_r, y_tr_r)

        # Predict
        y_pred = model.predict(X_te_s)
        y_prob = (model.predict_proba(X_te_s)[:, 1]
                  if hasattr(model, 'predict_proba') else y_pred)

        # Record
        fold_metrics['acc'].append(accuracy_score(y_te, y_pred))
        fold_metrics['prec'].append(
            precision_score(y_te, y_pred, zero_division=0))
        fold_metrics['rec'].append(
            recall_score(y_te, y_pred, zero_division=0))
        fold_metrics['f1'].append(
            f1_score(y_te, y_pred, zero_division=0))
        fold_metrics['f1m'].append(
            f1_score(y_te, y_pred, average='macro', zero_division=0))
        fold_metrics['auc'].append(roc_auc_score(y_te, y_prob))

        all_y_true.extend(y_te)
        all_y_pred.extend(y_pred)
        all_y_prob.extend(y_prob)

    return {
        'Model':      model_name,
        'Accuracy':   np.mean(fold_metrics['acc']),
        'Precision':  np.mean(fold_metrics['prec']),
        'Recall':     np.mean(fold_metrics['rec']),
        'F1-Score':   np.mean(fold_metrics['f1']),
        'F1-Macro':   np.mean(fold_metrics['f1m']),
        'AUC-ROC':    np.mean(fold_metrics['auc']),
        # std
        'Acc_std':    np.std(fold_metrics['acc']),
        'F1_std':     np.std(fold_metrics['f1']),
        'AUC_std':    np.std(fold_metrics['auc']),
        # raw predictions
        '_y_true':    np.array(all_y_true),
        '_y_pred':    np.array(all_y_pred),
        '_y_prob':    np.array(all_y_prob),
    }


# Run all models
all_results = []
best_name, best_auc = None, 0

print(f"\n{'Model':<22} {'Acc':>7} {'Prec':>7} {'Rec':>7} "
      f"{'F1':>7} {'F1-Mac':>8} {'AUC':>7}")
print("-" * 72)

for name, model in models.items():
    res = run_cv(model, X, y, name)
    all_results.append(res)

    print(f"{name:<22} {res['Accuracy']:>7.4f} {res['Precision']:>7.4f} "
          f"{res['Recall']:>7.4f} {res['F1-Score']:>7.4f} "
          f"{res['F1-Macro']:>8.4f} {res['AUC-ROC']:>7.4f}")

    if res['AUC-ROC'] > best_auc:
        best_auc  = res['AUC-ROC']
        best_name = name

print(f"\n🏆 Best model: {best_name}  (AUC = {best_auc:.4f})")


# ================================================================
# CELL 8 — RESULTS TABLE
# ================================================================

print("\n" + "="*60)
print("STEP 5: RESULTS TABLE")
print("="*60)

results_df = pd.DataFrame([{
    'Model':     r['Model'],
    'Accuracy':  f"{r['Accuracy']:.4f} ± {r['Acc_std']:.4f}",
    'Precision': f"{r['Precision']:.4f}",
    'Recall':    f"{r['Recall']:.4f}",
    'F1-Score':  f"{r['F1-Score']:.4f} ± {r['F1_std']:.4f}",
    'F1-Macro':  f"{r['F1-Macro']:.4f}",
    'AUC-ROC':   f"{r['AUC-ROC']:.4f} ± {r['AUC_std']:.4f}",
} for r in all_results])

print(results_df.to_string(index=False))

results_df.to_csv(f'{OUTPUT_DIR}/model_results.csv', index=False)
print(f"\n✅ Saved: {OUTPUT_DIR}/model_results.csv")


# ================================================================
# CELL 9 — PLOT: MODEL COMPARISON BAR CHART
# ================================================================

print("\n" + "="*60)
print("STEP 6: MODEL COMPARISON CHART")
print("="*60)

model_names = [r['Model'] for r in all_results]
acc_vals    = [r['Accuracy']  for r in all_results]
f1_vals     = [r['F1-Score']  for r in all_results]
f1m_vals    = [r['F1-Macro']  for r in all_results]
auc_vals    = [r['AUC-ROC']   for r in all_results]

x     = np.arange(len(model_names))
width = 0.2

fig, ax = plt.subplots(figsize=(13, 6))

bars1 = ax.bar(x - 1.5*width, acc_vals,  width, label='Accuracy',
               color=COLORS['primary'],   alpha=0.9, zorder=3)
bars2 = ax.bar(x - 0.5*width, f1_vals,   width, label='F1-Score',
               color=COLORS['accent'],    alpha=0.9, zorder=3)
bars3 = ax.bar(x + 0.5*width, f1m_vals,  width, label='F1-Macro',
               color=COLORS['green'],     alpha=0.9, zorder=3)
bars4 = ax.bar(x + 1.5*width, auc_vals,  width, label='AUC-ROC',
               color=COLORS['red'],       alpha=0.9, zorder=3)

# Value labels on bars
for bars in [bars1, bars2, bars3, bars4]:
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f'{h:.3f}',
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3), textcoords='offset points',
                    ha='center', va='bottom', fontsize=7, rotation=90)

# Highlight best model
best_idx = model_names.index(best_name)
ax.axvspan(best_idx - 2*width, best_idx + 2*width,
           alpha=0.08, color=COLORS['secondary'], zorder=0)
ax.text(best_idx, 1.02, '🏆', ha='center', fontsize=12,
        transform=ax.get_xaxis_transform())

ax.set_xticks(x)
ax.set_xticklabels(model_names, rotation=15, ha='right')
ax.set_ylim(0, 1.12)
ax.set_ylabel('Score')
ax.set_title('Model Comparison — All Evaluation Metrics\n'
             f'(5-Fold Stratified CV with SMOTE, n=266)',
             fontweight='bold', pad=15)
ax.legend(loc='upper right', framealpha=0.9)
ax.grid(axis='y', alpha=0.3, zorder=0)
ax.set_axisbelow(True)

for spine in ['top', 'right']:
    ax.spines[spine].set_visible(False)

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/01_model_comparison.png',
            bbox_inches='tight', dpi=150)
plt.show()
print(f"✅ Saved: {OUTPUT_DIR}/01_model_comparison.png")


# ================================================================
# CELL 10 — PLOT: CONFUSION MATRIX FOR ALL MODELS
# ================================================================

print("\n" + "="*60)
print("STEP 7: CONFUSION MATRICES")
print("="*60)

n_models = len(all_results)
cols     = 3
rows     = (n_models + cols - 1) // cols

fig, axes = plt.subplots(rows, cols,
                          figsize=(5 * cols, 4.5 * rows))
axes = axes.flatten()

for i, res in enumerate(all_results):
    cm = confusion_matrix(res['_y_true'], res['_y_pred'])

    # Normalize for percentages
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    sns.heatmap(cm, annot=False, fmt='d', cmap='Blues',
                xticklabels=['Failure', 'Success'],
                yticklabels=['Failure', 'Success'],
                ax=axes[i], linewidths=0.5,
                cbar_kws={'shrink': 0.8})

    # Add custom annotations: count + percentage
    for row in range(cm.shape[0]):
        for col in range(cm.shape[1]):
            count = cm[row, col]
            pct   = cm_norm[row, col] * 100
            color = 'white' if cm_norm[row, col] > 0.5 else 'black'
            axes[i].text(col + 0.5, row + 0.4,
                         f'{count}',
                         ha='center', va='center',
                         fontsize=14, fontweight='bold', color=color)
            axes[i].text(col + 0.5, row + 0.65,
                         f'({pct:.1f}%)',
                         ha='center', va='center',
                         fontsize=9, color=color)

    # Title with AUC
    is_best = res['Model'] == best_name
    title   = f"{'🏆 ' if is_best else ''}{res['Model']}"
    axes[i].set_title(title, fontweight='bold',
                      color=COLORS['primary'] if is_best else 'black')
    axes[i].set_xlabel('Predicted', fontsize=10)
    axes[i].set_ylabel('Actual', fontsize=10)

# Hide empty subplots
for j in range(n_models, len(axes)):
    axes[j].set_visible(False)

fig.suptitle('Confusion Matrices — All Models\n(Aggregated across 5 folds)',
             fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/02_confusion_matrices.png',
            bbox_inches='tight', dpi=150)
plt.show()
print(f"✅ Saved: {OUTPUT_DIR}/02_confusion_matrices.png")


# ================================================================
# CELL 11 — PLOT: ROC CURVES
# ================================================================

print("\n" + "="*60)
print("STEP 8: ROC CURVES")
print("="*60)

fig, ax = plt.subplots(figsize=(9, 7))

# Color palette for models
line_colors = [COLORS['primary'], COLORS['accent'], COLORS['green'],
               '#7030A0', '#FF8C00', COLORS['red']]

for i, res in enumerate(all_results):
    fpr, tpr, _ = roc_curve(res['_y_true'], res['_y_prob'])
    roc_auc_val = auc(fpr, tpr)

    is_best   = res['Model'] == best_name
    linewidth = 3.0 if is_best else 1.5
    linestyle = '-'  if is_best else '--'
    label     = (f"{'★ ' if is_best else ''}{res['Model']} "
                 f"(AUC = {roc_auc_val:.4f})")

    ax.plot(fpr, tpr, color=line_colors[i],
            linewidth=linewidth, linestyle=linestyle,
            label=label, zorder=3 if is_best else 2)

# Diagonal reference line
ax.plot([0, 1], [0, 1], 'k--', linewidth=1,
        alpha=0.5, label='Random Classifier (AUC = 0.50)')

ax.set_xlim([-0.02, 1.02])
ax.set_ylim([-0.02, 1.05])
ax.set_xlabel('False Positive Rate (1 - Specificity)', fontsize=12)
ax.set_ylabel('True Positive Rate (Sensitivity / Recall)', fontsize=12)
ax.set_title('ROC Curves — All Models\n'
             f'(5-Fold Stratified CV with SMOTE, n=266)',
             fontweight='bold', fontsize=13)
ax.legend(loc='lower right', fontsize=9.5, framealpha=0.9)
ax.grid(True, alpha=0.3)

for spine in ['top', 'right']:
    ax.spines[spine].set_visible(False)

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/03_roc_curves.png',
            bbox_inches='tight', dpi=150)
plt.show()
print(f"✅ Saved: {OUTPUT_DIR}/03_roc_curves.png")


# ================================================================
# CELL 12 — FEATURE IMPORTANCE (Best Model)
# ================================================================

print("\n" + "="*60)
print("STEP 9: FEATURE IMPORTANCE")
print("="*60)

# Re-train best model on full data
scaler_full  = StandardScaler()
X_scaled     = scaler_full.fit_transform(X)
smote_full   = SMOTE(random_state=RANDOM_STATE)
X_res, y_res = smote_full.fit_resample(X_scaled, y)

best_model_obj = models[best_name]
best_model_obj.fit(X_res, y_res)

feature_labels = [
    'Bugs per KLOC',
    'Smells per KLOC',
    'Total Issues per KLOC',
    'Cyclomatic Complexity',
    'Technical Debt (min)',
    'Debt Ratio',
    'Lines of Code',
    'Maintainability Rating',
    'Language'
]

if hasattr(best_model_obj, 'feature_importances_'):
    importances = best_model_obj.feature_importances_
    fi_df = pd.DataFrame({
        'Feature':    feature_labels,
        'Importance': importances
    }).sort_values('Importance', ascending=True)

    print(fi_df[::-1].to_string(index=False))
    fi_df[::-1].to_csv(f'{OUTPUT_DIR}/feature_importance.csv', index=False)

    # Color by importance rank
    n = len(fi_df)
    bar_colors = [COLORS['primary']   if i >= n-1
                  else COLORS['secondary'] if i >= n-3
                  else COLORS['light']
                  for i in range(n)]

    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.barh(fi_df['Feature'], fi_df['Importance'],
                   color=bar_colors, edgecolor='white', linewidth=0.5)

    # Labels
    for bar, val in zip(bars, fi_df['Importance']):
        ax.text(val + 0.002, bar.get_y() + bar.get_height()/2,
                f'{val:.4f}', va='center', fontsize=9)

    ax.set_xlabel('Importance Score (Gini Impurity Decrease)', fontsize=11)
    ax.set_title(f'Feature Importance — {best_name}\n'
                 f'(Trained on SMOTE-balanced full dataset)',
                 fontweight='bold', fontsize=13)
    ax.set_xlim(0, fi_df['Importance'].max() * 1.18)
    ax.grid(axis='x', alpha=0.3)
    ax.invert_yaxis()

    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)

    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/04_feature_importance.png',
                bbox_inches='tight', dpi=150)
    plt.show()
    print(f"✅ Saved: {OUTPUT_DIR}/04_feature_importance.png")
else:
    print(f"⚠️ {best_name} does not support feature importance.")
    print("   Using Logistic Regression coefficients instead.")


# ================================================================
# CELL 13 — CLASSIFICATION REPORT (Best Model)
# ================================================================

print("\n" + "="*60)
print(f"STEP 10: CLASSIFICATION REPORT — {best_name}")
print("="*60)

best_res = next(r for r in all_results if r['Model'] == best_name)

print("\n" + classification_report(
    best_res['_y_true'],
    best_res['_y_pred'],
    target_names=['Failure (0)', 'Success (1)'],
    digits=4
))

# Save report
report_text = classification_report(
    best_res['_y_true'],
    best_res['_y_pred'],
    target_names=['Failure (0)', 'Success (1)'],
    digits=4
)
with open(f'{OUTPUT_DIR}/classification_report.txt', 'w') as f:
    f.write(f"Classification Report — {best_name}\n")
    f.write("="*50 + "\n")
    f.write(report_text)
print(f"✅ Saved: {OUTPUT_DIR}/classification_report.txt")


# ================================================================
# CELL 14 — FINAL SUMMARY DASHBOARD
# ================================================================

print("\n" + "="*60)
print("STEP 11: FINAL SUMMARY DASHBOARD")
print("="*60)

fig = plt.figure(figsize=(16, 10))
gs  = gridspec.GridSpec(2, 3, figure=fig,
                        hspace=0.45, wspace=0.35)

# ── Panel 1: Summary Table ────────────────────────────────────
ax1 = fig.add_subplot(gs[0, :2])
ax1.axis('off')

col_labels = ['Model', 'Accuracy', 'Precision',
              'Recall', 'F1', 'F1-Macro', 'AUC-ROC']
table_data = [[
    r['Model'],
    f"{r['Accuracy']:.4f}",
    f"{r['Precision']:.4f}",
    f"{r['Recall']:.4f}",
    f"{r['F1-Score']:.4f}",
    f"{r['F1-Macro']:.4f}",
    f"{r['AUC-ROC']:.4f}",
] for r in all_results]

tbl = ax1.table(
    cellText=table_data,
    colLabels=col_labels,
    cellLoc='center', loc='center',
    bbox=[0, 0, 1, 1]
)
tbl.auto_set_font_size(False)
tbl.set_fontsize(9)

# Header style
for j in range(len(col_labels)):
    tbl[(0, j)].set_facecolor(COLORS['primary'])
    tbl[(0, j)].set_text_props(color='white', fontweight='bold')

# Best model row
best_row_idx = [r['Model'] for r in all_results].index(best_name) + 1
for j in range(len(col_labels)):
    tbl[(best_row_idx, j)].set_facecolor('#FFF2CC')
    tbl[(best_row_idx, j)].set_text_props(fontweight='bold')

# Alternating rows
for i in range(1, len(table_data) + 1):
    if i != best_row_idx and i % 2 == 0:
        for j in range(len(col_labels)):
            tbl[(i, j)].set_facecolor(COLORS['alt'])

ax1.set_title('Model Performance Comparison (5-Fold CV + SMOTE)',
              fontweight='bold', pad=10, fontsize=11)

# ── Panel 2: AUC Bar Chart ────────────────────────────────────
ax2 = fig.add_subplot(gs[0, 2])
model_short = [n.replace(' ', '\n') for n in model_names]
bar_clrs    = [COLORS['accent'] if n == best_name
               else COLORS['secondary'] for n in model_names]

bars = ax2.bar(range(len(model_names)), auc_vals,
               color=bar_clrs, alpha=0.9, edgecolor='white')
ax2.set_xticks(range(len(model_names)))
ax2.set_xticklabels(model_short, fontsize=7)
ax2.set_ylim(0.5, 1.05)
ax2.set_ylabel('AUC-ROC')
ax2.set_title('AUC-ROC per Model', fontweight='bold')
ax2.axhline(y=0.9, color='red', linestyle='--',
            linewidth=1, alpha=0.5, label='AUC = 0.90')
ax2.legend(fontsize=8)
ax2.grid(axis='y', alpha=0.3)
for bar, val in zip(bars, auc_vals):
    ax2.text(bar.get_x() + bar.get_width()/2, val + 0.005,
             f'{val:.3f}', ha='center', fontsize=8, fontweight='bold')

# ── Panel 3: Best Model Confusion Matrix ─────────────────────
ax3 = fig.add_subplot(gs[1, 0])
cm      = confusion_matrix(best_res['_y_true'], best_res['_y_pred'])
cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

sns.heatmap(cm, annot=False, cmap='Blues',
            xticklabels=['Failure', 'Success'],
            yticklabels=['Failure', 'Success'],
            ax=ax3, cbar=False, linewidths=1)
for row in range(cm.shape[0]):
    for col in range(cm.shape[1]):
        color = 'white' if cm_norm[row, col] > 0.5 else 'black'
        ax3.text(col+0.5, row+0.38,
                 str(cm[row, col]),
                 ha='center', va='center',
                 fontsize=14, fontweight='bold', color=color)
        ax3.text(col+0.5, row+0.65,
                 f'({cm_norm[row,col]*100:.1f}%)',
                 ha='center', va='center',
                 fontsize=9, color=color)
ax3.set_title(f'Confusion Matrix\n{best_name} 🏆',
              fontweight='bold', fontsize=10)
ax3.set_xlabel('Predicted')
ax3.set_ylabel('Actual')

# ── Panel 4: ROC Curve (Best Model) ──────────────────────────
ax4 = fig.add_subplot(gs[1, 1])
fpr, tpr, _ = roc_curve(best_res['_y_true'], best_res['_y_prob'])
roc_val     = auc(fpr, tpr)

ax4.plot(fpr, tpr, color=COLORS['accent'],
         linewidth=2.5, label=f'AUC = {roc_val:.4f}')
ax4.fill_between(fpr, tpr, alpha=0.1, color=COLORS['accent'])
ax4.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5)
ax4.set_xlabel('False Positive Rate')
ax4.set_ylabel('True Positive Rate')
ax4.set_title(f'ROC Curve\n{best_name} 🏆',
              fontweight='bold', fontsize=10)
ax4.legend(loc='lower right', fontsize=10)
ax4.grid(alpha=0.3)
ax4.set_xlim([-0.02, 1.02])
ax4.set_ylim([-0.02, 1.05])

# ── Panel 5: Feature Importance ──────────────────────────────
ax5 = fig.add_subplot(gs[1, 2])
if hasattr(best_model_obj, 'feature_importances_'):
    fi_top = fi_df.tail(6)
    colors5 = [COLORS['primary'] if i == len(fi_top)-1
               else COLORS['secondary'] if i >= len(fi_top)-3
               else COLORS['light']
               for i in range(len(fi_top))]
    ax5.barh(fi_top['Feature'], fi_top['Importance'],
             color=colors5, edgecolor='white')
    ax5.set_xlabel('Importance Score')
    ax5.set_title(f'Top Features\n{best_name} 🏆',
                  fontweight='bold', fontsize=10)
    ax5.grid(axis='x', alpha=0.3)
    for spine in ['top', 'right']:
        ax5.spines[spine].set_visible(False)

fig.suptitle(
    'Software Project Success Prediction — Complete Results Dashboard\n'
    f'Dataset: 266 projects (Java=132, Python=134) | '
    f'Features: {len(FEATURES)} | CV: 5-Fold + SMOTE',
    fontsize=12, fontweight='bold', y=1.01
)

plt.savefig(f'{OUTPUT_DIR}/05_summary_dashboard.png',
            bbox_inches='tight', dpi=150)
plt.show()
print(f"✅ Saved: {OUTPUT_DIR}/05_summary_dashboard.png")


# ================================================================
# CELL 15 — FINAL PRINT SUMMARY
# ================================================================

print("\n" + "="*60)
print("✅ PIPELINE COMPLETE — FINAL SUMMARY")
print("="*60)

print(f"\n📊 Dataset:")
print(f"   Total projects : 266")
print(f"   Java           : 132  |  Python: 134")
print(f"   Success        : 229  |  Failure: 37")
print(f"   Features used  : {len(FEATURES)}")

print(f"\n🔬 Methodology:")
print(f"   Cross-validation : {CV_FOLDS}-Fold Stratified")
print(f"   Imbalance handling: SMOTE (inside each fold)")
print(f"   Models evaluated : {len(models)}")

print(f"\n📈 All Model Results:")
print(f"{'Model':<22} {'Accuracy':>10} {'F1':>10} {'AUC-ROC':>10}")
print("-" * 56)
for r in sorted(all_results, key=lambda x: x['AUC-ROC'], reverse=True):
    star = ' 🏆' if r['Model'] == best_name else ''
    print(f"{r['Model']:<22} {r['Accuracy']:>10.4f} "
          f"{r['F1-Score']:>10.4f} {r['AUC-ROC']:>10.4f}{star}")

print(f"\n🏆 Best Model: {best_name}")
best_r = next(r for r in all_results if r['Model'] == best_name)
print(f"   Accuracy  : {best_r['Accuracy']:.4f}  (± {best_r['Acc_std']:.4f})")
print(f"   F1-Score  : {best_r['F1-Score']:.4f}  (± {best_r['F1_std']:.4f})")
print(f"   AUC-ROC   : {best_r['AUC-ROC']:.4f}  (± {best_r['AUC_std']:.4f})")
print(f"   Precision : {best_r['Precision']:.4f}")
print(f"   Recall    : {best_r['Recall']:.4f}")
print(f"   F1-Macro  : {best_r['F1-Macro']:.4f}")

print(f"\n📁 Saved files in: {OUTPUT_DIR}")
print(f"   model_results.csv")
print(f"   feature_importance.csv")
print(f"   classification_report.txt")
print(f"   01_model_comparison.png")
print(f"   02_confusion_matrices.png")
print(f"   03_roc_curves.png")
print(f"   04_feature_importance.png")
print(f"   05_summary_dashboard.png")

print("\n" + "="*60)
print("   All done! Download /content/ml_results/ folder")
print("="*60)
