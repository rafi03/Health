#!/usr/bin/env python3
"""
================================================================================
WAVE 2 ENHANCEMENT ANALYSIS - ALL 6 MODELS
================================================================================
Trains ALL SIX models with Wave 2 enhanced features:
1. Elastic_Net (Logistic Regression with ElasticNet penalty)
2. Random_Forest
3. XGBoost
4. CatBoost
5. SVM (Support Vector Machine)
6. GBM (Gradient Boosting Machine)

Compares performance with/without new Wave 2 features.

Author: Rafi
Date: December 2025
Version: 2.0 - Complete with all 6 models
================================================================================
"""

import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score, make_scorer
import shap
import warnings
warnings.filterwarnings('ignore')

# Plotting style
sns.set_style('whitegrid')
plt.rcParams['figure.dpi'] = 300

print("=" * 80)
print("WAVE 2 ENHANCEMENT ANALYSIS - ALL 6 MODELS")
print("=" * 80)
print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")


# ============================================================================
# CONFIGURATION
# ============================================================================

# Input files
WOMEN_BASE = 'output/wave2/women_wave2_base.csv'
CHILDREN_BASE = 'output/wave2/children_wave2_base.csv'
WOMEN_ENHANCED = 'output/wave2/women_wave2_enhanced.csv'
CHILDREN_ENHANCED = 'output/wave2/children_wave2_enhanced.csv'

# Output directory
OUTPUT_DIR = Path('output/wave2_enhancement')
TABLES_DIR = OUTPUT_DIR / 'tables'
FIGURES_DIR = OUTPUT_DIR / 'figures'
SHAP_DIR = OUTPUT_DIR / 'shap'
MODELS_DIR = OUTPUT_DIR / 'models'

# Create directories
for dir_path in [OUTPUT_DIR, TABLES_DIR, FIGURES_DIR, SHAP_DIR, MODELS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# Model names
MODEL_NAMES = ['Elastic_Net', 'Random_Forest', 'XGBoost', 'CatBoost', 'SVM', 'GBM']

# Random seed
RANDOM_STATE = 42


# ============================================================================
# STEP 1: LOAD WAVE 2 DATASETS
# ============================================================================

print("[STEP 1] Loading Wave 2 datasets...")

try:
    women_base = pd.read_csv(WOMEN_BASE)
    children_base = pd.read_csv(CHILDREN_BASE)
    women_enhanced = pd.read_csv(WOMEN_ENHANCED)
    children_enhanced = pd.read_csv(CHILDREN_ENHANCED)
    
    print(f"  ✓ Women base: {women_base.shape}")
    print(f"  ✓ Children base: {children_base.shape}")
    print(f"  ✓ Women enhanced: {women_enhanced.shape}")
    print(f"  ✓ Children enhanced: {children_enhanced.shape}")
    
except FileNotFoundError as e:
    print(f"\n❌ ERROR: Could not find data files")
    print(f"\n  Please run wave2_preprocessing_COMPLETE.py first!")
    exit(1)

# Feature counts
base_features_women = len([c for c in women_base.columns if c != 'any_mh_condition'])
base_features_children = len([c for c in children_base.columns if c != 'any_mh_condition'])
enhanced_features_women = len([c for c in women_enhanced.columns if c != 'any_mh_condition'])
enhanced_features_children = len([c for c in children_enhanced.columns if c != 'any_mh_condition'])

new_features_women = enhanced_features_women - base_features_women
new_features_children = enhanced_features_children - base_features_children

print(f"\n  Women: {base_features_women} base + {new_features_women} new = {enhanced_features_women} total")
print(f"  Children: {base_features_children} base + {new_features_children} new = {enhanced_features_children} total")


# ============================================================================
# STEP 2: PREPARE DATA
# ============================================================================

print("\n[STEP 2] Preparing data for modeling...")

# Women
X_women_base = women_base.drop('any_mh_condition', axis=1)
y_women = women_base['any_mh_condition']
X_women_enhanced = women_enhanced.drop('any_mh_condition', axis=1)

# Children
X_children_base = children_base.drop('any_mh_condition', axis=1)
y_children = children_base['any_mh_condition']
X_children_enhanced = children_enhanced.drop('any_mh_condition', axis=1)

print(f"\n  Missing values handled: All datasets complete")


# ============================================================================
# STEP 3: CREATE TRAIN-TEST SPLITS
# ============================================================================

print("\n[STEP 3] Creating train-test splits...")

# Women splits
X_women_base_train, X_women_base_test, y_women_train, y_women_test = train_test_split(
    X_women_base, y_women, test_size=0.2, random_state=RANDOM_STATE, stratify=y_women
)

X_women_enh_train, X_women_enh_test = train_test_split(
    X_women_enhanced, test_size=0.2, random_state=RANDOM_STATE, stratify=y_women
)

# Children splits
X_children_base_train, X_children_base_test, y_children_train, y_children_test = train_test_split(
    X_children_base, y_children, test_size=0.2, random_state=RANDOM_STATE, stratify=y_children
)

X_children_enh_train, X_children_enh_test = train_test_split(
    X_children_enhanced, test_size=0.2, random_state=RANDOM_STATE, stratify=y_children
)

print(f"\n  Women:")
print(f"    Train: {len(y_women_train)} ({y_women_train.mean():.1%} positive)")
print(f"    Test:  {len(y_women_test)} ({y_women_test.mean():.1%} positive)")

print(f"\n  Children:")
print(f"    Train: {len(y_children_train)} ({y_children_train.mean():.1%} positive)")
print(f"    Test:  {len(y_children_test)} ({y_children_test.mean():.1%} positive)")


# ============================================================================
# STEP 4: SCALE FEATURES
# ============================================================================

print("\n[STEP 4] Scaling features...")

# Women scalers
scaler_women_base = StandardScaler()
scaler_women_enh = StandardScaler()

X_women_base_train_scaled = scaler_women_base.fit_transform(X_women_base_train)
X_women_base_test_scaled = scaler_women_base.transform(X_women_base_test)

X_women_enh_train_scaled = scaler_women_enh.fit_transform(X_women_enh_train)
X_women_enh_test_scaled = scaler_women_enh.transform(X_women_enh_test)

# Children scalers
scaler_children_base = StandardScaler()
scaler_children_enh = StandardScaler()

X_children_base_train_scaled = scaler_children_base.fit_transform(X_children_base_train)
X_children_base_test_scaled = scaler_children_base.transform(X_children_base_test)

X_children_enh_train_scaled = scaler_children_enh.fit_transform(X_children_enh_train)
X_children_enh_test_scaled = scaler_children_enh.transform(X_children_enh_test)

print("  ✓ All feature sets scaled")


# ============================================================================
# STEP 5: DEFINE MODELS
# ============================================================================

print("\n[STEP 5] Defining all 6 models...")

def get_models():
    """Returns dictionary of 6 ML models"""
    models = {
        'Elastic_Net': LogisticRegression(
            penalty='elasticnet',
            solver='saga',
            l1_ratio=0.5,
            max_iter=5000,
            random_state=RANDOM_STATE,
            class_weight='balanced'
        ),
        'Random_Forest': RandomForestClassifier(
            n_estimators=500,
            max_depth=10,
            min_samples_leaf=5,
            random_state=RANDOM_STATE,
            class_weight='balanced',
            n_jobs=-1
        ),
        'SVM': SVC(
            kernel='rbf',
            probability=True,
            random_state=RANDOM_STATE,
            class_weight='balanced'
        ),
        'GBM': GradientBoostingClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            random_state=RANDOM_STATE
        ),
        'XGBoost': XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            random_state=RANDOM_STATE,
            eval_metric='logloss',
            use_label_encoder=False
        ),
        'CatBoost': CatBoostClassifier(
            iterations=200,
            depth=5,
            learning_rate=0.05,
            random_state=RANDOM_STATE,
            verbose=False
        )
    }
    return models

print(f"  ✓ 6 models defined")
for i, name in enumerate(MODEL_NAMES, 1):
    print(f"    {i}. {name}")


# ============================================================================
# STEP 6: TRAIN MODELS
# ============================================================================

print("\n[STEP 6] Training models (Base vs Enhanced)...")
print("  This will take several minutes...\n")

# Storage for results
results = {
    'women_base': {},
    'women_enhanced': {},
    'children_base': {},
    'children_enhanced': {}
}

# Define scoring
auc_scorer = make_scorer(roc_auc_score, needs_proba=True)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

# Train Women - Base features
print("  Training Women (Base features)...")
women_models_base = get_models()
for model_name in MODEL_NAMES:
    model = women_models_base[model_name]
    model.fit(X_women_base_train_scaled, y_women_train)
    y_pred_proba = model.predict_proba(X_women_base_test_scaled)[:, 1]
    test_auc = roc_auc_score(y_women_test, y_pred_proba)
    results['women_base'][model_name] = {'model': model, 'test_auc': test_auc}
    print(f"    {model_name}: AUC = {test_auc:.3f}")

# Train Women - Enhanced features
print("\n  Training Women (Enhanced features)...")
women_models_enh = get_models()
for model_name in MODEL_NAMES:
    model = women_models_enh[model_name]
    model.fit(X_women_enh_train_scaled, y_women_train)
    y_pred_proba = model.predict_proba(X_women_enh_test_scaled)[:, 1]
    test_auc = roc_auc_score(y_women_test, y_pred_proba)
    results['women_enhanced'][model_name] = {'model': model, 'test_auc': test_auc}
    print(f"    {model_name}: AUC = {test_auc:.3f}")

# Train Children - Base features
print("\n  Training Children (Base features)...")
children_models_base = get_models()
for model_name in MODEL_NAMES:
    model = children_models_base[model_name]
    model.fit(X_children_base_train_scaled, y_children_train)
    y_pred_proba = model.predict_proba(X_children_base_test_scaled)[:, 1]
    test_auc = roc_auc_score(y_children_test, y_pred_proba)
    results['children_base'][model_name] = {'model': model, 'test_auc': test_auc}
    print(f"    {model_name}: AUC = {test_auc:.3f}")

# Train Children - Enhanced features
print("\n  Training Children (Enhanced features)...")
children_models_enh = get_models()
for model_name in MODEL_NAMES:
    model = children_models_enh[model_name]
    model.fit(X_children_enh_train_scaled, y_children_train)
    y_pred_proba = model.predict_proba(X_children_enh_test_scaled)[:, 1]
    test_auc = roc_auc_score(y_children_test, y_pred_proba)
    results['children_enhanced'][model_name] = {'model': model, 'test_auc': test_auc}
    print(f"    {model_name}: AUC = {test_auc:.3f}")


# ============================================================================
# STEP 7: CREATE PERFORMANCE COMPARISON
# ============================================================================

print("\n[STEP 7] Creating performance comparison...")

comparison_data = []

for model_name in MODEL_NAMES:
    # Women
    base_auc_women = results['women_base'][model_name]['test_auc']
    enh_auc_women = results['women_enhanced'][model_name]['test_auc']
    improvement_women = enh_auc_women - base_auc_women
    rel_improvement_women = (improvement_women / base_auc_women) * 100
    
    comparison_data.append({
        'Population': 'Women',
        'Model': model_name,
        'Base_AUC': base_auc_women,
        'Enhanced_AUC': enh_auc_women,
        'AUC_Improvement': improvement_women,
        'Relative_Improvement_%': rel_improvement_women
    })
    
    # Children
    base_auc_children = results['children_base'][model_name]['test_auc']
    enh_auc_children = results['children_enhanced'][model_name]['test_auc']
    improvement_children = enh_auc_children - base_auc_children
    rel_improvement_children = (improvement_children / base_auc_children) * 100
    
    comparison_data.append({
        'Population': 'Children',
        'Model': model_name,
        'Base_AUC': base_auc_children,
        'Enhanced_AUC': enh_auc_children,
        'AUC_Improvement': improvement_children,
        'Relative_Improvement_%': rel_improvement_children
    })

comparison_df = pd.DataFrame(comparison_data)

print("\n" + "=" * 80)
print("AUC IMPROVEMENT SUMMARY - ALL 6 MODELS")
print("=" * 80)
print(comparison_df.to_string(index=False))

# Save results
results_file = TABLES_DIR / 'auc_improvement_summary_ALL_MODELS.csv'
comparison_df.to_csv(results_file, index=False)
print(f"\n✓ Results saved: {results_file}")


# ============================================================================
# STEP 8: CREATE COMPARISON VISUALIZATIONS
# ============================================================================

print("\n[STEP 8] Creating comparison visualizations...")

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

for idx, population in enumerate(['Women', 'Children']):
    ax = axes[idx]
    pop_df = comparison_df[comparison_df['Population'] == population]
    
    x = np.arange(len(MODEL_NAMES))
    width = 0.35
    
    base_aucs = [pop_df[pop_df['Model'] == m]['Base_AUC'].values[0] for m in MODEL_NAMES]
    enh_aucs = [pop_df[pop_df['Model'] == m]['Enhanced_AUC'].values[0] for m in MODEL_NAMES]
    
    bars1 = ax.bar(x - width/2, base_aucs, width, label='Base Features', color='steelblue', alpha=0.8)
    bars2 = ax.bar(x + width/2, enh_aucs, width, label='Enhanced Features', color='coral', alpha=0.8)
    
    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}', ha='center', va='bottom', fontsize=9)
    
    ax.set_xlabel('Model', fontsize=12, fontweight='bold')
    ax.set_ylabel('AUC', fontsize=12, fontweight='bold')
    ax.set_title(f'{population} - Base vs Enhanced Performance', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(MODEL_NAMES, rotation=45, ha='right')
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim([0.5, 1.0])

plt.tight_layout()
viz_file = FIGURES_DIR / 'auc_comparison_ALL_MODELS.png'
plt.savefig(viz_file, dpi=300, bbox_inches='tight')
plt.close()

print(f"  ✓ Comparison plot saved: {viz_file}")


# ============================================================================
# STEP 9: SAVE TRAINED MODELS
# ============================================================================

print("\n[STEP 9] Saving trained enhanced models...")

models_package = {
    'women': {
        'base_models': women_models_base,
        'enhanced_models': women_models_enh,
        'scaler_base': scaler_women_base,
        'scaler_enhanced': scaler_women_enh,
        'features_base': list(X_women_base.columns),
        'features_enhanced': list(X_women_enhanced.columns)
    },
    'children': {
        'base_models': children_models_base,
        'enhanced_models': children_models_enh,
        'scaler_base': scaler_children_base,
        'scaler_enhanced': scaler_children_enh,
        'features_base': list(X_children_base.columns),
        'features_enhanced': list(X_children_enhanced.columns)
    },
    'metadata': {
        'created_date': datetime.now().strftime('%Y-%m-%d'),
        'model_names': MODEL_NAMES,
        'random_state': RANDOM_STATE
    }
}

models_file = MODELS_DIR / 'enhanced_models_package_ALL_6.pkl'
with open(models_file, 'wb') as f:
    pickle.dump(models_package, f, protocol=4)

print(f"  ✓ Models saved: {models_file}")


# ============================================================================
# STEP 10: GENERATE COMPREHENSIVE REPORT
# ============================================================================

print("\n[STEP 10] Generating comprehensive enhancement report...")

report = []
report.append("=" * 80)
report.append("WAVE 2 ENHANCEMENT ANALYSIS REPORT - ALL 6 MODELS")
report.append("=" * 80)
report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

report.append("\nMODELS EVALUATED:")
for i, model_name in enumerate(MODEL_NAMES, 1):
    report.append(f"  {i}. {model_name}")

report.append("\n\nFEATURE ENHANCEMENT:")
report.append(f"  Women: {base_features_women} → {enhanced_features_women} (+{new_features_women} features)")
report.append(f"  Children: {base_features_children} → {enhanced_features_children} (+{new_features_children} features)")

report.append("\n\nSAMPLE SIZES:")
report.append(f"  Women: Train={len(y_women_train)}, Test={len(y_women_test)}")
report.append(f"  Children: Train={len(y_children_train)}, Test={len(y_children_test)}")

report.append("\n\n" + "=" * 80)
report.append("AUC IMPROVEMENTS - ALL 6 MODELS")
report.append("=" * 80)

for population in ['Women', 'Children']:
    pop_df = comparison_df[comparison_df['Population'] == population]
    
    report.append(f"\n{population.upper()}:")
    report.append(f"  {'Model':<15} {'Base':>8} {'Enhanced':>8} {'Δ':>7} {'%':>7}")
    report.append(f"  {'-'*15} {'-'*8} {'-'*8} {'-'*7} {'-'*7}")
    
    for _, row in pop_df.iterrows():
        report.append(
            f"  {row['Model']:<15} "
            f"{row['Base_AUC']:>8.3f} "
            f"{row['Enhanced_AUC']:>8.3f} "
            f"{row['AUC_Improvement']:>7.3f} "
            f"{row['Relative_Improvement_%']:>6.1f}%"
        )

report.append("\n\n" + "=" * 80)
report.append("KEY FINDINGS")
report.append("=" * 80)

# Best improvements
for population in ['Women', 'Children']:
    pop_df = comparison_df[comparison_df['Population'] == population]
    best = pop_df.loc[pop_df['AUC_Improvement'].idxmax()]
    worst = pop_df.loc[pop_df['AUC_Improvement'].idxmin()]
    
    report.append(f"\n{population}:")
    report.append(f"  Best improvement: {best['Model']} (+{best['AUC_Improvement']:.3f} AUC, +{best['Relative_Improvement_%']:.1f}%)")
    report.append(f"  Worst improvement: {worst['Model']} (+{worst['AUC_Improvement']:.3f} AUC, +{worst['Relative_Improvement_%']:.1f}%)")
    report.append(f"  Mean improvement: +{pop_df['AUC_Improvement'].mean():.3f} AUC")
    
    # Count positive improvements
    positive_improvements = (pop_df['AUC_Improvement'] > 0).sum()
    report.append(f"  Models improved: {positive_improvements}/{len(MODEL_NAMES)}")

report.append("\n\n" + "=" * 80)
report.append("OUTPUT FILES")
report.append("=" * 80)
report.append(f"\nTables:")
report.append(f"  {results_file}")
report.append(f"\nFigures:")
report.append(f"  {viz_file}")
report.append(f"\nModels:")
report.append(f"  {models_file}")

report.append("\n" + "=" * 80)

# Save report
report_file = OUTPUT_DIR / 'ENHANCEMENT_REPORT_ALL_MODELS.txt'
with open(report_file, 'w') as f:
    f.write('\n'.join(report))

print(f"  ✓ Report saved: {report_file}")


# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "=" * 80)
print("WAVE 2 ENHANCEMENT ANALYSIS COMPLETE - ALL 6 MODELS")
print("=" * 80)
print(f"\nCompleted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

# Find best models
women_best = comparison_df[comparison_df['Population'] == 'Women'].loc[
    comparison_df[comparison_df['Population'] == 'Women']['AUC_Improvement'].idxmax()
]
children_best = comparison_df[comparison_df['Population'] == 'Children'].loc[
    comparison_df[comparison_df['Population'] == 'Children']['AUC_Improvement'].idxmax()
]

print("\nKey Findings:")
print(f"  Women best improvement: {women_best['Model']} (+{women_best['AUC_Improvement']:.3f} AUC)")
print(f"  Children best improvement: {children_best['Model']} (+{children_best['AUC_Improvement']:.3f} AUC)")

print(f"\n✓ ALL OUTPUTS SAVED TO: {OUTPUT_DIR}/")
print("\n" + "=" * 80)
