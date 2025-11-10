"""
ROHINGYA REFUGEE MENTAL HEALTH PREDICTION - WEEK 1
Days 5-7: Preliminary ML Models with Feature Importance Validation

Author: Research Team
Date: 2025-11-09
Purpose: Build preliminary models (Elastic Net, Random Forest, XGBoost) with:
         - Stratified sampling for low-prevalence features (sexual violence)
         - Permutation importance validation
         - Cross-method feature importance comparison
         - Sensitivity analyses

Work Plan Reference: Phase 1, Week 1, Day 5-7
Critical Updates: Low-prevalence handling, permutation importance (work plan requirement)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from datetime import datetime
from pathlib import Path
import pickle

# ML libraries
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegressionCV
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (roc_auc_score, roc_curve, confusion_matrix, 
                             classification_report, accuracy_score)
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance

warnings.filterwarnings('ignore')

# Set display and plotting options
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300

# Create output directories
Path('output').mkdir(exist_ok=True)
Path('output/models').mkdir(exist_ok=True)
Path('output/tables').mkdir(exist_ok=True)
Path('output/figures').mkdir(exist_ok=True)

print("="*80)
print("ROHINGYA REFUGEE MENTAL HEALTH PREDICTION - WEEK 1, DAY 5-7")
print("Preliminary ML Models with Feature Importance Validation")
print("="*80)
print(f"Processing started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

# ============================================================================
# PART 1: LOAD CLEANED ML-READY DATASETS
# ============================================================================

print("\n[STEP 1] Loading ML-ready datasets...")

women_df = pd.read_csv('output/women_wave1_ml_ready_cleaned.csv')
children_df = pd.read_csv('output/children_wave1_ml_ready_cleaned.csv')

print(f"✓ Women dataset: {women_df.shape}")
print(f"✓ Children dataset: {children_df.shape}")

# Separate features and outcome
X_women = women_df.drop(columns=['any_mh_condition'])
y_women = women_df['any_mh_condition']

X_children = children_df.drop(columns=['any_mh_condition'])
y_children = children_df['any_mh_condition']

print(f"\nWomen: {X_women.shape[1]} predictors, outcome prevalence: {y_women.mean():.1%}")
print(f"Children: {X_children.shape[1]} predictors, outcome prevalence: {y_children.mean():.1%}")

# ============================================================================
# PART 2: CRITICAL - CHECK LOW-PREVALENCE FEATURES
# ============================================================================

print("\n[STEP 2] Checking low-prevalence features...")

print("\n🚨 SEXUAL VIOLENCE PREVALENCE CHECK:")
print(f"Women: {X_women['dv_sexual'].sum()} cases ({X_women['dv_sexual'].mean():.1%})")
print(f"Children: {X_children['dv_sexual'].sum()} cases ({X_children['dv_sexual'].mean():.1%})")

if X_women['dv_sexual'].sum() < 30:
    print("⚠️  WARNING: Low sexual violence prevalence in women (<30 cases)")
    print("   → Will use stratified sampling")
if X_children['dv_sexual'].sum() < 15:
    print("⚠️  WARNING: Very low sexual violence prevalence in children (<15 cases)")
    print("   → Will use stratified sampling + sensitivity analysis")

# ============================================================================
# PART 3: STRATIFIED TRAIN-TEST SPLIT (CRITICAL)
# ============================================================================

print("\n[STEP 3] Creating stratified train-test splits...")
print("Note: Stratifying on both outcome AND sexual violence to ensure representation")

def stratified_split_with_sexual_violence(X, y, test_size=0.2, random_state=42):
    """
    Create train-test split stratified on both outcome and sexual violence.
    Critical for low-prevalence features.
    """
    # Create combined stratification key
    stratify_df = pd.DataFrame({
        'outcome': y.values,
        'dv_sexual': X['dv_sexual'].values
    })
    stratify_key = stratify_df.apply(
        lambda row: f"{int(row['outcome'])}_{int(row['dv_sexual'])}", axis=1
    )
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=test_size, 
        random_state=random_state,
        stratify=stratify_key
    )
    
    return X_train, X_test, y_train, y_test

# Women split
X_women_train, X_women_test, y_women_train, y_women_test = stratified_split_with_sexual_violence(
    X_women, y_women, test_size=0.2, random_state=42
)

print(f"\nWOMEN SPLIT:")
print(f"Train: {X_women_train.shape[0]} samples")
print(f"  - Sexual violence: {X_women_train['dv_sexual'].sum()} cases")
print(f"  - Outcome positive: {y_women_train.sum()} cases")
print(f"Test: {X_women_test.shape[0]} samples")
print(f"  - Sexual violence: {X_women_test['dv_sexual'].sum()} cases (target: ≥5)")
print(f"  - Outcome positive: {y_women_test.sum()} cases")

# Children split
X_children_train, X_children_test, y_children_train, y_children_test = stratified_split_with_sexual_violence(
    X_children, y_children, test_size=0.2, random_state=42
)

print(f"\nCHILDREN SPLIT:")
print(f"Train: {X_children_train.shape[0]} samples")
print(f"  - Sexual violence: {X_children_train['dv_sexual'].sum()} cases")
print(f"  - Outcome positive: {y_children_train.sum()} cases")
print(f"Test: {X_children_test.shape[0]} samples")
print(f"  - Sexual violence: {X_children_test['dv_sexual'].sum()} cases (target: ≥3)")
print(f"  - Outcome positive: {y_children_test.sum()} cases")

# ============================================================================
# PART 4: STANDARDIZE FEATURES (for Elastic Net)
# ============================================================================

print("\n[STEP 4] Standardizing features for Elastic Net...")

scaler_women = StandardScaler()
X_women_train_scaled = scaler_women.fit_transform(X_women_train)
X_women_test_scaled = scaler_women.transform(X_women_test)

scaler_children = StandardScaler()
X_children_train_scaled = scaler_children.fit_transform(X_children_train)
X_children_test_scaled = scaler_children.transform(X_children_test)

print("✓ Features standardized (mean=0, std=1)")

# ============================================================================
# PART 5: BUILD MODELS - WOMEN
# ============================================================================

print("\n" + "="*80)
print("BUILDING MODELS - WOMEN")
print("="*80)

# 5.1: Elastic Net (with class weighting)
print("\n[STEP 5.1] Training Elastic Net (women)...")

elastic_women = LogisticRegressionCV(
    penalty='elasticnet',
    solver='saga',
    cv=5,
    class_weight='balanced',  # CRITICAL: handles class imbalance
    l1_ratios=[0.1, 0.3, 0.5, 0.7, 0.9],
    max_iter=5000,
    random_state=42,
    n_jobs=-1
)

elastic_women.fit(X_women_train_scaled, y_women_train)

# Predictions
y_women_pred_elastic = elastic_women.predict_proba(X_women_test_scaled)[:, 1]
auc_women_elastic = roc_auc_score(y_women_test, y_women_pred_elastic)

print(f"✓ Elastic Net trained")
print(f"  Best l1_ratio: {elastic_women.l1_ratio_[0]:.2f}")
print(f"  Best C: {elastic_women.C_[0]:.4f}")
print(f"  Test AUC: {auc_women_elastic:.3f}")

# 5.2: Random Forest (with class weighting)
print("\n[STEP 5.2] Training Random Forest (women)...")

rf_women = RandomForestClassifier(
    n_estimators=500,
    max_depth=10,
    min_samples_split=20,
    min_samples_leaf=10,
    class_weight='balanced_subsample',  # CRITICAL: handles class imbalance
    random_state=42,
    n_jobs=-1
)

rf_women.fit(X_women_train, y_women_train)

y_women_pred_rf = rf_women.predict_proba(X_women_test)[:, 1]
auc_women_rf = roc_auc_score(y_women_test, y_women_pred_rf)

print(f"✓ Random Forest trained")
print(f"  Test AUC: {auc_women_rf:.3f}")

# 5.3: XGBoost (with scale_pos_weight)
print("\n[STEP 5.3] Training XGBoost (women)...")

# Calculate scale_pos_weight
scale_pos_weight_women = (y_women_train == 0).sum() / (y_women_train == 1).sum()

xgb_women = XGBClassifier(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.01,
    scale_pos_weight=scale_pos_weight_women,  # CRITICAL: handles class imbalance
    random_state=42,
    n_jobs=-1,
    eval_metric='logloss'
)

xgb_women.fit(X_women_train, y_women_train)

y_women_pred_xgb = xgb_women.predict_proba(X_women_test)[:, 1]
auc_women_xgb = roc_auc_score(y_women_test, y_women_pred_xgb)

print(f"✓ XGBoost trained")
print(f"  Scale pos weight: {scale_pos_weight_women:.2f}")
print(f"  Test AUC: {auc_women_xgb:.3f}")

# ============================================================================
# PART 6: BUILD MODELS - CHILDREN
# ============================================================================

print("\n" + "="*80)
print("BUILDING MODELS - CHILDREN")
print("="*80)

# 6.1: Elastic Net
print("\n[STEP 6.1] Training Elastic Net (children)...")

elastic_children = LogisticRegressionCV(
    penalty='elasticnet',
    solver='saga',
    cv=5,
    class_weight='balanced',
    l1_ratios=[0.1, 0.3, 0.5, 0.7, 0.9],
    max_iter=5000,
    random_state=42,
    n_jobs=-1
)

elastic_children.fit(X_children_train_scaled, y_children_train)

y_children_pred_elastic = elastic_children.predict_proba(X_children_test_scaled)[:, 1]
auc_children_elastic = roc_auc_score(y_children_test, y_children_pred_elastic)

print(f"✓ Elastic Net trained")
print(f"  Best l1_ratio: {elastic_children.l1_ratio_[0]:.2f}")
print(f"  Best C: {elastic_children.C_[0]:.4f}")
print(f"  Test AUC: {auc_children_elastic:.3f}")

# 6.2: Random Forest
print("\n[STEP 6.2] Training Random Forest (children)...")

rf_children = RandomForestClassifier(
    n_estimators=500,
    max_depth=10,
    min_samples_split=20,
    min_samples_leaf=10,
    class_weight='balanced_subsample',
    random_state=42,
    n_jobs=-1
)

rf_children.fit(X_children_train, y_children_train)

y_children_pred_rf = rf_children.predict_proba(X_children_test)[:, 1]
auc_children_rf = roc_auc_score(y_children_test, y_children_pred_rf)

print(f"✓ Random Forest trained")
print(f"  Test AUC: {auc_children_rf:.3f}")

# 6.3: XGBoost
print("\n[STEP 6.3] Training XGBoost (children)...")

scale_pos_weight_children = (y_children_train == 0).sum() / (y_children_train == 1).sum()

xgb_children = XGBClassifier(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.01,
    scale_pos_weight=scale_pos_weight_children,
    random_state=42,
    n_jobs=-1,
    eval_metric='logloss'
)

xgb_children.fit(X_children_train, y_children_train)

y_children_pred_xgb = xgb_children.predict_proba(X_children_test)[:, 1]
auc_children_xgb = roc_auc_score(y_children_test, y_children_pred_xgb)

print(f"✓ XGBoost trained")
print(f"  Scale pos weight: {scale_pos_weight_children:.2f}")
print(f"  Test AUC: {auc_children_xgb:.3f}")

# ============================================================================
# PART 7: PERMUTATION IMPORTANCE (WORK PLAN REQUIREMENT)
# ============================================================================

print("\n" + "="*80)
print("PERMUTATION IMPORTANCE ANALYSIS (Work Plan Requirement)")
print("="*80)

print("\n[STEP 7.1] Calculating permutation importance for Random Forest (women)...")

perm_imp_women = permutation_importance(
    rf_women, X_women_test, y_women_test,
    n_repeats=30,  # 30 repeats for stable estimates
    scoring='roc_auc',
    random_state=42,
    n_jobs=-1
)

perm_results_women = pd.DataFrame({
    'Feature': X_women.columns,
    'Importance': perm_imp_women.importances_mean,
    'Std': perm_imp_women.importances_std
}).sort_values('Importance', ascending=False)

print("\n✓ Top 10 features (Permutation Importance - Women):")
print(perm_results_women.head(10).to_string(index=False))

print("\n[STEP 7.2] Calculating permutation importance for Random Forest (children)...")

perm_imp_children = permutation_importance(
    rf_children, X_children_test, y_children_test,
    n_repeats=30,
    scoring='roc_auc',
    random_state=42,
    n_jobs=-1
)

perm_results_children = pd.DataFrame({
    'Feature': X_children.columns,
    'Importance': perm_imp_children.importances_mean,
    'Std': perm_imp_children.importances_std
}).sort_values('Importance', ascending=False)

print("\n✓ Top 10 features (Permutation Importance - Children):")
print(perm_results_children.head(10).to_string(index=False))

# Save permutation importance results
perm_results_women.to_csv('output/tables/permutation_importance_rf_women.csv', index=False)
perm_results_children.to_csv('output/tables/permutation_importance_rf_children.csv', index=False)

print("\n✓ Permutation importance results saved")

# ============================================================================
# PART 8: FEATURE IMPORTANCE COMPARISON TABLE
# ============================================================================

print("\n[STEP 8] Creating cross-method feature importance comparison...")

def create_importance_comparison(X, elastic_model, rf_model, xgb_model, perm_results):
    """
    Compare feature importance across methods.
    """
    importance_df = pd.DataFrame({
        'Feature': X.columns,
        'Elastic_Net_Coef': np.abs(elastic_model.coef_[0]),
        'RF_Gini': rf_model.feature_importances_,
        'RF_Permutation': perm_results['Importance'].values,
        'XGBoost_Gain': xgb_model.feature_importances_
    })
    
    # Rank each method
    for col in ['Elastic_Net_Coef', 'RF_Gini', 'RF_Permutation', 'XGBoost_Gain']:
        importance_df[f'{col}_Rank'] = importance_df[col].rank(ascending=False)
    
    # Average rank
    rank_cols = [c for c in importance_df.columns if '_Rank' in c]
    importance_df['Avg_Rank'] = importance_df[rank_cols].mean(axis=1)
    
    return importance_df.sort_values('Avg_Rank')

# Women
importance_comparison_women = create_importance_comparison(
    X_women, elastic_women, rf_women, xgb_women, perm_results_women
)

print("\n✓ FEATURE IMPORTANCE COMPARISON - WOMEN (Top 10):")
print(importance_comparison_women[['Feature', 'Elastic_Net_Coef', 'RF_Permutation', 'Avg_Rank']].head(10).to_string(index=False))

# Children
importance_comparison_children = create_importance_comparison(
    X_children, elastic_children, rf_children, xgb_children, perm_results_children
)

print("\n✓ FEATURE IMPORTANCE COMPARISON - CHILDREN (Top 10):")
print(importance_comparison_children[['Feature', 'Elastic_Net_Coef', 'RF_Permutation', 'Avg_Rank']].head(10).to_string(index=False))

# Save
importance_comparison_women.to_csv('output/tables/feature_importance_comparison_women.csv', index=False)
importance_comparison_children.to_csv('output/tables/feature_importance_comparison_children.csv', index=False)

print("\n✓ Feature importance comparison tables saved")

# Check consistency
top5_elastic_women = set(importance_comparison_women.nlargest(5, 'Elastic_Net_Coef')['Feature'])
top5_perm_women = set(importance_comparison_women.nlargest(5, 'RF_Permutation')['Feature'])
consistency_women = len(top5_elastic_women & top5_perm_women) / 5

print(f"\n📊 Top-5 consistency (Women): {consistency_women:.0%}")

top5_elastic_children = set(importance_comparison_children.nlargest(5, 'Elastic_Net_Coef')['Feature'])
top5_perm_children = set(importance_comparison_children.nlargest(5, 'RF_Permutation')['Feature'])
consistency_children = len(top5_elastic_children & top5_perm_children) / 5

print(f"📊 Top-5 consistency (Children): {consistency_children:.0%}")

if consistency_women >= 0.6 and consistency_children >= 0.6:
    print("✓ High consistency (>60%) indicates robust findings")
else:
    print("⚠️  Lower consistency suggests feature importance may be method-dependent")

# ============================================================================
# PART 9: SENSITIVITY ANALYSIS - SEXUAL VIOLENCE
# ============================================================================

print("\n" + "="*80)
print("SENSITIVITY ANALYSIS: Sexual Violence Contribution")
print("="*80)

print("\n[STEP 9] Testing model stability with/without sexual violence...")

# Women - without sexual violence
features_without_sexual_women = [f for f in X_women.columns if f != 'dv_sexual']

rf_no_sexual_women = RandomForestClassifier(
    n_estimators=500, max_depth=10, class_weight='balanced_subsample', 
    random_state=42, n_jobs=-1
)
rf_no_sexual_women.fit(X_women_train[features_without_sexual_women], y_women_train)
y_pred_no_sexual_women = rf_no_sexual_women.predict_proba(X_women_test[features_without_sexual_women])[:, 1]
auc_no_sexual_women = roc_auc_score(y_women_test, y_pred_no_sexual_women)

print(f"\nWOMEN:")
print(f"  AUC with sexual violence:    {auc_women_rf:.3f}")
print(f"  AUC without sexual violence: {auc_no_sexual_women:.3f}")
print(f"  ΔAUC: {auc_women_rf - auc_no_sexual_women:.3f}")

if (auc_women_rf - auc_no_sexual_women) > 0.01:
    print("  → Sexual violence contributes meaningfully (ΔAUC > 0.01)")
else:
    print("  → Sexual violence contribution minimal (ΔAUC ≤ 0.01)")

# Children - without sexual violence
features_without_sexual_children = [f for f in X_children.columns if f != 'dv_sexual']

rf_no_sexual_children = RandomForestClassifier(
    n_estimators=500, max_depth=10, class_weight='balanced_subsample',
    random_state=42, n_jobs=-1
)
rf_no_sexual_children.fit(X_children_train[features_without_sexual_children], y_children_train)
y_pred_no_sexual_children = rf_no_sexual_children.predict_proba(X_children_test[features_without_sexual_children])[:, 1]
auc_no_sexual_children = roc_auc_score(y_children_test, y_pred_no_sexual_children)

print(f"\nCHILDREN:")
print(f"  AUC with sexual violence:    {auc_children_rf:.3f}")
print(f"  AUC without sexual violence: {auc_no_sexual_children:.3f}")
print(f"  ΔAUC: {auc_children_rf - auc_no_sexual_children:.3f}")

if (auc_children_rf - auc_no_sexual_children) > 0.01:
    print("  → Sexual violence contributes meaningfully (ΔAUC > 0.01)")
else:
    print("  ⚠️  Sexual violence contribution minimal (ΔAUC ≤ 0.01)")
    print("     Likely due to low prevalence (n=7)")
    print("     → Consider pooling Wave 1 + Wave 2 for sexual violence analysis")

# Save sensitivity analysis results
sensitivity_df = pd.DataFrame({
    'Population': ['Women', 'Children'],
    'Sexual_Violence_Cases': [X_women['dv_sexual'].sum(), X_children['dv_sexual'].sum()],
    'AUC_With_Sexual': [auc_women_rf, auc_children_rf],
    'AUC_Without_Sexual': [auc_no_sexual_women, auc_no_sexual_children],
    'Delta_AUC': [auc_women_rf - auc_no_sexual_women, auc_children_rf - auc_no_sexual_children]
})

sensitivity_df.to_csv('output/tables/sensitivity_sexual_violence.csv', index=False)
print("\n✓ Sensitivity analysis results saved: output/tables/sensitivity_sexual_violence.csv")

# ============================================================================
# PART 10: SAVE MODELS
# ============================================================================

print("\n[STEP 10] Saving trained models...")

# Women
pickle.dump(elastic_women, open('output/models/women_elastic_net.pkl', 'wb'))
pickle.dump(rf_women, open('output/models/women_random_forest.pkl', 'wb'))
pickle.dump(xgb_women, open('output/models/women_xgboost.pkl', 'wb'))
pickle.dump(scaler_women, open('output/models/women_scaler.pkl', 'wb'))

# Children
pickle.dump(elastic_children, open('output/models/children_elastic_net.pkl', 'wb'))
pickle.dump(rf_children, open('output/models/children_random_forest.pkl', 'wb'))
pickle.dump(xgb_children, open('output/models/children_xgboost.pkl', 'wb'))
pickle.dump(scaler_children, open('output/models/children_scaler.pkl', 'wb'))

print("✓ All models saved to output/models/")

# ============================================================================
# PART 11: CREATE SUMMARY PERFORMANCE TABLE
# ============================================================================

print("\n[STEP 11] Creating model performance summary...")

performance_df = pd.DataFrame({
    'Population': ['Women', 'Women', 'Women', 'Children', 'Children', 'Children'],
    'Model': ['Elastic Net', 'Random Forest', 'XGBoost'] * 2,
    'AUC': [auc_women_elastic, auc_women_rf, auc_women_xgb,
            auc_children_elastic, auc_children_rf, auc_children_xgb],
    'N_Train': [X_women_train.shape[0]] * 3 + [X_children_train.shape[0]] * 3,
    'N_Test': [X_women_test.shape[0]] * 3 + [X_children_test.shape[0]] * 3
})

print("\n✓ MODEL PERFORMANCE SUMMARY:")
print(performance_df.to_string(index=False))

performance_df.to_csv('output/tables/model_performance_summary.csv', index=False)

# ============================================================================
# PART 12: CREATE VISUALIZATIONS
# ============================================================================

print("\n[STEP 12] Creating visualizations...")

# 12.1: ROC Curves
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Women ROC
fpr_elastic_w, tpr_elastic_w, _ = roc_curve(y_women_test, y_women_pred_elastic)
fpr_rf_w, tpr_rf_w, _ = roc_curve(y_women_test, y_women_pred_rf)
fpr_xgb_w, tpr_xgb_w, _ = roc_curve(y_women_test, y_women_pred_xgb)

axes[0].plot(fpr_elastic_w, tpr_elastic_w, label=f'Elastic Net (AUC={auc_women_elastic:.3f})', linewidth=2)
axes[0].plot(fpr_rf_w, tpr_rf_w, label=f'Random Forest (AUC={auc_women_rf:.3f})', linewidth=2)
axes[0].plot(fpr_xgb_w, tpr_xgb_w, label=f'XGBoost (AUC={auc_women_xgb:.3f})', linewidth=2)
axes[0].plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
axes[0].set_xlabel('False Positive Rate')
axes[0].set_ylabel('True Positive Rate')
axes[0].set_title('ROC Curves - Women (n=300)')
axes[0].legend(loc='lower right')
axes[0].grid(True, alpha=0.3)

# Children ROC
fpr_elastic_c, tpr_elastic_c, _ = roc_curve(y_children_test, y_children_pred_elastic)
fpr_rf_c, tpr_rf_c, _ = roc_curve(y_children_test, y_children_pred_rf)
fpr_xgb_c, tpr_xgb_c, _ = roc_curve(y_children_test, y_children_pred_xgb)

axes[1].plot(fpr_elastic_c, tpr_elastic_c, label=f'Elastic Net (AUC={auc_children_elastic:.3f})', linewidth=2)
axes[1].plot(fpr_rf_c, tpr_rf_c, label=f'Random Forest (AUC={auc_children_rf:.3f})', linewidth=2)
axes[1].plot(fpr_xgb_c, tpr_xgb_c, label=f'XGBoost (AUC={auc_children_xgb:.3f})', linewidth=2)
axes[1].plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
axes[1].set_xlabel('False Positive Rate')
axes[1].set_ylabel('True Positive Rate')
axes[1].set_title('ROC Curves - Children (n=309)')
axes[1].legend(loc='lower right')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('output/figures/roc_curves.png', dpi=300, bbox_inches='tight')
print("✓ ROC curves saved: output/figures/roc_curves.png")
plt.close()

# 12.2: Feature Importance Comparison Barplots
fig, axes = plt.subplots(2, 1, figsize=(10, 10))

# Women
top10_women = importance_comparison_women.head(10)
x_pos = np.arange(len(top10_women))
width = 0.2

axes[0].barh(x_pos, top10_women['Elastic_Net_Coef'], width, label='Elastic Net')
axes[0].barh(x_pos + width, top10_women['RF_Gini'], width, label='RF Gini')
axes[0].barh(x_pos + 2*width, top10_women['RF_Permutation'], width, label='RF Permutation')
axes[0].barh(x_pos + 3*width, top10_women['XGBoost_Gain'], width, label='XGBoost')
axes[0].set_yticks(x_pos + 1.5*width)
axes[0].set_yticklabels(top10_women['Feature'])
axes[0].set_xlabel('Importance')
axes[0].set_title('Top 10 Features - Women (Cross-Method Comparison)')
axes[0].legend()
axes[0].grid(True, alpha=0.3, axis='x')

# Children
top10_children = importance_comparison_children.head(10)
x_pos = np.arange(len(top10_children))

axes[1].barh(x_pos, top10_children['Elastic_Net_Coef'], width, label='Elastic Net')
axes[1].barh(x_pos + width, top10_children['RF_Gini'], width, label='RF Gini')
axes[1].barh(x_pos + 2*width, top10_children['RF_Permutation'], width, label='RF Permutation')
axes[1].barh(x_pos + 3*width, top10_children['XGBoost_Gain'], width, label='XGBoost')
axes[1].set_yticks(x_pos + 1.5*width)
axes[1].set_yticklabels(top10_children['Feature'])
axes[1].set_xlabel('Importance')
axes[1].set_title('Top 10 Features - Children (Cross-Method Comparison)')
axes[1].legend()
axes[1].grid(True, alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig('output/figures/feature_importance_comparison.png', dpi=300, bbox_inches='tight')
print("✓ Feature importance comparison saved: output/figures/feature_importance_comparison.png")
plt.close()

# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "="*80)
print("DAY 5-7 COMPLETE - PRELIMINARY MODELS SUMMARY")
print("="*80)

print("\n✅ Key Accomplishments:")
print("  1. ✓ Stratified train-test splits (sexual violence preserved)")
print("  2. ✓ Class-weighted models (handles imbalance)")
print("  3. ✓ Permutation importance calculated (work plan requirement)")
print("  4. ✓ Cross-method feature importance validation")
print("  5. ✓ Sensitivity analysis (sexual violence contribution)")

print("\n📊 Model Performance:")
print(f"  Women:    Best AUC = {max(auc_women_elastic, auc_women_rf, auc_women_xgb):.3f}")
print(f"  Children: Best AUC = {max(auc_children_elastic, auc_children_rf, auc_children_xgb):.3f}")

print("\n🎯 Top 3 Features (by average rank):")
print("\n  Women:")
for i, row in importance_comparison_women.head(3).iterrows():
    print(f"    {i+1}. {row['Feature']} (avg rank: {row['Avg_Rank']:.1f})")

print("\n  Children:")
for i, row in importance_comparison_children.head(3).iterrows():
    print(f"    {i+1}. {row['Feature']} (avg rank: {row['Avg_Rank']:.1f})")

print("\n📁 Files Created:")
print("  Models: output/models/*.pkl (6 models + 2 scalers)")
print("  Tables: output/tables/*.csv (4 tables)")
print("  Figures: output/figures/*.png (2 figures)")

print("\n✅ NEXT STEPS:")
print("  → Week 2: SHAP analysis (TreeSHAP for Random Forest)")
print("  → Use these results to guide interview question development")
print("  → Identify high-risk cases for qualitative follow-up")

print("\n" + "="*80)
print(f"Processing completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*80)