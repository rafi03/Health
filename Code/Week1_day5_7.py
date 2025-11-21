"""
ROHINGYA REFUGEE MENTAL HEALTH PREDICTION - WEEK 1
Days 5-7: Preliminary ML Models with Feature Importance Validation
UPDATED VERSION: Preserves Unique Household Number for participant re-contact

Author: Research Team
Date: 2025-11-13
Purpose: Build preliminary models (Elastic Net, Random Forest, XGBoost) with:
         - Stratified sampling for low-prevalence features (sexual violence)
         - Permutation importance validation
         - Cross-method feature importance comparison
         - Sensitivity analyses
         - TRACKING FILES with Unique Household Number for re-interviews

Work Plan Reference: Phase 1, Week 1, Day 5-7
Critical Updates: Household tracking for Wave 2 follow-up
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
Path('output/tracking').mkdir(exist_ok=True)

print("="*80)
print("ROHINGYA REFUGEE MENTAL HEALTH PREDICTION - WEEK 1, DAY 5-7")
print("Preliminary ML Models with Household Tracking")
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

# CRITICAL: Store household identifiers for future tracking
# These will be used to create tracking files for Wave 2 follow-up
household_women = women_df['Unique Household Number'].copy()
household_children = children_df['Unique Household Number'].copy()

# Separate features and outcome (exclude identifier from FEATURES only)
X_women = women_df.drop(columns=['any_mh_condition', 'Unique Household Number'])
y_women = women_df['any_mh_condition']

X_children = children_df.drop(columns=['any_mh_condition', 'Unique Household Number'])
y_children = children_df['any_mh_condition']

print(f"\nWomen: {X_women.shape[1]} predictors, outcome prevalence: {y_women.mean():.1%}")
print(f"Children: {X_children.shape[1]} predictors, outcome prevalence: {y_children.mean():.1%}")
print(f"✓ Household identifiers preserved for tracking (n_women={len(household_women)}, n_children={len(household_children)})")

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

def stratified_split_with_sexual_violence(X, y, household_ids, test_size=0.2, random_state=42):
    """
    Create train-test split stratified on both outcome and sexual violence.
    Also splits household IDs accordingly for tracking.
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
    
    # Split (include indices to split household IDs)
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, X.index,
        test_size=test_size, 
        random_state=random_state,
        stratify=stratify_key
    )
    
    # Split household IDs using the same indices
    household_train = household_ids.iloc[idx_train]
    household_test = household_ids.iloc[idx_test]
    
    return X_train, X_test, y_train, y_test, household_train, household_test

# Women split
X_women_train, X_women_test, y_women_train, y_women_test, household_women_train, household_women_test = \
    stratified_split_with_sexual_violence(X_women, y_women, household_women, test_size=0.2, random_state=42)

print(f"\nWOMEN SPLIT:")
print(f"Train: {X_women_train.shape[0]} samples")
print(f"  - Sexual violence: {X_women_train['dv_sexual'].sum()} cases")
print(f"  - Outcome positive: {y_women_train.sum()} cases")
print(f"Test: {X_women_test.shape[0]} samples")
print(f"  - Sexual violence: {X_women_test['dv_sexual'].sum()} cases (target: ≥5)")
print(f"  - Outcome positive: {y_women_test.sum()} cases")

# Children split
X_children_train, X_children_test, y_children_train, y_children_test, household_children_train, household_children_test = \
    stratified_split_with_sexual_violence(X_children, y_children, household_children, test_size=0.2, random_state=42)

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
    l1_ratios=[0.1, 0.3, 0.5, 0.7, 0.9],
    max_iter=1000,
    class_weight='balanced',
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
    class_weight='balanced',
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

# Calculate scale_pos_weight for imbalanced data
scale_pos_weight_women = (y_women_train == 0).sum() / (y_women_train == 1).sum()

xgb_women = XGBClassifier(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.05,
    scale_pos_weight=scale_pos_weight_women,
    random_state=42,
    n_jobs=-1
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
    l1_ratios=[0.1, 0.3, 0.5, 0.7, 0.9],
    max_iter=1000,
    class_weight='balanced',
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
    class_weight='balanced',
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
    n_estimators=300,
    max_depth=5,
    learning_rate=0.05,
    scale_pos_weight=scale_pos_weight_children,
    random_state=42,
    n_jobs=-1
)
xgb_children.fit(X_children_train, y_children_train)

y_children_pred_xgb = xgb_children.predict_proba(X_children_test)[:, 1]
auc_children_xgb = roc_auc_score(y_children_test, y_children_pred_xgb)

print(f"✓ XGBoost trained")
print(f"  Scale pos weight: {scale_pos_weight_children:.2f}")
print(f"  Test AUC: {auc_children_xgb:.3f}")

# ============================================================================
# PART 7: PERMUTATION IMPORTANCE (Work Plan Requirement)
# ============================================================================

print("\n" + "="*80)
print("PERMUTATION IMPORTANCE ANALYSIS (Work Plan Requirement)")
print("="*80)

# 7.1: Women
print("\n[STEP 7.1] Calculating permutation importance for Random Forest (women)...")

perm_importance_women = permutation_importance(
    rf_women, X_women_test, y_women_test,
    n_repeats=30,
    random_state=42,
    n_jobs=-1
)

perm_importance_women_df = pd.DataFrame({
    'Feature': X_women.columns,
    'Importance': perm_importance_women.importances_mean,
    'Std': perm_importance_women.importances_std
}).sort_values('Importance', ascending=False)

print("\n✓ Top 10 features (Permutation Importance - Women):")
print(perm_importance_women_df.head(10).to_string(index=False))

# 7.2: Children
print("\n[STEP 7.2] Calculating permutation importance for Random Forest (children)...")

perm_importance_children = permutation_importance(
    rf_children, X_children_test, y_children_test,
    n_repeats=30,
    random_state=42,
    n_jobs=-1
)

perm_importance_children_df = pd.DataFrame({
    'Feature': X_children.columns,
    'Importance': perm_importance_children.importances_mean,
    'Std': perm_importance_children.importances_std
}).sort_values('Importance', ascending=False)

print("\n✓ Top 10 features (Permutation Importance - Children):")
print(perm_importance_children_df.head(10).to_string(index=False))

# Save
perm_importance_women_df.to_csv('output/tables/permutation_importance_rf_women.csv', index=False)
perm_importance_children_df.to_csv('output/tables/permutation_importance_rf_children.csv', index=False)
print("\n✓ Permutation importance results saved")

# ============================================================================
# PART 8: CROSS-METHOD FEATURE IMPORTANCE COMPARISON
# ============================================================================

print("\n[STEP 8] Creating cross-method feature importance comparison...")

# Women comparison
elastic_net_coef_women = pd.Series(
    np.abs(elastic_women.coef_[0]),
    index=X_women.columns
)

rf_gini_women = pd.Series(
    rf_women.feature_importances_,
    index=X_women.columns
)

rf_perm_women = pd.Series(
    perm_importance_women.importances_mean,
    index=X_women.columns
)

xgb_gain_women = pd.Series(
    xgb_women.feature_importances_,
    index=X_women.columns
)

# Combine into single dataframe
importance_comparison_women = pd.DataFrame({
    'Feature': X_women.columns,
    'Elastic_Net_Coef': elastic_net_coef_women.values,
    'RF_Gini': rf_gini_women.values,
    'RF_Permutation': rf_perm_women.values,
    'XGBoost_Gain': xgb_gain_women.values
})

# Calculate average rank
importance_comparison_women['Elastic_Rank'] = importance_comparison_women['Elastic_Net_Coef'].rank(ascending=False)
importance_comparison_women['RF_Gini_Rank'] = importance_comparison_women['RF_Gini'].rank(ascending=False)
importance_comparison_women['RF_Perm_Rank'] = importance_comparison_women['RF_Permutation'].rank(ascending=False)
importance_comparison_women['XGB_Rank'] = importance_comparison_women['XGBoost_Gain'].rank(ascending=False)
importance_comparison_women['Avg_Rank'] = importance_comparison_women[[
    'Elastic_Rank', 'RF_Gini_Rank', 'RF_Perm_Rank', 'XGB_Rank'
]].mean(axis=1)

importance_comparison_women = importance_comparison_women.sort_values('Avg_Rank')

# Children comparison
elastic_net_coef_children = pd.Series(
    np.abs(elastic_children.coef_[0]),
    index=X_children.columns
)

rf_gini_children = pd.Series(
    rf_children.feature_importances_,
    index=X_children.columns
)

rf_perm_children = pd.Series(
    perm_importance_children.importances_mean,
    index=X_children.columns
)

xgb_gain_children = pd.Series(
    xgb_children.feature_importances_,
    index=X_children.columns
)

importance_comparison_children = pd.DataFrame({
    'Feature': X_children.columns,
    'Elastic_Net_Coef': elastic_net_coef_children.values,
    'RF_Gini': rf_gini_children.values,
    'RF_Permutation': rf_perm_children.values,
    'XGBoost_Gain': xgb_gain_children.values
})

importance_comparison_children['Elastic_Rank'] = importance_comparison_children['Elastic_Net_Coef'].rank(ascending=False)
importance_comparison_children['RF_Gini_Rank'] = importance_comparison_children['RF_Gini'].rank(ascending=False)
importance_comparison_children['RF_Perm_Rank'] = importance_comparison_children['RF_Permutation'].rank(ascending=False)
importance_comparison_children['XGB_Rank'] = importance_comparison_children['XGBoost_Gain'].rank(ascending=False)
importance_comparison_children['Avg_Rank'] = importance_comparison_children[[
    'Elastic_Rank', 'RF_Gini_Rank', 'RF_Perm_Rank', 'XGB_Rank'
]].mean(axis=1)

importance_comparison_children = importance_comparison_children.sort_values('Avg_Rank')

# Display and save
print("\n✓ FEATURE IMPORTANCE COMPARISON - WOMEN (Top 10):")
print(importance_comparison_women[['Feature', 'Elastic_Net_Coef', 'RF_Permutation', 'Avg_Rank']].head(10).to_string(index=False))

print("\n✓ FEATURE IMPORTANCE COMPARISON - CHILDREN (Top 10):")
print(importance_comparison_children[['Feature', 'Elastic_Net_Coef', 'RF_Permutation', 'Avg_Rank']].head(10).to_string(index=False))

importance_comparison_women.to_csv('output/tables/feature_importance_comparison_women.csv', index=False)
importance_comparison_children.to_csv('output/tables/feature_importance_comparison_children.csv', index=False)
print("\n✓ Feature importance comparison tables saved")

# Calculate top-5 consistency
def calculate_top_k_consistency(importance_df, k=5):
    """Calculate percentage of features appearing in top-k across all methods"""
    top_k_sets = []
    for col in ['Elastic_Net_Coef', 'RF_Gini', 'RF_Permutation', 'XGBoost_Gain']:
        top_k = set(importance_df.nlargest(k, col)['Feature'])
        top_k_sets.append(top_k)
    
    # Intersection of all top-k sets
    common = set.intersection(*top_k_sets)
    consistency_pct = (len(common) / k) * 100
    return consistency_pct

consistency_women = calculate_top_k_consistency(importance_comparison_women, k=5)
consistency_children = calculate_top_k_consistency(importance_comparison_children, k=5)

print(f"\n📊 Top-5 consistency (Women): {consistency_women:.0f}%")
print(f"📊 Top-5 consistency (Children): {consistency_children:.0f}%")

if consistency_women < 50 or consistency_children < 50:
    print("⚠️  Lower consistency suggests feature importance may be method-dependent")

# ============================================================================
# PART 9: SENSITIVITY ANALYSIS - Sexual Violence Contribution
# ============================================================================

print("\n" + "="*80)
print("SENSITIVITY ANALYSIS: Sexual Violence Contribution")
print("="*80)

print("\n[STEP 9] Testing model stability with/without sexual violence...")

# Women - remove sexual violence
X_women_train_no_sexual = X_women_train.drop(columns=['dv_sexual'])
X_women_test_no_sexual = X_women_test.drop(columns=['dv_sexual'])

rf_women_no_sexual = RandomForestClassifier(
    n_estimators=500,
    max_depth=10,
    min_samples_split=20,
    min_samples_leaf=10,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)
rf_women_no_sexual.fit(X_women_train_no_sexual, y_women_train)
y_pred_no_sexual_women = rf_women_no_sexual.predict_proba(X_women_test_no_sexual)[:, 1]
auc_no_sexual_women = roc_auc_score(y_women_test, y_pred_no_sexual_women)

# Children - remove sexual violence
X_children_train_no_sexual = X_children_train.drop(columns=['dv_sexual'])
X_children_test_no_sexual = X_children_test.drop(columns=['dv_sexual'])

rf_children_no_sexual = RandomForestClassifier(
    n_estimators=500,
    max_depth=10,
    min_samples_split=20,
    min_samples_leaf=10,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)
rf_children_no_sexual.fit(X_children_train_no_sexual, y_children_train)
y_pred_no_sexual_children = rf_children_no_sexual.predict_proba(X_children_test_no_sexual)[:, 1]
auc_no_sexual_children = roc_auc_score(y_children_test, y_pred_no_sexual_children)

# Display results
print(f"\nWOMEN:")
print(f"  AUC with sexual violence:    {auc_women_rf:.3f}")
print(f"  AUC without sexual violence: {auc_no_sexual_women:.3f}")
print(f"  ΔAUC: {auc_women_rf - auc_no_sexual_women:.3f}")
if auc_women_rf - auc_no_sexual_women > 0.01:
    print(f"  → Sexual violence contributes meaningfully (ΔAUC > 0.01)")
else:
    print(f"  ⚠️  Sexual violence contribution minimal (ΔAUC ≤ 0.01)")

print(f"\nCHILDREN:")
print(f"  AUC with sexual violence:    {auc_children_rf:.3f}")
print(f"  AUC without sexual violence: {auc_no_sexual_children:.3f}")
print(f"  ΔAUC: {auc_children_rf - auc_no_sexual_children:.3f}")
if auc_children_rf - auc_no_sexual_children > 0.01:
    print(f"  → Sexual violence contributes meaningfully (ΔAUC > 0.01)")
else:
    print(f"  ⚠️  Sexual violence contribution minimal (ΔAUC ≤ 0.01)")
    print(f"     Likely due to low prevalence (n={X_children['dv_sexual'].sum()})")
    print(f"     → Consider pooling Wave 1 + Wave 2 for sexual violence analysis")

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
# PART 10: CREATE TRACKING FILES WITH HOUSEHOLD NUMBERS
# ============================================================================

print("\n[STEP 10] Creating participant tracking files with predictions...")

# Women - Full dataset predictions (for Wave 2 follow-up)
X_women_full = women_df.drop(columns=['any_mh_condition', 'Unique Household Number'])
X_women_full_scaled = scaler_women.transform(X_women_full)

women_pred_rf_full = rf_women.predict_proba(X_women_full)[:, 1]
women_pred_elastic_full = elastic_women.predict_proba(X_women_full_scaled)[:, 1]

women_tracking = pd.DataFrame({
    'Unique_Household_Number': women_df['Unique Household Number'],
    'Actual_MH_Condition': women_df['any_mh_condition'],
    'RF_Predicted_Risk': women_pred_rf_full,
    'Elastic_Net_Predicted_Risk': women_pred_elastic_full,
    'RF_Prediction_Binary': (women_pred_rf_full >= 0.5).astype(int),
    'High_Risk_Flag': (women_pred_rf_full >= 0.75).astype(int)
})

# Add all features for reference
women_tracking = pd.concat([women_tracking, X_women_full.reset_index(drop=True)], axis=1)

women_tracking.to_csv('output/tracking/women_wave1_predictions_tracking.csv', index=False)
print(f"✓ Women tracking file created: {len(women_tracking)} participants")

# Children - Full dataset predictions
X_children_full = children_df.drop(columns=['any_mh_condition', 'Unique Household Number'])
X_children_full_scaled = scaler_children.transform(X_children_full)

children_pred_rf_full = rf_children.predict_proba(X_children_full)[:, 1]
children_pred_elastic_full = elastic_children.predict_proba(X_children_full_scaled)[:, 1]

children_tracking = pd.DataFrame({
    'Unique_Household_Number': children_df['Unique Household Number'],
    'Actual_MH_Condition': children_df['any_mh_condition'],
    'RF_Predicted_Risk': children_pred_rf_full,
    'Elastic_Net_Predicted_Risk': children_pred_elastic_full,
    'RF_Prediction_Binary': (children_pred_rf_full >= 0.5).astype(int),
    'High_Risk_Flag': (children_pred_rf_full >= 0.75).astype(int)
})

# Add all features for reference
children_tracking = pd.concat([children_tracking, X_children_full.reset_index(drop=True)], axis=1)

children_tracking.to_csv('output/tracking/children_wave1_predictions_tracking.csv', index=False)
print(f"✓ Children tracking file created: {len(children_tracking)} participants")

# ============================================================================
# PART 11: SAVE MODELS
# ============================================================================

print("\n[STEP 11] Saving trained models...")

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
# PART 12: CREATE SUMMARY PERFORMANCE TABLE
# ============================================================================

print("\n[STEP 12] Creating model performance summary...")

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
# PART 13: CREATE VISUALIZATIONS
# ============================================================================

print("\n[STEP 13] Creating visualizations...")

# 13.1: ROC Curves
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

# 13.2: Feature Importance Comparison Barplots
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
print("  6. ✓ Participant tracking files created with Unique Household Numbers")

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
print("  Tables: output/tables/*.csv (6 tables)")
print("    - model_performance_summary.csv")
print("    - Sample of model_performance_summary.csv:")
dummy = pd.read_csv('output/tables/model_performance_summary.csv')  # to avoid unused variable warning
print(dummy.head(20).to_string(index=False))

print("    - feature_importance_comparison_women.csv")
print("    - Sample of feature_importance_comparison_women.csv:")
dummy = pd.read_csv('output/tables/feature_importance_comparison_women.csv')  # to avoid unused variable warning
print(dummy.head(20).to_string(index=False))

print("    - feature_importance_comparison_children.csv")
print("    - Sample of feature_importance_comparison_children.csv:")
dummy = pd.read_csv('output/tables/feature_importance_comparison_children.csv')  # to avoid unused variable warning
print(dummy.head(20).to_string(index=False))

print("    - permutation_importance_rf_women.csv")
print("    - Sample of permutation_importance_rf_women.csv")
dummy = pd.read_csv('output/tables/permutation_importance_rf_women.csv')  # to avoid unused variable warning
print(dummy.head(20).to_string(index=False))

print("    - permutation_importance_rf_children.csv")
print("    - Sample of permutation_importance_rf_children.csv:")
dummy = pd.read_csv('output/tables/permutation_importance_rf_children.csv')  # to avoid unused variable warning
print(dummy.head(20).to_string(index=False))

print("    - sensitivity_sexual_violence.csv")
print("    - Sample of sensitivity_sexual_violence.csv:")
dummy = pd.read_csv('output/tables/sensitivity_sexual_violence.csv')  # to avoid unused variable warning
print(dummy.head(20).to_string(index=False))

print("  Figures: output/figures/*.png (2 figures)")
print("  🔑 TRACKING FILES: output/tracking/*.csv (CRITICAL for Wave 2)")
print("    - women_wave1_predictions_tracking.csv")
print("    - Sample of women_wave1_predictions_tracking.csv:")
dummy = pd.read_csv('output/tracking/women_wave1_predictions_tracking.csv')  # to avoid unused variable warning
print(dummy.head(20).to_string(index=False))

print("    - children_wave1_predictions_tracking.csv")
print("    - Sample of children_wave1_predictions_tracking.csv:")
dummy = pd.read_csv('output/tracking/children_wave1_predictions_tracking.csv')  # to avoid unused variable warning
print(dummy.head(20).to_string(index=False))

print("    → These files contain Unique Household Numbers for participant re-contact")

print("\n✅ NEXT STEPS:")
print("  → Week 2: SHAP analysis (TreeSHAP for Random Forest)")
print("  → Use tracking files to identify participants for Wave 2 follow-up")
print("  → Use tracking files to select interview participants (false negatives, high-risk)")
print("  → Household numbers preserved for all re-contact efforts")

print("\n" + "="*80)
print(f"Processing completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*80)