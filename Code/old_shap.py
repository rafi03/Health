"""
ROHINGYA REFUGEE MENTAL HEALTH PREDICTION - WEEK 2
Days 8-10: SHAP Analysis with Household Tracking
UPDATED VERSION: Preserves Unique Household Number for interview selection

Author: Research Team
Date: 2025-11-13
Purpose: Complete TreeSHAP + Elastic Net coefficient analysis with:
         - Elastic Net: Coefficient plots with bootstrap CIs
         - Random Forest: TreeSHAP analysis
         - Subgroup SHAP analyses
         - Cross-method importance validation
         - High-risk case identification WITH HOUSEHOLD NUMBERS
         - Correlated feature interpretation guidance

Work Plan Reference: Phase 1, Week 2, Day 8-10
Critical Updates: Household tracking for qualitative interview selection
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from datetime import datetime
from pathlib import Path
import pickle
import shap

# ML libraries
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.utils import resample
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings('ignore')

# Set display and plotting options
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['figure.figsize'] = (10, 6)

# Create output directories
Path('output').mkdir(exist_ok=True)
Path('output/shap').mkdir(exist_ok=True)
Path('output/shap/figures').mkdir(exist_ok=True)
Path('output/shap/tables').mkdir(exist_ok=True)
Path('output/shap/high_risk_cases').mkdir(exist_ok=True)
Path('output/shap/subgroups').mkdir(exist_ok=True)
Path('output/elastic_net').mkdir(exist_ok=True)

print("="*80)
print("ROHINGYA REFUGEE MENTAL HEALTH PREDICTION - WEEK 2, DAY 8-10")
print("SHAP Analysis + Household Tracking for Interviews")
print("="*80)
print(f"Processing started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

# ============================================================================
# PART 1: LOAD DATA AND MODELS
# ============================================================================

print("\n[STEP 1] Loading datasets and trained models...")

# Load ML-ready datasets
women_df = pd.read_csv('output/women_wave1_ml_ready_cleaned.csv')
children_df = pd.read_csv('output/children_wave1_ml_ready_cleaned.csv')

n_women = len(women_df)
n_children = len(children_df)

print(f"✓ Women dataset: {women_df.shape}")
print(f"✓ Children dataset: {children_df.shape}")
print(f"  Women columns: {list(women_df.columns)}")

# Check if Unique Household Number exists
has_household_col = 'Unique Household Number' in women_df.columns

if has_household_col:
    print(f"✓ Unique Household Number column found")
    # CRITICAL: Store household identifiers for interview tracking
    household_women = women_df['Unique Household Number'].copy()
    household_children = children_df['Unique Household Number'].copy()
    
    # Separate features and outcome (exclude identifier from features)
    X_women = women_df.drop(columns=['any_mh_condition', 'Unique Household Number'])
    y_women = women_df['any_mh_condition']
    
    X_children = children_df.drop(columns=['any_mh_condition', 'Unique Household Number'])
    y_children = children_df['any_mh_condition']
    
    print(f"✓ Household identifiers preserved (n_women={len(household_women)}, n_children={len(household_children)})")
else:
    print(f"⚠️  Warning: 'Unique Household Number' column not found in CSV files")
    print(f"   This may be because:")
    print(f"   1. The column is named differently (check spelling/capitalization)")
    print(f"   2. Day 5-7 code already removed it during ML-ready file creation")
    print(f"   → Interview tracking files will use row indices instead of household numbers")
    
    # Create synthetic household IDs based on row index
    household_women = pd.Series([f"WOMAN_{i:03d}" for i in range(len(women_df))], name='Household_ID')
    household_children = pd.Series([f"CHILD_{i:03d}" for i in range(len(children_df))], name='Household_ID')
    
    # Separate features and outcome
    X_women = women_df.drop(columns=['any_mh_condition'])
    y_women = women_df['any_mh_condition']
    
    X_children = children_df.drop(columns=['any_mh_condition'])
    y_children = children_df['any_mh_condition']
    
    print(f"✓ Created synthetic identifiers (n_women={len(household_women)}, n_children={len(household_children)})")

# Load trained models (Random Forest for SHAP, Elastic Net for coefficients)
print("\nLoading trained models...")
rf_women = pickle.load(open('output/models/women_random_forest.pkl', 'rb'))
rf_children = pickle.load(open('output/models/children_random_forest.pkl', 'rb'))

en_women = pickle.load(open('output/models/women_elastic_net.pkl', 'rb'))
en_children = pickle.load(open('output/models/children_elastic_net.pkl', 'rb'))

# Load scalers (used during training)
scaler_women = pickle.load(open('output/models/women_scaler.pkl', 'rb'))
scaler_children = pickle.load(open('output/models/children_scaler.pkl', 'rb'))

print("✓ Models loaded successfully")

# Verify model performance
print("\n🔍 DEBUG - Checking feature compatibility:")
print(f"  X_women shape: {X_women.shape} (features: {X_women.shape[1]})")
print(f"  X_women columns: {list(X_women.columns)}")

# Check if model has n_features_in_ attribute
if hasattr(rf_women, 'n_features_in_'):
    print(f"  Random Forest expects: {rf_women.n_features_in_} features")
    if X_women.shape[1] != rf_women.n_features_in_:
        print(f"  ❌ FEATURE MISMATCH: X_women has {X_women.shape[1]} but model expects {rf_women.n_features_in_}")
else:
    print(f"  Model n_features_in_ not available (older sklearn version)")

try:
    y_women_pred_rf = rf_women.predict_proba(X_women)[:, 1]
    print(f"  ✓ Random Forest prediction successful")
except Exception as e:
    print(f"  ❌ Random Forest prediction failed: {e}")
    raise

y_children_pred_rf = rf_children.predict_proba(X_children)[:, 1]

X_women_scaled = scaler_women.transform(X_women)
X_children_scaled = scaler_children.transform(X_children)

y_women_pred_en = en_women.predict_proba(X_women_scaled)[:, 1]
y_children_pred_en = en_children.predict_proba(X_children_scaled)[:, 1]

auc_women_rf = roc_auc_score(y_women, y_women_pred_rf)
auc_children_rf = roc_auc_score(y_children, y_children_pred_rf)
auc_women_en = roc_auc_score(y_women, y_women_pred_en)
auc_children_en = roc_auc_score(y_children, y_children_pred_en)

print(f"\nModel Performance (Full Dataset):")
print(f"  Women:    Random Forest AUC = {auc_women_rf:.3f}, Elastic Net AUC = {auc_women_en:.3f}")
print(f"  Children: Random Forest AUC = {auc_children_rf:.3f}, Elastic Net AUC = {auc_children_en:.3f}")

# ============================================================================
# PART 2: ELASTIC NET COEFFICIENT ANALYSIS (NO SHAP)
# ============================================================================

print("\n" + "="*80)
print("ELASTIC NET COEFFICIENT ANALYSIS (Interpretable without SHAP)")
print("="*80)

def analyze_elastic_net_coefficients(model, feature_names, population, save_prefix):
    """
    Extract and visualize Elastic Net (logistic) coefficients with bootstrap CIs.
    
    Assumes `model` is a fitted LogisticRegressionCV with penalty='elasticnet'
    and solver='saga'.
    """
    print(f"\n[STEP 2.{1 if population == 'Women' else 2}] Analyzing {population} Elastic Net coefficients...")
    
    # Base (original) coefficients from the fitted CV model
    coefs = model.coef_[0]
    
    # Select data for this population
    if population == 'Women':
        X_full = scaler_women.transform(X_women)
        y_full = y_women.values
    else:
        X_full = scaler_children.transform(X_children)
        y_full = y_children.values
    
    # Get best hyperparameters from the CV model
    best_C = float(np.ravel(model.C_)[0])
    best_l1_ratio = float(np.ravel(model.l1_ratio_)[0])
    class_weight = getattr(model, "class_weight", None)
    
    print(f"  Using best hyperparameters from CV: C={best_C}, l1_ratio={best_l1_ratio}")
    print("  Computing bootstrap confidence intervals (1000 iterations)...")
    
    n_bootstrap = 1000
    coefs_bootstrap = []
    np.random.seed(42)
    n_samples = X_full.shape[0]
    
    for i in range(n_bootstrap):
        # Resample indices with replacement
        indices = resample(np.arange(n_samples), replace=True, random_state=i)
        X_boot = X_full[indices]
        y_boot = y_full[indices]
        
        # Refit fixed elastic-net logistic regression
        model_boot = LogisticRegression(
            penalty='elasticnet',
            solver='saga',
            C=best_C,
            l1_ratio=best_l1_ratio,
            max_iter=1000,
            class_weight=class_weight,
            random_state=42,
        )
        model_boot.fit(X_boot, y_boot)
        coefs_bootstrap.append(model_boot.coef_[0])
    
    coefs_bootstrap = np.array(coefs_bootstrap)
    
    # Build coefficient table with bootstrap CIs
    coef_df = pd.DataFrame({
        'Feature': feature_names,
        'Coefficient': coefs,
        'Lower_CI': np.percentile(coefs_bootstrap, 2.5, axis=0),
        'Upper_CI': np.percentile(coefs_bootstrap, 97.5, axis=0),
    })
    coef_df['Abs_Coefficient'] = coef_df['Coefficient'].abs()
    coef_df = coef_df.sort_values('Abs_Coefficient', ascending=False).reset_index(drop=True)
    
    print("\n✓ Top 10 Features by Absolute Coefficient:")
    print(coef_df[['Feature', 'Coefficient', 'Lower_CI', 'Upper_CI']].head(10).to_string(index=False))
    
    # Save table
    coef_df.to_csv(f'output/elastic_net/{save_prefix}_coefficients_table.csv', index=False)
    
    # Forest plot (top 15)
    fig, ax = plt.subplots(figsize=(10, 8))
    top15 = coef_df.head(15)
    y_pos = range(len(top15))
    
    ax.errorbar(
        top15['Coefficient'],
        y_pos,
        xerr=[
            top15['Coefficient'] - top15['Lower_CI'],
            top15['Upper_CI'] - top15['Coefficient']
        ],
        fmt='o',
        markersize=8,
        capsize=5,
        capthick=2,
        elinewidth=2
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top15['Feature'])
    ax.axvline(x=0, color='red', linestyle='--', linewidth=1.5, alpha=0.7)
    ax.set_xlabel('Coefficient (95% Bootstrap CI)', fontsize=12)
    ax.set_title(f'{population} - Elastic Net Feature Coefficients\n(Top 15 by Absolute Value)', 
                 fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    plt.savefig(f'output/elastic_net/{save_prefix}_coefficients_forest_plot.png', dpi=300, bbox_inches='tight')
    print(f"✓ Forest plot saved: output/elastic_net/{save_prefix}_coefficients_forest_plot.png")
    plt.close()
    
    return coef_df

# Women
coef_women = analyze_elastic_net_coefficients(en_women, X_women.columns.tolist(), 'Women', 'women')

# Children
coef_children = analyze_elastic_net_coefficients(en_children, X_children.columns.tolist(), 'Children', 'children')


# ============================================================================
# PART 3: CALCULATE SHAP VALUES (TreeSHAP for Random Forest)
# ============================================================================

print("\n" + "="*80)
print("CALCULATING SHAP VALUES (TreeSHAP for Random Forest)")
print("="*80)

# 3.1: Women
print("\n[STEP 3.1] Computing SHAP values for Women...")
print("Note: Using TreeExplainer for tree-based models (exact, no sampling needed)")

explainer_women = shap.TreeExplainer(rf_women)
shap_values_women_raw = explainer_women.shap_values(X_women)

print(f"  Raw SHAP output type: {type(shap_values_women_raw)}")
if hasattr(shap_values_women_raw, 'shape'):
    print(f"  Raw SHAP shape: {shap_values_women_raw.shape}")

# Handle binary classification output
if isinstance(shap_values_women_raw, list):
    print(f"  SHAP returned list with {len(shap_values_women_raw)} elements")
    if len(shap_values_women_raw) == 2:
        shap_values_women = shap_values_women_raw[1]  # Class 1 (positive class)
        print(f"  Extracted class 1 SHAP values from list")
    else:
        shap_values_women = shap_values_women_raw[0]
elif hasattr(shap_values_women_raw, 'shape') and len(shap_values_women_raw.shape) == 3:
    # 3D array: (n_samples, n_features, n_classes) - newer SHAP versions
    print(f"  SHAP returned 3D array (newer SHAP version)")
    print(f"  Extracting class 1 (positive class) from dimension 2")
    shap_values_women = shap_values_women_raw[:, :, 1]  # Extract class 1
    print(f"  After extraction: {shap_values_women.shape}")
else:
    shap_values_women = shap_values_women_raw

print(f"✓ Women SHAP values final shape: {shap_values_women.shape}")
print(f"  Expected: ({X_women.shape[0]}, {X_women.shape[1]})")

if shap_values_women.shape != (X_women.shape[0], X_women.shape[1]):
    raise ValueError(f"SHAP shape mismatch: got {shap_values_women.shape}, expected ({X_women.shape[0]}, {X_women.shape[1]})")

if isinstance(explainer_women.expected_value, (list, np.ndarray)):
    base_value_women = explainer_women.expected_value[1] if len(explainer_women.expected_value) > 1 else explainer_women.expected_value[0]
else:
    base_value_women = explainer_women.expected_value
    
print(f"  Expected base value: {base_value_women:.3f}")

# 3.2: Children
print("\n[STEP 3.2] Computing SHAP values for Children...")

explainer_children = shap.TreeExplainer(rf_children)
shap_values_children_raw = explainer_children.shap_values(X_children)

print(f"  Raw SHAP output type: {type(shap_values_children_raw)}")
if hasattr(shap_values_children_raw, 'shape'):
    print(f"  Raw SHAP shape: {shap_values_children_raw.shape}")

# Handle binary classification output
if isinstance(shap_values_children_raw, list):
    print(f"  SHAP returned list with {len(shap_values_children_raw)} elements")
    if len(shap_values_children_raw) == 2:
        shap_values_children = shap_values_children_raw[1]
        print(f"  Extracted class 1 SHAP values from list")
    else:
        shap_values_children = shap_values_children_raw[0]
elif hasattr(shap_values_children_raw, 'shape') and len(shap_values_children_raw.shape) == 3:
    # 3D array: (n_samples, n_features, n_classes) - newer SHAP versions
    print(f"  SHAP returned 3D array (newer SHAP version)")
    print(f"  Extracting class 1 (positive class) from dimension 2")
    shap_values_children = shap_values_children_raw[:, :, 1]  # Extract class 1
    print(f"  After extraction: {shap_values_children.shape}")
else:
    shap_values_children = shap_values_children_raw

print(f"✓ Children SHAP values final shape: {shap_values_children.shape}")
print(f"  Expected: ({X_children.shape[0]}, {X_children.shape[1]})")

if shap_values_children.shape != (X_children.shape[0], X_children.shape[1]):
    raise ValueError(f"SHAP shape mismatch: got {shap_values_children.shape}, expected ({X_children.shape[0]}, {X_children.shape[1]})")

if isinstance(explainer_children.expected_value, (list, np.ndarray)):
    base_value_children = explainer_children.expected_value[1] if len(explainer_children.expected_value) > 1 else explainer_children.expected_value[0]
else:
    base_value_children = explainer_children.expected_value
    
print(f"  Expected base value: {base_value_children:.3f}")

# Save raw SHAP values
np.save('output/shap/shap_values_women.npy', shap_values_women)
np.save('output/shap/shap_values_children.npy', shap_values_children)
print("\n✓ Raw SHAP values saved to .npy files")

# ============================================================================
# PART 4: SHAP SUMMARY PLOTS
# ============================================================================

print("\n[STEP 4] Creating SHAP summary plots...")

# Women
plt.figure(figsize=(10, 8))
shap.summary_plot(shap_values_women, X_women, show=False, max_display=15)
plt.title('SHAP Feature Importance - Women\n(Random Forest, n=300)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('output/shap/figures/shap_summary_women.png', dpi=300, bbox_inches='tight')
print("✓ Women SHAP summary plot saved")
plt.close()

# Children
plt.figure(figsize=(10, 8))
shap.summary_plot(shap_values_children, X_children, show=False, max_display=15)
plt.title('SHAP Feature Importance - Children\n(Random Forest, n=309)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('output/shap/figures/shap_summary_children.png', dpi=300, bbox_inches='tight')
print("✓ Children SHAP summary plot saved")
plt.close()

# ============================================================================
# PART 5: MEAN ABSOLUTE SHAP VALUES
# ============================================================================

print("\n[STEP 5] Calculating mean absolute SHAP values...")

# Women - ensure 1D array with comprehensive debugging
print("\n🔍 DEBUG - Women SHAP Processing:")
print(f"  X_women shape: {X_women.shape}")
print(f"  X_women columns: {len(X_women.columns)}")
print(f"  SHAP values shape: {shap_values_women.shape}")
print(f"  Columns in X_women: {list(X_women.columns)}")

mean_abs_shap_women = np.abs(shap_values_women).mean(axis=0)
print(f"  Mean abs SHAP shape before ravel: {mean_abs_shap_women.shape}")
print(f"  Mean abs SHAP ndim: {mean_abs_shap_women.ndim}")

if mean_abs_shap_women.ndim > 1:
    print(f"  ⚠️  Flattening from {mean_abs_shap_women.shape} to 1D")
    mean_abs_shap_women = mean_abs_shap_women.ravel()

print(f"  Mean abs SHAP final shape: {mean_abs_shap_women.shape}")
print(f"  Mean abs SHAP final length: {len(mean_abs_shap_women)}")

if len(X_women.columns) != len(mean_abs_shap_women):
    print(f"\n❌ LENGTH MISMATCH DETECTED!")
    print(f"   Features: {len(X_women.columns)}")
    print(f"   SHAP values: {len(mean_abs_shap_women)}")
    print(f"   Difference: {abs(len(X_women.columns) - len(mean_abs_shap_women))}")
    raise ValueError(f"Feature count mismatch: {len(X_women.columns)} features but {len(mean_abs_shap_women)} SHAP values")

shap_importance_women = pd.DataFrame({
    'Feature': X_women.columns,
    'Mean_Abs_SHAP': mean_abs_shap_women
}).sort_values('Mean_Abs_SHAP', ascending=False)

print("\n✓ Top 10 Features - Women (Mean Absolute SHAP):")
print(shap_importance_women.head(10).to_string(index=False))

# Children - ensure 1D array
mean_abs_shap_children = np.abs(shap_values_children).mean(axis=0)
if mean_abs_shap_children.ndim > 1:
    mean_abs_shap_children = mean_abs_shap_children.ravel()

shap_importance_children = pd.DataFrame({
    'Feature': X_children.columns,
    'Mean_Abs_SHAP': mean_abs_shap_children
}).sort_values('Mean_Abs_SHAP', ascending=False)

print("\n✓ Top 10 Features - Children (Mean Absolute SHAP):")
print(shap_importance_children.head(10).to_string(index=False))

# Save
shap_importance_women.to_csv('output/shap/tables/shap_importance_women.csv', index=False)
shap_importance_children.to_csv('output/shap/tables/shap_importance_children.csv', index=False)
print("\n✓ SHAP importance tables saved")

# ============================================================================
# PART 6: SHAP DEPENDENCE PLOTS
# ============================================================================

print("\n[STEP 6] Creating SHAP dependence plots for top features...")

# Women - top 4 features
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()

top_features_women = shap_importance_women.head(4)['Feature'].tolist()

for i, feature in enumerate(top_features_women):
    feature_idx = X_women.columns.tolist().index(feature)
    shap.dependence_plot(feature_idx, shap_values_women, X_women, ax=axes[i], show=False)
    axes[i].set_title(f'SHAP Dependence: {feature}', fontsize=11, fontweight='bold')

plt.suptitle('Women - SHAP Dependence Plots (Top 4 Features)', fontsize=14, fontweight='bold', y=0.995)
plt.tight_layout(rect=[0, 0, 1, 0.99])
plt.savefig('output/shap/figures/shap_dependence_women.png', dpi=300, bbox_inches='tight')
print("✓ Women dependence plots saved: output/shap/figures/shap_dependence_women.png")
plt.close()

# Children - top 4 features
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()

top_features_children = shap_importance_children.head(4)['Feature'].tolist()

for i, feature in enumerate(top_features_children):
    feature_idx = X_children.columns.tolist().index(feature)
    shap.dependence_plot(feature_idx, shap_values_children, X_children, ax=axes[i], show=False)
    axes[i].set_title(f'SHAP Dependence: {feature}', fontsize=11, fontweight='bold')

plt.suptitle('Children - SHAP Dependence Plots (Top 4 Features)', fontsize=14, fontweight='bold', y=0.995)
plt.tight_layout(rect=[0, 0, 1, 0.99])
plt.savefig('output/shap/figures/shap_dependence_children.png', dpi=300, bbox_inches='tight')
print("✓ Children dependence plots saved: output/shap/figures/shap_dependence_children.png")
plt.close()

# ============================================================================
# PART 7: SUBGROUP SHAP ANALYSES
# ============================================================================

print("\n" + "="*80)
print("SUBGROUP SHAP ANALYSES")
print("="*80)

print("\n[STEP 7] Analyzing subgroups as per revised plan...")

def analyze_subgroup_shap(X, shap_values, feature_names, condition_mask, subgroup_name, population, save_subgroup=True):
    """Analyze SHAP values for a specific subgroup"""
    if condition_mask.sum() == 0:
        print(f"  ⚠️  No cases in subgroup: {subgroup_name}")
        return None
    
    X_sub = X[condition_mask]
    shap_sub = shap_values[condition_mask]
    
    # Mean absolute SHAP - ensure 1D
    mean_abs_shap = np.abs(shap_sub).mean(axis=0)
    if mean_abs_shap.ndim > 1:
        mean_abs_shap = mean_abs_shap.ravel()
    
    shap_importance_sub = pd.DataFrame({
        'Feature': feature_names,
        'Mean_Abs_SHAP': mean_abs_shap
    }).sort_values('Mean_Abs_SHAP', ascending=False)
    
    print(f"\n[Subgroup] {population} - {subgroup_name} (n={condition_mask.sum()})")
    print(f"  Top 5 features for {subgroup_name}:")
    print(shap_importance_sub.head(5).to_string(index=False))
    
    if save_subgroup:
        # Save table
        shap_importance_sub.to_csv(f'output/shap/subgroups/{population.lower()}_{subgroup_name.replace(" ", "_").replace("(", "").replace(")", "")}_importance.csv', index=False)
        
        # Save plot
        plt.figure(figsize=(10, 6))
        shap.summary_plot(shap_sub, X_sub, show=False, max_display=10)
        plt.title(f'{population} - {subgroup_name}\n(n={condition_mask.sum()})', fontsize=12, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'output/shap/subgroups/{population.lower()}_{subgroup_name.replace(" ", "_").replace("(", "").replace(")", "")}_shap.png', 
                    dpi=300, bbox_inches='tight')
        plt.close()
    
    return shap_importance_sub

print("\n--- WOMEN SUBGROUPS ---")

# IPV Survivors with MH condition
mask = (X_women['perp_intimate_partner'] == 1) & (y_women == 1)
analyze_subgroup_shap(X_women, shap_values_women, X_women.columns, mask, 
                      'IPV Survivors with MH condition', 'Women')

# Sexual Violence Survivors
mask = X_women['dv_sexual'] == 1
analyze_subgroup_shap(X_women, shap_values_women, X_women.columns, mask,
                      'Sexual Violence Survivors', 'Women')

# Sought Help
mask = X_women['sought_help'] == 1
analyze_subgroup_shap(X_women, shap_values_women, X_women.columns, mask,
                      'Sought Help', 'Women')

# Did Not Seek Help (with MH condition)
mask = (X_women['sought_help'] == 0) & (y_women == 1)
analyze_subgroup_shap(X_women, shap_values_women, X_women.columns, mask,
                      'Did Not Seek Help (with MH condition)', 'Women')

print("\n--- CHILDREN SUBGROUPS ---")

# Parental Violence with MH condition
mask = (X_children['perp_parent'] == 1) & (y_children == 1)
analyze_subgroup_shap(X_children, shap_values_children, X_children.columns, mask,
                      'Parental Violence with MH condition', 'Children')

# Sought Help
mask = X_children['sought_help'] == 1
analyze_subgroup_shap(X_children, shap_values_children, X_children.columns, mask,
                      'Sought Help', 'Children')

# Did Not Seek Help (with MH condition)
mask = (X_children['sought_help'] == 0) & (y_children == 1)
analyze_subgroup_shap(X_children, shap_values_children, X_children.columns, mask,
                      'Did Not Seek Help (with MH condition)', 'Children')

# Age groups
median_age = X_children['Age'].median()
mask = X_children['Age'] >= median_age
analyze_subgroup_shap(X_children, shap_values_children, X_children.columns, mask,
                      'Older Children (14-17)', 'Children')

mask = X_children['Age'] < median_age
analyze_subgroup_shap(X_children, shap_values_children, X_children.columns, mask,
                      'Younger Children (10-13)', 'Children')


# ============================================================================
# PART 8: CRITICAL - HIGH-RISK CASE IDENTIFICATION WITH HOUSEHOLD NUMBERS
# ============================================================================

print("\n" + "="*80)
print("HIGH-RISK CASE IDENTIFICATION (For Qualitative Interviews)")
print("="*80)

print("\n[STEP 8] Identifying priority interview cases with household tracking...")

def identify_interview_cases_with_household(X, y, household_ids, predictions, shap_values, population):
    """
    Identify priority cases for qualitative interviews with household tracking
    
    Returns DataFrames with Unique Household Number for participant re-contact
    """
    # Calculate individual SHAP contributions (ensure 1D)
    shap_sum = np.sum(shap_values, axis=1)
    if shap_sum.ndim > 1:
        shap_sum = shap_sum.ravel()
    
    # Create comprehensive tracking dataframe
    tracking_df = pd.DataFrame({
        'Unique_Household_Number': household_ids.values,
        'Actual_MH_Condition': y.values,
        'Predicted_Risk': predictions,
        'Predicted_Binary': (predictions >= 0.5).astype(int),
        'SHAP_Total_Contribution': shap_sum
    })
    
    # Add all features
    tracking_df = pd.concat([tracking_df, X.reset_index(drop=True)], axis=1)
    
    # Classification categories
    tracking_df['Case_Type'] = 'True Negative'
    tracking_df.loc[(y == 1) & (predictions >= 0.5), 'Case_Type'] = 'True Positive'
    tracking_df.loc[(y == 0) & (predictions >= 0.5), 'Case_Type'] = 'False Positive'
    tracking_df.loc[(y == 1) & (predictions < 0.5), 'Case_Type'] = 'False Negative'
    
    # Priority rankings
    tracking_df['High_Risk_Flag'] = (predictions >= 0.75).astype(int)
    
    # 1. FALSE NEGATIVES (HIGHEST PRIORITY)
    fn_mask = (y == 1) & (predictions < 0.5)
    false_negatives = tracking_df[fn_mask].copy()
    false_negatives = false_negatives.sort_values('Actual_MH_Condition', ascending=False)
    
    # 2. HIGH-RISK TRUE POSITIVES  
    hr_mask = (y == 1) & (predictions >= 0.75)
    high_risk_cases = tracking_df[hr_mask].copy()
    high_risk_cases = high_risk_cases.sort_values('Predicted_Risk', ascending=False)
    
    # 3. FALSE POSITIVES (RESILIENCE CASES)
    fp_mask = (y == 0) & (predictions >= 0.5)
    false_positives = tracking_df[fp_mask].copy()
    false_positives = false_positives.sort_values('Predicted_Risk', ascending=False)
    
    print(f"\n✓ {population} Interview Priority Cases:")
    print(f"  1. False Negatives (model missed): {len(false_negatives)} cases")
    print(f"  2. High-Risk True Positives: {len(high_risk_cases)} cases")
    print(f"  3. False Positives (resilient): {len(false_positives)} cases")
    
    # Save with household numbers for re-contact
    false_negatives.to_csv(f'output/shap/high_risk_cases/{population.lower()}_false_negatives.csv', index=False)
    high_risk_cases.to_csv(f'output/shap/high_risk_cases/{population.lower()}_high_risk_cases.csv', index=False)
    false_positives.to_csv(f'output/shap/high_risk_cases/{population.lower()}_false_positives.csv', index=False)
    
    # Summary for field team
    print(f"\n  Interview Selection Guidance ({population}):")
    print(f"  - Target 8-12 false negatives (understand what model missed)")
    print(f"  - Target 5-8 high-risk cases (validate predictions, understand mechanisms)")
    print(f"  - Target 3-5 false positives (understand protective factors)")
    print(f"  - Use Unique_Household_Number column to locate participants")
    
    return false_negatives, high_risk_cases, false_positives

# Women
women_fn, women_hr, women_fp = identify_interview_cases_with_household(
    X_women, y_women, household_women, y_women_pred_rf, shap_values_women, 'Women'
)

# Children
children_fn, children_hr, children_fp = identify_interview_cases_with_household(
    X_children, y_children, household_children, y_children_pred_rf, shap_values_children, 'Children'
)

print("\n✓ All interview tracking files saved with household numbers")

# ============================================================================
# PART 9: CROSS-METHOD IMPORTANCE COMPARISON
# ============================================================================

print("\n[STEP 9] Creating cross-method feature importance comparison...")

# Load permutation importance from Day 5-7
perm_women = pd.read_csv('output/tables/permutation_importance_rf_women.csv')
perm_children = pd.read_csv('output/tables/permutation_importance_rf_children.csv')

# Women comparison
importance_comp_women = pd.DataFrame({
    'Feature': X_women.columns,
    'Elastic_Net_Coef': coef_women.set_index('Feature').reindex(X_women.columns)['Abs_Coefficient'].values,
    'RF_Permutation': perm_women.set_index('Feature').reindex(X_women.columns)['Importance'].values,
    'Mean_Abs_SHAP': shap_importance_women.set_index('Feature').reindex(X_women.columns)['Mean_Abs_SHAP'].values
})

# Calculate ranks
for col in ['Elastic_Net_Coef', 'RF_Permutation', 'Mean_Abs_SHAP']:
    importance_comp_women[f'{col}_Rank'] = importance_comp_women[col].rank(ascending=False)

importance_comp_women['Avg_Rank_with_SHAP'] = importance_comp_women[[
    'Elastic_Net_Coef_Rank', 'RF_Permutation_Rank', 'Mean_Abs_SHAP_Rank'
]].mean(axis=1)

importance_comp_women = importance_comp_women.sort_values('Avg_Rank_with_SHAP')

# Children comparison
importance_comp_children = pd.DataFrame({
    'Feature': X_children.columns,
    'Elastic_Net_Coef': coef_children.set_index('Feature').reindex(X_children.columns)['Abs_Coefficient'].values,
    'RF_Permutation': perm_children.set_index('Feature').reindex(X_children.columns)['Importance'].values,
    'Mean_Abs_SHAP': shap_importance_children.set_index('Feature').reindex(X_children.columns)['Mean_Abs_SHAP'].values
})

for col in ['Elastic_Net_Coef', 'RF_Permutation', 'Mean_Abs_SHAP']:
    importance_comp_children[f'{col}_Rank'] = importance_comp_children[col].rank(ascending=False)

importance_comp_children['Avg_Rank_with_SHAP'] = importance_comp_children[[
    'Elastic_Net_Coef_Rank', 'RF_Permutation_Rank', 'Mean_Abs_SHAP_Rank'
]].mean(axis=1)

importance_comp_children = importance_comp_children.sort_values('Avg_Rank_with_SHAP')

# Display
print("\n✓ IMPORTANCE COMPARISON WITH SHAP - Women (Top 10):")
print(importance_comp_women[['Feature', 'Elastic_Net_Coef', 'RF_Permutation', 'Mean_Abs_SHAP', 'Avg_Rank_with_SHAP']].head(10).to_string(index=False))

print("\n✓ IMPORTANCE COMPARISON WITH SHAP - Children (Top 10):")
print(importance_comp_children[['Feature', 'Elastic_Net_Coef', 'RF_Permutation', 'Mean_Abs_SHAP', 'Avg_Rank_with_SHAP']].head(10).to_string(index=False))

# Save
importance_comp_women.to_csv('output/shap/tables/feature_importance_with_shap_women.csv', index=False)
importance_comp_children.to_csv('output/shap/tables/feature_importance_with_shap_children.csv', index=False)

# Calculate top-5 consistency (3 methods)
def calculate_consistency_3methods(df, k=5):
    """Calculate percentage of features appearing in top-k across 3 methods"""
    top_k_elastic = set(df.nlargest(k, 'Elastic_Net_Coef')['Feature'])
    top_k_perm = set(df.nlargest(k, 'RF_Permutation')['Feature'])
    top_k_shap = set(df.nlargest(k, 'Mean_Abs_SHAP')['Feature'])
    
    common = set.intersection(top_k_elastic, top_k_perm, top_k_shap)
    consistency_pct = (len(common) / k) * 100
    return consistency_pct

consistency_women = calculate_consistency_3methods(importance_comp_women, k=5)
consistency_children = calculate_consistency_3methods(importance_comp_children, k=5)

print(f"\n📊 Top-5 Consistency (3 methods):")
print(f"  Women: {consistency_women:.0f}% (Elastic Net + Permutation + SHAP)")
print(f"  Children: {consistency_children:.0f}% (Elastic Net + Permutation + SHAP)")

# ============================================================================
# PART 10: FEATURE CORRELATIONS (For Interpretation Guidance)
# ============================================================================

print("\n[STEP 10] Analyzing feature correlations...")

# Women correlations
corr_women = X_women.corr(method='spearman')
corr_women.to_csv('output/shap/tables/feature_correlations_women.csv')

# Find high correlations (>0.7)
high_corr_women = []
for i in range(len(corr_women.columns)):
    for j in range(i+1, len(corr_women.columns)):
        if abs(corr_women.iloc[i, j]) > 0.7:
            high_corr_women.append({
                'Feature_1': corr_women.columns[i],
                'Feature_2': corr_women.columns[j],
                'Correlation': corr_women.iloc[i, j]
            })

if len(high_corr_women) > 0:
    high_corr_women_df = pd.DataFrame(high_corr_women).sort_values('Correlation', ascending=False, key=abs)
    high_corr_women_df.to_csv('output/shap/tables/high_correlations_women.csv', index=False)
    print(f"\n⚠️  Women: {len(high_corr_women)} high correlations (|ρ|>0.7) detected")
    print("   → See output/shap/tables/high_correlations_women.csv")
    print("   → SHAP values may split importance between correlated features")
else:
    print("\n✓ Women: No concerning correlations (|ρ|>0.7)")
    high_corr_women_df = pd.DataFrame()

# Children correlations
corr_children = X_children.corr(method='spearman')
corr_children.to_csv('output/shap/tables/feature_correlations_children.csv')

high_corr_children = []
for i in range(len(corr_children.columns)):
    for j in range(i+1, len(corr_children.columns)):
        if abs(corr_children.iloc[i, j]) > 0.7:
            high_corr_children.append({
                'Feature_1': corr_children.columns[i],
                'Feature_2': corr_children.columns[j],
                'Correlation': corr_children.iloc[i, j]
            })

if len(high_corr_children) > 0:
    high_corr_children_df = pd.DataFrame(high_corr_children).sort_values('Correlation', ascending=False, key=abs)
    high_corr_children_df.to_csv('output/shap/tables/high_correlations_children.csv', index=False)
    print(f"\n⚠️  Children: {len(high_corr_children)} high correlations (|ρ|>0.7) detected")
    print("   → See output/shap/tables/high_correlations_children.csv")
else:
    print("\n✓ Children: No concerning correlations (|ρ|>0.7)")
    high_corr_children_df = pd.DataFrame()


# ============================================================================
# PART 11: ENHANCED FIELD INTERVIEW GUIDES
# ============================================================================

print("\n[STEP 11] Creating enhanced field interview guides...")

def create_enhanced_field_summary(shap_importance, coef_df, population, consistency_pct, high_corr_df):
    """Create comprehensive field guide for qualitative interviews"""
    
    summary = []
    summary.append("="*80)
    summary.append(f"FIELD INTERVIEW GUIDE - {population.upper()}")
    summary.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    summary.append("="*80)
    summary.append("")
    summary.append(f"MODEL PERFORMANCE:")
    if population == 'Women':
        summary.append(f"  Random Forest AUC: {auc_women_rf:.3f}")
        summary.append(f"  Elastic Net AUC: {auc_women_en:.3f}")
    else:
        summary.append(f"  Random Forest AUC: {auc_children_rf:.3f}")
        summary.append(f"  Elastic Net AUC: {auc_children_en:.3f}")
    summary.append(f"  Cross-method consistency (top-5): {consistency_pct:.0f}%")
    summary.append("")
    
    summary.append("TOP 10 FEATURES BY IMPORTANCE (SHAP):")
    summary.append("-" * 80)
    top10 = shap_importance.head(10)
    for idx, row in top10.iterrows():
        feature = row['Feature']
        shap_val = row['Mean_Abs_SHAP']
        
        # Get elastic net coefficient
        try:
            coef_val = coef_df[coef_df['Feature'] == feature]['Coefficient'].values[0]
            summary.append(f"\n{idx+1}. {feature}")
            summary.append(f"   SHAP: {shap_val:.4f} | Elastic Net Coef: {coef_val:+.4f}")
        except:
            summary.append(f"\n{idx+1}. {feature}")
            summary.append(f"   SHAP: {shap_val:.4f}")
        
        # Add interview probes
        if 'sexual' in feature.lower():
            summary.append("   🔴 CRITICAL: Handle with extreme sensitivity")
            summary.append("   → Only ask if participant feels safe and comfortable")
            summary.append("   → Have referral information ready")
            summary.append("   → Probe: 'Some women/children experience sexual violence.")
            summary.append("             If you feel comfortable, can you share how this affected your wellbeing?'")
        elif 'help' in feature.lower() and 'sought' in feature.lower():
            summary.append("   → Probe: 'You mentioned seeking help. What made you decide to seek help?")
            summary.append("             Did it make things better or worse? Why?'")
        elif 'emotional' in feature.lower():
            summary.append("   → Probe: 'Verbal abuse and emotional violence - how did this affect you?")
            summary.append("             Do you think it's as serious as physical violence? Why or why not?'")
        elif 'frequency' in feature.lower():
            summary.append("   → Probe: 'The violence happened [frequency]. How did the repetition affect you?")
            summary.append("             Would one-time violence feel different?'")
        elif 'physical' in feature.lower():
            summary.append("   → Probe: 'Describe physical violence. How has it affected your body and mind?'")
        elif 'age' in feature.lower():
            summary.append("   → Probe: 'How do you think your age affects your experience?")
            summary.append("             Do older/younger people experience violence differently?'")
        elif 'parent' in feature.lower():
            summary.append("   → Probe (children): 'When a parent hits or yells, what do you think?")
            summary.append("                        Do you think you deserved it? Do other children experience this?'")
        else:
            summary.append(f"   → Probe: 'How does {feature} affect your mental health?'")
        
        summary.append("")
    
    summary.append(f"\nINTERVIEW PRIORITY TARGETS:")
    summary.append(f"1. ⚠️  FALSE NEGATIVES (HIGHEST PRIORITY)")
    summary.append(f"   See: {population.lower()}_false_negatives.csv")
    summary.append(f"   Goal: Understand what the model is MISSING")
    summary.append(f"   - What factors caused their mental health problems that we didn't measure?")
    summary.append(f"   - Pre-displacement trauma? Economic stress? Other unmeasured factors?")
    summary.append(f"   - Use Unique_Household_Number column to locate these participants")
    summary.append(f"")
    summary.append(f"2. HIGH-RISK CASES")
    summary.append(f"   See: {population.lower()}_high_risk_cases.csv")
    summary.append(f"   Goal: Validate model predictions and understand mechanisms")
    summary.append(f"   - Why did these specific factors lead to their problems?")
    summary.append(f"   - Use Unique_Household_Number column to locate these participants")
    summary.append(f"")
    summary.append(f"3. FALSE POSITIVES (RESILIENCE)")
    summary.append(f"   See: {population.lower()}_false_positives.csv")
    summary.append(f"   Goal: Understand protective factors")
    summary.append(f"   - What protected them despite high risk?")
    summary.append(f"   - Social support? Coping strategies? Faith?")
    summary.append(f"   - Use Unique_Household_Number column to locate these participants")
    
    if len(high_corr_df) > 0:
        summary.append(f"\n⚠️  CORRELATED FEATURES (Interpret Carefully):")
        summary.append(f"SHAP may split importance between these correlated features:")
        for _, row in high_corr_df.head(5).iterrows():
            summary.append(f"  - {row['Feature_1']} ↔ {row['Feature_2']} (ρ={row['Correlation']:.3f})")
        summary.append(f"→ In interviews, explore both features as potentially representing same underlying construct")
    
    summary.append(f"\n{'='*80}\n")
    
    return "\n".join(summary)

# Create enhanced guides
field_summary_women = create_enhanced_field_summary(
    shap_importance_women, 
    coef_women,
    'Women', 
    consistency_women,
    high_corr_women_df if len(high_corr_women_df) > 0 else pd.DataFrame()
)

field_summary_children = create_enhanced_field_summary(
    shap_importance_children,
    coef_children,
    'Children',
    consistency_children,
    high_corr_children_df if len(high_corr_children_df) > 0 else pd.DataFrame()
)

# Save
with open('output/shap/FIELD_GUIDE_WOMEN.txt', 'w') as f:
    f.write(field_summary_women)

with open('output/shap/FIELD_GUIDE_CHILDREN.txt', 'w') as f:
    f.write(field_summary_children)

print("✓ Enhanced field interview guides saved:")
print("  - output/shap/FIELD_GUIDE_WOMEN.txt")
print("  - output/shap/FIELD_GUIDE_CHILDREN.txt")
print("  → These guides include household tracking information for participant selection")

# ============================================================================
# PART 12: COMPREHENSIVE COMPARISON PLOT
# ============================================================================

print("\n[STEP 12] Creating comprehensive importance comparison plot...")

def plot_importance_comparison_all_methods(importance_df, population):
    """Create bar plot comparing all methods including SHAP"""
    
    top10 = importance_df.head(10).copy()
    
    # Normalize to 0-1 scale
    top10['Elastic_Norm'] = top10['Elastic_Net_Coef'] / top10['Elastic_Net_Coef'].max()
    top10['Permutation_Norm'] = top10['RF_Permutation'] / top10['RF_Permutation'].max()
    top10['SHAP_Norm'] = top10['Mean_Abs_SHAP'] / top10['Mean_Abs_SHAP'].max()
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    x = np.arange(len(top10))
    width = 0.25
    
    ax.barh(x - width, top10['Elastic_Norm'], width, label='Elastic Net Coef', alpha=0.8)
    ax.barh(x, top10['Permutation_Norm'], width, label='RF Permutation', alpha=0.8)
    ax.barh(x + width, top10['SHAP_Norm'], width, label='RF SHAP', alpha=0.8)
    
    ax.set_yticks(x)
    ax.set_yticklabels(top10['Feature'])
    ax.set_xlabel('Normalized Importance (0-1 scale)', fontsize=12)
    ax.set_title(f'Feature Importance Comparison - {population}\nTop 10 by Consensus Rank (Elastic Net + Permutation + SHAP)', 
                 fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=11)
    ax.grid(True, alpha=0.3, axis='x')
    
    # Add consensus rank labels
    for i, (idx, row) in enumerate(top10.iterrows()):
        ax.text(0.02, i, f"#{int(row['Avg_Rank_with_SHAP'])}", 
                va='center', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f'output/shap/figures/importance_comparison_all_methods_{population.lower()}.png', 
                dpi=300, bbox_inches='tight')
    print(f"✓ {population} comprehensive comparison saved")
    plt.close()

plot_importance_comparison_all_methods(importance_comp_women, 'Women')
plot_importance_comparison_all_methods(importance_comp_children, 'Children')

"""
ADDITION TO WEEK 2 DAY 8-10 SHAP CODE
Insert this section after line 951 (after importance comparison plots)

Purpose: Cross-check SHAP values with feature correlations to flag 
         potentially unstable importance estimates due to collinearity.

Background: When features are highly correlated (r > 0.7), SHAP can
            arbitrarily distribute importance between them. This doesn't
            mean SHAP is wrong - it means the importance should be 
            interpreted as shared between correlated features.
"""

# ============================================================================
# SHAP-COLLINEARITY CROSS-CHECK (ADD AFTER LINE 951)
# ============================================================================

print("\n" + "="*80)
print("SHAP-COLLINEARITY CROSS-CHECK")
print("="*80)

def flag_unreliable_shap(shap_importance, correlations, threshold=0.7):
    """
    Identify SHAP importance values that may be unstable due to high correlation.
    
    Parameters:
    -----------
    shap_importance : DataFrame
        SHAP importance table with columns ['Feature', 'Mean_Abs_SHAP']
    correlations : DataFrame
        Feature correlation matrix (from earlier correlation analysis)
    threshold : float
        Correlation threshold for flagging (default 0.7)
    
    Returns:
    --------
    DataFrame with columns:
        - Feature: Feature name
        - SHAP_Importance: Mean absolute SHAP value
        - Correlated_With: List of highly correlated features
        - Max_Correlation: Highest correlation value
        - Interpretation: Guidance text
    """
    unreliable = []
    
    for i, row in shap_importance.iterrows():
        feature = row['Feature']
        
        # Check if feature exists in correlation matrix
        if feature not in correlations.index:
            continue
            
        # Find high correlations (excluding self-correlation)
        high_corr = correlations[feature][correlations[feature].abs() > threshold]
        high_corr = high_corr.drop(feature, errors='ignore')  # Remove self
        
        if len(high_corr) > 0:
            # Format correlated features with correlation values
            corr_list = [f"{f} (r={v:.2f})" for f, v in high_corr.items()]
            corr_str = '; '.join(corr_list)
            max_corr = high_corr.abs().max()
            
            # Generate interpretation guidance
            if max_corr > 0.85:
                interpretation = "VERY HIGH correlation - SHAP importance likely distributed arbitrarily. Interpret as COMBINED effect."
            elif max_corr > 0.7:
                interpretation = "HIGH correlation - SHAP may favor one feature. Check if correlated features also present in case."
            
            unreliable.append({
                'Feature': feature,
                'SHAP_Importance': row['Mean_Abs_SHAP'],
                'Correlated_With': corr_str,
                'Max_Correlation': max_corr,
                'Interpretation': interpretation,
                'Rank': i + 1  # 1-indexed rank in importance table
            })
    
    return pd.DataFrame(unreliable)

# Apply to both populations
print("\n[STEP 11] Checking SHAP stability with respect to feature correlations...")

unreliable_women = flag_unreliable_shap(
    shap_importance_women, 
    corr_women, 
    threshold=0.7
)

unreliable_children = flag_unreliable_shap(
    shap_importance_children, 
    corr_children, 
    threshold=0.7
)

# Report findings
if len(unreliable_women) > 0:
    print(f"\n⚠️  WOMEN: {len(unreliable_women)} features with potentially unstable SHAP values:")
    print("\n" + unreliable_women[['Feature', 'SHAP_Importance', 'Max_Correlation', 'Rank']].to_string(index=False))
    print("\nFull details saved to: output/shap/tables/shap_collinearity_warnings_women.csv")
    unreliable_women.to_csv('output/shap/tables/shap_collinearity_warnings_women.csv', index=False)
else:
    print("\n✓ WOMEN: No highly correlated feature pairs in top SHAP features (r < 0.7)")

if len(unreliable_children) > 0:
    print(f"\n⚠️  CHILDREN: {len(unreliable_children)} features with potentially unstable SHAP values:")
    print("\n" + unreliable_children[['Feature', 'SHAP_Importance', 'Max_Correlation', 'Rank']].to_string(index=False))
    print("\nFull details saved to: output/shap/tables/shap_collinearity_warnings_children.csv")
    unreliable_children.to_csv('output/shap/tables/shap_collinearity_warnings_children.csv', index=False)
else:
    print("\n✓ CHILDREN: No highly correlated feature pairs in top SHAP features (r < 0.7)")

print("\n✓ SHAP-collinearity cross-check complete")

# ============================================================================
# UPDATE FIELD GUIDES WITH COLLINEARITY WARNINGS
# ============================================================================

print("\n[STEP 12] Updating field guides with SHAP-collinearity warnings...")

def add_collinearity_warning_to_guide(guide_path, unreliable_df, population):
    """
    Append collinearity warnings to existing field guide.
    """
    if len(unreliable_df) == 0:
        return  # No warnings to add
    
    # Read existing guide
    with open(guide_path, 'r') as f:
        existing_content = f.read()
    
    # Create warning section
    warning_section = "\n\n" + "="*70 + "\n"
    warning_section += "⚠️  CRITICAL: SHAP VALUES AND CORRELATED FEATURES\n"
    warning_section += "="*70 + "\n\n"
    warning_section += f"IMPORTANT: {len(unreliable_df)} features in the {population} model have high correlations\n"
    warning_section += "with other features, which can affect SHAP value interpretation.\n\n"
    warning_section += "What this means for interviews:\n"
    warning_section += "- If SHAP assigns high importance to one of these features, CHECK if the\n"
    warning_section += "  correlated features are ALSO present in that person's data\n"
    warning_section += "- The SHAP value likely represents the COMBINED effect of the correlated\n"
    warning_section += "  features, not just the individual feature\n"
    warning_section += "- Ask about BOTH features in interviews to understand the full picture\n\n"
    warning_section += "Correlated Feature Pairs to Watch:\n"
    warning_section += "-" * 70 + "\n\n"
    
    for _, row in unreliable_df.iterrows():
        warning_section += f"Feature: {row['Feature']}\n"
        warning_section += f"  SHAP Importance Rank: #{int(row['Rank'])}\n"
        warning_section += f"  Correlated with: {row['Correlated_With']}\n"
        warning_section += f"  → {row['Interpretation']}\n\n"
    
    warning_section += "-" * 70 + "\n"
    warning_section += "\nExample Interview Approach:\n"
    warning_section += "If you're interviewing a case where SHAP shows high importance for\n"
    warning_section += "'dv_frequency' (which is correlated with 'dv_6months'), ask:\n"
    warning_section += '  "Can you tell me about the frequency of violence you experienced?"\n'
    warning_section += '  "How long has this been happening?" [probe for 6-month window]\n'
    warning_section += "  → This helps understand whether it's frequency OR recency OR BOTH\n"
    warning_section += "     that's driving the mental health risk\n"
    
    # Append to existing guide
    updated_content = existing_content + warning_section
    
    # Write back
    with open(guide_path, 'w') as f:
        f.write(updated_content)
    
    print(f"✓ {population} field guide updated with collinearity warnings")

# Update both field guides if warnings exist
add_collinearity_warning_to_guide(
    'output/shap/FIELD_GUIDE_WOMEN.txt', 
    unreliable_women, 
    'Women'
)

add_collinearity_warning_to_guide(
    'output/shap/FIELD_GUIDE_CHILDREN.txt', 
    unreliable_children, 
    'Children'
)

print("\n✓ Field guides updated")

# ============================================================================
# CREATE INTERPRETATION REFERENCE TABLE
# ============================================================================

print("\n[STEP 13] Creating SHAP interpretation reference tables...")

def create_interpretation_reference(shap_importance, unreliable_df, population):
    """
    Create a comprehensive reference table combining SHAP importance with
    correlation warnings for easy lookup during interview analysis.
    """
    # Merge SHAP importance with collinearity warnings
    interpretation_ref = shap_importance.copy()
    interpretation_ref['Rank'] = range(1, len(interpretation_ref) + 1)
    
    # Add collinearity flag
    if len(unreliable_df) > 0:
        interpretation_ref = interpretation_ref.merge(
            unreliable_df[['Feature', 'Correlated_With', 'Max_Correlation', 'Interpretation']],
            on='Feature',
            how='left'
        )
        interpretation_ref['Has_High_Correlation'] = interpretation_ref['Correlated_With'].notna()
    else:
        interpretation_ref['Has_High_Correlation'] = False
        interpretation_ref['Correlated_With'] = ''
        interpretation_ref['Max_Correlation'] = np.nan
        interpretation_ref['Interpretation'] = ''
    
    # Add interpretation guidance
    interpretation_ref['Interview_Guidance'] = interpretation_ref.apply(
        lambda row: (
            f"⚠️  CHECK CORRELATED FEATURES: {row['Correlated_With']}"
            if row['Has_High_Correlation']
            else "✓ Stable importance - interpret as independent effect"
        ),
        axis=1
    )
    
    # Reorder columns
    cols = [
        'Rank', 'Feature', 'Mean_Abs_SHAP', 'Has_High_Correlation', 
        'Max_Correlation', 'Correlated_With', 'Interpretation', 'Interview_Guidance'
    ]
    interpretation_ref = interpretation_ref[cols]
    
    return interpretation_ref

# Create for both populations
interpretation_women = create_interpretation_reference(
    shap_importance_women, 
    unreliable_women, 
    'Women'
)

interpretation_children = create_interpretation_reference(
    shap_importance_children, 
    unreliable_children, 
    'Children'
)

# Save
interpretation_women.to_csv(
    'output/shap/tables/shap_interpretation_reference_women.csv', 
    index=False
)
interpretation_children.to_csv(
    'output/shap/tables/shap_interpretation_reference_children.csv', 
    index=False
)

print("\n✓ SHAP interpretation reference tables created:")
print("  - output/shap/tables/shap_interpretation_reference_women.csv")
dummy = pd.read_csv('output/shap/tables/shap_interpretation_reference_women.csv')
print("  - Sample content:")
print(dummy.head(30).to_string(index=False))
print("  - output/shap/tables/shap_interpretation_reference_children.csv")
dummy = pd.read_csv('output/shap/tables/shap_interpretation_reference_children.csv')
print("  - Sample content:")
print(dummy.head(30).to_string(index=False))
print("  → Use these tables during interview analysis to check for correlated features")

# Show top 10 with correlation flags
print("\n📋 Top 10 Features with Correlation Status (Women):")
print(interpretation_women.head(10)[['Rank', 'Feature', 'Mean_Abs_SHAP', 'Has_High_Correlation']].to_string(index=False))

print("\n📋 Top 10 Features with Correlation Status (Children):")
print(interpretation_children.head(10)[['Rank', 'Feature', 'Mean_Abs_SHAP', 'Has_High_Correlation']].to_string(index=False))

print("\n" + "="*80)
print("SHAP-COLLINEARITY INTEGRATION COMPLETE")
print("="*80)
print("\n✅ Added outputs:")
print("  1. Collinearity warning tables (CSV)")
print("  2. Updated field guides with interpretation guidance")
print("  3. Comprehensive SHAP interpretation reference tables")
print("\n📌 Action for field team:")
print("  → Before each interview, check interpretation reference table")
print("  → If feature has 'Has_High_Correlation'=True, review correlated features")
print("  → Ask about ALL correlated features to understand combined effect")

# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "="*80)
print("DAY 8-10 COMPLETE - COMPREHENSIVE SHAP + HOUSEHOLD TRACKING")
print("="*80)

print("\n✅ Key Accomplishments:")
print("  1. ✓ Elastic Net coefficient analysis with bootstrap CIs (forest plots)")
print("  2. ✓ TreeSHAP calculated for Random Forest models")
print("  3. ✓ SHAP summary plots (global) and dependence plots")
print("  4. ✓ Subgroup SHAP analyses (IPV, parental violence, help-seeking, age groups)")
print("  5. ✓ Cross-method importance comparison (Elastic Net + Permutation + SHAP)")
print("  6. ✓ High-risk cases identified WITH HOUSEHOLD NUMBERS for interview selection")
print("  7. ✓ Correlated feature mapping and interpretation guidance")
print("  8. ✓ Enhanced, ethics-aware field interview guides")
print("  9. ✓ Comprehensive importance comparison plots created")

print("\n🎯 Top 3 Features by Consensus Rank (Elastic Net + Permutation + SHAP):")

print("\n  Women:")
for i, row in importance_comp_women.head(3).iterrows():
    print(f"    {i+1}. {row['Feature']} (Avg rank with SHAP: {row['Avg_Rank_with_SHAP']:.1f})")

print("\n  Children:")
for i, row in importance_comp_children.head(3).iterrows():
    print(f"    {i+1}. {row['Feature']} (Avg rank with SHAP: {row['Avg_Rank_with_SHAP']:.1f})")

print("\n📊 Cross-Method Consistency (Top-5 Features):")
print(f"  Women:    {consistency_women:.0f}% agreement across Elastic Net, Permutation, and SHAP")
print(f"  Children: {consistency_children:.0f}% agreement across Elastic Net, Permutation, and SHAP")

print("\n👥 Interview Priority Cases Identified (WITH HOUSEHOLD NUMBERS):")
print(f"  Women:    {len(women_fn)} false negatives, {len(women_hr)} high-risk true positives, {len(women_fp)} false positives")
print(f"  Children: {len(children_fn)} false negatives, {len(children_hr)} high-risk true positives, {len(children_fp)} false positives")
print("  → All files include Unique_Household_Number for participant re-contact")

print("\n📁 Key Files Created:")

print("\n  Elastic Net (no SHAP):")
print("    - output/elastic_net/women_coefficients_table.csv")
dummy = pd.read_csv('output/elastic_net/women_coefficients_table.csv')
print("    - Sample content:")
print(dummy.head(20).to_string(index=False))
print("    - output/elastic_net/women_coefficients_forest_plot.png")
print("    - output/elastic_net/children_coefficients_table.csv")
dummy = pd.read_csv('output/elastic_net/children_coefficients_table.csv')
print("    - Sample content:")
print(dummy.head(20).to_string(index=False))
print("    - output/elastic_net/children_coefficients_forest_plot.png")

print("\n  SHAP Figures (Random Forest):")
print("    - output/shap/figures/shap_summary_women.png")
print("    - output/shap/figures/shap_summary_children.png")
print("    - output/shap/figures/shap_dependence_women.png")
print("    - output/shap/figures/shap_dependence_children.png")
print("    - output/shap/subgroups/*_shap.png")
print("    - output/shap/figures/importance_comparison_all_methods_women.png")
print("    - output/shap/figures/importance_comparison_all_methods_children.png")

print("\n  SHAP Tables and Comparison:")
print("    - output/shap/tables/shap_importance_women.csv")
dummy = pd.read_csv('output/shap/tables/shap_importance_women.csv')
print("    - Sample content:")
print(dummy.head(20).to_string(index=False))
print("    - output/shap/tables/shap_importance_children.csv")
dummy = pd.read_csv('output/shap/tables/shap_importance_children.csv')
print("    - Sample content:")
print(dummy.head(20).to_string(index=False))
print("    - output/shap/tables/feature_importance_with_shap_women.csv")
dummy = pd.read_csv('output/shap/tables/feature_importance_with_shap_women.csv')
print("    - Sample content:")
print(dummy.head(20).to_string(index=False))
print("    - output/shap/tables/feature_importance_with_shap_children.csv")
dummy = pd.read_csv('output/shap/tables/feature_importance_with_shap_children.csv')
print("    - Sample content:")
print(dummy.head(20).to_string(index=False))
print("    - output/shap/tables/feature_correlations_women.csv")
dummy = pd.read_csv('output/shap/tables/feature_correlations_women.csv')
print("    - Sample content:")
print(dummy.head(20).to_string(index=False))
print("    - output/shap/tables/feature_correlations_children.csv")
dummy = pd.read_csv('output/shap/tables/feature_correlations_children.csv')
print("    - Sample content:")
print(dummy.head(20).to_string(index=False))
if len(high_corr_women_df) > 0:
    print("    - output/shap/tables/high_correlations_women.csv")
if len(high_corr_children_df) > 0:
    print("    - output/shap/tables/high_correlations_children.csv")
print("    - output/shap/subgroups/*_importance.csv")

print("\n  🔑 HIGH-PRIORITY: Interview Case Files (WITH HOUSEHOLD NUMBERS):")
print("    - output/shap/high_risk_cases/women_false_negatives.csv")
dummy = pd.read_csv('output/shap/high_risk_cases/women_false_negatives.csv')
print("    - Sample content:")
print(dummy.head(20).to_string(index=False))
print("    - output/shap/high_risk_cases/women_high_risk_cases.csv")
dummy = pd.read_csv('output/shap/high_risk_cases/women_high_risk_cases.csv')
print("    - Sample content:")
print(dummy.head(20).to_string(index=False))
print("    - output/shap/high_risk_cases/women_false_positives.csv")
dummy = pd.read_csv('output/shap/high_risk_cases/women_false_positives.csv')
print("    - Sample content:")
print(dummy.head(20).to_string(index=False))
print("    - output/shap/high_risk_cases/children_false_negatives.csv")
dummy = pd.read_csv('output/shap/high_risk_cases/children_false_negatives.csv')
print("    - Sample content:")
print(dummy.head(20).to_string(index=False))
print("    - output/shap/high_risk_cases/children_high_risk_cases.csv")
dummy = pd.read_csv('output/shap/high_risk_cases/children_high_risk_cases.csv')
print("    - Sample content:")
print(dummy.head(20).to_string(index=False))
print("    - output/shap/high_risk_cases/children_false_positives.csv")
dummy = pd.read_csv('output/shap/high_risk_cases/children_false_positives.csv')
print("    - Sample content:")
print(dummy.head(20).to_string(index=False))
print("    → Each file contains 'Unique_Household_Number' column")
print("    → Use this column to locate and re-contact participants for interviews")

print("\n  Field Guides:")
print("    - output/shap/FIELD_GUIDE_WOMEN.txt")
print("    - output/shap/FIELD_GUIDE_CHILDREN.txt")
print("    → Includes household tracking guidance for interview selection")

print("\n✅ CRITICAL FOR WAVE 2:")
print("  → Household numbers preserved in ALL high-risk case files")
print("  → Field team can now identify and re-contact specific participants")
print("  → Priority: Interview false negatives first (understand what model missed)")

print("\n" + "="*80)
print(f"Processing completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*80)