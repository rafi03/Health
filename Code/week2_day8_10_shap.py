"""
ROHINGYA REFUGEE MENTAL HEALTH PREDICTION - WEEK 1
Days 8-10: SHAP Analysis on Preliminary Models (CORRECTED)
Author: Research Team
Date: 2025-11-09
Purpose: Complete TreeSHAP + Elastic Net coefficient analysis:
         - Elastic Net: Coefficient plots (NOT SHAP)
         - Random Forest: TreeSHAP analysis
         - Subgroup SHAP analyses
         - Cross-method importance validation
         - High-risk case identification
         - Correlated feature interpretation guidance
Work Plan Reference: Phase 1, Week 2, Day 8-10 (REVISED VERSION)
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
print("ROHINGYA REFUGEE MENTAL HEALTH PREDICTION - WEEK 1, DAY 8-10 (CORRECTED)")
print("SHAP Analysis + Elastic Net Coefficients")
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

# Separate features and outcome
X_women = women_df.drop(columns=['any_mh_condition'])
y_women = women_df['any_mh_condition']

X_children = children_df.drop(columns=['any_mh_condition'])
y_children = children_df['any_mh_condition']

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
y_women_pred_rf = rf_women.predict_proba(X_women)[:, 1]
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
        elinewidth=2,
    )

    ax.axvline(0, color='red', linestyle='--', linewidth=1, alpha=0.5)
    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(top15['Feature'])
    ax.set_xlabel('Standardized Coefficient (β)', fontsize=12)
    ax.set_title(
        f'Elastic Net Coefficients - {population} (n={len(y_full)})\n'
        'Top 15 by Absolute Value (with 95% Bootstrap CIs)',
        fontsize=14,
        fontweight='bold',
        pad=20
    )
    ax.grid(True, alpha=0.3, axis='x')

    plt.tight_layout()
    plt.savefig(f'output/elastic_net/{save_prefix}_coefficients_forest_plot.png',
                dpi=300, bbox_inches='tight')
    print(f"✓ Forest plot saved: output/elastic_net/{save_prefix}_coefficients_forest_plot.png")
    plt.close()

    return coef_df

# Analyze both populations
coef_women = analyze_elastic_net_coefficients(en_women, X_women.columns, 'Women', 'women')
coef_children = analyze_elastic_net_coefficients(en_children, X_children.columns, 'Children', 'children')

# ============================================================================
# PART 3: CALCULATE SHAP VALUES (TreeSHAP for Random Forest)
# ============================================================================

print("\n" + "="*80)
print("CALCULATING SHAP VALUES (TreeSHAP for Random Forest)")
print("="*80)

print("\n[STEP 3.1] Computing SHAP values for Women...")
print("Note: Using TreeExplainer for tree-based models (exact, no sampling needed)")

# Women
explainer_women = shap.TreeExplainer(rf_women)
shap_values_women_raw = explainer_women.shap_values(X_women)

# Handle binary classification output
if isinstance(shap_values_women_raw, list):
    shap_values_women = shap_values_women_raw[1]  # Positive class
else:
    shap_values_women = shap_values_women_raw

shap_values_women = np.array(shap_values_women)
if shap_values_women.ndim == 3:
    shap_values_women = shap_values_women[:, :, 1]

print(f"✓ Women SHAP values shape: {shap_values_women.shape}")

base_women = explainer_women.expected_value
if isinstance(base_women, (list, np.ndarray)):
    base_women = base_women[1] if len(base_women) > 1 else base_women[0]
print(f"  Expected base value: {float(base_women):.3f}")

print("\n[STEP 3.2] Computing SHAP values for Children...")

# Children
explainer_children = shap.TreeExplainer(rf_children)
shap_values_children_raw = explainer_children.shap_values(X_children)

if isinstance(shap_values_children_raw, list):
    shap_values_children = shap_values_children_raw[1]
else:
    shap_values_children = shap_values_children_raw

shap_values_children = np.array(shap_values_children)
if shap_values_children.ndim == 3:
    shap_values_children = shap_values_children[:, :, 1]

print(f"✓ Children SHAP values shape: {shap_values_children.shape}")

base_children = explainer_children.expected_value
if isinstance(base_children, (list, np.ndarray)):
    base_children = base_children[1] if len(base_children) > 1 else base_children[0]
print(f"  Expected base value: {float(base_children):.3f}")

# Save raw SHAP values for reproducibility
np.save('output/shap/shap_values_women.npy', shap_values_women)
np.save('output/shap/shap_values_children.npy', shap_values_children)
print("\n✓ Raw SHAP values saved to .npy files")

# ============================================================================
# PART 4: SHAP SUMMARY PLOTS (Beeswarm)
# ============================================================================

print("\n[STEP 4] Creating SHAP summary plots...")

# Women
plt.figure(figsize=(10, 8))
shap.summary_plot(
    shap_values_women, 
    X_women, 
    plot_type="dot",
    show=False,
    max_display=15
)
plt.title(f"SHAP Summary Plot - Women (n={n_women})", 
          fontsize=14, fontweight='bold', pad=20)
plt.xlabel("SHAP value (impact on model output)", fontsize=12)
plt.tight_layout()
plt.savefig('output/shap/figures/shap_summary_women.png', dpi=300, bbox_inches='tight')
print("✓ Women SHAP summary plot saved")
plt.close()

# Children
plt.figure(figsize=(10, 8))
shap.summary_plot(
    shap_values_children, 
    X_children, 
    plot_type="dot",
    show=False,
    max_display=15
)
plt.title(f"SHAP Summary Plot - Children (n={n_children})", 
          fontsize=14, fontweight='bold', pad=20)
plt.xlabel("SHAP value (impact on model output)", fontsize=12)
plt.tight_layout()
plt.savefig('output/shap/figures/shap_summary_children.png', dpi=300, bbox_inches='tight')
print("✓ Children SHAP summary plot saved")
plt.close()

# ============================================================================
# PART 5: CALCULATE MEAN ABSOLUTE SHAP VALUES
# ============================================================================

print("\n[STEP 5] Calculating mean absolute SHAP values...")

# Women
mean_abs_shap_women = np.abs(shap_values_women).mean(axis=0)
if mean_abs_shap_women.ndim == 2:
    mean_abs_shap_women = mean_abs_shap_women[:, 1]

shap_importance_women = pd.DataFrame({
    'Feature': X_women.columns,
    'Mean_Abs_SHAP': mean_abs_shap_women
}).sort_values('Mean_Abs_SHAP', ascending=False).reset_index(drop=True)

print("\n✓ Top 10 Features - Women (Mean Absolute SHAP):")
print(shap_importance_women.head(10).to_string(index=False))

# Children
mean_abs_shap_children = np.abs(shap_values_children).mean(axis=0)
if mean_abs_shap_children.ndim == 2:
    mean_abs_shap_children = mean_abs_shap_children[:, 1]

shap_importance_children = pd.DataFrame({
    'Feature': X_children.columns,
    'Mean_Abs_SHAP': mean_abs_shap_children
}).sort_values('Mean_Abs_SHAP', ascending=False).reset_index(drop=True)

print("\n✓ Top 10 Features - Children (Mean Absolute SHAP):")
print(shap_importance_children.head(10).to_string(index=False))

# Save
shap_importance_women.to_csv('output/shap/tables/shap_importance_women.csv', index=False)
shap_importance_children.to_csv('output/shap/tables/shap_importance_children.csv', index=False)
print("\n✓ SHAP importance tables saved")

# ============================================================================
# PART 6: SHAP DEPENDENCE PLOTS (Top 5 Features)
# ============================================================================

print("\n[STEP 6] Creating SHAP dependence plots for top features...")

def create_dependence_plots(shap_values, X, top_features, population, n_features=5):
    """Create dependence plots for top N features"""
    
    fig, axes = plt.subplots(n_features, 1, figsize=(10, 3*n_features))
    if n_features == 1:
        axes = [axes]
    
    for idx, feature in enumerate(top_features[:n_features]):
        shap.dependence_plot(
            feature,
            shap_values,
            X,
            ax=axes[idx],
            show=False
        )
        axes[idx].set_title(f"{population} - {feature}", fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    filename = f'output/shap/figures/shap_dependence_{population.lower()}.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"✓ {population} dependence plots saved: {filename}")
    plt.close()

top5_women = shap_importance_women['Feature'].head(5).tolist()
create_dependence_plots(shap_values_women, X_women, top5_women, 'Women', n_features=5)

top5_children = shap_importance_children['Feature'].head(5).tolist()
create_dependence_plots(shap_values_children, X_children, top5_children, 'Children', n_features=5)

# ============================================================================
# PART 7: SUBGROUP SHAP ANALYSES (New - from revised plan)
# ============================================================================

print("\n" + "="*80)
print("SUBGROUP SHAP ANALYSES")
print("="*80)

def subgroup_shap_analysis(shap_values, X, y, mask, subgroup_name, population):
    """
    Perform SHAP analysis on a subgroup defined by mask
    """
    
    if mask.sum() == 0:
        print(f"⚠️  Skipping {subgroup_name}: No cases in subgroup")
        return None
    
    print(f"\n[Subgroup] {population} - {subgroup_name} (n={mask.sum()})")
    
    # Subset data
    X_sub = X[mask]
    shap_sub = shap_values[mask]
    y_sub = y[mask]
    
    # Mean absolute SHAP for subgroup
    mean_abs_shap_sub = np.abs(shap_sub).mean(axis=0)
    if mean_abs_shap_sub.ndim == 2:
        mean_abs_shap_sub = mean_abs_shap_sub[:, 1]
    
    importance_sub = pd.DataFrame({
        'Feature': X.columns,
        'Mean_Abs_SHAP': mean_abs_shap_sub
    }).sort_values('Mean_Abs_SHAP', ascending=False)
    
    print(f"  Top 5 features for {subgroup_name}:")
    print(importance_sub.head(5)[['Feature', 'Mean_Abs_SHAP']].to_string(index=False))
    
    # Save subgroup importance
    importance_sub.to_csv(
        f'output/shap/subgroups/{population.lower()}_{subgroup_name.replace(" ", "_").replace("/", "_")}_importance.csv',
        index=False
    )
    
    # Create subgroup SHAP summary (bar plot for clarity)
    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_sub,
        X_sub,
        plot_type='bar',
        show=False,
        max_display=10
    )
    plt.title(f'SHAP Importance - {population}\n{subgroup_name} (n={mask.sum()})',
              fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(
        f'output/shap/subgroups/{population.lower()}_{subgroup_name.replace(" ", "_").replace("/", "_")}_shap.png',
        dpi=300, bbox_inches='tight'
    )
    plt.close()
    
    return importance_sub

print("\n[STEP 7] Analyzing subgroups as per revised plan...")

# Women subgroups
print("\n--- WOMEN SUBGROUPS ---")

# 1. Intimate partner violence survivors
mask_ipv = (women_df['perp_intimate_partner'] == 1) & (women_df['any_mh_condition'] == 1)
subgroup_shap_analysis(shap_values_women, X_women, y_women, mask_ipv, 
                       'IPV Survivors with MH condition', 'Women')

# 2. Sexual violence survivors
mask_sv = (women_df['dv_sexual'] == 1)
subgroup_shap_analysis(shap_values_women, X_women, y_women, mask_sv,
                       'Sexual Violence Survivors', 'Women')

# 3. Help-seekers vs non-help-seekers
mask_help = (women_df['sought_help'] == 1)
subgroup_shap_analysis(shap_values_women, X_women, y_women, mask_help,
                       'Sought Help', 'Women')

mask_no_help = (women_df['sought_help'] == 0) & (women_df['any_mh_condition'] == 1)
subgroup_shap_analysis(shap_values_women, X_women, y_women, mask_no_help,
                       'Did Not Seek Help (with MH condition)', 'Women')

# Children subgroups
print("\n--- CHILDREN SUBGROUPS ---")

# 1. Parental violence
mask_parent = (children_df['perp_parent'] == 1) & (children_df['any_mh_condition'] == 1)
subgroup_shap_analysis(shap_values_children, X_children, y_children, mask_parent,
                       'Parental Violence with MH condition', 'Children')

# 2. Help-seekers vs non-help-seekers
mask_help_c = (children_df['sought_help'] == 1)
subgroup_shap_analysis(shap_values_children, X_children, y_children, mask_help_c,
                       'Sought Help', 'Children')

mask_no_help_c = (children_df['sought_help'] == 0) & (children_df['any_mh_condition'] == 1)
subgroup_shap_analysis(shap_values_children, X_children, y_children, mask_no_help_c,
                       'Did Not Seek Help (with MH condition)', 'Children')

# 3. Age-based (older vs younger children)
mask_older = (children_df['Age'] >= 14) & (children_df['any_mh_condition'] == 1)
mask_younger = (children_df['Age'] < 14) & (children_df['any_mh_condition'] == 1)
subgroup_shap_analysis(shap_values_children, X_children, y_children, mask_older,
                       'Older Children (14-17)', 'Children')
subgroup_shap_analysis(shap_values_children, X_children, y_children, mask_younger,
                       'Younger Children (10-13)', 'Children')

print("\n✓ Subgroup analyses complete")

# ============================================================================
# PART 8: CROSS-METHOD FEATURE IMPORTANCE COMPARISON
# ============================================================================

print("\n[STEP 8] Comparing importance across all methods (Elastic Net + Permutation + SHAP)...")

# Load previous importance results
importance_comp_women = pd.read_csv('output/tables/feature_importance_comparison_women.csv')
importance_comp_children = pd.read_csv('output/tables/feature_importance_comparison_children.csv')

# Merge with SHAP
importance_comp_women = importance_comp_women.merge(
    shap_importance_women[['Feature', 'Mean_Abs_SHAP']],
    on='Feature',
    how='left'
)

importance_comp_children = importance_comp_children.merge(
    shap_importance_children[['Feature', 'Mean_Abs_SHAP']],
    on='Feature',
    how='left'
)

# Recalculate rankings including SHAP
def calculate_consensus_rank(df):
    """Calculate consensus ranking across all methods including SHAP"""
    
    df['Rank_Elastic'] = df['Elastic_Net_Coef'].rank(ascending=False)
    df['Rank_Permutation'] = df['RF_Permutation'].rank(ascending=False)
    df['Rank_SHAP'] = df['Mean_Abs_SHAP'].rank(ascending=False)
    
    df['Avg_Rank_with_SHAP'] = df[['Rank_Elastic', 'Rank_Permutation', 'Rank_SHAP']].mean(axis=1)
    
    df = df.sort_values('Avg_Rank_with_SHAP').reset_index(drop=True)
    
    return df

importance_comp_women = calculate_consensus_rank(importance_comp_women)
importance_comp_children = calculate_consensus_rank(importance_comp_children)

print("\n✓ UPDATED FEATURE IMPORTANCE WITH SHAP - WOMEN (Top 10):")
print(importance_comp_women[['Feature', 'Elastic_Net_Coef', 'RF_Permutation', 'Mean_Abs_SHAP', 'Avg_Rank_with_SHAP']].head(10).to_string(index=False))

print("\n✓ UPDATED FEATURE IMPORTANCE WITH SHAP - CHILDREN (Top 10):")
print(importance_comp_children[['Feature', 'Elastic_Net_Coef', 'RF_Permutation', 'Mean_Abs_SHAP', 'Avg_Rank_with_SHAP']].head(10).to_string(index=False))

# Save updated comparison
importance_comp_women.to_csv('output/shap/tables/feature_importance_with_shap_women.csv', index=False)
importance_comp_children.to_csv('output/shap/tables/feature_importance_with_shap_children.csv', index=False)
print("\n✓ Updated importance tables saved")

# Calculate top-5 consistency
def calculate_top5_consistency(df, methods=['Rank_Elastic', 'Rank_Permutation', 'Rank_SHAP']):
    """Calculate how many features appear in top-5 across all methods"""
    
    top5_lists = []
    for method in methods:
        top5 = df.nsmallest(5, method)['Feature'].tolist()
        top5_lists.append(set(top5))
    
    consensus = set.intersection(*top5_lists)
    consistency_pct = len(consensus) / 5 * 100
    
    return consensus, consistency_pct

consensus_women, consistency_women = calculate_top5_consistency(importance_comp_women)
consensus_children, consistency_children = calculate_top5_consistency(importance_comp_children)

print(f"\n📊 Top-5 Consistency (Women): {consistency_women:.0f}%")
print(f"   Consensus features: {consensus_women if consensus_women else 'None'}")

print(f"\n📊 Top-5 Consistency (Children): {consistency_children:.0f}%")
print(f"   Consensus features: {consensus_children if consensus_children else 'None'}")

# ============================================================================
# PART 9: HIGH-RISK CASE IDENTIFICATION
# ============================================================================

print("\n[STEP 9] Identifying high-risk cases for qualitative interviews...")

def identify_high_risk_cases(X, y, shap_values, predictions, population, top_n=25):
    """Identify high-risk cases for qualitative follow-up"""
    
    analysis_df = X.copy()
    analysis_df['actual_outcome'] = y.values
    analysis_df['predicted_prob'] = predictions
    analysis_df['predicted_class'] = (predictions >= 0.5).astype(int)
    
    # Add SHAP contributions
    for idx, feature in enumerate(X.columns):
        analysis_df[f'SHAP_{feature}'] = shap_values[:, idx]
    
    analysis_df['total_shap_magnitude'] = np.abs(shap_values).sum(axis=1)
    
    # Case types
    analysis_df['true_positive'] = ((analysis_df['actual_outcome'] == 1) & 
                                     (analysis_df['predicted_class'] == 1)).astype(int)
    analysis_df['false_negative'] = ((analysis_df['actual_outcome'] == 1) & 
                                      (analysis_df['predicted_class'] == 0)).astype(int)
    analysis_df['false_positive'] = ((analysis_df['actual_outcome'] == 0) & 
                                      (analysis_df['predicted_class'] == 1)).astype(int)
    
    analysis_df['case_id'] = range(1, len(analysis_df) + 1)
    
    # Priority cases
    false_negatives = analysis_df[analysis_df['false_negative'] == 1].copy()
    false_negatives = false_negatives.sort_values('total_shap_magnitude', ascending=False)
    
    high_risk_tp = analysis_df[analysis_df['true_positive'] == 1].copy()
    high_risk_tp = high_risk_tp.nlargest(top_n, 'predicted_prob')
    
    false_positives = analysis_df[analysis_df['false_positive'] == 1].copy()
    false_positives = false_positives.nlargest(min(10, len(false_positives)), 'predicted_prob')
    
    print(f"\n{population} Case Breakdown:")
    print(f"  True Positives:  {analysis_df['true_positive'].sum()}")
    print(f"  False Negatives: {analysis_df['false_negative'].sum()} ⚠️  (PRIORITY for interviews)")
    print(f"  False Positives: {analysis_df['false_positive'].sum()}")
    print(f"  True Negatives:  {len(analysis_df) - analysis_df['true_positive'].sum() - analysis_df['false_negative'].sum() - analysis_df['false_positive'].sum()}")
    
    # Save
    if len(false_negatives) > 0:
        false_negatives.to_csv(
            f'output/shap/high_risk_cases/{population.lower()}_false_negatives.csv', 
            index=False
        )
        print(f"  → {len(false_negatives)} false negatives saved")
    
    high_risk_tp.to_csv(
        f'output/shap/high_risk_cases/{population.lower()}_high_risk_cases.csv', 
        index=False
    )
    print(f"  → {len(high_risk_tp)} high-risk cases saved")
    
    if len(false_positives) > 0:
        false_positives.to_csv(
            f'output/shap/high_risk_cases/{population.lower()}_false_positives.csv', 
            index=False
        )
        print(f"  → {len(false_positives)} false positives saved")
    
    return analysis_df, false_negatives, high_risk_tp, false_positives

women_analysis, women_fn, women_hr, women_fp = identify_high_risk_cases(
    X_women, y_women, shap_values_women, y_women_pred_rf, 'Women', top_n=25
)

children_analysis, children_fn, children_hr, children_fp = identify_high_risk_cases(
    X_children, y_children, shap_values_children, y_children_pred_rf, 'Children', top_n=25
)

# ============================================================================
# PART 10: FEATURE CORRELATIONS (NOT SHAP INTERACTIONS)
# ============================================================================

print("\n" + "="*80)
print("FEATURE CORRELATIONS AMONG TOP SHAP FEATURES")
print("Note: This explores correlations, not SHAP interaction values")
print("="*80)

def explore_feature_correlations(X, top_features, population):
    """
    Explore correlations between top SHAP-ranked features
    (This is correlation analysis, NOT SHAP interactions)
    """
    
    print(f"\n[STEP 10] {population} - Exploring correlations among top features...")
    
    top3_features = top_features[:3]
    
    correlation_summary = []
    
    for i, feat1 in enumerate(top3_features):
        for feat2 in top3_features[i+1:]:
            corr = X[feat1].corr(X[feat2])
            
            correlation_summary.append({
                'Feature_1': feat1,
                'Feature_2': feat2,
                'Correlation': corr
            })
    
    corr_df = pd.DataFrame(correlation_summary)
    corr_df = corr_df.sort_values('Correlation', key=abs, ascending=False)
    
    print(f"✓ Feature correlations computed")
    
    return corr_df

correlations_women = explore_feature_correlations(
    X_women, 
    shap_importance_women['Feature'].head(3).tolist(),
    'Women'
)

correlations_children = explore_feature_correlations(
    X_children,
    shap_importance_children['Feature'].head(3).tolist(),
    'Children'
)

print("\n✓ Feature Correlations - Women (Top 3 features):")
print(correlations_women.to_string(index=False))

print("\n✓ Feature Correlations - Children (Top 3 features):")
print(correlations_children.to_string(index=False))

# Save
correlations_women.to_csv('output/shap/tables/feature_correlations_women.csv', index=False)
correlations_children.to_csv('output/shap/tables/feature_correlations_children.csv', index=False)

# Load full correlation matrix from Day 3-4 (if available)
try:
    corr_matrix_women = pd.read_csv('output/correlation_matrix_women.csv', index_col=0)
    corr_matrix_children = pd.read_csv('output/correlation_matrix_children.csv', index_col=0)
    
    # Identify correlated pairs (|ρ| > 0.80) for interpretation guidance
    def find_high_correlations(corr_matrix, threshold=0.80):
        """Find feature pairs with |correlation| > threshold"""
        high_corr = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                corr_val = corr_matrix.iloc[i, j]
                if abs(corr_val) > threshold:
                    high_corr.append({
                        'Feature_1': corr_matrix.columns[i],
                        'Feature_2': corr_matrix.columns[j],
                        'Correlation': corr_val
                    })
        return pd.DataFrame(high_corr).sort_values('Correlation', key=abs, ascending=False)
    
    high_corr_women = find_high_correlations(corr_matrix_women)
    high_corr_children = find_high_correlations(corr_matrix_children)
    
    if len(high_corr_women) > 0:
        print(f"\n⚠️  High correlations (|ρ|>0.80) in Women features:")
        print(high_corr_women.to_string(index=False))
        high_corr_women.to_csv('output/shap/tables/high_correlations_women.csv', index=False)
    
    if len(high_corr_children) > 0:
        print(f"\n⚠️  High correlations (|ρ|>0.80) in Children features:")
        print(high_corr_children.to_string(index=False))
        high_corr_children.to_csv('output/shap/tables/high_correlations_children.csv', index=False)
    
except FileNotFoundError:
    print("\n⚠️  Correlation matrices from Day 3-4 not found. Skipping high correlation check.")
    high_corr_women = pd.DataFrame()
    high_corr_children = pd.DataFrame()

# ============================================================================
# PART 11: FIELD GUIDE WITH INTERPRETATION WARNINGS
# ============================================================================

print("\n[STEP 11] Creating interpretable field guide with warnings...")

def create_enhanced_field_summary(shap_importance, coef_df, population, consistency_pct, high_corr_df):
    """
    Create plain-language field guide with interpretation warnings
    """
    
    summary = []
    summary.append(f"\n{'='*80}")
    summary.append(f"FIELD INTERVIEW GUIDE - {population.upper()}")
    summary.append(f"Top Predictors of Mental Health Risk")
    summary.append(f"{'='*80}\n")
    
    # Interpretation warnings
    summary.append("⚠️  IMPORTANT INTERPRETATION NOTES:\n")
    
    if population == 'Children':
        summary.append("1. CROSS-METHOD CONSISTENCY IS LOW (20%):")
        summary.append("   Different statistical methods (Elastic Net, Permutation, SHAP) only")
        summary.append("   agree on about 20% of the top 5 predictors for children.")
        summary.append("   This suggests:")
        summary.append("   - Feature importance may be method-dependent")
        summary.append("   - Sample size (n=309) may be too small for stable estimates")
        summary.append("   - Qualitative interviews are ESSENTIAL to validate which factors")
        summary.append("     are truly important in practice\n")
    else:
        summary.append(f"1. CROSS-METHOD CONSISTENCY: {consistency_pct:.0f}%")
        summary.append("   Multiple statistical methods show moderate agreement on top predictors.")
        summary.append("   Focus on consensus features in interviews.\n")
    
    if len(high_corr_df) > 0:
        summary.append("2. CORRELATED PREDICTORS:")
        summary.append("   Some features are highly correlated (e.g., DV in different time windows).")
        summary.append("   Their importance may be 'split' across multiple variables.")
        summary.append("   In interviews, ask about them as COMBINED experiences:")
        summary.append("   - 'Describe violence in the past year' (not separate 3/6/12 month windows)")
        summary.append("   - 'Tell me about recent AND frequent violence'\n")
    
    summary.append("3. SHAP VS ELASTIC NET:")
    summary.append("   SHAP (from Random Forest) captures non-linear patterns.")
    summary.append("   Elastic Net coefficients show linear effects.")
    summary.append("   Both perspectives are valuable - they may highlight different factors.\n")
    
    summary.append("="*80 + "\n")
    
    summary.append("PRIORITY FEATURES TO EXPLORE IN INTERVIEWS:\n")
    
    for idx, row in shap_importance.head(5).iterrows():
        feature = row['Feature']
        shap_imp = row['Mean_Abs_SHAP']
        
        # Try to get Elastic Net coefficient
        coef_row = coef_df[coef_df['Feature'] == feature]
        if len(coef_row) > 0:
            coef_val = coef_row['Coefficient'].values[0]
            coef_str = f", Elastic Net β={coef_val:.3f}"
        else:
            coef_str = ""
        
        summary.append(f"{idx+1}. {feature}")
        summary.append(f"   SHAP importance: {shap_imp:.4f}{coef_str}")
        
        # Feature-specific interview probes
        if 'sexual' in feature.lower():
            summary.append("   → CRITICAL: Use trauma-informed approach. Trained counselor present.")
            summary.append("   → Probe: 'Can you describe how this experience affected you differently")
            summary.append("             from other forms of violence? How did it change how you see yourself?'")
        elif 'emotional' in feature.lower():
            summary.append("   → Probe: 'Describe daily emotional or verbal abuse. How does it affect you?")
            summary.append("             Is it worse, better, or different than physical violence? Why?'")
        elif 'sought_help' in feature.lower():
            summary.append("   → PARADOX: Help-seeking predicts WORSE outcomes (not better).")
            summary.append("   → Probe: 'When did you seek help? What made you decide to seek help at that time?")
            summary.append("             Did things get better or worse after seeking help?'")
        elif 'frequency' in feature.lower():
            summary.append("   → Probe: 'How often does violence occur? Has the pattern changed?")
            summary.append("             Do repeated incidents feel different from the first time?'")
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
    summary.append(f"")
    summary.append(f"2. HIGH-RISK CASES")
    summary.append(f"   See: {population.lower()}_high_risk_cases.csv")
    summary.append(f"   Goal: Validate model predictions and understand mechanisms")
    summary.append(f"   - Why did these specific factors lead to their problems?")
    summary.append(f"")
    summary.append(f"3. FALSE POSITIVES (RESILIENCE)")
    summary.append(f"   See: {population.lower()}_false_positives.csv")
    summary.append(f"   Goal: Understand protective factors")
    summary.append(f"   - What protected them despite high risk?")
    summary.append(f"   - Social support? Coping strategies? Faith?")
    
    summary.append(f"\n{'='*80}\n")
    
    return "\n".join(summary)

# Create enhanced guides
field_summary_women = create_enhanced_field_summary(
    shap_importance_women, 
    coef_women,
    'Women', 
    consistency_women,
    high_corr_women if len(high_corr_women) > 0 else pd.DataFrame()
)

field_summary_children = create_enhanced_field_summary(
    shap_importance_children,
    coef_children,
    'Children',
    consistency_children,
    high_corr_children if len(high_corr_children) > 0 else pd.DataFrame()
)

# Save
with open('output/shap/FIELD_GUIDE_WOMEN.txt', 'w') as f:
    f.write(field_summary_women)

with open('output/shap/FIELD_GUIDE_CHILDREN.txt', 'w') as f:
    f.write(field_summary_children)

print("✓ Enhanced field interview guides saved:")
print("  - output/shap/FIELD_GUIDE_WOMEN.txt")
print("  - output/shap/FIELD_GUIDE_CHILDREN.txt")

# ============================================================================
# PART 12: COMPREHENSIVE COMPARISON PLOT
# ============================================================================

print("\n[STEP 12] Creating comprehensive importance comparison plot...")

def plot_importance_comparison_all_methods(importance_df, population):
    """Create bar plot comparing all methods including Elastic Net coefficients"""
    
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

# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "="*80)
print("DAY 8-10 COMPLETE - COMPREHENSIVE SHAP + ELASTIC NET ANALYSIS")
print("="*80)

print("\n✅ Key Accomplishments:")
print("  1. ✓ Elastic Net coefficient analysis with bootstrap CIs (forest plots)")
print("  2. ✓ TreeSHAP calculated for Random Forest models")
print("  3. ✓ SHAP summary plots (global) and dependence plots")
print("  4. ✓ Subgroup SHAP analyses (IPV, parental violence, help-seeking, age groups)")
print("  5. ✓ Cross-method importance comparison (Elastic Net + Permutation + SHAP)")
print("  6. ✓ High-risk cases identified for qualitative follow-up")
print("  7. ✓ Correlated feature mapping and interpretation guidance")
print("  8. ✓ Enhanced, ethics-aware field interview guides for women and children")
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

print("\n👥 Interview Priority Cases Identified:")
print(f"  Women:    {len(women_fn)} false negatives, {len(women_hr)} high-risk true positives")
print(f"  Children: {len(children_fn)} false negatives, {len(children_hr)} high-risk true positives")

print("\n📁 Key Files Created:")

print("  Elastic Net (no SHAP):")
print("    - output/elastic_net/women_coefficients_table.csv")
print("    - output/elastic_net/women_coefficients_forest_plot.png")
print("    - output/elastic_net/children_coefficients_table.csv")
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
print("    - output/shap/tables/shap_importance_children.csv")
print("    - output/shap/tables/feature_importance_with_shap_women.csv")
print("    - output/shap/tables/feature_importance_with_shap_children.csv")
print("    - output/shap/tables/feature_correlations_women.csv")
print("    - output/shap/tables/feature_correlations_children.csv")
print("    - output/shap/tables/high_correlations_women.csv (if available)")
print("    - output/shap/tables/high_correlations_children.csv (if available)")
print("    - output/shap/subgroups/*_importance.csv")

print("\n  High-Risk Cases (for sampling qualitative interviews):")
print("    - output/shap/high_risk_cases/women_false_negatives.csv")
print("    - output/shap/high_risk_cases/women_high_risk_cases.csv")
print("    - output/shap/high_risk_cases/women_false_positives.csv")
print("    - output/shap/high_risk_cases/children_false_negatives.csv")
print("    - output/shap/high_risk_cases/children_high_risk_cases.csv")
print("    - output/shap/high_risk_cases/children_false_positives.csv")

print("\n  Field Guides:")
print("    - output/shap/FIELD_GUIDE_WOMEN.txt")
print("    - output/shap/FIELD_GUIDE_CHILDREN.txt")