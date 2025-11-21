"""
ROHINGYA REFUGEE MENTAL HEALTH PREDICTION - DAY 2 (NEW WORK PLAN)
Multicollinearity Assessment with Base Features ONLY

Author: Rafi
Date: November 2025
Purpose: Assess multicollinearity in base features
         Expected: ALL VIF < 10 (most < 5)
         NO composite features means NO VIF = ∞

Work Plan Reference: Phase 1, Day 2
Key Achievement: Verify base features have acceptable multicollinearity
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant
import warnings
from datetime import datetime
from pathlib import Path

warnings.filterwarnings('ignore')

# Set display options
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
pd.set_option('display.max_colwidth', 100)

# Set plotting style
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10

# Create output directories
Path('output/multicollinearity').mkdir(parents=True, exist_ok=True)
Path('output/figures').mkdir(exist_ok=True)

print("="*80)
print("ROHINGYA REFUGEE MENTAL HEALTH PREDICTION - DAY 2")
print("Multicollinearity Assessment - Base Features ONLY")
print("="*80)
print(f"Processing started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

# ============================================================================
# PART 1: LOAD ML-READY DATA
# ============================================================================

print("\n[STEP 1] Loading ML-ready datasets...")

women_ml = pd.read_csv('output/women_wave1_ml_ready.csv')
children_ml = pd.read_csv('output/children_wave1_ml_ready.csv')

print(f"✓ Women dataset loaded: {women_ml.shape[0]} rows, {women_ml.shape[1]} columns")
print(f"✓ Children dataset loaded: {children_ml.shape[0]} rows, {children_ml.shape[1]} columns")

# Define base feature lists (as per Day 1)
base_features_women = [
    'dv_12months', 'dv_6months', 'dv_3months',
    'dv_physical', 'dv_emotional', 'dv_sexual', 'dv_economic',
    'dv_frequency',
    'perp_intimate_partner', 'perp_parent', 'perp_inlaw', 'perp_other_family', 'perp_other',
    'sought_help', 'help_barrier_stigma', 'help_barrier_fear', 'help_barrier_no_access',
    'Age', 'Household Size', 'duration_stay_months'
]

base_features_children = [
    'dv_12months', 'dv_6months', 'dv_3months',
    'dv_physical', 'dv_emotional', 'dv_sexual', 'dv_economic',
    'dv_frequency',
    'perp_intimate_partner', 'perp_parent', 'perp_inlaw', 'perp_other_family', 'perp_other',
    'sought_help', 'help_barrier_stigma', 'help_barrier_fear', 'help_barrier_no_access',
    'Age', 'gender_numeric'
]

print(f"\nWomen predictors: {len(base_features_women)} features")
print(f"Children predictors: {len(base_features_children)} features")

# Verify feature counts
assert len(base_features_women) == 20, f"Expected 20 women features, got {len(base_features_women)}"
assert len(base_features_children) == 19, f"Expected 19 children features, got {len(base_features_children)}"

print("✓ Feature count verification PASSED")

# ============================================================================
# PART 1.5: DROP CONSTANT FEATURES (ZERO VARIANCE)
# ============================================================================

print("\n[STEP 1.5] Detecting and removing constant features (zero variance)...")
print("Note: Features with zero variance (all same value) cannot be used in ML models")

def drop_constant_columns(df, features_list, dataset_name):
    """
    Identifies and removes features that have zero variance (only 1 unique value).
    These features provide no information and cause errors in correlation/VIF calculations.
    
    Returns:
        - Updated feature list without constant columns
        - List of dropped columns
    """
    # Check only the features in our list
    df_subset = df[features_list]
    
    # Find columns with 0 variance (only 1 unique value)
    constant_cols = []
    for col in df_subset.columns:
        n_unique = df_subset[col].nunique()
        if n_unique <= 1:
            constant_cols.append(col)
            unique_val = df_subset[col].unique()[0] if n_unique == 1 else None
            print(f"  ⚠️  {dataset_name}: '{col}' has only 1 unique value: {unique_val}")
    
    if constant_cols:
        print(f"\n  → Dropping {len(constant_cols)} constant features from {dataset_name}")
        # Return updated feature list without constant columns
        updated_features = [f for f in features_list if f not in constant_cols]
        return updated_features, constant_cols
    else:
        print(f"  ✓ {dataset_name}: No constant features found")
        return features_list, []

# Update feature lists by removing constant columns
base_features_women_updated, women_dropped = drop_constant_columns(
    women_ml, base_features_women, "Women"
)

base_features_children_updated, children_dropped = drop_constant_columns(
    children_ml, base_features_children, "Children"
)

# Update the feature lists
base_features_women = base_features_women_updated
base_features_children = base_features_children_updated

print(f"\n✓ Constant feature removal complete:")
print(f"  Women: {len(base_features_women)} features (dropped {len(women_dropped)})")
print(f"  Children: {len(base_features_children)} features (dropped {len(children_dropped)})")

if women_dropped or children_dropped:
    print(f"\n✓ Dropped features summary:")
    if women_dropped:
        print(f"  Women: {', '.join(women_dropped)}")
    if children_dropped:
        print(f"  Children: {', '.join(children_dropped)}")
    
    # Save dropped features to file for documentation
    dropped_features_df = pd.DataFrame({
        'Dataset': ['Women'] * len(women_dropped) + ['Children'] * len(children_dropped),
        'Feature': women_dropped + children_dropped,
        'Reason': ['Zero variance (all values identical)'] * (len(women_dropped) + len(children_dropped))
    })
    dropped_features_df.to_csv('output/multicollinearity/dropped_constant_features.csv', index=False)
    print(f"\n✓ Dropped features documented: output/multicollinearity/dropped_constant_features.csv")

# ============================================================================
# PART 2: SPEARMAN CORRELATION ANALYSIS
# ============================================================================

print("\n[STEP 2] Calculating Spearman correlation matrices...")
print("Note: Using Spearman (not Pearson) because data includes binary, ordinal, and continuous variables")

# Women correlations
print("\nCalculating Spearman correlations for women...")
women_X = women_ml[base_features_women]
women_corr = women_X.corr(method='spearman')

# Children correlations
print("Calculating Spearman correlations for children...")
children_X = children_ml[base_features_children]
children_corr = children_X.corr(method='spearman')

print(f"✓ Women correlation matrix: {women_corr.shape[0]}×{women_corr.shape[1]}")
print(f"✓ Children correlation matrix: {children_corr.shape[0]}×{children_corr.shape[1]}")

# Save correlation matrices
women_corr.to_csv('output/multicollinearity/correlation_matrix_women_base.csv')
children_corr.to_csv('output/multicollinearity/correlation_matrix_children_base.csv')

print("\n✓ Correlation matrices saved:")
print("  - output/multicollinearity/correlation_matrix_women_base.csv")
print("  - output/multicollinearity/correlation_matrix_children_base.csv")

# ============================================================================
# PART 3: IDENTIFY HIGH CORRELATIONS
# ============================================================================

print("\n[STEP 3] Identifying high correlations (|ρ| > 0.70)...")

def get_high_correlations(corr_matrix, threshold=0.70):
    """
    Extract feature pairs with |correlation| > threshold
    Excludes diagonal (self-correlation)
    """
    high_corr = []
    
    for i in range(len(corr_matrix.columns)):
        for j in range(i+1, len(corr_matrix.columns)):
            corr_val = corr_matrix.iloc[i, j]
            if abs(corr_val) > threshold:
                high_corr.append({
                    'Feature_1': corr_matrix.columns[i],
                    'Feature_2': corr_matrix.columns[j],
                    'Spearman_rho': corr_val
                })
    
    return pd.DataFrame(high_corr).sort_values('Spearman_rho', key=abs, ascending=False)

# Get high correlations
women_high_corr = get_high_correlations(women_corr, threshold=0.70)
children_high_corr = get_high_correlations(children_corr, threshold=0.70)

print(f"\n✓ Women: {len(women_high_corr)} feature pairs with |ρ| > 0.70")
print(f"✓ Children: {len(children_high_corr)} feature pairs with |ρ| > 0.70")

# Display top correlations
if len(women_high_corr) > 0:
    print(f"\nTop 10 highest correlations (Women):")
    print(women_high_corr.head(10))
else:
    print("\n✓ No correlations > 0.70 in women dataset")

if len(children_high_corr) > 0:
    print(f"\nTop 10 highest correlations (Children):")
    print(children_high_corr.head(10))
else:
    print("\n✓ No correlations > 0.70 in children dataset")

# Save high correlation reports
women_high_corr.to_csv('output/multicollinearity/high_correlations_women_base.csv', index=False)
children_high_corr.to_csv('output/multicollinearity/high_correlations_children_base.csv', index=False)

print("\n✓ High correlation reports saved")

# ============================================================================
# PART 4: VARIANCE INFLATION FACTOR (VIF) ANALYSIS
# ============================================================================

print("\n[STEP 4] Calculating Variance Inflation Factors (VIF)...")
print("Note: VIF > 10 indicates problematic multicollinearity")
print("      VIF > 5 indicates concerning multicollinearity")
print("      VIF < 5 is acceptable")

def calculate_vif(X):
    """
    Calculate VIF for each feature (with intercept).
    VIF is defined using regression WITH a constant term.
    
    VIF_i = 1 / (1 - R²_i) where R²_i comes from:
    X_i ~ β₀ + β₁X₁ + ... + β_pX_p (with intercept β₀)
    """
    vif_data = []
    
    # Clean data (safety - remove any inf/nan)
    X_clean = X.replace([np.inf, -np.inf], np.nan).dropna()
    
    # Add constant/intercept (CRITICAL for proper VIF calculation)
    X_const = add_constant(X_clean, has_constant='add')
    
    for col in X_clean.columns:  # Iterate over predictor columns only
        try:
            # Get index of this column in the X_const dataframe
            idx = X_const.columns.get_loc(col)
            vif_value = variance_inflation_factor(X_const.values, idx)
            
            # Determine status
            if np.isinf(vif_value):
                status = "Perfect Collinearity"
            elif vif_value > 10:
                status = "Severe"
            elif vif_value > 5:
                status = "Concerning"
            else:
                status = "Acceptable"
                
        except Exception as e:
            print(f"  ⚠️  Error calculating VIF for {col}: {e}")
            vif_value = np.nan
            status = "Error"
        
        vif_data.append({
            'Feature': col,
            'VIF': vif_value,
            'Status': status
        })
    
    return pd.DataFrame(vif_data).sort_values('VIF', ascending=False)

# Calculate VIF for women
print("\n" + "="*80)
print("VIF ANALYSIS - WOMEN (BASE FEATURES ONLY)")
print("="*80)

women_vif = calculate_vif(women_X)
print("\n" + women_vif.to_string(index=False))

# Count VIF categories
women_vif_inf = (women_vif['VIF'] == np.inf).sum()
women_vif_severe = ((women_vif['VIF'] > 10) & (women_vif['VIF'] != np.inf)).sum()
women_vif_concerning = ((women_vif['VIF'] > 5) & (women_vif['VIF'] <= 10)).sum()
women_vif_acceptable = (women_vif['VIF'] <= 5).sum()

print(f"\n✓ Women VIF Summary:")
print(f"  - VIF = ∞ (Perfect collinearity): {women_vif_inf}")
print(f"  - VIF > 10 (Severe): {women_vif_severe}")
print(f"  - 5 < VIF ≤ 10 (Concerning): {women_vif_concerning}")
print(f"  - VIF ≤ 5 (Acceptable): {women_vif_acceptable}")

# Calculate VIF for children
print("\n" + "="*80)
print("VIF ANALYSIS - CHILDREN (BASE FEATURES ONLY)")
print("="*80)

children_vif = calculate_vif(children_X)
print("\n" + children_vif.to_string(index=False))

# Count VIF categories
children_vif_inf = (children_vif['VIF'] == np.inf).sum()
children_vif_severe = ((children_vif['VIF'] > 10) & (children_vif['VIF'] != np.inf)).sum()
children_vif_concerning = ((children_vif['VIF'] > 5) & (children_vif['VIF'] <= 10)).sum()
children_vif_acceptable = (children_vif['VIF'] <= 5).sum()

print(f"\n✓ Children VIF Summary:")
print(f"  - VIF = ∞ (Perfect collinearity): {children_vif_inf}")
print(f"  - VIF > 10 (Severe): {children_vif_severe}")
print(f"  - 5 < VIF ≤ 10 (Concerning): {children_vif_concerning}")
print(f"  - VIF ≤ 5 (Acceptable): {children_vif_acceptable}")

# Save VIF results
women_vif.to_csv('output/multicollinearity/vif_table_women_base.csv', index=False)
children_vif.to_csv('output/multicollinearity/vif_table_children_base.csv', index=False)

print("\n✓ VIF tables saved:")
print("  - output/multicollinearity/vif_table_women_base.csv")
print("  - output/multicollinearity/vif_table_children_base.csv")

# ============================================================================
# PART 5: CRITICAL ASSESSMENT - COMPARE TO OLD VERSION
# ============================================================================

print("\n" + "="*80)
print("CRITICAL COMPARISON: BASE FEATURES vs OLD VERSION")
print("="*80)

print("\n📊 OLD VERSION (with composite features):")
print("  - Women: 11 features with VIF = ∞")
print("  - Children: 11 features with VIF = ∞")
print("  - Problem: Composite features were perfect linear combinations")

print(f"\n📊 NEW VERSION (base features only):")
print(f"  - Women: {women_vif_inf} features with VIF = ∞")
print(f"  - Children: {children_vif_inf} features with VIF = ∞")

if women_vif_inf == 0 and children_vif_inf == 0:
    print("\n✅ SUCCESS: All perfect collinearity issues ELIMINATED!")
    print("   Base features approach is working as expected!")
else:
    print("\n⚠️  WARNING: Unexpected perfect collinearity detected")
    print("   Review features with VIF = ∞")

# ============================================================================
# PART 6: VISUALIZATIONS
# ============================================================================

print("\n[STEP 6] Creating correlation heatmaps...")

# Figure 1: Women correlation heatmap
fig, ax = plt.subplots(figsize=(16, 14))

# Create mask for upper triangle
mask = np.triu(np.ones_like(women_corr, dtype=bool))

# Plot heatmap
sns.heatmap(women_corr, mask=mask, annot=False, cmap='RdBu_r', 
            center=0, vmin=-1, vmax=1, square=True, linewidths=0.5,
            cbar_kws={'label': 'Spearman Correlation'})

plt.title('Correlation Matrix - Women (Base Features Only)\nRohingya Refugee Study - Wave 1', 
          fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('output/figures/correlation_heatmap_women_base.png', dpi=300, bbox_inches='tight')
plt.close()

print("✓ Figure saved: output/figures/correlation_heatmap_women_base.png")

# Figure 2: Children correlation heatmap
fig, ax = plt.subplots(figsize=(16, 14))

# Create mask for upper triangle
mask = np.triu(np.ones_like(children_corr, dtype=bool))

# Plot heatmap
sns.heatmap(children_corr, mask=mask, annot=False, cmap='RdBu_r', 
            center=0, vmin=-1, vmax=1, square=True, linewidths=0.5,
            cbar_kws={'label': 'Spearman Correlation'})

plt.title('Correlation Matrix - Children (Base Features Only)\nRohingya Refugee Study - Wave 1', 
          fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('output/figures/correlation_heatmap_children_base.png', dpi=300, bbox_inches='tight')
plt.close()

print("✓ Figure saved: output/figures/correlation_heatmap_children_base.png")

# Figure 3: VIF comparison bar plot
fig, axes = plt.subplots(1, 2, figsize=(16, 8))

# Women VIF plot
women_vif_plot = women_vif[women_vif['VIF'] != np.inf].copy()
if len(women_vif_plot) > 0:
    colors = ['red' if x > 10 else 'orange' if x > 5 else 'green' 
              for x in women_vif_plot['VIF']]
    
    axes[0].barh(range(len(women_vif_plot)), women_vif_plot['VIF'], color=colors, alpha=0.7)
    axes[0].set_yticks(range(len(women_vif_plot)))
    axes[0].set_yticklabels(women_vif_plot['Feature'], fontsize=9)
    axes[0].axvline(x=5, color='orange', linestyle='--', linewidth=2, alpha=0.5, label='VIF=5 (Concerning)')
    axes[0].axvline(x=10, color='red', linestyle='--', linewidth=2, alpha=0.5, label='VIF=10 (Severe)')
    axes[0].set_xlabel('VIF Value', fontsize=12, fontweight='bold')
    axes[0].set_title(f'Women (n={len(women_ml)})', fontsize=13, fontweight='bold')
    axes[0].legend(fontsize=9)
    axes[0].grid(axis='x', alpha=0.3)
    axes[0].invert_yaxis()

# Children VIF plot
children_vif_plot = children_vif[children_vif['VIF'] != np.inf].copy()
if len(children_vif_plot) > 0:
    colors = ['red' if x > 10 else 'orange' if x > 5 else 'green' 
              for x in children_vif_plot['VIF']]
    
    axes[1].barh(range(len(children_vif_plot)), children_vif_plot['VIF'], color=colors, alpha=0.7)
    axes[1].set_yticks(range(len(children_vif_plot)))
    axes[1].set_yticklabels(children_vif_plot['Feature'], fontsize=9)
    axes[1].axvline(x=5, color='orange', linestyle='--', linewidth=2, alpha=0.5, label='VIF=5 (Concerning)')
    axes[1].axvline(x=10, color='red', linestyle='--', linewidth=2, alpha=0.5, label='VIF=10 (Severe)')
    axes[1].set_xlabel('VIF Value', fontsize=12, fontweight='bold')
    axes[1].set_title(f'Children (n={len(children_ml)})', fontsize=13, fontweight='bold')
    axes[1].legend(fontsize=9)
    axes[1].grid(axis='x', alpha=0.3)
    axes[1].invert_yaxis()

plt.suptitle('Variance Inflation Factors (VIF) - Base Features Only\nRohingya Refugee Study - Wave 1', 
             fontsize=14, fontweight='bold', y=1.00)
plt.tight_layout()
plt.savefig('output/figures/vif_comparison_base.png', dpi=300, bbox_inches='tight')
plt.close()

print("✓ Figure saved: output/figures/vif_comparison_base.png")

# ============================================================================
# PART 7: CREATE SUMMARY REPORT
# ============================================================================

print("\n[STEP 7] Creating summary report...")

summary_report = []

# Overall summary
summary_report.append("="*80)
summary_report.append("MULTICOLLINEARITY ASSESSMENT SUMMARY - BASE FEATURES ONLY")
summary_report.append("="*80)
summary_report.append(f"\nDate: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
summary_report.append(f"Study: Rohingya Refugee Mental Health Prediction - Wave 1")
summary_report.append(f"Analysis: Day 2 - Multicollinearity Assessment")

# Women summary
summary_report.append("\n" + "-"*80)
summary_report.append(f"WOMEN DATASET (n={len(women_ml)}, {len(base_features_women)} features)")
summary_report.append("-"*80)
if women_dropped:
    summary_report.append(f"\n⚠️  Constant features dropped (zero variance): {len(women_dropped)}")
    for feat in women_dropped:
        summary_report.append(f"     - {feat} (all zeros)")
summary_report.append(f"\nSpearman Correlations:")
summary_report.append(f"  - Feature pairs with |ρ| > 0.70: {len(women_high_corr)}")
summary_report.append(f"\nVariance Inflation Factors:")
summary_report.append(f"  - VIF = ∞ (Perfect collinearity): {women_vif_inf}")
summary_report.append(f"  - VIF > 10 (Severe): {women_vif_severe}")
summary_report.append(f"  - 5 < VIF ≤ 10 (Concerning): {women_vif_concerning}")
summary_report.append(f"  - VIF ≤ 5 (Acceptable): {women_vif_acceptable}")

if women_vif_severe > 0:
    severe_features = women_vif[women_vif['VIF'] > 10]['Feature'].tolist()
    summary_report.append(f"\n⚠️  Features with VIF > 10:")
    for feat in severe_features:
        vif_val = women_vif[women_vif['Feature'] == feat]['VIF'].values[0]
        summary_report.append(f"     - {feat}: VIF = {vif_val:.2f}")

# Children summary
summary_report.append("\n" + "-"*80)
summary_report.append(f"CHILDREN DATASET (n={len(children_ml)}, {len(base_features_children)} features)")
summary_report.append("-"*80)
if children_dropped:
    summary_report.append(f"\n⚠️  Constant features dropped (zero variance): {len(children_dropped)}")
    for feat in children_dropped:
        summary_report.append(f"     - {feat} (all zeros)")
summary_report.append(f"\nSpearman Correlations:")
summary_report.append(f"  - Feature pairs with |ρ| > 0.70: {len(children_high_corr)}")
summary_report.append(f"\nVariance Inflation Factors:")
summary_report.append(f"  - VIF = ∞ (Perfect collinearity): {children_vif_inf}")
summary_report.append(f"  - VIF > 10 (Severe): {children_vif_severe}")
summary_report.append(f"  - 5 < VIF ≤ 10 (Concerning): {children_vif_concerning}")
summary_report.append(f"  - VIF ≤ 5 (Acceptable): {children_vif_acceptable}")

if children_vif_severe > 0:
    severe_features = children_vif[children_vif['VIF'] > 10]['Feature'].tolist()
    summary_report.append(f"\n⚠️  Features with VIF > 10:")
    for feat in severe_features:
        vif_val = children_vif[children_vif['Feature'] == feat]['VIF'].values[0]
        summary_report.append(f"     - {feat}: VIF = {vif_val:.2f}")

# Comparison to old version
summary_report.append("\n" + "-"*80)
summary_report.append("COMPARISON TO OLD VERSION")
summary_report.append("-"*80)
summary_report.append("\nOLD VERSION (with composite features):")
summary_report.append("  - Women: 11 features with VIF = ∞")
summary_report.append("  - Children: 11 features with VIF = ∞")
summary_report.append("  - Issues: Composite features (recency_score, severity_score, type_count)")
summary_report.append("            were perfect linear combinations of base features")
summary_report.append("\nNEW VERSION (base features only):")
summary_report.append(f"  - Women: {women_vif_inf} features with VIF = ∞")
summary_report.append(f"  - Children: {children_vif_inf} features with VIF = ∞")

if women_vif_inf == 0 and children_vif_inf == 0:
    summary_report.append("\n✅ SUCCESS: All perfect collinearity issues eliminated!")
else:
    summary_report.append("\n⚠️  WARNING: Unexpected perfect collinearity detected")

# Recommendations
summary_report.append("\n" + "-"*80)
summary_report.append("RECOMMENDATIONS FOR ML MODELING")
summary_report.append("-"*80)

if women_vif_inf == 0 and children_vif_inf == 0:
    summary_report.append("\n✅ PROCEED with base features for ML models:")
    summary_report.append("  1. Elastic Net: Can handle remaining multicollinearity with regularization")
    summary_report.append("  2. Random Forest: Naturally handles correlated features")
    summary_report.append("  3. XGBoost/CatBoost: Tree-based models robust to multicollinearity")
    summary_report.append("  4. SHAP analysis: Will produce stable feature importance rankings")
else:
    summary_report.append("\n⚠️  REVIEW features with VIF = ∞ before proceeding")
    summary_report.append("  - Investigate source of perfect collinearity")
    summary_report.append("  - Consider removing one feature from each perfect pair")

summary_report.append("\n" + "="*80)

# Save summary report
summary_text = "\n".join(summary_report)
with open('output/multicollinearity/day2_summary_report.txt', 'w') as f:
    f.write(summary_text)

print("\n✓ Summary report saved: output/multicollinearity/day2_summary_report.txt")

# Print summary to console
print("\n" + summary_text)

# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "="*80)
print("DAY 2 COMPLETE - MULTICOLLINEARITY ASSESSMENT")
print("="*80)

print(f"\n✓ Datasets analyzed:")
print(f"  - Women:   {len(women_ml)} participants, {len(base_features_women)} features")
print(f"  - Children: {len(children_ml)} participants, {len(base_features_children)} features")

print(f"\n✓ Analyses completed:")
print(f"  1. Spearman correlation matrices")
print(f"  2. High correlation identification (|ρ| > 0.70)")
print(f"  3. Variance Inflation Factor (VIF) calculation")
print(f"  4. Comparison to old version with composite features")
print(f"  5. Visualization (correlation heatmaps, VIF plots)")

print(f"\n✓ Files created:")
file_num = 1
print(f"  {file_num}. output/multicollinearity/correlation_matrix_women_base.csv")
file_num += 1
print(f"  {file_num}. output/multicollinearity/correlation_matrix_children_base.csv")
file_num += 1
print(f"  {file_num}. output/multicollinearity/high_correlations_women_base.csv")
file_num += 1
print(f"  {file_num}. output/multicollinearity/high_correlations_children_base.csv")
file_num += 1
print(f"  {file_num}. output/multicollinearity/vif_table_women_base.csv")
file_num += 1
print(f"  {file_num}. output/multicollinearity/vif_table_children_base.csv")
file_num += 1
if women_dropped or children_dropped:
    print(f"  {file_num}. output/multicollinearity/dropped_constant_features.csv")
    file_num += 1
print(f"  {file_num}. output/multicollinearity/day2_summary_report.txt")
file_num += 1
print(f"  {file_num}. output/figures/correlation_heatmap_women_base.png")
file_num += 1
print(f"  {file_num}. output/figures/correlation_heatmap_children_base.png")
file_num += 1
print(f"  {file_num}. output/figures/vif_comparison_base.png")

print(f"\n✓ Key findings:")
if women_dropped or children_dropped:
    print(f"  - Constant features dropped: Women={len(women_dropped)}, Children={len(children_dropped)}")
print(f"  - Women: {women_vif_inf} features with VIF = ∞ (was 11 in old version)")
print(f"  - Children: {children_vif_inf} features with VIF = ∞ (was 11 in old version)")

if women_vif_inf == 0 and children_vif_inf == 0:
    print("\n✅ MAJOR SUCCESS: Base features approach eliminated all perfect collinearity!")
    print("   Ready to proceed with ML model training on Days 3-4")
else:
    print("\n⚠️  Review VIF = ∞ features before proceeding to Day 3")

print("\n✓ Next steps (Days 3-4):")
print("  → Train baseline ML models (Elastic Net, Random Forest, etc.)")
print("  → Calculate model performance metrics")
print("  → Run SHAP analysis for feature importance")
print("  → Lock models for external validation")

print("\n" + "="*80)
print(f"Processing completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*80)

print("\n✓ SUCCESS: Day 2 multicollinearity assessment complete!")
print("  Next step: Run Day 3-4 baseline model training")