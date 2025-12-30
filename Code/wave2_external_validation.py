"""
================================================================================
WAVE 2 EXTERNAL VALIDATION - APPLY LOCKED WAVE 1 MODELS
================================================================================
Purpose: External validation of locked Wave 1 models on independent Wave 2 cohort
Author: Research Team
Date: December 2025

CRITICAL: This script ONLY evaluates locked models - NO retraining allowed!

Inputs:
- output/locked_models/wave1_LOCKED_models_*.pkl (locked models from Wave 1)
- output/wave2/women_wave2_ml_ready.csv (Wave 2 validation cohort - women)
- output/wave2/children_wave2_ml_ready.csv (Wave 2 validation cohort - children)

Outputs:
- Validation metrics (AUC, sensitivity, specificity)
- Calibration assessment (Brier score, calibration curves)
- SHAP feature importance (temporal stability check)
- Comprehensive comparison plots
================================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import json
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple, List

# ML & metrics
from sklearn.metrics import (
    roc_auc_score, roc_curve, accuracy_score, precision_score,
    recall_score, f1_score, confusion_matrix,
    brier_score_loss, log_loss, classification_report
)
from sklearn.calibration import calibration_curve
import shap

warnings.filterwarnings('ignore')

# Plotting setup
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10

# Create output directories
output_dirs = [
    'output/wave2_validation',
    'output/wave2_validation/figures',
    'output/wave2_validation/tables',
    'output/wave2_validation/shap'
]
for dir_path in output_dirs:
    Path(dir_path).mkdir(parents=True, exist_ok=True)

print("=" * 80)
print("WAVE 2 EXTERNAL VALIDATION - LOCKED MODEL EVALUATION")
print("=" * 80)
print(f"Processing started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

# ============================================================================
# PART 1: LOAD LOCKED MODELS
# ============================================================================

print("[STEP 1] Loading locked Wave 1 models...")

# Find the locked model file
import glob
locked_files = glob.glob('output/locked_models/wave1_LOCKED_models_*.pkl')
if not locked_files:
    raise FileNotFoundError("❌ No locked model file found!")

locked_file = locked_files[0]  # Use most recent
print(f"  Loading: {locked_file}")

with open(locked_file, 'rb') as f:
    locked_package = pickle.load(f)

print("  ✓ Locked models loaded successfully")
print(f"  Lock date: {locked_package.get('metadata', {}).get('lock_date', 'Unknown')}")

# Extract components
primary_women = locked_package['primary_model']['women']
primary_children = locked_package['primary_model']['children']

# Extract models and metadata
model_women = primary_women['model']
scaler_women = primary_women['scaler']
features_women = primary_women['features']
wave1_perf_women = primary_women['performance']

model_children = primary_children['model']
scaler_children = primary_children['scaler']
features_children = primary_children['features']
wave1_perf_children = primary_children['performance']

print(f"\n  Women - {len(features_women)} features")
print(f"    Wave 1 Test AUC: {wave1_perf_women['test_auc']:.3f}")
print(f"  Children - {len(features_children)} features")
print(f"    Wave 1 Test AUC: {wave1_perf_children['test_auc']:.3f}")

# Load secondary models if needed
secondary_models = locked_package.get('secondary_models', {})

# ============================================================================
# PART 2: LOAD WAVE 2 DATA
# ============================================================================

print("\n[STEP 2] Loading Wave 2 validation data...")

women_wave2 = pd.read_csv('output/wave2/women_wave2_ml_ready.csv')
children_wave2 = pd.read_csv('output/wave2/children_wave2_ml_ready.csv')

print(f"  ✓ Women Wave 2: {len(women_wave2)} participants")
print(f"  ✓ Children Wave 2: {len(children_wave2)} participants")

# Verify column alignment
missing_women = set(features_women) - set(women_wave2.columns)
missing_children = set(features_children) - set(children_wave2.columns)

if missing_women:
    raise ValueError(f"❌ Missing features in women data: {missing_women}")
if missing_children:
    raise ValueError(f"❌ Missing features in children data: {missing_children}")

print("  ✓ All required features present in Wave 2 data")

# ============================================================================
# PART 3: PREPARE WAVE 2 DATA
# ============================================================================

print("\n[STEP 3] Preparing Wave 2 data for validation...")

# Extract features and outcomes
X_wave2_women = women_wave2[features_women]
y_wave2_women = women_wave2['any_mh_condition']

X_wave2_children = children_wave2[features_children]
y_wave2_children = children_wave2['any_mh_condition']

# Check for missing values
print(f"\n  Women:")
print(f"    Features shape: {X_wave2_women.shape}")
print(f"    Missing values: {X_wave2_women.isna().sum().sum()}")
print(f"    Outcome positive rate: {y_wave2_women.mean()*100:.1f}%")

print(f"\n  Children:")
print(f"    Features shape: {X_wave2_children.shape}")
print(f"    Missing values: {X_wave2_children.isna().sum().sum()}")
print(f"    Outcome positive rate: {y_wave2_children.mean()*100:.1f}%")

# Scale using Wave 1 scalers (NO refitting!)
X_wave2_women_scaled = scaler_women.transform(X_wave2_women)
X_wave2_children_scaled = scaler_children.transform(X_wave2_children)

print("\n  ✓ Data scaled using Wave 1 fitted scalers (NO refitting)")

# ============================================================================
# PART 4: GENERATE PREDICTIONS
# ============================================================================

print("\n[STEP 4] Generating predictions on Wave 2 data...")

# Predictions for women
y_pred_women = model_women.predict(X_wave2_women_scaled)
y_prob_women = model_women.predict_proba(X_wave2_women_scaled)[:, 1]

# Predictions for children
y_pred_children = model_children.predict(X_wave2_children_scaled)
y_prob_children = model_children.predict_proba(X_wave2_children_scaled)[:, 1]

print("  ✓ Predictions generated")

# ============================================================================
# PART 5: CALCULATE VALIDATION METRICS
# ============================================================================

print("\n[STEP 5] Calculating validation metrics...")

def calculate_comprehensive_metrics(y_true, y_pred, y_prob, population_name, wave1_auc):
    """Calculate comprehensive validation metrics"""
    
    # Basic metrics
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    
    metrics = {
        'Population': population_name,
        'N': len(y_true),
        'Prevalence_%': 100 * y_true.mean(),
        
        # Performance metrics
        'AUC': roc_auc_score(y_true, y_prob),
        'Wave1_AUC': wave1_auc,
        'AUC_Drop': wave1_auc - roc_auc_score(y_true, y_prob),
        
        'Accuracy': accuracy_score(y_true, y_pred),
        'Sensitivity': recall_score(y_true, y_pred),  # Same as recall
        'Specificity': tn / (tn + fp),
        'PPV': precision_score(y_true, y_pred),
        'NPV': tn / (tn + fn),
        'F1': f1_score(y_true, y_pred),
        
        # Calibration
        'Brier_Score': brier_score_loss(y_true, y_prob),
        'Log_Loss': log_loss(y_true, y_prob),
        
        # Confusion matrix
        'TP': int(tp),
        'TN': int(tn),
        'FP': int(fp),
        'FN': int(fn)
    }
    
    return metrics

# Women metrics
metrics_women = calculate_comprehensive_metrics(
    y_wave2_women, y_pred_women, y_prob_women,
    'Women', wave1_perf_women['test_auc']
)

# Children metrics
metrics_children = calculate_comprehensive_metrics(
    y_wave2_children, y_pred_children, y_prob_children,
    'Children', wave1_perf_children['test_auc']
)

# Create summary DataFrame
validation_summary = pd.DataFrame([metrics_women, metrics_children])

print("\n" + "=" * 80)
print("VALIDATION RESULTS SUMMARY")
print("=" * 80)
print(validation_summary[['Population', 'N', 'Prevalence_%', 'AUC', 'Wave1_AUC', 
                          'AUC_Drop', 'Sensitivity', 'Specificity']].to_string(index=False))

# Assess validation quality
print("\n" + "=" * 80)
print("VALIDATION QUALITY ASSESSMENT")
print("=" * 80)
for pop in ['Women', 'Children']:
    metrics = metrics_women if pop == 'Women' else metrics_children
    auc_drop = metrics['AUC_Drop']
    
    if auc_drop < 0.05:
        status = "✅ EXCELLENT - Strong external validation"
    elif auc_drop < 0.10:
        status = "✓ GOOD - Moderate external validation"
    elif auc_drop < 0.15:
        status = "⚠️  ACCEPTABLE - Some performance degradation"
    else:
        status = "❌ POOR - Substantial performance drop"
    
    print(f"\n{pop}:")
    print(f"  AUC Drop: {auc_drop:.3f}")
    print(f"  Status: {status}")

# Save metrics
validation_summary.to_csv('output/wave2_validation/tables/validation_metrics.csv', index=False)
print("\n✓ Metrics saved: output/wave2_validation/tables/validation_metrics.csv")

# ============================================================================
# PART 6: ROC CURVE COMPARISON
# ============================================================================

print("\n[STEP 6] Creating ROC curve comparison plots...")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Women ROC
fpr_w, tpr_w, _ = roc_curve(y_wave2_women, y_prob_women)
axes[0].plot(fpr_w, tpr_w, linewidth=2, label=f'Wave 2 (AUC={metrics_women["AUC"]:.3f})')
axes[0].plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.3)
axes[0].axhline(wave1_perf_women['test_auc'], color='blue', linestyle=':', 
                label=f'Wave 1 (AUC={wave1_perf_women["test_auc"]:.3f})', alpha=0.5)
axes[0].set_xlabel('False Positive Rate (1 - Specificity)')
axes[0].set_ylabel('True Positive Rate (Sensitivity)')
axes[0].set_title(f'Women (n={len(y_wave2_women)})\nAUC Drop: {metrics_women["AUC_Drop"]:.3f}')
axes[0].legend(loc='lower right')
axes[0].grid(True, alpha=0.3)

# Children ROC
fpr_c, tpr_c, _ = roc_curve(y_wave2_children, y_prob_children)
axes[1].plot(fpr_c, tpr_c, linewidth=2, label=f'Wave 2 (AUC={metrics_children["AUC"]:.3f})')
axes[1].plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.3)
axes[1].axhline(wave1_perf_children['test_auc'], color='blue', linestyle=':', 
                label=f'Wave 1 (AUC={wave1_perf_children["test_auc"]:.3f})', alpha=0.5)
axes[1].set_xlabel('False Positive Rate (1 - Specificity)')
axes[1].set_ylabel('True Positive Rate (Sensitivity)')
axes[1].set_title(f'Children (n={len(y_wave2_children)})\nAUC Drop: {metrics_children["AUC_Drop"]:.3f}')
axes[1].legend(loc='lower right')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('output/wave2_validation/figures/roc_comparison.png', dpi=300, bbox_inches='tight')
plt.close()
print("  ✓ ROC curves saved")

# ============================================================================
# PART 7: CALIBRATION CURVES
# ============================================================================

print("\n[STEP 7] Creating calibration curves...")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Women calibration
prob_true_w, prob_pred_w = calibration_curve(y_wave2_women, y_prob_women, n_bins=10)
axes[0].plot(prob_pred_w, prob_true_w, marker='o', linewidth=2, label='Wave 2 Model')
axes[0].plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.3, label='Perfect Calibration')
axes[0].set_xlabel('Predicted Probability')
axes[0].set_ylabel('Observed Frequency')
axes[0].set_title(f'Women Calibration\nBrier Score: {metrics_women["Brier_Score"]:.3f}')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Children calibration
prob_true_c, prob_pred_c = calibration_curve(y_wave2_children, y_prob_children, n_bins=10)
axes[1].plot(prob_pred_c, prob_true_c, marker='o', linewidth=2, label='Wave 2 Model')
axes[1].plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.3, label='Perfect Calibration')
axes[1].set_xlabel('Predicted Probability')
axes[1].set_ylabel('Observed Frequency')
axes[1].set_title(f'Children Calibration\nBrier Score: {metrics_children["Brier_Score"]:.3f}')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('output/wave2_validation/figures/calibration_curves.png', dpi=300, bbox_inches='tight')
plt.close()
print("  ✓ Calibration curves saved")

# ============================================================================
# PART 8: SHAP ANALYSIS - TEMPORAL STABILITY
# ============================================================================

print("\n[STEP 8] Computing SHAP values for temporal stability analysis...")
print("  Note: This may take several minutes...")

def compute_shap_values(model, X_scaled, feature_names, population_name):
    """Compute SHAP values and create summary"""
    
    # Create SHAP explainer
    explainer = shap.LinearExplainer(model, X_scaled)
    shap_values = explainer.shap_values(X_scaled)
    
    # Calculate mean absolute SHAP values
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    
    # Create importance DataFrame
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Mean_|SHAP|': mean_abs_shap,
        'Population': population_name,
        'Wave': 'Wave2'
    }).sort_values('Mean_|SHAP|', ascending=False)
    
    return shap_values, importance_df, explainer

# Women SHAP
shap_values_women, importance_women, explainer_women = compute_shap_values(
    model_women, X_wave2_women_scaled, features_women, 'Women'
)

# Children SHAP
shap_values_children, importance_children, explainer_children = compute_shap_values(
    model_children, X_wave2_children_scaled, features_children, 'Children'
)

print("  ✓ SHAP values computed")

# Save SHAP importance
importance_women.to_csv('output/wave2_validation/shap/shap_importance_women_wave2.csv', index=False)
importance_children.to_csv('output/wave2_validation/shap/shap_importance_children_wave2.csv', index=False)

print("\n  Top 5 Features (Women - Wave 2):")
print(importance_women.head(5)[['Feature', 'Mean_|SHAP|']].to_string(index=False))

print("\n  Top 5 Features (Children - Wave 2):")
print(importance_children.head(5)[['Feature', 'Mean_|SHAP|']].to_string(index=False))

# ============================================================================
# PART 9: SHAP SUMMARY PLOTS
# ============================================================================

print("\n[STEP 9] Creating SHAP summary plots...")

# Women SHAP plot
plt.figure(figsize=(10, 8))
shap.summary_plot(shap_values_women, X_wave2_women_scaled, 
                  feature_names=features_women, show=False, max_display=15)
plt.title('Women - Wave 2 Feature Importance (SHAP)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('output/wave2_validation/shap/shap_summary_women.png', dpi=300, bbox_inches='tight')
plt.close()

# Children SHAP plot
plt.figure(figsize=(10, 8))
shap.summary_plot(shap_values_children, X_wave2_children_scaled,
                  feature_names=features_children, show=False, max_display=15)
plt.title('Children - Wave 2 Feature Importance (SHAP)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('output/wave2_validation/shap/shap_summary_children.png', dpi=300, bbox_inches='tight')
plt.close()

print("  ✓ SHAP plots saved")

# ============================================================================
# PART 10: COMPARE WITH WAVE 1 SHAP (IF AVAILABLE)
# ============================================================================

print("\n[STEP 10] Comparing Wave 1 vs Wave 2 feature importance...")

try:
    # Try to load Wave 1 SHAP importance
    wave1_importance_women = pd.read_csv('output/shap/tables/feature_importance_comparison_women.csv')
    wave1_importance_children = pd.read_csv('output/shap/tables/feature_importance_comparison_children.csv')
    
    # Check what columns are available
    print(f"  Wave 1 SHAP columns found: {list(wave1_importance_women.columns)[:5]}...")
    
    # The comparison file has model names as columns (Elastic_Net, Random_Forest, etc.)
    # Extract Elastic Net column if it exists
    if 'Elastic_Net' in wave1_importance_women.columns:
        wave1_women_en = wave1_importance_women[['Feature', 'Elastic_Net']].copy()
        wave1_women_en = wave1_women_en.rename(columns={'Elastic_Net': 'Mean_|SHAP|'})
        wave1_children_en = wave1_importance_children[['Feature', 'Elastic_Net']].copy()
        wave1_children_en = wave1_children_en.rename(columns={'Elastic_Net': 'Mean_|SHAP|'})
    elif 'Mean_Importance' in wave1_importance_women.columns:
        # Use consensus importance if available
        wave1_women_en = wave1_importance_women[['Feature', 'Mean_Importance']].copy()
        wave1_women_en = wave1_women_en.rename(columns={'Mean_Importance': 'Mean_|SHAP|'})
        wave1_children_en = wave1_importance_children[['Feature', 'Mean_Importance']].copy()
        wave1_children_en = wave1_children_en.rename(columns={'Mean_Importance': 'Mean_|SHAP|'})
    else:
        raise ValueError("Cannot find Elastic_Net or Mean_Importance column in Wave 1 SHAP files")
    
    wave1_women_en['Wave'] = 'Wave1'
    wave1_children_en['Wave'] = 'Wave1'
    
    # Combine with Wave 2
    comparison_women = pd.concat([
        wave1_women_en,
        importance_women[['Feature', 'Mean_|SHAP|', 'Wave']]
    ], ignore_index=True)
    
    comparison_children = pd.concat([
        wave1_children_en,
        importance_children[['Feature', 'Mean_|SHAP|', 'Wave']]
    ], ignore_index=True)
    
    # Save comparison
    comparison_women.to_csv('output/wave2_validation/shap/shap_temporal_stability_women.csv', index=False)
    comparison_children.to_csv('output/wave2_validation/shap/shap_temporal_stability_children.csv', index=False)
    
    print("  ✓ Temporal stability comparison created")
    
    # Create correlation plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Women correlation
    wave1_vals_w = wave1_women_en.set_index('Feature')['Mean_|SHAP|']
    wave2_vals_w = importance_women.set_index('Feature')['Mean_|SHAP|']
    common_features_w = list(set(wave1_vals_w.index) & set(wave2_vals_w.index))
    
    axes[0].scatter(wave1_vals_w[common_features_w], wave2_vals_w[common_features_w], alpha=0.6, s=100)
    axes[0].plot([0, wave1_vals_w.max()], [0, wave1_vals_w.max()], 'r--', alpha=0.3)
    axes[0].set_xlabel('Wave 1 Mean |SHAP|')
    axes[0].set_ylabel('Wave 2 Mean |SHAP|')
    axes[0].set_title('Women - Feature Importance Stability')
    axes[0].grid(True, alpha=0.3)
    
    # Add correlation coefficient
    corr_w = np.corrcoef(wave1_vals_w[common_features_w], wave2_vals_w[common_features_w])[0, 1]
    axes[0].text(0.05, 0.95, f'r = {corr_w:.3f}', transform=axes[0].transAxes, 
                 fontsize=12, verticalalignment='top',
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # Children correlation
    wave1_vals_c = wave1_children_en.set_index('Feature')['Mean_|SHAP|']
    wave2_vals_c = importance_children.set_index('Feature')['Mean_|SHAP|']
    common_features_c = list(set(wave1_vals_c.index) & set(wave2_vals_c.index))
    
    axes[1].scatter(wave1_vals_c[common_features_c], wave2_vals_c[common_features_c], alpha=0.6, s=100)
    axes[1].plot([0, wave1_vals_c.max()], [0, wave1_vals_c.max()], 'r--', alpha=0.3)
    axes[1].set_xlabel('Wave 1 Mean |SHAP|')
    axes[1].set_ylabel('Wave 2 Mean |SHAP|')
    axes[1].set_title('Children - Feature Importance Stability')
    axes[1].grid(True, alpha=0.3)
    
    corr_c = np.corrcoef(wave1_vals_c[common_features_c], wave2_vals_c[common_features_c])[0, 1]
    axes[1].text(0.05, 0.95, f'r = {corr_c:.3f}', transform=axes[1].transAxes,
                 fontsize=12, verticalalignment='top',
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig('output/wave2_validation/shap/temporal_stability_correlation.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"  Women feature importance correlation: r = {corr_w:.3f}")
    print(f"  Children feature importance correlation: r = {corr_c:.3f}")
    
except FileNotFoundError:
    print("  ⚠️  Wave 1 SHAP data not found - skipping temporal comparison")
    print("     (This is normal if you haven't run Wave 1 SHAP analysis)")
except (KeyError, IndexError) as e:
    print(f"  ⚠️  Wave 1 SHAP file format incompatible - skipping temporal comparison")
    print(f"     Error: {e}")
except Exception as e:
    print(f"  ⚠️  Error loading Wave 1 SHAP data - skipping temporal comparison")
    print(f"     Error: {e}")

# ============================================================================
# PART 11: GENERATE COMPREHENSIVE REPORT
# ============================================================================

print("\n[STEP 11] Generating comprehensive validation report...")

report = f"""
================================================================================
WAVE 2 EXTERNAL VALIDATION REPORT
================================================================================
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

EXECUTIVE SUMMARY
================================================================================

Wave 1 (Development) Performance:
  Women:   AUC = {wave1_perf_women['test_auc']:.3f}
  Children: AUC = {wave1_perf_children['test_auc']:.3f}

Wave 2 (Validation) Performance:
  Women:   AUC = {metrics_women['AUC']:.3f} (Drop: {metrics_women['AUC_Drop']:.3f})
  Children: AUC = {metrics_children['AUC']:.3f} (Drop: {metrics_children['AUC_Drop']:.3f})

Validation Quality:
  Women:   {"✅ EXCELLENT" if metrics_women['AUC_Drop'] < 0.05 else "✓ GOOD" if metrics_women['AUC_Drop'] < 0.10 else "⚠️  ACCEPTABLE" if metrics_women['AUC_Drop'] < 0.15 else "❌ POOR"}
  Children: {"✅ EXCELLENT" if metrics_children['AUC_Drop'] < 0.05 else "✓ GOOD" if metrics_children['AUC_Drop'] < 0.10 else "⚠️  ACCEPTABLE" if metrics_children['AUC_Drop'] < 0.15 else "❌ POOR"}

DETAILED RESULTS
================================================================================

WOMEN (n={metrics_women['N']})
------------
Mental Health Prevalence: {metrics_women['Prevalence_%']:.1f}%

Discrimination:
  AUC:              {metrics_women['AUC']:.3f}
  Sensitivity:      {metrics_women['Sensitivity']:.3f}
  Specificity:      {metrics_women['Specificity']:.3f}
  PPV:              {metrics_women['PPV']:.3f}
  NPV:              {metrics_women['NPV']:.3f}

Calibration:
  Brier Score:      {metrics_women['Brier_Score']:.3f}
  Log Loss:         {metrics_women['Log_Loss']:.3f}

Confusion Matrix:
  True Positives:   {metrics_women['TP']}
  True Negatives:   {metrics_women['TN']}
  False Positives:  {metrics_women['FP']}
  False Negatives:  {metrics_women['FN']}

CHILDREN (n={metrics_children['N']})
------------
Mental Health Prevalence: {metrics_children['Prevalence_%']:.1f}%

Discrimination:
  AUC:              {metrics_children['AUC']:.3f}
  Sensitivity:      {metrics_children['Sensitivity']:.3f}
  Specificity:      {metrics_children['Specificity']:.3f}
  PPV:              {metrics_children['PPV']:.3f}
  NPV:              {metrics_children['NPV']:.3f}

Calibration:
  Brier Score:      {metrics_children['Brier_Score']:.3f}
  Log Loss:         {metrics_children['Log_Loss']:.3f}

Confusion Matrix:
  True Positives:   {metrics_children['TP']}
  True Negatives:   {metrics_children['TN']}
  False Positives:  {metrics_children['FP']}
  False Negatives:  {metrics_children['FN']}

INTERPRETATION
================================================================================

External validation demonstrates {'strong' if min(metrics_women['AUC_Drop'], metrics_children['AUC_Drop']) < 0.05 else 'moderate' if min(metrics_women['AUC_Drop'], metrics_children['AUC_Drop']) < 0.10 else 'acceptable'} model transportability to 
independent cohort from different camp locations.

{'Performance degradation is minimal, supporting the robustness of DV-based screening.' if min(metrics_women['AUC_Drop'], metrics_children['AUC_Drop']) < 0.05 else 'Some performance degradation observed, but models maintain clinical utility.' if min(metrics_women['AUC_Drop'], metrics_children['AUC_Drop']) < 0.10 else 'Notable performance drop warrants investigation of population differences.'}

FILES GENERATED
================================================================================
Tables:
  - validation_metrics.csv

Figures:
  - roc_comparison.png
  - calibration_curves.png

SHAP Analysis:
  - shap_importance_women_wave2.csv
  - shap_importance_children_wave2.csv
  - shap_summary_women.png
  - shap_summary_children.png
  - shap_temporal_stability_women.csv (if Wave 1 data available)
  - shap_temporal_stability_children.csv (if Wave 1 data available)
  - temporal_stability_correlation.png (if Wave 1 data available)

================================================================================
END OF VALIDATION REPORT
================================================================================
"""

with open('output/wave2_validation/VALIDATION_REPORT.txt', 'w') as f:
    f.write(report)

print("  ✓ Report saved: output/wave2_validation/VALIDATION_REPORT.txt")

# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "=" * 80)
print("WAVE 2 EXTERNAL VALIDATION COMPLETE")
print("=" * 80)
print(f"\nProcessing completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("\n✓ ALL OUTPUTS SAVED TO: output/wave2_validation/")
print("\nNext steps:")
print("  1. Review validation metrics and plots")
print("  2. Run enhancement analysis with new Wave 2 features")
print("  3. Prepare manuscript tables and figures")
print("=" * 80)