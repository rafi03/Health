#!/usr/bin/env python3
"""
================================================================================
WAVE 2 EXTERNAL VALIDATION - ALL 6 LOCKED MODELS
================================================================================
Applies ALL SIX locked Wave 1 models to Wave 2 data:
1. Elastic_Net (primary model)
2. Random_Forest
3. XGBoost  
4. CatBoost
5. SVM (Support Vector Machine)
6. GBM (Gradient Boosting Machine)

This validates model generalizability using pre-locked models on independent data.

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
from sklearn.metrics import (
    roc_auc_score, roc_curve, accuracy_score, recall_score,
    confusion_matrix, classification_report, brier_score_loss
)
from sklearn.calibration import calibration_curve
import warnings
warnings.filterwarnings('ignore')

# Plotting style
sns.set_style('whitegrid')
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.bbox'] = 'tight'

print("=" * 80)
print("WAVE 2 EXTERNAL VALIDATION - ALL 6 LOCKED MODELS")
print("=" * 80)
print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")


# ============================================================================
# CONFIGURATION
# ============================================================================

# Input paths
LOCKED_MODELS_FILE = 'output/locked_models/wave1_LOCKED_models_2025-11-22.pkl'
WOMEN_DATA = 'output/wave2/women_wave2_base.csv'
CHILDREN_DATA = 'output/wave2/children_wave2_base.csv'

# Output directory
OUTPUT_DIR = Path('output/wave2_validation')
TABLES_DIR = OUTPUT_DIR / 'tables'
FIGURES_DIR = OUTPUT_DIR / 'figures'

# Create directories
for dir_path in [OUTPUT_DIR, TABLES_DIR, FIGURES_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# All 6 model names
MODEL_NAMES = ['Elastic_Net', 'Random_Forest', 'XGBoost', 'CatBoost', 'SVM', 'GBM']


# ============================================================================
# STEP 1: LOAD LOCKED MODELS
# ============================================================================

print("[STEP 1] Loading locked Wave 1 models...")
print(f"  Loading: {LOCKED_MODELS_FILE}")

try:
    with open(LOCKED_MODELS_FILE, 'rb') as f:
        locked_models = pickle.load(f)
    
    print("  ✓ Locked models loaded successfully")
    
    # Extract lock date
    lock_date = Path(LOCKED_MODELS_FILE).stem.split('_')[-1]
    print(f"  Lock date: {lock_date}")
    
except FileNotFoundError:
    print(f"\n❌ ERROR: Locked models file not found!")
    print(f"  Expected: {LOCKED_MODELS_FILE}")
    print(f"\n  Please ensure Wave 1 models have been locked.")
    exit(1)

# Extract models and specifications
print("\n  Extracting models...")

# Primary model (Elastic Net)
women_models = {'Elastic_Net': locked_models['primary_model']['women']['model']}
children_models = {'Elastic_Net': locked_models['primary_model']['children']['model']}

# Scalers (same for all models)
scaler_women = locked_models['primary_model']['women']['scaler']
scaler_children = locked_models['primary_model']['children']['scaler']

# Features
features_women = locked_models['feature_specifications']['women']['features']
features_children = locked_models['feature_specifications']['children']['features']

# Secondary models (including SVM and GBM!)
for model_name in ['Random_Forest', 'XGBoost', 'CatBoost', 'SVM', 'GBM']:
    women_models[model_name] = locked_models['secondary_models'][model_name]['women']['model']
    children_models[model_name] = locked_models['secondary_models'][model_name]['children']['model']

print(f"\n  Models extracted:")
for i, model_name in enumerate(MODEL_NAMES, 1):
    print(f"    {i}. {model_name}")

# Get Wave 1 performance (where available)
wave1_performance = {}
for model_name in ['Elastic_Net', 'Random_Forest', 'XGBoost', 'CatBoost']:
    if model_name == 'Elastic_Net':
        wave1_performance[model_name] = {
            'women': locked_models['primary_model']['women']['performance']['test_auc'],
            'children': locked_models['primary_model']['children']['performance']['test_auc']
        }
    else:
        wave1_performance[model_name] = {
            'women': locked_models['secondary_models'][model_name]['women']['performance']['test_auc'],
            'children': locked_models['secondary_models'][model_name]['children']['performance']['test_auc']
        }

# SVM and GBM don't have stored performance, will be marked as N/A
wave1_performance['SVM'] = {'women': np.nan, 'children': np.nan}
wave1_performance['GBM'] = {'women': np.nan, 'children': np.nan}

print(f"\n  Women - {len(features_women)} features")
if 'Elastic_Net' in wave1_performance:
    print(f"    Wave 1 Test AUC: {wave1_performance['Elastic_Net']['women']:.3f}")

print(f"\n  Children - {len(features_children)} features")
if 'Elastic_Net' in wave1_performance:
    print(f"    Wave 1 Test AUC: {wave1_performance['Elastic_Net']['children']:.3f}")


# ============================================================================
# STEP 2: LOAD WAVE 2 VALIDATION DATA
# ============================================================================

print("\n[STEP 2] Loading Wave 2 validation data...")

try:
    women_wave2 = pd.read_csv(WOMEN_DATA)
    children_wave2 = pd.read_csv(CHILDREN_DATA)
    
    print(f"  ✓ Women Wave 2: {len(women_wave2)} participants")
    print(f"  ✓ Children Wave 2: {len(children_wave2)} participants")
    
except FileNotFoundError as e:
    print(f"\n❌ ERROR: Could not find Wave 2 data files")
    print(f"  Expected:")
    print(f"    - {WOMEN_DATA}")
    print(f"    - {CHILDREN_DATA}")
    print(f"\n  Please run wave2_preprocessing_COMPLETE.py first!")
    exit(1)

# Verify features match
women_missing = set(features_women) - set(women_wave2.columns)
children_missing = set(features_children) - set(children_wave2.columns)

if women_missing or children_missing:
    print(f"\n❌ ERROR: Feature mismatch!")
    if women_missing:
        print(f"  Women missing: {women_missing}")
    if children_missing:
        print(f"  Children missing: {children_missing}")
    exit(1)

print("  ✓ All required features present in Wave 2 data")


# ============================================================================
# STEP 3: PREPARE WAVE 2 DATA
# ============================================================================

print("\n[STEP 3] Preparing Wave 2 data for validation...")

# Extract features and outcomes
X_women_wave2 = women_wave2[features_women].values
y_women_wave2 = women_wave2['any_mh_condition'].values

X_children_wave2 = children_wave2[features_children].values
y_children_wave2 = children_wave2['any_mh_condition'].values

print(f"\n  Women:")
print(f"    Features shape: {X_women_wave2.shape}")
print(f"    Missing values: {np.isnan(X_women_wave2).sum()}")
print(f"    Outcome positive rate: {y_women_wave2.mean():.1%}")

print(f"\n  Children:")
print(f"    Features shape: {X_children_wave2.shape}")
print(f"    Missing values: {np.isnan(X_children_wave2).sum()}")
print(f"    Outcome positive rate: {y_children_wave2.mean():.1%}")

# CRITICAL: Apply Wave 1 scalers (NO REFITTING!)
X_women_wave2_scaled = scaler_women.transform(X_women_wave2)
X_children_wave2_scaled = scaler_children.transform(X_children_wave2)

print(f"\n  ✓ Data scaled using Wave 1 fitted scalers (NO refitting)")


# ============================================================================
# STEP 4: GENERATE PREDICTIONS
# ============================================================================

print("\n[STEP 4] Generating predictions on Wave 2 data...")

predictions = {
    'women': {},
    'children': {}
}

# Women predictions
for model_name in MODEL_NAMES:
    model = women_models[model_name]
    try:
        y_pred_proba = model.predict_proba(X_women_wave2_scaled)[:, 1]
        predictions['women'][model_name] = y_pred_proba
    except Exception as e:
        print(f"  ⚠️  Warning: Could not get predictions from {model_name} (women): {e}")
        predictions['women'][model_name] = None

# Children predictions
for model_name in MODEL_NAMES:
    model = children_models[model_name]
    try:
        y_pred_proba = model.predict_proba(X_children_wave2_scaled)[:, 1]
        predictions['children'][model_name] = y_pred_proba
    except Exception as e:
        print(f"  ⚠️  Warning: Could not get predictions from {model_name} (children): {e}")
        predictions['children'][model_name] = None

print("  ✓ Predictions generated")


# ============================================================================
# STEP 5: CALCULATE VALIDATION METRICS
# ============================================================================

print("\n[STEP 5] Calculating validation metrics...")

validation_results = []

for population, y_true in [('Women', y_women_wave2), ('Children', y_children_wave2)]:
    pop_key = population.lower()
    
    for model_name in MODEL_NAMES:
        y_pred = predictions[pop_key][model_name]
        
        if y_pred is None:
            continue
        
        # Calculate metrics
        auc = roc_auc_score(y_true, y_pred)
        y_pred_binary = (y_pred >= 0.5).astype(int)
        
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred_binary).ravel()
        sensitivity = recall_score(y_true, y_pred_binary)
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        accuracy = accuracy_score(y_true, y_pred_binary)
        brier = brier_score_loss(y_true, y_pred)
        
        # Get Wave 1 AUC
        wave1_auc = wave1_performance[model_name][pop_key]
        auc_drop = wave1_auc - auc if not np.isnan(wave1_auc) else np.nan
        
        validation_results.append({
            'Population': population,
            'Model': model_name,
            'N': len(y_true),
            'Prevalence_%': y_true.mean() * 100,
            'Wave2_AUC': auc,
            'Wave1_AUC': wave1_auc,
            'AUC_Drop': auc_drop,
            'Sensitivity': sensitivity,
            'Specificity': specificity,
            'Accuracy': accuracy,
            'Brier_Score': brier,
            'TP': int(tp),
            'TN': int(tn),
            'FP': int(fp),
            'FN': int(fn)
        })

# Create results DataFrame
results_df = pd.DataFrame(validation_results)

# Summary for display
summary_df = results_df[[
    'Population', 'Model', 'N', 'Prevalence_%', 'Wave2_AUC', 
    'Wave1_AUC', 'AUC_Drop', 'Sensitivity', 'Specificity'
]].copy()

print("\n" + "=" * 80)
print("VALIDATION RESULTS SUMMARY")
print("=" * 80)
print(summary_df.to_string(index=False))


# ============================================================================
# STEP 6: ASSESS VALIDATION QUALITY
# ============================================================================

print("\n" + "=" * 80)
print("VALIDATION QUALITY ASSESSMENT")
print("=" * 80)

for population in ['Women', 'Children']:
    pop_df = results_df[results_df['Population'] == population]
    
    print(f"\n{population}:")
    
    for _, row in pop_df.iterrows():
        model = row['Model']
        auc_drop = row['AUC_Drop']
        
        if np.isnan(auc_drop):
            status = "⚠️  NO WAVE1 DATA - Cannot assess"
        elif auc_drop < 0.05:
            status = "✅ EXCELLENT - Strong external validation"
        elif auc_drop < 0.10:
            status = "✓ GOOD - Moderate external validation"
        elif auc_drop < 0.15:
            status = "⚠️  FAIR - Some degradation"
        else:
            status = "❌ POOR - Substantial degradation"
        
        print(f"  {model}:")
        if not np.isnan(auc_drop):
            print(f"    AUC Drop: {auc_drop:.3f}")
        print(f"    Status: {status}")

# Save metrics
metrics_file = TABLES_DIR / 'validation_metrics_ALL_MODELS.csv'
results_df.to_csv(metrics_file, index=False)
print(f"\n✓ Metrics saved: {metrics_file}")


# ============================================================================
# STEP 7: CREATE ROC CURVE COMPARISONS
# ============================================================================

print("\n[STEP 7] Creating ROC curve comparison plots...")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

for idx, (population, y_true) in enumerate([('Women', y_women_wave2), ('Children', y_children_wave2)]):
    ax = axes[idx]
    pop_key = population.lower()
    
    # Plot ROC curves for all models
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
    
    for model_idx, model_name in enumerate(MODEL_NAMES):
        y_pred = predictions[pop_key][model_name]
        
        if y_pred is None:
            continue
        
        fpr, tpr, _ = roc_curve(y_true, y_pred)
        auc = roc_auc_score(y_true, y_pred)
        
        ax.plot(fpr, tpr, color=colors[model_idx], 
                label=f'{model_name} (AUC={auc:.3f})', linewidth=2)
    
    # Diagonal line
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.3, label='Chance')
    
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title(f'{population} - Wave 2 Validation ROC Curves', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
roc_file = FIGURES_DIR / 'roc_comparison_ALL_MODELS.png'
plt.savefig(roc_file, dpi=300, bbox_inches='tight')
plt.close()

print(f"  ✓ ROC curves saved: {roc_file}")


# ============================================================================
# STEP 8: CREATE CALIBRATION CURVES
# ============================================================================

print("\n[STEP 8] Creating calibration curves...")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

for idx, (population, y_true) in enumerate([('Women', y_women_wave2), ('Children', y_children_wave2)]):
    ax = axes[idx]
    pop_key = population.lower()
    
    # Plot calibration curves
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
    
    for model_idx, model_name in enumerate(MODEL_NAMES):
        y_pred = predictions[pop_key][model_name]
        
        if y_pred is None:
            continue
        
        prob_true, prob_pred = calibration_curve(y_true, y_pred, n_bins=5, strategy='uniform')
        
        ax.plot(prob_pred, prob_true, 'o-', color=colors[model_idx],
                label=model_name, linewidth=2, markersize=8)
    
    # Perfect calibration line
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.3, label='Perfect calibration')
    
    ax.set_xlabel('Predicted Probability', fontsize=12)
    ax.set_ylabel('Observed Probability', fontsize=12)
    ax.set_title(f'{population} - Calibration Curves', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])

plt.tight_layout()
calib_file = FIGURES_DIR / 'calibration_curves_ALL_MODELS.png'
plt.savefig(calib_file, dpi=300, bbox_inches='tight')
plt.close()

print(f"  ✓ Calibration curves saved: {calib_file}")


# ============================================================================
# STEP 9: GENERATE COMPREHENSIVE REPORT
# ============================================================================

print("\n[STEP 9] Generating comprehensive validation report...")

report = []
report.append("=" * 80)
report.append("WAVE 2 EXTERNAL VALIDATION REPORT - ALL 6 MODELS")
report.append("=" * 80)
report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
report.append(f"Lock Date: {lock_date}\n")

report.append("\nMODELS VALIDATED:")
for i, model_name in enumerate(MODEL_NAMES, 1):
    report.append(f"  {i}. {model_name}")

report.append("\n\nVALIDATION COHORT:")
report.append(f"  Women: N={len(y_women_wave2)}, Prevalence={y_women_wave2.mean():.1%}")
report.append(f"  Children: N={len(y_children_wave2)}, Prevalence={y_children_wave2.mean():.1%}")

report.append("\n\n" + "=" * 80)
report.append("VALIDATION PERFORMANCE")
report.append("=" * 80)

for population in ['Women', 'Children']:
    pop_df = results_df[results_df['Population'] == population]
    
    report.append(f"\n{population.upper()}:")
    report.append(f"  {'Model':<15} {'Wave2_AUC':>10} {'Wave1_AUC':>10} {'AUC_Drop':>10} {'Sens':>6} {'Spec':>6}")
    report.append(f"  {'-'*15} {'-'*10} {'-'*10} {'-'*10} {'-'*6} {'-'*6}")
    
    for _, row in pop_df.iterrows():
        wave1 = f"{row['Wave1_AUC']:.3f}" if not np.isnan(row['Wave1_AUC']) else "N/A"
        drop = f"{row['AUC_Drop']:.3f}" if not np.isnan(row['AUC_Drop']) else "N/A"
        
        report.append(
            f"  {row['Model']:<15} "
            f"{row['Wave2_AUC']:>10.3f} "
            f"{wave1:>10} "
            f"{drop:>10} "
            f"{row['Sensitivity']:>6.3f} "
            f"{row['Specificity']:>6.3f}"
        )

report.append("\n\n" + "=" * 80)
report.append("KEY FINDINGS")
report.append("=" * 80)

# Find best performing models
for population in ['Women', 'Children']:
    pop_df = results_df[results_df['Population'] == population].sort_values('Wave2_AUC', ascending=False)
    best = pop_df.iloc[0]
    
    report.append(f"\n{population}:")
    report.append(f"  Best model: {best['Model']} (AUC = {best['Wave2_AUC']:.3f})")
    
    # AUC drops
    drops = pop_df[~pop_df['AUC_Drop'].isna()]['AUC_Drop']
    if len(drops) > 0:
        report.append(f"  Mean AUC drop: {drops.mean():.3f}")
        report.append(f"  Min AUC drop: {drops.min():.3f} ({pop_df.loc[drops.idxmin(), 'Model']})")
        report.append(f"  Max AUC drop: {drops.max():.3f} ({pop_df.loc[drops.idxmax(), 'Model']})")

report.append("\n\n" + "=" * 80)
report.append("INTERPRETATION")
report.append("=" * 80)
report.append("\nAUC Drop Interpretation:")
report.append("  < 0.05: Excellent external validation")
report.append("  < 0.10: Good external validation")
report.append("  < 0.15: Fair external validation")
report.append("  ≥ 0.15: Poor external validation")

report.append("\n\nNOTE: SVM and GBM models were locked in Wave 1 but did not have")
report.append("      Wave 1 performance metrics stored, so AUC drop cannot be calculated.")
report.append("      However, their Wave 2 performance is reported above.")

report.append("\n\n" + "=" * 80)
report.append("OUTPUT FILES")
report.append("=" * 80)
report.append(f"\nMetrics:")
report.append(f"  {metrics_file}")
report.append(f"\nFigures:")
report.append(f"  {roc_file}")
report.append(f"  {calib_file}")

report.append("\n" + "=" * 80)

# Save report
report_file = OUTPUT_DIR / 'VALIDATION_REPORT_ALL_MODELS.txt'
with open(report_file, 'w') as f:
    f.write('\n'.join(report))

print(f"  ✓ Report saved: {report_file}")


# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "=" * 80)
print("WAVE 2 EXTERNAL VALIDATION COMPLETE - ALL 6 MODELS")
print("=" * 80)
print(f"\nCompleted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"\n✓ ALL OUTPUTS SAVED TO: {OUTPUT_DIR}/")

print("\n" + "=" * 80)
print("NEXT STEPS")
print("=" * 80)
print("\n1. Review validation metrics:")
print(f"   {metrics_file}")
print("\n2. Examine ROC and calibration curves:")
print(f"   {roc_file}")
print(f"   {calib_file}")
print("\n3. Read comprehensive report:")
print(f"   {report_file}")
print("\n4. Run enhancement analysis:")
print("   python wave2_enhancement_analysis_COMPLETE.py")
print("\n" + "=" * 80)
