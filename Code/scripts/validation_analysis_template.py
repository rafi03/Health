"""
ROHINGYA REFUGEE MENTAL HEALTH PREDICTION - WAVE 2 VALIDATION ANALYSIS
External Validation of Locked Wave 1 Models

⚠️  CRITICAL: This script applies LOCKED models from Wave 1 to Wave 2 data
DO NOT modify the locked models or retrain anything!

Usage:
    python validation_analysis_template.py

Requirements:
    - Wave 2 data cleaned and features created (identical to Wave 1)
    - Locked models file available
    - Same Python environment as Wave 1 training
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
from datetime import datetime
from pathlib import Path
from sklearn.metrics import (
    roc_auc_score, roc_curve, accuracy_score, precision_score,
    recall_score, f1_score, confusion_matrix, brier_score_loss,
    classification_report
)
from sklearn.calibration import calibration_curve

from scipy.stats import spearmanr
import warnings

warnings.filterwarnings('ignore')

# Set plotting style
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 300

# Create output directories
Path('output/wave2_validation').mkdir(parents=True, exist_ok=True)
Path('output/wave2_validation/figures').mkdir(exist_ok=True)
Path('output/wave2_validation/tables').mkdir(exist_ok=True)

print("="*80)
print("ROHINGYA REFUGEE MENTAL HEALTH - WAVE 2 EXTERNAL VALIDATION")
print("="*80)
print(f"Validation started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

# ============================================================================
# PART 1: LOAD LOCKED MODELS (DO NOT MODIFY!)
# ============================================================================

print("\n[STEP 1] Loading LOCKED Wave 1 models...")
print("⚠️  Models are locked - DO NOT retrain or modify!")

# Update this path to match your locked models file
LOCKED_MODELS_PATH = 'output/locked_models/wave1_LOCKED_models_YYYY-MM-DD.pkl'

try:
    with open(LOCKED_MODELS_PATH, 'rb') as f:
        locked_package = pickle.load(f)
    print(f"✓ Locked models loaded from: {LOCKED_MODELS_PATH}")
    print(f"  Lock date: {locked_package['metadata']['lock_date']}")
    print(f"  Version: {locked_package['metadata']['version']}")
except FileNotFoundError:
    print(f"\n❌ ERROR: Locked models file not found at {LOCKED_MODELS_PATH}")
    print("Please update LOCKED_MODELS_PATH with the correct filename.")
    exit()

# Extract locked components
primary_women = locked_package['primary_model']['women']
primary_children = locked_package['primary_model']['children']

print(f"\n  Primary Model: {locked_package['primary_model']['name']}")
print(f"  Women features: {primary_women['n_features']}")
print(f"  Children features: {primary_children['n_features']}")

# ============================================================================
# PART 2: LOAD WAVE 2 DATA (UPDATE THESE PATHS!)
# ============================================================================

print("\n[STEP 2] Loading Wave 2 validation data...")
print("⚠️  Ensure Wave 2 data has IDENTICAL preprocessing as Wave 1!")

# UPDATE THESE PATHS with your Wave 2 cleaned data
try:
    women_wave2 = pd.read_csv('output/women_wave2_ml_ready.csv')
    children_wave2 = pd.read_csv('output/children_wave2_ml_ready.csv')
    
    print(f"✓ Wave 2 data loaded")
    print(f"  Women: {len(women_wave2)} participants")
    print(f"  Children: {len(children_wave2)} participants")
except FileNotFoundError:
    print("\n❌ ERROR: Wave 2 data files not found.")
    print("Please run Wave 2 data cleaning and feature creation first.")
    exit()

# ============================================================================
# PART 3: PREPARE FEATURES (MUST MATCH WAVE 1 EXACTLY!)
# ============================================================================

print("\n[STEP 3] Preparing features for validation...")

# Extract features in EXACT order as Wave 1
X_women_wave2 = women_wave2[primary_women['features']]
y_women_wave2 = women_wave2['any_mh_condition']

X_children_wave2 = children_wave2[primary_children['features']]
y_children_wave2 = children_wave2['any_mh_condition']

# Scale using LOCKED Wave 1 scalers (DO NOT refit!)
X_women_scaled = primary_women['scaler'].transform(X_women_wave2)
X_children_scaled = primary_children['scaler'].transform(X_children_wave2)

print("✓ Features prepared and scaled using Wave 1 scalers")
print(f"  Women shape: {X_women_scaled.shape}")
print(f"  Children shape: {X_children_scaled.shape}")

# ============================================================================
# PART 4: APPLY LOCKED MODELS (PRIMARY MODEL)
# ============================================================================

print("\n[STEP 4] Applying locked Elastic Net models...")

# Women predictions
y_pred_proba_women = primary_women['model'].predict_proba(X_women_scaled)[:, 1]
y_pred_women = primary_women['model'].predict(X_women_scaled)

# Children predictions
y_pred_proba_children = primary_children['model'].predict_proba(X_children_scaled)[:, 1]
y_pred_children = primary_children['model'].predict(X_children_scaled)

print("✓ Predictions generated")

# ============================================================================
# PART 5: CALCULATE VALIDATION METRICS
# ============================================================================

print("\n[STEP 5] Calculating external validation metrics...")

def calculate_metrics(y_true, y_pred, y_pred_proba, population_name, wave1_auc):
    """Calculate comprehensive validation metrics"""
    
    # Core metrics
    auc = roc_auc_score(y_true, y_pred_proba)
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    
    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0
    
    # Calibration
    brier = brier_score_loss(y_true, y_pred_proba)
    
    # AUC change from Wave 1
    auc_change = auc - wave1_auc
    auc_change_pct = (auc_change / wave1_auc) * 100
    
    metrics = {
        'Population': population_name,
        'n_samples': len(y_true),
        'prevalence': y_true.mean(),
        'Wave1_AUC': wave1_auc,
        'Wave2_AUC': auc,
        'AUC_Change': auc_change,
        'AUC_Change_Pct': auc_change_pct,
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'Specificity': specificity,
        'F1_Score': f1,
        'PPV': ppv,
        'NPV': npv,
        'Brier_Score': brier
    }
    
    return metrics

# Calculate for both populations
women_metrics = calculate_metrics(
    y_women_wave2, y_pred_women, y_pred_proba_women,
    'Women',
    locked_package['primary_model']['women']['performance']['test_auc']
)

children_metrics = calculate_metrics(
    y_children_wave2, y_pred_children, y_pred_proba_children,
    'Children',
    locked_package['primary_model']['children']['performance']['test_auc']
)

# Create validation summary
validation_summary = pd.DataFrame([women_metrics, children_metrics])

print("\n" + "="*80)
print("WAVE 2 EXTERNAL VALIDATION RESULTS")
print("="*80)
print(validation_summary.to_string(index=False))
print("="*80)

# Save metrics
validation_summary.to_csv('output/wave2_validation/tables/validation_metrics.csv', index=False)
print("\n✓ Validation metrics saved: output/wave2_validation/tables/validation_metrics.csv")

# ============================================================================
# PART 6: CREATE VALIDATION VISUALIZATIONS
# ============================================================================

print("\n[STEP 6] Creating validation visualizations...")

# ROC Curves
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Women ROC
fpr_women, tpr_women, _ = roc_curve(y_women_wave2, y_pred_proba_women)
axes[0].plot(fpr_women, tpr_women, 'b-', linewidth=2, 
             label=f'Wave 2 (AUC={women_metrics["Wave2_AUC"]:.3f})')
axes[0].plot([0, 1], [0, 1], 'k--', label='Random')
axes[0].set_xlabel('False Positive Rate')
axes[0].set_ylabel('True Positive Rate')
axes[0].set_title(f'Women - External Validation ROC\nWave 1 AUC: {women_metrics["Wave1_AUC"]:.3f} → Wave 2 AUC: {women_metrics["Wave2_AUC"]:.3f}')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Children ROC
fpr_children, tpr_children, _ = roc_curve(y_children_wave2, y_pred_proba_children)
axes[1].plot(fpr_children, tpr_children, 'r-', linewidth=2,
             label=f'Wave 2 (AUC={children_metrics["Wave2_AUC"]:.3f})')
axes[1].plot([0, 1], [0, 1], 'k--', label='Random')
axes[1].set_xlabel('False Positive Rate')
axes[1].set_ylabel('True Positive Rate')
axes[1].set_title(f'Children - External Validation ROC\nWave 1 AUC: {children_metrics["Wave1_AUC"]:.3f} → Wave 2 AUC: {children_metrics["Wave2_AUC"]:.3f}')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('output/wave2_validation/figures/validation_roc_curves.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ ROC curves saved")

# Calibration plots
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

for idx, (y_true, y_prob, pop_name) in enumerate([
    (y_women_wave2, y_pred_proba_women, 'Women'),
    (y_children_wave2, y_pred_proba_children, 'Children')
]):
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=10)
    axes[idx].plot(prob_pred, prob_true, 'o-', linewidth=2)
    axes[idx].plot([0, 1], [0, 1], 'k--', label='Perfect calibration')
    axes[idx].set_xlabel('Predicted Probability')
    axes[idx].set_ylabel('Observed Probability')
    axes[idx].set_title(f'{pop_name} - Calibration Curve (Wave 2)')
    axes[idx].legend()
    axes[idx].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('output/wave2_validation/figures/calibration_curves.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Calibration curves saved")

# ============================================================================
# PART 7: FINAL VALIDATION REPORT
# ============================================================================

print("\n[STEP 7] Generating validation report...")

report_content = f"""
================================================================================
WAVE 2 EXTERNAL VALIDATION REPORT
================================================================================
Validation Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Locked Models: {LOCKED_MODELS_PATH}
Lock Date: {locked_package['metadata']['lock_date']}

================================================================================
SAMPLE SIZES
================================================================================
Women: {len(women_wave2)} (Wave 1: 300)
Children: {len(children_wave2)} (Wave 1: 309)

================================================================================
PRIMARY MODEL PERFORMANCE (Elastic Net)
================================================================================

WOMEN:
  Wave 1 Test AUC: {women_metrics['Wave1_AUC']:.3f}
  Wave 2 Validation AUC: {women_metrics['Wave2_AUC']:.3f}
  AUC Change: {women_metrics['AUC_Change']:+.3f} ({women_metrics['AUC_Change_Pct']:+.1f}%)
  
  Wave 2 Clinical Metrics:
    Sensitivity: {women_metrics['Recall']:.3f}
    Specificity: {women_metrics['Specificity']:.3f}
    PPV: {women_metrics['PPV']:.3f}
    NPV: {women_metrics['NPV']:.3f}
    Brier Score: {women_metrics['Brier_Score']:.3f}

CHILDREN:
  Wave 1 Test AUC: {children_metrics['Wave1_AUC']:.3f}
  Wave 2 Validation AUC: {children_metrics['Wave2_AUC']:.3f}
  AUC Change: {children_metrics['AUC_Change']:+.3f} ({children_metrics['AUC_Change_Pct']:+.1f}%)
  
  Wave 2 Clinical Metrics:
    Sensitivity: {children_metrics['Recall']:.3f}
    Specificity: {children_metrics['Specificity']:.3f}
    PPV: {children_metrics['PPV']:.3f}
    NPV: {children_metrics['NPV']:.3f}
    Brier Score: {children_metrics['Brier_Score']:.3f}

================================================================================
VALIDATION INTERPRETATION
================================================================================

{"Strong validation: AUC drop <0.05 - Model demonstrates excellent generalizability" if abs(women_metrics['AUC_Change']) < 0.05 and abs(children_metrics['AUC_Change']) < 0.05 else ""}
{"Moderate validation: AUC drop 0.05-0.10 - Model shows reasonable generalizability" if (0.05 <= abs(women_metrics['AUC_Change']) <= 0.10) or (0.05 <= abs(children_metrics['AUC_Change']) <= 0.10) else ""}
{"Weak validation: AUC drop >0.10 - Consider population differences and additional analysis" if abs(women_metrics['AUC_Change']) > 0.10 or abs(children_metrics['AUC_Change']) > 0.10 else ""}

All results saved to: output/wave2_validation/

================================================================================
END OF VALIDATION REPORT
================================================================================
"""

with open('output/wave2_validation/validation_report.txt', 'w') as f:
    f.write(report_content)

print("✓ Validation report saved: output/wave2_validation/validation_report.txt")

print("\n" + "="*80)
print("WAVE 2 EXTERNAL VALIDATION COMPLETE")
print("="*80)
print(f"\nProcessing completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("\nNext steps:")
print("1. Review validation metrics")
print("2. Assess temporal stability of feature importance (SHAP)")
print("3. Evaluate new predictors if collected")
print("4. Complete manuscript with validation results")
print("="*80)
