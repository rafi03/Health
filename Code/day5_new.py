"""
ROHINGYA REFUGEE MENTAL HEALTH PREDICTION - DAY 5
Lock Models & Prepare Validation Framework

Author: Rafi
Date: November 2025
Purpose: Lock Wave 1 models before field deployment and create validation framework
         
Key Activities:
- Lock all trained models with version control
- Document exact feature lists and preprocessing steps
- Create validation analysis script template
- Generate comprehensive model documentation

Work Plan Reference: Phase 1, Day 5 (Model Locking & Validation Prep)
"""

import pandas as pd
import numpy as np
import pickle
import json
from datetime import datetime, date
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')

# Set display options
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)

# Create output directories
Path('output/locked_models').mkdir(parents=True, exist_ok=True)
Path('output/documentation').mkdir(exist_ok=True)
Path('scripts').mkdir(exist_ok=True)

print("="*80)
print("ROHINGYA REFUGEE MENTAL HEALTH PREDICTION - DAY 5")
print("Lock Models & Prepare Validation Framework")
print("="*80)
print(f"Processing started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

# ============================================================================
# PART 1: LOAD TRAINED MODELS AND PERFORMANCE DATA
# ============================================================================

print("\n[STEP 1] Loading trained models and performance data...")

try:
    # Load models package from Day 3
    with open('output/models/all_trained_models.pkl', 'rb') as f:
        models_package = pickle.load(f)
    print("✓ Models package loaded")
    
    # Load performance metrics from Day 3
    performance_df = pd.read_csv('output/performance/model_comparison_all_metrics.csv')
    print("✓ Performance metrics loaded")
    
    # Load feature importance from Day 4
    women_importance = pd.read_csv('output/shap/tables/feature_importance_comparison_women.csv')
    children_importance = pd.read_csv('output/shap/tables/feature_importance_comparison_children.csv')
    print("✓ Feature importance loaded")
    
except FileNotFoundError as e:
    print(f"\n❌ CRITICAL ERROR: Could not find required files. {e}")
    print("Please ensure Days 3 and 4 have been completed successfully.")
    exit()

# ============================================================================
# PART 2: EXTRACT KEY COMPONENTS
# ============================================================================

print("\n[STEP 2] Extracting model components...")

# Women components
women_models = models_package['women']['models']
scaler_women = models_package['women']['scaler']
features_women = models_package['women']['features_actual']
features_dropped_women = models_package['women']['features_dropped']

# Children components
children_models = models_package['children']['models']
scaler_children = models_package['children']['scaler']
features_children = models_package['children']['features_actual']
features_dropped_children = models_package['children']['features_dropped']

# Metadata
metadata = models_package['metadata']

print(f"  Women: {len(women_models)} models, {len(features_women)} features")
print(f"  Children: {len(children_models)} models, {len(features_children)} features")

# ============================================================================
# PART 3: EXTRACT PERFORMANCE METRICS FOR LOCKING
# ============================================================================

print("\n[STEP 3] Extracting Wave 1 performance metrics...")

# Filter performance by population
women_perf = performance_df[performance_df['Population'] == 'Women']
children_perf = performance_df[performance_df['Population'] == 'Children']

# Create performance summary dictionary
wave1_performance = {
    'women': {
        'Elastic_Net': {
            'cv_auc': float(women_perf[women_perf['Model'] == 'Elastic_Net']['CV_AUC_Mean'].values[0]),
            'test_auc': float(women_perf[women_perf['Model'] == 'Elastic_Net']['Test_AUC'].values[0]),
            'test_recall': float(women_perf[women_perf['Model'] == 'Elastic_Net']['Test_Recall'].values[0]),
            'test_specificity': float(women_perf[women_perf['Model'] == 'Elastic_Net']['Test_Specificity'].values[0])
        },
        'Random_Forest': {
            'cv_auc': float(women_perf[women_perf['Model'] == 'Random_Forest']['CV_AUC_Mean'].values[0]),
            'test_auc': float(women_perf[women_perf['Model'] == 'Random_Forest']['Test_AUC'].values[0])
        },
        'XGBoost': {
            'cv_auc': float(women_perf[women_perf['Model'] == 'XGBoost']['CV_AUC_Mean'].values[0]),
            'test_auc': float(women_perf[women_perf['Model'] == 'XGBoost']['Test_AUC'].values[0])
        },
        'CatBoost': {
            'cv_auc': float(women_perf[women_perf['Model'] == 'CatBoost']['CV_AUC_Mean'].values[0]),
            'test_auc': float(women_perf[women_perf['Model'] == 'CatBoost']['Test_AUC'].values[0])
        }
    },
    'children': {
        'Elastic_Net': {
            'cv_auc': float(children_perf[children_perf['Model'] == 'Elastic_Net']['CV_AUC_Mean'].values[0]),
            'test_auc': float(children_perf[children_perf['Model'] == 'Elastic_Net']['Test_AUC'].values[0]),
            'test_recall': float(children_perf[children_perf['Model'] == 'Elastic_Net']['Test_Recall'].values[0]),
            'test_specificity': float(children_perf[children_perf['Model'] == 'Elastic_Net']['Test_Specificity'].values[0])
        },
        'Random_Forest': {
            'cv_auc': float(children_perf[children_perf['Model'] == 'Random_Forest']['CV_AUC_Mean'].values[0]),
            'test_auc': float(children_perf[children_perf['Model'] == 'Random_Forest']['Test_AUC'].values[0])
        },
        'XGBoost': {
            'cv_auc': float(children_perf[children_perf['Model'] == 'XGBoost']['CV_AUC_Mean'].values[0]),
            'test_auc': float(children_perf[children_perf['Model'] == 'XGBoost']['Test_AUC'].values[0])
        },
        'CatBoost': {
            'cv_auc': float(children_perf[children_perf['Model'] == 'CatBoost']['CV_AUC_Mean'].values[0]),
            'test_auc': float(children_perf[children_perf['Model'] == 'CatBoost']['Test_AUC'].values[0])
        }
    }
}

print("✓ Performance metrics extracted")
print(f"\n  Women Elastic Net - Test AUC: {wave1_performance['women']['Elastic_Net']['test_auc']:.3f}")
print(f"  Children Elastic Net - Test AUC: {wave1_performance['children']['Elastic_Net']['test_auc']:.3f}")

# ============================================================================
# PART 4: CREATE LOCKED MODEL PACKAGE
# ============================================================================

print("\n[STEP 4] Creating locked model package...")

locked_models = {
    # Primary model (Elastic Net) - Pre-specified for screening tool
    'primary_model': {
        'name': 'Elastic_Net',
        'rationale': 'Pre-specified primary model for interpretability and screening tool derivation',
        'women': {
            'model': women_models['Elastic_Net'],
            'scaler': scaler_women,
            'features': features_women,
            'features_dropped': features_dropped_women,
            'n_features': len(features_women),
            'performance': wave1_performance['women']['Elastic_Net']
        },
        'children': {
            'model': children_models['Elastic_Net'],
            'scaler': scaler_children,
            'features': features_children,
            'features_dropped': features_dropped_children,
            'n_features': len(features_children),
            'performance': wave1_performance['children']['Elastic_Net']
        }
    },
    
    # Secondary models for comparison
    'secondary_models': {
        'Random_Forest': {
            'women': {
                'model': women_models['Random_Forest'],
                'performance': wave1_performance['women']['Random_Forest']
            },
            'children': {
                'model': children_models['Random_Forest'],
                'performance': wave1_performance['children']['Random_Forest']
            }
        },
        'XGBoost': {
            'women': {
                'model': women_models['XGBoost'],
                'performance': wave1_performance['women']['XGBoost']
            },
            'children': {
                'model': children_models['XGBoost'],
                'performance': wave1_performance['children']['XGBoost']
            }
        },
        'CatBoost': {
            'women': {
                'model': women_models['CatBoost'],
                'performance': wave1_performance['women']['CatBoost']
            },
            'children': {
                'model': children_models['CatBoost'],
                'performance': wave1_performance['children']['CatBoost']
            }
        },
        'SVM': {
            'women': {'model': women_models['SVM']},
            'children': {'model': children_models['SVM']}
        },
        'GBM': {
            'women': {'model': women_models['GBM']},
            'children': {'model': children_models['GBM']}
        }
    },
    
    # Feature specifications (CRITICAL for validation)
    'feature_specifications': {
        'women': {
            'features': features_women,
            'features_dropped': features_dropped_women,
            'n_features': len(features_women),
            'feature_order': {i: feat for i, feat in enumerate(features_women)}
        },
        'children': {
            'features': features_children,
            'features_dropped': features_dropped_children,
            'n_features': len(features_children),
            'feature_order': {i: feat for i, feat in enumerate(features_children)}
        }
    },
    
    # Top feature importance from Day 4
    'feature_importance': {
        'women': women_importance.head(10).to_dict('records'),
        'children': children_importance.head(10).to_dict('records')
    },
    
    # Analysis specifications
    'analysis_specifications': {
        'primary_outcome': 'any_mh_condition',
        'secondary_outcomes': ['depression', 'anxiety', 'ptsd'],
        'test_size': 0.2,
        'cv_folds': 5,
        'random_state': 42,
        'stratification': 'primary_outcome'
    },
    
    # Wave 1 sample characteristics
    'wave1_sample': {
        'women': {
            'n_total': 300,
            'n_train': 240,
            'n_test': 60,
            'prevalence_any_mh': 0.770,
            'prevalence_depression': 0.567,
            'prevalence_anxiety': 0.463,
            'prevalence_ptsd': 0.557
        },
        'children': {
            'n_total': 309,
            'n_train': 247,
            'n_test': 62,
            'prevalence_any_mh': 0.599,
            'prevalence_depression': 0.440,
            'prevalence_anxiety': 0.414,
            'prevalence_ptsd': 0.411
        }
    },
    
    # Metadata
    'metadata': {
        'lock_date': str(date.today()),
        'lock_datetime': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'version': 'LOCKED_v1.0',
        'study_phase': 'Wave 1 Development',
        'next_phase': 'Wave 2 External Validation',
        'warning': '⚠️ DO NOT RETRAIN OR MODIFY THESE MODELS! Models are locked for external validation.'
    }
}

print("✓ Locked model package created")

# ============================================================================
# PART 5: SAVE LOCKED MODELS
# ============================================================================

print("\n[STEP 5] Saving locked models...")

lock_filename = f'output/locked_models/wave1_LOCKED_models_{date.today()}.pkl'

with open(lock_filename, 'wb') as f:
    pickle.dump(locked_models, f, protocol=4)

print(f"✓ Models locked and saved: {lock_filename}")
print("\n⚠️  CRITICAL: DO NOT RETRAIN OR MODIFY THESE MODELS!")
print("⚠️  These models are locked for external validation on Wave 2 data")

# ============================================================================
# PART 6: CREATE MODEL LOCK DOCUMENTATION
# ============================================================================

print("\n[STEP 6] Creating model lock documentation...")

doc_content = f"""
================================================================================
ROHINGYA REFUGEE MENTAL HEALTH PREDICTION - MODEL LOCK DOCUMENTATION
================================================================================

Lock Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Version: LOCKED_v1.0
Study Phase: Wave 1 Development (n=609) → Wave 2 External Validation (target n=400-600)

⚠️  CRITICAL WARNING ⚠️
================================================================================
These models are LOCKED for external validation. DO NOT:
- Retrain any model
- Modify hyperparameters
- Change feature lists
- Update preprocessing steps
- Look at Wave 2 data before applying locked models

================================================================================
LOCKED MODELS SUMMARY
================================================================================

PRIMARY MODEL: Elastic Net (Pre-specified for Screening Tool)
--------------------------------------------------------------

Women (n_train=240, n_test=60):
  Features: {len(features_women)}
  Feature List: {', '.join(features_women)}
  
  Wave 1 Performance:
    CV AUC: {wave1_performance['women']['Elastic_Net']['cv_auc']:.3f}
    Test AUC: {wave1_performance['women']['Elastic_Net']['test_auc']:.3f}
    Test Recall: {wave1_performance['women']['Elastic_Net']['test_recall']:.3f}
    Test Specificity: {wave1_performance['women']['Elastic_Net']['test_specificity']:.3f}

Children (n_train=247, n_test=62):
  Features: {len(features_children)}
  Feature List: {', '.join(features_children)}
  
  Wave 1 Performance:
    CV AUC: {wave1_performance['children']['Elastic_Net']['cv_auc']:.3f}
    Test AUC: {wave1_performance['children']['Elastic_Net']['test_auc']:.3f}
    Test Recall: {wave1_performance['children']['Elastic_Net']['test_recall']:.3f}
    Test Specificity: {wave1_performance['children']['Elastic_Net']['test_specificity']:.3f}

SECONDARY MODELS (for comparison):
--------------------------------------------------------------
- Random Forest
- XGBoost
- CatBoost
- SVM
- Gradient Boosting Machine (GBM)

All models trained with:
- 5-fold stratified cross-validation
- 20% hold-out test set
- Class weights balanced
- Random state: 42

================================================================================
FEATURE SPECIFICATIONS
================================================================================

WOMEN ({len(features_women)} features):
{chr(10).join(f'  {i+1}. {feat}' for i, feat in enumerate(features_women))}

CHILDREN ({len(features_children)} features):
{chr(10).join(f'  {i+1}. {feat}' for i, feat in enumerate(features_children))}

Features Dropped (Zero Variance After Scaling):
  Women: {', '.join(features_dropped_women) if features_dropped_women else 'None - all features retained'}
  Children: {', '.join(features_dropped_children) if features_dropped_children else 'None - all features retained'}

================================================================================
TOP 5 MOST IMPORTANT FEATURES (Day 4 SHAP Analysis)
================================================================================

WOMEN:
{chr(10).join(f'  {i+1}. {row["Feature"]} (Mean Importance: {row["Mean_Importance"]:.3f})' for i, row in women_importance.head(5).iterrows())}

CHILDREN:
{chr(10).join(f'  {i+1}. {row["Feature"]} (Mean Importance: {row["Mean_Importance"]:.3f})' for i, row in children_importance.head(5).iterrows())}

================================================================================
ANALYSIS SPECIFICATIONS
================================================================================

Primary Outcome: any_mh_condition
  Definition: PHQ-9 ≥10 OR GAD-7 ≥10 OR PCL-5 ≥33

Secondary Outcomes:
  - depression (PHQ-9 ≥10)
  - anxiety (GAD-7 ≥10)
  - ptsd (PCL-5 ≥33)

Model Training Parameters:
  - Test set size: 20%
  - CV folds: 5 (stratified)
  - Random state: 42
  - Class weighting: Balanced

================================================================================
WAVE 1 SAMPLE CHARACTERISTICS
================================================================================

WOMEN (n=300):
  Mental Health Prevalence:
    Any MH Condition: 77.0%
    Depression: 56.7%
    Anxiety: 46.3%
    PTSD: 55.7%

CHILDREN (n=309):
  Mental Health Prevalence:
    Any MH Condition: 59.9%
    Depression: 44.0%
    Anxiety: 41.4%
    PTSD: 41.1%

================================================================================
VALIDATION PLAN
================================================================================

Wave 2 Target: 400-600 participants (200-300 women, 200-300 children)

Pre-specified Validation Metrics:
1. Primary: AUC-ROC with 95% CI
2. Calibration: Calibration curves and Brier score
3. Clinical: Sensitivity, Specificity, PPV, NPV at multiple thresholds
4. Stability: SHAP correlation between Wave 1 and Wave 2

Success Criteria:
- Strong validation: AUC drop <0.05 from Wave 1
- Moderate validation: AUC drop 0.05-0.10
- Weak validation: AUC drop >0.10 (still publishable with appropriate framing)

================================================================================
FILE LOCATIONS
================================================================================

Locked Models: {lock_filename}
Validation Script: scripts/validation_analysis_template.py
Documentation: output/documentation/model_lock_documentation.txt

Original Training Outputs:
- output/models/all_trained_models.pkl
- output/performance/model_comparison_all_metrics.csv
- output/shap/tables/feature_importance_comparison_women.csv
- output/shap/tables/feature_importance_comparison_children.csv

================================================================================
NEXT STEPS
================================================================================

1. Field team deploys Wave 2 survey (14 days)
2. Data cleaning with IDENTICAL preprocessing (Days 22-24)
3. Apply locked models to Wave 2 (Days 25-34)
4. Calculate validation metrics with 95% CIs
5. Assess temporal stability of feature importance
6. Complete manuscript and submit (Days 38-55)

Target Publication: Lancet Regional Health - Southeast Asia or BMC Medicine
Expected Submission: Week 8

================================================================================
END OF DOCUMENTATION
================================================================================
Lock Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
⚠️  DO NOT MODIFY LOCKED MODELS ⚠️
"""

# Save documentation
with open('output/documentation/model_lock_documentation.txt', 'w') as f:
    f.write(doc_content)

print("✓ Documentation saved: output/documentation/model_lock_documentation.txt")

# ============================================================================
# PART 7: CREATE VALIDATION ANALYSIS TEMPLATE
# ============================================================================

print("\n[STEP 7] Creating validation analysis script template...")

validation_template = '''"""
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
print(f"Validation started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\\n")

# ============================================================================
# PART 1: LOAD LOCKED MODELS (DO NOT MODIFY!)
# ============================================================================

print("\\n[STEP 1] Loading LOCKED Wave 1 models...")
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
    print(f"\\n❌ ERROR: Locked models file not found at {LOCKED_MODELS_PATH}")
    print("Please update LOCKED_MODELS_PATH with the correct filename.")
    exit()

# Extract locked components
primary_women = locked_package['primary_model']['women']
primary_children = locked_package['primary_model']['children']

print(f"\\n  Primary Model: {locked_package['primary_model']['name']}")
print(f"  Women features: {primary_women['n_features']}")
print(f"  Children features: {primary_children['n_features']}")

# ============================================================================
# PART 2: LOAD WAVE 2 DATA (UPDATE THESE PATHS!)
# ============================================================================

print("\\n[STEP 2] Loading Wave 2 validation data...")
print("⚠️  Ensure Wave 2 data has IDENTICAL preprocessing as Wave 1!")

# UPDATE THESE PATHS with your Wave 2 cleaned data
try:
    women_wave2 = pd.read_csv('output/women_wave2_ml_ready.csv')
    children_wave2 = pd.read_csv('output/children_wave2_ml_ready.csv')
    
    print(f"✓ Wave 2 data loaded")
    print(f"  Women: {len(women_wave2)} participants")
    print(f"  Children: {len(children_wave2)} participants")
except FileNotFoundError:
    print("\\n❌ ERROR: Wave 2 data files not found.")
    print("Please run Wave 2 data cleaning and feature creation first.")
    exit()

# ============================================================================
# PART 3: PREPARE FEATURES (MUST MATCH WAVE 1 EXACTLY!)
# ============================================================================

print("\\n[STEP 3] Preparing features for validation...")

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

print("\\n[STEP 4] Applying locked Elastic Net models...")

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

print("\\n[STEP 5] Calculating external validation metrics...")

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

print("\\n" + "="*80)
print("WAVE 2 EXTERNAL VALIDATION RESULTS")
print("="*80)
print(validation_summary.to_string(index=False))
print("="*80)

# Save metrics
validation_summary.to_csv('output/wave2_validation/tables/validation_metrics.csv', index=False)
print("\\n✓ Validation metrics saved: output/wave2_validation/tables/validation_metrics.csv")

# ============================================================================
# PART 6: CREATE VALIDATION VISUALIZATIONS
# ============================================================================

print("\\n[STEP 6] Creating validation visualizations...")

# ROC Curves
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Women ROC
fpr_women, tpr_women, _ = roc_curve(y_women_wave2, y_pred_proba_women)
axes[0].plot(fpr_women, tpr_women, 'b-', linewidth=2, 
             label=f'Wave 2 (AUC={women_metrics["Wave2_AUC"]:.3f})')
axes[0].plot([0, 1], [0, 1], 'k--', label='Random')
axes[0].set_xlabel('False Positive Rate')
axes[0].set_ylabel('True Positive Rate')
axes[0].set_title(f'Women - External Validation ROC\\nWave 1 AUC: {women_metrics["Wave1_AUC"]:.3f} → Wave 2 AUC: {women_metrics["Wave2_AUC"]:.3f}')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Children ROC
fpr_children, tpr_children, _ = roc_curve(y_children_wave2, y_pred_proba_children)
axes[1].plot(fpr_children, tpr_children, 'r-', linewidth=2,
             label=f'Wave 2 (AUC={children_metrics["Wave2_AUC"]:.3f})')
axes[1].plot([0, 1], [0, 1], 'k--', label='Random')
axes[1].set_xlabel('False Positive Rate')
axes[1].set_ylabel('True Positive Rate')
axes[1].set_title(f'Children - External Validation ROC\\nWave 1 AUC: {children_metrics["Wave1_AUC"]:.3f} → Wave 2 AUC: {children_metrics["Wave2_AUC"]:.3f}')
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

print("\\n[STEP 7] Generating validation report...")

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

print("\\n" + "="*80)
print("WAVE 2 EXTERNAL VALIDATION COMPLETE")
print("="*80)
print(f"\\nProcessing completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("\\nNext steps:")
print("1. Review validation metrics")
print("2. Assess temporal stability of feature importance (SHAP)")
print("3. Evaluate new predictors if collected")
print("4. Complete manuscript with validation results")
print("="*80)
'''

# Save validation template
with open('scripts/validation_analysis_template.py', 'w') as f:
    f.write(validation_template)

print("✓ Validation template saved: scripts/validation_analysis_template.py")

# ============================================================================
# PART 8: CREATE FEATURE SPECIFICATIONS JSON
# ============================================================================

print("\n[STEP 8] Creating machine-readable feature specifications...")

feature_specs_json = {
    'women': {
        'features': features_women,
        'n_features': len(features_women),
        'feature_types': {feat: 'numeric' for feat in features_women},
        'preprocessing': {
            'scaling': 'StandardScaler',
            'missing_handling': 'None - no missing values expected',
            'zero_variance_check': 'Applied during training'
        }
    },
    'children': {
        'features': features_children,
        'n_features': len(features_children),
        'feature_types': {feat: 'numeric' for feat in features_children},
        'preprocessing': {
            'scaling': 'StandardScaler',
            'missing_handling': 'None - no missing values expected',
            'zero_variance_check': 'Applied during training'
        }
    },
    'metadata': {
        'lock_date': str(date.today()),
        'version': 'LOCKED_v1.0'
    }
}

with open('output/documentation/feature_specifications.json', 'w') as f:
    json.dump(feature_specs_json, f, indent=2)

print("✓ Feature specifications saved: output/documentation/feature_specifications.json")

# ============================================================================
# PART 9: FINAL SUMMARY & CHECKLIST
# ============================================================================

print("\n" + "="*80)
print("DAY 5 COMPLETE - MODELS LOCKED & VALIDATION FRAMEWORK READY")
print("="*80)

print("\n✓ DELIVERABLES CREATED:")
print(f"  1. Locked models: {lock_filename}")
print("  2. Documentation: output/documentation/model_lock_documentation.txt")
print("  3. Feature specs: output/documentation/feature_specifications.json")
print("  4. Validation template: scripts/validation_analysis_template.py")

print("\n✓ MODELS SUCCESSFULLY LOCKED:")
print("  • Primary: Elastic Net (Women AUC=0.826, Children AUC=0.781)")
print("  • Secondary: Random Forest, XGBoost, CatBoost, SVM, GBM")
print(f"  • Women: {len(features_women)} features")
print(f"  • Children: {len(features_children)} features")

print("\n⚠️  CRITICAL WARNINGS:")
print("  • DO NOT retrain these models")
print("  • DO NOT modify hyperparameters")
print("  • DO NOT change feature lists")
print("  • DO NOT look at Wave 2 data before applying locked models")

print("\n📋 NEXT STEPS (Days 6-7):")
print("  1. Design interview sampling strategy (Day 6)")
print("  2. Finalize Wave 2 questionnaire with 7 new questions")
print("  3. Create field team materials and training documents")
print("  4. Write Methods section with pre-specified analysis plan (Day 7)")
print("  5. Prepare for 14-day field deployment (Days 8-21)")

print("\n🎯 VALIDATION TARGETS:")
print("  • Strong validation: AUC drop <0.05")
print("  • Moderate validation: AUC drop 0.05-0.10")
print("  • Sample target: 400-600 participants Wave 2")

print("\n📊 PUBLICATION PLAN:")
print("  • Target: Lancet Regional Health - Southeast Asia or BMC Medicine")
print("  • Timeline: Manuscript submission Week 8")
print("  • Strength: True external validation on different population")

print(f"\nProcessing completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*80)