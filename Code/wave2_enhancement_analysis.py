"""
================================================================================
WAVE 2 ENHANCEMENT ANALYSIS - NEW FEATURES EVALUATION
================================================================================
Purpose: Train new models with Wave 2 enhanced features to assess if new
         predictors improve screening accuracy
Author: Research Team
Date: December 2025

New Wave 2 Features Being Evaluated:
- relationship_quality (women only)
- forced_intimate_acts
- sleep_duration
- camp_belonging  
- pre_displacement_trauma_count
- religiosity

Inputs:
- output/wave2/women_wave2_ml_enhanced.csv
- output/wave2/children_wave2_ml_enhanced.csv

Outputs:
- New model performance with enhanced features
- Incremental value analysis (AUC improvement)
- SHAP analysis showing new feature contributions
- Comparison: Base-only vs Enhanced models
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

# ML libraries
from sklearn.model_selection import StratifiedKFold, train_test_split, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

# Metrics
from sklearn.metrics import (
    roc_auc_score, roc_curve, accuracy_score, precision_score,
    recall_score, f1_score, confusion_matrix,
    brier_score_loss, log_loss
)

import shap

warnings.filterwarnings('ignore')

# Plotting setup
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10

# Create output directories
output_dirs = [
    'output/wave2_enhancement',
    'output/wave2_enhancement/figures',
    'output/wave2_enhancement/tables',
    'output/wave2_enhancement/shap',
    'output/wave2_enhancement/models'
]
for dir_path in output_dirs:
    Path(dir_path).mkdir(parents=True, exist_ok=True)

print("=" * 80)
print("WAVE 2 ENHANCEMENT ANALYSIS - NEW FEATURES EVALUATION")
print("=" * 80)
print(f"Processing started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

# ============================================================================
# PART 1: LOAD WAVE 2 ENHANCED DATA
# ============================================================================

print("[STEP 1] Loading Wave 2 enhanced datasets...")

women_enhanced = pd.read_csv('output/wave2/women_wave2_ml_enhanced.csv')
children_enhanced = pd.read_csv('output/wave2/children_wave2_ml_enhanced.csv')

print(f"  ✓ Women enhanced: {women_enhanced.shape}")
print(f"  ✓ Children enhanced: {children_enhanced.shape}")

# Define feature sets
BASE_FEATURES_WOMEN = [
    'dv_12months', 'dv_6months', 'dv_3months',
    'dv_physical', 'dv_emotional', 'dv_sexual', 'dv_economic',
    'dv_frequency',
    'perp_intimate_partner', 'perp_parent', 'perp_inlaw', 'perp_other_family', 'perp_other',
    'sought_help', 'help_barrier_stigma', 'help_barrier_fear', 'help_barrier_no_access',
    'Age', 'Household Size', 'duration_stay_months'
]

BASE_FEATURES_CHILDREN = [
    'dv_12months', 'dv_6months', 'dv_3months',
    'dv_physical', 'dv_emotional', 'dv_sexual', 'dv_economic',
    'dv_frequency',
    'perp_intimate_partner', 'perp_parent', 'perp_inlaw', 'perp_other_family', 'perp_other',
    'sought_help', 'help_barrier_stigma', 'help_barrier_fear', 'help_barrier_no_access',
    'Age', 'gender_numeric'
]

NEW_FEATURES_WOMEN = [
    'relationship_quality', 'forced_intimate_acts', 'sleep_duration',
    'camp_belonging', 'pre_displacement_trauma_count', 'religiosity'
]

NEW_FEATURES_CHILDREN = [
    'forced_intimate_acts', 'sleep_duration',
    'camp_belonging', 'pre_displacement_trauma_count', 'religiosity'
]

# Enhanced feature sets
ENHANCED_FEATURES_WOMEN = BASE_FEATURES_WOMEN + NEW_FEATURES_WOMEN
ENHANCED_FEATURES_CHILDREN = BASE_FEATURES_CHILDREN + NEW_FEATURES_CHILDREN

print(f"\n  Women features: {len(BASE_FEATURES_WOMEN)} base + {len(NEW_FEATURES_WOMEN)} new = {len(ENHANCED_FEATURES_WOMEN)} total")
print(f"  Children features: {len(BASE_FEATURES_CHILDREN)} base + {len(NEW_FEATURES_CHILDREN)} new = {len(ENHANCED_FEATURES_CHILDREN)} total")

# Primary outcome
PRIMARY_OUTCOME = 'any_mh_condition'

# ============================================================================
# PART 2: PREPARE DATA
# ============================================================================

print("\n[STEP 2] Preparing data for modeling...")

# Check for missing values in new features
print("\n  New feature missingness:")
print("\n  Women:")
for feat in NEW_FEATURES_WOMEN:
    if feat in women_enhanced.columns:
        missing = women_enhanced[feat].isna().sum()
        pct = 100 * missing / len(women_enhanced)
        print(f"    {feat}: {missing} ({pct:.1f}%)")

print("\n  Children:")
for feat in NEW_FEATURES_CHILDREN:
    if feat in children_enhanced.columns:
        missing = children_enhanced[feat].isna().sum()
        pct = 100 * missing / len(children_enhanced)
        print(f"    {feat}: {missing} ({pct:.1f}%)")

# Handle missing values (median imputation for new features)
def impute_missing(df, features):
    """Median imputation for missing values"""
    df_imputed = df.copy()
    for feat in features:
        if feat in df_imputed.columns:
            if df_imputed[feat].isna().any():
                median_val = df_imputed[feat].median()
                df_imputed[feat] = df_imputed[feat].fillna(median_val)
    return df_imputed

women_enhanced = impute_missing(women_enhanced, NEW_FEATURES_WOMEN)
children_enhanced = impute_missing(children_enhanced, NEW_FEATURES_CHILDREN)

print("\n  ✓ Missing values imputed with median")

# ============================================================================
# PART 3: TRAIN-TEST SPLIT
# ============================================================================

print("\n[STEP 3] Creating train-test splits...")

# Women
X_women_base = women_enhanced[BASE_FEATURES_WOMEN]
X_women_enhanced = women_enhanced[ENHANCED_FEATURES_WOMEN]
y_women = women_enhanced[PRIMARY_OUTCOME]

X_train_w_base, X_test_w_base, y_train_w, y_test_w = train_test_split(
    X_women_base, y_women, test_size=0.2, stratify=y_women, random_state=42
)

X_train_w_enh, X_test_w_enh = train_test_split(
    X_women_enhanced, test_size=0.2, stratify=y_women, random_state=42
)

# Children
X_children_base = children_enhanced[BASE_FEATURES_CHILDREN]
X_children_enhanced = children_enhanced[ENHANCED_FEATURES_CHILDREN]
y_children = children_enhanced[PRIMARY_OUTCOME]

X_train_c_base, X_test_c_base, y_train_c, y_test_c = train_test_split(
    X_children_base, y_children, test_size=0.2, stratify=y_children, random_state=42
)

X_train_c_enh, X_test_c_enh = train_test_split(
    X_children_enhanced, test_size=0.2, stratify=y_children, random_state=42
)

print(f"\n  Women:")
print(f"    Train: {len(y_train_w)} ({y_train_w.mean()*100:.1f}% positive)")
print(f"    Test:  {len(y_test_w)} ({y_test_w.mean()*100:.1f}% positive)")

print(f"\n  Children:")
print(f"    Train: {len(y_train_c)} ({y_train_c.mean()*100:.1f}% positive)")
print(f"    Test:  {len(y_test_c)} ({y_test_c.mean()*100:.1f}% positive)")

# ============================================================================
# PART 4: FEATURE SCALING
# ============================================================================

print("\n[STEP 4] Scaling features...")

def scale_features(X_train, X_test):
    """Scale features with StandardScaler"""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler

# Women - Base
X_train_w_base_sc, X_test_w_base_sc, scaler_w_base = scale_features(X_train_w_base, X_test_w_base)

# Women - Enhanced
X_train_w_enh_sc, X_test_w_enh_sc, scaler_w_enh = scale_features(X_train_w_enh, X_test_w_enh)

# Children - Base
X_train_c_base_sc, X_test_c_base_sc, scaler_c_base = scale_features(X_train_c_base, X_test_c_base)

# Children - Enhanced
X_train_c_enh_sc, X_test_c_enh_sc, scaler_c_enh = scale_features(X_train_c_enh, X_test_c_enh)

print("  ✓ All feature sets scaled")

# ============================================================================
# PART 5: DEFINE MODELS
# ============================================================================

print("\n[STEP 5] Defining models...")

def get_models():
    """Return dictionary of models for comparison"""
    return {
        'Elastic_Net': LogisticRegression(
            penalty='elasticnet',
            solver='saga',
            l1_ratio=0.5,
            max_iter=5000,
            random_state=42,
            class_weight='balanced'
        ),
        'Random_Forest': RandomForestClassifier(
            n_estimators=500,
            max_depth=10,
            min_samples_leaf=5,
            random_state=42,
            class_weight='balanced',
            n_jobs=-1
        ),
        'XGBoost': XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            random_state=42,
            eval_metric='logloss',
            use_label_encoder=False
        ),
        'CatBoost': CatBoostClassifier(
            iterations=200,
            depth=5,
            learning_rate=0.05,
            random_state=42,
            verbose=False
        )
    }

models = get_models()
print(f"  ✓ {len(models)} models defined")

# ============================================================================
# PART 6: TRAIN AND EVALUATE MODELS
# ============================================================================

print("\n[STEP 6] Training models (Base vs Enhanced)...")
print("  This will take several minutes...\n")

def train_and_evaluate(X_train, X_test, y_train, y_test, model, model_name):
    """Train model and return metrics"""
    
    # Train
    model.fit(X_train, y_train)
    
    # Predict
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    # Calculate metrics
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    
    metrics = {
        'Model': model_name,
        'AUC': roc_auc_score(y_test, y_prob),
        'Accuracy': accuracy_score(y_test, y_pred),
        'Sensitivity': recall_score(y_test, y_pred),
        'Specificity': tn / (tn + fp),
        'PPV': precision_score(y_test, y_pred),
        'NPV': tn / (tn + fn),
        'F1': f1_score(y_test, y_pred),
        'Brier': brier_score_loss(y_test, y_prob)
    }
    
    return model, metrics, y_prob

results = {
    'women_base': [],
    'women_enhanced': [],
    'children_base': [],
    'children_enhanced': []
}

trained_models = {
    'women_base': {},
    'women_enhanced': {},
    'children_base': {},
    'children_enhanced': {}
}

# Women - Base
print("  Training Women (Base features)...")
for model_name, model in get_models().items():
    trained_model, metrics, y_prob = train_and_evaluate(
        X_train_w_base_sc, X_test_w_base_sc, y_train_w, y_test_w,
        model, model_name
    )
    metrics['Feature_Set'] = 'Base'
    metrics['Population'] = 'Women'
    results['women_base'].append(metrics)
    trained_models['women_base'][model_name] = trained_model
    print(f"    {model_name}: AUC = {metrics['AUC']:.3f}")

# Women - Enhanced
print("\n  Training Women (Enhanced features)...")
for model_name, model in get_models().items():
    trained_model, metrics, y_prob = train_and_evaluate(
        X_train_w_enh_sc, X_test_w_enh_sc, y_train_w, y_test_w,
        model, model_name
    )
    metrics['Feature_Set'] = 'Enhanced'
    metrics['Population'] = 'Women'
    results['women_enhanced'].append(metrics)
    trained_models['women_enhanced'][model_name] = trained_model
    print(f"    {model_name}: AUC = {metrics['AUC']:.3f}")

# Children - Base
print("\n  Training Children (Base features)...")
for model_name, model in get_models().items():
    trained_model, metrics, y_prob = train_and_evaluate(
        X_train_c_base_sc, X_test_c_base_sc, y_train_c, y_test_c,
        model, model_name
    )
    metrics['Feature_Set'] = 'Base'
    metrics['Population'] = 'Children'
    results['children_base'].append(metrics)
    trained_models['children_base'][model_name] = trained_model
    print(f"    {model_name}: AUC = {metrics['AUC']:.3f}")

# Children - Enhanced
print("\n  Training Children (Enhanced features)...")
for model_name, model in get_models().items():
    trained_model, metrics, y_prob = train_and_evaluate(
        X_train_c_enh_sc, X_test_c_enh_sc, y_train_c, y_test_c,
        model, model_name
    )
    metrics['Feature_Set'] = 'Enhanced'
    metrics['Population'] = 'Children'
    results['children_enhanced'].append(metrics)
    trained_models['children_enhanced'][model_name] = trained_model
    print(f"    {model_name}: AUC = {metrics['AUC']:.3f}")

# ============================================================================
# PART 7: CREATE COMPARISON SUMMARY
# ============================================================================

print("\n[STEP 7] Creating performance comparison...")

# Combine all results
all_results = []
for result_list in results.values():
    all_results.extend(result_list)

results_df = pd.DataFrame(all_results)

# Calculate AUC improvement
comparison = []
for pop in ['Women', 'Children']:
    for model in ['Elastic_Net', 'Random_Forest', 'XGBoost', 'CatBoost']:
        base_auc = results_df[(results_df['Population'] == pop) & 
                              (results_df['Model'] == model) & 
                              (results_df['Feature_Set'] == 'Base')]['AUC'].values[0]
        
        enh_auc = results_df[(results_df['Population'] == pop) & 
                             (results_df['Model'] == model) & 
                             (results_df['Feature_Set'] == 'Enhanced')]['AUC'].values[0]
        
        comparison.append({
            'Population': pop,
            'Model': model,
            'Base_AUC': base_auc,
            'Enhanced_AUC': enh_auc,
            'AUC_Improvement': enh_auc - base_auc,
            'Relative_Improvement_%': 100 * (enh_auc - base_auc) / base_auc
        })

comparison_df = pd.DataFrame(comparison)

print("\n" + "=" * 80)
print("AUC IMPROVEMENT SUMMARY")
print("=" * 80)
print(comparison_df.to_string(index=False))

# Save results
results_df.to_csv('output/wave2_enhancement/tables/all_model_results.csv', index=False)
comparison_df.to_csv('output/wave2_enhancement/tables/auc_improvement_summary.csv', index=False)

print("\n✓ Results saved")

# ============================================================================
# PART 8: VISUALIZATION - AUC COMPARISON
# ============================================================================

print("\n[STEP 8] Creating comparison visualizations...")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

for idx, pop in enumerate(['Women', 'Children']):
    pop_data = comparison_df[comparison_df['Population'] == pop]
    
    x = np.arange(len(pop_data))
    width = 0.35
    
    axes[idx].bar(x - width/2, pop_data['Base_AUC'], width, label='Base Features', alpha=0.8)
    axes[idx].bar(x + width/2, pop_data['Enhanced_AUC'], width, label='Enhanced Features', alpha=0.8)
    
    axes[idx].set_xlabel('Model')
    axes[idx].set_ylabel('AUC')
    axes[idx].set_title(f'{pop} - Feature Set Comparison')
    axes[idx].set_xticks(x)
    axes[idx].set_xticklabels(pop_data['Model'], rotation=45, ha='right')
    axes[idx].legend()
    axes[idx].grid(True, alpha=0.3, axis='y')
    axes[idx].set_ylim([0.6, 1.0])

plt.tight_layout()
plt.savefig('output/wave2_enhancement/figures/auc_comparison.png', dpi=300, bbox_inches='tight')
plt.close()

print("  ✓ AUC comparison saved")

# ============================================================================
# PART 9: SHAP ANALYSIS - NEW FEATURE IMPORTANCE
# ============================================================================

print("\n[STEP 9] Computing SHAP values for enhanced models...")

def compute_shap_enhanced(model, X_train, X_test, feature_names, population, model_name):
    """Compute SHAP values for enhanced model"""
    
    if model_name == 'Elastic_Net':
        explainer = shap.LinearExplainer(model, X_train)
    else:
        explainer = shap.TreeExplainer(model)
    
    shap_values = explainer.shap_values(X_test)
    
    # Handle different SHAP output formats
    if isinstance(shap_values, list):
        shap_values = shap_values[1]  # Take positive class for tree models
    
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Mean_|SHAP|': mean_abs_shap,
        'Population': population,
        'Model': model_name
    }).sort_values('Mean_|SHAP|', ascending=False)
    
    return shap_values, importance_df

# Women Enhanced - Elastic Net
shap_w_enh, importance_w_enh = compute_shap_enhanced(
    trained_models['women_enhanced']['Elastic_Net'],
    X_train_w_enh_sc, X_test_w_enh_sc,
    ENHANCED_FEATURES_WOMEN, 'Women', 'Elastic_Net'
)

# Children Enhanced - Elastic Net
shap_c_enh, importance_c_enh = compute_shap_enhanced(
    trained_models['children_enhanced']['Elastic_Net'],
    X_train_c_enh_sc, X_test_c_enh_sc,
    ENHANCED_FEATURES_CHILDREN, 'Children', 'Elastic_Net'
)

# Save importance
importance_w_enh.to_csv('output/wave2_enhancement/shap/feature_importance_women_enhanced.csv', index=False)
importance_c_enh.to_csv('output/wave2_enhancement/shap/feature_importance_children_enhanced.csv', index=False)

print("\n  Top 10 Features (Women - Enhanced):")
print(importance_w_enh.head(10)[['Feature', 'Mean_|SHAP|']].to_string(index=False))

print("\n  Top 10 Features (Children - Enhanced):")
print(importance_c_enh.head(10)[['Feature', 'Mean_|SHAP|']].to_string(index=False))

# Highlight new features
print("\n  New Feature Rankings:")
print("\n  Women:")
for feat in NEW_FEATURES_WOMEN:
    if feat in importance_w_enh['Feature'].values:
        rank = importance_w_enh[importance_w_enh['Feature'] == feat].index[0] + 1
        shap_val = importance_w_enh[importance_w_enh['Feature'] == feat]['Mean_|SHAP|'].values[0]
        print(f"    {feat}: Rank {rank}/{len(ENHANCED_FEATURES_WOMEN)}, SHAP = {shap_val:.4f}")

print("\n  Children:")
for feat in NEW_FEATURES_CHILDREN:
    if feat in importance_c_enh['Feature'].values:
        rank = importance_c_enh[importance_c_enh['Feature'] == feat].index[0] + 1
        shap_val = importance_c_enh[importance_c_enh['Feature'] == feat]['Mean_|SHAP|'].values[0]
        print(f"    {feat}: Rank {rank}/{len(ENHANCED_FEATURES_CHILDREN)}, SHAP = {shap_val:.4f}")

# ============================================================================
# PART 10: SHAP SUMMARY PLOTS
# ============================================================================

print("\n[STEP 10] Creating SHAP summary plots...")

# Women
plt.figure(figsize=(10, 10))
shap.summary_plot(shap_w_enh, X_test_w_enh_sc,
                  feature_names=ENHANCED_FEATURES_WOMEN,
                  show=False, max_display=20)
plt.title('Women - Enhanced Model Feature Importance', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('output/wave2_enhancement/shap/shap_summary_women_enhanced.png', dpi=300, bbox_inches='tight')
plt.close()

# Children
plt.figure(figsize=(10, 10))
shap.summary_plot(shap_c_enh, X_test_c_enh_sc,
                  feature_names=ENHANCED_FEATURES_CHILDREN,
                  show=False, max_display=20)
plt.title('Children - Enhanced Model Feature Importance', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('output/wave2_enhancement/shap/shap_summary_children_enhanced.png', dpi=300, bbox_inches='tight')
plt.close()

print("  ✓ SHAP plots saved")

# ============================================================================
# PART 11: SAVE TRAINED MODELS
# ============================================================================

print("\n[STEP 11] Saving trained models...")

enhancement_package = {
    'models': trained_models,
    'scalers': {
        'women_base': scaler_w_base,
        'women_enhanced': scaler_w_enh,
        'children_base': scaler_c_base,
        'children_enhanced': scaler_c_enh
    },
    'features': {
        'women_base': BASE_FEATURES_WOMEN,
        'women_enhanced': ENHANCED_FEATURES_WOMEN,
        'children_base': BASE_FEATURES_CHILDREN,
        'children_enhanced': ENHANCED_FEATURES_CHILDREN
    },
    'new_features': {
        'women': NEW_FEATURES_WOMEN,
        'children': NEW_FEATURES_CHILDREN
    },
    'metadata': {
        'date': str(datetime.now().date()),
        'n_women': len(women_enhanced),
        'n_children': len(children_enhanced)
    }
}

with open('output/wave2_enhancement/models/enhanced_models_package.pkl', 'wb') as f:
    pickle.dump(enhancement_package, f)

print("  ✓ Models saved: enhanced_models_package.pkl")

# ============================================================================
# PART 12: GENERATE COMPREHENSIVE REPORT
# ============================================================================

print("\n[STEP 12] Generating enhancement analysis report...")

# Get best improvements
best_women = comparison_df[comparison_df['Population'] == 'Women'].nlargest(1, 'AUC_Improvement').iloc[0]
best_children = comparison_df[comparison_df['Population'] == 'Children'].nlargest(1, 'AUC_Improvement').iloc[0]

report = f"""
================================================================================
WAVE 2 ENHANCEMENT ANALYSIS REPORT
================================================================================
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

EXECUTIVE SUMMARY
================================================================================

Sample Size:
  Women:    {len(women_enhanced)}
  Children: {len(children_enhanced)}

New Features Evaluated:
  Women:    {len(NEW_FEATURES_WOMEN)} features (relationship_quality, forced_intimate_acts, 
            sleep_duration, camp_belonging, pre_displacement_trauma_count, religiosity)
  Children: {len(NEW_FEATURES_CHILDREN)} features (forced_intimate_acts, sleep_duration,
            camp_belonging, pre_displacement_trauma_count, religiosity)

PERFORMANCE IMPROVEMENT
================================================================================

Women - Best Improvement:
  Model:      {best_women['Model']}
  Base AUC:   {best_women['Base_AUC']:.3f}
  Enhanced:   {best_women['Enhanced_AUC']:.3f}
  Gain:       {best_women['AUC_Improvement']:.3f} ({best_women['Relative_Improvement_%']:.1f}% relative)

Children - Best Improvement:
  Model:      {best_children['Model']}
  Base AUC:   {best_children['Base_AUC']:.3f}
  Enhanced:   {best_children['Enhanced_AUC']:.3f}
  Gain:       {best_children['AUC_Improvement']:.3f} ({best_children['Relative_Improvement_%']:.1f}% relative)

DETAILED RESULTS
================================================================================

{comparison_df.to_string(index=False)}

INTERPRETATION
================================================================================

{'New features provide meaningful improvement in screening accuracy.' if max(best_women['AUC_Improvement'], best_children['AUC_Improvement']) > 0.03 else 'New features provide modest improvements.' if max(best_women['AUC_Improvement'], best_children['AUC_Improvement']) > 0.01 else 'New features show minimal incremental value.'}

Enhanced models {'should be considered for operational deployment.' if max(best_women['AUC_Improvement'], best_children['AUC_Improvement']) > 0.03 else 'may provide marginal benefit over base models.' if max(best_women['AUC_Improvement'], best_children['AUC_Improvement']) > 0.01 else 'do not substantially outperform base feature models.'}

FILES GENERATED
================================================================================
Tables:
  - all_model_results.csv
  - auc_improvement_summary.csv

Figures:
  - auc_comparison.png

SHAP Analysis:
  - feature_importance_women_enhanced.csv
  - feature_importance_children_enhanced.csv
  - shap_summary_women_enhanced.png
  - shap_summary_children_enhanced.png

Models:
  - enhanced_models_package.pkl

================================================================================
END OF ENHANCEMENT REPORT
================================================================================
"""

with open('output/wave2_enhancement/ENHANCEMENT_REPORT.txt', 'w') as f:
    f.write(report)

print("  ✓ Report saved: ENHANCEMENT_REPORT.txt")

# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "=" * 80)
print("WAVE 2 ENHANCEMENT ANALYSIS COMPLETE")
print("=" * 80)
print(f"\nProcessing completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("\n✓ ALL OUTPUTS SAVED TO: output/wave2_enhancement/")
print("\nKey Findings:")
print(f"  Women best model: {best_women['Model']} (AUC improvement: +{best_women['AUC_Improvement']:.3f})")
print(f"  Children best model: {best_children['Model']} (AUC improvement: +{best_children['AUC_Improvement']:.3f})")
print("=" * 80)
