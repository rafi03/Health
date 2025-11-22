"""
ROHINGYA REFUGEE MENTAL HEALTH PREDICTION - DAY 4 (NATIVE XGBOOST FIX)
SHAP Analysis & Feature Importance

Author: Rafi
Date: November 2025
Purpose: SHAP analysis using SCALED data.
         Fixes XGBoost error by using native .predict(pred_contribs=True).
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
import xgboost as xgb  # Added for native SHAP calculation

warnings.filterwarnings('ignore')

# Set display and plotting options
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['figure.figsize'] = (12, 8)

# Create output directories
Path('output/shap').mkdir(parents=True, exist_ok=True)
Path('output/shap/figures').mkdir(exist_ok=True)
Path('output/shap/tables').mkdir(exist_ok=True)
Path('output/elastic_net').mkdir(exist_ok=True)

print("="*80)
print("ROHINGYA REFUGEE MENTAL HEALTH PREDICTION - DAY 4 (NATIVE FIX)")
print("SHAP Analysis & Feature Importance")
print("="*80)
print(f"Processing started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

# ============================================================================
# PART 1: LOAD DATA AND MODELS
# ============================================================================

print("\n[STEP 1] Loading datasets and trained models...")

try:
    women_ml = pd.read_csv('output/women_wave1_ml_ready.csv')
    children_ml = pd.read_csv('output/children_wave1_ml_ready.csv')

    with open('output/models/all_trained_models.pkl', 'rb') as f:
        models_package = pickle.load(f)
except FileNotFoundError as e:
    print(f"\n❌ CRITICAL ERROR: Could not find input files. {e}")
    exit()

print("\n✓ Models package loaded successfully")

# Extract components with validation
print("\nExtracting and validating model components...")

# Women
women_models = models_package['women']['models']
scaler_women = models_package['women']['scaler']
features_women = models_package['women']['features_actual']
features_dropped_women = models_package['women']['features_dropped']
features_original_women = models_package['women']['features_original']

n_features_women_expected = women_models['Elastic_Net'].n_features_in_
if len(features_women) != n_features_women_expected:
    features_women = features_women[:n_features_women_expected]
print(f"  Women: {len(features_women)} features")

# Children
children_models = models_package['children']['models']
scaler_children = models_package['children']['scaler']
features_children = models_package['children']['features_actual']
features_dropped_children = models_package['children']['features_dropped']
features_original_children = models_package['children']['features_original']

n_features_children_expected = children_models['Elastic_Net'].n_features_in_
if len(features_children) != n_features_children_expected:
    features_children = features_children[:n_features_children_expected]
print(f"  Children: {len(features_children)} features")

# --- PREPARE SCALED DATA FOR SHAP ANALYSIS ---
print("\nPreparing scaled data...")

# Standard clean for list-strings if present
def clean_data_values(df):
    df_clean = df.copy()
    for col in df_clean.columns:
        if df_clean[col].dtype == 'object':
            sample = df_clean[col].iloc[0]
            if isinstance(sample, str) and sample.startswith('[') and sample.endswith(']'):
                df_clean[col] = df_clean[col].astype(str).str.extract(r'\[(.*?)\]')[0].astype(float)
    return df_clean

women_ml = clean_data_values(women_ml)
children_ml = clean_data_values(children_ml)

# Scale
X_women_raw = women_ml[features_original_women].apply(pd.to_numeric, errors='coerce').fillna(0)
X_children_raw = children_ml[features_original_children].apply(pd.to_numeric, errors='coerce').fillna(0)

X_women_scaled_full = scaler_women.transform(X_women_raw)
X_children_scaled_full = scaler_children.transform(X_children_raw)

# Handle dropped features
if features_dropped_women:
    dropped_indices = [features_original_women.index(f) for f in features_dropped_women]
    keep_mask = np.ones(X_women_scaled_full.shape[1], dtype=bool)
    keep_mask[dropped_indices] = False
    X_women_scaled = X_women_scaled_full[:, keep_mask]
else:
    X_women_scaled = X_women_scaled_full

if features_dropped_children:
    dropped_indices = [features_original_children.index(f) for f in features_dropped_children]
    keep_mask = np.ones(X_children_scaled_full.shape[1], dtype=bool)
    keep_mask[dropped_indices] = False
    X_children_scaled = X_children_scaled_full[:, keep_mask]
else:
    X_children_scaled = X_children_scaled_full

# Ensure float64
X_women_scaled = np.ascontiguousarray(X_women_scaled.astype(np.float64))
X_children_scaled = np.ascontiguousarray(X_children_scaled.astype(np.float64))

print("✓ Data prepared and SCALED for analysis")

# ============================================================================
# PART 2: ELASTIC NET COEFFICIENT ANALYSIS
# ============================================================================

print("\n" + "="*80)
print("ELASTIC NET COEFFICIENT ANALYSIS")
print("="*80)

def analyze_elastic_net_coefficients(model, feature_names, population):
    coefs = model.coef_[0]
    coef_df = pd.DataFrame({
        'Feature': feature_names,
        'Coefficient': coefs,
        'Abs_Coefficient': np.abs(coefs),
        'Odds_Ratio_per_SD': np.exp(coefs),
        'Direction': ['Protective' if c < 0 else 'Risk' for c in coefs]
    })
    return coef_df.sort_values('Abs_Coefficient', ascending=False)

coef_women = analyze_elastic_net_coefficients(women_models['Elastic_Net'], features_women, 'Women')
coef_children = analyze_elastic_net_coefficients(children_models['Elastic_Net'], features_children, 'Children')

coef_women.to_csv('output/elastic_net/coefficients_women.csv', index=False)
coef_children.to_csv('output/elastic_net/coefficients_children.csv', index=False)
print("✓ Coefficient tables saved")

# ============================================================================
# PART 3: SHAP ANALYSIS (PATCHED FOR XGBOOST)
# ============================================================================

print("\n" + "="*80)
print("SHAP ANALYSIS - TREE-BASED MODELS")
print("="*80)

def calculate_shap_values(model, X_scaled, feature_names, model_name, population):
    """
    Calculate SHAP values. 
    Uses special 'pred_contribs' for XGBoost to bypass TreeExplainer bug.
    """
    print(f"\n[Calculating SHAP for {population} - {model_name}]", end=' ')
    
    # --- XGBOOST SPECIAL CASE ---
    if model_name == 'XGBoost':
        try:
            # XGBoost Native Method - Bypasses shap.TreeExplainer
            # pred_contribs returns (n_samples, n_features + 1), last col is bias
            booster = model.get_booster()
            shap_values_full = booster.predict(xgb.DMatrix(X_scaled, feature_names=feature_names), pred_contribs=True)
            shap_values = shap_values_full[:, :-1] # Drop bias column
            
            print("✓ (Native XGBoost Method)")
            return shap_values, None # No explainer needed
        except Exception as e:
            print(f"❌ XGBoost Native failed: {e}")
            raise e

    # --- STANDARD METHOD FOR OTHERS (RF, CatBoost, GBM) ---
    
    # Use background from SCALED data
    np.random.seed(42)
    background_size = min(100, X_scaled.shape[0])
    background_indices = np.random.choice(X_scaled.shape[0], size=background_size, replace=False)
    background = X_scaled[background_indices]
    
    explainer = shap.TreeExplainer(
        model,
        data=background,
        feature_names=feature_names,
        model_output='raw'
    )
    
    try:
        shap_values = explainer.shap_values(X_scaled, check_additivity=False)
    except Exception as e:
        print(f"\n  ⚠️ Standard SHAP failed ({str(e)}), retrying with approx...")
        shap_values = explainer.shap_values(X_scaled, check_additivity=False, approximate=True)
    
    # Handle list format
    if isinstance(shap_values, list):
        if len(shap_values) > 1:
            shap_values = shap_values[1] # Positive class
        else:
            shap_values = shap_values[0]

    # Handle 3D Array
    if isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
        if shap_values.shape[2] == 2:
            shap_values = shap_values[:, :, 1]
        elif shap_values.shape[2] == 1:
            shap_values = shap_values.reshape(shap_values.shape[0], shap_values.shape[1])
            
    print("✓")
    return shap_values, explainer

shap_results = {'women': {}, 'children': {}}
tree_models = ['Random_Forest', 'XGBoost', 'CatBoost', 'GBM']

# Run for Women
print("\n[WOMEN - SHAP Analysis]")
for model_name in tree_models:
    try:
        model = women_models[model_name]
        shap_values, explainer = calculate_shap_values(
            model, X_women_scaled, features_women, model_name, 'Women'
        )
        shap_results['women'][model_name] = {'shap_values': shap_values, 'explainer': explainer}
    except Exception as e:
        print(f"  ❌ Error with {model_name}: {e}")

# Run for Children
print("\n[CHILDREN - SHAP Analysis]")
for model_name in tree_models:
    try:
        model = children_models[model_name]
        shap_values, explainer = calculate_shap_values(
            model, X_children_scaled, features_children, model_name, 'Children'
        )
        shap_results['children'][model_name] = {'shap_values': shap_values, 'explainer': explainer}
    except Exception as e:
        print(f"  ❌ Error with {model_name}: {e}")

# ============================================================================
# PART 4: FEATURE IMPORTANCE
# ============================================================================

print("\n" + "="*80)
print("FEATURE IMPORTANCE CALCULATION")
print("="*80)

def get_shap_feature_importance(shap_values, feature_names):
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    if mean_abs_shap.ndim > 1: mean_abs_shap = mean_abs_shap.flatten()
    if len(mean_abs_shap) != len(feature_names): mean_abs_shap = mean_abs_shap[:len(feature_names)]
        
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Mean_Abs_SHAP': mean_abs_shap
    }).sort_values('Mean_Abs_SHAP', ascending=False).reset_index(drop=True)
    
    importance_df['Importance_Rank'] = importance_df.index + 1
    return importance_df

women_importance = {}
children_importance = {}

for pop_name, result_dict, feature_list, store_dict in [
    ('Women', shap_results['women'], features_women, women_importance),
    ('Children', shap_results['children'], features_children, children_importance)
]:
    for model_name in tree_models:
        if model_name in result_dict:
            store_dict[model_name] = get_shap_feature_importance(
                result_dict[model_name]['shap_values'], feature_list
            )
            store_dict[model_name].to_csv(
                f'output/shap/tables/importance_{pop_name.lower()}_{model_name}.csv', index=False
            )

print(f"\n✓ Feature importance tables saved")

# ============================================================================
# PART 5: CONSENSUS RANKINGS
# ============================================================================

print("\n" + "="*80)
print("CREATING CONSENSUS RANKINGS & VISUALIZATIONS")
print("="*80)

def create_importance_comparison(elastic_net_coefs, shap_importances):
    if not shap_importances: return elastic_net_coefs
    
    importance_combined = elastic_net_coefs[['Feature', 'Abs_Coefficient']].rename(columns={'Abs_Coefficient': 'Elastic_Net'})
    
    for model_name, df in shap_importances.items():
        importance_combined = importance_combined.merge(
            df[['Feature', 'Mean_Abs_SHAP']].rename(columns={'Mean_Abs_SHAP': model_name}),
            on='Feature', how='outer'
        )
    
    method_cols = [c for c in importance_combined.columns if c != 'Feature']
    for col in method_cols:
        max_val = importance_combined[col].max()
        importance_combined[f'{col}_normalized'] = importance_combined[col] / max_val if max_val > 0 else 0
    
    normalized_cols = [f'{c}_normalized' for c in method_cols]
    importance_combined['Mean_Importance'] = importance_combined[normalized_cols].mean(axis=1)
    importance_combined['Std_Importance'] = importance_combined[normalized_cols].std(axis=1)
    
    return importance_combined.sort_values('Mean_Importance', ascending=False).reset_index(drop=True)

women_comparison = create_importance_comparison(coef_women, women_importance)
children_comparison = create_importance_comparison(coef_children, children_importance)

women_comparison['Consensus_Rank'] = women_comparison.index + 1
children_comparison['Consensus_Rank'] = children_comparison.index + 1

women_comparison.to_csv('output/shap/tables/feature_importance_comparison_women.csv', index=False)
children_comparison.to_csv('output/shap/tables/feature_importance_comparison_children.csv', index=False)
print("✓ Consensus comparison tables saved")

# === VISUALIZATIONS ===

# 1. SHAP Summary (Random Forest)
def create_shap_summary_plot(shap_values, X_scaled, feature_names, population, model_name):
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_scaled, feature_names=feature_names, show=False, max_display=20)
    plt.title(f'{population} - {model_name}\nSHAP Feature Importance & Effects', fontsize=13, fontweight='bold', pad=15)
    plt.tight_layout()
    plt.savefig(f'output/shap/figures/shap_summary_{population.lower()}_{model_name.lower()}.png', dpi=300)
    plt.close()

if 'Random_Forest' in shap_results['women']:
    create_shap_summary_plot(shap_results['women']['Random_Forest']['shap_values'], X_women_scaled, features_women, 'Women', 'Random_Forest')
if 'Random_Forest' in shap_results['children']:
    create_shap_summary_plot(shap_results['children']['Random_Forest']['shap_values'], X_children_scaled, features_children, 'Children', 'Random_Forest')

# 2. Unified Consensus Plot
fig, axes = plt.subplots(1, 2, figsize=(16, 10))
for i, (df, title, color) in enumerate([(women_comparison, 'Women', 'steelblue'), (children_comparison, 'Children', 'coral')]):
    top = df.head(15)
    axes[i].barh(range(len(top)), top['Mean_Importance'], xerr=top['Std_Importance'], color=color, alpha=0.7, capsize=3)
    axes[i].set_yticks(range(len(top)))
    axes[i].set_yticklabels(top['Feature'], fontsize=10)
    axes[i].set_title(f'{title} - Consensus Importance\n({len(shap_results[title.lower()])+1} models)', fontsize=12, fontweight='bold')
    axes[i].invert_yaxis()
plt.tight_layout()
plt.savefig('output/shap/figures/feature_importance_unified.png', dpi=300)
plt.close()

print("✓ Visualizations created")

# ============================================================================
# SUMMARY REPORT
# ============================================================================

xgboost_status = "SUCCESS (Native Method)" if 'XGBoost' in women_importance else "FAILED"

summary_report = f"""
{'='*80}
DAY 4 ANALYSIS COMPLETE (NATIVE XGBOOST FIX)
{'='*80}
Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
XGBoost Status: {xgboost_status}

WOMEN - TOP 5 FEATURES
{women_comparison.head(5)[['Feature', 'Mean_Importance']].to_string(index=False)}

CHILDREN - TOP 5 FEATURES
{children_comparison.head(5)[['Feature', 'Mean_Importance']].to_string(index=False)}

All outputs saved to output/shap/
"""
with open('output/shap/day4_summary_report.txt', 'w') as f:
    f.write(summary_report)

print(summary_report)
print("✓ DAY 4 COMPLETE")