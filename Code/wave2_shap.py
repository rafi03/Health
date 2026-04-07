"""
WAVE 2 CONSENSUS SCORE CALCULATOR
Generates 0-1 normalized consensus scores for Wave 2 to match Wave 1 methodology for Table 5.
"""

import pandas as pd
import numpy as np
import pickle
import shap
import xgboost as xgb
from pathlib import Path
import warnings
import glob

warnings.filterwarnings('ignore')

print("="*80)
print("WAVE 2 CONSENSUS SCORE CALCULATOR")
print("="*80)

# 1. Find and Load Locked Models
model_files = glob.glob('output/locked_models/wave1_LOCKED_models_*.pkl')
if not model_files:
    print("❌ ERROR: Could not find locked models file.")
    exit()
locked_model_path = model_files[0] # Takes the most recent if multiple

with open(locked_model_path, 'rb') as f:
    locked_package = pickle.load(f)
print(f"✓ Loaded locked models from: {locked_model_path}")

# 2. Load Wave 2 ML-ready Data
try:
    women_wave2 = pd.read_csv('output/wave2/women_wave2_ml_ready.csv')
    children_wave2 = pd.read_csv('output/wave2/children_wave2_ml_ready.csv')
    print("✓ Loaded Wave 2 validation data")
except FileNotFoundError:
    print("❌ ERROR: Could not find Wave 2 data. Ensure preprocessing is complete.")
    exit()

# 3. Helper Function to Calculate SHAP on Wave 2 Data
def get_wave2_shap_means(model, model_name, X_scaled, feature_names):
    if model_name == 'XGBoost':
        # Native XGBoost Fix from Day 4
        booster = model.get_booster()
        shap_values_full = booster.predict(xgb.DMatrix(X_scaled, feature_names=feature_names), pred_contribs=True)
        shap_values = shap_values_full[:, :-1]
    else:
        # Standard Tree Explainer
        np.random.seed(42)
        background_size = min(100, X_scaled.shape[0])
        background_indices = np.random.choice(X_scaled.shape[0], size=background_size, replace=False)
        background = X_scaled[background_indices]
        
        explainer = shap.TreeExplainer(model, data=background, feature_names=feature_names, model_output='raw')
        shap_values = explainer.shap_values(X_scaled, check_additivity=False)
        
        if isinstance(shap_values, list):
            shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]
        if isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
            shap_values = shap_values[:, :, 1] if shap_values.shape[2] == 2 else shap_values.reshape(shap_values.shape[0], shap_values.shape[1])
            
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    return pd.DataFrame({'Feature': feature_names, model_name: mean_abs_shap})

# 4. Main Processing Function
def calculate_consensus(df, pop_key, pop_name):
    print(f"\nProcessing {pop_name}...")
    
    # Get features and scaler
    features = locked_package['primary_model'][pop_key]['features']
    scaler = locked_package['primary_model'][pop_key]['scaler']
    
    # Prepare Wave 2 Data
    X_raw = df[features].fillna(0)
    X_scaled = scaler.transform(X_raw)
    X_scaled = np.ascontiguousarray(X_scaled.astype(np.float64))
    
    # Step A: Get Elastic Net Coefficients
    en_model = locked_package['primary_model'][pop_key]['model']
    coefs = np.abs(en_model.coef_[0])
    consensus_df = pd.DataFrame({'Feature': features, 'Elastic_Net': coefs})
    
    # Step B: Get SHAP for Tree Models
    tree_models = ['Random_Forest', 'XGBoost', 'CatBoost']
    for m_name in tree_models:
        model = locked_package['secondary_models'][m_name][pop_key]['model']
        shap_df = get_wave2_shap_means(model, m_name, X_scaled, features)
        consensus_df = consensus_df.merge(shap_df, on='Feature')
        print(f"  ✓ Calculated SHAP for {m_name}")
        
    # Step C: Normalize and Average (Exact Day 4 Logic)
    method_cols = ['Elastic_Net', 'Random_Forest', 'XGBoost', 'CatBoost']
    for col in method_cols:
        max_val = consensus_df[col].max()
        consensus_df[f'{col}_normalized'] = consensus_df[col] / max_val if max_val > 0 else 0
        
    norm_cols = [f'{c}_normalized' for c in method_cols]
    consensus_df['Mean_Importance'] = consensus_df[norm_cols].mean(axis=1)
    
    # Sort and rank
    consensus_df = consensus_df.sort_values('Mean_Importance', ascending=False).reset_index(drop=True)
    consensus_df['Rank'] = consensus_df.index + 1
    
    return consensus_df

# 5. Run and Display
women_consensus = calculate_consensus(women_wave2, 'women', 'WOMEN')
children_consensus = calculate_consensus(children_wave2, 'children', 'CHILDREN')

print("\n" + "="*80)
print("TABLE 5: WAVE 2 CONSENSUS SCORES (READY FOR LATEX)")
print("="*80)

print("\nWOMEN - WAVE 2 TOP 5:")
print(women_consensus.head(5)[['Rank', 'Feature', 'Mean_Importance']].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

print("\nCHILDREN - WAVE 2 TOP 5:")
print(children_consensus.head(5)[['Rank', 'Feature', 'Mean_Importance']].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

# Save to CSV just in case
Path('output/wave2_validation/shap').mkdir(parents=True, exist_ok=True)
women_consensus.to_csv('output/wave2_validation/shap/wave2_consensus_women.csv', index=False)
children_consensus.to_csv('output/wave2_validation/shap/wave2_consensus_children.csv', index=False)
print("\n✓ Full consensus tables saved to output/wave2_validation/shap/")