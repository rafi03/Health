import pandas as pd
import numpy as np
import pickle
import glob
from sklearn.metrics import roc_auc_score, confusion_matrix, brier_score_loss
import warnings

warnings.filterwarnings('ignore')

print("="*100)
print("GENERATING WAVE 1 VS WAVE 2 METRICS FOR ALL MODELS")
print("="*100)

# 1. Load Locked Models
model_files = glob.glob('output/locked_models/wave1_LOCKED_models_*.pkl')
if not model_files:
    print("❌ ERROR: Could not find locked models.")
    exit()

with open(model_files[0], 'rb') as f:
    locked_package = pickle.load(f)

# 2. Load Wave 2 Data
try:
    women_wave2 = pd.read_csv('output/wave2/women_wave2_ml_ready.csv')
    children_wave2 = pd.read_csv('output/wave2/children_wave2_ml_ready.csv')
except FileNotFoundError:
    print("❌ ERROR: Could not find Wave 2 ML-ready data.")
    exit()

# 3. Load Wave 1 Metrics (from Day 3)
try:
    w1_metrics = pd.read_csv('output/performance/model_comparison_all_metrics.csv')
except FileNotFoundError:
    print("❌ ERROR: Could not find Wave 1 metrics CSV.")
    exit()

def calculate_wave2_metrics(df, pop_key, pop_name):
    features = locked_package['primary_model'][pop_key]['features']
    scaler = locked_package['primary_model'][pop_key]['scaler']
    
    # Scale Wave 2 features using locked scaler
    X = df[features].fillna(0)
    y_true = df['any_mh_condition']
    X_scaled = scaler.transform(X)
    X_scaled = np.ascontiguousarray(X_scaled.astype(np.float64))
    
    results = []
    models = ['Elastic_Net', 'Random_Forest', 'XGBoost', 'CatBoost']
    
    for m_name in models:
        # Fetch the model
        if m_name == 'Elastic_Net':
            model = locked_package['primary_model'][pop_key]['model']
        else:
            model = locked_package['secondary_models'][m_name][pop_key]['model']
            
        # Predict Wave 2
        y_pred_proba = model.predict_proba(X_scaled)[:, 1]
        y_pred = model.predict(X_scaled)
        
        # Calculate Wave 2 metrics
        auc = roc_auc_score(y_true, y_pred_proba)
        brier = brier_score_loss(y_true, y_pred_proba)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0
        
        # Extract Wave 1 metrics from Day 3 CSV
        w1_row = w1_metrics[(w1_metrics['Population'] == pop_name) & (w1_metrics['Model'] == m_name)].iloc[0]
        
        results.append({
            'Population': pop_name,
            'Model': m_name,
            'W1_AUC': w1_row['Test_AUC'],
            'W2_AUC': auc,
            'W1_Sens': w1_row['Test_Recall'],
            'W2_Sens': sens,
            'W1_Spec': w1_row['Test_Specificity'],
            'W2_Spec': spec,
            'W1_Brier': w1_row['Test_Brier_Score'],
            'W2_Brier': brier
        })
    return pd.DataFrame(results)

# Calculate for both populations
w2_women = calculate_wave2_metrics(women_wave2, 'women', 'Women')
w2_children = calculate_wave2_metrics(children_wave2, 'children', 'Children')

# Combine and Display
final_df = pd.concat([w2_women, w2_children], ignore_index=True)

print("\nRESULTS READY FOR LATEX TABLE:\n")
print(final_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
print("\n" + "="*100)