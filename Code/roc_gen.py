#!/usr/bin/env python3
"""
================================================================================
GENERATE CORRECTED ROC COMPARISON FIGURE
================================================================================
Plots TWO curves per subplot (Women left, Children right):
  - Solid blue:   Wave 1 held-out test set ROC  (AUC in legend)
  - Solid orange: Wave 2 external validation ROC (AUC in legend)
  - Dashed black: Random chance diagonal

This requires the locked models package and both Wave 1 test data and
Wave 2 validation data to regenerate the Wave 1 ROC from saved probabilities.

IMPORTANT: Run this from your project root directory where the output/ folder
and wave data CSVs exist.

Usage:
    python generate_roc_comparison.py

Output:
    figures/roc_comparison.png   (300 DPI, ready for LaTeX)
================================================================================
"""

import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.model_selection import train_test_split
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
LOCKED_MODELS_PATH = 'output/locked_models/wave1_LOCKED_models_2025-11-22.pkl'
WAVE1_WOMEN_PATH   = 'output/women_wave1_ml_ready.csv'
WAVE1_CHILDREN_PATH= 'output/children_wave1_ml_ready.csv'
WAVE2_WOMEN_PATH   = 'output/wave2/women_wave2_ml_ready.csv'
WAVE2_CHILDREN_PATH= 'output/wave2/children_wave2_ml_ready.csv'
OUTPUT_PATH        = 'figures/roc_comparison.png'

Path('figures').mkdir(exist_ok=True)

# ── Load locked models ─────────────────────────────────────────────────────────
print("Loading locked models...")
with open(LOCKED_MODELS_PATH, 'rb') as f:
    locked = pickle.load(f)

primary_women    = locked['primary_model']['women']
primary_children = locked['primary_model']['children']

model_w   = primary_women['model']
scaler_w  = primary_women['scaler']
features_w= primary_women['features']

model_c   = primary_children['model']
scaler_c  = primary_children['scaler']
features_c= primary_children['features']

# ── Reconstruct Wave 1 test split (must use same random_state=42, test_size=0.2) ──
print("Reconstructing Wave 1 test splits...")
women_w1    = pd.read_csv(WAVE1_WOMEN_PATH)
children_w1 = pd.read_csv(WAVE1_CHILDREN_PATH)

X_w1_w = women_w1[features_w].apply(pd.to_numeric, errors='coerce').fillna(0)
y_w1_w = women_w1['any_mh_condition']
_, X_test_w1_w, _, y_test_w1_w = train_test_split(
    X_w1_w, y_w1_w, test_size=0.2, random_state=42, stratify=y_w1_w)

X_w1_c = children_w1[features_c].apply(pd.to_numeric, errors='coerce').fillna(0)
y_w1_c = children_w1['any_mh_condition']
_, X_test_w1_c, _, y_test_w1_c = train_test_split(
    X_w1_c, y_w1_c, test_size=0.2, random_state=42, stratify=y_w1_c)

# Scale using Wave 1 fitted scalers
X_test_w1_w_sc = scaler_w.transform(X_test_w1_w)
X_test_w1_c_sc = scaler_c.transform(X_test_w1_c)

# Predict on Wave 1 test set
prob_w1_w = model_w.predict_proba(X_test_w1_w_sc)[:, 1]
prob_w1_c = model_c.predict_proba(X_test_w1_c_sc)[:, 1]

auc_w1_w = roc_auc_score(y_test_w1_w, prob_w1_w)
auc_w1_c = roc_auc_score(y_test_w1_c, prob_w1_c)

fpr_w1_w, tpr_w1_w, _ = roc_curve(y_test_w1_w, prob_w1_w)
fpr_w1_c, tpr_w1_c, _ = roc_curve(y_test_w1_c, prob_w1_c)

print(f"  Wave 1 Women  AUC: {auc_w1_w:.3f}  (expected 0.826)")
print(f"  Wave 1 Children AUC: {auc_w1_c:.3f}  (expected 0.781)")

# ── Load Wave 2 validation data ────────────────────────────────────────────────
print("Loading Wave 2 data...")
women_w2    = pd.read_csv(WAVE2_WOMEN_PATH)
children_w2 = pd.read_csv(WAVE2_CHILDREN_PATH)

X_w2_w = women_w2[features_w].apply(pd.to_numeric, errors='coerce').fillna(0)
y_w2_w = women_w2['any_mh_condition']

X_w2_c = children_w2[features_c].apply(pd.to_numeric, errors='coerce').fillna(0)
y_w2_c = children_w2['any_mh_condition']

# Scale using LOCKED Wave 1 scalers (no refit)
X_w2_w_sc = scaler_w.transform(X_w2_w)
X_w2_c_sc = scaler_c.transform(X_w2_c)

prob_w2_w = model_w.predict_proba(X_w2_w_sc)[:, 1]
prob_w2_c = model_c.predict_proba(X_w2_c_sc)[:, 1]

auc_w2_w = roc_auc_score(y_w2_w, prob_w2_w)
auc_w2_c = roc_auc_score(y_w2_c, prob_w2_c)

fpr_w2_w, tpr_w2_w, _ = roc_curve(y_w2_w, prob_w2_w)
fpr_w2_c, tpr_w2_c, _ = roc_curve(y_w2_c, prob_w2_c)

print(f"  Wave 2 Women  AUC: {auc_w2_w:.3f}  (expected 0.737)")
print(f"  Wave 2 Children AUC: {auc_w2_c:.3f}  (expected 0.770)")

# ── Plot ───────────────────────────────────────────────────────────────────────
print("Generating figure...")

plt.rcParams.update({
    'font.family':  'DejaVu Sans',
    'font.size':    11,
    'figure.dpi':   300,
    'savefig.dpi':  300,
})

BLUE   = '#1f77b4'   # Wave 1
ORANGE = '#ff7f0e'   # Wave 2
GREY   = '#888888'   # Random diagonal

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

for ax, (fpr1, tpr1, auc1, fpr2, tpr2, auc2, title, n1, n2) in zip(
    axes,
    [
        (fpr_w1_w, tpr_w1_w, auc_w1_w,
         fpr_w2_w, tpr_w2_w, auc_w2_w,
         'Women', 60, 156),
        (fpr_w1_c, tpr_w1_c, auc_w1_c,
         fpr_w2_c, tpr_w2_c, auc_w2_c,
         'Children', 62, 155),
    ]
):
    ax.plot([0, 1], [0, 1], color=GREY, linestyle='--',
            linewidth=1.2, label='Random chance', zorder=1)
    ax.plot(fpr1, tpr1, color=BLUE, linewidth=2.5,
            label=f'Wave 1 test set  (AUC = {auc1:.3f}, n = {n1})', zorder=3)
    ax.plot(fpr2, tpr2, color=ORANGE, linewidth=2.5,
            label=f'Wave 2 validation (AUC = {auc2:.3f}, n = {n2})', zorder=2)

    delta = auc2 - auc1
    sign  = '+' if delta >= 0 else ''
    ax.set_title(f'{title}\n$\\Delta$AUC = {sign}{delta:.3f}',
                 fontsize=13, fontweight='bold', pad=10)
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.legend(loc='lower right', fontsize=10, framealpha=0.9)
    ax.grid(True, alpha=0.25, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

fig.suptitle('ROC Curves: Wave 1 Development vs. Wave 2 External Validation\n'
             '(Elastic Net, locked models, no retraining)',
             fontsize=13, fontweight='bold', y=1.02)

plt.tight_layout()
plt.savefig(OUTPUT_PATH, dpi=300, bbox_inches='tight', facecolor='white')
plt.close()

print(f"\n✓ Figure saved: {OUTPUT_PATH}")
print("  Copy to your figures/ directory alongside the LaTeX file.")

'''
================================================================================
WAVE 2 CONSENSUS SCORE CALCULATOR
================================================================================
✓ Loaded locked models from: output/locked_models/wave1_LOCKED_models_2025-11-22.pkl
✓ Loaded Wave 2 validation data

Processing WOMEN...
  ✓ Calculated SHAP for Random_Forest
  ✓ Calculated SHAP for XGBoost
  ✓ Calculated SHAP for CatBoost

Processing CHILDREN...
  ✓ Calculated SHAP for Random_Forest
  ✓ Calculated SHAP for XGBoost
  ✓ Calculated SHAP for CatBoost

================================================================================
TABLE 5: WAVE 2 CONSENSUS SCORES (READY FOR LATEX)
================================================================================

WOMEN - WAVE 2 TOP 5:
 Rank              Feature  Mean_Importance
    1         dv_frequency            0.893
    2           dv_6months            0.812
    3          dv_physical            0.431
    4 duration_stay_months            0.409
    5                  Age            0.395

CHILDREN - WAVE 2 TOP 5:
 Rank             Feature  Mean_Importance
    1         sought_help            0.858
    2                 Age            0.856
    3 help_barrier_stigma            0.285
    4        dv_frequency            0.279
    5         perp_parent            0.263

✓ Full consensus tables saved to output/wave2_validation/shap/
'''