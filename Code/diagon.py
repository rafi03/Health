"""
Diagnostic script to check data dimensions in Day 3 process
Run this to understand where the dimension mismatch occurs
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

print("="*80)
print("DAY 3 DIMENSION DIAGNOSTIC")
print("="*80)

# Load data
women_ml = pd.read_csv('output/women_wave1_ml_ready.csv')
children_ml = pd.read_csv('output/children_wave1_ml_ready.csv')

print(f"\nData loaded:")
print(f"  Women: {women_ml.shape}")
print(f"  Children: {children_ml.shape}")

# Define features
base_features_women = [
    'dv_12months', 'dv_6months', 'dv_3months',
    'dv_physical', 'dv_emotional', 'dv_sexual', 'dv_economic',
    'dv_frequency',
    'perp_intimate_partner', 'perp_parent', 'perp_inlaw', 'perp_other',
    'sought_help', 'help_barrier_stigma', 'help_barrier_fear',
    'Age', 'Household Size', 'duration_stay_months'
]

base_features_children = [
    'dv_12months', 'dv_6months', 'dv_3months',
    'dv_physical', 'dv_emotional', 'dv_sexual', 'dv_economic',
    'dv_frequency',
    'perp_intimate_partner', 'perp_parent', 'perp_inlaw', 'perp_other',
    'sought_help', 'help_barrier_stigma', 'help_barrier_fear',
    'Age', 'gender_numeric'
]

primary_outcome = 'any_mh_condition'

print(f"\n{'='*60}")
print("FEATURE LISTS")
print(f"{'='*60}")
print(f"Women features defined: {len(base_features_women)}")
for i, f in enumerate(base_features_women, 1):
    print(f"  {i:2d}. {f}")

print(f"\nChildren features defined: {len(base_features_children)}")
for i, f in enumerate(base_features_children, 1):
    print(f"  {i:2d}. {f}")

# Check if columns exist in data
print(f"\n{'='*60}")
print("CHECKING DATA AVAILABILITY")
print(f"{'='*60}")

print("\nWomen - checking if all features exist in dataset:")
for feat in base_features_women:
    exists = feat in women_ml.columns
    print(f"  {feat:30s} {'✓' if exists else '❌ MISSING'}")

print("\nChildren - checking if all features exist in dataset:")
for feat in base_features_children:
    exists = feat in children_ml.columns
    print(f"  {feat:30s} {'✓' if exists else '❌ MISSING'}")

# Create train/test splits
print(f"\n{'='*60}")
print("TRAIN-TEST SPLIT")
print(f"{'='*60}")

X_women = women_ml[base_features_women]
y_women = women_ml[primary_outcome]

X_train_women, X_test_women, y_train_women, y_test_women = train_test_split(
    X_women, y_women, test_size=0.2, stratify=y_women, random_state=42
)

print(f"\nWomen:")
print(f"  X_train shape: {X_train_women.shape}")
print(f"  X_test shape: {X_test_women.shape}")

X_children = children_ml[base_features_children]
y_children = children_ml[primary_outcome]

X_train_children, X_test_children, y_train_children, y_test_children = train_test_split(
    X_children, y_children, test_size=0.2, stratify=y_children, random_state=42
)

print(f"\nChildren:")
print(f"  X_train shape: {X_train_children.shape}")
print(f"  X_test shape: {X_test_children.shape}")

# Check variance before scaling
print(f"\n{'='*60}")
print("VARIANCE BEFORE SCALING")
print(f"{'='*60}")

print("\nWomen - Raw variance:")
w_var = X_train_women.var()
for feat, var in w_var.items():
    zero = " ⚠️ NEAR ZERO" if var < 1e-10 else ""
    print(f"  {feat:30s} {var:15.10f}{zero}")

print("\nChildren - Raw variance:")
c_var = X_train_children.var()
for feat, var in c_var.items():
    zero = " ⚠️ NEAR ZERO" if var < 1e-10 else ""
    print(f"  {feat:30s} {var:15.10f}{zero}")

# Scale and check variance
print(f"\n{'='*60}")
print("AFTER SCALING")
print(f"{'='*60}")

# Women
scaler_w = StandardScaler()
X_train_women_scaled = scaler_w.fit_transform(X_train_women)
X_test_women_scaled = scaler_w.transform(X_test_women)

print(f"\nWomen scaled:")
print(f"  X_train_scaled shape: {X_train_women_scaled.shape}")
print(f"  X_test_scaled shape: {X_test_women_scaled.shape}")

w_scaled_var = np.var(X_train_women_scaled, axis=0)
zero_var_mask_w = w_scaled_var > 1e-10
dropped_w = [feat for i, feat in enumerate(base_features_women) if not zero_var_mask_w[i]]
kept_w = [feat for i, feat in enumerate(base_features_women) if zero_var_mask_w[i]]

print(f"\nWomen - Scaled variance:")
for i, (feat, var) in enumerate(zip(base_features_women, w_scaled_var)):
    zero = " ❌ ZERO VARIANCE - WILL DROP" if var <= 1e-10 else ""
    print(f"  {i+1:2d}. {feat:30s} {var:15.10f}{zero}")

print(f"\nWomen - Features to keep: {len(kept_w)}")
print(f"Women - Features to drop: {len(dropped_w)}")
if dropped_w:
    print(f"  Dropped: {dropped_w}")

# Children
scaler_c = StandardScaler()
X_train_children_scaled = scaler_c.fit_transform(X_train_children)
X_test_children_scaled = scaler_c.transform(X_test_children)

print(f"\nChildren scaled:")
print(f"  X_train_scaled shape: {X_train_children_scaled.shape}")
print(f"  X_test_scaled shape: {X_test_children_scaled.shape}")

c_scaled_var = np.var(X_train_children_scaled, axis=0)
zero_var_mask_c = c_scaled_var > 1e-10
dropped_c = [feat for i, feat in enumerate(base_features_children) if not zero_var_mask_c[i]]
kept_c = [feat for i, feat in enumerate(base_features_children) if zero_var_mask_c[i]]

print(f"\nChildren - Scaled variance:")
for i, (feat, var) in enumerate(zip(base_features_children, c_scaled_var)):
    zero = " ❌ ZERO VARIANCE - WILL DROP" if var <= 1e-10 else ""
    print(f"  {i+1:2d}. {feat:30s} {var:15.10f}{zero}")

print(f"\nChildren - Features to keep: {len(kept_c)}")
print(f"Children - Features to drop: {len(dropped_c)}")
if dropped_c:
    print(f"  Dropped: {dropped_c}")

# Apply filtering if needed
print(f"\n{'='*60}")
print("AFTER FILTERING (if needed)")
print(f"{'='*60}")

if dropped_w:
    X_train_women_scaled = X_train_women_scaled[:, zero_var_mask_w]
    X_test_women_scaled = X_test_women_scaled[:, zero_var_mask_w]
    print(f"\nWomen - Applied filtering:")
    print(f"  X_train_scaled shape: {X_train_women_scaled.shape}")
    print(f"  X_test_scaled shape: {X_test_women_scaled.shape}")
else:
    print(f"\nWomen - No filtering needed")
    print(f"  X_train_scaled shape: {X_train_women_scaled.shape}")
    print(f"  X_test_scaled shape: {X_test_women_scaled.shape}")

if dropped_c:
    X_train_children_scaled = X_train_children_scaled[:, zero_var_mask_c]
    X_test_children_scaled = X_test_children_scaled[:, zero_var_mask_c]
    print(f"\nChildren - Applied filtering:")
    print(f"  X_train_scaled shape: {X_train_children_scaled.shape}")
    print(f"  X_test_scaled shape: {X_test_children_scaled.shape}")
else:
    print(f"\nChildren - No filtering needed")
    print(f"  X_train_scaled shape: {X_train_children_scaled.shape}")
    print(f"  X_test_scaled shape: {X_test_children_scaled.shape}")

# Summary
print(f"\n{'='*60}")
print("SUMMARY - WHAT SHOULD BE PASSED TO MODELS")
print(f"{'='*60}")

print(f"\nWomen:")
print(f"  features_actual: {kept_w}")
print(f"  len(features_actual): {len(kept_w)}")
print(f"  X_train_scaled.shape[1]: {X_train_women_scaled.shape[1]}")
print(f"  Match? {'✓ YES' if len(kept_w) == X_train_women_scaled.shape[1] else '❌ NO - THIS IS THE BUG!'}")

print(f"\nChildren:")
print(f"  features_actual: {kept_c}")
print(f"  len(features_actual): {len(kept_c)}")
print(f"  X_train_scaled.shape[1]: {X_train_children_scaled.shape[1]}")
print(f"  Match? {'✓ YES' if len(kept_c) == X_train_children_scaled.shape[1] else '❌ NO - THIS IS THE BUG!'}")

print(f"\n{'='*60}")
print("CONCLUSION")
print(f"{'='*60}")

print(f"\nFor training functions to work correctly:")
print(f"  - Pass len(features_actual) as n_features parameter")
print(f"  - This MUST match X_train_scaled.shape[1]")
print(f"  - If they don't match, there's a bug in the filtering logic")

print(f"\nExpected behavior:")
print(f"  Women: n_features={len(kept_w)}, X_train.shape[1]={X_train_women_scaled.shape[1]}")
print(f"  Children: n_features={len(kept_c)}, X_train.shape[1]={X_train_children_scaled.shape[1]}")