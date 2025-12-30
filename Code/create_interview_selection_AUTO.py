"""
================================================================================
INTERVIEW PARTICIPANT SELECTION - AUTO-DETECT HOUSEHOLD IDs
================================================================================
Purpose: Automatically detect and use actual household IDs from Wave 2 data
         Falls back to showing all columns if auto-detection fails

Author: Research Team
Date: December 30, 2025

This version attempts to automatically find household ID columns
================================================================================
"""

import pandas as pd
import numpy as np
from pathlib import Path
import sys

print("=" * 80)
print("INTERVIEW SELECTION - AUTO-DETECT HOUSEHOLD IDs")
print("=" * 80)
print()

# Create output directory
Path('output/wave2/interview_selection').mkdir(parents=True, exist_ok=True)

# ============================================================================
# LOAD DATA
# ============================================================================

print("[STEP 1] Loading Wave 2 data...")

try:
    women_w2 = pd.read_csv('output/wave2/women_wave2_cleaned_scored.csv')
    children_w2 = pd.read_csv('output/wave2/children_wave2_cleaned_scored.csv')
    print(f"  ✓ Women: {len(women_w2)} participants, {len(women_w2.columns)} columns")
    print(f"  ✓ Children: {len(children_w2)} participants, {len(children_w2.columns)} columns")
except FileNotFoundError:
    print("\n❌ ERROR: Wave 2 cleaned data not found!")
    print("  Please run wave2_preprocessing_CORRECTED.py first")
    sys.exit(1)

# ============================================================================
# AUTO-DETECT ID COLUMNS
# ============================================================================

print("\n[STEP 2] Auto-detecting household ID columns...")

def find_id_column(df, population_name):
    """
    Intelligently detect the most likely household/respondent ID column
    """
    
    # Priority 1: Exact common names
    priority_names = [
        "Unique Household Number", 'household_id', 'Household_ID', 'HH_ID', 'hhid', 'HHID',
        'respondent_id', 'Respondent_ID', 'resp_id'
    ]
    
    for name in priority_names:
        if name in df.columns:
            print(name)
            return name, False
            # Check if it has unique values (good ID)
            if df[name].nunique() == len(df):
                print(f"  {population_name}: Found '{name}' (unique values ✓)")
                return name, False
            else:
                print(f"  {population_name}: Found '{name}' but has duplicates (⚠️)")
    
    # Priority 2: Columns with 'id' in name (but not wave2_id or similar)
    # id_candidates = [col for col in df.columns 
    #                  if 'id' in col.lower() and 'wave' not in col.lower()]
    
    # for candidate in id_candidates:
    #     if df[candidate].nunique() == len(df):
    #         print(f"  {population_name}: Found '{candidate}' (unique values ✓)")
    #         return candidate, False
    
    # # Priority 3: First column if it looks like an ID
    # first_col = df.columns[0]
    # if df[first_col].nunique() == len(df) and df[first_col].dtype in ['int64', 'object']:
    #     print(f"  {population_name}: Using first column '{first_col}' (unique values ✓)")
    #     return first_col, False
    
    # No ID found
    # print(f"  {population_name}: ⚠️  Could not auto-detect unique ID column")
    # print(f"    Available columns: {list(df.columns[:15])}...")
    # return None, True

women_id_col, women_no_id = find_id_column(women_w2, "WOMEN")
children_id_col, children_no_id = find_id_column(children_w2, "CHILDREN")

# If no ID found, show options and exit with instructions
if women_no_id or children_no_id:
    print("\n" + "=" * 80)
    print("⚠️  MANUAL INTERVENTION NEEDED")
    print("=" * 80)
    print("\nCould not auto-detect household ID columns.")
    print("Please run the interactive version instead:")
    print("  python create_interview_selection_with_actual_ids.py")
    print("\nOr manually specify the ID column names in the code.")
    
    if women_no_id:
        print(f"\nWomen columns: {list(women_w2.columns[:20])}")
    if children_no_id:
        print(f"\nChildren columns: {list(children_w2.columns[:20])}")
    
    sys.exit(1)

print(f"\n✓ Will use these ID columns:")
print(f"  Women:    {women_id_col}")
print(f"  Children: {children_id_col}")

# Show sample IDs
print(f"\n  Sample women IDs: {women_w2[women_id_col].head(3).tolist()}")
print(f"  Sample children IDs: {children_w2[children_id_col].head(3).tolist()}")

# ============================================================================
# LOAD MODELS AND PREDICT
# ============================================================================

print("\n[STEP 3] Loading models and generating predictions...")

import pickle
import glob

locked_files = glob.glob('output/locked_models/wave1_LOCKED_models_*.pkl')
if not locked_files:
    print("❌ ERROR: No locked model file found!")
    sys.exit(1)

with open(locked_files[0], 'rb') as f:
    locked_package = pickle.load(f)

model_women = locked_package['primary_model']['women']['model']
scaler_women = locked_package['primary_model']['women']['scaler']
features_women = locked_package['primary_model']['women']['features']

model_children = locked_package['primary_model']['children']['model']
scaler_children = locked_package['primary_model']['children']['scaler']
features_children = locked_package['primary_model']['children']['features']

# Generate predictions
X_women = women_w2[features_women]
X_women_scaled = scaler_women.transform(X_women)
y_women_pred_prob = model_women.predict_proba(X_women_scaled)[:, 1]
y_women_pred_class = (y_women_pred_prob >= 0.5).astype(int)
y_women_actual = women_w2['any_mh_condition'].values

X_children = children_w2[features_children]
X_children_scaled = scaler_children.transform(X_children)
y_children_pred_prob = model_children.predict_proba(X_children_scaled)[:, 1]
y_children_pred_class = (y_children_pred_prob >= 0.5).astype(int)
y_children_actual = children_w2['any_mh_condition'].values

print("  ✓ Predictions generated")

# ============================================================================
# STRATIFIED SELECTION
# ============================================================================

print("\n[STEP 4] Selecting interview participants (stratified by accuracy)...")

def select_stratified(df, pred_prob, pred_class, actual, id_col, pop_name, n=5):
    """Select participants stratified by prediction accuracy"""
    
    df = df.copy()
    df['pred_prob'] = pred_prob
    df['pred_class'] = pred_class
    df['actual'] = actual
    df['HOUSEHOLD_ID'] = df[id_col]
    
    # Group A: True Positive
    group_a = df[(df['pred_class'] == 1) & (df['actual'] == 1)]
    group_a = group_a.nlargest(min(n, len(group_a)), 'pred_prob')
    group_a['group'] = 'A_Concordant_High'
    group_a['purpose'] = 'Typical DV→MH pathway'
    
    # Group B: False Positive
    group_b = df[(df['pred_class'] == 1) & (df['actual'] == 0)]
    group_b = group_b.nlargest(min(n, len(group_b)), 'pred_prob')
    group_b['group'] = 'B_False_Positive'
    group_b['purpose'] = 'Resilient - identify protective factors'
    
    # Group C: False Negative
    group_c = df[(df['pred_class'] == 0) & (df['actual'] == 1)]
    group_c = group_c.nsmallest(min(n, len(group_c)), 'pred_prob')
    group_c['group'] = 'C_False_Negative'
    group_c['purpose'] = 'Hidden distress - uncover missed risks'
    
    selected = pd.concat([group_a, group_b, group_c])
    
    print(f"\n  {pop_name}:")
    print(f"    Group A: {len(group_a)} | Group B: {len(group_b)} | Group C: {len(group_c)}")
    print(f"    Total: {len(selected)}")
    
    return selected

women_selected = select_stratified(women_w2, y_women_pred_prob, y_women_pred_class, 
                                    y_women_actual, women_id_col, 'WOMEN', n=5)

children_selected = select_stratified(children_w2, y_children_pred_prob, y_children_pred_class,
                                      y_children_actual, children_id_col, 'CHILDREN', n=5)

# ============================================================================
# CREATE OUTPUT FILES
# ============================================================================

print("\n[STEP 5] Creating output files...")

# Essential columns for field team
essential = ['HOUSEHOLD_ID', 'group', 'purpose', 'pred_prob', 'actual',
             'Age', 'phq9_total', 'gad7_total', 'pcl5_total',
             'any_mh_condition', 'depression', 'anxiety', 'ptsd',
             'dv_12months', 'dv_frequency', 'dv_physical', 'dv_sexual']

# Add new features if available
new_feat = ['sleep_duration', 'forced_intimate_acts', 'religiosity', 
            'relationship_quality']

# Women export
women_cols = [c for c in essential if c in women_selected.columns]
women_cols.extend([c for c in new_feat if c in women_selected.columns])
women_export = women_selected[women_cols].copy()
women_export.insert(1, 'ID_COLUMN_NAME', women_id_col)  # Document which column is the ID

# Children export
children_cols = [c for c in essential if c in children_selected.columns]
if 'gender_numeric' in children_selected.columns:
    children_cols.insert(4, 'gender_numeric')
children_cols.extend([c for c in new_feat if c in children_selected.columns])
children_export = children_selected[children_cols].copy()
children_export.insert(1, 'ID_COLUMN_NAME', children_id_col)

# Save files
women_export.to_csv('output/wave2/interview_selection/WOMEN_interview_list.csv', index=False)
children_export.to_csv('output/wave2/interview_selection/CHILDREN_interview_list.csv', index=False)

# Save complete records
women_selected.to_csv('output/wave2/interview_selection/WOMEN_complete.csv', index=False)
children_selected.to_csv('output/wave2/interview_selection/CHILDREN_complete.csv', index=False)

print("  ✓ Files saved:")
print("    - WOMEN_interview_list.csv (field team)")
print("    - CHILDREN_interview_list.csv (field team)")
print("    - WOMEN_complete.csv (full records)")
print("    - CHILDREN_complete.csv (full records)")

# ============================================================================
# CREATE SUMMARY
# ============================================================================

summary = f"""
================================================================================
INTERVIEW PARTICIPANT SELECTION SUMMARY
================================================================================
Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}

HOUSEHOLD ID COLUMNS USED
================================================================================
Women:    {women_id_col}
Children: {children_id_col}

Sample IDs:
  Women:    {women_selected['HOUSEHOLD_ID'].head(3).tolist()}
  Children: {children_selected['HOUSEHOLD_ID'].head(3).tolist()}

PARTICIPANTS SELECTED
================================================================================
Total: {len(women_selected) + len(children_selected)} interviews

Women (n={len(women_selected)}):
  Group A (Concordant High): {len(women_selected[women_selected['group']=='A_Concordant_High'])}
  Group B (False Positive):  {len(women_selected[women_selected['group']=='B_False_Positive'])}
  Group C (False Negative):  {len(women_selected[women_selected['group']=='C_False_Negative'])}

Children (n={len(children_selected)}):
  Group A (Concordant High): {len(children_selected[children_selected['group']=='A_Concordant_High'])}
  Group B (False Positive):  {len(children_selected[children_selected['group']=='B_False_Positive'])}
  Group C (False Negative):  {len(children_selected[children_selected['group']=='C_False_Negative'])}

STRATIFICATION GROUPS
================================================================================

GROUP A - Concordant High Risk
- Model predicted high + Actually high
- Purpose: Understand typical DV to mental health pathway
- Interview: How does violence affect you? Daily experiences?

GROUP B - False Positive (Resilient)
- Model predicted high + Actually low  
- Purpose: Identify protective factors
- Interview: What keeps you strong? Support systems? Coping?

GROUP C - False Negative (Hidden)
- Model predicted low + Actually high
- Purpose: Uncover hidden stressors
- Interview: What worries you? Barriers to disclosure?

FILES CREATED
================================================================================
1. WOMEN_interview_list.csv - Main file for women interviews
2. CHILDREN_interview_list.csv - Main file for children interviews
3. WOMEN_complete.csv - Complete records with all variables
4. CHILDREN_complete.csv - Complete records with all variables
5. SUMMARY.txt - This file

NEXT STEPS
================================================================================
1. Open CSV files to verify household IDs match your records
2. Share with field team
3. Schedule interviews (January 2026)
4. Follow interview protocols
5. Transcribe and analyze

================================================================================
"""

with open('output/wave2/interview_selection/SUMMARY.txt', 'w') as f:
    f.write(summary)

# ============================================================================
# FINAL OUTPUT
# ============================================================================

print("\n" + "=" * 80)
print("✅ INTERVIEW SELECTION COMPLETE")
print("=" * 80)

print(f"\n📊 Selected {len(women_selected) + len(children_selected)} participants total")
print(f"  Women: {len(women_selected)} | Children: {len(children_selected)}")

print(f"\n🆔 Using ACTUAL household IDs:")
print(f"  Women column: {women_id_col}")
print(f"  Children column: {children_id_col}")

print(f"\n📂 Files in: output/wave2/interview_selection/")
print(f"  Main: WOMEN_interview_list.csv, CHILDREN_interview_list.csv")
print(f"  Reference: WOMEN_complete.csv, CHILDREN_complete.csv")
print(f"  Guide: SUMMARY.txt")

print("\n✓ Ready for field team!")
print("=" * 80)
