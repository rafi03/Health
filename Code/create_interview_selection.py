"""
================================================================================
INTERVIEW PARTICIPANT SELECTION - WAVE 2 STRATIFIED SAMPLING
================================================================================
Purpose: Select 30 Wave 2 participants for semi-structured interviews based on
         model prediction accuracy (concordant, false positive, false negative)

Author: Research Team  
Date: December 30, 2025

Strategy:
- Women: 15 interviews (5 per group)
- Children: 15 interviews (5 per group)

Groups:
- A: High predicted + High actual (Concordant - understand typical pathway)
- B: High predicted + Low actual (False Positive - identify protective factors)
- C: Low predicted + High actual (False Negative - uncover hidden risks)
================================================================================
"""

import pandas as pd
import numpy as np
from pathlib import Path

print("=" * 80)
print("INTERVIEW PARTICIPANT SELECTION - STRATIFIED SAMPLING")
print("=" * 80)
print()

# Create output directory
Path('output/wave2/interview_selection').mkdir(parents=True, exist_ok=True)

# ============================================================================
# STEP 1: LOAD DATA AND PREDICTIONS
# ============================================================================

print("[STEP 1] Loading Wave 2 data and predictions...")

# Load Wave 2 cleaned data with all variables
women_w2 = pd.read_csv('output/wave2/women_wave2_cleaned_scored.csv')
children_w2 = pd.read_csv('output/wave2/children_wave2_cleaned_scored.csv')

print(f"  Women: {len(women_w2)} participants")
print(f"  Children: {len(children_w2)} participants")

# Note: We need to re-run validation to save predictions
# For now, let's recreate them from the validation script logic

# Load locked models
import pickle
import glob

locked_files = glob.glob('output/locked_models/wave1_LOCKED_models_*.pkl')
if not locked_files:
    raise FileNotFoundError("No locked model file found!")

with open(locked_files[0], 'rb') as f:
    locked_package = pickle.load(f)

# Extract model components
model_women = locked_package['primary_model']['women']['model']
scaler_women = locked_package['primary_model']['women']['scaler']
features_women = locked_package['primary_model']['women']['features']

model_children = locked_package['primary_model']['children']['model']
scaler_children = locked_package['primary_model']['children']['scaler']
features_children = locked_package['primary_model']['children']['features']

print("  ✓ Locked models loaded")

# ============================================================================
# STEP 2: GENERATE PREDICTIONS
# ============================================================================

print("\n[STEP 2] Generating predictions for stratification...")

# Women predictions
X_women = women_w2[features_women]
X_women_scaled = scaler_women.transform(X_women)
y_women_pred_prob = model_women.predict_proba(X_women_scaled)[:, 1]
y_women_pred_class = (y_women_pred_prob >= 0.5).astype(int)
y_women_actual = women_w2['any_mh_condition'].values

# Children predictions  
X_children = children_w2[features_children]
X_children_scaled = scaler_children.transform(X_children)
y_children_pred_prob = model_children.predict_proba(X_children_scaled)[:, 1]
y_children_pred_class = (y_children_pred_prob >= 0.5).astype(int)
y_children_actual = children_w2['any_mh_condition'].values

print("  ✓ Predictions generated")

# ============================================================================
# STEP 3: STRATIFIED SELECTION FUNCTION
# ============================================================================

def select_interview_participants(df, pred_prob, pred_class, actual, 
                                  population_name, n_per_group=5):
    """
    Select interview participants stratified by prediction accuracy
    
    Parameters:
    -----------
    df : DataFrame
        Full dataset with all variables
    pred_prob : array
        Predicted probabilities from model
    pred_class : array
        Predicted classes (0/1)
    actual : array
        Actual outcomes (0/1)
    population_name : str
        'Women' or 'Children'
    n_per_group : int
        Number per stratification group (default 5)
    
    Returns:
    --------
    DataFrame with selected participants and rationale
    """
    
    df_select = df.copy()
    df_select['predicted_prob'] = pred_prob
    df_select['predicted_class'] = pred_class
    df_select['actual_outcome'] = actual
    
    # Group A: True Positives (High pred + High actual)
    group_a = df_select[(df_select['predicted_class'] == 1) & 
                        (df_select['actual_outcome'] == 1)]
    
    if len(group_a) >= n_per_group:
        # Select highest confidence predictions
        group_a_selected = group_a.nlargest(n_per_group, 'predicted_prob')
    else:
        group_a_selected = group_a
        print(f"  ⚠️ Warning: Only {len(group_a)} available for Group A, need {n_per_group}")
    
    group_a_selected = group_a_selected.copy()
    group_a_selected['interview_group'] = 'A_Concordant_High'
    group_a_selected['rationale'] = 'Model correctly identified high risk - understand typical pathway'
    
    # Group B: False Positives (High pred + Low actual)
    group_b = df_select[(df_select['predicted_class'] == 1) & 
                        (df_select['actual_outcome'] == 0)]
    
    if len(group_b) >= n_per_group:
        group_b_selected = group_b.nlargest(n_per_group, 'predicted_prob')
    else:
        group_b_selected = group_b
        print(f"  ⚠️ Warning: Only {len(group_b)} available for Group B, need {n_per_group}")
    
    group_b_selected = group_b_selected.copy()
    group_b_selected['interview_group'] = 'B_False_Positive'
    group_b_selected['rationale'] = 'High DV exposure but resilient - identify protective factors'
    
    # Group C: False Negatives (Low pred + High actual)
    group_c = df_select[(df_select['predicted_class'] == 0) & 
                        (df_select['actual_outcome'] == 1)]
    
    if len(group_c) >= n_per_group:
        # Select lowest confidence predictions (furthest from threshold)
        group_c_selected = group_c.nsmallest(n_per_group, 'predicted_prob')
    else:
        group_c_selected = group_c
        print(f"  ⚠️ Warning: Only {len(group_c)} available for Group C, need {n_per_group}")
    
    group_c_selected = group_c_selected.copy()
    group_c_selected['interview_group'] = 'C_False_Negative'
    group_c_selected['rationale'] = 'Hidden mental health distress - uncover missed risk factors'
    
    # Combine all groups
    selected = pd.concat([group_a_selected, group_b_selected, group_c_selected])
    
    print(f"\n  {population_name} Selection:")
    print(f"    Group A (Concordant High): {len(group_a_selected)}")
    print(f"    Group B (False Positive): {len(group_b_selected)}")
    print(f"    Group C (False Negative): {len(group_c_selected)}")
    print(f"    TOTAL: {len(selected)}")
    
    return selected

# ============================================================================
# STEP 4: SELECT PARTICIPANTS
# ============================================================================

print("\n[STEP 3] Selecting interview participants (stratified)...")

women_interviews = select_interview_participants(
    women_w2, y_women_pred_prob, y_women_pred_class, y_women_actual,
    'Women', n_per_group=5
)

children_interviews = select_interview_participants(
    children_w2, y_children_pred_prob, y_children_pred_class, y_children_actual,
    'Children', n_per_group=5
)

# ============================================================================
# STEP 5: CREATE OUTPUT FILES
# ============================================================================

print("\n[STEP 4] Creating output files...")

# Key columns for field team
output_columns = [
    'interview_group',
    'rationale', 
    'predicted_prob',
    'predicted_class',
    'actual_outcome',
    # Demographics
    'Age',
    # Mental health scores
    'phq9_total', 'gad7_total', 'pcl5_total',
    'depression', 'anxiety', 'ptsd', 'any_mh_condition',
    # DV exposure
    'dv_12months', 'dv_6months', 'dv_3months',
    'dv_frequency', 'dv_physical', 'dv_emotional', 'dv_sexual',
    # New features (if available)
    'sleep_duration', 'forced_intimate_acts', 'religiosity'
]

# Women output
women_output_cols = [c for c in output_columns if c in women_interviews.columns]
women_interviews_clean = women_interviews[women_output_cols].copy()

# Add household identifier (row index from original data)
women_interviews_clean.insert(0, 'participant_id', women_interviews.index)
women_interviews_clean.insert(0, 'household_id', 
                               ['W2_WOMEN_' + str(i).zfill(3) for i in women_interviews.index])

# Children output
children_output_cols = [c for c in output_columns if c in children_interviews.columns]
children_interviews_clean = children_interviews[children_output_cols].copy()

children_interviews_clean.insert(0, 'participant_id', children_interviews.index)
children_interviews_clean.insert(0, 'household_id', 
                                  ['W2_CHILDREN_' + str(i).zfill(3) for i in children_interviews.index])

# Save selection lists
women_interviews_clean.to_csv('output/wave2/interview_selection/women_interview_list.csv', index=False)
children_interviews_clean.to_csv('output/wave2/interview_selection/children_interview_list.csv', index=False)

print("  ✓ Interview selection lists saved")
print("\n  Files created:")
print("    - output/wave2/interview_selection/women_interview_list.csv")
print("    - output/wave2/interview_selection/children_interview_list.csv")

# ============================================================================
# STEP 6: CREATE FIELD TEAM SUMMARY
# ============================================================================

print("\n[STEP 5] Creating field team summary...")

summary_report = f"""
================================================================================
INTERVIEW PARTICIPANT SELECTION SUMMARY
================================================================================
Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}

SAMPLE STRATIFICATION STRATEGY
================================================================================

Total Interviews: 30
- Women: 15 interviews
- Children: 15 interviews

Stratification Groups (5 per group, both populations):
- Group A: Concordant High (Model predicted high + Actually high)
- Group B: False Positive (Model predicted high + Actually low)  
- Group C: False Negative (Model predicted low + Actually high)

WOMEN SELECTION (n={len(women_interviews)})
================================================================================

Group A - Concordant High (n={len(women_interviews[women_interviews['interview_group']=='A_Concordant_High'])})
Purpose: Understand typical DV → mental health pathway
Selection: Highest predicted probabilities among true positives
Profile: High DV exposure + High mental health symptoms

Group B - False Positive (n={len(women_interviews[women_interviews['interview_group']=='B_False_Positive'])})
Purpose: Identify protective factors and resilience mechanisms
Selection: Highest predicted probabilities among false positives
Profile: High DV exposure BUT resilient (low/no mental health symptoms)
Key Questions: What protects them? Social support? Religious coping?

Group C - False Negative (n={len(women_interviews[women_interviews['interview_group']=='C_False_Negative'])})
Purpose: Uncover hidden risk factors and barriers to disclosure
Selection: Lowest predicted probabilities among false negatives
Profile: Low reported DV BUT high mental health symptoms
Key Questions: Hidden stressors? Underreporting? Other trauma?

CHILDREN SELECTION (n={len(children_interviews)})
================================================================================

Group A - Concordant High (n={len(children_interviews[children_interviews['interview_group']=='A_Concordant_High'])})
Purpose: Understand typical DV witnessing → mental health pathway
Profile: High DV exposure + High mental health symptoms

Group B - False Positive (n={len(children_interviews[children_interviews['interview_group']=='B_False_Positive'])})
Purpose: Identify protective factors (religiosity, social support)
Profile: High DV exposure BUT resilient
Key Questions: Religious coping? Friend support? School as refuge?

Group C - False Negative (n={len(children_interviews[children_interviews['interview_group']=='C_False_Negative'])})
Purpose: Uncover hidden distress and disclosure barriers
Profile: Low reported DV BUT high mental health symptoms
Key Questions: School problems? Peer issues? Underreporting DV?

FIELD PROCEDURES
================================================================================

Contact Process:
1. Use household_id to locate participants
2. Obtain informed consent (separate for children + parent)
3. Schedule interview in private, safe location
4. Ensure confidentiality and voluntary participation

Interview Duration:
- Women: 45-60 minutes
- Children: 30-45 minutes

Compensation:
- As per ethics protocol (e.g., 500 BDT + refreshments)

Safety Protocol:
- Have mental health referral list ready
- Assess emotional state before/during/after
- Provide immediate support if distressed
- Follow mandatory reporting guidelines

INTERVIEW GUIDES
================================================================================

See separate files:
- interview_guide_women.docx
- interview_guide_children.docx

Key Topics to Explore:

Women:
1. Sleep patterns and quality (why #1 predictor?)
2. Domestic violence experiences and coping
3. Forced intimate acts (sensitive - build rapport first)
4. Social support networks
5. Religious beliefs and practices
6. Mental health symptoms and help-seeking

Children:
1. Daily life and sleep patterns
2. Family relationships and safety
3. Feelings and worries
4. Religious practices and hope for future
5. School experiences
6. Coping strategies

ANALYSIS PLAN
================================================================================

Coding Framework:
- Deductive: Test pre-specified hypotheses (H1-H5)
- Inductive: Identify emergent themes

Hypotheses:
H1: Sleep disruption = symptom + cause
H2: Social support buffers DV impact
H3: Forced intimate acts underreported
H4: Religiosity provides meaning/hope for children
H5: Camp-level differences in services

Integration:
- Create joint display tables (quant + qual)
- Use quotes to illustrate mechanisms
- Develop conceptual pathway models

FILES CREATED
================================================================================

Selection Lists:
- output/wave2/interview_selection/women_interview_list.csv
- output/wave2/interview_selection/children_interview_list.csv

This Summary:
- output/wave2/interview_selection/selection_summary.txt

================================================================================
END OF SUMMARY
================================================================================
"""

with open('output/wave2/interview_selection/selection_summary.txt', 'w') as f:
    f.write(summary_report)

print("  ✓ Field team summary saved")

# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "=" * 80)
print("INTERVIEW SELECTION COMPLETE")
print("=" * 80)

print(f"\nTotal participants selected: {len(women_interviews) + len(children_interviews)}")
print(f"  Women: {len(women_interviews)}")
print(f"  Children: {len(children_interviews)}")

print("\n📋 Next Steps:")
print("  1. Review selection lists in Excel/CSV")
print("  2. Share with field team")
print("  3. Schedule interviews (January 2026)")
print("  4. Use interview guides for data collection")
print("  5. Transcribe and code interviews")
print("  6. Integrate findings into manuscript Discussion")

print("\n✓ Files ready for field team!")
print("=" * 80)
