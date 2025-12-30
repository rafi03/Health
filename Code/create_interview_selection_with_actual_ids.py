"""
================================================================================
INTERVIEW PARTICIPANT SELECTION - WITH ACTUAL HOUSEHOLD IDs
================================================================================
Purpose: Select 30 Wave 2 participants using ACTUAL household IDs from data
         Preserves all original identifiers for field team to locate participants

Author: Research Team
Date: December 30, 2025

CRITICAL: This version preserves ACTUAL household IDs from your data collection
================================================================================
"""

import pandas as pd
import numpy as np
from pathlib import Path
import sys

print("=" * 80)
print("INTERVIEW PARTICIPANT SELECTION - ACTUAL HOUSEHOLD IDs")
print("=" * 80)
print()

# Create output directory
Path('output/wave2/interview_selection').mkdir(parents=True, exist_ok=True)

# ============================================================================
# STEP 1: LOAD DATA AND CHECK FOR ID COLUMNS
# ============================================================================

print("[STEP 1] Loading Wave 2 data and checking for ID columns...")

# Load Wave 2 cleaned data
try:
    women_w2 = pd.read_csv('output/wave2/women_wave2_cleaned_scored.csv')
    children_w2 = pd.read_csv('output/wave2/children_wave2_cleaned_scored.csv')
    print(f"  ✓ Women: {len(women_w2)} participants")
    print(f"  ✓ Children: {len(children_w2)} participants")
except FileNotFoundError as e:
    print(f"\n❌ ERROR: Cannot find Wave 2 cleaned data files")
    print(f"  Expected: output/wave2/women_wave2_cleaned_scored.csv")
    print(f"  Expected: output/wave2/children_wave2_cleaned_scored.csv")
    print(f"\nPlease ensure Wave 2 preprocessing has been completed!")
    sys.exit(1)

# Check for common ID column names
print("\n[STEP 2] Identifying household ID columns...")

common_id_names = [
    'household_id', 'Household_ID', 'HH_ID', 'hhid', 'HHID',
    'respondent_id', 'Respondent_ID', 'resp_id', 'ID', 'id',
    'participant_id', 'Participant_ID', 'case_id', 'Case_ID',
    'survey_id', 'Survey_ID', 'form_id', 'Form_ID'
]

# Find ID columns in women data
women_id_cols = [col for col in women_w2.columns if col in common_id_names]
# Also check for columns with 'id' in name (case insensitive)
women_id_cols.extend([col for col in women_w2.columns if 'id' in col.lower() and col not in women_id_cols])

print(f"\n  Women data columns: {len(women_w2.columns)} total")
if women_id_cols:
    print(f"  Potential ID columns found: {women_id_cols}")
else:
    print(f"  ⚠️  No obvious ID columns found")
    print(f"  First 10 columns: {list(women_w2.columns[:10])}")

# Find ID columns in children data
children_id_cols = [col for col in children_w2.columns if col in common_id_names]
children_id_cols.extend([col for col in children_w2.columns if 'id' in col.lower() and col not in children_id_cols])

print(f"\n  Children data columns: {len(children_w2.columns)} total")
if children_id_cols:
    print(f"  Potential ID columns found: {children_id_cols}")
else:
    print(f"  ⚠️  No obvious ID columns found")
    print(f"  First 10 columns: {list(children_w2.columns[:10])}")

# Ask user to confirm or specify ID column
print("\n" + "=" * 80)
print("IMPORTANT: Specify the household/respondent ID column name")
print("=" * 80)

if women_id_cols:
    print(f"\nFor WOMEN, found these potential ID columns: {women_id_cols}")
    print("If one of these is correct, enter its name exactly as shown.")
    print("If none are correct, enter the correct column name from your data.")
else:
    print(f"\nFor WOMEN, could not auto-detect ID columns.")
    print(f"Available columns: {list(women_w2.columns[:20])}...")
    print("Please enter the column name that contains household/respondent IDs.")

women_id_col = input("\nWomen ID column name (or press Enter to use row numbers): ").strip()

if not women_id_col:
    print("  → Will use row numbers as IDs (NOT RECOMMENDED for field work)")
    women_use_index = True
else:
    if women_id_col not in women_w2.columns:
        print(f"\n❌ ERROR: Column '{women_id_col}' not found in women data!")
        print(f"Available columns: {list(women_w2.columns)}")
        sys.exit(1)
    print(f"  ✓ Will use '{women_id_col}' as household ID")
    women_use_index = False

# Same for children
if children_id_cols:
    print(f"\nFor CHILDREN, found these potential ID columns: {children_id_cols}")
    print("If one of these is correct, enter its name exactly as shown.")
    print("If none are correct, enter the correct column name from your data.")
else:
    print(f"\nFor CHILDREN, could not auto-detect ID columns.")
    print(f"Available columns: {list(children_w2.columns[:20])}...")
    print("Please enter the column name that contains household/respondent IDs.")

children_id_col = input("\nChildren ID column name (or press Enter to use row numbers): ").strip()

if not children_id_col:
    print("  → Will use row numbers as IDs (NOT RECOMMENDED for field work)")
    children_use_index = True
else:
    if children_id_col not in children_w2.columns:
        print(f"\n❌ ERROR: Column '{children_id_col}' not found in children data!")
        print(f"Available columns: {list(children_w2.columns)}")
        sys.exit(1)
    print(f"  ✓ Will use '{children_id_col}' as household ID")
    children_use_index = False

# ============================================================================
# STEP 3: LOAD MODELS AND GENERATE PREDICTIONS
# ============================================================================

print("\n[STEP 3] Loading locked models and generating predictions...")

import pickle
import glob

locked_files = glob.glob('output/locked_models/wave1_LOCKED_models_*.pkl')
if not locked_files:
    print("❌ ERROR: No locked model file found!")
    print("  Expected: output/locked_models/wave1_LOCKED_models_*.pkl")
    sys.exit(1)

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
# STEP 4: STRATIFIED SELECTION WITH ACTUAL IDs
# ============================================================================

print("\n[STEP 4] Selecting interview participants (stratified by accuracy)...")

def select_interview_participants_with_ids(df, pred_prob, pred_class, actual,
                                           population_name, id_col=None, 
                                           use_index=False, n_per_group=5):
    """
    Select interview participants with ACTUAL household IDs preserved
    """
    
    df_select = df.copy()
    df_select['predicted_prob'] = pred_prob
    df_select['predicted_class'] = pred_class
    df_select['actual_outcome'] = actual
    
    # Add ID column
    if use_index:
        df_select['HOUSEHOLD_ID'] = df_select.index
        print(f"  ⚠️  Using row numbers as IDs (row 0, 1, 2...)")
    else:
        df_select['HOUSEHOLD_ID'] = df_select[id_col]
        print(f"  ✓ Using actual IDs from '{id_col}' column")
    
    # Group A: True Positives
    group_a = df_select[(df_select['predicted_class'] == 1) & 
                        (df_select['actual_outcome'] == 1)]
    
    if len(group_a) >= n_per_group:
        group_a_selected = group_a.nlargest(n_per_group, 'predicted_prob')
    else:
        group_a_selected = group_a
        print(f"  ⚠️  Only {len(group_a)} available for Group A (need {n_per_group})")
    
    group_a_selected = group_a_selected.copy()
    group_a_selected['interview_group'] = 'A_Concordant_High'
    group_a_selected['interview_purpose'] = 'Understand typical DV to mental health pathway'
    
    # Group B: False Positives
    group_b = df_select[(df_select['predicted_class'] == 1) & 
                        (df_select['actual_outcome'] == 0)]
    
    if len(group_b) >= n_per_group:
        group_b_selected = group_b.nlargest(n_per_group, 'predicted_prob')
    else:
        group_b_selected = group_b
        print(f"  ⚠️  Only {len(group_b)} available for Group B (need {n_per_group})")
    
    group_b_selected = group_b_selected.copy()
    group_b_selected['interview_group'] = 'B_False_Positive'
    group_b_selected['interview_purpose'] = 'Identify protective factors - why resilient despite high DV?'
    
    # Group C: False Negatives
    group_c = df_select[(df_select['predicted_class'] == 0) & 
                        (df_select['actual_outcome'] == 1)]
    
    if len(group_c) >= n_per_group:
        group_c_selected = group_c.nsmallest(n_per_group, 'predicted_prob')
    else:
        group_c_selected = group_c
        print(f"  ⚠️  Only {len(group_c)} available for Group C (need {n_per_group})")
    
    group_c_selected = group_c_selected.copy()
    group_c_selected['interview_group'] = 'C_False_Negative'
    group_c_selected['interview_purpose'] = 'Uncover hidden risk factors and barriers to disclosure'
    
    # Combine
    selected = pd.concat([group_a_selected, group_b_selected, group_c_selected])
    
    print(f"\n  {population_name} Selection:")
    print(f"    Group A (Concordant High): {len(group_a_selected)} selected")
    print(f"    Group B (False Positive):  {len(group_b_selected)} selected")
    print(f"    Group C (False Negative):  {len(group_c_selected)} selected")
    print(f"    TOTAL: {len(selected)} participants")
    
    return selected

# Select participants
print("\n  WOMEN:")
women_interviews = select_interview_participants_with_ids(
    women_w2, y_women_pred_prob, y_women_pred_class, y_women_actual,
    'Women', id_col=women_id_col if not women_use_index else None,
    use_index=women_use_index, n_per_group=5
)

print("\n  CHILDREN:")
children_interviews = select_interview_participants_with_ids(
    children_w2, y_children_pred_prob, y_children_pred_class, y_children_actual,
    'Children', id_col=children_id_col if not children_use_index else None,
    use_index=children_use_index, n_per_group=5
)

# ============================================================================
# STEP 5: CREATE FIELD-READY OUTPUT FILES
# ============================================================================

print("\n[STEP 5] Creating field team output files...")

# Priority columns for field team
priority_cols = [
    'HOUSEHOLD_ID',
    'interview_group',
    'interview_purpose',
    'predicted_prob',
    'predicted_class',
    'actual_outcome',
    'Age',
    'phq9_total', 'gad7_total', 'pcl5_total',
    'depression', 'anxiety', 'ptsd', 'any_mh_condition',
    'dv_12months', 'dv_6months', 'dv_3months',
    'dv_frequency', 'dv_physical', 'dv_emotional', 'dv_sexual',
]

# Add new features if available
new_features = ['sleep_duration', 'forced_intimate_acts', 'religiosity',
                'relationship_quality', 'camp_belonging', 'pre_displacement_trauma_count']

# Women output
women_output_cols = [c for c in priority_cols if c in women_interviews.columns]
# Add any new features present
women_output_cols.extend([c for c in new_features if c in women_interviews.columns])

# Add ANY remaining identifier columns (GPS, camp, block, etc.)
location_cols = [c for c in women_interviews.columns 
                 if any(term in c.lower() for term in ['camp', 'block', 'gps', 'location', 'address'])]
women_output_cols.extend([c for c in location_cols if c not in women_output_cols])

women_interviews_export = women_interviews[women_output_cols].copy()

# Children output
children_output_cols = [c for c in priority_cols if c in children_interviews.columns]
if 'gender_numeric' in children_interviews.columns:
    children_output_cols.append('gender_numeric')
children_output_cols.extend([c for c in new_features if c in children_interviews.columns])

location_cols = [c for c in children_interviews.columns 
                 if any(term in c.lower() for term in ['camp', 'block', 'gps', 'location', 'address'])]
children_output_cols.extend([c for c in location_cols if c not in children_output_cols])

children_interviews_export = children_interviews[children_output_cols].copy()

# Save files
women_interviews_export.to_csv('output/wave2/interview_selection/WOMEN_interview_list.csv', index=False)
children_interviews_export.to_csv('output/wave2/interview_selection/CHILDREN_interview_list.csv', index=False)

# Also save COMPLETE records (all columns) for reference
women_interviews.to_csv('output/wave2/interview_selection/WOMEN_complete_records.csv', index=False)
children_interviews.to_csv('output/wave2/interview_selection/CHILDREN_complete_records.csv', index=False)

print("  ✓ Interview selection files saved")

# ============================================================================
# STEP 6: CREATE FIELD TEAM SUMMARY WITH ACTUAL IDs
# ============================================================================

print("\n[STEP 6] Creating field team summary...")

# Get sample IDs to show
women_sample_ids = women_interviews_export['HOUSEHOLD_ID'].head(3).tolist()
children_sample_ids = children_interviews_export['HOUSEHOLD_ID'].head(3).tolist()

summary_report = f"""
================================================================================
INTERVIEW PARTICIPANT SELECTION - FIELD TEAM GUIDE
================================================================================
Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}

⚠️  CRITICAL: This list uses ACTUAL HOUSEHOLD IDs from your Wave 2 data collection
   The field team can use these IDs to locate and contact participants.

PARTICIPANT IDENTIFICATION
================================================================================

Women ID Column: {'Row numbers (0, 1, 2...)' if women_use_index else women_id_col}
Children ID Column: {'Row numbers (0, 1, 2...)' if children_use_index else children_id_col}

Example Women IDs: {women_sample_ids}
Example Children IDs: {children_sample_ids}

SAMPLE STRATIFICATION
================================================================================

Total Interviews: 30 (15 women + 15 children)

Three Groups Per Population (5 each):

📊 GROUP A - CONCORDANT HIGH RISK
- Model predicted HIGH risk → Actually HIGH mental health symptoms
- Purpose: Understand typical pathway from DV to mental health distress
- Profile: High DV exposure + Elevated PHQ-9/GAD-7/PCL-5 scores
- Interview focus: How does violence affect mental health? Daily impact?

🛡️ GROUP B - FALSE POSITIVE (Resilient Despite DV)
- Model predicted HIGH risk → Actually LOW/NO mental health symptoms  
- Purpose: Identify protective factors and resilience mechanisms
- Profile: High DV exposure BUT good mental health (resilient)
- Interview focus: What protects you? Support networks? Coping strategies?

🔍 GROUP C - FALSE NEGATIVE (Hidden Distress)
- Model predicted LOW risk → Actually HIGH mental health symptoms
- Purpose: Uncover hidden risk factors and disclosure barriers
- Profile: Low reported DV BUT elevated mental health symptoms
- Interview focus: Hidden stressors? Underreported DV? Other trauma?

WOMEN SELECTED (n={len(women_interviews)})
================================================================================

Group A (Concordant): {len(women_interviews[women_interviews['interview_group']=='A_Concordant_High'])} participants
Group B (Resilient):  {len(women_interviews[women_interviews['interview_group']=='B_False_Positive'])} participants
Group C (Hidden):     {len(women_interviews[women_interviews['interview_group']=='C_False_Negative'])} participants

Sample Household IDs (Group A): {women_interviews[women_interviews['interview_group']=='A_Concordant_High']['HOUSEHOLD_ID'].head(2).tolist()}
Sample Household IDs (Group B): {women_interviews[women_interviews['interview_group']=='B_False_Positive']['HOUSEHOLD_ID'].head(2).tolist()}
Sample Household IDs (Group C): {women_interviews[women_interviews['interview_group']=='C_False_Negative']['HOUSEHOLD_ID'].head(2).tolist()}

CHILDREN SELECTED (n={len(children_interviews)})
================================================================================

Group A (Concordant): {len(children_interviews[children_interviews['interview_group']=='A_Concordant_High'])} participants
Group B (Resilient):  {len(children_interviews[children_interviews['interview_group']=='B_False_Positive'])} participants
Group C (Hidden):     {len(children_interviews[children_interviews['interview_group']=='C_False_Negative'])} participants

Sample Household IDs (Group A): {children_interviews[children_interviews['interview_group']=='A_Concordant_High']['HOUSEHOLD_ID'].head(2).tolist()}
Sample Household IDs (Group B): {children_interviews[children_interviews['interview_group']=='B_False_Positive']['HOUSEHOLD_ID'].head(2).tolist()}
Sample Household IDs (Group C): {children_interviews[children_interviews['interview_group']=='C_False_Negative']['HOUSEHOLD_ID'].head(2).tolist()}

FILES PROVIDED
================================================================================

📋 MAIN FILES (Use these for field work):
1. WOMEN_interview_list.csv - Women participants with key info
2. CHILDREN_interview_list.csv - Children participants with key info

📚 REFERENCE FILES (Complete records):
3. WOMEN_complete_records.csv - All variables for women
4. CHILDREN_complete_records.csv - All variables for children
5. selection_summary.txt - This document

FIELD PROCEDURES
================================================================================

Step 1: LOCATE PARTICIPANT
- Use HOUSEHOLD_ID to find participant in camp
- Reference any GPS/location data if available
- Verify participant identity

Step 2: OBTAIN CONSENT
- Explain study purpose and voluntary nature
- Women: Obtain individual consent
- Children: Obtain child assent + parent/guardian consent
- Emphasize confidentiality

Step 3: CONDUCT INTERVIEW
- Duration: Women 45-60 min, Children 30-45 min
- Private location, ensure safety and comfort
- Use interview guide (see separate document)
- Record with permission (audio if consented)

Step 4: SAFETY PROTOCOL
- Monitor emotional state throughout
- Have mental health referral list ready
- Provide support if distressed
- Follow mandatory reporting guidelines

Step 5: DOCUMENTATION
- Complete interview checklist
- Note any issues or concerns
- Provide compensation (per ethics protocol)
- Schedule follow-up if needed

INTERVIEW TOPICS BY GROUP
================================================================================

ALL PARTICIPANTS:
- Daily life and routine
- Sleep patterns and quality
- Family relationships
- Mental health and wellbeing
- Coping strategies
- Support networks

GROUP A (Concordant):
- How violence affects mental health
- Specific pathways and mechanisms
- Help-seeking experiences
- Barriers to recovery

GROUP B (Resilient):
- Protective factors (social support, religion)
- Why resilient despite violence?
- Positive coping strategies
- Sources of strength

GROUP C (Hidden):
- Hidden stressors and worries
- Barriers to disclosure
- Underreported experiences
- Other sources of distress

WOMEN-SPECIFIC TOPICS:
- Forced intimate acts (sensitive - build rapport first)
- Relationship with husband
- Household responsibilities
- Sleep disruption causes

CHILDREN-SPECIFIC TOPICS:
- School experiences
- Peer relationships
- Religious beliefs and practices
- Hope for future
- Worries not shared with adults

CONTACT & SUPPORT
================================================================================

If you encounter:
- Participant in distress → Provide immediate support, refer to mental health services
- Safety concerns → Follow safety protocol, consult supervisor
- Refusal → Thank participant, do not pressure
- Questions about study → Contact principal investigator

Mental Health Referrals:
[INSERT LOCAL MENTAL HEALTH SERVICES]

Study Team Contact:
[INSERT CONTACT INFORMATION]

================================================================================
END OF FIELD TEAM GUIDE
================================================================================
"""

with open('output/wave2/interview_selection/FIELD_TEAM_GUIDE.txt', 'w') as f:
    f.write(summary_report)

print("  ✓ Field team guide saved")

# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "=" * 80)
print("INTERVIEW SELECTION COMPLETE - WITH ACTUAL HOUSEHOLD IDs")
print("=" * 80)

print(f"\n✅ SUCCESS! Selected {len(women_interviews) + len(children_interviews)} participants")
print(f"  Women:    {len(women_interviews)} ({', '.join([str(len(women_interviews[women_interviews['interview_group']==g])) for g in ['A_Concordant_High', 'B_False_Positive', 'C_False_Negative']])} per group)")
print(f"  Children: {len(children_interviews)} ({', '.join([str(len(children_interviews[children_interviews['interview_group']==g])) for g in ['A_Concordant_High', 'B_False_Positive', 'C_False_Negative']])} per group)")

if women_use_index or children_use_index:
    print("\n⚠️  WARNING: Using row numbers as IDs (not recommended)")
    print("  Field team will need to match row numbers to actual participants")
    print("  Consider re-running with actual household ID column names")
else:
    print(f"\n✅ Using ACTUAL household IDs:")
    print(f"  Women:    {women_id_col}")
    print(f"  Children: {children_id_col}")

print("\n📂 FILES CREATED:")
print("  Main files:")
print("    - output/wave2/interview_selection/WOMEN_interview_list.csv")
print("    - output/wave2/interview_selection/CHILDREN_interview_list.csv")
print("  Reference files:")
print("    - output/wave2/interview_selection/WOMEN_complete_records.csv")
print("    - output/wave2/interview_selection/CHILDREN_complete_records.csv")
print("  Guide:")
print("    - output/wave2/interview_selection/FIELD_TEAM_GUIDE.txt")

print("\n📋 NEXT STEPS:")
print("  1. Open CSV files in Excel to review selected participants")
print("  2. Verify household IDs match your field records")
print("  3. Share files with field team")
print("  4. Schedule interviews (January 2026)")
print("  5. Use FIELD_TEAM_GUIDE.txt for procedures")

print("\n" + "=" * 80)
print("✓ Ready for field interviews!")
print("=" * 80)
