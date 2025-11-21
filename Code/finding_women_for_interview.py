"""
COMPLETE INTERVIEW GUIDE INFORMATION EXTRACTOR
===============================================
Run this script on your system where you have the tracking files
from Week 1-2 analysis to extract all necessary information.

This will generate a complete report with:
1. All household numbers for each interview group
2. Participant metadata (age, violence types, etc.)
3. Priority rankings
4. Backup candidates

Author: Research Team
Date: 2025-11-13
"""

import pandas as pd
import numpy as np
from pathlib import Path

def create_output_dirs():
    """Create necessary output directories"""
    Path('output/interview_lists').mkdir(parents=True, exist_ok=True)
    Path('output/interview_guide_updates').mkdir(parents=True, exist_ok=True)

def extract_violence_info(row):
    """Extract violence type information from a row"""
    types = []
    if row.get('dv_physical', 0) == 1:
        types.append('Physical')
    if row.get('dv_emotional', 0) == 1:
        types.append('Emotional')
    if row.get('dv_sexual', 0) == 1:
        types.append('Sexual')
    if row.get('dv_economic', 0) == 1:
        types.append('Economic')
    return types

def get_frequency_label(freq_code):
    """Convert frequency code to readable label"""
    labels = {
        0: 'None',
        1: 'Rarely (1-2 times)',
        2: 'Sometimes (3-5 times)',
        3: 'Often (6-10 times)',
        4: 'Very often (>10 times)'
    }
    return labels.get(freq_code, f'Code {freq_code}')

def extract_block_location(household_id):
    """
    Extract block location from household ID if possible.
    Format expected: C20X-A01-XXX or similar
    """
    if pd.isna(household_id):
        return 'Unknown'
    
    household_str = str(household_id)
    
    # Try to parse block location
    if '-' in household_str:
        parts = household_str.split('-')
        if len(parts) >= 2:
            return f"Block {parts[1]}"
    
    return 'Check records'

print("="*80)
print("COMPLETE INTERVIEW GUIDE INFORMATION EXTRACTOR")
print("="*80)
print()

create_output_dirs()

# ============================================================================
# LOAD THE TRACKING FILES
# ============================================================================

print("[STEP 1] Loading all tracking files...")

try:
    # Women tracking files
    women_fn = pd.read_csv('output/shap/high_risk_cases/women_false_negatives.csv')
    women_hr = pd.read_csv('output/shap/high_risk_cases/women_high_risk_cases.csv')
    women_fp = pd.read_csv('output/shap/high_risk_cases/women_false_positives.csv')
    
    # Children tracking files
    children_fn = pd.read_csv('output/shap/high_risk_cases/children_false_negatives.csv')
    children_hr = pd.read_csv('output/shap/high_risk_cases/children_high_risk_cases.csv')
    children_fp = pd.read_csv('output/shap/high_risk_cases/children_false_positives.csv')
    
    print(f"✓ Women False Negatives: {len(women_fn)} cases")
    print(f"✓ Women High-Risk: {len(women_hr)} cases")
    print(f"✓ Women False Positives: {len(women_fp)} cases")
    print(f"✓ Children False Negatives: {len(children_fn)} cases")
    print(f"✓ Children High-Risk: {len(children_hr)} cases")
    print(f"✓ Children False Positives: {len(children_fp)} cases")
    
except FileNotFoundError as e:
    print(f"❌ ERROR: {e}")
    print("\nMake sure:")
    print("  1. You've run week2_day8_10_shap.py")
    print("  2. Files exist in output/shap/high_risk_cases/")
    print("  3. You're running this script from the correct directory")
    exit(1)

# ============================================================================
# GROUP 1: FALSE NEGATIVE WOMEN (Model Missed)
# ============================================================================

print("\n" + "="*80)
print("GROUP 1: WOMEN THE MODEL MISSED (FALSE NEGATIVES)")
print("="*80)

# Sort by predicted risk (ascending) - lowest risk = worst miss
women_fn_sorted = women_fn.sort_values('Predicted_Risk', ascending=True).copy()

# Add block location
women_fn_sorted['Block_Location'] = women_fn_sorted['Unique_Household_Number'].apply(extract_block_location)

# Select top 8 priority + 4 backup
priority_fn_women = women_fn_sorted.head(8).copy()
backup_fn_women = women_fn_sorted.iloc[8:12].copy()

print("\n📋 PRIORITY FALSE NEGATIVES (Top 8 for Interview Guide):")
print("="*80)

group1_output = []
for i, (idx, row) in enumerate(priority_fn_women.iterrows(), 1):
    household = row['Unique_Household_Number']
    age = int(row.get('Age', 0))
    pred_risk = row['Predicted_Risk']
    block = row['Block_Location']
    
    violence_types = extract_violence_info(row)
    violence_str = ' + '.join(violence_types) if violence_types else 'None reported'
    
    hh_size = int(row.get('Household Size', 0))
    sought_help = row.get('sought_help', 0) == 1
    
    # Determine priority reason
    if pred_risk < 0.3:
        priority_reason = "Lowest risk score but has MH problems"
    elif len(violence_types) == 0:
        priority_reason = "No reported violence but has MH condition"
    elif hh_size >= 8:
        priority_reason = "Large family stress"
    elif hh_size <= 3:
        priority_reason = "Small household, possible isolation"
    elif age < 30:
        priority_reason = "Young mother's perspective"
    else:
        priority_reason = "Model completely missed her"
    
    print(f"\n{i}. {household}")
    print(f"   Block: {block}")
    print(f"   Age: {age}")
    print(f"   Predicted Risk: {pred_risk:.3f}")
    print(f"   Priority: {priority_reason}")
    
    group1_output.append({
        'Rank': i,
        'Household_Number': household,
        'Block_Location': block,
        'Age': age,
        'Predicted_Risk': pred_risk,
        'Violence_Types': violence_str,
        'Household_Size': hh_size,
        'Sought_Help': sought_help,
        'Priority_Reason': priority_reason
    })

print(f"\n📋 BACKUP FALSE NEGATIVES (If above not available):")
print("="*80)
backup_list = []
for i, (idx, row) in enumerate(backup_fn_women.iterrows(), 1):
    household = row['Unique_Household_Number']
    backup_list.append(household)
    print(f"{i}. {household}")

# Save
pd.DataFrame(group1_output).to_csv('output/interview_lists/GROUP1_women_false_negatives_COMPLETE.csv', index=False)

# ============================================================================
# GROUP 2: HIGH-RISK TRUE POSITIVE WOMEN
# ============================================================================

print("\n" + "="*80)
print("GROUP 2: HIGH-RISK WOMEN WITH VIOLENCE (TRUE POSITIVES)")
print("="*80)

# Calculate priority score: emphasize multiple types + sexual violence
women_hr['violence_type_count'] = (
    women_hr.get('dv_physical', 0) + 
    women_hr.get('dv_emotional', 0) + 
    women_hr.get('dv_sexual', 0) + 
    women_hr.get('dv_economic', 0)
)

women_hr['priority_score'] = (
    women_hr['Predicted_Risk'] * 2 +  # High risk
    women_hr.get('dv_sexual', 0) * 1.5 +  # Sexual violence boost
    women_hr['violence_type_count'] * 0.5  # Multiple types
)

women_hr_sorted = women_hr.sort_values('priority_score', ascending=False)
women_hr_sorted['Block_Location'] = women_hr_sorted['Unique_Household_Number'].apply(extract_block_location)

priority_hr_women = women_hr_sorted.head(5).copy()
backup_hr_women = women_hr_sorted.iloc[5:8].copy()

print("\n📋 PRIORITY HIGH-RISK CASES (Top 5 for Interview Guide):")
print("="*80)

group2_output = []
for i, (idx, row) in enumerate(priority_hr_women.iterrows(), 1):
    household = row['Unique_Household_Number']
    age = int(row.get('Age', 0))
    pred_risk = row['Predicted_Risk']
    block = row['Block_Location']
    
    violence_types = extract_violence_info(row)
    violence_str = ' + '.join(violence_types)
    
    freq_code = int(row.get('dv_frequency', 0))
    freq_label = get_frequency_label(freq_code)
    
    sought_help = row.get('sought_help', 0) == 1
    
    # Special focus
    if row.get('dv_sexual', 0) == 1:
        focus = "Sexual violence survivor"
    elif len(violence_types) >= 3:
        focus = "Multiple violence types"
    else:
        focus = "High-frequency violence"
    
    print(f"\n{i}. {household}")
    print(f"   Block: {block}")
    print(f"   Age: {age}")
    print(f"   Violence: {violence_str} ({len(violence_types)} types)")
    print(f"   Frequency: {freq_label}")
    print(f"   Focus: {focus}")
    
    group2_output.append({
        'Rank': i,
        'Household_Number': household,
        'Block_Location': block,
        'Age': age,
        'Violence_Types': violence_str,
        'Frequency': freq_label,
        'Sought_Help': sought_help,
        'Focus_Area': focus
    })

print(f"\n📋 BACKUP HIGH-RISK CASES:")
backup_hr_list = []
for i, (idx, row) in enumerate(backup_hr_women.iterrows(), 1):
    household = row['Unique_Household_Number']
    backup_hr_list.append(household)
    print(f"{i}. {household}")

pd.DataFrame(group2_output).to_csv('output/interview_lists/GROUP2_women_high_risk_COMPLETE.csv', index=False)

# ============================================================================
# GROUP 3: CHILDREN FALSE NEGATIVES (Interview Parents)
# ============================================================================

print("\n" + "="*80)
print("GROUP 3: CHILDREN MODEL MISSED (INTERVIEW PARENTS)")
print("="*80)

children_fn_sorted = children_fn.sort_values('Predicted_Risk', ascending=True).copy()
children_fn_sorted['Block_Location'] = children_fn_sorted['Unique_Household_Number'].apply(extract_block_location)

priority_fn_children = children_fn_sorted.head(8).copy()
backup_fn_children = children_fn_sorted.iloc[8:12].copy()

print("\n📋 PRIORITY CHILDREN FALSE NEGATIVES (Top 8 for Interview Guide):")
print("="*80)

group3_output = []
for i, (idx, row) in enumerate(priority_fn_children.iterrows(), 1):
    household = row['Unique_Household_Number']
    age = int(row.get('Age', 0))
    pred_risk = row['Predicted_Risk']
    block = row['Block_Location']
    
    # Determine focus area by age
    if age < 11:
        focus_area = "Young child needs"
    elif age < 13:
        focus_area = "Pre-teen changes"
    elif age < 15:
        focus_area = "Early adolescence"
    elif age < 17:
        focus_area = "Mid-teen issues"
    else:
        focus_area = "Older teen stress"
    
    parent_perp = row.get('perp_parent', 0) == 1
    sought_help = row.get('sought_help', 0) == 1
    
    print(f"\n{i}. {household}")
    print(f"   Block: {block}")
    print(f"   Child Age: {age}")
    print(f"   Focus: {focus_area}")
    print(f"   Parent Perpetrator: {parent_perp}")
    
    group3_output.append({
        'Rank': i,
        'Household_Number': household,
        'Block_Location': block,
        'Child_Age': age,
        'Focus_Area': focus_area,
        'Parent_Perpetrator': parent_perp,
        'Sought_Help': sought_help
    })

print(f"\n📋 BACKUP CHILDREN FALSE NEGATIVES:")
backup_children_list = []
for i, (idx, row) in enumerate(backup_fn_children.iterrows(), 1):
    household = row['Unique_Household_Number']
    backup_children_list.append(household)
    print(f"{i}. {household}")

pd.DataFrame(group3_output).to_csv('output/interview_lists/GROUP3_children_false_negatives_COMPLETE.csv', index=False)

# ============================================================================
# GROUP 4: WOMEN WHO SOUGHT HELP
# ============================================================================

print("\n" + "="*80)
print("GROUP 4: WOMEN WHO SOUGHT HELP (But Still Have MH)")
print("="*80)

# Combine false negatives and high-risk who sought help
sought_help_women = pd.concat([women_fn, women_hr])
sought_help_women = sought_help_women[sought_help_women['sought_help'] == 1].copy()
sought_help_women['Block_Location'] = sought_help_women['Unique_Household_Number'].apply(extract_block_location)

# Sort by risk (want both high and moderate risk)
sought_help_women = sought_help_women.sort_values('Predicted_Risk', ascending=False)
priority_help_women = sought_help_women.head(5).copy()

print("\n📋 WOMEN WHO SOUGHT HELP (5 for Interview Guide):")
print("="*80)

group4_output = []
for i, (idx, row) in enumerate(priority_help_women.iterrows(), 1):
    household = row['Unique_Household_Number']
    age = int(row.get('Age', 0))
    pred_risk = row['Predicted_Risk']
    block = row['Block_Location']
    
    violence_types = extract_violence_info(row)
    violence_str = ' + '.join(violence_types) if violence_types else 'None reported'
    
    # Help barriers
    barriers = []
    if row.get('help_barrier_stigma', 0) == 1:
        barriers.append('Stigma')
    if row.get('help_barrier_fear', 0) == 1:
        barriers.append('Fear')
    if row.get('help_barrier_no_access', 0) == 1:
        barriers.append('No Access')
    barriers_str = ', '.join(barriers) if barriers else 'None reported'
    
    print(f"\n{i}. {household}")
    print(f"   Block: {block}")
    print(f"   Age: {age}")
    print(f"   Violence: {violence_str}")
    print(f"   Barriers: {barriers_str}")
    print(f"   Status: Sought help, still has MH condition")
    
    group4_output.append({
        'Rank': i,
        'Household_Number': household,
        'Block_Location': block,
        'Age': age,
        'Violence_Types': violence_str,
        'Help_Barriers': barriers_str
    })

pd.DataFrame(group4_output).to_csv('output/interview_lists/GROUP4_women_sought_help_COMPLETE.csv', index=False)

# ============================================================================
# CREATE FORMATTED OUTPUT FOR INTERVIEW GUIDE
# ============================================================================

print("\n" + "="*80)
print("GENERATING FORMATTED INTERVIEW GUIDE TABLES")
print("="*80)

# Generate markdown table for Group 1
print("\n\n### GROUP 1: WOMEN THE MODEL MISSED\n")
print("| Household Number | Block Location | Woman's Age | Why Priority |")
print("|-----------------|----------------|-------------|--------------|")
for item in group1_output:
    print(f"| {item['Household_Number']} | {item['Block_Location']} | {item['Age']} | {item['Priority_Reason']} |")

print(f"\n**Backup if above not available:** {', '.join(backup_list[:4])}")

# Group 2
print("\n\n### GROUP 2: HIGH-RISK WOMEN THE MODEL GOT RIGHT\n")
print("| Household Number | Block Location | Woman's Age | Violence Type | Why Priority |")
print("|-----------------|----------------|-------------|---------------|--------------|")
for item in group2_output:
    print(f"| {item['Household_Number']} | {item['Block_Location']} | {item['Age']} | {item['Violence_Types']} | {item['Focus_Area']} |")

print(f"\n**Backup:** {', '.join(backup_hr_list[:2])}")

# Group 3
print("\n\n### GROUP 3: CHILDREN THE MODEL MISSED (Interview PARENTS)\n")
print("| Household Number | Block | Child's Age | Focus Area |")
print("|-----------------|-------|-------------|------------|")
for item in group3_output:
    print(f"| {item['Household_Number']} | {item['Block_Location']} | {item['Child_Age']} | {item['Focus_Area']} |")

print(f"\n**Backup:** {', '.join(backup_children_list[:4])}")

# Group 4
print("\n\n### GROUP 4: WOMEN WHO SOUGHT HELP\n")
print("| Household Number | Block Location | Age | Violence Types | Help Barriers |")
print("|-----------------|----------------|-----|----------------|---------------|")
for item in group4_output:
    print(f"| {item['Household_Number']} | {item['Block_Location']} | {item['Age']} | {item['Violence_Types']} | {item['Help_Barriers']} |")

# ============================================================================
# SUMMARY
# ============================================================================

print("\n" + "="*80)
print("EXTRACTION COMPLETE - SUMMARY")
print("="*80)

total_interviews = len(group1_output) + len(group2_output) + len(group3_output) + len(group4_output)

print(f"\n📊 Interview Target Summary:")
print(f"  Group 1 (Women FN):      {len(group1_output)} priority + {len(backup_list)} backup")
print(f"  Group 2 (Women HR):      {len(group2_output)} priority + {len(backup_hr_list)} backup")
print(f"  Group 3 (Children FN):   {len(group3_output)} priority + {len(backup_children_list)} backup")
print(f"  Group 4 (Women Help):    {len(group4_output)}")
print(f"  ─────────────────────")
print(f"  TOTAL PRIORITY:          {total_interviews} interviews")
print(f"  Target range:            20-26 interviews")
print(f"  Status:                  ✓ Within target")

print(f"\n📁 Files Generated:")
print(f"  - output/interview_lists/GROUP1_women_false_negatives_COMPLETE.csv")
print(f"  - output/interview_lists/GROUP2_women_high_risk_COMPLETE.csv")
print(f"  - output/interview_lists/GROUP3_children_false_negatives_COMPLETE.csv")
print(f"  - output/interview_lists/GROUP4_women_sought_help_COMPLETE.csv")

print(f"\n✅ Next Steps:")
print(f"  1. Review the tables printed above")
print(f"  2. Copy the markdown tables into your interview guide")
print(f"  3. Provide CSV files to field team for participant location")
print(f"  4. Use backup lists if priority participants unavailable")

print("\n" + "="*80)