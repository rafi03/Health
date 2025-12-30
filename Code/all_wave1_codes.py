# day1_new.py
"""
ROHINGYA REFUGEE MENTAL HEALTH PREDICTION - DAY 1 (NEW WORK PLAN)
Complete Re-Analysis with Base Features ONLY

Author: Rafi
Date: November 2025
Purpose: Clean re-analysis of Wave 1 data following revised work plan
         NO composite features, NO interaction features

Work Plan Reference: Phase 1, Day 1
Key Changes: Removed dv_recency_score, dv_severity_score, dv_type_count,
             high_risk_dv, and ALL interaction features
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from datetime import datetime
from pathlib import Path

warnings.filterwarnings('ignore')

# Set display options
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
pd.set_option('display.max_colwidth', 100)

# Set plotting style
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10

# Create output directories
Path('output').mkdir(exist_ok=True)
Path('output/figures').mkdir(exist_ok=True)

print("="*80)
print("ROHINGYA REFUGEE MENTAL HEALTH PREDICTION - DAY 1")
print("Complete Re-Analysis with Base Features ONLY")
print("="*80)
print(f"Processing started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

# ============================================================================
# PART 1: LOAD RAW CLEANED DATA
# ============================================================================

print("\n[STEP 1] Loading cleaned Wave 1 datasets...")
print("Note: Starting fresh from cleaned data, will create ONLY base features")

women_df = pd.read_csv('output/women_cleaned_scored.csv')
children_df = pd.read_csv('output/children_cleaned_scored.csv')

print(f"✓ Women dataset loaded: {women_df.shape[0]} rows, {women_df.shape[1]} columns")
print(f"✓ Children dataset loaded: {children_df.shape[0]} rows, {children_df.shape[1]} columns")

# ============================================================================
# PART 2: CREATE BASE TEMPORAL FEATURES ONLY
# ============================================================================

print("\n[STEP 2] Creating BASE temporal features (NO recency score)...")

def create_base_temporal_features(df):
    """
    Create ONLY base temporal DV features:
    - dv_12months (binary)
    - dv_6months (binary)
    - dv_3months (binary)
    
    NO composite dv_recency_score (removed as per work plan)
    """
    df['dv_12months'] = (df['Have you experienced any form of domestic violence in the past 12 months?'] == 'Yes').astype(int)
    df['dv_6months'] = (df['Have you experienced any form of domestic violence in the past 6 months?'] == 'Yes').astype(int)
    df['dv_3months'] = (df['Have you experienced any form of domestic violence in the past 3 months?'] == 'Yes').astype(int)
    
    return df

women_df = create_base_temporal_features(women_df)
children_df = create_base_temporal_features(children_df)

print("✓ Base temporal features created:")
print("  - dv_12months (binary)")
print("  - dv_6months (binary)")
print("  - dv_3months (binary)")

print(f"\nWomen DV temporal prevalence:")
print(f"  12 months: {women_df['dv_12months'].sum()} ({women_df['dv_12months'].mean()*100:.1f}%)")
print(f"  6 months:  {women_df['dv_6months'].sum()} ({women_df['dv_6months'].mean()*100:.1f}%)")
print(f"  3 months:  {women_df['dv_3months'].sum()} ({women_df['dv_3months'].mean()*100:.1f}%)")

print(f"\nChildren DV temporal prevalence:")
print(f"  12 months: {children_df['dv_12months'].sum()} ({children_df['dv_12months'].mean()*100:.1f}%)")
print(f"  6 months:  {children_df['dv_6months'].sum()} ({children_df['dv_6months'].mean()*100:.1f}%)")
print(f"  3 months:  {children_df['dv_3months'].sum()} ({children_df['dv_3months'].mean()*100:.1f}%)")

# ============================================================================
# PART 3: CREATE BASE DV TYPE FEATURES ONLY
# ============================================================================

print("\n[STEP 3] Creating BASE DV type features (NO type count)...")

def create_base_dv_type_features(df):
    """
    Parse multi-select DV types into ONLY base binary features:
    - dv_physical (binary)
    - dv_emotional (binary)
    - dv_sexual (binary)
    - dv_economic (binary)
    
    NO composite dv_type_count (removed as per work plan)
    """
    dv_type_col = 'If yes, what types of domestic violence have you experienced? (Select all that apply)'
    
    # Initialize binary columns
    df['dv_physical'] = 0
    df['dv_emotional'] = 0
    df['dv_sexual'] = 0
    df['dv_economic'] = 0
    
    # Parse each row
    for idx, row in df.iterrows():
        dv_types = row[dv_type_col]
        
        if pd.isna(dv_types):
            continue
        
        dv_types_str = str(dv_types).lower()
        
        if 'physical violence' in dv_types_str:
            df.at[idx, 'dv_physical'] = 1
        if 'emotional violence' in dv_types_str:
            df.at[idx, 'dv_emotional'] = 1
        if 'sexual violence' in dv_types_str:
            df.at[idx, 'dv_sexual'] = 1
        if 'economic violence' in dv_types_str:
            df.at[idx, 'dv_economic'] = 1
    
    return df

women_df = create_base_dv_type_features(women_df)
children_df = create_base_dv_type_features(children_df)

print("✓ Base DV type features created:")
print("  - dv_physical (binary)")
print("  - dv_emotional (binary)")
print("  - dv_sexual (binary)")
print("  - dv_economic (binary)")

print(f"\nWomen DV types:")
print(f"  Physical:  {women_df['dv_physical'].sum()} ({women_df['dv_physical'].mean()*100:.1f}%)")
print(f"  Emotional: {women_df['dv_emotional'].sum()} ({women_df['dv_emotional'].mean()*100:.1f}%)")
print(f"  Sexual:    {women_df['dv_sexual'].sum()} ({women_df['dv_sexual'].mean()*100:.1f}%)")
print(f"  Economic:  {women_df['dv_economic'].sum()} ({women_df['dv_economic'].mean()*100:.1f}%)")

print(f"\nChildren DV types:")
print(f"  Physical:  {children_df['dv_physical'].sum()} ({children_df['dv_physical'].mean()*100:.1f}%)")
print(f"  Emotional: {children_df['dv_emotional'].sum()} ({children_df['dv_emotional'].mean()*100:.1f}%)")
print(f"  Sexual:    {children_df['dv_sexual'].sum()} ({children_df['dv_sexual'].mean()*100:.1f}%)")
print(f"  Economic:  {children_df['dv_economic'].sum()} ({children_df['dv_economic'].mean()*100:.1f}%)")

# ============================================================================
# PART 4: CREATE BASE FREQUENCY FEATURE
# ============================================================================

print("\n[STEP 4] Creating BASE frequency feature...")

def create_base_frequency_feature(df):
    """
    Convert frequency to ordinal 0-4 scale
    0 = Never/No DV
    1 = Rarely (1-2 times)  # FIXED: Matches actual data text
    2 = Sometimes (3-5 times)
    3 = Often (6-10 times)
    4 = Very often (more than 10 times)
    
    CRITICAL FIX: Changed from "Once or twice" to "Rarely" to match actual data
    """
    freq_col = 'How often have you experienced domestic violence in the past 12 months?'
    
    freq_mapping = {
        'Never': 0,
        'Rarely (1-2 times)': 1,  # FIXED: Changed from "Once or twice" to match actual data
        'Sometimes (3-5 times)': 2,
        'Often (6-10 times)': 3,
        'Very often (more than 10 times)': 4
    }
    
    df['dv_frequency'] = df[freq_col].map(freq_mapping).fillna(0).astype(int)
    
    return df

women_df = create_base_frequency_feature(women_df)
children_df = create_base_frequency_feature(children_df)

print("✓ Base frequency feature created:")
print("  - dv_frequency (ordinal 0-4)")

print(f"\nWomen frequency distribution:")
print(women_df['dv_frequency'].value_counts().sort_index())
print(f"Mean: {women_df['dv_frequency'].mean():.2f}")

print(f"\nChildren frequency distribution:")
print(children_df['dv_frequency'].value_counts().sort_index())
print(f"Mean: {children_df['dv_frequency'].mean():.2f}")

# ============================================================================
# PART 5: CREATE BASE PERPETRATOR FEATURES
# ============================================================================

print("\n[STEP 5] Creating BASE perpetrator features...")

def create_base_perpetrator_features(df):
    """
    Parse perpetrators into base binary features.
    CRITICAL: Removes 'in-law' phrases before checking for parents to prevent double counting.
    
    Bug Fix: "Father-in-law" contains "father", so without cleaning it would count as BOTH
    in-law AND parent. This fix removes in-law strings before checking for parent keywords.
    """
    perp_col = 'From whom do you experience domestic violence? (Select all that apply)'
    
    # Initialize columns
    df['perp_intimate_partner'] = 0
    df['perp_parent'] = 0
    df['perp_inlaw'] = 0
    df['perp_other_family'] = 0
    df['perp_other'] = 0
    
    for idx, row in df.iterrows():
        perps = row[perp_col]
        
        if pd.isna(perps):
            continue
        
        perps_str = str(perps).lower()
        
        # 1. Intimate Partner
        if 'intimate partner' in perps_str or 'husband' in perps_str or 'spouse' in perps_str:
            df.at[idx, 'perp_intimate_partner'] = 1
        
        # 2. In-laws (Check this first)
        if 'in-law' in perps_str or 'inlaw' in perps_str:
            df.at[idx, 'perp_inlaw'] = 1
        
        # 3. Parents (CRITICAL FIX: Remove in-law strings first to prevent double-counting)
        # Create a clean string that removes "father-in-law" so it won't match "father"
        clean_str = perps_str.replace('father-in-law', '').replace('mother-in-law', '') \
                             .replace('father in law', '').replace('mother in law', '')
        
        if 'parent' in clean_str or 'mother' in clean_str or 'father' in clean_str:
            df.at[idx, 'perp_parent'] = 1
            
        # 4. Other Family
        if 'other family' in perps_str or 'sibling' in perps_str or 'relative' in perps_str:
            df.at[idx, 'perp_other_family'] = 1
            
        # 5. Other
        if 'other' in perps_str and 'family' not in perps_str:
            df.at[idx, 'perp_other'] = 1
            
    return df

women_df = create_base_perpetrator_features(women_df)
children_df = create_base_perpetrator_features(children_df)

print("✓ Base perpetrator features created:")
print("  - perp_intimate_partner (binary)")
print("  - perp_parent (binary)")
print("  - perp_inlaw (binary)")
print("  - perp_other_family (binary)")
print("  - perp_other (binary)")

print(f"\nWomen perpetrator types:")
print(f"  Intimate partner: {women_df['perp_intimate_partner'].sum()} ({women_df['perp_intimate_partner'].mean()*100:.1f}%)")
print(f"  Parent:           {women_df['perp_parent'].sum()} ({women_df['perp_parent'].mean()*100:.1f}%)")
print(f"  In-law:           {women_df['perp_inlaw'].sum()} ({women_df['perp_inlaw'].mean()*100:.1f}%)")
print(f"  Other family:     {women_df['perp_other_family'].sum()} ({women_df['perp_other_family'].mean()*100:.1f}%)")
print(f"  Other:            {women_df['perp_other'].sum()} ({women_df['perp_other'].mean()*100:.1f}%)")

print(f"\nChildren perpetrator types:")
print(f"  Intimate partner: {children_df['perp_intimate_partner'].sum()} ({children_df['perp_intimate_partner'].mean()*100:.1f}%)")
print(f"  Parent:           {children_df['perp_parent'].sum()} ({children_df['perp_parent'].mean()*100:.1f}%)")
print(f"  In-law:           {children_df['perp_inlaw'].sum()} ({children_df['perp_inlaw'].mean()*100:.1f}%)")
print(f"  Other family:     {children_df['perp_other_family'].sum()} ({children_df['perp_other_family'].mean()*100:.1f}%)")
print(f"  Other:            {children_df['perp_other'].sum()} ({children_df['perp_other'].mean()*100:.1f}%)")

# ============================================================================
# PART 6: CREATE BASE HELP-SEEKING FEATURES
# ============================================================================

print("\n[STEP 6] Creating BASE help-seeking features...")

def create_base_helpseeking_features(df):
    """
    Create base help-seeking features:
    - sought_help (binary)
    - help_barrier_stigma (binary)
    - help_barrier_fear (binary)
    - help_barrier_no_access (binary)
    """
    help_col = 'Have you sought help or support for the domestic violence you experienced?'
    barrier_col = "Why didn't you seek help? (Select all that apply)"
    
    # Sought help
    df['sought_help'] = (df[help_col] == 'Yes').astype(int)
    
    # Initialize barrier columns
    df['help_barrier_stigma'] = 0
    df['help_barrier_fear'] = 0
    df['help_barrier_no_access'] = 0
    
    for idx, row in df.iterrows():
        barriers = row[barrier_col]
        
        if pd.isna(barriers):
            continue
        
        barriers_str = str(barriers).lower()
        
        if 'stigma' in barriers_str or 'shame' in barriers_str or 'embarrass' in barriers_str:
            df.at[idx, 'help_barrier_stigma'] = 1
        if 'fear' in barriers_str or 'afraid' in barriers_str or 'retaliation' in barriers_str:
            df.at[idx, 'help_barrier_fear'] = 1
        if 'no access' in barriers_str or 'unavailable' in barriers_str or 'don\'t know where' in barriers_str:
            df.at[idx, 'help_barrier_no_access'] = 1
    
    return df

women_df = create_base_helpseeking_features(women_df)
children_df = create_base_helpseeking_features(children_df)

print("✓ Base help-seeking features created:")
print("  - sought_help (binary)")
print("  - help_barrier_stigma (binary)")
print("  - help_barrier_fear (binary)")
print("  - help_barrier_no_access (binary)")

print(f"\nWomen help-seeking:")
print(f"  Sought help:       {women_df['sought_help'].sum()} ({women_df['sought_help'].mean()*100:.1f}%)")
print(f"  Barrier - Stigma:  {women_df['help_barrier_stigma'].sum()} ({women_df['help_barrier_stigma'].mean()*100:.1f}%)")
print(f"  Barrier - Fear:    {women_df['help_barrier_fear'].sum()} ({women_df['help_barrier_fear'].mean()*100:.1f}%)")
print(f"  Barrier - Access:  {women_df['help_barrier_no_access'].sum()} ({women_df['help_barrier_no_access'].mean()*100:.1f}%)")

print(f"\nChildren help-seeking:")
print(f"  Sought help:       {children_df['sought_help'].sum()} ({children_df['sought_help'].mean()*100:.1f}%)")
print(f"  Barrier - Stigma:  {children_df['help_barrier_stigma'].sum()} ({children_df['help_barrier_stigma'].mean()*100:.1f}%)")
print(f"  Barrier - Fear:    {children_df['help_barrier_fear'].sum()} ({children_df['help_barrier_fear'].mean()*100:.1f}%)")
print(f"  Barrier - Access:  {children_df['help_barrier_no_access'].sum()} ({children_df['help_barrier_no_access'].mean()*100:.1f}%)")

# ============================================================================
# PART 7: ADD DEMOGRAPHIC FEATURES
# ============================================================================

print("\n[STEP 7] Adding demographic features...")

# Women: Age, Household Size, duration_stay_months
women_df['duration_stay_months'] = women_df['Duration of Stay in the Rohingya Camp']

# Children: Age, gender_numeric (no Household Size, no duration_stay_months)
children_df['gender_numeric'] = (children_df['Gender'] == 'Male').astype(int)

print("✓ Demographic features added:")
print("  Women: Age, Household Size, duration_stay_months")
print("  Children: Age, gender_numeric")

# ============================================================================
# PART 8: CREATE ML-READY DATASETS
# ============================================================================

print("\n[STEP 8] Creating ML-ready datasets...")

# Define base feature lists as specified in work plan
base_features_women = [
    # Temporal
    'dv_12months', 'dv_6months', 'dv_3months',
    # Types
    'dv_physical', 'dv_emotional', 'dv_sexual', 'dv_economic',
    # Frequency
    'dv_frequency',
    # Perpetrators
    'perp_intimate_partner', 'perp_parent', 'perp_inlaw', 'perp_other_family', 'perp_other',
    # Help-seeking
    'sought_help', 'help_barrier_stigma', 'help_barrier_fear', 'help_barrier_no_access',
    # Demographics
    'Age', 'Household Size', 'duration_stay_months'
]

base_features_children = [
    # Temporal
    'dv_12months', 'dv_6months', 'dv_3months',
    # Types
    'dv_physical', 'dv_emotional', 'dv_sexual', 'dv_economic',
    # Frequency
    'dv_frequency',
    # Perpetrators
    'perp_intimate_partner', 'perp_parent', 'perp_inlaw', 'perp_other_family', 'perp_other',
    # Help-seeking
    'sought_help', 'help_barrier_stigma', 'help_barrier_fear', 'help_barrier_no_access',
    # Demographics
    'Age', 'gender_numeric'
]

# Outcomes
outcome_vars = ['depression', 'anxiety', 'ptsd', 'any_mh_condition']
score_vars = ['phq9_total', 'gad7_total', 'pcl5_total']

# Create ML-ready datasets
women_ml = women_df[base_features_women + outcome_vars + score_vars].copy()
children_ml = children_df[base_features_children + outcome_vars + score_vars].copy()

print(f"✓ ML-ready datasets created:")
print(f"  Women features: {len(base_features_women)} (20 as per work plan)")
print(f"  Children features: {len(base_features_children)} (19 as per work plan)")
print(f"  Outcomes: {len(outcome_vars)}")

# Verify feature counts
assert len(base_features_women) == 20, f"Women should have 20 features, got {len(base_features_women)}"
assert len(base_features_children) == 19, f"Children should have 19 features, got {len(base_features_children)}"

print("\n✓ Feature count validation PASSED")
print("  Women: 20 features ✓")
print("  Children: 19 features ✓")

# Check for missing values
print("\n[CHECKING] Missing values in features...")
women_missing = women_ml[base_features_women].isnull().sum().sum()
children_missing = children_ml[base_features_children].isnull().sum().sum()

print(f"  Women: {women_missing} missing values")
print(f"  Children: {children_missing} missing values")

if women_missing == 0 and children_missing == 0:
    print("✓ No missing values - datasets are clean")
else:
    print("⚠️  Missing values detected - may need imputation")

# ============================================================================
# PART 9: SAVE DATASETS
# ============================================================================

print("\n[STEP 9] Saving datasets...")

# Save FINAL full datasets (matches Work Plan deliverables)
women_df.to_csv('output/women_wave1_FINAL.csv', index=False)
children_df.to_csv('output/children_wave1_FINAL.csv', index=False)

# Save ML-ready datasets
women_ml.to_csv('output/women_wave1_ml_ready.csv', index=False)
children_ml.to_csv('output/children_wave1_ml_ready.csv', index=False)

print("✓ Datasets saved:")
print("  1. output/women_wave1_FINAL.csv")
print("  2. output/children_wave1_FINAL.csv")
print("  3. output/women_wave1_ml_ready.csv")
print("  4. output/children_wave1_ml_ready.csv")

# ============================================================================
# PART 10: CREATE FEATURE DICTIONARY
# ============================================================================

print("\n[STEP 10] Creating feature dictionary...")

feature_dict = []

# Temporal features
for feat in ['dv_12months', 'dv_6months', 'dv_3months']:
    feature_dict.append({
        'Feature': feat,
        'Type': 'Binary',
        'Description': f'Domestic violence in past {feat.split("_")[1]}',
        'Values': '0=No, 1=Yes',
        'Category': 'Temporal'
    })

# Type features
type_map = {
    'dv_physical': 'Physical violence',
    'dv_emotional': 'Emotional violence',
    'dv_sexual': 'Sexual violence',
    'dv_economic': 'Economic violence'
}
for feat, desc in type_map.items():
    feature_dict.append({
        'Feature': feat,
        'Type': 'Binary',
        'Description': desc,
        'Values': '0=No, 1=Yes',
        'Category': 'Type'
    })

# Frequency
feature_dict.append({
    'Feature': 'dv_frequency',
    'Type': 'Ordinal',
    'Description': 'Frequency of DV in past 12 months',
    'Values': '0=Never/No DV, 1=Rarely (1-2), 2=Sometimes (3-5), 3=Often (6-10), 4=Very often (>10)',
    'Category': 'Frequency'
})

# Perpetrators
perp_map = {
    'perp_intimate_partner': 'Intimate partner perpetrator',
    'perp_parent': 'Parent perpetrator',
    'perp_inlaw': 'In-law perpetrator',
    'perp_other_family': 'Other family perpetrator',
    'perp_other': 'Other perpetrator'
}
for feat, desc in perp_map.items():
    feature_dict.append({
        'Feature': feat,
        'Type': 'Binary',
        'Description': desc,
        'Values': '0=No, 1=Yes',
        'Category': 'Perpetrator'
    })

# Help-seeking
help_map = {
    'sought_help': 'Sought help for DV',
    'help_barrier_stigma': 'Barrier: Stigma/shame',
    'help_barrier_fear': 'Barrier: Fear/retaliation',
    'help_barrier_no_access': 'Barrier: No access to services'
}
for feat, desc in help_map.items():
    feature_dict.append({
        'Feature': feat,
        'Type': 'Binary',
        'Description': desc,
        'Values': '0=No, 1=Yes',
        'Category': 'Help-seeking'
    })

# Demographics
feature_dict.append({
    'Feature': 'Age',
    'Type': 'Continuous',
    'Description': 'Age in years',
    'Values': 'Numeric',
    'Category': 'Demographic'
})

feature_dict.append({
    'Feature': 'Household Size',
    'Type': 'Discrete',
    'Description': 'Number of household members (Women only)',
    'Values': 'Numeric',
    'Category': 'Demographic'
})

feature_dict.append({
    'Feature': 'duration_stay_months',
    'Type': 'Continuous',
    'Description': 'Duration of stay in camp in months (Women only)',
    'Values': 'Numeric',
    'Category': 'Demographic'
})

feature_dict.append({
    'Feature': 'gender_numeric',
    'Type': 'Binary',
    'Description': 'Gender (Children only)',
    'Values': '0=Female, 1=Male',
    'Category': 'Demographic'
})

# Outcomes
outcome_map = {
    'depression': 'Moderate-severe depression (PHQ-9 ≥10)',
    'anxiety': 'Moderate-severe anxiety (GAD-7 ≥10)',
    'ptsd': 'Probable PTSD (PCL-5 ≥33)',
    'any_mh_condition': 'Any mental health condition (PRIMARY OUTCOME)'
}
for feat, desc in outcome_map.items():
    feature_dict.append({
        'Feature': feat,
        'Type': 'Binary',
        'Description': desc,
        'Values': '0=No, 1=Yes',
        'Category': 'Outcome'
    })

feature_dict_df = pd.DataFrame(feature_dict)
feature_dict_df.to_csv('output/feature_dictionary_base_only.csv', index=False)

print("✓ Feature dictionary saved: output/feature_dictionary_base_only.csv")
print(f"  Total features documented: {len(feature_dict_df)}")

# ============================================================================
# PART 11: DESCRIPTIVE STATISTICS
# ============================================================================

print("\n[STEP 11] Generating descriptive statistics...")

# Women descriptive stats
women_desc = women_ml[base_features_women].describe()
women_desc.to_csv('output/women_descriptive_stats.csv')

# Children descriptive stats
children_desc = children_ml[base_features_children].describe()
children_desc.to_csv('output/children_descriptive_stats.csv')

print("✓ Descriptive statistics saved")

# Mental health prevalence
print("\n[SUMMARY] Mental Health Prevalence:")
print(f"\nWomen (n={len(women_ml)}):")
print(f"  Any MH Condition: {women_ml['any_mh_condition'].sum()} ({women_ml['any_mh_condition'].mean()*100:.1f}%)")
print(f"  Depression:       {women_ml['depression'].sum()} ({women_ml['depression'].mean()*100:.1f}%)")
print(f"  Anxiety:          {women_ml['anxiety'].sum()} ({women_ml['anxiety'].mean()*100:.1f}%)")
print(f"  PTSD:             {women_ml['ptsd'].sum()} ({women_ml['ptsd'].mean()*100:.1f}%)")

print(f"\nChildren (n={len(children_ml)}):")
print(f"  Any MH Condition: {children_ml['any_mh_condition'].sum()} ({children_ml['any_mh_condition'].mean()*100:.1f}%)")
print(f"  Depression:       {children_ml['depression'].sum()} ({children_ml['depression'].mean()*100:.1f}%)")
print(f"  Anxiety:          {children_ml['anxiety'].sum()} ({children_ml['anxiety'].mean()*100:.1f}%)")
print(f"  PTSD:             {children_ml['ptsd'].sum()} ({children_ml['ptsd'].mean()*100:.1f}%)")

# ============================================================================
# PART 12: VISUALIZATIONS
# ============================================================================

print("\n[STEP 12] Creating visualizations...")

# Figure 1: DV Type Prevalence
fig, ax = plt.subplots(figsize=(10, 6))

types = ['Physical', 'Emotional', 'Sexual', 'Economic']
women_vals = [
    women_ml['dv_physical'].mean() * 100,
    women_ml['dv_emotional'].mean() * 100,
    women_ml['dv_sexual'].mean() * 100,
    women_ml['dv_economic'].mean() * 100
]
children_vals = [
    children_ml['dv_physical'].mean() * 100,
    children_ml['dv_emotional'].mean() * 100,
    children_ml['dv_sexual'].mean() * 100,
    children_ml['dv_economic'].mean() * 100
]

x = np.arange(len(types))
width = 0.35

bars1 = ax.bar(x - width/2, women_vals, width, label='Women', color='#2E86AB', alpha=0.8)
bars2 = ax.bar(x + width/2, children_vals, width, label='Children', color='#A23B72', alpha=0.8)

for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{height:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')

ax.set_ylabel('Prevalence (%)', fontsize=12, fontweight='bold')
ax.set_xlabel('Type of Domestic Violence', fontsize=12, fontweight='bold')
ax.set_title('Domestic Violence Types Prevalence (Wave 1)\nBase Features Only', 
             fontsize=14, fontweight='bold', pad=20)
ax.set_xticks(x)
ax.set_xticklabels(types, fontsize=11)
ax.legend(fontsize=11, framealpha=0.9)
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('output/figures/figure1_dv_types_prevalence.png', dpi=300, bbox_inches='tight')
plt.close()

print("✓ Figure 1 saved: figure1_dv_types_prevalence.png")

# Figure 2: Mental Health Prevalence
fig, ax = plt.subplots(figsize=(10, 6))

conditions = ['Any MH\nCondition', 'Depression', 'Anxiety', 'PTSD']
women_mh = [
    women_ml['any_mh_condition'].mean() * 100,
    women_ml['depression'].mean() * 100,
    women_ml['anxiety'].mean() * 100,
    women_ml['ptsd'].mean() * 100
]
children_mh = [
    children_ml['any_mh_condition'].mean() * 100,
    children_ml['depression'].mean() * 100,
    children_ml['anxiety'].mean() * 100,
    children_ml['ptsd'].mean() * 100
]

x = np.arange(len(conditions))
width = 0.35

bars1 = ax.bar(x - width/2, women_mh, width, label='Women', color='#2E86AB', alpha=0.8)
bars2 = ax.bar(x + width/2, children_mh, width, label='Children', color='#A23B72', alpha=0.8)

for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{height:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')

ax.set_ylabel('Prevalence (%)', fontsize=12, fontweight='bold')
ax.set_xlabel('Mental Health Condition', fontsize=12, fontweight='bold')
ax.set_title('Mental Health Prevalence (Wave 1)\nRohingya Refugee Sample', 
             fontsize=14, fontweight='bold', pad=20)
ax.set_xticks(x)
ax.set_xticklabels(conditions, fontsize=11)
ax.legend(fontsize=11, framealpha=0.9)
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('output/figures/figure2_mental_health_prevalence.png', dpi=300, bbox_inches='tight')
plt.close()

print("✓ Figure 2 saved: figure2_mental_health_prevalence.png")

# Figure 3: DV Frequency Distribution
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Women
women_freq = women_ml['dv_frequency'].value_counts().sort_index()
axes[0].bar(women_freq.index, women_freq.values, color='#2E86AB', alpha=0.8, edgecolor='black')
axes[0].set_xlabel('DV Frequency Score', fontsize=12, fontweight='bold')
axes[0].set_ylabel('Count', fontsize=12, fontweight='bold')
axes[0].set_title(f'Women (n={len(women_ml)})', fontsize=13, fontweight='bold')
axes[0].set_xticks(range(5))
axes[0].set_xticklabels(['Never', 'Rarely', 'Sometimes', 'Often', 'Very Often'], rotation=45, ha='right')
axes[0].grid(axis='y', alpha=0.3)

for i, v in enumerate(women_freq.values):
    axes[0].text(women_freq.index[i], v + 2, str(v), ha='center', fontweight='bold')

# Children
children_freq = children_ml['dv_frequency'].value_counts().sort_index()
axes[1].bar(children_freq.index, children_freq.values, color='#A23B72', alpha=0.8, edgecolor='black')
axes[1].set_xlabel('DV Frequency Score', fontsize=12, fontweight='bold')
axes[1].set_ylabel('Count', fontsize=12, fontweight='bold')
axes[1].set_title(f'Children (n={len(children_ml)})', fontsize=13, fontweight='bold')
axes[1].set_xticks(range(5))
axes[1].set_xticklabels(['Never', 'Rarely', 'Sometimes', 'Often', 'Very Often'], rotation=45, ha='right')
axes[1].grid(axis='y', alpha=0.3)

for i, v in enumerate(children_freq.values):
    axes[1].text(children_freq.index[i], v + 2, str(v), ha='center', fontweight='bold')

plt.suptitle('DV Frequency Distribution (Wave 1)', fontsize=14, fontweight='bold', y=1.00)
plt.tight_layout()
plt.savefig('output/figures/figure3_dv_frequency_distribution.png', dpi=300, bbox_inches='tight')
plt.close()

print("✓ Figure 3 saved: figure3_dv_frequency_distribution.png")

# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "="*80)
print("DAY 1 COMPLETE - BASE FEATURES ONLY ANALYSIS")
print("="*80)

print(f"\n✓ Datasets processed:")
print(f"  - Women:   {len(women_ml)} participants")
print(f"  - Children: {len(children_ml)} participants")

print(f"\n✓ Base features created (NO composites, NO interactions):")
print(f"  Women:   {len(base_features_women)} features")
print(f"  Children: {len(base_features_children)} features")

print("\n✓ Feature categories:")
print("  • Temporal (3): dv_12months, dv_6months, dv_3months")
print("  • Type (4): dv_physical, dv_emotional, dv_sexual, dv_economic")
print("  • Frequency (1): dv_frequency (0-4 ordinal)")
print("  • Perpetrators (5): intimate_partner, parent, inlaw, other_family, other")
print("  • Help-seeking (4): sought_help + 3 barrier types")
print("  • Demographics (3 women / 2 children)")

print("\n✓ Features REMOVED per work plan:")
print("  ✗ dv_recency_score (composite)")
print("  ✗ dv_severity_score (composite)")
print("  ✗ dv_type_count (composite)")
print("  ✗ high_risk_dv (derived)")
print("  ✗ chronic_dv (derived)")
print("  ✗ sexual_violence_x_frequency (interaction)")
print("  ✗ physical_violence_x_parent (interaction)")
print("  ✗ emotional_dv_x_chronic (interaction)")

print("\n✓ Files created:")
print("  1. women_wave1_FINAL.csv")
print("  2. children_wave1_FINAL.csv")
print("  3. women_wave1_ml_ready.csv")
print("  4. children_wave1_ml_ready.csv")
print("  5. feature_dictionary_base_only.csv")
print("  6. women_descriptive_stats.csv")
print("  7. children_descriptive_stats.csv")
print("  8. output/figures/figure1_dv_types_prevalence.png")
print("  9. output/figures/figure2_mental_health_prevalence.png")
print("  10. output/figures/figure3_dv_frequency_distribution.png")

print("\n✓ Validation checks:")
print(f"  - Women features: {len(base_features_women)} (expected 20) ✓")
print(f"  - Children features: {len(base_features_children)} (expected 19) ✓")
print(f"  - Women feature missing values: {women_missing}")
print(f"  - Children feature missing values: {children_missing}")
print(f"  - Women any_mh_condition: {women_ml['any_mh_condition'].mean()*100:.1f}% (expected ~77%)")
print(f"  - Children any_mh_condition: {children_ml['any_mh_condition'].mean()*100:.1f}% (expected ~60%)")

print("\n✓ Ready for Day 2:")
print("  → Multicollinearity assessment with base features only")
print("  → Expected: ALL features should have VIF < 10")
print("  → No composite features to cause VIF = ∞")

print("\n" + "="*80)
print(f"Processing completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*80)

print("\n✓ SUCCESS: Day 1 complete re-analysis finished!")
print("  Next step: Run Day 2 multicollinearity assessment")

# day2_new.py
"""
ROHINGYA REFUGEE MENTAL HEALTH PREDICTION - DAY 2 (NEW WORK PLAN)
Multicollinearity Assessment with Base Features ONLY

Author: Rafi
Date: November 2025
Purpose: Assess multicollinearity in base features
         Expected: ALL VIF < 10 (most < 5)
         NO composite features means NO VIF = ∞

Work Plan Reference: Phase 1, Day 2
Key Achievement: Verify base features have acceptable multicollinearity
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant
import warnings
from datetime import datetime
from pathlib import Path

warnings.filterwarnings('ignore')

# Set display options
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
pd.set_option('display.max_colwidth', 100)

# Set plotting style
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10

# Create output directories
Path('output/multicollinearity').mkdir(parents=True, exist_ok=True)
Path('output/figures').mkdir(exist_ok=True)

print("="*80)
print("ROHINGYA REFUGEE MENTAL HEALTH PREDICTION - DAY 2")
print("Multicollinearity Assessment - Base Features ONLY")
print("="*80)
print(f"Processing started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

# ============================================================================
# PART 1: LOAD ML-READY DATA
# ============================================================================

print("\n[STEP 1] Loading ML-ready datasets...")

women_ml = pd.read_csv('output/women_wave1_ml_ready.csv')
children_ml = pd.read_csv('output/children_wave1_ml_ready.csv')

print(f"✓ Women dataset loaded: {women_ml.shape[0]} rows, {women_ml.shape[1]} columns")
print(f"✓ Children dataset loaded: {children_ml.shape[0]} rows, {children_ml.shape[1]} columns")

# Define base feature lists (as per Day 1)
base_features_women = [
    'dv_12months', 'dv_6months', 'dv_3months',
    'dv_physical', 'dv_emotional', 'dv_sexual', 'dv_economic',
    'dv_frequency',
    'perp_intimate_partner', 'perp_parent', 'perp_inlaw', 'perp_other_family', 'perp_other',
    'sought_help', 'help_barrier_stigma', 'help_barrier_fear', 'help_barrier_no_access',
    'Age', 'Household Size', 'duration_stay_months'
]

base_features_children = [
    'dv_12months', 'dv_6months', 'dv_3months',
    'dv_physical', 'dv_emotional', 'dv_sexual', 'dv_economic',
    'dv_frequency',
    'perp_intimate_partner', 'perp_parent', 'perp_inlaw', 'perp_other_family', 'perp_other',
    'sought_help', 'help_barrier_stigma', 'help_barrier_fear', 'help_barrier_no_access',
    'Age', 'gender_numeric'
]

print(f"\nWomen predictors: {len(base_features_women)} features")
print(f"Children predictors: {len(base_features_children)} features")

# Verify feature counts
assert len(base_features_women) == 20, f"Expected 20 women features, got {len(base_features_women)}"
assert len(base_features_children) == 19, f"Expected 19 children features, got {len(base_features_children)}"

print("✓ Feature count verification PASSED")

# ============================================================================
# PART 1.5: DROP CONSTANT FEATURES (ZERO VARIANCE)
# ============================================================================

print("\n[STEP 1.5] Detecting and removing constant features (zero variance)...")
print("Note: Features with zero variance (all same value) cannot be used in ML models")

def drop_constant_columns(df, features_list, dataset_name):
    """
    Identifies and removes features that have zero variance (only 1 unique value).
    These features provide no information and cause errors in correlation/VIF calculations.
    
    Returns:
        - Updated feature list without constant columns
        - List of dropped columns
    """
    # Check only the features in our list
    df_subset = df[features_list]
    
    # Find columns with 0 variance (only 1 unique value)
    constant_cols = []
    for col in df_subset.columns:
        n_unique = df_subset[col].nunique()
        if n_unique <= 1:
            constant_cols.append(col)
            unique_val = df_subset[col].unique()[0] if n_unique == 1 else None
            print(f"  ⚠️  {dataset_name}: '{col}' has only 1 unique value: {unique_val}")
    
    if constant_cols:
        print(f"\n  → Dropping {len(constant_cols)} constant features from {dataset_name}")
        # Return updated feature list without constant columns
        updated_features = [f for f in features_list if f not in constant_cols]
        return updated_features, constant_cols
    else:
        print(f"  ✓ {dataset_name}: No constant features found")
        return features_list, []

# Update feature lists by removing constant columns
base_features_women_updated, women_dropped = drop_constant_columns(
    women_ml, base_features_women, "Women"
)

base_features_children_updated, children_dropped = drop_constant_columns(
    children_ml, base_features_children, "Children"
)

# Update the feature lists
base_features_women = base_features_women_updated
base_features_children = base_features_children_updated

print(f"\n✓ Constant feature removal complete:")
print(f"  Women: {len(base_features_women)} features (dropped {len(women_dropped)})")
print(f"  Children: {len(base_features_children)} features (dropped {len(children_dropped)})")

if women_dropped or children_dropped:
    print(f"\n✓ Dropped features summary:")
    if women_dropped:
        print(f"  Women: {', '.join(women_dropped)}")
    if children_dropped:
        print(f"  Children: {', '.join(children_dropped)}")
    
    # Save dropped features to file for documentation
    dropped_features_df = pd.DataFrame({
        'Dataset': ['Women'] * len(women_dropped) + ['Children'] * len(children_dropped),
        'Feature': women_dropped + children_dropped,
        'Reason': ['Zero variance (all values identical)'] * (len(women_dropped) + len(children_dropped))
    })
    dropped_features_df.to_csv('output/multicollinearity/dropped_constant_features.csv', index=False)
    print(f"\n✓ Dropped features documented: output/multicollinearity/dropped_constant_features.csv")

# ============================================================================
# PART 2: SPEARMAN CORRELATION ANALYSIS
# ============================================================================

print("\n[STEP 2] Calculating Spearman correlation matrices...")
print("Note: Using Spearman (not Pearson) because data includes binary, ordinal, and continuous variables")

# Women correlations
print("\nCalculating Spearman correlations for women...")
women_X = women_ml[base_features_women]
women_corr = women_X.corr(method='spearman')

# Children correlations
print("Calculating Spearman correlations for children...")
children_X = children_ml[base_features_children]
children_corr = children_X.corr(method='spearman')

print(f"✓ Women correlation matrix: {women_corr.shape[0]}×{women_corr.shape[1]}")
print(f"✓ Children correlation matrix: {children_corr.shape[0]}×{children_corr.shape[1]}")

# Save correlation matrices
women_corr.to_csv('output/multicollinearity/correlation_matrix_women_base.csv')
children_corr.to_csv('output/multicollinearity/correlation_matrix_children_base.csv')

print("\n✓ Correlation matrices saved:")
print("  - output/multicollinearity/correlation_matrix_women_base.csv")
print("  - output/multicollinearity/correlation_matrix_children_base.csv")

# ============================================================================
# PART 3: IDENTIFY HIGH CORRELATIONS
# ============================================================================

print("\n[STEP 3] Identifying high correlations (|ρ| > 0.70)...")

def get_high_correlations(corr_matrix, threshold=0.70):
    """
    Extract feature pairs with |correlation| > threshold
    Excludes diagonal (self-correlation)
    """
    high_corr = []
    
    for i in range(len(corr_matrix.columns)):
        for j in range(i+1, len(corr_matrix.columns)):
            corr_val = corr_matrix.iloc[i, j]
            if abs(corr_val) > threshold:
                high_corr.append({
                    'Feature_1': corr_matrix.columns[i],
                    'Feature_2': corr_matrix.columns[j],
                    'Spearman_rho': corr_val
                })
    
    return pd.DataFrame(high_corr).sort_values('Spearman_rho', key=abs, ascending=False)

# Get high correlations
women_high_corr = get_high_correlations(women_corr, threshold=0.70)
children_high_corr = get_high_correlations(children_corr, threshold=0.70)

print(f"\n✓ Women: {len(women_high_corr)} feature pairs with |ρ| > 0.70")
print(f"✓ Children: {len(children_high_corr)} feature pairs with |ρ| > 0.70")

# Display top correlations
if len(women_high_corr) > 0:
    print(f"\nTop 10 highest correlations (Women):")
    print(women_high_corr.head(10))
else:
    print("\n✓ No correlations > 0.70 in women dataset")

if len(children_high_corr) > 0:
    print(f"\nTop 10 highest correlations (Children):")
    print(children_high_corr.head(10))
else:
    print("\n✓ No correlations > 0.70 in children dataset")

# Save high correlation reports
women_high_corr.to_csv('output/multicollinearity/high_correlations_women_base.csv', index=False)
children_high_corr.to_csv('output/multicollinearity/high_correlations_children_base.csv', index=False)

print("\n✓ High correlation reports saved")

# ============================================================================
# PART 4: VARIANCE INFLATION FACTOR (VIF) ANALYSIS
# ============================================================================

print("\n[STEP 4] Calculating Variance Inflation Factors (VIF)...")
print("Note: VIF > 10 indicates problematic multicollinearity")
print("      VIF > 5 indicates concerning multicollinearity")
print("      VIF < 5 is acceptable")

def calculate_vif(X):
    """
    Calculate VIF for each feature (with intercept).
    VIF is defined using regression WITH a constant term.
    
    VIF_i = 1 / (1 - R²_i) where R²_i comes from:
    X_i ~ β₀ + β₁X₁ + ... + β_pX_p (with intercept β₀)
    """
    vif_data = []
    
    # Clean data (safety - remove any inf/nan)
    X_clean = X.replace([np.inf, -np.inf], np.nan).dropna()
    
    # Add constant/intercept (CRITICAL for proper VIF calculation)
    X_const = add_constant(X_clean, has_constant='add')
    
    for col in X_clean.columns:  # Iterate over predictor columns only
        try:
            # Get index of this column in the X_const dataframe
            idx = X_const.columns.get_loc(col)
            vif_value = variance_inflation_factor(X_const.values, idx)
            
            # Determine status
            if np.isinf(vif_value):
                status = "Perfect Collinearity"
            elif vif_value > 10:
                status = "Severe"
            elif vif_value > 5:
                status = "Concerning"
            else:
                status = "Acceptable"
                
        except Exception as e:
            print(f"  ⚠️  Error calculating VIF for {col}: {e}")
            vif_value = np.nan
            status = "Error"
        
        vif_data.append({
            'Feature': col,
            'VIF': vif_value,
            'Status': status
        })
    
    return pd.DataFrame(vif_data).sort_values('VIF', ascending=False)

# Calculate VIF for women
print("\n" + "="*80)
print("VIF ANALYSIS - WOMEN (BASE FEATURES ONLY)")
print("="*80)

women_vif = calculate_vif(women_X)
print("\n" + women_vif.to_string(index=False))

# Count VIF categories
women_vif_inf = (women_vif['VIF'] == np.inf).sum()
women_vif_severe = ((women_vif['VIF'] > 10) & (women_vif['VIF'] != np.inf)).sum()
women_vif_concerning = ((women_vif['VIF'] > 5) & (women_vif['VIF'] <= 10)).sum()
women_vif_acceptable = (women_vif['VIF'] <= 5).sum()

print(f"\n✓ Women VIF Summary:")
print(f"  - VIF = ∞ (Perfect collinearity): {women_vif_inf}")
print(f"  - VIF > 10 (Severe): {women_vif_severe}")
print(f"  - 5 < VIF ≤ 10 (Concerning): {women_vif_concerning}")
print(f"  - VIF ≤ 5 (Acceptable): {women_vif_acceptable}")

# Calculate VIF for children
print("\n" + "="*80)
print("VIF ANALYSIS - CHILDREN (BASE FEATURES ONLY)")
print("="*80)

children_vif = calculate_vif(children_X)
print("\n" + children_vif.to_string(index=False))

# Count VIF categories
children_vif_inf = (children_vif['VIF'] == np.inf).sum()
children_vif_severe = ((children_vif['VIF'] > 10) & (children_vif['VIF'] != np.inf)).sum()
children_vif_concerning = ((children_vif['VIF'] > 5) & (children_vif['VIF'] <= 10)).sum()
children_vif_acceptable = (children_vif['VIF'] <= 5).sum()

print(f"\n✓ Children VIF Summary:")
print(f"  - VIF = ∞ (Perfect collinearity): {children_vif_inf}")
print(f"  - VIF > 10 (Severe): {children_vif_severe}")
print(f"  - 5 < VIF ≤ 10 (Concerning): {children_vif_concerning}")
print(f"  - VIF ≤ 5 (Acceptable): {children_vif_acceptable}")

# Save VIF results
women_vif.to_csv('output/multicollinearity/vif_table_women_base.csv', index=False)
children_vif.to_csv('output/multicollinearity/vif_table_children_base.csv', index=False)

print("\n✓ VIF tables saved:")
print("  - output/multicollinearity/vif_table_women_base.csv")
print("  - output/multicollinearity/vif_table_children_base.csv")

# ============================================================================
# PART 5: CRITICAL ASSESSMENT - COMPARE TO OLD VERSION
# ============================================================================

print("\n" + "="*80)
print("CRITICAL COMPARISON: BASE FEATURES vs OLD VERSION")
print("="*80)

print("\n📊 OLD VERSION (with composite features):")
print("  - Women: 11 features with VIF = ∞")
print("  - Children: 11 features with VIF = ∞")
print("  - Problem: Composite features were perfect linear combinations")

print(f"\n📊 NEW VERSION (base features only):")
print(f"  - Women: {women_vif_inf} features with VIF = ∞")
print(f"  - Children: {children_vif_inf} features with VIF = ∞")

if women_vif_inf == 0 and children_vif_inf == 0:
    print("\n✅ SUCCESS: All perfect collinearity issues ELIMINATED!")
    print("   Base features approach is working as expected!")
else:
    print("\n⚠️  WARNING: Unexpected perfect collinearity detected")
    print("   Review features with VIF = ∞")

# ============================================================================
# PART 6: VISUALIZATIONS
# ============================================================================

print("\n[STEP 6] Creating correlation heatmaps...")

# Figure 1: Women correlation heatmap
fig, ax = plt.subplots(figsize=(16, 14))

# Create mask for upper triangle
mask = np.triu(np.ones_like(women_corr, dtype=bool))

# Plot heatmap
sns.heatmap(women_corr, mask=mask, annot=False, cmap='RdBu_r', 
            center=0, vmin=-1, vmax=1, square=True, linewidths=0.5,
            cbar_kws={'label': 'Spearman Correlation'})

plt.title('Correlation Matrix - Women (Base Features Only)\nRohingya Refugee Study - Wave 1', 
          fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('output/figures/correlation_heatmap_women_base.png', dpi=300, bbox_inches='tight')
plt.close()

print("✓ Figure saved: output/figures/correlation_heatmap_women_base.png")

# Figure 2: Children correlation heatmap
fig, ax = plt.subplots(figsize=(16, 14))

# Create mask for upper triangle
mask = np.triu(np.ones_like(children_corr, dtype=bool))

# Plot heatmap
sns.heatmap(children_corr, mask=mask, annot=False, cmap='RdBu_r', 
            center=0, vmin=-1, vmax=1, square=True, linewidths=0.5,
            cbar_kws={'label': 'Spearman Correlation'})

plt.title('Correlation Matrix - Children (Base Features Only)\nRohingya Refugee Study - Wave 1', 
          fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('output/figures/correlation_heatmap_children_base.png', dpi=300, bbox_inches='tight')
plt.close()

print("✓ Figure saved: output/figures/correlation_heatmap_children_base.png")

# Figure 3: VIF comparison bar plot
fig, axes = plt.subplots(1, 2, figsize=(16, 8))

# Women VIF plot
women_vif_plot = women_vif[women_vif['VIF'] != np.inf].copy()
if len(women_vif_plot) > 0:
    colors = ['red' if x > 10 else 'orange' if x > 5 else 'green' 
              for x in women_vif_plot['VIF']]
    
    axes[0].barh(range(len(women_vif_plot)), women_vif_plot['VIF'], color=colors, alpha=0.7)
    axes[0].set_yticks(range(len(women_vif_plot)))
    axes[0].set_yticklabels(women_vif_plot['Feature'], fontsize=9)
    axes[0].axvline(x=5, color='orange', linestyle='--', linewidth=2, alpha=0.5, label='VIF=5 (Concerning)')
    axes[0].axvline(x=10, color='red', linestyle='--', linewidth=2, alpha=0.5, label='VIF=10 (Severe)')
    axes[0].set_xlabel('VIF Value', fontsize=12, fontweight='bold')
    axes[0].set_title(f'Women (n={len(women_ml)})', fontsize=13, fontweight='bold')
    axes[0].legend(fontsize=9)
    axes[0].grid(axis='x', alpha=0.3)
    axes[0].invert_yaxis()

# Children VIF plot
children_vif_plot = children_vif[children_vif['VIF'] != np.inf].copy()
if len(children_vif_plot) > 0:
    colors = ['red' if x > 10 else 'orange' if x > 5 else 'green' 
              for x in children_vif_plot['VIF']]
    
    axes[1].barh(range(len(children_vif_plot)), children_vif_plot['VIF'], color=colors, alpha=0.7)
    axes[1].set_yticks(range(len(children_vif_plot)))
    axes[1].set_yticklabels(children_vif_plot['Feature'], fontsize=9)
    axes[1].axvline(x=5, color='orange', linestyle='--', linewidth=2, alpha=0.5, label='VIF=5 (Concerning)')
    axes[1].axvline(x=10, color='red', linestyle='--', linewidth=2, alpha=0.5, label='VIF=10 (Severe)')
    axes[1].set_xlabel('VIF Value', fontsize=12, fontweight='bold')
    axes[1].set_title(f'Children (n={len(children_ml)})', fontsize=13, fontweight='bold')
    axes[1].legend(fontsize=9)
    axes[1].grid(axis='x', alpha=0.3)
    axes[1].invert_yaxis()

plt.suptitle('Variance Inflation Factors (VIF) - Base Features Only\nRohingya Refugee Study - Wave 1', 
             fontsize=14, fontweight='bold', y=1.00)
plt.tight_layout()
plt.savefig('output/figures/vif_comparison_base.png', dpi=300, bbox_inches='tight')
plt.close()

print("✓ Figure saved: output/figures/vif_comparison_base.png")

# ============================================================================
# PART 7: CREATE SUMMARY REPORT
# ============================================================================

print("\n[STEP 7] Creating summary report...")

summary_report = []

# Overall summary
summary_report.append("="*80)
summary_report.append("MULTICOLLINEARITY ASSESSMENT SUMMARY - BASE FEATURES ONLY")
summary_report.append("="*80)
summary_report.append(f"\nDate: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
summary_report.append(f"Study: Rohingya Refugee Mental Health Prediction - Wave 1")
summary_report.append(f"Analysis: Day 2 - Multicollinearity Assessment")

# Women summary
summary_report.append("\n" + "-"*80)
summary_report.append(f"WOMEN DATASET (n={len(women_ml)}, {len(base_features_women)} features)")
summary_report.append("-"*80)
if women_dropped:
    summary_report.append(f"\n⚠️  Constant features dropped (zero variance): {len(women_dropped)}")
    for feat in women_dropped:
        summary_report.append(f"     - {feat} (all zeros)")
summary_report.append(f"\nSpearman Correlations:")
summary_report.append(f"  - Feature pairs with |ρ| > 0.70: {len(women_high_corr)}")
summary_report.append(f"\nVariance Inflation Factors:")
summary_report.append(f"  - VIF = ∞ (Perfect collinearity): {women_vif_inf}")
summary_report.append(f"  - VIF > 10 (Severe): {women_vif_severe}")
summary_report.append(f"  - 5 < VIF ≤ 10 (Concerning): {women_vif_concerning}")
summary_report.append(f"  - VIF ≤ 5 (Acceptable): {women_vif_acceptable}")

if women_vif_severe > 0:
    severe_features = women_vif[women_vif['VIF'] > 10]['Feature'].tolist()
    summary_report.append(f"\n⚠️  Features with VIF > 10:")
    for feat in severe_features:
        vif_val = women_vif[women_vif['Feature'] == feat]['VIF'].values[0]
        summary_report.append(f"     - {feat}: VIF = {vif_val:.2f}")

# Children summary
summary_report.append("\n" + "-"*80)
summary_report.append(f"CHILDREN DATASET (n={len(children_ml)}, {len(base_features_children)} features)")
summary_report.append("-"*80)
if children_dropped:
    summary_report.append(f"\n⚠️  Constant features dropped (zero variance): {len(children_dropped)}")
    for feat in children_dropped:
        summary_report.append(f"     - {feat} (all zeros)")
summary_report.append(f"\nSpearman Correlations:")
summary_report.append(f"  - Feature pairs with |ρ| > 0.70: {len(children_high_corr)}")
summary_report.append(f"\nVariance Inflation Factors:")
summary_report.append(f"  - VIF = ∞ (Perfect collinearity): {children_vif_inf}")
summary_report.append(f"  - VIF > 10 (Severe): {children_vif_severe}")
summary_report.append(f"  - 5 < VIF ≤ 10 (Concerning): {children_vif_concerning}")
summary_report.append(f"  - VIF ≤ 5 (Acceptable): {children_vif_acceptable}")

if children_vif_severe > 0:
    severe_features = children_vif[children_vif['VIF'] > 10]['Feature'].tolist()
    summary_report.append(f"\n⚠️  Features with VIF > 10:")
    for feat in severe_features:
        vif_val = children_vif[children_vif['Feature'] == feat]['VIF'].values[0]
        summary_report.append(f"     - {feat}: VIF = {vif_val:.2f}")

# Comparison to old version
summary_report.append("\n" + "-"*80)
summary_report.append("COMPARISON TO OLD VERSION")
summary_report.append("-"*80)
summary_report.append("\nOLD VERSION (with composite features):")
summary_report.append("  - Women: 11 features with VIF = ∞")
summary_report.append("  - Children: 11 features with VIF = ∞")
summary_report.append("  - Issues: Composite features (recency_score, severity_score, type_count)")
summary_report.append("            were perfect linear combinations of base features")
summary_report.append("\nNEW VERSION (base features only):")
summary_report.append(f"  - Women: {women_vif_inf} features with VIF = ∞")
summary_report.append(f"  - Children: {children_vif_inf} features with VIF = ∞")

if women_vif_inf == 0 and children_vif_inf == 0:
    summary_report.append("\n✅ SUCCESS: All perfect collinearity issues eliminated!")
else:
    summary_report.append("\n⚠️  WARNING: Unexpected perfect collinearity detected")

# Recommendations
summary_report.append("\n" + "-"*80)
summary_report.append("RECOMMENDATIONS FOR ML MODELING")
summary_report.append("-"*80)

if women_vif_inf == 0 and children_vif_inf == 0:
    summary_report.append("\n✅ PROCEED with base features for ML models:")
    summary_report.append("  1. Elastic Net: Can handle remaining multicollinearity with regularization")
    summary_report.append("  2. Random Forest: Naturally handles correlated features")
    summary_report.append("  3. XGBoost/CatBoost: Tree-based models robust to multicollinearity")
    summary_report.append("  4. SHAP analysis: Will produce stable feature importance rankings")
else:
    summary_report.append("\n⚠️  REVIEW features with VIF = ∞ before proceeding")
    summary_report.append("  - Investigate source of perfect collinearity")
    summary_report.append("  - Consider removing one feature from each perfect pair")

summary_report.append("\n" + "="*80)

# Save summary report
summary_text = "\n".join(summary_report)
with open('output/multicollinearity/day2_summary_report.txt', 'w') as f:
    f.write(summary_text)

print("\n✓ Summary report saved: output/multicollinearity/day2_summary_report.txt")

# Print summary to console
print("\n" + summary_text)

# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "="*80)
print("DAY 2 COMPLETE - MULTICOLLINEARITY ASSESSMENT")
print("="*80)

print(f"\n✓ Datasets analyzed:")
print(f"  - Women:   {len(women_ml)} participants, {len(base_features_women)} features")
print(f"  - Children: {len(children_ml)} participants, {len(base_features_children)} features")

print(f"\n✓ Analyses completed:")
print(f"  1. Spearman correlation matrices")
print(f"  2. High correlation identification (|ρ| > 0.70)")
print(f"  3. Variance Inflation Factor (VIF) calculation")
print(f"  4. Comparison to old version with composite features")
print(f"  5. Visualization (correlation heatmaps, VIF plots)")

print(f"\n✓ Files created:")
file_num = 1
print(f"  {file_num}. output/multicollinearity/correlation_matrix_women_base.csv")
file_num += 1
print(f"  {file_num}. output/multicollinearity/correlation_matrix_children_base.csv")
file_num += 1
print(f"  {file_num}. output/multicollinearity/high_correlations_women_base.csv")
file_num += 1
print(f"  {file_num}. output/multicollinearity/high_correlations_children_base.csv")
file_num += 1
print(f"  {file_num}. output/multicollinearity/vif_table_women_base.csv")
file_num += 1
print(f"  {file_num}. output/multicollinearity/vif_table_children_base.csv")
file_num += 1
if women_dropped or children_dropped:
    print(f"  {file_num}. output/multicollinearity/dropped_constant_features.csv")
    file_num += 1
print(f"  {file_num}. output/multicollinearity/day2_summary_report.txt")
file_num += 1
print(f"  {file_num}. output/figures/correlation_heatmap_women_base.png")
file_num += 1
print(f"  {file_num}. output/figures/correlation_heatmap_children_base.png")
file_num += 1
print(f"  {file_num}. output/figures/vif_comparison_base.png")

print(f"\n✓ Key findings:")
if women_dropped or children_dropped:
    print(f"  - Constant features dropped: Women={len(women_dropped)}, Children={len(children_dropped)}")
print(f"  - Women: {women_vif_inf} features with VIF = ∞ (was 11 in old version)")
print(f"  - Children: {children_vif_inf} features with VIF = ∞ (was 11 in old version)")

if women_vif_inf == 0 and children_vif_inf == 0:
    print("\n✅ MAJOR SUCCESS: Base features approach eliminated all perfect collinearity!")
    print("   Ready to proceed with ML model training on Days 3-4")
else:
    print("\n⚠️  Review VIF = ∞ features before proceeding to Day 3")

print("\n✓ Next steps (Days 3-4):")
print("  → Train baseline ML models (Elastic Net, Random Forest, etc.)")
print("  → Calculate model performance metrics")
print("  → Run SHAP analysis for feature importance")
print("  → Lock models for external validation")

print("\n" + "="*80)
print(f"Processing completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*80)

print("\n✓ SUCCESS: Day 2 multicollinearity assessment complete!")
print("  Next step: Run Day 3-4 baseline model training")