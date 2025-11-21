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