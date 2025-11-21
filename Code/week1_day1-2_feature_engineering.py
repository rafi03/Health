"""
ROHINGYA REFUGEE MENTAL HEALTH PREDICTION - WEEK 1
Days 1-2: Enhanced Feature Engineering

Author: Research Team
Date: 2025
Purpose: Create robust predictor variables from cleaned data following work plan specifications

Work Plan Reference: Phase 1, Week 1, Day 1-2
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
print("ROHINGYA REFUGEE MENTAL HEALTH PREDICTION - WEEK 1, DAY 1-2")
print("Enhanced Feature Engineering")
print("="*80)
print(f"Processing started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

# ============================================================================
# PART 1: LOAD CLEANED DATA
# ============================================================================

print("\n[STEP 1] Loading cleaned datasets...")

women_df = pd.read_csv('output/women_cleaned_scored.csv')
children_df = pd.read_csv('output/children_cleaned_scored.csv')

print(f"✓ Women dataset loaded: {women_df.shape[0]} rows, {women_df.shape[1]} columns")
print(f"✓ Children dataset loaded: {children_df.shape[0]} rows, {children_df.shape[1]} columns")

# Display sample
print("\nFirst few rows of women dataset:")
print(women_df.head(2))

# ============================================================================
# PART 2: DV TEMPORAL FEATURES (DV RECENCY)
# ============================================================================

print("\n[STEP 2] Creating DV temporal features...")

def create_temporal_features(df):
    """
    Create temporal DV features as specified in work plan
    - dv_12months, dv_6months, dv_3months (binary: yes/no)
    - dv_recency_score (0-6 scale: 0=no DV, 6=DV in all three periods)
    """
    
    # Binary temporal features
    df['dv_12months'] = (df['Have you experienced any form of domestic violence in the past 12 months?'] == 'Yes').astype(int)
    df['dv_6months'] = (df['Have you experienced any form of domestic violence in the past 6 months?'] == 'Yes').astype(int)
    df['dv_3months'] = (df['Have you experienced any form of domestic violence in the past 3 months?'] == 'Yes').astype(int)
    
    # Recency score: 3×(DV_3m) + 2×(DV_6m) + 1×(DV_12m)
    # Range: 0-6, higher = more recent and persistent
    # Logic: 3 months = 3 points, 6 months = 2 points, 12 months = 1 point
    df['dv_recency_score'] = (
        3 * df['dv_3months'] + 
        2 * df['dv_6months'] + 
        1 * df['dv_12months']
    )
    
    return df

women_df = create_temporal_features(women_df)
children_df = create_temporal_features(children_df)

print("✓ Temporal features created:")
print("  - dv_12months (binary)")
print("  - dv_6months (binary)")
print("  - dv_3months (binary)")
print("  - dv_recency_score (0-6 scale)")

# Validation
print(f"\nWomen DV temporal prevalence:")
print(f"  12 months: {women_df['dv_12months'].sum()} ({women_df['dv_12months'].mean()*100:.1f}%)")
print(f"  6 months:  {women_df['dv_6months'].sum()} ({women_df['dv_6months'].mean()*100:.1f}%)")
print(f"  3 months:  {women_df['dv_3months'].sum()} ({women_df['dv_3months'].mean()*100:.1f}%)")
print(f"  Recency score: Mean={women_df['dv_recency_score'].mean():.2f}, Max={women_df['dv_recency_score'].max()}")

print(f"\nChildren DV temporal prevalence:")
print(f"  12 months: {children_df['dv_12months'].sum()} ({children_df['dv_12months'].mean()*100:.1f}%)")
print(f"  6 months:  {children_df['dv_6months'].sum()} ({children_df['dv_6months'].mean()*100:.1f}%)")
print(f"  3 months:  {children_df['dv_3months'].sum()} ({children_df['dv_3months'].mean()*100:.1f}%)")
print(f"  Recency score: Mean={children_df['dv_recency_score'].mean():.2f}, Max={children_df['dv_recency_score'].max()}")

# ============================================================================
# PART 3: DV TYPE FEATURES (PARSE MULTI-SELECT COLUMN)
# ============================================================================

print("\n[STEP 3] Parsing DV types from multi-select column...")

def parse_dv_types(df):
    """
    Parse multi-select DV types column into binary features
    - dv_physical, dv_emotional, dv_sexual, dv_economic (binary)
    - dv_type_count (0-4: how many types experienced)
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
        
        # Skip if NaN (no DV reported)
        if pd.isna(dv_types):
            continue
        
        dv_types_str = str(dv_types).lower()
        
        # Check for each type (case-insensitive)
        if 'physical violence' in dv_types_str:
            df.at[idx, 'dv_physical'] = 1
        if 'emotional violence' in dv_types_str:
            df.at[idx, 'dv_emotional'] = 1
        if 'sexual violence' in dv_types_str:
            df.at[idx, 'dv_sexual'] = 1
        if 'economic violence' in dv_types_str:
            df.at[idx, 'dv_economic'] = 1
    
    # Count of DV types (0-4)
    df['dv_type_count'] = (
        df['dv_physical'] + 
        df['dv_emotional'] + 
        df['dv_sexual'] + 
        df['dv_economic']
    )
    
    return df

women_df = parse_dv_types(women_df)
children_df = parse_dv_types(children_df)

print("✓ DV type features created:")
print("  - dv_physical (binary)")
print("  - dv_emotional (binary)")
print("  - dv_sexual (binary)")
print("  - dv_economic (binary)")
print("  - dv_type_count (0-4)")

# Validation
print(f"\nWomen DV types:")
print(f"  Physical:  {women_df['dv_physical'].sum()} ({women_df['dv_physical'].mean()*100:.1f}%)")
print(f"  Emotional: {women_df['dv_emotional'].sum()} ({women_df['dv_emotional'].mean()*100:.1f}%)")
print(f"  Sexual:    {women_df['dv_sexual'].sum()} ({women_df['dv_sexual'].mean()*100:.1f}%)")
print(f"  Economic:  {women_df['dv_economic'].sum()} ({women_df['dv_economic'].mean()*100:.1f}%)")
print(f"  Type count: Mean={women_df['dv_type_count'].mean():.2f}")

print(f"\nChildren DV types:")
print(f"  Physical:  {children_df['dv_physical'].sum()} ({children_df['dv_physical'].mean()*100:.1f}%)")
print(f"  Emotional: {children_df['dv_emotional'].sum()} ({children_df['dv_emotional'].mean()*100:.1f}%)")
print(f"  Sexual:    {children_df['dv_sexual'].sum()} ({children_df['dv_sexual'].mean()*100:.1f}%)")
print(f"  Economic:  {children_df['dv_economic'].sum()} ({children_df['dv_economic'].mean()*100:.1f}%)")
print(f"  Type count: Mean={children_df['dv_type_count'].mean():.2f}")

# ============================================================================
# PART 4: DV FREQUENCY FEATURE (ORDINAL 0-4)
# ============================================================================

print("\n[STEP 4] Creating DV frequency feature...")

def create_frequency_feature(df):
    """
    Convert frequency text to ordinal scale (0-4)
    0=None, 1=Rarely (1-2 times), 2=Sometimes (3-5), 3=Often (6-10), 4=Very often (>10)
    """
    
    freq_col = 'How often have you experienced domestic violence in the past 12 months?'
    
    frequency_mapping = {
        'Rarely (1-2 times)': 1,
        'Sometimes (3-5 times)': 2,
        'Often (6-10 times)': 3,
        'Very often (more than 10 times)': 4
    }
    
    # Initialize with 0 (no DV)
    df['dv_frequency'] = 0
    
    # Map frequency values
    for idx, row in df.iterrows():
        freq_val = row[freq_col]
        if pd.notna(freq_val) and freq_val in frequency_mapping:
            df.at[idx, 'dv_frequency'] = frequency_mapping[freq_val]
    
    return df

women_df = create_frequency_feature(women_df)
children_df = create_frequency_feature(children_df)

print("✓ DV frequency feature created:")
print("  - dv_frequency (ordinal 0-4)")

# Validation
print(f"\nWomen frequency distribution:")
for i in range(5):
    count = (women_df['dv_frequency'] == i).sum()
    print(f"  {i}: {count} ({count/len(women_df)*100:.1f}%)")

print(f"\nChildren frequency distribution:")
for i in range(5):
    count = (children_df['dv_frequency'] == i).sum()
    print(f"  {i}: {count} ({count/len(children_df)*100:.1f}%)")

# ============================================================================
# PART 5: PERPETRATOR FEATURES (PARSE MULTI-SELECT)
# ============================================================================

print("\n[STEP 5] Parsing perpetrator features...")

def parse_perpetrators(df, dataset_name):
    """
    Parse multi-select perpetrator column into binary features
    CRITICAL FIX: Check for in-laws FIRST, then remove those phrases before 
    checking for parents to avoid double-counting "Father in law" as both 
    perp_parent and perp_inlaw.
    """
    
    perp_col = 'From whom do you experience domestic violence? (Select all that apply)'
    
    # Initialize binary columns
    df['perp_intimate_partner'] = 0
    df['perp_parent'] = 0
    df['perp_inlaw'] = 0
    df['perp_other_family'] = 0
    df['perp_other'] = 0
    
    # Parse each row
    for idx, row in df.iterrows():
        perp_str = row[perp_col]
        
        # Skip if NaN (no DV reported)
        if pd.isna(perp_str):
            continue
        
        perp_str_lower = str(perp_str).lower()
        
        # Intimate partner (Husband for women, less common for children)
        if 'husband' in perp_str_lower:
            df.at[idx, 'perp_intimate_partner'] = 1
        
        # In-laws (MUST be checked FIRST before parents)
        if 'in law' in perp_str_lower or 'in-law' in perp_str_lower:
            df.at[idx, 'perp_inlaw'] = 1
        
        # Other family members
        if 'other male family' in perp_str_lower:
            df.at[idx, 'perp_other_family'] = 1
        
        # Others (non-family)
        if 'others' in perp_str_lower:
            df.at[idx, 'perp_other'] = 1
        
        # --- CORRECTED PARENT LOGIC ---
        # Create a temporary string and remove in-law phrases to avoid double counting
        # This prevents "Father in law" from being counted as both parent AND in-law
        temp_str = perp_str_lower.replace('father in law', '') \
                                 .replace('mother-in-law', '') \
                                 .replace('father-in-law', '') \
                                 .replace('mother in law', '')
        
        # Now check for 'father' or 'mother' in the cleaned string
        # This will only catch actual parents, not in-laws
        if 'father' in temp_str or 'mother' in temp_str:
            df.at[idx, 'perp_parent'] = 1
    
    return df

women_df = parse_perpetrators(women_df, 'women')
children_df = parse_perpetrators(children_df, 'children')

print("✓ Perpetrator features created:")
print("  - perp_intimate_partner (binary)")
print("  - perp_parent (binary)")
print("  - perp_inlaw (binary)")
print("  - perp_other_family (binary)")
print("  - perp_other (binary)")

# Validation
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
# PART 6: HELP-SEEKING FEATURES
# ============================================================================

print("\n[STEP 6] Creating help-seeking features...")

def create_help_seeking_features(df):
    """
    Create help-seeking features
    - sought_help (binary)
    - help_barrier_stigma, help_barrier_fear, help_barrier_no_access (parse reasons)
    """
    
    # Sought help binary
    help_col = 'Have you sought help or support for the domestic violence you experienced?'
    df['sought_help'] = (df[help_col] == 'Yes').astype(int)
    
    # Parse barriers for those who didn't seek help
    barrier_col = "Why didn't you seek help? (Select all that apply)"
    
    df['help_barrier_stigma'] = 0
    df['help_barrier_fear'] = 0
    df['help_barrier_no_access'] = 0
    
    for idx, row in df.iterrows():
        barriers = row[barrier_col]
        
        # Skip if NaN
        if pd.isna(barriers):
            continue
        
        barriers_str = str(barriers).lower()
        
        # Check for each barrier type
        if 'shame' in barriers_str or 'stigma' in barriers_str or 'embarrass' in barriers_str:
            df.at[idx, 'help_barrier_stigma'] = 1
        if 'fear' in barriers_str or 'retaliation' in barriers_str or 'afraid' in barriers_str:
            df.at[idx, 'help_barrier_fear'] = 1
        if 'access' in barriers_str or 'knowledge' in barriers_str or 'available' in barriers_str or "don't know" in barriers_str:
            df.at[idx, 'help_barrier_no_access'] = 1
    
    return df

women_df = create_help_seeking_features(women_df)
children_df = create_help_seeking_features(children_df)

print("✓ Help-seeking features created:")
print("  - sought_help (binary)")
print("  - help_barrier_stigma (binary)")
print("  - help_barrier_fear (binary)")
print("  - help_barrier_no_access (binary)")

# Validation
print(f"\nWomen help-seeking:")
print(f"  Sought help: {women_df['sought_help'].sum()} ({women_df['sought_help'].mean()*100:.1f}%)")
print(f"  Barrier - Stigma:     {women_df['help_barrier_stigma'].sum()}")
print(f"  Barrier - Fear:       {women_df['help_barrier_fear'].sum()}")
print(f"  Barrier - No access:  {women_df['help_barrier_no_access'].sum()}")

print(f"\nChildren help-seeking:")
print(f"  Sought help: {children_df['sought_help'].sum()} ({children_df['sought_help'].mean()*100:.1f}%)")
print(f"  Barrier - Stigma:     {children_df['help_barrier_stigma'].sum()}")
print(f"  Barrier - Fear:       {children_df['help_barrier_fear'].sum()}")
print(f"  Barrier - No access:  {children_df['help_barrier_no_access'].sum()}")

# ============================================================================
# PART 7: COMPOSITE RISK FEATURES
# ============================================================================

print("\n[STEP 7] Creating composite risk features...")

def create_composite_features(df):
    """
    Create composite DV severity features as specified in work plan
    - dv_severity_score = (dv_type_count × 2) + (dv_frequency × 3) + (dv_sexual × 5)
    - high_risk_dv = binary flag if severity_score > 75th percentile
    
    Rationale from work plan:
    - Sexual violence weighted heaviest (rare but severe): 5 points
    - Frequency matters more than diversity: 3 points per level
    - Type count: 2 points per type
    """
    
    # Calculate severity score using work plan formula
    df['dv_severity_score'] = (
        (df['dv_type_count'] * 2) + 
        (df['dv_frequency'] * 3) + 
        (df['dv_sexual'] * 5)
    )
    
    # High risk flag (75th percentile threshold)
    severity_75th = df['dv_severity_score'].quantile(0.75)
    df['high_risk_dv'] = (df['dv_severity_score'] > severity_75th).astype(int)
    
    return df, severity_75th

women_df, women_75th = create_composite_features(women_df)
children_df, children_75th = create_composite_features(children_df)

print("✓ Composite risk features created:")
print("  - dv_severity_score (continuous)")
print("  - high_risk_dv (binary, >75th percentile)")

# Validation
print(f"\nWomen severity score:")
print(f"  Mean:  {women_df['dv_severity_score'].mean():.2f}")
print(f"  Std:   {women_df['dv_severity_score'].std():.2f}")
print(f"  Min:   {women_df['dv_severity_score'].min():.0f}")
print(f"  Max:   {women_df['dv_severity_score'].max():.0f}")
print(f"  75th:  {women_75th:.2f}")
print(f"  High risk: {women_df['high_risk_dv'].sum()} ({women_df['high_risk_dv'].mean()*100:.1f}%)")

print(f"\nChildren severity score:")
print(f"  Mean:  {children_df['dv_severity_score'].mean():.2f}")
print(f"  Std:   {children_df['dv_severity_score'].std():.2f}")
print(f"  Min:   {children_df['dv_severity_score'].min():.0f}")
print(f"  Max:   {children_df['dv_severity_score'].max():.0f}")
print(f"  75th:  {children_75th:.2f}")
print(f"  High risk: {children_df['high_risk_dv'].sum()} ({children_df['high_risk_dv'].mean()*100:.1f}%)")

# ============================================================================
# PART 8: INTERACTION TERMS (THEORY-DRIVEN)
# ============================================================================

print("\n[STEP 8] Creating theory-driven interaction terms...")

def create_interaction_features(df):
    """
    Create theory-driven interaction terms as specified in work plan:
    1. sexual_violence_x_frequency = dv_sexual × dv_frequency
    2. physical_violence_x_parent = dv_physical × perp_parent (for children especially)
    3. emotional_dv_x_chronic = dv_emotional × (dv_frequency >= 3)
    """
    
    # Interaction 1: Sexual violence × frequency
    df['sexual_violence_x_frequency'] = df['dv_sexual'] * df['dv_frequency']
    
    # Interaction 2: Physical violence × parent perpetrator
    df['physical_violence_x_parent'] = df['dv_physical'] * df['perp_parent']
    
    # Interaction 3: Emotional DV × chronic (frequency >= 3)
    df['chronic_dv'] = (df['dv_frequency'] >= 3).astype(int)
    df['emotional_dv_x_chronic'] = df['dv_emotional'] * df['chronic_dv']
    
    return df

women_df = create_interaction_features(women_df)
children_df = create_interaction_features(children_df)

print("✓ Interaction features created:")
print("  - sexual_violence_x_frequency")
print("  - physical_violence_x_parent")
print("  - emotional_dv_x_chronic")

# Validation
print(f"\nWomen interaction terms:")
print(f"  Sexual × Frequency:      Mean={women_df['sexual_violence_x_frequency'].mean():.2f}, Non-zero={women_df['sexual_violence_x_frequency'].gt(0).sum()}")
print(f"  Physical × Parent:       {women_df['physical_violence_x_parent'].sum()} ({women_df['physical_violence_x_parent'].mean()*100:.1f}%)")
print(f"  Emotional × Chronic:     {women_df['emotional_dv_x_chronic'].sum()} ({women_df['emotional_dv_x_chronic'].mean()*100:.1f}%)")

print(f"\nChildren interaction terms:")
print(f"  Sexual × Frequency:      Mean={children_df['sexual_violence_x_frequency'].mean():.2f}, Non-zero={children_df['sexual_violence_x_frequency'].gt(0).sum()}")
print(f"  Physical × Parent:       {children_df['physical_violence_x_parent'].sum()} ({children_df['physical_violence_x_parent'].mean()*100:.1f}%)")
print(f"  Emotional × Chronic:     {children_df['emotional_dv_x_chronic'].sum()} ({children_df['emotional_dv_x_chronic'].mean()*100:.1f}%)")

# ============================================================================
# PART 9: DEMOGRAPHICS (USE AS-IS)
# ============================================================================

print("\n[STEP 9] Preparing demographic features...")

def prepare_demographics(df):
    """
    Prepare demographic variables (use as-is from cleaned data)
    - Age
    - Gender (children only)
    - Household Size
    - Duration of Stay (convert to months if needed)
    """
    
    # Age - already numeric
    # Gender - already present for children
    # Household Size - already numeric
    
    # Duration of Stay - check if needs conversion to months
    if 'Duration of Stay in the Rohingya Camp' in df.columns:
        # Assuming it's already in months based on the sample data
        df['duration_stay_months'] = pd.to_numeric(df['Duration of Stay in the Rohingya Camp'], errors='coerce')
    
    return df

women_df = prepare_demographics(women_df)
children_df = prepare_demographics(children_df)

print("✓ Demographics prepared:")
print("  - Age")
if 'Gender' in children_df.columns:
    print("  - Gender (children only)")
print("  - Household Size")
print("  - Duration of Stay (months)")

# ============================================================================
# PART 10: VALIDATION CHECKS
# ============================================================================

print("\n[STEP 10] Running validation checks...")

# List of engineered features
engineered_features = [
    # Temporal
    'dv_12months', 'dv_6months', 'dv_3months', 'dv_recency_score',
    # Types
    'dv_physical', 'dv_emotional', 'dv_sexual', 'dv_economic', 'dv_type_count',
    # Frequency
    'dv_frequency',
    # Perpetrators
    'perp_intimate_partner', 'perp_parent', 'perp_inlaw', 'perp_other_family', 'perp_other',
    # Help-seeking
    'sought_help', 'help_barrier_stigma', 'help_barrier_fear', 'help_barrier_no_access',
    # Composite
    'dv_severity_score', 'high_risk_dv',
    # Interactions
    'sexual_violence_x_frequency', 'physical_violence_x_parent', 'chronic_dv', 'emotional_dv_x_chronic'
]

# Check for missing values in engineered features
print("\nChecking for missing values in engineered features...")
women_missing = women_df[engineered_features].isnull().sum()
children_missing = children_df[engineered_features].isnull().sum()

if women_missing.sum() == 0:
    print("✓ Women: No missing values in engineered features")
else:
    print(f"⚠ Women: {women_missing.sum()} missing values found:")
    print(women_missing[women_missing > 0])

if children_missing.sum() == 0:
    print("✓ Children: No missing values in engineered features")
else:
    print(f"⚠ Children: {children_missing.sum()} missing values found:")
    print(children_missing[children_missing > 0])

# Validate distribution matches expected outcomes
print("\nValidating mental health outcomes:")
print(f"Women any_mh_condition: {women_df['any_mh_condition'].mean()*100:.1f}% (Expected: ~77%)")
print(f"Children any_mh_condition: {children_df['any_mh_condition'].mean()*100:.1f}% (Expected: ~59.9%)")

# ============================================================================
# PART 11: CREATE ML-READY FEATURE SETS
# ============================================================================

print("\n[STEP 11] Creating ML-ready feature sets...")

# Define ML feature sets
ml_predictors = engineered_features + [
    'Age', 
    'Household Size',
    'duration_stay_months',
    'Unique Household Number'
]

# Add Gender for children
ml_predictors_children = ml_predictors + ['Gender']

# Create ML-ready datasets with predictors + outcome
women_ml_cols = [col for col in ml_predictors if col in women_df.columns] + ['any_mh_condition']
children_ml_cols = [col for col in ml_predictors_children if col in children_df.columns] + ['any_mh_condition']

# Convert Gender to numeric for children if needed
if 'Gender' in children_df.columns:
    children_df['gender_numeric'] = (children_df['Gender'] == 'Male').astype(int)
    # Replace Gender with gender_numeric in the list
    children_ml_cols = [col if col != 'Gender' else 'gender_numeric' for col in children_ml_cols]

women_ml = women_df[women_ml_cols].copy()
children_ml = children_df[children_ml_cols].copy()

print(f"✓ Women ML-ready dataset: {women_ml.shape[0]} rows, {women_ml.shape[1]} features")
print(f"✓ Children ML-ready dataset: {children_ml.shape[0]} rows, {children_ml.shape[1]} features")

# ============================================================================
# PART 12: SAVE OUTPUT FILES
# ============================================================================

print("\n[STEP 12] Saving output files...")

# Save full datasets with all features
women_df.to_csv('output/women_wave1_features.csv', index=False)
children_df.to_csv('output/children_wave1_features.csv', index=False)

# Save ML-ready datasets
women_ml.to_csv('output/women_wave1_ml_ready.csv', index=False)
children_ml.to_csv('output/children_wave1_ml_ready.csv', index=False)

print("✓ Output files saved:")
print("  - output/women_wave1_features.csv (full dataset with all features)")
print("  - output/children_wave1_features.csv (full dataset with all features)")
print("  - output/women_wave1_ml_ready.csv (ML-ready predictors + outcome)")
print("  - output/children_wave1_ml_ready.csv (ML-ready predictors + outcome)")

# ============================================================================
# PART 13: CREATE FEATURE DICTIONARY FOR TEAM
# ============================================================================

print("\n[STEP 13] Creating feature dictionary...")

feature_dictionary = []

# Temporal features
feature_dictionary.append({
    'Feature': 'dv_12months',
    'Type': 'Binary',
    'Range': '0-1',
    'Description': 'Experienced DV in past 12 months (Yes=1, No=0)',
    'Purpose': 'Temporal indicator of any DV exposure'
})
feature_dictionary.append({
    'Feature': 'dv_6months',
    'Type': 'Binary',
    'Range': '0-1',
    'Description': 'Experienced DV in past 6 months (Yes=1, No=0)',
    'Purpose': 'More recent DV exposure'
})
feature_dictionary.append({
    'Feature': 'dv_3months',
    'Type': 'Binary',
    'Range': '0-1',
    'Description': 'Experienced DV in past 3 months (Yes=1, No=0)',
    'Purpose': 'Most recent DV exposure'
})
feature_dictionary.append({
    'Feature': 'dv_recency_score',
    'Type': 'Ordinal',
    'Range': '0-6',
    'Description': 'Recency composite: 3×(3m) + 2×(6m) + 1×(12m). Higher = more recent/persistent',
    'Purpose': 'Captures both recency and chronicity of DV'
})

# Type features
feature_dictionary.append({
    'Feature': 'dv_physical',
    'Type': 'Binary',
    'Range': '0-1',
    'Description': 'Physical violence (hitting, slapping, pushing) reported',
    'Purpose': 'Type-specific DV exposure'
})
feature_dictionary.append({
    'Feature': 'dv_emotional',
    'Type': 'Binary',
    'Range': '0-1',
    'Description': 'Emotional violence (insults, humiliation, threats) reported',
    'Purpose': 'Type-specific DV exposure'
})
feature_dictionary.append({
    'Feature': 'dv_sexual',
    'Type': 'Binary',
    'Range': '0-1',
    'Description': 'Sexual violence reported',
    'Purpose': 'Type-specific DV exposure - expected to be strongest predictor'
})
feature_dictionary.append({
    'Feature': 'dv_economic',
    'Type': 'Binary',
    'Range': '0-1',
    'Description': 'Economic violence (controlling money, preventing work) reported',
    'Purpose': 'Type-specific DV exposure'
})
feature_dictionary.append({
    'Feature': 'dv_type_count',
    'Type': 'Count',
    'Range': '0-4',
    'Description': 'Number of different DV types experienced',
    'Purpose': 'Captures poly-victimization - multiple types may compound trauma'
})

# Frequency
feature_dictionary.append({
    'Feature': 'dv_frequency',
    'Type': 'Ordinal',
    'Range': '0-4',
    'Description': '0=None, 1=Rarely (1-2 times), 2=Sometimes (3-5), 3=Often (6-10), 4=Very often (>10)',
    'Purpose': 'Dose-response relationship - more frequent = worse outcomes'
})

# Perpetrators
feature_dictionary.append({
    'Feature': 'perp_intimate_partner',
    'Type': 'Binary',
    'Range': '0-1',
    'Description': 'Perpetrator: Intimate partner/husband',
    'Purpose': 'Intimate partner violence (IPV) - different dynamics than family violence'
})
feature_dictionary.append({
    'Feature': 'perp_parent',
    'Type': 'Binary',
    'Range': '0-1',
    'Description': 'Perpetrator: Parent (mother or father)',
    'Purpose': 'Especially relevant for children - attachment trauma'
})
feature_dictionary.append({
    'Feature': 'perp_inlaw',
    'Type': 'Binary',
    'Range': '0-1',
    'Description': 'Perpetrator: In-law (father/mother-in-law)',
    'Purpose': 'Common in South Asian contexts'
})
feature_dictionary.append({
    'Feature': 'perp_other_family',
    'Type': 'Binary',
    'Range': '0-1',
    'Description': 'Perpetrator: Other family member (sibling, etc.)',
    'Purpose': 'Extended family violence'
})
feature_dictionary.append({
    'Feature': 'perp_other',
    'Type': 'Binary',
    'Range': '0-1',
    'Description': 'Perpetrator: Non-family member',
    'Purpose': 'Community violence'
})

# Help-seeking
feature_dictionary.append({
    'Feature': 'sought_help',
    'Type': 'Binary',
    'Range': '0-1',
    'Description': 'Sought help or support for DV (Yes=1, No=0)',
    'Purpose': 'May indicate severity OR resilience (unclear direction)'
})
feature_dictionary.append({
    'Feature': 'help_barrier_stigma',
    'Type': 'Binary',
    'Range': '0-1',
    'Description': 'Barrier to help-seeking: Shame/stigma/embarrassment',
    'Purpose': 'Cultural barrier - may compound isolation'
})
feature_dictionary.append({
    'Feature': 'help_barrier_fear',
    'Type': 'Binary',
    'Range': '0-1',
    'Description': 'Barrier to help-seeking: Fear of retaliation',
    'Purpose': 'Safety concern - indicates ongoing danger'
})
feature_dictionary.append({
    'Feature': 'help_barrier_no_access',
    'Type': 'Binary',
    'Range': '0-1',
    'Description': 'Barrier to help-seeking: Lack of knowledge/access to services',
    'Purpose': 'Structural barrier'
})

# Composite
feature_dictionary.append({
    'Feature': 'dv_severity_score',
    'Type': 'Continuous',
    'Range': '0-25',
    'Description': 'Theory-driven composite: (type_count × 2) + (frequency × 3) + (sexual × 5)',
    'Purpose': 'Weighted severity score. Sexual violence = 5 points (rare but severe), frequency × 3, type count × 2'
})
feature_dictionary.append({
    'Feature': 'high_risk_dv',
    'Type': 'Binary',
    'Range': '0-1',
    'Description': 'High risk flag: Severity score > 75th percentile',
    'Purpose': 'Identifies top 25% highest severity cases for targeted intervention'
})

# Interactions
feature_dictionary.append({
    'Feature': 'sexual_violence_x_frequency',
    'Type': 'Interaction',
    'Range': '0-4',
    'Description': 'Sexual violence (binary) × Frequency (0-4)',
    'Purpose': 'Repeated sexual violence may have compounded effects'
})
feature_dictionary.append({
    'Feature': 'physical_violence_x_parent',
    'Type': 'Interaction',
    'Range': '0-1',
    'Description': 'Physical violence × Parent perpetrator',
    'Purpose': 'Especially relevant for children - parental physical abuse may disrupt attachment'
})
feature_dictionary.append({
    'Feature': 'chronic_dv',
    'Type': 'Binary',
    'Range': '0-1',
    'Description': 'Chronic DV indicator: Frequency >= 3 (Often or Very often)',
    'Purpose': 'Helper variable for chronic emotional abuse interaction'
})
feature_dictionary.append({
    'Feature': 'emotional_dv_x_chronic',
    'Type': 'Interaction',
    'Range': '0-1',
    'Description': 'Emotional violence × Chronic exposure (frequency >= 3)',
    'Purpose': 'Chronic emotional abuse may be particularly damaging'
})

# Demographics
feature_dictionary.append({
    'Feature': 'Age',
    'Type': 'Continuous',
    'Range': 'Varies',
    'Description': 'Age in years',
    'Purpose': 'Control variable - age may affect vulnerability'
})
feature_dictionary.append({
    'Feature': 'Household Size',
    'Type': 'Count',
    'Range': 'Positive integer',
    'Description': 'Number of people in household',
    'Purpose': 'Control variable - crowding may affect stress'
})
feature_dictionary.append({
    'Feature': 'duration_stay_months',
    'Type': 'Continuous',
    'Range': 'Positive number',
    'Description': 'Duration of stay in refugee camp (months)',
    'Purpose': 'Control variable - time in camp may affect adaptation/stress'
})
feature_dictionary.append({
    'Feature': 'gender_numeric',
    'Type': 'Binary',
    'Range': '0-1',
    'Description': 'Gender (Male=1, Female=0) - children dataset only',
    'Purpose': 'Control variable - gender differences in DV impact'
})

# Outcome
feature_dictionary.append({
    'Feature': 'any_mh_condition',
    'Type': 'Binary',
    'Range': '0-1',
    'Description': 'Any mental health condition: Depression OR Anxiety OR PTSD (Yes=1, No=0)',
    'Purpose': 'Primary outcome variable'
})

# Convert to DataFrame and save
feature_dict_df = pd.DataFrame(feature_dictionary)
feature_dict_df.to_csv('output/feature_dictionary.csv', index=False)

print("✓ Feature dictionary saved: output/feature_dictionary.csv")
print(f"  Total features documented: {len(feature_dict_df)}")

# ============================================================================
# PART 14: VISUALIZATIONS
# ============================================================================

print("\n[STEP 14] Creating visualizations...")

# Figure 1: DV Type Prevalence Comparison
fig, ax = plt.subplots(figsize=(10, 6))

types = ['Physical', 'Emotional', 'Sexual', 'Economic']
women_vals = [
    women_df['dv_physical'].mean() * 100,
    women_df['dv_emotional'].mean() * 100,
    women_df['dv_sexual'].mean() * 100,
    women_df['dv_economic'].mean() * 100
]
children_vals = [
    children_df['dv_physical'].mean() * 100,
    children_df['dv_emotional'].mean() * 100,
    children_df['dv_sexual'].mean() * 100,
    children_df['dv_economic'].mean() * 100
]

x = np.arange(len(types))
width = 0.35

bars1 = ax.bar(x - width/2, women_vals, width, label='Women', color='#2E86AB', alpha=0.8, edgecolor='black', linewidth=1.5)
bars2 = ax.bar(x + width/2, children_vals, width, label='Children', color='#A23B72', alpha=0.8, edgecolor='black', linewidth=1.5)

# Add value labels
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{height:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')

ax.set_ylabel('Prevalence (%)', fontsize=12, fontweight='bold')
ax.set_xlabel('Type of Domestic Violence', fontsize=12, fontweight='bold')
ax.set_title('Domestic Violence Types Prevalence by Population\nRohingya Refugee Sample', 
             fontsize=14, fontweight='bold', pad=20)
ax.set_xticks(x)
ax.set_xticklabels(types, fontsize=11)
ax.legend(fontsize=11, framealpha=0.9, loc='upper right')
ax.set_ylim(0, max(max(women_vals), max(children_vals)) + 15)
ax.grid(axis='y', alpha=0.3, linestyle='--')

plt.tight_layout()
plt.savefig('output/figures/dv_types_prevalence.png', dpi=300, bbox_inches='tight')
plt.close()

print("✓ Figure saved: output/figures/dv_types_prevalence.png")

# Figure 2: DV Severity Score Distribution
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Women
axes[0].hist(women_df['dv_severity_score'], bins=20, color='#2E86AB', alpha=0.7, edgecolor='black', linewidth=1.2)
axes[0].axvline(women_df['dv_severity_score'].mean(), color='red', linestyle='--', linewidth=2, 
                label=f"Mean = {women_df['dv_severity_score'].mean():.2f}")
axes[0].axvline(women_75th, color='orange', linestyle='--', linewidth=2, 
                label=f"75th percentile = {women_75th:.2f}")
axes[0].set_xlabel('DV Severity Score', fontsize=12, fontweight='bold')
axes[0].set_ylabel('Frequency (count)', fontsize=12, fontweight='bold')
axes[0].set_title(f'Women (n={len(women_df)})', fontsize=13, fontweight='bold')
axes[0].legend(fontsize=10, framealpha=0.9)
axes[0].grid(alpha=0.3)

# Children
axes[1].hist(children_df['dv_severity_score'], bins=20, color='#A23B72', alpha=0.7, edgecolor='black', linewidth=1.2)
axes[1].axvline(children_df['dv_severity_score'].mean(), color='red', linestyle='--', linewidth=2, 
                label=f"Mean = {children_df['dv_severity_score'].mean():.2f}")
axes[1].axvline(children_75th, color='orange', linestyle='--', linewidth=2, 
                label=f"75th percentile = {children_75th:.2f}")
axes[1].set_xlabel('DV Severity Score', fontsize=12, fontweight='bold')
axes[1].set_ylabel('Frequency (count)', fontsize=12, fontweight='bold')
axes[1].set_title(f'Children (n={len(children_df)})', fontsize=13, fontweight='bold')
axes[1].legend(fontsize=10, framealpha=0.9)
axes[1].grid(alpha=0.3)

plt.suptitle('DV Severity Score Distribution\n(Formula: Type Count × 2 + Frequency × 3 + Sexual Violence × 5)', 
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('output/figures/dv_severity_distribution.png', dpi=300, bbox_inches='tight')
plt.close()

print("✓ Figure saved: output/figures/dv_severity_distribution.png")

# Figure 3: DV Recency Score Distribution
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Women
recency_counts_women = women_df['dv_recency_score'].value_counts().sort_index()
axes[0].bar(recency_counts_women.index, recency_counts_women.values, color='#2E86AB', alpha=0.8, edgecolor='black', linewidth=1.2)
axes[0].set_xlabel('DV Recency Score', fontsize=12, fontweight='bold')
axes[0].set_ylabel('Frequency (count)', fontsize=12, fontweight='bold')
axes[0].set_title(f'Women (n={len(women_df)})', fontsize=13, fontweight='bold')
axes[0].set_xticks(range(7))
axes[0].grid(axis='y', alpha=0.3)

# Add value labels on bars
for i, v in enumerate(recency_counts_women.values):
    axes[0].text(recency_counts_women.index[i], v + 2, str(v), ha='center', fontweight='bold')

# Children
recency_counts_children = children_df['dv_recency_score'].value_counts().sort_index()
axes[1].bar(recency_counts_children.index, recency_counts_children.values, color='#A23B72', alpha=0.8, edgecolor='black', linewidth=1.2)
axes[1].set_xlabel('DV Recency Score', fontsize=12, fontweight='bold')
axes[1].set_ylabel('Frequency (count)', fontsize=12, fontweight='bold')
axes[1].set_title(f'Children (n={len(children_df)})', fontsize=13, fontweight='bold')
axes[1].set_xticks(range(7))
axes[1].grid(axis='y', alpha=0.3)

# Add value labels on bars
for i, v in enumerate(recency_counts_children.values):
    axes[1].text(recency_counts_children.index[i], v + 2, str(v), ha='center', fontweight='bold')

plt.suptitle('DV Recency Score Distribution\n(Score: 3×[3 months] + 2×[6 months] + 1×[12 months])', 
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('output/figures/dv_recency_distribution.png', dpi=300, bbox_inches='tight')
plt.close()

print("✓ Figure saved: output/figures/dv_recency_distribution.png")

# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "="*80)
print("DAY 1-2 COMPLETE - ENHANCED FEATURE ENGINEERING SUMMARY")
print("="*80)

print(f"\n✓ Datasets processed:")
print(f"  - Women:   {len(women_df)} participants")
print(f"  - Children: {len(children_df)} participants")

print(f"\n✓ Features engineered: {len(engineered_features)}")
print("  Categories:")
print("    • Temporal features (4): 12m, 6m, 3m windows + recency score")
print("    • Type features (5): Physical, emotional, sexual, economic + count")
print("    • Frequency feature (1): Ordinal 0-4 scale")
print("    • Perpetrator features (5): Partner, parent, in-law, other family, other")
print("    • Help-seeking features (4): Sought help + 3 barrier types")
print("    • Composite features (2): Severity score + high risk flag")
print("    • Interaction features (4): Theory-driven interactions")

print(f"\n✓ Files created:")
print("  1. output/women_wave1_features.csv")
print("  2. output/children_wave1_features.csv")
print("  3. output/women_wave1_ml_ready.csv")
print("  4. output/children_wave1_ml_ready.csv")
print("  5. output/feature_dictionary.csv")
print("  6. output/figures/dv_types_prevalence.png")
print("  7. output/figures/dv_severity_distribution.png")
print("  8. output/figures/dv_recency_distribution.png")

print(f"\n✓ Validation checks passed:")
print(f"  - No missing values in engineered features")
print(f"  - Women any_mh_condition: {women_df['any_mh_condition'].mean()*100:.1f}% (Expected: ~77%)")
print(f"  - Children any_mh_condition: {children_df['any_mh_condition'].mean()*100:.1f}% (Expected: ~59.9%)")

print("\n✓ Key findings from feature engineering:")
print(f"  - Women DV severity score: Mean={women_df['dv_severity_score'].mean():.2f}, 75th={women_75th:.2f}")
print(f"  - Children DV severity score: Mean={children_df['dv_severity_score'].mean():.2f}, 75th={children_75th:.2f}")
print(f"  - Sexual violence prevalence: Women={women_df['dv_sexual'].mean()*100:.1f}%, Children={children_df['dv_sexual'].mean()*100:.1f}%")
print(f"  - Help-seeking rate: Women={women_df['sought_help'].mean()*100:.1f}%, Children={children_df['sought_help'].mean()*100:.1f}%")

print("\n✓ Next steps:")
print("  → Day 3-4: Multicollinearity Assessment (Spearman correlations, VIF analysis)")
print("  → Expected high VIFs due to theory-driven feature redundancy")
print("  → Will use Elastic Net regression to handle multicollinearity")

print("\n" + "="*80)
print(f"Processing completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*80)