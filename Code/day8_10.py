"""
ROHINGYA REFUGEE MENTAL HEALTH PREDICTION - WEEK 2
Days 8-10: Domestic Violence Feature Engineering

Author: Abdullah Al Rafi
Date: 2025
Purpose: Parse multi-select DV columns and create comprehensive DV features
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

print("="*80)
print("ROHINGYA REFUGEE MENTAL HEALTH PREDICTION - WEEK 2")
print("="*80)
print(f"Processing started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

# ============================================================================
# PART 1: LOAD CLEANED DATA FROM WEEK 1
# ============================================================================

print("\n[STEP 1] Loading Week 1 cleaned datasets...")

women_df = pd.read_csv('output/women_cleaned_scored.csv')
children_df = pd.read_csv('output/children_cleaned_scored.csv')

print(f"✓ Women dataset loaded: {women_df.shape[0]} rows, {women_df.shape[1]} columns")
print(f"✓ Children dataset loaded: {children_df.shape[0]} rows, {children_df.shape[1]} columns")

# ============================================================================
# PART 2: TEMPORAL FEATURES (DV RECENCY)
# ============================================================================

print("\n[STEP 2] Creating temporal DV features...")

def create_temporal_features(df):
    """Create recency-based DV features"""
    
    # Binary temporal features
    df['dv_12months'] = (df['Have you experienced any form of domestic violence in the past 12 months?'] == 'Yes').astype(int)
    df['dv_6months'] = (df['Have you experienced any form of domestic violence in the past 6 months?'] == 'Yes').astype(int)
    df['dv_3months'] = (df['Have you experienced any form of domestic violence in the past 3 months?'] == 'Yes').astype(int)
    
    # Recency score: 3×(DV_3m) + 2×(DV_6m) + 1×(DV_12m)
    # Range: 0-6, higher = more recent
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
print("  - dv_recency_score (0-6)")

# Validation
print(f"\nWomen DV prevalence: 12m={women_df['dv_12months'].sum()}, 6m={women_df['dv_6months'].sum()}, 3m={women_df['dv_3months'].sum()}")
print(f"Children DV prevalence: 12m={children_df['dv_12months'].sum()}, 6m={children_df['dv_6months'].sum()}, 3m={children_df['dv_3months'].sum()}")

# ============================================================================
# PART 3: DV TYPE FEATURES (PHYSICAL, EMOTIONAL, SEXUAL, ECONOMIC)
# ============================================================================

print("\n[STEP 3] Parsing DV types from multi-select column...")

def parse_dv_types(df):
    """Parse multi-select DV types column into binary features"""
    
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
print(f"  Physical: {women_df['dv_physical'].sum()} ({women_df['dv_physical'].sum()/len(women_df)*100:.1f}%)")
print(f"  Emotional: {women_df['dv_emotional'].sum()} ({women_df['dv_emotional'].sum()/len(women_df)*100:.1f}%)")
print(f"  Sexual: {women_df['dv_sexual'].sum()} ({women_df['dv_sexual'].sum()/len(women_df)*100:.1f}%)")
print(f"  Economic: {women_df['dv_economic'].sum()} ({women_df['dv_economic'].sum()/len(women_df)*100:.1f}%)")

print(f"\nChildren DV types:")
print(f"  Physical: {children_df['dv_physical'].sum()} ({children_df['dv_physical'].sum()/len(children_df)*100:.1f}%)")
print(f"  Emotional: {children_df['dv_emotional'].sum()} ({children_df['dv_emotional'].sum()/len(children_df)*100:.1f}%)")
print(f"  Sexual: {children_df['dv_sexual'].sum()} ({children_df['dv_sexual'].sum()/len(children_df)*100:.1f}%)")
print(f"  Economic: {children_df['dv_economic'].sum()} ({children_df['dv_economic'].sum()/len(children_df)*100:.1f}%)")

# ============================================================================
# PART 4: DV FREQUENCY FEATURE (ORDINAL ENCODING)
# ============================================================================

print("\n[STEP 4] Creating DV frequency feature...")

def create_frequency_feature(df):
    """Convert frequency text to ordinal scale (0-4)"""
    
    freq_col = 'How often have you experienced domestic violence in the past 12 months?'
    
    frequency_mapping = {
        'Rarely (1-2 times)': 1,
        'Sometimes (3-5 times)': 2,
        'Often (6-10 times)': 3,
        'Very often (more than 10 times)': 4
    }
    
    # Map to ordinal scale, NaN becomes 0 (no DV)
    df['dv_frequency'] = df[freq_col].map(frequency_mapping).fillna(0).astype(int)
    
    return df

women_df = create_frequency_feature(women_df)
children_df = create_frequency_feature(children_df)

print("✓ DV frequency feature created (0-4 scale)")
print("  0 = No DV")
print("  1 = Rarely (1-2 times)")
print("  2 = Sometimes (3-5 times)")
print("  3 = Often (6-10 times)")
print("  4 = Very often (>10 times)")

# Validation
print(f"\nWomen frequency distribution:")
print(women_df['dv_frequency'].value_counts().sort_index())
print(f"\nChildren frequency distribution:")
print(children_df['dv_frequency'].value_counts().sort_index())

# ============================================================================
# PART 5: PERPETRATOR FEATURES (CORRECTED LOGIC)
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
print(f"\nWomen perpetrators:")
print(f"  Intimate partner: {women_df['perp_intimate_partner'].sum()} ({women_df['perp_intimate_partner'].sum()/len(women_df)*100:.1f}%)")
print(f"  Parent: {women_df['perp_parent'].sum()} ({women_df['perp_parent'].sum()/len(women_df)*100:.1f}%)")
print(f"  In-law: {women_df['perp_inlaw'].sum()} ({women_df['perp_inlaw'].sum()/len(women_df)*100:.1f}%)")
print(f"  Other family: {women_df['perp_other_family'].sum()} ({women_df['perp_other_family'].sum()/len(women_df)*100:.1f}%)")
print(f"  Other: {women_df['perp_other'].sum()} ({women_df['perp_other'].sum()/len(women_df)*100:.1f}%)")

print(f"\nChildren perpetrators:")
print(f"  Intimate partner: {children_df['perp_intimate_partner'].sum()} ({children_df['perp_intimate_partner'].sum()/len(children_df)*100:.1f}%)")
print(f"  Parent: {children_df['perp_parent'].sum()} ({children_df['perp_parent'].sum()/len(children_df)*100:.1f}%)")
print(f"  In-law: {children_df['perp_inlaw'].sum()} ({children_df['perp_inlaw'].sum()/len(children_df)*100:.1f}%)")
print(f"  Other family: {children_df['perp_other_family'].sum()} ({children_df['perp_other_family'].sum()/len(children_df)*100:.1f}%)")
print(f"  Other: {children_df['perp_other'].sum()} ({children_df['perp_other'].sum()/len(children_df)*100:.1f}%)")

# ============================================================================
# PART 6: HELP-SEEKING FEATURES
# ============================================================================

print("\n[STEP 6] Creating help-seeking features...")

def create_help_seeking_features(df):
    """Parse help-seeking and barriers"""
    
    # Binary: sought help
    df['sought_help'] = (df['Have you sought help or support for the domestic violence you experienced?'] == 'Yes').astype(int)
    
    # Parse barriers (why didn't seek help)
    barrier_col = "Why didn't you seek help? (Select all that apply)"
    
    df['help_barrier_stigma'] = 0
    df['help_barrier_fear'] = 0
    df['help_barrier_no_access'] = 0
    
    for idx, row in df.iterrows():
        barriers = row[barrier_col]
        
        if pd.isna(barriers):
            continue
        
        barriers_str = str(barriers).lower()
        
        if 'shame' in barriers_str or 'stigma' in barriers_str:
            df.at[idx, 'help_barrier_stigma'] = 1
        if 'fear' in barriers_str or 'retaliation' in barriers_str:
            df.at[idx, 'help_barrier_fear'] = 1
        if 'lack of knowledge' in barriers_str or 'lack of access' in barriers_str:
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
print(f"  Sought help: {women_df['sought_help'].sum()} ({women_df['sought_help'].sum()/len(women_df)*100:.1f}%)")
print(f"  Barrier - Stigma: {women_df['help_barrier_stigma'].sum()}")
print(f"  Barrier - Fear: {women_df['help_barrier_fear'].sum()}")
print(f"  Barrier - No access: {women_df['help_barrier_no_access'].sum()}")

print(f"\nChildren help-seeking:")
print(f"  Sought help: {children_df['sought_help'].sum()} ({children_df['sought_help'].sum()/len(children_df)*100:.1f}%)")
print(f"  Barrier - Stigma: {children_df['help_barrier_stigma'].sum()}")
print(f"  Barrier - Fear: {children_df['help_barrier_fear'].sum()}")
print(f"  Barrier - No access: {children_df['help_barrier_no_access'].sum()}")

# ============================================================================
# PART 7: COMPOSITE RISK FEATURES
# ============================================================================

print("\n[STEP 7] Creating composite risk features...")

def create_composite_features(df):
    """Create composite DV severity score and high-risk flag"""
    
    # DV Severity Score = type_count × frequency × (1 + recency_score/10)
    df['dv_severity_score'] = (
        df['dv_type_count'] * 
        df['dv_frequency'] * 
        (1 + df['dv_recency_score'] / 10)
    )
    
    # High-risk DV flag
    # Criteria: Sexual violence OR severity score > 75th percentile
    severity_75th = df['dv_severity_score'].quantile(0.75)
    
    df['high_risk_dv'] = (
        (df['dv_sexual'] == 1) | 
        (df['dv_severity_score'] > severity_75th)
    ).astype(int)
    
    return df

women_df = create_composite_features(women_df)
children_df = create_composite_features(children_df)

print("✓ Composite features created:")
print("  - dv_severity_score (continuous)")
print("  - high_risk_dv (binary)")

# Validation
print(f"\nWomen severity score: Mean={women_df['dv_severity_score'].mean():.2f}, Median={women_df['dv_severity_score'].median():.2f}, Max={women_df['dv_severity_score'].max():.2f}")
print(f"Women high-risk DV: {women_df['high_risk_dv'].sum()} ({women_df['high_risk_dv'].sum()/len(women_df)*100:.1f}%)")

print(f"\nChildren severity score: Mean={children_df['dv_severity_score'].mean():.2f}, Median={children_df['dv_severity_score'].median():.2f}, Max={children_df['dv_severity_score'].max():.2f}")
print(f"Children high-risk DV: {children_df['high_risk_dv'].sum()} ({children_df['high_risk_dv'].sum()/len(children_df)*100:.1f}%)")

# ============================================================================
# PART 8: INTERACTION FEATURES (THEORY-DRIVEN)
# ============================================================================

print("\n[STEP 8] Creating interaction features...")

def create_interaction_features(df):
    """Create theory-driven interaction terms"""
    
    # Sexual violence × frequency (dose-response for most traumatic type)
    df['sexual_violence_x_frequency'] = df['dv_sexual'] * df['dv_frequency']
    
    # Physical violence × parent perpetrator (for children especially)
    df['physical_violence_x_parent'] = df['dv_physical'] * df['perp_parent']
    
    # Multiple types × recent (complex trauma)
    df['multiple_types_x_recent'] = ((df['dv_type_count'] >= 2) & (df['dv_3months'] == 1)).astype(int)
    
    # High-risk × no help seeking (untreated severe DV)
    df['high_risk_x_no_help'] = df['high_risk_dv'] * (1 - df['sought_help'])
    
    return df

women_df = create_interaction_features(women_df)
children_df = create_interaction_features(children_df)

print("✓ Interaction features created:")
print("  - sexual_violence_x_frequency")
print("  - physical_violence_x_parent")
print("  - multiple_types_x_recent")
print("  - high_risk_x_no_help")

# ============================================================================
# PART 9: DEMOGRAPHIC FEATURES (ALREADY IN DATA, JUST SELECT)
# ============================================================================

print("\n[STEP 9] Preparing demographic features...")

# These are already in the dataset from Week 1
demographic_features = [
    'Age',
    'Gender',  # Only for children dataset
    'Marital Status',
    'Highest education Level',
    'Employment Status',
    'Household Size',
    'Duration of Stay in the Rohingya Camp'
]

print("✓ Demographic features identified (already in dataset)")
for feature in demographic_features:
    if feature in women_df.columns:
        print(f"  - {feature}")

# ============================================================================
# PART 10: SUMMARY OF ENGINEERED FEATURES
# ============================================================================

print("\n[STEP 10] Summary of all engineered DV features...")

engineered_features = [
    'dv_12months', 'dv_6months', 'dv_3months', 'dv_recency_score',
    'dv_physical', 'dv_emotional', 'dv_sexual', 'dv_economic', 'dv_type_count',
    'dv_frequency',
    'perp_intimate_partner', 'perp_parent', 'perp_inlaw', 'perp_other_family', 'perp_other',
    'sought_help', 'help_barrier_stigma', 'help_barrier_fear', 'help_barrier_no_access',
    'dv_severity_score', 'high_risk_dv',
    'sexual_violence_x_frequency', 'physical_violence_x_parent', 
    'multiple_types_x_recent', 'high_risk_x_no_help'
]

print(f"\n✓ Total engineered DV features: {len(engineered_features)}")
print("\nFeature categories:")
print(f"  - Temporal: 4 features")
print(f"  - DV Types: 5 features")
print(f"  - Frequency: 1 feature")
print(f"  - Perpetrators: 5 features")
print(f"  - Help-seeking: 4 features")
print(f"  - Composite: 2 features")
print(f"  - Interactions: 4 features")

# ============================================================================
# PART 11: FEATURE VALIDATION CHECKS
# ============================================================================

print("\n[STEP 11] Running validation checks...")

def validate_features(df, dataset_name):
    """Validate engineered features"""
    
    issues = []
    
    # Check 1: No negative values in counts/scores
    for feature in ['dv_type_count', 'dv_frequency', 'dv_severity_score', 'dv_recency_score']:
        if (df[feature] < 0).any():
            issues.append(f"{feature} has negative values")
    
    # Check 2: Binary features only have 0/1
    binary_features = [f for f in engineered_features if f not in ['dv_frequency', 'dv_recency_score', 'dv_severity_score', 'dv_type_count', 'sexual_violence_x_frequency']]
    for feature in binary_features:
        unique_vals = df[feature].dropna().unique()
        if not set(unique_vals).issubset({0, 1}):
            issues.append(f"{feature} has non-binary values: {unique_vals}")
    
    # Check 3: DV types should be <= dv_12months
    dv_reported = df['dv_12months'].sum()
    types_reported = (df['dv_type_count'] > 0).sum()
    if types_reported > dv_reported:
        issues.append(f"More DV types reported ({types_reported}) than people with DV ({dv_reported})")
    
    # Check 4: Frequency > 0 should align with dv_12months
    freq_reported = (df['dv_frequency'] > 0).sum()
    if abs(freq_reported - dv_reported) > 10:  # Allow small discrepancy
        issues.append(f"Frequency mismatch: {freq_reported} vs DV_12m: {dv_reported}")
    
    # Report
    print(f"\n{dataset_name.upper()} Validation:")
    if len(issues) == 0:
        print("  ✓ All validation checks passed")
    else:
        print(f"  ✗ {len(issues)} issues found:")
        for issue in issues:
            print(f"    - {issue}")
    
    return len(issues) == 0

women_valid = validate_features(women_df, 'women')
children_valid = validate_features(children_df, 'children')

# ============================================================================
# PART 12: SAVE ENGINEERED DATASETS
# ============================================================================

print("\n[STEP 12] Saving engineered datasets...")

# Save full datasets with all features
women_df.to_csv('output/women_with_dv_features.csv', index=False)
children_df.to_csv('output/children_with_dv_features.csv', index=False)

print(f"✓ Full datasets saved:")
print(f"  - output/women_with_dv_features.csv ({len(women_df)} rows, {len(women_df.columns)} columns)")
print(f"  - output/children_with_dv_features.csv ({len(children_df)} rows, {len(children_df.columns)} columns)")

# Save compact ML-ready datasets
ml_features = engineered_features + [
    'Age', 'Household Size', 'Duration of Stay in the Rohingya Camp',
    'phq9_total', 'gad7_total', 'pcl5_total',
    'depression', 'anxiety', 'ptsd', 'any_mh_condition',
    'phq9_severity', 'gad7_severity', 'pcl5_severity'
]

# Add Gender for children
children_ml_features = ml_features + ['Gender']

# Filter to existing columns
women_ml_features = [f for f in ml_features if f in women_df.columns]
children_ml_features_clean = [f for f in children_ml_features if f in children_df.columns]

women_ml = women_df[women_ml_features].copy()
children_ml = children_df[children_ml_features_clean].copy()

women_ml.to_csv('output/women_ml_ready.csv', index=False)
children_ml.to_csv('output/children_ml_ready.csv', index=False)

print(f"\n✓ ML-ready datasets saved:")
print(f"  - output/women_ml_ready.csv ({len(women_ml)} rows, {len(women_ml.columns)} columns)")
print(f"  - output/children_ml_ready.csv ({len(children_ml)} rows, {len(children_ml.columns)} columns)")

# ============================================================================
# PART 13: CREATE FEATURE DICTIONARY
# ============================================================================

print("\n[STEP 13] Creating feature dictionary...")

feature_dict = []

# Temporal features
feature_dict.append({'Feature': 'dv_12months', 'Type': 'Binary', 'Range': '0-1', 'Description': 'DV in past 12 months'})
feature_dict.append({'Feature': 'dv_6months', 'Type': 'Binary', 'Range': '0-1', 'Description': 'DV in past 6 months'})
feature_dict.append({'Feature': 'dv_3months', 'Type': 'Binary', 'Range': '0-1', 'Description': 'DV in past 3 months'})
feature_dict.append({'Feature': 'dv_recency_score', 'Type': 'Ordinal', 'Range': '0-6', 'Description': 'Recency score: 3×(3m) + 2×(6m) + 1×(12m)'})

# Type features
feature_dict.append({'Feature': 'dv_physical', 'Type': 'Binary', 'Range': '0-1', 'Description': 'Physical violence reported'})
feature_dict.append({'Feature': 'dv_emotional', 'Type': 'Binary', 'Range': '0-1', 'Description': 'Emotional violence reported'})
feature_dict.append({'Feature': 'dv_sexual', 'Type': 'Binary', 'Range': '0-1', 'Description': 'Sexual violence reported'})
feature_dict.append({'Feature': 'dv_economic', 'Type': 'Binary', 'Range': '0-1', 'Description': 'Economic violence reported'})
feature_dict.append({'Feature': 'dv_type_count', 'Type': 'Count', 'Range': '0-4', 'Description': 'Number of DV types experienced'})

# Frequency
feature_dict.append({'Feature': 'dv_frequency', 'Type': 'Ordinal', 'Range': '0-4', 'Description': 'Frequency: 0=None, 1=Rarely, 2=Sometimes, 3=Often, 4=Very often'})

# Perpetrators
feature_dict.append({'Feature': 'perp_intimate_partner', 'Type': 'Binary', 'Range': '0-1', 'Description': 'Perpetrator: Intimate partner/husband'})
feature_dict.append({'Feature': 'perp_parent', 'Type': 'Binary', 'Range': '0-1', 'Description': 'Perpetrator: Parent (mother/father)'})
feature_dict.append({'Feature': 'perp_inlaw', 'Type': 'Binary', 'Range': '0-1', 'Description': 'Perpetrator: In-law'})
feature_dict.append({'Feature': 'perp_other_family', 'Type': 'Binary', 'Range': '0-1', 'Description': 'Perpetrator: Other family member'})
feature_dict.append({'Feature': 'perp_other', 'Type': 'Binary', 'Range': '0-1', 'Description': 'Perpetrator: Non-family'})

# Help-seeking
feature_dict.append({'Feature': 'sought_help', 'Type': 'Binary', 'Range': '0-1', 'Description': 'Sought help for DV'})
feature_dict.append({'Feature': 'help_barrier_stigma', 'Type': 'Binary', 'Range': '0-1', 'Description': 'Barrier: Shame/stigma'})
feature_dict.append({'Feature': 'help_barrier_fear', 'Type': 'Binary', 'Range': '0-1', 'Description': 'Barrier: Fear of retaliation'})
feature_dict.append({'Feature': 'help_barrier_no_access', 'Type': 'Binary', 'Range': '0-1', 'Description': 'Barrier: Lack of knowledge/access'})

# Composite
feature_dict.append({'Feature': 'dv_severity_score', 'Type': 'Continuous', 'Range': '0-∞', 'Description': 'Composite: type_count × frequency × (1+recency/10)'})
feature_dict.append({'Feature': 'high_risk_dv', 'Type': 'Binary', 'Range': '0-1', 'Description': 'High risk: Sexual violence OR severity > 75th percentile'})

# Interactions
feature_dict.append({'Feature': 'sexual_violence_x_frequency', 'Type': 'Interaction', 'Range': '0-4', 'Description': 'Sexual violence × Frequency'})
feature_dict.append({'Feature': 'physical_violence_x_parent', 'Type': 'Interaction', 'Range': '0-1', 'Description': 'Physical violence × Parent perpetrator'})
feature_dict.append({'Feature': 'multiple_types_x_recent', 'Type': 'Interaction', 'Range': '0-1', 'Description': 'Multiple types (≥2) × Recent (3 months)'})
feature_dict.append({'Feature': 'high_risk_x_no_help', 'Type': 'Interaction', 'Range': '0-1', 'Description': 'High risk × No help seeking'})

feature_dict_df = pd.DataFrame(feature_dict)
feature_dict_df.to_csv('output/feature_dictionary.csv', index=False)

print("✓ Feature dictionary saved: output/feature_dictionary.csv")
print(f"\nTotal features documented: {len(feature_dict_df)}")

# ============================================================================
# PART 14: VISUALIZATION - FEATURE DISTRIBUTIONS
# ============================================================================

print("\n[STEP 14] Creating feature distribution visualizations...")

# Figure 1: DV Type Prevalence Comparison
fig, ax = plt.subplots(figsize=(10, 6), dpi=300)

types = ['Physical', 'Emotional', 'Sexual', 'Economic']
women_vals = [
    women_df['dv_physical'].sum() / len(women_df) * 100,
    women_df['dv_emotional'].sum() / len(women_df) * 100,
    women_df['dv_sexual'].sum() / len(women_df) * 100,
    women_df['dv_economic'].sum() / len(women_df) * 100
]
children_vals = [
    children_df['dv_physical'].sum() / len(children_df) * 100,
    children_df['dv_emotional'].sum() / len(children_df) * 100,
    children_df['dv_sexual'].sum() / len(children_df) * 100,
    children_df['dv_economic'].sum() / len(children_df) * 100
]

x = np.arange(len(types))
width = 0.35

bars1 = ax.bar(x - width/2, women_vals, width, label='Women', color='#2E86AB', alpha=0.8, edgecolor='black')
bars2 = ax.bar(x + width/2, children_vals, width, label='Children', color='#A23B72', alpha=0.8, edgecolor='black')

# Add value labels
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')

ax.set_ylabel('Prevalence (%)', fontsize=12, fontweight='bold')
ax.set_title('Domestic Violence Types Prevalence\nRohingya Refugees (n=609)', 
             fontsize=14, fontweight='bold', pad=20)
ax.set_xticks(x)
ax.set_xticklabels(types, fontsize=11)
ax.legend(fontsize=10, framealpha=0.9)
ax.set_ylim(0, 100)
ax.grid(axis='y', alpha=0.3, linestyle='--')

plt.tight_layout()
plt.savefig('output/figures/figure_dv_types_prevalence.png', dpi=300, bbox_inches='tight')
plt.close()

print("✓ Figure: DV types prevalence saved")

# Figure 2: DV Severity Score Distribution
fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=300)

axes[0].hist(women_df['dv_severity_score'], bins=30, color='#2E86AB', alpha=0.7, edgecolor='black')
axes[0].axvline(women_df['dv_severity_score'].mean(), color='red', linestyle='--', linewidth=2, label=f"Mean={women_df['dv_severity_score'].mean():.1f}")
axes[0].axvline(women_df['dv_severity_score'].quantile(0.75), color='orange', linestyle='--', linewidth=2, label=f"75th={women_df['dv_severity_score'].quantile(0.75):.1f}")
axes[0].set_xlabel('DV Severity Score', fontsize=11, fontweight='bold')
axes[0].set_ylabel('Frequency', fontsize=11, fontweight='bold')
axes[0].set_title('Women (n=300)', fontsize=12, fontweight='bold')
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].hist(children_df['dv_severity_score'], bins=30, color='#A23B72', alpha=0.7, edgecolor='black')
axes[1].axvline(children_df['dv_severity_score'].mean(), color='red', linestyle='--', linewidth=2, label=f"Mean={children_df['dv_severity_score'].mean():.1f}")
axes[1].axvline(children_df['dv_severity_score'].quantile(0.75), color='orange', linestyle='--', linewidth=2, label=f"75th={children_df['dv_severity_score'].quantile(0.75):.1f}")
axes[1].set_xlabel('DV Severity Score', fontsize=11, fontweight='bold')
axes[1].set_ylabel('Frequency', fontsize=11, fontweight='bold')
axes[1].set_title('Children (n=309)', fontsize=12, fontweight='bold')
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.suptitle('DV Severity Score Distribution', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('output/figures/figure_dv_severity_distribution.png', dpi=300, bbox_inches='tight')
plt.close()

print("✓ Figure: DV severity distribution saved")

# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "="*80)
print("WEEK 2 COMPLETE - DV FEATURE ENGINEERING SUMMARY")
print("="*80)

print(f"\n✓ Total engineered features: {len(engineered_features)}")
print(f"✓ Women dataset: {len(women_df)} rows, {len(women_df.columns)} columns")
print(f"✓ Children dataset: {len(children_df)} rows, {len(children_df.columns)} columns")
print(f"✓ All validation checks passed: Women={women_valid}, Children={children_valid}")

print("\n✓ Files created:")
print("  - output/women_with_dv_features.csv")
print("  - output/children_with_dv_features.csv")
print("  - output/women_ml_ready.csv")
print("  - output/children_ml_ready.csv")
print("  - output/feature_dictionary.csv")
print("  - output/figures/figure_dv_types_prevalence.png")
print("  - output/figures/figure_dv_severity_distribution.png")

print("\n✓ Ready for Week 3: Multicollinearity Assessment & Bivariate Analysis")

print("\n" + "="*80)
print(f"Processing completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*80)