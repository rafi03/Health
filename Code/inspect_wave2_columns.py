"""
================================================================================
WAVE 2 DATA COLUMN INSPECTOR
================================================================================
Purpose: Show all columns in Wave 2 data to help identify household ID columns
Use this to see what columns are available before running interview selection
================================================================================
"""

import pandas as pd
import sys

print("=" * 80)
print("WAVE 2 DATA COLUMN INSPECTOR")
print("=" * 80)
print()

# Load data
try:
    women_w2 = pd.read_csv('output/wave2/women_wave2_cleaned_scored.csv')
    children_w2 = pd.read_csv('output/wave2/children_wave2_cleaned_scored.csv')
except FileNotFoundError:
    print("❌ ERROR: Wave 2 data not found!")
    print("  Expected: output/wave2/women_wave2_cleaned_scored.csv")
    print("  Expected: output/wave2/children_wave2_cleaned_scored.csv")
    sys.exit(1)

print(f"✓ Loaded: {len(women_w2)} women, {len(children_w2)} children\n")

# Show all columns
print("=" * 80)
print("WOMEN DATA - ALL COLUMNS")
print("=" * 80)
print(f"Total columns: {len(women_w2.columns)}\n")

for i, col in enumerate(women_w2.columns, 1):
    dtype = women_w2[col].dtype
    n_unique = women_w2[col].nunique()
    n_missing = women_w2[col].isna().sum()
    sample_vals = women_w2[col].dropna().head(3).tolist()
    
    print(f"{i:3d}. {col:40s} | Type: {str(dtype):8s} | Unique: {n_unique:4d} | Missing: {n_missing:3d}")
    
    # Highlight potential ID columns
    if n_unique == len(women_w2) and n_missing == 0:
        print(f"     → POTENTIAL ID COLUMN ✓ (all unique, no missing)")
    
    if len(sample_vals) > 0:
        print(f"     Sample: {sample_vals}")
    
    print()

print("\n" + "=" * 80)
print("CHILDREN DATA - ALL COLUMNS")
print("=" * 80)
print(f"Total columns: {len(children_w2.columns)}\n")

for i, col in enumerate(children_w2.columns, 1):
    dtype = children_w2[col].dtype
    n_unique = children_w2[col].nunique()
    n_missing = children_w2[col].isna().sum()
    sample_vals = children_w2[col].dropna().head(3).tolist()
    
    print(f"{i:3d}. {col:40s} | Type: {str(dtype):8s} | Unique: {n_unique:4d} | Missing: {n_missing:3d}")
    
    if n_unique == len(children_w2) and n_missing == 0:
        print(f"     → POTENTIAL ID COLUMN ✓ (all unique, no missing)")
    
    if len(sample_vals) > 0:
        print(f"     Sample: {sample_vals}")
    
    print()

# Summary
print("\n" + "=" * 80)
print("SUMMARY - RECOMMENDED ID COLUMNS")
print("=" * 80)

women_potential_ids = [col for col in women_w2.columns 
                       if women_w2[col].nunique() == len(women_w2) and women_w2[col].notna().all()]
children_potential_ids = [col for col in children_w2.columns 
                          if children_w2[col].nunique() == len(children_w2) and children_w2[col].notna().all()]

print(f"\nWomen - Columns with all unique values (good for IDs):")
if women_potential_ids:
    for col in women_potential_ids:
        print(f"  ✓ {col}")
        print(f"    Sample values: {women_w2[col].head(3).tolist()}")
else:
    print("  ⚠️  No columns with all unique values found")

print(f"\nChildren - Columns with all unique values (good for IDs):")
if children_potential_ids:
    for col in children_potential_ids:
        print(f"  ✓ {col}")
        print(f"    Sample values: {children_w2[col].head(3).tolist()}")
else:
    print("  ⚠️  No columns with all unique values found")

print("\n" + "=" * 80)
print("NEXT STEPS")
print("=" * 80)
print("\n1. Identify which column contains your household/respondent IDs")
print("\n2. Run interview selection:")
print("   Option A (Automatic): python create_interview_selection_AUTO.py")
print("   Option B (Interactive): python create_interview_selection_with_actual_ids.py")
print("\n3. If using Option B, enter the column name when prompted")
print("\n" + "=" * 80)
