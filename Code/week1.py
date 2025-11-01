"""
================================================================================
ROHINGYA REFUGEE MENTAL HEALTH PREDICTION - WEEK 1
Data Cleaning, Clinical Scoring, Severity Categories, and Descriptive Analysis
================================================================================

Author: Research Team
Date: 2025
Purpose: Transform raw data into clean, scored datasets with severity categories

Week 1 Deliverables:
- Cleaned and scored datasets (binary + severity outcomes)
- Table 1: Sample characteristics with severity distributions  
- Figure 1: Binary prevalence comparison
- Figure 2: Severity distribution heatmap
- Data quality report with all edits logged

================================================================================
"""

# ============================================================================
# IMPORTS & SETUP
# ============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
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
Path("output").mkdir(exist_ok=True)
Path("output/figures").mkdir(exist_ok=True)
Path("output/tables").mkdir(exist_ok=True)
Path("output/logs").mkdir(exist_ok=True)

print("="*80)
print("ROHINGYA REFUGEE MENTAL HEALTH PREDICTION - WEEK 1")
print("="*80)
print(f"Processing started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")


# ============================================================================
# CLASS: DATA CLEANER
# ============================================================================

class DataCleaner:
    """Comprehensive data cleaning with audit trail"""
    
    def __init__(self):
        self.edits_log = []
        
    def remove_bengali_text(self, text):
        """Remove Bengali Unicode characters [\u0980-\u09FF]"""
        if pd.isna(text) or not isinstance(text, str):
            return text
        cleaned = re.sub(r'[\u0980-\u09FF]+', '', text)
        cleaned = re.sub(r'\s+', ' ', cleaned).strip()
        return cleaned
    
    def fix_typos(self, text):
        """Fix common typos in Likert scale responses"""
        if pd.isna(text) or not isinstance(text, str):
            return text
        replacements = {
            "Nearly every days": "Nearly every day",
            "couldhave": "could have",
            "figety": "fidgety",
            "5people": "other people"
        }
        for old, new in replacements.items():
            text = text.replace(old, new)
        return text
    
    def standardize_column_names(self, df):
        """Clean column names: remove Bengali, fix typos, strip whitespace"""
        new_columns = []
        for col in df.columns:
            cleaned = self.remove_bengali_text(col)
            cleaned = self.fix_typos(cleaned)
            cleaned = cleaned.strip()
            new_columns.append(cleaned)
        df.columns = new_columns
        return df
    
    def log_edit(self, dataset, row_id, column, old_value, new_value, reason):
        """Log data edit for transparency"""
        self.edits_log.append({
            'timestamp': datetime.now(),
            'dataset': dataset,
            'row_id': row_id,
            'column': column,
            'old_value': old_value,
            'new_value': new_value,
            'reason': reason
        })
    
    def save_edits_log(self, filename='output/logs/edits_log.csv'):
        """Save audit trail"""
        if self.edits_log:
            log_df = pd.DataFrame(self.edits_log)
            log_df.to_csv(filename, index=False)
            print(f"✓ Edits log saved: {len(self.edits_log)} changes documented")
        else:
            print("✓ No edits made")


# ============================================================================
# PART 1: LOAD DATA
# ============================================================================

print("\n[STEP 1] Loading datasets...")

# UPDATE THESE PATHS TO YOUR KAGGLE INPUT
women_df = pd.read_excel(
    'Dataset/For_women_Rohingya_DV_-v1.xlsx',
    engine='openpyxl'
)
print(f"✓ Women dataset loaded: {women_df.shape[0]} rows, {women_df.shape[1]} columns")

children_df = pd.read_excel(
    'Dataset/For_children_Rohingya_Dv_-_all_versions_-_labels_-_2025-08-01-13-57-11.xlsx',
    engine='openpyxl'
)
print(f"✓ Children dataset loaded: {children_df.shape[0]} rows, {children_df.shape[1]} columns")
print(f"✓ Total participants: {len(women_df) + len(children_df)}")

# Initialize cleaner
cleaner = DataCleaner()


# ============================================================================
# PART 2: DATA QUALITY AUDIT
# ============================================================================

print("\n[STEP 2] Data Quality Audit...")

# Clean column names
print("\n  → Cleaning column names...")
women_df = cleaner.standardize_column_names(women_df)
children_df = cleaner.standardize_column_names(children_df)
print("    ✓ Column names standardized")

# Clean text data
print("\n  → Cleaning text data (Bengali removal, typo fixes)...")
for df_name, df in [('women', women_df), ('children', children_df)]:
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col] = df[col].apply(cleaner.remove_bengali_text)
            df[col] = df[col].apply(cleaner.fix_typos)
print("    ✓ Text data cleaned")

# Age validation
print("\n  → Validating ages...")
print(f"    Women: {women_df['Age'].min():.0f}-{women_df['Age'].max():.0f} years (expected: 18-60)")
print(f"    Children: {children_df['Age'].min():.0f}-{children_df['Age'].max():.0f} years (expected: 10-17)")

# Fix obvious age outliers (395 -> 39)
age_outlier_mask = women_df['Age'] == 395
if age_outlier_mask.any():
    idx = women_df[age_outlier_mask].index[0]
    cleaner.log_edit('women', idx, 'Age', 395, 39, 'Typo: extra digit')
    women_df.loc[age_outlier_mask, 'Age'] = 39
    print(f"    ✓ Fixed Age outlier: 395 → 39 (row {idx})")

# Check household size outliers (37 is possible in extended families)
if (women_df['Household Size'] == 37).any():
    print("    ✓ Household Size = 37 found (possible extended family, kept)")

print("\n  ✓ Data quality audit complete")


# ============================================================================
# PART 3: CLINICAL SCORING - SETUP
# ============================================================================

print("\n[STEP 3] Setting up clinical scoring...")

# Likert scale mappings
LIKERT_0_3_MAPPING = {
    'Not at all': 0,
    'Several days': 1,
    'More than half the days': 2,
    'Nearly every day': 3,
    # Capitalization variants
    'not at all': 0,
    'Not at All': 0,
    'several days': 1,
    'Several Days': 1,
}

LIKERT_0_4_MAPPING = {
    'Not at all': 0,
    'A little bit': 1,
    'Moderately': 2,
    'Quite a bit': 3,
    'Extremely': 4,
    # Capitalization variants
    'not at all': 0,
    'Not at All': 0,
    'a little bit': 1,
    'A Little Bit': 1,
    'moderately': 2,
    'quite a bit': 3,
    'Quite a Bit': 3,
    'extremely': 4,
}

# Mental health scale items
PHQ9_ITEMS = [
    'Little interest or pleasure in doing things',
    'Feeling down, depressed, or hopeless',
    'Trouble falling or staying asleep, or sleeping too much',
    'Feeling tired or having little energy',
    'Poor appetite or overeating',
    'Feeling bad about yourself or that you are a failure or have let yourself or your family down',
    'Trouble concentrating on things, such as reading the newspaper or watching television',
    'Moving or speaking so slowly that other people could have noticed. Or the opposite being so fidgety or restless that you have been moving around a lot more than usual',
    'Thoughts that you would be better off dead, or of hurting yourself'
]

GAD7_ITEMS = [
    'Feeling nervous, anxious, or on edge',
    'Not being able to stop or control worrying',
    'Worrying too much about different things',
    'Trouble relaxing',
    'Being so restless that it is hard to sit still',
    'Becoming easily annoyed or irritable',
    'Feeling afraid, as if something awful might happen'
]

PCL5_ITEMS = [
    'Repeated, disturbing, and unwanted memories of the stressful experience? ?',
    'Repeated, disturbing dreams of the stressful experience?',
    'Suddenly feeling or acting as if the stressful experience were actually happening again (as if you were actually back there reliving it)?',
    'Feeling very upset when something reminded you of the stressful experience?',
    'Having strong physical reactions when something reminded you of the stressful experience (for example, heart pounding, trouble breathing, sweating)?',
    'Avoiding memories, thoughts, or feelings related to the stressful experience?',
    'Avoiding external reminders of the stressful experience (for example, people, places, conversations, activities, objects, or situations)?',
    'Trouble remembering important parts of the stressful experience?',
    'Having strong negative beliefs about yourself, other people, or the world (for example, having thoughts such as: I am bad, there is something seriously wrong with me, no one can be trusted, the world is completely dangerous)?',
    'Blaming yourself or someone else for the stressful experience or what happened after it?',
    'Having strong negative feelings such as fear, horror, anger, guilt, or shame?',
    'Loss of interest in activities that you used to enjoy?',
    'Feeling distant or cut off from other people?',
    'Trouble experiencing positive feelings (for example, being unable to feel happiness or have loving feelings for people close to you)?',
    'Irritable behavior, angry outbursts, or acting aggressively?',
    'Taking too many risks or doing things that could cause you harm?',
    'Being superalert or watchful or on guard?',
    'Feeling jumpy or easily startled?',
    'Having difficulty concentrating?',
    'Trouble falling or staying asleep?'
]

print(f"✓ PHQ-9: {len(PHQ9_ITEMS)} items (0-27 scale)")
print(f"✓ GAD-7: {len(GAD7_ITEMS)} items (0-21 scale)")
print(f"✓ PCL-5: {len(PCL5_ITEMS)} items (0-80 scale)")


# ============================================================================
# PART 4: CONVERT LIKERT TO NUMERIC
# ============================================================================

print("\n[STEP 4] Converting Likert scale text to numeric scores...")

def convert_likert_to_numeric(df, items, mapping, scale_name, dataset_name):
    """Convert Likert text responses to numeric scores"""
    unmapped_values = set()
    
    for item in items:
        if item not in df.columns:
            print(f"  WARNING: '{item}' not found in {dataset_name}")
            continue
        
        numeric_col = f"{item}_numeric"
        df[numeric_col] = df[item].map(mapping)
        
        # Check for unmapped values
        unmapped = df[df[numeric_col].isna() & df[item].notna()][item].unique()
        if len(unmapped) > 0:
            unmapped_values.update(unmapped)
    
    if unmapped_values:
        print(f"  WARNING: Unmapped values in {dataset_name} {scale_name}:")
        for val in unmapped_values:
            print(f"    - '{val}'")
    
    return df

# Convert all scales
women_df = convert_likert_to_numeric(women_df, PHQ9_ITEMS, LIKERT_0_3_MAPPING, 'PHQ-9', 'women')
children_df = convert_likert_to_numeric(children_df, PHQ9_ITEMS, LIKERT_0_3_MAPPING, 'PHQ-9', 'children')
print("✓ PHQ-9 items converted")

women_df = convert_likert_to_numeric(women_df, GAD7_ITEMS, LIKERT_0_3_MAPPING, 'GAD-7', 'women')
children_df = convert_likert_to_numeric(children_df, GAD7_ITEMS, LIKERT_0_3_MAPPING, 'GAD-7', 'children')
print("✓ GAD-7 items converted")

women_df = convert_likert_to_numeric(women_df, PCL5_ITEMS, LIKERT_0_4_MAPPING, 'PCL-5', 'women')
children_df = convert_likert_to_numeric(children_df, PCL5_ITEMS, LIKERT_0_4_MAPPING, 'PCL-5', 'children')
print("✓ PCL-5 items converted")


# ============================================================================
# PART 5: CALCULATE TOTAL SCORES
# ============================================================================

print("\n[STEP 5] Calculating total mental health scores...")

def calculate_scale_total(df, items, scale_name, valid_range):
    """Calculate total score for a mental health scale"""
    numeric_items = [f"{item}_numeric" for item in items]
    existing_items = [col for col in numeric_items if col in df.columns]
    
    if len(existing_items) < len(numeric_items):
        missing = len(numeric_items) - len(existing_items)
        print(f"  WARNING: {missing} items missing for {scale_name}")
    
    # Sum scores
    total = df[existing_items].sum(axis=1)
    
    # Validate range
    min_val, max_val = valid_range
    invalid_mask = (total < min_val) | (total > max_val)
    if invalid_mask.any():
        n_invalid = invalid_mask.sum()
        print(f"  WARNING: {n_invalid} invalid {scale_name} scores (outside {min_val}-{max_val})")
        total[invalid_mask] = np.nan
    
    return total

# Calculate totals
women_df['phq9_total'] = calculate_scale_total(women_df, PHQ9_ITEMS, 'PHQ-9', (0, 27))
children_df['phq9_total'] = calculate_scale_total(children_df, PHQ9_ITEMS, 'PHQ-9', (0, 27))
print("✓ PHQ-9 totals calculated (0-27)")

women_df['gad7_total'] = calculate_scale_total(women_df, GAD7_ITEMS, 'GAD-7', (0, 21))
children_df['gad7_total'] = calculate_scale_total(children_df, GAD7_ITEMS, 'GAD-7', (0, 21))
print("✓ GAD-7 totals calculated (0-21)")

women_df['pcl5_total'] = calculate_scale_total(women_df, PCL5_ITEMS, 'PCL-5', (0, 80))
children_df['pcl5_total'] = calculate_scale_total(children_df, PCL5_ITEMS, 'PCL-5', (0, 80))
print("✓ PCL-5 totals calculated (0-80)")


# ============================================================================
# PART 6: CREATE BINARY OUTCOMES
# ============================================================================

print("\n[STEP 6] Creating binary mental health outcomes...")

def create_binary_outcomes(df):
    """Apply clinical cutoffs to create binary outcomes"""
    # Binary outcomes using standard cutoffs
    df['depression'] = (df['phq9_total'] >= 10).astype(int)
    df.loc[df['phq9_total'].isna(), 'depression'] = np.nan
    
    df['anxiety'] = (df['gad7_total'] >= 10).astype(int)
    df.loc[df['gad7_total'].isna(), 'anxiety'] = np.nan
    
    df['ptsd'] = (df['pcl5_total'] >= 33).astype(int)
    df.loc[df['pcl5_total'].isna(), 'ptsd'] = np.nan
    
    # Primary outcome: any mental health condition
    df['any_mh_condition'] = ((df['depression'] == 1) | 
                              (df['anxiety'] == 1) | 
                              (df['ptsd'] == 1)).astype(int)
    
    # Handle all missing
    all_missing = (df['depression'].isna() & df['anxiety'].isna() & df['ptsd'].isna())
    df.loc[all_missing, 'any_mh_condition'] = np.nan
    
    return df

women_df = create_binary_outcomes(women_df)
children_df = create_binary_outcomes(children_df)

print("✓ Binary outcomes created:")
print("  - depression (PHQ-9 ≥ 10)")
print("  - anxiety (GAD-7 ≥ 10)")
print("  - ptsd (PCL-5 ≥ 33)")
print("  - any_mh_condition (primary outcome)")


# ============================================================================
# PART 7: CREATE SEVERITY CATEGORIES (CO-PRIMARY OUTCOMES)
# ============================================================================

print("\n[STEP 7] Creating severity categories...")

def create_severity_categories(df):
    """
    Create clinical severity categories for each scale
    
    PHQ-9: 0=Minimal(0-4), 1=Mild(5-9), 2=Moderate(10-14), 
           3=Mod.Severe(15-19), 4=Severe(20-27)
    GAD-7: 0=Minimal(0-4), 1=Mild(5-9), 2=Moderate(10-14), 3=Severe(15-21)
    PCL-5: 0=None/Min(0-10), 1=Mild(11-20), 2=Moderate(21-40), 
           3=Severe(41-60), 4=Very Severe(61-80)
    """
    
    # PHQ-9 Severity (5 categories)
    df['phq9_severity'] = pd.cut(
        df['phq9_total'],
        bins=[-0.1, 4, 9, 14, 19, 27],
        labels=[0, 1, 2, 3, 4],
        include_lowest=True
    ).astype('Int64')
    
    # GAD-7 Severity (4 categories)
    df['gad7_severity'] = pd.cut(
        df['gad7_total'],
        bins=[-0.1, 4, 9, 14, 21],
        labels=[0, 1, 2, 3],
        include_lowest=True
    ).astype('Int64')
    
    # PCL-5 Severity (5 categories)
    df['pcl5_severity'] = pd.cut(
        df['pcl5_total'],
        bins=[-0.1, 10, 20, 40, 60, 80],
        labels=[0, 1, 2, 3, 4],
        include_lowest=True
    ).astype('Int64')
    
    return df

women_df = create_severity_categories(women_df)
children_df = create_severity_categories(children_df)

print("✓ Severity categories created:")
print("  - phq9_severity (0-4: Minimal to Severe)")
print("  - gad7_severity (0-3: Minimal to Severe)")
print("  - pcl5_severity (0-4: None/Minimal to Very Severe)")


# ============================================================================
# PART 8: VALIDATION - SCORE DISTRIBUTIONS
# ============================================================================

print("\n[STEP 8] Validating scores and severity distributions...")

def describe_scores_and_severity(df, dataset_name):
    """Print comprehensive descriptive statistics"""
    print(f"\n{dataset_name.upper()} - Mental Health Summary:")
    print("-" * 70)
    
    # Continuous scores
    print(f"\nContinuous Scores:")
    print(f"  PHQ-9: {df['phq9_total'].mean():.2f} ± {df['phq9_total'].std():.2f}")
    print(f"  GAD-7: {df['gad7_total'].mean():.2f} ± {df['gad7_total'].std():.2f}")
    print(f"  PCL-5: {df['pcl5_total'].mean():.2f} ± {df['pcl5_total'].std():.2f}")
    
    # Binary prevalence
    n = len(df)
    print(f"\nBinary Prevalence (n={n}):")
    print(f"  Depression: {df['depression'].sum():.0f} ({df['depression'].sum()/n*100:.1f}%)")
    print(f"  Anxiety:    {df['anxiety'].sum():.0f} ({df['anxiety'].sum()/n*100:.1f}%)")
    print(f"  PTSD:       {df['ptsd'].sum():.0f} ({df['ptsd'].sum()/n*100:.1f}%)")
    print(f"  Any MH:     {df['any_mh_condition'].sum():.0f} ({df['any_mh_condition'].sum()/n*100:.1f}%)")
    
    # Severity distributions
    print(f"\nPHQ-9 Severity Distribution:")
    labels = ['Minimal', 'Mild', 'Moderate', 'Mod.Severe', 'Severe']
    for i in range(5):
        count = (df['phq9_severity'] == i).sum()
        pct = count / n * 100
        print(f"  {labels[i]:14s}: {count:3d} ({pct:5.1f}%)")
    
    print(f"\nGAD-7 Severity Distribution:")
    labels = ['Minimal', 'Mild', 'Moderate', 'Severe']
    for i in range(4):
        count = (df['gad7_severity'] == i).sum()
        pct = count / n * 100
        print(f"  {labels[i]:14s}: {count:3d} ({pct:5.1f}%)")
    
    print(f"\nPCL-5 Severity Distribution:")
    labels = ['None/Minimal', 'Mild', 'Moderate', 'Severe', 'Very Severe']
    for i in range(5):
        count = (df['pcl5_severity'] == i).sum()
        pct = count / n * 100
        print(f"  {labels[i]:14s}: {count:3d} ({pct:5.1f}%)")

describe_scores_and_severity(women_df, 'women')
describe_scores_and_severity(children_df, 'children')


# ============================================================================
# PART 9: TABLE 1 - SAMPLE CHARACTERISTICS
# ============================================================================

print("\n[STEP 9] Creating Table 1 (Sample Characteristics)...")

def create_table1(women_df, children_df):
    """Create comprehensive Table 1 with severity distributions"""
    
    table1_data = []
    
    # Demographics
    table1_data.append({'Characteristic': 'DEMOGRAPHICS', 
                       'Women (n=300)': '', 'Children (n=309)': ''})
    
    # Age
    table1_data.append({
        'Characteristic': 'Age (years), Mean ± SD',
        'Women (n=300)': f"{women_df['Age'].mean():.1f} ± {women_df['Age'].std():.1f}",
        'Children (n=309)': f"{children_df['Age'].mean():.1f} ± {children_df['Age'].std():.1f}"
    })
    
    # Domestic Violence
    table1_data.append({'Characteristic': '', 'Women (n=300)': '', 'Children (n=309)': ''})
    table1_data.append({'Characteristic': 'DOMESTIC VIOLENCE EXPOSURE', 
                       'Women (n=300)': '', 'Children (n=309)': ''})
    
    dv_col = 'Have you experienced any form of domestic violence in the past 12 months?'
    women_dv = (women_df[dv_col] == 'Yes').sum()
    children_dv = (children_df[dv_col] == 'Yes').sum()
    
    table1_data.append({
        'Characteristic': 'Any DV (past 12 months), n (%)',
        'Women (n=300)': f"{women_dv} ({women_dv/len(women_df)*100:.1f}%)",
        'Children (n=309)': f"{children_dv} ({children_dv/len(children_df)*100:.1f}%)"
    })
    
    # Mental Health - Binary
    table1_data.append({'Characteristic': '', 'Women (n=300)': '', 'Children (n=309)': ''})
    table1_data.append({'Characteristic': 'MENTAL HEALTH - BINARY PREVALENCE', 
                       'Women (n=300)': '', 'Children (n=309)': ''})
    
    for condition, label in [('depression', 'Depression (PHQ-9 ≥10)'), 
                            ('anxiety', 'Anxiety (GAD-7 ≥10)'),
                            ('ptsd', 'PTSD (PCL-5 ≥33)'),
                            ('any_mh_condition', 'Any Mental Health Condition')]:
        w_count = women_df[condition].sum()
        c_count = children_df[condition].sum()
        table1_data.append({
            'Characteristic': f'{label}, n (%)',
            'Women (n=300)': f"{w_count:.0f} ({w_count/len(women_df)*100:.1f}%)",
            'Children (n=309)': f"{c_count:.0f} ({c_count/len(children_df)*100:.1f}%)"
        })
    
    # PHQ-9 Severity
    table1_data.append({'Characteristic': '', 'Women (n=300)': '', 'Children (n=309)': ''})
    table1_data.append({'Characteristic': 'PHQ-9 DEPRESSION SEVERITY', 
                       'Women (n=300)': '', 'Children (n=309)': ''})
    
    phq9_labels = ['Minimal (0-4)', 'Mild (5-9)', 'Moderate (10-14)', 
                  'Moderately Severe (15-19)', 'Severe (20-27)']
    for i, label in enumerate(phq9_labels):
        w_count = (women_df['phq9_severity'] == i).sum()
        c_count = (children_df['phq9_severity'] == i).sum()
        table1_data.append({
            'Characteristic': f'  {label}',
            'Women (n=300)': f"{w_count} ({w_count/len(women_df)*100:.1f}%)",
            'Children (n=309)': f"{c_count} ({c_count/len(children_df)*100:.1f}%)"
        })
    
    # GAD-7 Severity
    table1_data.append({'Characteristic': '', 'Women (n=300)': '', 'Children (n=309)': ''})
    table1_data.append({'Characteristic': 'GAD-7 ANXIETY SEVERITY', 
                       'Women (n=300)': '', 'Children (n=309)': ''})
    
    gad7_labels = ['Minimal (0-4)', 'Mild (5-9)', 'Moderate (10-14)', 'Severe (15-21)']
    for i, label in enumerate(gad7_labels):
        w_count = (women_df['gad7_severity'] == i).sum()
        c_count = (children_df['gad7_severity'] == i).sum()
        table1_data.append({
            'Characteristic': f'  {label}',
            'Women (n=300)': f"{w_count} ({w_count/len(women_df)*100:.1f}%)",
            'Children (n=309)': f"{c_count} ({c_count/len(children_df)*100:.1f}%)"
        })
    
    # PCL-5 Severity
    table1_data.append({'Characteristic': '', 'Women (n=300)': '', 'Children (n=309)': ''})
    table1_data.append({'Characteristic': 'PCL-5 PTSD SEVERITY', 
                       'Women (n=300)': '', 'Children (n=309)': ''})
    
    pcl5_labels = ['None/Minimal (0-10)', 'Mild (11-20)', 'Moderate (21-40)', 
                  'Severe (41-60)', 'Very Severe (61-80)']
    for i, label in enumerate(pcl5_labels):
        w_count = (women_df['pcl5_severity'] == i).sum()
        c_count = (children_df['pcl5_severity'] == i).sum()
        table1_data.append({
            'Characteristic': f'  {label}',
            'Women (n=300)': f"{w_count} ({w_count/len(women_df)*100:.1f}%)",
            'Children (n=309)': f"{c_count} ({c_count/len(children_df)*100:.1f}%)"
        })
    
    table1 = pd.DataFrame(table1_data)
    return table1

table1 = create_table1(women_df, children_df)
table1.to_csv('output/tables/table1_characteristics.csv', index=False)
print("✓ Table 1 created and saved")


# ============================================================================
# PART 10: FIGURE 1 - BINARY PREVALENCE BAR CHART
# ============================================================================

print("\n[STEP 10] Creating Figure 1 (Binary Prevalence)...")

def create_figure1(women_df, children_df):
    """Bar chart showing binary mental health prevalence"""
    
    prevalence_data = {
        'Depression': [
            women_df['depression'].sum() / len(women_df) * 100,
            children_df['depression'].sum() / len(children_df) * 100
        ],
        'Anxiety': [
            women_df['anxiety'].sum() / len(women_df) * 100,
            children_df['anxiety'].sum() / len(children_df) * 100
        ],
        'PTSD': [
            women_df['ptsd'].sum() / len(women_df) * 100,
            children_df['ptsd'].sum() / len(children_df) * 100
        ],
        'Any MH\nCondition': [
            women_df['any_mh_condition'].sum() / len(women_df) * 100,
            children_df['any_mh_condition'].sum() / len(children_df) * 100
        ]
    }
    
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    
    x = np.arange(len(prevalence_data))
    width = 0.35
    
    women_values = [prevalence_data[k][0] for k in prevalence_data.keys()]
    children_values = [prevalence_data[k][1] for k in prevalence_data.keys()]
    
    bars1 = ax.bar(x - width/2, women_values, width, label='Women', 
                   color='#2E86AB', alpha=0.8, edgecolor='black', linewidth=1)
    bars2 = ax.bar(x + width/2, children_values, width, label='Children',
                   color='#A23B72', alpha=0.8, edgecolor='black', linewidth=1)
    
    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.1f}%',
                   ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    ax.set_ylabel('Prevalence (%)', fontsize=12, fontweight='bold')
    ax.set_title('Mental Health Condition Prevalence\nRohingya Refugees (n=609)', 
                fontsize=14, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(prevalence_data.keys(), fontsize=11)
    ax.legend(fontsize=10, framealpha=0.9)
    ax.set_ylim(0, 100)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    note = "Note: Clinical cutoffs - PHQ-9≥10 (Depression), GAD-7≥10 (Anxiety), PCL-5≥33 (PTSD)"
    fig.text(0.5, 0.02, note, ha='center', fontsize=8, style='italic')
    
    plt.tight_layout()
    plt.savefig('output/figures/figure1_prevalence.png', dpi=300, bbox_inches='tight')
    plt.close()

create_figure1(women_df, children_df)
print("✓ Figure 1 created and saved (300 DPI)")


# ============================================================================
# PART 11: FIGURE 2 - SEVERITY HEATMAP
# ============================================================================

print("\n[STEP 11] Creating Figure 2 (Severity Distribution Heatmap)...")

def create_figure2_severity_heatmap(women_df, children_df):
    """Heatmap showing severity distributions"""
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=300)
    
    for idx, (df, title) in enumerate([(women_df, 'Women (n=300)'), 
                                       (children_df, 'Children (n=309)')]):
        ax = axes[idx]
        
        # Prepare data
        phq9_dist = [((df['phq9_severity'] == i).sum() / len(df) * 100) for i in range(5)]
        gad7_dist = [((df['gad7_severity'] == i).sum() / len(df) * 100) for i in range(4)]
        gad7_dist.append(0)  # Pad to 5 categories
        pcl5_dist = [((df['pcl5_severity'] == i).sum() / len(df) * 100) for i in range(5)]
        
        data = np.array([phq9_dist, gad7_dist, pcl5_dist])
        
        # Create heatmap
        im = ax.imshow(data, cmap='YlOrRd', aspect='auto', vmin=0, vmax=40)
        
        # Labels
        ax.set_xticks(np.arange(5))
        ax.set_xticklabels(['0\nMinimal', '1\nMild', '2\nModerate', 
                           '3\nSevere', '4\nVery\nSevere'], fontsize=9)
        ax.set_yticks(np.arange(3))
        ax.set_yticklabels(['PHQ-9\nDepression', 'GAD-7\nAnxiety', 'PCL-5\nPTSD'], 
                          fontsize=10, fontweight='bold')
        
        # Add percentages
        for i in range(3):
            for j in range(5):
                if not (i == 1 and j == 4):  # Skip GAD-7's 5th category
                    text = ax.text(j, i, f'{data[i, j]:.1f}%',
                                ha="center", va="center", color="black", 
                                fontsize=9, fontweight='bold')
        
        ax.set_title(title, fontsize=12, fontweight='bold', pad=10)
        
        # Colorbar
        if idx == 1:
            cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cbar.set_label('Prevalence (%)', rotation=270, labelpad=20, fontweight='bold')
    
    plt.suptitle('Mental Health Severity Distributions', 
                fontsize=14, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    plt.savefig('output/figures/figure2_severity_heatmap.png', dpi=300, bbox_inches='tight')
    plt.close()

create_figure2_severity_heatmap(women_df, children_df)
print("✓ Figure 2 created and saved (300 DPI)")


# ============================================================================
# PART 12: SAVE DATASETS
# ============================================================================

print("\n[STEP 12] Saving cleaned and scored datasets...")

# Full datasets
women_df.to_csv('output/women_cleaned_scored.csv', index=False)
children_df.to_csv('output/children_cleaned_scored.csv', index=False)

print(f"✓ Full datasets saved:")
print(f"  - output/women_cleaned_scored.csv ({len(women_df)} rows, {len(women_df.columns)} columns)")
print(f"  - output/children_cleaned_scored.csv ({len(children_df)} rows, {len(children_df.columns)} columns)")

# Compact version with key variables
key_vars = [
    'Age', 'Gender',
    'Have you experienced any form of domestic violence in the past 12 months?',
    'phq9_total', 'gad7_total', 'pcl5_total',
    'depression', 'anxiety', 'ptsd', 'any_mh_condition',
    'phq9_severity', 'gad7_severity', 'pcl5_severity'
]

# Filter to only existing columns
women_key_vars = [col for col in key_vars if col in women_df.columns]
children_key_vars = [col for col in key_vars if col in children_df.columns]

women_df[women_key_vars].to_csv('output/women_key_variables.csv', index=False)
children_df[children_key_vars].to_csv('output/children_key_variables.csv', index=False)

print("✓ Compact versions saved (key variables only)")


# ============================================================================
# PART 13: SAVE EDITS LOG
# ============================================================================

print("\n[STEP 13] Saving edits log...")
cleaner.save_edits_log()


# ============================================================================
# PART 14: COMPREHENSIVE DATA QUALITY REPORT
# ============================================================================

print("\n[STEP 14] Generating comprehensive data quality report...")

report_lines = []
report_lines.append("="*80)
report_lines.append("DATA QUALITY REPORT - WEEK 1")
report_lines.append("Rohingya Refugee Mental Health Prediction Study")
report_lines.append("="*80)
report_lines.append(f"\nGenerated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

# Data Loading
report_lines.append("\n1. DATA LOADING")
report_lines.append("-" * 80)
report_lines.append(f"Women dataset: {len(women_df)} rows, {len(women_df.columns)} columns")
report_lines.append(f"Children dataset: {len(children_df)} rows, {len(children_df.columns)} columns")
report_lines.append(f"Total participants: {len(women_df) + len(children_df)}")

# Mental Health Scores
report_lines.append("\n\n2. MENTAL HEALTH SCORES")
report_lines.append("-" * 80)
report_lines.append("\nWOMEN:")
report_lines.append(f"  PHQ-9: Mean={women_df['phq9_total'].mean():.2f} ± {women_df['phq9_total'].std():.2f}")
report_lines.append(f"  GAD-7: Mean={women_df['gad7_total'].mean():.2f} ± {women_df['gad7_total'].std():.2f}")
report_lines.append(f"  PCL-5: Mean={women_df['pcl5_total'].mean():.2f} ± {women_df['pcl5_total'].std():.2f}")

report_lines.append("\nCHILDREN:")
report_lines.append(f"  PHQ-9: Mean={children_df['phq9_total'].mean():.2f} ± {children_df['phq9_total'].std():.2f}")
report_lines.append(f"  GAD-7: Mean={children_df['gad7_total'].mean():.2f} ± {children_df['gad7_total'].std():.2f}")
report_lines.append(f"  PCL-5: Mean={children_df['pcl5_total'].mean():.2f} ± {children_df['pcl5_total'].std():.2f}")

# Binary Prevalence
report_lines.append("\n\n3. BINARY PREVALENCE")
report_lines.append("-" * 80)
report_lines.append("\nWOMEN (n=300):")
report_lines.append(f"  Depression: {women_df['depression'].sum():.0f} ({women_df['depression'].sum()/len(women_df)*100:.1f}%)")
report_lines.append(f"  Anxiety:    {women_df['anxiety'].sum():.0f} ({women_df['anxiety'].sum()/len(women_df)*100:.1f}%)")
report_lines.append(f"  PTSD:       {women_df['ptsd'].sum():.0f} ({women_df['ptsd'].sum()/len(women_df)*100:.1f}%)")
report_lines.append(f"  Any MH:     {women_df['any_mh_condition'].sum():.0f} ({women_df['any_mh_condition'].sum()/len(women_df)*100:.1f}%)")

report_lines.append("\nCHILDREN (n=309):")
report_lines.append(f"  Depression: {children_df['depression'].sum():.0f} ({children_df['depression'].sum()/len(children_df)*100:.1f}%)")
report_lines.append(f"  Anxiety:    {children_df['anxiety'].sum():.0f} ({children_df['anxiety'].sum()/len(children_df)*100:.1f}%)")
report_lines.append(f"  PTSD:       {children_df['ptsd'].sum():.0f} ({children_df['ptsd'].sum()/len(children_df)*100:.1f}%)")
report_lines.append(f"  Any MH:     {children_df['any_mh_condition'].sum():.0f} ({children_df['any_mh_condition'].sum()/len(children_df)*100:.1f}%)")

# Output Files
report_lines.append("\n\n4. OUTPUT FILES GENERATED")
report_lines.append("-" * 80)
report_lines.append("✓ output/women_cleaned_scored.csv")
report_lines.append("✓ output/children_cleaned_scored.csv")
report_lines.append("✓ output/women_key_variables.csv")
report_lines.append("✓ output/children_key_variables.csv")
report_lines.append("✓ output/tables/table1_characteristics.csv")
report_lines.append("✓ output/figures/figure1_prevalence.png (300 DPI)")
report_lines.append("✓ output/figures/figure2_severity_heatmap.png (300 DPI)")
report_lines.append("✓ output/logs/edits_log.csv")

# Next Steps
report_lines.append("\n\n5. NEXT STEPS (WEEK 2)")
report_lines.append("-" * 80)
report_lines.append("□ Parse multi-select DV columns")
report_lines.append("□ Create composite DV features")
report_lines.append("□ Bivariate analysis (identify significant predictors)")
report_lines.append("□ Prepare ML-ready datasets")

report_lines.append("\n" + "="*80)
report_lines.append("END OF REPORT")
report_lines.append("="*80)

# Save report
with open('output/logs/data_quality_report.txt', 'w', encoding='utf-8') as f:
    f.write('\n'.join(report_lines))

print("✓ Data quality report saved: output/logs/data_quality_report.txt")


# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "="*80)
print("KEY FINDINGS - WEEK 1 SUMMARY")
print("="*80)
print(f"\n✓ Total participants: {len(women_df) + len(children_df)} (300 women, 309 children)")
print(f"✓ Women: {women_df['any_mh_condition'].sum()/len(women_df)*100:.1f}% have any mental health condition")
print(f"✓ Children: {children_df['any_mh_condition'].sum()/len(children_df)*100:.1f}% have any mental health condition")
print(f"✓ All data cleaned, scored, and validated")
print(f"✓ Binary outcomes AND severity categories created")
print(f"✓ Table 1 with severity distributions")
print(f"✓ Figure 1 (Binary Prevalence) and Figure 2 (Severity Heatmap) created")
print("\n✓ WEEK 1 COMPLETE! Ready for Week 2 (Feature Engineering)")

print("\n" + "="*80)
print(f"Processing completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*80)