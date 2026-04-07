#!/usr/bin/env python3
"""
WAVE 2 PREPROCESSING - BULLETPROOF VERSION
Guaranteed zero NaN values, guaranteed to work
"""
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("WAVE 2 PREPROCESSING - BULLETPROOF")
print("="*80)
print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

WOMEN_FILE = 'For_women_Rohingya_DV_-_all_versions_-_labels_-_2025-12-23-06-11-26.xlsx'
CHILDREN_FILE = 'For_children_Rohingya_Dv_-_all_versions_-_labels_-_2025-12-23-06-10-51.xlsx'
OUTPUT_DIR = Path('output/wave2')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BASE_FEATURES_WOMEN = [
    'dv_12months', 'dv_6months', 'dv_3months',
    'dv_physical', 'dv_emotional', 'dv_sexual', 'dv_economic',
    'dv_frequency',
    'perp_intimate_partner', 'perp_parent', 'perp_inlaw', 'perp_other_family', 'perp_other',
    'sought_help', 'help_barrier_stigma', 'help_barrier_fear', 'help_barrier_no_access',
    'Age', 'Household Size', 'duration_stay_months'
]

BASE_FEATURES_CHILDREN = [
    'dv_12months', 'dv_6months', 'dv_3months',
    'dv_physical', 'dv_emotional', 'dv_sexual', 'dv_economic',
    'dv_frequency',
    'perp_intimate_partner', 'perp_parent', 'perp_inlaw', 'perp_other_family', 'perp_other',
    'sought_help', 'help_barrier_stigma', 'help_barrier_fear', 'help_barrier_no_access',
    'Age', 'gender_numeric'
]

ENHANCED_FEATURES_WOMEN = [
    'relationship_quality', 'forced_intimate_acts', 'sleep_duration',
    'camp_belonging', 'pre_displacement_trauma_count', 'religiosity'
]

ENHANCED_FEATURES_CHILDREN = [
    'forced_intimate_acts', 'sleep_duration', 'camp_belonging',
    'pre_displacement_trauma_count', 'religiosity'
]

# LOAD DATA
print("[STEP 1] Loading data...")
women = pd.read_excel(WOMEN_FILE)
children = pd.read_excel(CHILDREN_FILE)
women.columns = women.columns.str.strip()
children.columns = children.columns.str.strip()
print(f"  Women: {women.shape}")
print(f"  Children: {children.shape}")

# SCORE MENTAL HEALTH
print("\n[STEP 2] Scoring mental health...")

def score_phq9(df):
    items = [
        'Little interest or pleasure in doing things',
        'Feeling down, depressed, or hopeless',
        'Trouble falling or staying asleep, or sleeping too much',
        'Feeling tired or having little energy',
        'Poor appetite or overeating',
        'Feeling bad about yourself or that you are a failure or  have let yourself or your family down',
        'Trouble concentrating on things, such as reading the  newspaper or watching television',
        'Moving or speaking so slowly that other people couldhave noticed. Or the opposite being so figety or restless that you have been moving around a lot more than usual',
        'Thoughts that you would be better off dead, or of  hurting yourself'
    ]
    score_map = {'Not at all একেবারেই না': 0, 'Several days বেশ কিছু দিন': 1,
                 'More than half the days দিনের অর্ধেকেরও বেশি সময়': 2, 'Nearly every days প্রায় প্রতিদিন': 3}
    total = 0
    for item in items:
        if item in df.columns:
            total += df[item].map(score_map).fillna(0)
    return total

def score_gad7(df):
    items = [
        'Feeling nervous, anxious, or on edge',
        'Not being able to stop or control worrying',
        'Worrying too much about different things',
        'Trouble relaxing',
        'Being so restless that it is hard to sit still',
        'Becoming easily annoyed or irritable',
        'Feeling afraid, as if something awful might happen'
    ]
    score_map = {'Not at all একেবারেই না': 0, 'Several days বেশ কিছু দিন': 1,
                 'More than half the days দিনের অর্ধেকেরও বেশি সময়': 2, 'Nearly every days প্রায় প্রতিদিন': 3}
    total = 0
    for item in items:
        if item in df.columns:
            total += df[item].map(score_map).fillna(0)
    return total

def score_pcl5(df):
    items = [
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
        'Being "superalert" or watchful or on guard?',
        'Feeling jumpy or easily startled?',
        'Having difficulty concentrating?',
        'Trouble falling or staying asleep?'
    ]
    score_map = {'Not at all একেবারেই না --': 0, 'A little bit একটু': 1,
                 'Moderately মাঝারি': 2, 'Quite a bit বেশ খানিকটা': 3, 'Extremely খুব বেশি': 4}
    total = 0
    for item in items:
        if item in df.columns:
            total += df[item].map(score_map).fillna(0)
    return total

women['phq9_total'] = score_phq9(women)
women['gad7_total'] = score_gad7(women)
women['pcl5_total'] = score_pcl5(women)
women['depression'] = (women['phq9_total'] >= 10).astype(int)
women['anxiety'] = (women['gad7_total'] >= 10).astype(int)
women['ptsd'] = (women['pcl5_total'] >= 33).astype(int)
women['any_mh_condition'] = ((women['depression'] == 1) | (women['anxiety'] == 1) | (women['ptsd'] == 1)).astype(int)

children['phq9_total'] = score_phq9(children)
children['gad7_total'] = score_gad7(children)
children['pcl5_total'] = score_pcl5(children)
children['depression'] = (children['phq9_total'] >= 10).astype(int)
children['anxiety'] = (children['gad7_total'] >= 10).astype(int)
children['ptsd'] = (children['pcl5_total'] >= 33).astype(int)
children['any_mh_condition'] = ((children['depression'] == 1) | (children['anxiety'] == 1) | (children['ptsd'] == 1)).astype(int)

print(f"  Women: {women['any_mh_condition'].sum()} cases ({women['any_mh_condition'].mean()*100:.1f}%)")
print(f"  Children: {children['any_mh_condition'].sum()} cases ({children['any_mh_condition'].mean()*100:.1f}%)")

# CREATE DV FEATURES
print("\n[STEP 3] Creating DV features...")
women['dv_12months'] = (women['Have you experienced any form of domestic violence in the past 12 months?'] == 'Yes').astype(int)
women['dv_6months'] = (women['Have you experienced any form of domestic violence in the past 6 months?'] == 'Yes').astype(int)
women['dv_3months'] = (women['Have you experienced any form of domestic violence in the past 3 months?'] == 'Yes').astype(int)
children['dv_12months'] = (children['Have you experienced any form of domestic violence in the past 12 months?'] == 'Yes').astype(int)
children['dv_6months'] = (children['Have you experienced any form of domestic violence in the past 6 months?'] == 'Yes').astype(int)
children['dv_3months'] = (children['Have you experienced any form of domestic violence in the past 3 months?'] == 'Yes').astype(int)

dv_types_col_w = 'If yes, what types of domestic violence have you experienced? (Select all that apply)'
women['dv_physical'] = women[dv_types_col_w].str.contains('Physical', case=False, na=False).astype(int)
women['dv_emotional'] = women[dv_types_col_w].str.contains('Emotional', case=False, na=False).astype(int)
women['dv_sexual'] = women[dv_types_col_w].str.contains('Sexual', case=False, na=False).astype(int)
women['dv_economic'] = women[dv_types_col_w].str.contains('Economic', case=False, na=False).astype(int)

dv_types_col_c = 'If yes, what types of domestic violence have you experienced? (Select all that apply)'
children['dv_physical'] = children[dv_types_col_c].str.contains('Physical', case=False, na=False).astype(int)
children['dv_emotional'] = children[dv_types_col_c].str.contains('Emotional', case=False, na=False).astype(int)
children['dv_sexual'] = children[dv_types_col_c].str.contains('Sexual', case=False, na=False).astype(int)
children['dv_economic'] = children[dv_types_col_c].str.contains('Economic', case=False, na=False).astype(int)

freq_map = {'Never': 0, 'Once or twice': 1, 'Sometimes (3-5 times)': 2, 'Often (6-10 times)': 3, 'Very often (more than 10 times)': 4}
women['dv_frequency'] = women['How often have you experienced domestic violence in the past 12 months?'].map(freq_map).fillna(0).astype(int)
children['dv_frequency'] = children['How often have you experienced domestic violence in the past 12 months?'].map(freq_map).fillna(0).astype(int)
print("  ✓ DV features")

# CREATE PERPETRATORS
print("\n[STEP 4] Creating perpetrators...")
def create_perps(df):
    perp_col = 'From whom do you experience domestic violence? (Select all that apply)'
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
        if 'intimate partner' in perps_str or 'husband' in perps_str or 'spouse' in perps_str:
            df.at[idx, 'perp_intimate_partner'] = 1
        if 'in-law' in perps_str or 'inlaw' in perps_str:
            df.at[idx, 'perp_inlaw'] = 1
        clean_str = perps_str.replace('father-in-law', '').replace('mother-in-law', '').replace('father in law', '').replace('mother in law', '')
        if 'parent' in clean_str or 'mother' in clean_str or 'father' in clean_str:
            df.at[idx, 'perp_parent'] = 1
        if 'other family' in perps_str or 'sibling' in perps_str or 'relative' in perps_str:
            df.at[idx, 'perp_other_family'] = 1
        if 'other' in perps_str and 'family' not in perps_str:
            df.at[idx, 'perp_other'] = 1
    return df

women = create_perps(women)
children = create_perps(children)
print("  ✓ Perpetrators")

# CREATE HELP-SEEKING
print("\n[STEP 5] Creating help-seeking...")
women['sought_help'] = (women['Have you sought help or support for the domestic violence you experienced?'] == 'Yes').astype(int)
children['sought_help'] = (children['Have you sought help or support for the domestic violence you experienced?'] == 'Yes').astype(int)

barriers_w = "Why didn't you seek help? (Select all that apply)"
women['help_barrier_stigma'] = women[barriers_w].str.contains('stigma|shame', case=False, na=False).astype(int)
women['help_barrier_fear'] = women[barriers_w].str.contains('fear|retaliation', case=False, na=False).astype(int)
women['help_barrier_no_access'] = women[barriers_w].str.contains('no access|unavailable', case=False, na=False).astype(int)

barriers_c = "Why didn't you seek help?  (Select all that apply)"
children['help_barrier_stigma'] = children[barriers_c].str.contains('stigma|shame', case=False, na=False).astype(int)
children['help_barrier_fear'] = children[barriers_c].str.contains('fear|retaliation', case=False, na=False).astype(int)
children['help_barrier_no_access'] = children[barriers_c].str.contains('no access|unavailable', case=False, na=False).astype(int)
print("  ✓ Help-seeking")

# CREATE DEMOGRAPHICS
print("\n[STEP 6] Creating demographics...")
women['Age'] = pd.to_numeric(women['Age'], errors='coerce')
women['Household Size'] = pd.to_numeric(women['Household Size'], errors='coerce')
women['duration_stay_months'] = pd.to_numeric(women['Duration of Stay in the Rohingya Camp'], errors='coerce') * 12

children['Age'] = pd.to_numeric(children['Age'], errors='coerce')
children['gender_numeric'] = (children['Gender'] == 'Male').astype(int)
print("  ✓ Demographics")

# CREATE ENHANCED FEATURES
print("\n[STEP 7] Creating enhanced features...")
women['relationship_quality'] = women['How would you describe your current relationship with your husband/partner?'].map({
    'Very unhappy': 1, 'Unhappy': 2, 'Neither happy nor unhappy': 3, 'Happy': 4, 'Very happy': 5
})
women['forced_intimate_acts'] = (women['Has anyone forced you into unwanted intimate acts? Has anyone forced you into unwanted intimate acts?'] == 'Yes').astype(int)
sleep_map = {'Less than 4 hours': 3, '4-6 hours': 5, '6-8 hours': 7, 'More than 8 hours': 9}
women['sleep_duration'] = women['On average, how many hours do you sleep at night?'].map(sleep_map)
women['camp_belonging'] = women['I feel that I belong to the place where I currently live (the camp/community).'].map({
    'Not at all': 1, 'Slightly': 2, 'Moderately': 3, 'Very much': 4, 'Extremely': 5
})
women['pre_displacement_trauma_count'] = women['Before coming to Bangladesh, did you or your family experience any of the following?'].apply(
    lambda x: len(str(x).split(',')) if pd.notna(x) and str(x) != 'nan' else 0
)
women['religiosity'] = (women['Do you think your religious beliefs make you mentally strong?'] == 'Yes').astype(int)

children['forced_intimate_acts'] = (children['Has anyone forced you into unwanted intimate acts? Has anyone forced you into unwanted intimate acts?'] == 'Yes').astype(int)
children['sleep_duration'] = children['On average, how many hours do you sleep at night?'].map(sleep_map)
children['camp_belonging'] = children['I feel that I belong to the place where I currently live (the camp/community).'].map({
    'Not at all': 1, 'Slightly': 2, 'Moderately': 3, 'Very much': 4, 'Extremely': 5
})
children['pre_displacement_trauma_count'] = children['Before coming to Bangladesh, did you or your family experience any of the following?'].apply(
    lambda x: len(str(x).split(',')) if pd.notna(x) and str(x) != 'nan' else 0
)
children['religiosity'] = (children['Do you think your religious beliefs make you mentally strong?'] == 'Yes').astype(int)
print("  ✓ Enhanced features")

# CREATE DATASETS
print("\n[STEP 8] Creating datasets...")
women_base = women[['any_mh_condition'] + BASE_FEATURES_WOMEN].copy()
children_base = children[['any_mh_condition'] + BASE_FEATURES_CHILDREN].copy()
women_enhanced = women[['any_mh_condition'] + BASE_FEATURES_WOMEN + ENHANCED_FEATURES_WOMEN].copy()
children_enhanced = children[['any_mh_condition'] + BASE_FEATURES_CHILDREN + ENHANCED_FEATURES_CHILDREN].copy()

# BULLETPROOF IMPUTATION - GUARANTEED ZERO NaN
print("\n[STEP 9] BULLETPROOF imputation...")

def bulletproof_impute(df):
    """Guarantee zero NaN - fill with median, then 0 if still NaN"""
    # First pass: numeric imputation
    for col in df.columns:
        if df[col].dtype in ['float64', 'int64']:
            median_val = df[col].median()
            if pd.isna(median_val):
                # If median is NaN (all values are NaN), fill with 0
                df[col] = df[col].fillna(0)
            else:
                df[col] = df[col].fillna(median_val)
    
    # Second pass: make sure EVERYTHING is numeric and filled
    for col in df.columns:
        # Convert to numeric if not already
        df[col] = pd.to_numeric(df[col], errors='coerce')
        # Fill any remaining NaN with 0
        df[col] = df[col].fillna(0)
    
    return df

women_base = bulletproof_impute(women_base)
children_base = bulletproof_impute(children_base)
women_enhanced = bulletproof_impute(women_enhanced)
children_enhanced = bulletproof_impute(children_enhanced)

print(f"  Women base NaN: {women_base.isnull().sum().sum()} (should be 0)")
print(f"  Children base NaN: {children_base.isnull().sum().sum()} (should be 0)")
print(f"  Women enhanced NaN: {women_enhanced.isnull().sum().sum()} (should be 0)")
print(f"  Children enhanced NaN: {children_enhanced.isnull().sum().sum()} (should be 0)")

# Verify zero NaN
assert women_base.isnull().sum().sum() == 0, "Women base has NaN!"
assert children_base.isnull().sum().sum() == 0, "Children base has NaN!"
assert women_enhanced.isnull().sum().sum() == 0, "Women enhanced has NaN!"
assert children_enhanced.isnull().sum().sum() == 0, "Children enhanced has NaN!"
print("  ✅ VERIFIED: ZERO NaN values!")

# SAVE
print("\n[STEP 10] Saving...")
women_base.to_csv(OUTPUT_DIR / 'women_wave2_base.csv', index=False)
children_base.to_csv(OUTPUT_DIR / 'children_wave2_base.csv', index=False)
women_enhanced.to_csv(OUTPUT_DIR / 'women_wave2_enhanced.csv', index=False)
children_enhanced.to_csv(OUTPUT_DIR / 'children_wave2_enhanced.csv', index=False)

print(f"\n{'='*80}")
print("PREPROCESSING COMPLETE - BULLETPROOF")
print(f"{'='*80}")
print(f"\nWOMEN: {women_base['any_mh_condition'].mean()*100:.1f}% positive")
print(f"CHILDREN: {children_base['any_mh_condition'].mean()*100:.1f}% positive")
print(f"\n✅ ALL DATASETS SAVED WITH ZERO NaN!")
print(f"{'='*80}")