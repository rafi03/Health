"""
================================================================================
ROHINGYA REFUGEE MENTAL HEALTH PREDICTION - WAVE 2 PREPROCESSING (CORRECTED)
================================================================================
Author: Research Team
Date: December 2025
Version: 6.0 (ALL CRITICAL BUGS FIXED)

FIXES FROM v5:
1. ✅ Sleep duration parsing - matches actual data patterns
2. ✅ Religiosity - uses correct columns
3. ✅ Pre-displacement trauma - handles multi-select column correctly
4. ✅ Added comprehensive validation functions
5. ✅ Added text artifact checking
6. ✅ Added conditional logic verification

INPUTS:
- For_women_Rohingya_DV_-_all_versions_-_labels_-_2025-12-23-06-11-26.xlsx
- For_children_Rohingya_Dv_-_all_versions_-_labels_-_2025-12-23-06-10-51.xlsx

OUTPUTS:
- output/wave2/women_wave2_cleaned_scored.csv (full dataset)
- output/wave2/children_wave2_cleaned_scored.csv (full dataset)
- output/wave2/women_wave2_ml_ready.csv (18 Wave 1 features) - FOR VALIDATION
- output/wave2/children_wave2_ml_ready.csv (17 Wave 1 features) - FOR VALIDATION
- output/wave2/women_wave2_ml_enhanced.csv (Wave 1 + new) - FOR ENHANCEMENT
- output/wave2/children_wave2_ml_enhanced.csv (Wave 1 + new) - FOR ENHANCEMENT
================================================================================
"""

import pandas as pd
import numpy as np
import re
import warnings
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple

warnings.filterwarnings('ignore')

pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
pd.set_option('display.max_colwidth', 100)


# ==============================================================================
# 1. DATA CLEANER CLASS
# ==============================================================================
class Wave2DataCleaner:
    """Comprehensive data cleaning with improved Bengali text and artifact handling"""
    
    def __init__(self):
        self.edits_log: List[Dict[str, Any]] = []
    
    @staticmethod
    def normalize_quotes(text: Any) -> Any:
        """Normalize curly quotes to straight quotes"""
        if pd.isna(text) or not isinstance(text, str):
            return text
        text = text.replace("\u201c", '"').replace("\u201d", '"')
        text = text.replace("\u2018", "'").replace("\u2019", "'")
        text = text.replace('"', '')
        return text
    
    @staticmethod
    def remove_bengali_text(text: Any) -> Any:
        """Remove Bengali Unicode characters [\u0980-\u09FF] including digits"""
        if pd.isna(text) or not isinstance(text, str):
            return text
        cleaned = re.sub(r'[\u0980-\u09FF]+', '', text)
        cleaned = cleaned.replace('\xa0', ' ')
        cleaned = re.sub(r'\s+', ' ', cleaned).strip()
        return cleaned
    
    @staticmethod
    def fix_typos(text: Any) -> Any:
        """Fix common typos in labels"""
        if pd.isna(text) or not isinstance(text, str):
            return text
        replacements = {
            "Nearly every days": "Nearly every day",
            "couldhave": "could have",
            "figety": "fidgety",
        }
        for old, new in replacements.items():
            text = text.replace(old, new)
        return text
    
    @staticmethod
    def strip_stray_artifacts(text: Any) -> Any:
        """Remove junk left after Bengali removal"""
        if pd.isna(text) or not isinstance(text, str):
            return text
        s = text.replace('\xa0', ' ')
        s = s.replace('—', '-').replace('–', '-')
        
        # Remove parentheses with no letters/digits
        s = re.sub(r'\(\s*[^A-Za-z0-9]*\s*\)', '', s)
        
        # Remove trailing artifacts
        s = re.sub(r'\s*\(\d+\s*\)\s*--\s*\d*\s*$', '', s)
        s = re.sub(r'\s*--\s*\d+\s*$', '', s)
        s = re.sub(r'\s*--\s*$', '', s)
        s = re.sub(r'\s*-\s*$', '', s)
        
        # Final cleanup
        s = re.sub(r'\s+', ' ', s).strip()
        return s if s != '' else np.nan
    
    def clean_text(self, text: Any) -> Any:
        """Full text cleaning pipeline"""
        if pd.isna(text) or not isinstance(text, str):
            return text
        text = self.normalize_quotes(text)
        text = self.remove_bengali_text(text)
        text = self.fix_typos(text)
        text = self.strip_stray_artifacts(text)
        return text
    
    def standardize_column_names(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean column names with better artifact removal"""
        new_cols = []
        for col in df.columns:
            if pd.isna(col):
                new_cols.append('unnamed_column')
                continue
            
            c = str(col)
            c = self.normalize_quotes(c)
            c = c.replace('\xa0', ' ')
            c = self.remove_bengali_text(c)
            c = self.fix_typos(c)
            
            # Remove repeated commas and question marks
            c = re.sub(r'\?\s*,\s*,\s*\?', '?', c)
            c = re.sub(r'(?:\s*,\s*){2,}', ', ', c)
            c = re.sub(r'\s+,', ',', c).strip()
            c = re.sub(r',\s*$', '', c)
            
            # Clean parentheses
            c = re.sub(r'\(\s*[^A-Za-z0-9]*\s*\)', '', c)
            c = re.sub(r'\s*\?\s*\?', '?', c)
            c = re.sub(r'\s+', ' ', c).strip()
            
            # Fix duplicated header
            if 'Has anyone forced you into unwanted intimate acts?' in c:
                c = 'Has anyone forced you into unwanted intimate acts?'
            
            new_cols.append(c)
        
        # Make duplicates unique
        counts: Dict[str, int] = {}
        unique_cols = []
        for c in new_cols:
            counts[c] = counts.get(c, 0) + 1
            unique_cols.append(c if counts[c] == 1 else f"{c}__dup{counts[c]}")
        
        df.columns = unique_cols
        return df
    
    def clean_all_text_cells(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean all text data in dataframe"""
        for col in df.columns:
            if df[col].dtype == 'object':
                df[col] = df[col].apply(self.clean_text)
        return df
    
    def log_edit(self, dataset: str, row_id: Any, column: str, 
                 old_value: Any, new_value: Any, reason: str) -> None:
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
    
    def save_edits_log(self, filename: str = 'output/wave2/logs/edits_log.csv') -> None:
        """Save audit trail"""
        if self.edits_log:
            log_df = pd.DataFrame(self.edits_log)
            log_df.to_csv(filename, index=False)
            print(f"  ✓ Edits log saved: {len(self.edits_log)} changes documented")
        else:
            print("  ✓ No manual edits logged (automated cleaning only)")


# ==============================================================================
# 2. VALUE NORMALIZERS
# ==============================================================================
def normalize_yes_no(val: Any) -> Any:
    """Normalize Yes/No responses - preserves NaN"""
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    if s == '':
        return np.nan
    s_low = s.lower()
    
    if 'prefer not' in s_low:
        return np.nan
    if s_low.startswith('yes') or s_low == 'yes':
        return 'Yes'
    if s_low.startswith('no') or s_low == 'no':
        return 'No'
    return np.nan


def normalize_frequency(val: Any) -> Any:
    """Normalize DV frequency labels to exact Wave 1 format"""
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    if s == '':
        return np.nan
    s_low = s.lower()
    
    if s_low.startswith('never'):
        return 'Never'
    if 'rarely' in s_low or '1-2' in s_low:
        return 'Rarely (1-2 times)'
    if 'sometimes' in s_low or '3-5' in s_low:
        return 'Sometimes (3-5 times)'
    if 'often' in s_low and ('6-10' in s_low or 'often (' in s_low):
        return 'Often (6-10 times)'
    if 'very often' in s_low or 'more than 10' in s_low:
        return 'Very often (more than 10 times)'
    
    return np.nan


def normalize_likert_0_3(val: Any) -> Any:
    """Normalize PHQ-9/GAD-7 Likert responses (0-3 scale)"""
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    if s == '':
        return np.nan
    
    s_low = s.lower()
    
    if s_low.startswith('not at all'):
        return 'Not at all'
    if s_low.startswith('several days'):
        return 'Several days'
    if s_low.startswith('more than half'):
        return 'More than half the days'
    if s_low.startswith('nearly every'):
        return 'Nearly every day'
    
    return np.nan


def normalize_likert_0_4(val: Any) -> Any:
    """Normalize PCL-5 Likert responses (0-4 scale)"""
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    if s == '':
        return np.nan
    
    s_low = s.lower()
    
    if s_low.startswith('not at all'):
        return 'Not at all'
    if s_low.startswith('a little bit'):
        return 'A little bit'
    if s_low.startswith('moderately'):
        return 'Moderately'
    if s_low.startswith('quite a bit'):
        return 'Quite a bit'
    if s_low.startswith('extremely'):
        return 'Extremely'
    
    return np.nan


# ==============================================================================
# 3. CLINICAL SCALE DEFINITIONS
# ==============================================================================
LIKERT_0_3_MAP = {
    'Not at all': 0,
    'Several days': 1,
    'More than half the days': 2,
    'Nearly every day': 3
}

LIKERT_0_4_MAP = {
    'Not at all': 0,
    'A little bit': 1,
    'Moderately': 2,
    'Quite a bit': 3,
    'Extremely': 4
}

# PHQ-9 items with SPECIFIC identifiers to avoid collisions
PHQ9_COLUMN_IDENTIFIERS = [
    ('little interest or pleasure', 'doing things'),
    ('feeling down, depressed', 'hopeless'),
    ('trouble falling or staying asleep', 'sleeping too much'),
    ('feeling tired', 'little energy'),
    ('poor appetite', 'overeating'),
    ('feeling bad about yourself', 'failure'),
    ('trouble concentrating', 'newspaper'),
    ('moving or speaking so slowly', 'other people'),
    ('thoughts that you would be better off dead', 'hurting'),
]

# GAD-7 items
GAD7_COLUMN_IDENTIFIERS = [
    ('feeling nervous', 'anxious'),
    ('not being able to stop', 'control worrying'),
    ('worrying too much', 'different things'),
    ('trouble relaxing', ''),
    ('being so restless', 'hard to sit'),
    ('becoming easily annoyed', 'irritable'),
    ('feeling afraid', 'awful might happen'),
]

# PCL-5 items with SPECIFIC identifiers
PCL5_COLUMN_IDENTIFIERS = [
    ('repeated, disturbing', 'unwanted memories'),
    ('repeated, disturbing dreams', 'stressful experience'),
    ('suddenly feeling or acting', 'reliving'),
    ('feeling very upset when something reminded', ''),
    ('strong physical reactions', 'heart pounding'),
    ('avoiding memories, thoughts', 'feelings related'),
    ('avoiding external reminders', 'people, places'),
    ('trouble remembering important parts', ''),
    ('strong negative beliefs', 'yourself, other people'),
    ('blaming yourself', 'stressful experience'),
    ('strong negative feelings', 'fear, horror'),
    ('loss of interest', 'activities'),
    ('feeling distant', 'cut off'),
    ('trouble experiencing positive feelings', 'happiness'),
    ('irritable behavior', 'angry outbursts'),
    ('taking too many risks', 'cause you harm'),
    ('superalert', 'watchful'),
    ('feeling jumpy', 'easily startled'),
    ('having difficulty concentrating', ''),
    ('trouble falling or staying asleep?', ''),
]


def find_column_precise(df: pd.DataFrame, identifiers: Tuple[str, str]) -> Optional[str]:
    """Find column using dual-identifier matching (prevents collisions)"""
    primary, secondary = identifiers
    primary_lower = primary.lower()
    secondary_lower = secondary.lower() if secondary else ''
    
    candidates = []
    for col in df.columns:
        col_lower = col.lower()
        if primary_lower in col_lower:
            if secondary_lower and secondary_lower not in col_lower:
                continue
            candidates.append(col)
    
    if len(candidates) == 1:
        return candidates[0]
    elif len(candidates) > 1:
        return min(candidates, key=len)
    return None


def convert_scale_items(df: pd.DataFrame, identifiers: List[Tuple[str, str]], 
                        normalizer, value_map: Dict, scale_name: str) -> Tuple[pd.DataFrame, List[str]]:
    """Convert scale item columns to numeric using precise matching"""
    converted_cols = []
    for i, ident in enumerate(identifiers, 1):
        col = find_column_precise(df, ident)
        if col:
            new_col = f'{scale_name.lower().replace("-", "")}_item_{i}'
            df[col] = df[col].apply(normalizer)
            df[new_col] = df[col].map(value_map)
            converted_cols.append(new_col)
    return df, converted_cols


def calculate_scale_total(df: pd.DataFrame, item_cols: List[str], valid_range: Tuple[int, int], 
                          total_col: str, expected_items: int, missing_allowed: int = 0) -> pd.DataFrame:
    """Calculate scale total with optional tolerance for missing items"""
    if not item_cols:
        df[total_col] = np.nan
        return df
    
    item_data = df[item_cols]
    non_missing_count = item_data.notna().sum(axis=1)
    
    if missing_allowed == 0:
        mask = non_missing_count == expected_items
        df[total_col] = np.nan
        df.loc[mask, total_col] = item_data.loc[mask].sum(axis=1)
    else:
        min_required = expected_items - missing_allowed
        mask = non_missing_count >= min_required
        df[total_col] = np.nan
        for idx in df[mask].index:
            valid_items = item_data.loc[idx].dropna()
            if len(valid_items) >= min_required:
                raw_sum = valid_items.sum()
                prorated = raw_sum * (expected_items / len(valid_items))
                df.at[idx, total_col] = round(prorated)
    
    # Validate range
    df.loc[df[total_col] < valid_range[0], total_col] = np.nan
    df.loc[df[total_col] > valid_range[1], total_col] = np.nan
    
    return df


def create_binary_outcomes(df: pd.DataFrame) -> pd.DataFrame:
    """Create clinical outcome variables using standard cutoffs"""
    df['depression'] = (df['phq9_total'] >= 10).astype('Int64')
    df['anxiety'] = (df['gad7_total'] >= 10).astype('Int64')
    df['ptsd'] = (df['pcl5_total'] >= 33).astype('Int64')
    
    df['any_mh_condition'] = ((df['depression'] == 1) | 
                               (df['anxiety'] == 1) | 
                               (df['ptsd'] == 1)).astype('Int64')
    
    all_nan_mask = df['phq9_total'].isna() & df['gad7_total'].isna() & df['pcl5_total'].isna()
    df.loc[all_nan_mask, 'any_mh_condition'] = pd.NA
    
    return df


def create_severity_categories(df: pd.DataFrame) -> pd.DataFrame:
    """Create severity categories for each scale"""
    df['depression_severity'] = pd.cut(
        df['phq9_total'], 
        bins=[-1, 4, 9, 14, 19, 27],
        labels=['Minimal', 'Mild', 'Moderate', 'Moderately Severe', 'Severe']
    )
    
    df['anxiety_severity'] = pd.cut(
        df['gad7_total'],
        bins=[-1, 4, 9, 14, 21],
        labels=['Minimal', 'Mild', 'Moderate', 'Severe']
    )
    
    df['ptsd_severity'] = pd.cut(
        df['pcl5_total'],
        bins=[-1, 32, 50, 80],
        labels=['Below Threshold', 'Moderate', 'Severe']
    )
    
    return df


# ==============================================================================
# 4. BASE FEATURE CREATION (EXACT WAVE 1 MATCH)
# ==============================================================================
WAVE1_FEATURES_WOMEN = [
    'dv_12months', 'dv_6months', 'dv_3months',
    'dv_physical', 'dv_emotional', 'dv_sexual', 'dv_economic',
    'dv_frequency',
    'perp_intimate_partner', 'perp_parent', 'perp_inlaw', 'perp_other_family', 'perp_other',
    'sought_help', 'help_barrier_stigma', 'help_barrier_fear', 'help_barrier_no_access',
    'Age', 'Household Size', 'duration_stay_months'
]

WAVE1_FEATURES_CHILDREN = [
    'dv_12months', 'dv_6months', 'dv_3months',
    'dv_physical', 'dv_emotional', 'dv_sexual', 'dv_economic',
    'dv_frequency',
    'perp_intimate_partner', 'perp_parent', 'perp_inlaw', 'perp_other_family', 'perp_other',
    'sought_help', 'help_barrier_stigma', 'help_barrier_fear', 'help_barrier_no_access',
    'Age', 'gender_numeric'
]

NEW_WAVE2_FEATURES = [
    'relationship_quality',
    'forced_intimate_acts',
    'sleep_duration',
    'camp_belonging',
    'pre_displacement_trauma_count',
    'religiosity'
]


def find_matching_column(df: pd.DataFrame, search_terms: List[str]) -> Optional[str]:
    """Find column matching any search term"""
    for term in search_terms:
        for col in df.columns:
            if term.lower() in col.lower():
                return col
    return None


def create_base_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create base temporal DV features (binary)"""
    col_12m = find_matching_column(df, ['domestic violence in the past 12 months'])
    col_6m = find_matching_column(df, ['domestic violence in the past 6 months'])
    col_3m = find_matching_column(df, ['domestic violence in the past 3 months'])
    
    df['dv_12months'] = pd.NA
    df['dv_6months'] = pd.NA
    df['dv_3months'] = pd.NA
    
    if col_12m:
        normalized = df[col_12m].apply(normalize_yes_no)
        df['dv_12months'] = normalized.map({'Yes': 1, 'No': 0}).astype('Int64')
    if col_6m:
        normalized = df[col_6m].apply(normalize_yes_no)
        df['dv_6months'] = normalized.map({'Yes': 1, 'No': 0}).astype('Int64')
    if col_3m:
        normalized = df[col_3m].apply(normalize_yes_no)
        df['dv_3months'] = normalized.map({'Yes': 1, 'No': 0}).astype('Int64')
    
    return df


def create_base_dv_type_features(df: pd.DataFrame) -> pd.DataFrame:
    """Parse multi-select DV types into base binary features"""
    col = find_matching_column(df, ['what types of domestic violence', 'types of domestic violence'])
    
    df['dv_physical'] = 0
    df['dv_emotional'] = 0
    df['dv_sexual'] = 0
    df['dv_economic'] = 0
    
    if col is None:
        print("    ⚠️ DV type column not found")
        return df
    
    for idx, val in df[col].items():
        if pd.isna(val):
            continue
        s = str(val).lower()
        
        if 'physical' in s:
            df.at[idx, 'dv_physical'] = 1
        if 'emotional' in s:
            df.at[idx, 'dv_emotional'] = 1
        if 'sexual' in s:
            df.at[idx, 'dv_sexual'] = 1
        if 'economic' in s:
            df.at[idx, 'dv_economic'] = 1
    
    return df


def create_base_frequency_feature(df: pd.DataFrame) -> pd.DataFrame:
    """Convert frequency to ordinal 0-4 scale"""
    col = find_matching_column(df, ['How often have you experienced domestic violence'])
    
    freq_mapping = {
        'Never': 0,
        'Rarely (1-2 times)': 1,
        'Sometimes (3-5 times)': 2,
        'Often (6-10 times)': 3,
        'Very often (more than 10 times)': 4
    }
    
    if col:
        df['dv_frequency'] = df[col].apply(normalize_frequency).map(freq_mapping).fillna(0).astype(int)
    else:
        df['dv_frequency'] = 0
        print("    ⚠️ Frequency column not found")
    
    return df


def create_base_perpetrator_features(df: pd.DataFrame) -> pd.DataFrame:
    """Parse perpetrators into base binary features"""
    col = find_matching_column(df, ['From whom do you experience domestic violence'])
    
    df['perp_intimate_partner'] = 0
    df['perp_parent'] = 0
    df['perp_inlaw'] = 0
    df['perp_other'] = 0
    df['perp_other_family'] = 0
    
    if col is None:
        print("    ⚠️ Perpetrator column not found")
        return df
    
    for idx, val in df[col].items():
        if pd.isna(val):
            continue
        s = str(val).lower()
        
        if 'husband' in s or 'intimate partner' in s:
            df.at[idx, 'perp_intimate_partner'] = 1
        
        if 'in-law' in s or 'inlaw' in s or 'in law' in s:
            df.at[idx, 'perp_inlaw'] = 1
        
        clean = s.replace('father-in-law', '').replace('mother-in-law', '')
        clean = clean.replace('father in law', '').replace('mother in law', '')
        if 'parent' in clean or 'mother' in clean or 'father' in clean:
            df.at[idx, 'perp_parent'] = 1
        
        if 'other family' in s or 'other male family' in s:
            df.at[idx, 'perp_other_family'] = 1
        
        if 'other' in s and 'family' not in s:
            df.at[idx, 'perp_other'] = 1
    
    return df


def create_base_helpseeking_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create base help-seeking features"""
    help_col = find_matching_column(df, ['sought help or support', 'Have you sought help'])
    barrier_col = find_matching_column(df, ["Why didn't you seek help", "didn't you seek help"])
    
    if help_col:
        normalized = df[help_col].apply(normalize_yes_no)
        df['sought_help'] = normalized.map({'Yes': 1, 'No': 0}).astype('Int64')
    else:
        df['sought_help'] = pd.NA
    
    df['help_barrier_stigma'] = 0
    df['help_barrier_fear'] = 0
    df['help_barrier_no_access'] = 0
    
    if barrier_col:
        for idx, val in df[barrier_col].items():
            if pd.isna(val):
                continue
            s = str(val).lower()
            
            if 'shame' in s or 'stigma' in s:
                df.at[idx, 'help_barrier_stigma'] = 1
            if 'fear' in s or 'retaliat' in s:
                df.at[idx, 'help_barrier_fear'] = 1
            if 'know where' in s or 'no access' in s or 'don\'t know' in s:
                df.at[idx, 'help_barrier_no_access'] = 1
    
    return df


# ==============================================================================
# 5. NEW WAVE 2 STRATEGIC FEATURES (CORRECTED)
# ==============================================================================
def create_new_wave2_features(df: pd.DataFrame, is_women: bool = True) -> pd.DataFrame:
    """
    Create new Wave 2 strategic features - ALL BUGS FIXED
    
    FIXES:
    1. Sleep duration - matches actual data patterns
    2. Religiosity - uses correct columns
    3. Pre-displacement trauma - handles multi-select correctly
    """
    
    # 1. Relationship Quality (Women only)
    if is_women:
        rel_col = find_matching_column(df, ['relationship with your husband', 'current relationship'])
        if rel_col:
            quality_map = {
                'Very poor': 0, 'Poor': 1, 'Fair': 2, 'Good': 3, 'Very good': 4
            }
            df['relationship_quality'] = df[rel_col].apply(
                lambda x: next((v for k, v in quality_map.items() 
                               if pd.notna(x) and k.lower() in str(x).lower()), np.nan)
            )
        else:
            df['relationship_quality'] = np.nan
    
    # 2. Forced Intimate Acts
    forced_col = find_matching_column(df, ['forced you into unwanted intimate acts', 'forced into intimate'])
    if forced_col:
        normalized = df[forced_col].apply(normalize_yes_no)
        df['forced_intimate_acts'] = normalized.map({'Yes': 1, 'No': 0}).astype('Int64')
    else:
        df['forced_intimate_acts'] = pd.NA
    
    # 3. Sleep Duration (FIXED)
    sleep_col = find_matching_column(df, ['how many hours', 'sleep at night'])
    if sleep_col:
        def parse_sleep(val):
            """
            FIXED: Match actual data patterns
            Actual: "Less than 5 hours", "5-6 hours", "7-8 hours", "More than 8 hours"
            """
            if pd.isna(val):
                return np.nan
            s = str(val).lower()
            
            # Match actual patterns
            if 'less than 5' in s or '5 hours' in s and 'less' in s:
                return 0  # Poor sleep
            if '5-6' in s:
                return 1  # Suboptimal
            if '7-8' in s:
                return 2  # Optimal
            if 'more than 8' in s or '8 hours' in s and 'more' in s:
                return 3  # Excessive
            
            return np.nan
        
        df['sleep_duration'] = df[sleep_col].apply(parse_sleep)
        n_valid = df['sleep_duration'].notna().sum()
        print(f"    Sleep duration: {n_valid}/{len(df)} valid ({100*n_valid/len(df):.1f}%)")
    else:
        df['sleep_duration'] = np.nan
        print("    ⚠️ Sleep column not found")
    
    # 4. Camp Belonging
    belong_col = find_matching_column(df, ['belong to the place', 'feel that i belong'])
    if belong_col:
        def parse_belonging(val):
            if pd.isna(val):
                return np.nan
            s = str(val).lower()
            if 'strongly disagree' in s:
                return 1
            if 'disagree' in s and 'strongly' not in s:
                return 2
            if 'neutral' in s or 'neither' in s:
                return 3
            if 'strongly agree' in s:
                return 5
            if 'agree' in s and 'strongly' not in s:
                return 4
            return np.nan
        df['camp_belonging'] = df[belong_col].apply(parse_belonging)
    else:
        df['camp_belonging'] = np.nan
    
    # 5. Pre-displacement Trauma Count (FIXED)
    trauma_col = find_matching_column(df, ['before coming to bangladesh', 'experience any of the following'])
    
    if trauma_col:
        def count_traumas(val):
            """
            FIXED: Handle multi-select column correctly
            Single column with multiple trauma types in one string
            """
            if pd.isna(val):
                return 0
            
            s = str(val).lower()
            
            # Check for "none" responses
            if 'none of these' in s or 'never in myanmar' in s:
                return 0
            if 'prefer not to answer' in s:
                return np.nan
            
            # Count trauma indicators
            count = 0
            trauma_indicators = [
                'witnessed killing',
                'family members killed',
                'family members disappeared',
                'home or property destroyed',
                'forced labor',
                'arbitrary detention',
                'torture or severe beatings',
                'sexual violence',
                'denied emergency medical',
                'children prevented from attending school'
            ]
            
            for indicator in trauma_indicators:
                if indicator in s:
                    count += 1
            
            return count
        
        df['pre_displacement_trauma_count'] = df[trauma_col].apply(count_traumas)
        trauma_mean = df['pre_displacement_trauma_count'].mean()
        trauma_range = [df['pre_displacement_trauma_count'].min(), df['pre_displacement_trauma_count'].max()]
        print(f"    Trauma count: mean={trauma_mean:.2f}, range={trauma_range}")
    else:
        df['pre_displacement_trauma_count'] = 0
        print("    ⚠️ Pre-displacement trauma column not found")
    
    # 6. Religiosity (FIXED)
    belief_col = find_matching_column(df, ['religious beliefs make you mentally strong'])
    self_desc_col = find_matching_column(df, ['how would you describe yourself'])
    
    if belief_col:
        def parse_religious_strength(val):
            if pd.isna(val):
                return np.nan
            s = str(val).lower()
            
            if 'always' in s or ('yes' in s and 'always' in s):
                return 3
            if 'sometimes' in s:
                return 2
            if 'rarely' in s:
                return 1
            if 'not at all' in s or ('no' in s and 'not at all' in s):
                return 0
            if 'not sure' in s or 'uncertain' in s:
                return np.nan
            
            return np.nan
        
        df['religiosity'] = df[belief_col].apply(parse_religious_strength)
        n_valid = df['religiosity'].notna().sum()
        print(f"    Religiosity (beliefs): {n_valid}/{len(df)} valid ({100*n_valid/len(df):.1f}%)")
        
    elif self_desc_col:
        def parse_self_religiosity(val):
            if pd.isna(val):
                return np.nan
            s = str(val).lower()
            
            if 'very religious' in s or 'practicing' in s:
                return 3
            if 'religious' in s and 'very' not in s and 'not' not in s and 'somewhat' not in s:
                return 2
            if 'somewhat religious' in s or 'moderately' in s:
                return 1
            if 'not' in s or 'non-practising' in s or 'secular' in s or 'atheist' in s:
                return 0
            
            return np.nan
        
        df['religiosity'] = df[self_desc_col].apply(parse_self_religiosity)
        n_valid = df['religiosity'].notna().sum()
        print(f"    Religiosity (self-desc): {n_valid}/{len(df)} valid ({100*n_valid/len(df):.1f}%)")
    else:
        df['religiosity'] = np.nan
        print("    ⚠️ Religiosity columns not found")
    
    return df


# ==============================================================================
# 6. VALIDATION FUNCTIONS
# ==============================================================================
def validate_new_features(df: pd.DataFrame, name: str) -> None:
    """Validate that new features were created correctly"""
    print(f"\n[NEW FEATURES VALIDATION - {name}]")
    
    features_to_check = ['relationship_quality', 'forced_intimate_acts', 'sleep_duration', 
                         'camp_belonging', 'pre_displacement_trauma_count', 'religiosity']
    
    for feat in features_to_check:
        if feat in df.columns:
            n_valid = df[feat].notna().sum()
            n_total = len(df)
            pct = 100 * n_valid / n_total
            
            print(f"  {feat}:")
            print(f"    Valid: {n_valid}/{n_total} ({pct:.1f}%)")
            
            if n_valid > 0:
                print(f"    Range: [{df[feat].min():.0f}, {df[feat].max():.0f}]")
                print(f"    Mean: {df[feat].mean():.2f}")
                
                # Specific validation
                if feat == 'sleep_duration' and pct < 90:
                    print(f"    ⚠️ WARNING: Expected >90% coverage")
                if feat == 'religiosity' and pct < 90:
                    print(f"    ⚠️ WARNING: Expected >90% coverage")
                if feat == 'pre_displacement_trauma_count' and df[feat].mean() < 1:
                    print(f"    ⚠️ WARNING: Mean seems too low")
            else:
                print(f"    ❌ ERROR: All values are NaN!")


def check_text_artifacts(df: pd.DataFrame, name: str) -> None:
    """Check for trailing commas/spaces in text columns"""
    print(f"\n[TEXT ARTIFACTS CHECK - {name}]")
    
    issues_found = False
    for col in df.columns[:30]:  # Check first 30 columns
        if df[col].dtype == 'object':
            trailing_comma = df[col].astype(str).str.endswith(',').sum()
            has_trailing_space = (df[col].astype(str) != df[col].astype(str).str.rstrip()).sum()
            
            if trailing_comma > 0 or has_trailing_space > 0:
                issues_found = True
                print(f"  {col}:")
                if trailing_comma > 0:
                    print(f"    - {trailing_comma} values end with comma")
                if has_trailing_space > 0:
                    print(f"    - {has_trailing_space} values have trailing spaces")
    
    if not issues_found:
        print("  ✓ No trailing comma/space issues found")


def verify_conditional_logic(df: pd.DataFrame, name: str) -> None:
    """Verify conditional skip logic was handled correctly"""
    print(f"\n[CONDITIONAL LOGIC VERIFICATION - {name}]")
    
    no_dv_12m = (df['dv_12months'] == 0).sum()
    print(f"  Participants with dv_12months=0: {no_dv_12m}")
    
    if no_dv_12m > 0:
        no_dv_6m_filled = (df.loc[df['dv_12months']==0, 'dv_6months'] == 0).sum()
        no_dv_6m_nan = df.loc[df['dv_12months']==0, 'dv_6months'].isna().sum()
        print(f"  Of these, dv_6months=0 (filled): {no_dv_6m_filled}")
        print(f"  Of these, dv_6months=NaN: {no_dv_6m_nan}")
        
        if no_dv_6m_filled == no_dv_12m:
            print(f"    ✓ All conditional NaN values correctly filled")
        else:
            print(f"    ⚠️ WARNING: Not all conditional values filled!")
        
        # Check inconsistencies
        inconsistent_6m = ((df['dv_12months'] == 0) & (df['dv_6months'] == 1)).sum()
        inconsistent_3m = ((df['dv_12months'] == 0) & (df['dv_3months'] == 1)).sum()
        
        if inconsistent_6m > 0:
            print(f"    ❌ DATA ERROR: {inconsistent_6m} rows have dv_12months=0 but dv_6months=1")
        if inconsistent_3m > 0:
            print(f"    ❌ DATA ERROR: {inconsistent_3m} rows have dv_12months=0 but dv_3months=1")


# ==============================================================================
# 7. MAIN PREPROCESSING PIPELINE
# ==============================================================================
def run_preprocessing(
    women_path: str = "For_women_Rohingya_DV_-_all_versions_-_labels_-_2025-12-23-06-11-26.xlsx",
    children_path: str = "For_children_Rohingya_Dv_-_all_versions_-_labels_-_2025-12-23-06-10-51.xlsx",
    outdir: str = "output/wave2",
    strict_scoring: bool = True,
    max_missing_items: int = 1
):
    """
    Main preprocessing pipeline for Wave 2 data (CORRECTED v6)
    """
    cleaner = Wave2DataCleaner()
    
    Path(outdir).mkdir(parents=True, exist_ok=True)
    Path(f'{outdir}/logs').mkdir(exist_ok=True)
    
    print("="*80)
    print("WAVE 2 PREPROCESSING PIPELINE (v6 - ALL BUGS FIXED)")
    print("="*80)
    print(f"Run time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Scoring mode: {'STRICT' if strict_scoring else 'TOLERANT'}\n")
    
    # --- LOAD DATA ---
    print("[STEP 1] Loading Wave 2 datasets...")
    
    try:
        women_df = pd.read_excel(women_path, engine='openpyxl')
        children_df = pd.read_excel(children_path, engine='openpyxl')
        print(f"  ✓ Women loaded: {len(women_df)} rows, {len(women_df.columns)} columns")
        print(f"  ✓ Children loaded: {len(children_df)} rows, {len(children_df.columns)} columns")
    except FileNotFoundError as e:
        print(f"  ❌ ERROR: {e}")
        return None, None
    
    # --- CLEAN DATA ---
    print("\n[STEP 2] Cleaning data...")
    
    women_df = cleaner.standardize_column_names(women_df)
    women_df = cleaner.clean_all_text_cells(women_df)
    
    children_df = cleaner.standardize_column_names(children_df)
    children_df = cleaner.clean_all_text_cells(children_df)
    
    women_df = women_df.dropna(axis=1, how='all')
    children_df = children_df.dropna(axis=1, how='all')
    
    print("  ✓ Column names and text values cleaned")
    
    # --- CLINICAL SCORING ---
    print("\n[STEP 3] Calculating clinical scores...")
    
    missing_allowed = 0 if strict_scoring else max_missing_items
    
    # Women
    print("\n  Women:")
    women_df, phq_items_w = convert_scale_items(women_df, PHQ9_COLUMN_IDENTIFIERS, 
                                                 normalize_likert_0_3, LIKERT_0_3_MAP, 'PHQ-9')
    women_df, gad_items_w = convert_scale_items(women_df, GAD7_COLUMN_IDENTIFIERS, 
                                                 normalize_likert_0_3, LIKERT_0_3_MAP, 'GAD-7')
    women_df, pcl_items_w = convert_scale_items(women_df, PCL5_COLUMN_IDENTIFIERS, 
                                                 normalize_likert_0_4, LIKERT_0_4_MAP, 'PCL-5')
    
    print(f"    PHQ-9: {len(phq_items_w)}/9 items")
    print(f"    GAD-7: {len(gad_items_w)}/7 items")
    print(f"    PCL-5: {len(pcl_items_w)}/20 items")
    
    # Children
    print("\n  Children:")
    children_df, phq_items_c = convert_scale_items(children_df, PHQ9_COLUMN_IDENTIFIERS, 
                                                    normalize_likert_0_3, LIKERT_0_3_MAP, 'PHQ-9')
    children_df, gad_items_c = convert_scale_items(children_df, GAD7_COLUMN_IDENTIFIERS, 
                                                    normalize_likert_0_3, LIKERT_0_3_MAP, 'GAD-7')
    children_df, pcl_items_c = convert_scale_items(children_df, PCL5_COLUMN_IDENTIFIERS, 
                                                    normalize_likert_0_4, LIKERT_0_4_MAP, 'PCL-5')
    
    print(f"    PHQ-9: {len(phq_items_c)}/9 items")
    print(f"    GAD-7: {len(gad_items_c)}/7 items")
    print(f"    PCL-5: {len(pcl_items_c)}/20 items")
    
    # Calculate totals
    women_df = calculate_scale_total(women_df, phq_items_w, (0, 27), 'phq9_total', 9, missing_allowed)
    women_df = calculate_scale_total(women_df, gad_items_w, (0, 21), 'gad7_total', 7, missing_allowed)
    women_df = calculate_scale_total(women_df, pcl_items_w, (0, 80), 'pcl5_total', 20, missing_allowed)
    
    children_df = calculate_scale_total(children_df, phq_items_c, (0, 27), 'phq9_total', 9, missing_allowed)
    children_df = calculate_scale_total(children_df, gad_items_c, (0, 21), 'gad7_total', 7, missing_allowed)
    children_df = calculate_scale_total(children_df, pcl_items_c, (0, 80), 'pcl5_total', 20, missing_allowed)
    
    # Create outcomes
    women_df = create_binary_outcomes(women_df)
    women_df = create_severity_categories(women_df)
    children_df = create_binary_outcomes(children_df)
    children_df = create_severity_categories(children_df)
    
    print("\n  ✓ Clinical scores and outcomes calculated")
    
    # --- BASE FEATURES ---
    print("\n[STEP 4] Creating BASE features (Wave 1 match)...")
    
    women_df = create_base_temporal_features(women_df)
    women_df = create_base_dv_type_features(women_df)
    women_df = create_base_frequency_feature(women_df)
    women_df = create_base_perpetrator_features(women_df)
    women_df = create_base_helpseeking_features(women_df)
    
    children_df = create_base_temporal_features(children_df)
    children_df = create_base_dv_type_features(children_df)
    children_df = create_base_frequency_feature(children_df)
    children_df = create_base_perpetrator_features(children_df)
    children_df = create_base_helpseeking_features(children_df)
    
    # Demographics - Women
    dur_col = find_matching_column(women_df, ['Duration of Stay'])
    if dur_col:
        women_df['duration_stay_months'] = pd.to_numeric(women_df[dur_col], errors='coerce')
    else:
        women_df['duration_stay_months'] = np.nan
    
    hh_col = find_matching_column(women_df, ['Household Size'])
    if hh_col:
        women_df['Household Size'] = pd.to_numeric(women_df[hh_col], errors='coerce')
    
    age_col_w = find_matching_column(women_df, ['Age'])
    if age_col_w and age_col_w != 'Age':
        women_df['Age'] = pd.to_numeric(women_df[age_col_w], errors='coerce')
    
    # Demographics - Children
    gen_col = find_matching_column(children_df, ['Gender'])
    if gen_col:
        children_df['gender_numeric'] = children_df[gen_col].apply(
            lambda x: 1 if pd.notna(x) and 'male' in str(x).lower() and 'female' not in str(x).lower() else 
                      (0 if pd.notna(x) else np.nan)
        )
    
    age_col_c = find_matching_column(children_df, ['Age'])
    if age_col_c and age_col_c != 'Age':
        children_df['Age'] = pd.to_numeric(children_df[age_col_c], errors='coerce')
    
    print("  ✓ Base features created")
    
    # --- NEW WAVE 2 FEATURES ---
    print("\n[STEP 5] Creating NEW Wave 2 strategic features (FIXED)...")
    women_df = create_new_wave2_features(women_df, is_women=True)
    children_df = create_new_wave2_features(children_df, is_women=False)
    print("  ✓ New strategic features created")
    
    # --- VALIDATE NEW FEATURES ---
    validate_new_features(women_df, 'Women')
    validate_new_features(children_df, 'Children')
    
    # --- CONDITIONAL MISSING VALUES ---
    print("\n[STEP 6] Handling conditional missing values...")
    
    for df, name in [(women_df, 'Women'), (children_df, 'Children')]:
        mask_no_dv = df['dv_12months'] == 0
        fixed = []
        
        for col in ['dv_6months', 'dv_3months', 'sought_help']:
            if col in df.columns:
                before = df[col].isna().sum()
                df.loc[mask_no_dv, col] = df.loc[mask_no_dv, col].fillna(0)
                after = df[col].isna().sum()
                if before > after:
                    fixed.append(f"{col}:{before-after}")
        
        if fixed:
            print(f"  {name}: Filled {', '.join(fixed)} conditional NaNs with 0")
    
    print("  ✓ Conditional missing values handled")
    
    # --- VERIFY CONDITIONAL LOGIC ---
    verify_conditional_logic(women_df, 'Women')
    verify_conditional_logic(children_df, 'Children')
    
    # --- SAVE DATASETS ---
    print("\n[STEP 7] Saving processed datasets...")
    
    women_df.to_csv(f'{outdir}/women_wave2_cleaned_scored.csv', index=False)
    children_df.to_csv(f'{outdir}/children_wave2_cleaned_scored.csv', index=False)
    
    # ML-ready datasets
    outcome_vars = ['depression', 'anxiety', 'ptsd', 'any_mh_condition']
    score_vars = ['phq9_total', 'gad7_total', 'pcl5_total']
    
    # Wave 1 Features Only (FOR VALIDATION)
    women_ml_cols = [c for c in WAVE1_FEATURES_WOMEN if c in women_df.columns] + outcome_vars + score_vars
    children_ml_cols = [c for c in WAVE1_FEATURES_CHILDREN if c in children_df.columns] + outcome_vars + score_vars
    
    women_ml = women_df[women_ml_cols].copy()
    children_ml = children_df[children_ml_cols].copy()
    
    women_ml.to_csv(f'{outdir}/women_wave2_ml_ready.csv', index=False)
    children_ml.to_csv(f'{outdir}/children_wave2_ml_ready.csv', index=False)
    
    # Wave 1 + New Features (FOR ENHANCEMENT)
    new_features_women = [f for f in NEW_WAVE2_FEATURES if f in women_df.columns]
    new_features_children = [f for f in NEW_WAVE2_FEATURES if f in children_df.columns and f != 'relationship_quality']
    
    women_enhanced_cols = women_ml_cols + new_features_women
    children_enhanced_cols = children_ml_cols + new_features_children
    
    women_enhanced = women_df[[c for c in women_enhanced_cols if c in women_df.columns]].copy()
    children_enhanced = children_df[[c for c in children_enhanced_cols if c in children_df.columns]].copy()
    
    women_enhanced.to_csv(f'{outdir}/women_wave2_ml_enhanced.csv', index=False)
    children_enhanced.to_csv(f'{outdir}/children_wave2_ml_enhanced.csv', index=False)
    
    print("  ✓ Datasets saved:")
    print(f"    - women_wave2_cleaned_scored.csv (full)")
    print(f"    - children_wave2_cleaned_scored.csv (full)")
    print(f"    - women_wave2_ml_ready.csv ({len(women_ml_cols)} cols) - FOR VALIDATION")
    print(f"    - children_wave2_ml_ready.csv ({len(children_ml_cols)} cols) - FOR VALIDATION")
    print(f"    - women_wave2_ml_enhanced.csv ({len(women_enhanced_cols)} cols) - FOR ENHANCEMENT")
    print(f"    - children_wave2_ml_enhanced.csv ({len(children_enhanced_cols)} cols) - FOR ENHANCEMENT")
    
    # --- CHECK TEXT ARTIFACTS ---
    check_text_artifacts(women_df, 'Women')
    check_text_artifacts(children_df, 'Children')
    
    cleaner.save_edits_log(f'{outdir}/logs/edits_log.csv')
    
    # --- SUMMARY ---
    print("\n" + "="*80)
    print("PREPROCESSING SUMMARY")
    print("="*80)
    
    print("\n[CLINICAL SCORES]")
    for df, name in [(women_df, 'Women'), (children_df, 'Children')]:
        valid = df['phq9_total'].notna().sum()
        total = len(df)
        print(f"  {name}: {valid}/{total} ({100*valid/total:.1f}%) with complete clinical scores")
        if valid > 0:
            print(f"    PHQ-9 mean: {df['phq9_total'].mean():.2f}")
            print(f"    GAD-7 mean: {df['gad7_total'].mean():.2f}")
            print(f"    PCL-5 mean: {df['pcl5_total'].mean():.2f}")
    
    print("\n[MENTAL HEALTH PREVALENCE]")
    for df, name in [(women_df, 'Women'), (children_df, 'Children')]:
        n = df['depression'].notna().sum()
        print(f"  {name} (n={n}):")
        print(f"    Depression: {df['depression'].mean()*100:.1f}%")
        print(f"    Anxiety: {df['anxiety'].mean()*100:.1f}%")
        print(f"    PTSD: {df['ptsd'].mean()*100:.1f}%")
        print(f"    Any MH: {df['any_mh_condition'].mean()*100:.1f}%")
    
    print("\n[DV EXPOSURE]")
    for df, name in [(women_df, 'Women'), (children_df, 'Children')]:
        print(f"  {name}:")
        print(f"    DV 12 months: {df['dv_12months'].mean()*100:.1f}%")
        print(f"    DV 6 months: {df['dv_6months'].mean()*100:.1f}%")
        print(f"    DV 3 months: {df['dv_3months'].mean()*100:.1f}%")
    
    print("\n" + "="*80)
    print("v6 PREPROCESSING COMPLETE - ALL BUGS FIXED!")
    print("="*80)
    
    return women_df, children_df


# ==============================================================================
# 8. COMMAND LINE INTERFACE
# ==============================================================================
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Wave 2 Data Preprocessing (v6 CORRECTED)')
    parser.add_argument('--women', type=str, 
                        default="Dataset/For_women_Rohingya_DV_-_all_versions_-_labels_-_2025-12-23-06-11-26.xlsx",
                        help='Path to women Excel file')
    parser.add_argument('--children', type=str,
                        default="Dataset/For_children_Rohingya_Dv_-_all_versions_-_labels_-_2025-12-23-06-10-51.xlsx",
                        help='Path to children Excel file')
    parser.add_argument('--outdir', type=str, default='output/wave2',
                        help='Output directory')
    parser.add_argument('--tolerant', action='store_true',
                        help='Use tolerant scoring (allow 1 missing item per scale)')
    parser.add_argument('--max-missing', type=int, default=1,
                        help='Max missing items allowed in tolerant mode')
    
    args = parser.parse_args()
    
    women_df, children_df = run_preprocessing(
        women_path=args.women,
        children_path=args.children,
        outdir=args.outdir,
        strict_scoring=not args.tolerant,
        max_missing_items=args.max_missing
    )