import pandas as pd

wave1_women = pd.read_csv('output/women_cleaned_scored.csv')
wave2_women = pd.read_csv('output/wave2/women_wave2_cleaned_scored.csv')

print("WAVE 1 COLUMNS (18 base features):")
print([c for c in wave1_women.columns if c in [
    'dv_12months', 'dv_6months', 'dv_3months',
    'dv_physical', 'dv_emotional', 'dv_sexual', 'dv_economic',
    'dv_frequency', 'perp_intimate_partner', 'perp_parent', 
    'perp_inlaw', 'perp_other', 'sought_help', 
    'help_barrier_stigma', 'help_barrier_fear',
    'Age', 'Household Size', 'duration_stay_months'
]])

print("\nWAVE 2 COLUMNS (same features):")
print([c for c in wave2_women.columns if c in [
    'dv_12months', 'dv_6months', 'dv_3months',
    'dv_physical', 'dv_emotional', 'dv_sexual', 'dv_economic',
    'dv_frequency', 'perp_intimate_partner', 'perp_parent', 
    'perp_inlaw', 'perp_other', 'sought_help', 
    'help_barrier_stigma', 'help_barrier_fear',
    'Age', 'Household Size', 'duration_stay_months'
]])

print("\nMISSING FROM WAVE 2:", 
      set(wave1_women.columns) - set(wave2_women.columns))