import pandas as pd

w1 = pd.read_csv('output/children_wave1_ml_ready.csv')
w2 = pd.read_csv('output/wave2/children_wave2_ml_ready.csv')

print(f"Match: {set(w1.columns) == set(w2.columns)}")