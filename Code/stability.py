import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr
from pathlib import Path

print("="*80)
print("GENERATING NEW TEMPORAL STABILITY SCATTER PLOT")
print("="*80)

# 1. Load Wave 1 Consensus
w1_women = pd.read_csv('output/shap/tables/feature_importance_comparison_women.csv')
w1_children = pd.read_csv('output/shap/tables/feature_importance_comparison_children.csv')

# 2. Load Wave 2 Consensus
w2_women = pd.read_csv('output/wave2_validation/shap/wave2_consensus_women.csv')
w2_children = pd.read_csv('output/wave2_validation/shap/wave2_consensus_children.csv')

# 3. Merge on Feature Name
merged_women = pd.merge(w1_women[['Feature', 'Mean_Importance']], 
                        w2_women[['Feature', 'Mean_Importance']], 
                        on='Feature', suffixes=('_w1', '_w2'))

merged_children = pd.merge(w1_children[['Feature', 'Mean_Importance']], 
                           w2_children[['Feature', 'Mean_Importance']], 
                           on='Feature', suffixes=('_w1', '_w2'))

# 4. Calculate New Spearman Correlations
corr_women, p_w = spearmanr(merged_women['Mean_Importance_w1'], merged_women['Mean_Importance_w2'])
corr_children, p_c = spearmanr(merged_children['Mean_Importance_w1'], merged_children['Mean_Importance_w2'])

print(f"New Women Correlation: r = {corr_women:.3f} (p={p_w:.3e})")
print(f"New Children Correlation: r = {corr_children:.3f} (p={p_c:.3e})")

# 5. Plotting
sns.set_style("whitegrid")
fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=300)

# Plot Women
axes[0].scatter(merged_women['Mean_Importance_w1'], merged_women['Mean_Importance_w2'], 
                color='#2E86AB', alpha=0.8, s=80, edgecolor='black')
axes[0].plot([-0.05, 1.05], [-0.05, 1.05], 'k--', alpha=0.5, label='Perfect Agreement (y=x)')
axes[0].set_xlabel('Wave 1 Consensus Importance Score', fontsize=12, fontweight='bold')
axes[0].set_ylabel('Wave 2 Consensus Importance Score', fontsize=12, fontweight='bold')
axes[0].set_title(f'Women (n=18 features)\nSpearman ρ = {corr_women:.3f}', fontsize=14, fontweight='bold')
axes[0].set_xlim(-0.05, 1.05)
axes[0].set_ylim(-0.05, 1.05)
axes[0].legend()

# Plot Children
axes[1].scatter(merged_children['Mean_Importance_w1'], merged_children['Mean_Importance_w2'], 
                color='#A23B72', alpha=0.8, s=80, edgecolor='black')
axes[1].plot([-0.05, 1.05], [-0.05, 1.05], 'k--', alpha=0.5, label='Perfect Agreement (y=x)')
axes[1].set_xlabel('Wave 1 Consensus Importance Score', fontsize=12, fontweight='bold')
axes[1].set_ylabel('Wave 2 Consensus Importance Score', fontsize=12, fontweight='bold')
axes[1].set_title(f'Children (n=17 features)\nSpearman ρ = {corr_children:.3f}', fontsize=14, fontweight='bold')
axes[1].set_xlim(-0.05, 1.05)
axes[1].set_ylim(-0.05, 1.05)
axes[1].legend()

plt.suptitle('Temporal Stability of Feature Importance: Wave 1 vs Wave 2', fontsize=16, fontweight='bold', y=1.05)
plt.tight_layout()

# 6. Save Plot
Path('output/wave2_validation/figures').mkdir(parents=True, exist_ok=True)
out_path = 'output/wave2_validation/figures/temporal_stability_consensus.png'
plt.savefig(out_path, dpi=300, bbox_inches='tight')
print(f"✓ Saved correctly formatted plot to: {out_path}")
print("="*80)

'''
================================================================================
GENERATING NEW TEMPORAL STABILITY SCATTER PLOT
================================================================================
New Women Correlation: r = 0.940 (p=6.859e-09)
New Children Correlation: r = 0.885 (p=2.389e-06)
✓ Saved correctly formatted plot to: output/wave2_validation/figures/temporal_stability_consensus.png
================================================================================
'''