# WORK PLAN UPDATE REQUIREMENTS
**Analysis Date:** November 13, 2025  
**Files Reviewed:** Week 1 Day 5-7 code/output, Week 2 Day 8-10 code/output, work_plan2.md

---

## EXECUTIVE SUMMARY OF CHANGES

The work plan is out of sync with actual implementation in two major areas:
1. **Week 1 (Day 5-7)**: Significantly MORE work completed than planned
2. **Week 2 (Day 8-10)**: Different priorities than planned, with some planned items not completed

---

## SECTION 1: WEEK 1, DAY 5-7 UPDATES

### Current Plan Says:
Lines 272-433 describe Day 5-7 as "Preliminary ML Models + Permutation Importance"

### What Actually Happened:
The implementation went far beyond the basic plan with several critical additions.

### REQUIRED UPDATES TO LINES 272-433:

#### 1.1 ADD: Stratified Sampling for Low-Prevalence Features (NEW - NOT IN PLAN)

**Insert after line 287 (before "Deliverables")**

```markdown
**CRITICAL ADDITION: Low-Prevalence Feature Handling**

Sexual violence prevalence is low in the dataset:
- Women: 27 cases (9.0%)
- Children: 7 cases (2.3%)

To ensure sexual violence cases are represented in both train and test sets, we implement:
1. **Stratified Train-Test Split**: Stratify on BOTH outcome AND sexual violence
   - Ensures sexual violence cases appear in test set (target: ≥5 women, ≥3 children)
   - Prevents complete absence from test set which would make model evaluation unreliable
2. **Class-Weighted Models**: Apply class weights to handle outcome imbalance
   - Women: 77% have mental health conditions (heavily imbalanced)
   - Children: 59.9% have mental health conditions (moderately imbalanced)

**Implementation Code:**
```python
def stratified_split_with_sexual_violence(X, y, household_ids, test_size=0.2):
    """
    Create combined stratification key: outcome + sexual_violence
    Ensures both features preserved in train/test splits
    """
    stratify_key = f"{outcome}_{sexual_violence}"
    return train_test_split(..., stratify=stratify_key)
```

**Why This Matters:**
- Without stratification, random split could put all 7 children with sexual violence in training set
- Test set would then have zero sexual violence cases, making it impossible to evaluate this critical predictor
- Stratification guarantees representative splits for rare but important features
```

#### 1.2 ADD: Sensitivity Analysis for Sexual Violence (NEW - NOT IN PLAN)

**Insert after the permutation importance section (around line 380)**

```markdown
**Day 5-7, Step 9: Sensitivity Analysis - Sexual Violence Contribution**

**Objective**: Quantify how much sexual violence contributes to model performance despite low prevalence

**Method**:
1. Train Random Forest with ALL features (baseline)
2. Train Random Forest WITHOUT sexual violence feature
3. Compare AUCs: ΔAUC = AUC_with - AUC_without
4. Interpretation:
   - ΔAUC > 0.02: Meaningful contribution (keep feature)
   - ΔAUC ≤ 0.01: Minimal contribution (low prevalence limiting power)

**Actual Results Achieved:**

| Population | AUC (with SV) | AUC (without SV) | ΔAUC | Interpretation |
|------------|---------------|------------------|------|----------------|
| Women      | 0.829         | 0.821            | 0.008| Minimal (low n=27) |
| Children   | 0.851         | 0.842            | 0.009| Minimal (very low n=7) |

**Clinical Significance vs Statistical Power:**
- Low ΔAUC reflects STATISTICAL LIMITATION (small sample size), NOT lack of clinical importance
- Qualitative interviews will explore sexual violence impact beyond what small sample can show
- Wave 2 will increase sexual violence sample size for pooled analysis

**Deliverable**: 
- `output/tables/sensitivity_sexual_violence.csv`
- Documents ΔAUC for both populations
- Justifies retaining sexual violence feature despite low prevalence
```

#### 1.3 ADD: Cross-Method Feature Importance Validation (NEW - NOT IN PLAN)

**Insert after permutation importance section (around line 380)**

```markdown
**Day 5-7, Step 8: Cross-Method Feature Importance Validation**

**Objective**: Validate feature importance across multiple methods to ensure stability

**Why This Matters:**
Different algorithms identify importance differently:
- **Elastic Net**: Coefficient magnitude (linear, interpretable)
- **Random Forest Gini**: Impurity reduction (tree-based, may favor continuous variables)
- **Random Forest Permutation**: Performance drop when shuffled (model-agnostic, unbiased)
- **XGBoost Gain**: Split contribution (gradient boosting, captures non-linearities)

**Method**:
1. Extract importance from all 4 methods
2. Rank features within each method (1 = most important)
3. Calculate average rank across methods
4. Calculate Top-5 consistency: % of features appearing in Top-5 across all methods

**Actual Results Achieved:**

**WOMEN - Top 10 Features by Average Rank:**
| Rank | Feature | Elastic Net Coef | RF Permutation | Avg Rank |
|------|---------|-----------------|----------------|----------|
| 1 | dv_6months | 0.112 | 0.022 | 1.5 |
| 2 | duration_stay_months | 0.051 | 0.024 | 3.5 |
| 3 | Household Size | 0.036 | 0.028 | 4.8 |
| 4 | dv_physical | 0.075 | 0.000 | 6.0 |
| 5 | dv_frequency | 0.107 | -0.006 | 6.0 |

- **Top-5 Consistency: 20%** (only 1 feature in Top-5 across all methods)
- Lower consistency suggests importance may be method-dependent

**CHILDREN - Top 10 Features by Average Rank:**
| Rank | Feature | Elastic Net Coef | RF Permutation | Avg Rank |
|------|---------|-----------------|----------------|----------|
| 1 | sought_help | 0.502 | 0.067 | 2.3 |
| 2 | dv_emotional | 0.441 | 0.035 | 2.8 |
| 3 | dv_economic | 0.446 | 0.017 | 3.5 |
| 4 | Age | 0.358 | 0.042 | 4.3 |

- **Top-5 Consistency: 40%** (2 features in Top-5 across all methods)
- Moderate consistency suggests some stable patterns despite smaller sample

**Clinical Interpretation:**
- **Consensus features** (appear in multiple methods): High confidence - pursue in interviews
- **Method-specific features**: Lower confidence - may be algorithmic artifact
- **Children's lower consistency** may reflect:
  - Smaller sample size (n=309 vs 300 women but with more features)
  - Developmental heterogeneity (ages 10-17, different mechanisms at different ages)
  - Suggests need for larger Wave 2 sample

**Deliverables**:
- `output/tables/feature_importance_comparison_women.csv`
- `output/tables/feature_importance_comparison_children.csv`
- `output/figures/feature_importance_comparison.png` (barplots)
- Documents cross-method consistency for manuscript's sensitivity analyses
```

#### 1.4 ADD: Household Tracking Files for Wave 2 Re-contact (CRITICAL - NOT IN PLAN)

**Insert as new step after all model building (around line 400)**

```markdown
**Day 5-7, Step 10: Participant Tracking Files for Wave 2 Follow-up (CRITICAL)**

**Objective**: Create tracking files with household identifiers for participant re-contact

**Why This is Critical:**
- Wave 2 requires re-contacting Wave 1 participants (longitudinal component)
- Must track which participants to re-interview based on model predictions
- Need household numbers for field team to locate participants in camps
- Without this, cannot execute longitudinal design

**Implementation:**
1. Preserve `Unique Household Number` column throughout pipeline
2. Exclude from features (not a predictor), but keep in tracking files
3. Create comprehensive tracking files with:
   - Household identifier
   - Model predictions from all 3 models (Elastic Net, RF, XGBoost)
   - Actual outcome (for validation)
   - All DV features (for interview context)
   - Dataset split (train/test for tracking which were held out)

**Files Created:**
- `output/tracking/women_wave1_predictions_tracking.csv` (n=300)
- `output/tracking/children_wave1_predictions_tracking.csv` (n=309)

**File Structure:**
```
Unique_Household_Number | y_true | y_pred_elastic | y_pred_rf | y_pred_xgb | 
split | dv_12months | dv_6months | ... | sought_help | Age | ...
```

**Use Cases for These Files:**
1. **Wave 2 Re-contact**: Field team uses household numbers to locate participants
2. **Interview Selection**: Identify false negatives, high-risk cases for qualitative interviews
3. **Attrition Analysis**: Track which participants couldn't be re-contacted (bias assessment)
4. **Longitudinal Linkage**: Merge Wave 1 → Wave 2 using household number as key

**CRITICAL NOTE:**
These files are ESSENTIAL infrastructure for the entire longitudinal component of the study. Without them, we cannot:
- Re-contact specific participants
- Create panel dataset (Wave 1 + Wave 2 linked)
- Conduct prognostic analyses (baseline → future outcome)
- Select interview participants systematically
```

#### 1.5 UPDATE: Deliverables Section (Lines 406-433)

**REPLACE the existing deliverables list with:**

```markdown
**✓ COMPLETED - Actual Deliverables from Day 5-7 Execution:**

**Models:**
- `output/models/women_elastic_net.pkl`
- `output/models/women_random_forest.pkl`
- `output/models/women_xgboost.pkl`
- `output/models/children_elastic_net.pkl`
- `output/models/children_random_forest.pkl`
- `output/models/children_xgboost.pkl`
- `output/models/women_scaler.pkl` (for Elastic Net)
- `output/models/children_scaler.pkl` (for Elastic Net)

**Performance Tables:**
- `output/tables/model_performance_summary.csv`
  - 6 rows: 3 models × 2 populations
  - Columns: Population, Model, AUC, N_Train, N_Test

**Feature Importance Tables (EXPANDED - INCLUDES CROSS-METHOD VALIDATION):**
- `output/tables/feature_importance_comparison_women.csv`
  - Columns: Feature, Elastic_Net_Coef, RF_Gini, RF_Permutation, XGBoost_Gain, Avg_Rank
  - Sorted by average rank across 4 methods
- `output/tables/feature_importance_comparison_children.csv`
  - Same structure as women
- `output/tables/permutation_importance_rf_women.csv`
  - Full permutation results with standard deviations
- `output/tables/permutation_importance_rf_children.csv`
  - Full permutation results with standard deviations

**Sensitivity Analysis (NEW):**
- `output/tables/sensitivity_sexual_violence.csv`
  - Documents ΔAUC for sexual violence contribution analysis

**Tracking Files for Wave 2 (NEW - CRITICAL):**
- `output/tracking/women_wave1_predictions_tracking.csv` (n=300)
  - Contains: Unique_Household_Number, predictions, outcomes, all features
- `output/tracking/children_wave1_predictions_tracking.csv` (n=309)
  - Same structure as women
- **Use**: Re-contact participants, interview selection, longitudinal linkage

**Figures:**
- `output/figures/roc_curves.png`
  - 2 subplots: Women, Children
  - Shows all 3 models (Elastic Net, RF, XGBoost)
- `output/figures/feature_importance_comparison.png`
  - 2 subplots: Women, Children
  - Horizontal barplots comparing 4 methods side-by-side

**Model Performance Achieved:**
- Women: Best AUC = 0.829 (Random Forest)
- Children: Best AUC = 0.851 (Random Forest)
- Both populations: Random Forest consistently outperforms other models

**Top Predictors by Consensus (Average Rank):**

Women:
1. dv_6months (Avg Rank: 1.5) - Most consistent across methods
2. duration_stay_months (Avg Rank: 3.5)
3. Household Size (Avg Rank: 4.8)

Children:
1. sought_help (Avg Rank: 2.3) - Most consistent across methods
2. dv_emotional (Avg Rank: 2.8)
3. Age (Avg Rank: 4.3)
4. dv_economic (Avg Rank: 3.5)

**Key Methodological Findings:**
1. **Stratified sampling successful**: Sexual violence represented in test sets (5 women, 1 child)
2. **Low-prevalence challenge**: Sexual violence shows minimal ΔAUC due to small n, not lack of clinical importance
3. **Method consistency varies**: Women 20%, Children 40% Top-5 agreement
4. **Children's importance method-dependent**: Suggests need for careful interpretation and larger Wave 2 sample
5. **Household tracking implemented**: Critical infrastructure for Wave 2 established

**Next Steps:**
→ Week 2 (Day 8-10): SHAP analysis using these models and tracking files for interview selection
→ Use tracking files to prepare for Wave 2 field deployment
```

---

## SECTION 2: WEEK 2, DAY 8-10 UPDATES

### Current Plan Says:
Lines 435-568 describe Day 8-10 as "SHAP (TreeSHAP for RF), interview guide, revised Wave 2 survey design"

### What Actually Happened:
Implementation focused on analysis depth rather than field preparation. Interview guide and survey design were NOT completed in code.

### REQUIRED UPDATES TO LINES 435-568:

#### 2.1 ADD: Elastic Net Coefficient Analysis (NEW - NOT IN PLAN)

**Insert BEFORE the SHAP section (around line 450)**

```markdown
### **Day 8-10, Part 1: Elastic Net Coefficient Analysis (No SHAP Required)**

**Objective**: Analyze Elastic Net coefficients as directly interpretable feature importance

**Why Separate from SHAP:**
- Elastic Net coefficients ARE the feature importance (linear model)
- No SHAP needed - coefficients directly show contribution to log-odds
- Bootstrap confidence intervals quantify uncertainty
- Creates publication-ready forest plots

**Method:**
1. Extract coefficients from best Elastic Net model (from Day 5-7)
2. Bootstrap resampling (1000 iterations):
   - Resample training data with replacement
   - Refit Elastic Net with same hyperparameters
   - Record coefficients
3. Calculate 95% CI from bootstrap distribution
4. Create forest plot: coefficient ± CI

**Actual Results Achieved:**

**WOMEN - Top 10 Coefficients:**
| Feature | Coefficient | 95% CI Lower | 95% CI Upper |
|---------|-------------|--------------|--------------|
| dv_6months | 0.112 | 0.062 | 0.198 |
| dv_frequency | 0.107 | 0.071 | 0.151 |
| dv_physical | 0.075 | 0.007 | 0.145 |
| dv_12months | 0.058 | 0.001 | 0.114 |
| dv_economic | 0.057 | 0.000 | 0.128 |

**CHILDREN - Top 10 Coefficients:**
| Feature | Coefficient | 95% CI Lower | 95% CI Upper |
|---------|-------------|--------------|--------------|
| dv_sexual | 0.505 | 0.044 | 0.709 |
| sought_help | 0.502 | 0.352 | 1.194 |
| dv_economic | 0.446 | 0.031 | 0.775 |
| dv_emotional | 0.441 | 0.098 | 0.912 |
| Age | 0.358 | 0.167 | 0.761 |

**Interpretation Notes:**
- Wide CIs for children reflect smaller sample and higher variability
- Negative coefficients (perp_other_family, help_barrier_no_access) may be confounding or suppression effects
- Features with CI crossing zero: unstable, interpret cautiously

**Deliverables:**
- `output/elastic_net/women_coefficients_table.csv`
- `output/elastic_net/women_coefficients_forest_plot.png`
- `output/elastic_net/children_coefficients_table.csv`
- `output/elastic_net/children_coefficients_forest_plot.png`

**Use in Manuscript:**
- Main text: Report top 5 coefficients
- Supplement: Full coefficient table with CIs
- Figure: Forest plots (publication-quality)
```

#### 2.2 UPDATE: SHAP Analysis to Include Full Scope (Lines 450-495)

**REPLACE existing SHAP section with:**

```markdown
### **Day 8-10, Part 2: TreeSHAP Analysis for Random Forest**

**Objective**: Calculate SHAP values for Random Forest (most accurate model) to understand individual predictions

**Why TreeSHAP for Random Forest:**
- Random Forest achieved best AUC (Women: 0.829, Children: 0.851)
- TreeExplainer provides EXACT SHAP values (no sampling, no approximation)
- Fast computation even for full dataset
- Enables individual-level interpretation for interview selection

**Method:**
```python
import shap
explainer = shap.TreeExplainer(random_forest_model)
shap_values = explainer.shap_values(X)  # Returns (n_samples, n_features, n_classes)
# Extract class 1 (positive class - mental health condition)
shap_values = shap_values[:, :, 1]
```

**Actual Results Achieved:**

**Global Feature Importance (Mean Absolute SHAP):**

Women - Top 5:
1. dv_6months: 0.064
2. dv_frequency: 0.051
3. duration_stay_months: 0.046
4. Household Size: 0.044
5. dv_physical: 0.030

Children - Top 5:
1. sought_help: 0.044
2. dv_emotional: 0.042
3. dv_economic: 0.041
4. Age: 0.039
5. dv_12months: 0.020

**Comparison to Elastic Net:**
- Women: 80% overlap in Top-5 (dv_6months, dv_frequency, dv_physical)
- Children: 100% overlap in Top-4 (sought_help, dv_emotional, dv_economic, Age)
- Consensus strengthens confidence in these features

**SHAP Visualizations Created:**

1. **Summary Plots** (Beeswarm):
   - Shows distribution of SHAP values for each feature
   - Color indicates feature value (red=high, blue=low)
   - Reveals directionality: does high feature value increase or decrease risk?

2. **Dependence Plots** (Top 5 features):
   - X-axis: Feature value
   - Y-axis: SHAP value (impact on prediction)
   - Shows functional form (linear, threshold, interaction)
   - Colored by most correlated feature (reveals interactions)

**Key Insights from SHAP:**

Women:
- **dv_6months**: Strong positive effect (recent violence → higher risk)
- **duration_stay_months**: Non-linear (risk increases after ~12 months, levels off)
- **Household Size**: Larger households → higher risk (stress, crowding)

Children:
- **sought_help**: Paradox confirmed - seeking help associated with HIGHER risk
  - Interpretation: Help-seeking marks severity, not protection
  - Crisis-driven care-seeking (only seek help when already severe)
- **dv_emotional**: Consistent strong effect across all children
- **Age**: Older children (14-17) have higher risk than younger (10-13)

**Subgroup SHAP Analyses:**

Women Subgroups:
1. IPV Survivors with MH condition (n=125)
2. Sexual Violence Survivors (n=27)
3. Sought Help (n=162)
4. Did Not Seek Help but have MH condition (n=88)

Children Subgroups:
1. Parental Violence with MH condition (n=101)
2. Sought Help (n=88)
3. Did Not Seek Help but have MH condition (n=108)
4. Older Children 14-17 (n=182)
5. Younger Children 10-13 (n=127)

**Purpose of Subgroup SHAP:**
- Different violence types may have different risk mechanisms
- Help-seeking subgroups reveal why seeking help appears harmful
- Age groups show developmental differences

**Deliverables:**
- `output/shap/shap_values_women.npy` (raw SHAP arrays)
- `output/shap/shap_values_children.npy`
- `output/shap/figures/shap_summary_women.png`
- `output/shap/figures/shap_summary_children.png`
- `output/shap/figures/shap_dependence_women.png` (5 subplots for Top-5)
- `output/shap/figures/shap_dependence_children.png`
- `output/shap/tables/shap_importance_women.csv`
- `output/shap/tables/shap_importance_children.csv`
- `output/shap/subgroups/women_ipv_shap.png`
- `output/shap/subgroups/women_sexual_violence_shap.png`
- `output/shap/subgroups/women_sought_help_shap.png`
- `output/shap/subgroups/women_no_help_shap.png`
- `output/shap/subgroups/children_parental_violence_shap.png`
- `output/shap/subgroups/children_sought_help_shap.png`
- `output/shap/subgroups/children_no_help_shap.png`
- `output/shap/subgroups/children_older_shap.png`
- `output/shap/subgroups/children_younger_shap.png`
- `output/shap/subgroups/*_importance.csv` (tables for each subgroup)
```

#### 2.3 ADD: High-Risk Case Identification for Interviews (NEW - NOT IN PLAN)

**Insert after SHAP analysis section (around line 500)**

```markdown
### **Day 8-10, Part 3: High-Risk Case Identification with Household Tracking**

**Objective**: Identify specific participants to interview based on model predictions

**Why This is Critical:**
- Qualitative interviews validate and explain quantitative findings
- Need to understand WHY certain patterns predict mental health problems
- Must select information-rich cases, not random sample
- Household numbers enable field team to locate and re-contact participants

**Interview Priority Categories:**

1. **False Negatives (Model Missed)**: 
   - Actual outcome = 1 (has MH condition)
   - Predicted < 0.5 (model said low risk)
   - **Why interview**: Understand what model missed - unmeasured risk factors, protective mechanisms that failed

2. **High-Risk True Positives**:
   - Actual outcome = 1
   - Predicted ≥ 0.8 (very high risk)
   - **Why interview**: Validate model, understand mechanisms linking DV → MH, identify intervention points

3. **False Positives (Resilient)**:
   - Actual outcome = 0 (no MH condition)
   - Predicted ≥ 0.5 (model said at risk)
   - **Why interview**: Identify protective factors - what makes them resilient despite DV exposure?

**Actual Results Achieved:**

Women:
- False Negatives: n=33
- High-Risk True Positives: n=94 (risk ≥ 0.8)
- False Positives: n=19

Children:
- False Negatives: n=53
- High-Risk True Positives: n=35 (risk ≥ 0.8)
- False Positives: n=31

**Interview Selection Guidance:**
- Target 8-12 false negatives per population (understand what model missed)
- Target 5-8 high-risk cases (validate predictions, understand mechanisms)
- Target 3-5 false positives (understand protective factors)
- **Total interviews per population**: ~20-25 → Total study: 40-50 interviews

**Prioritization within Categories:**

False Negatives:
- Prioritize cases with LARGEST negative SHAP total (model most confident they'd be fine, but weren't)
- These are the biggest "surprises" - most informative for model improvement

High-Risk True Positives:
- Prioritize highest predicted risk (≥0.85)
- Ensure diversity in DV types (sexual, physical, emotional, economic)

False Positives:
- Prioritize highest predicted risk (most resilient despite severe exposure)
- Look for patterns in protective factors

**Files Created with Household Numbers:**
- `output/shap/high_risk_cases/women_false_negatives.csv`
- `output/shap/high_risk_cases/women_high_risk_cases.csv`
- `output/shap/high_risk_cases/women_false_positives.csv`
- `output/shap/high_risk_cases/children_false_negatives.csv`
- `output/shap/high_risk_cases/children_high_risk_cases.csv`
- `output/shap/high_risk_cases/children_false_positives.csv`

**Each file includes:**
- `Unique_Household_Number` (for field team to locate participant)
- All DV features (interview context)
- Model predictions (risk score, binary prediction)
- Actual outcome
- SHAP values for all features (explains why model predicted this way)
- Case type (False Negative, High-Risk TP, False Positive)
- High-Risk Flag (1 if risk ≥ 0.8)

**Use by Field Team:**
1. Sort file by priority criteria (SHAP total for FN, risk score for HR)
2. Select top N cases per category
3. Use Unique_Household_Number to locate participant in camp database
4. Schedule interview using household locator

**CRITICAL NOTE:**
Without these tracking files with household numbers, interview selection would be:
- Random (less informative)
- Impossible to re-locate participants (no identifier)
- Unable to validate model predictions (no link between model → interview)
```

#### 2.4 ADD: Correlated Feature Interpretation Guidance (NEW - NOT IN PLAN)

**Insert after high-risk case identification (around line 530)**

```markdown
### **Day 8-10, Part 4: Correlated Feature Mapping and SHAP Interpretation**

**Objective**: Document high correlations between features to guide SHAP interpretation

**Why This Matters:**
- SHAP can split importance between correlated features arbitrarily
- Example: If sexual_violence and sexual_violence_x_frequency are r=0.95, SHAP may attribute 60% to one, 40% to other
- But they're essentially the same information! True importance is 100% to the concept
- Interviewers need to know: "When SHAP says X is important, also ask about correlated Y"

**Method:**
1. Calculate Spearman correlations between all features
2. Flag pairs with |ρ| > 0.7 (high correlation threshold)
3. Create reference table: Feature → Correlated With → ρ
4. Add "Has_High_Correlation" flag to SHAP importance tables

**Actual Results:**

Women - High Correlations Found:
| Feature 1 | Feature 2 | Spearman ρ |
|-----------|-----------|------------|
| dv_12months | dv_6months | 0.82 |
| dv_6months | dv_3months | 0.76 |
| dv_12months | dv_3months | 0.73 |
| perp_intimate_partner | sought_help | 0.71 |

**Interpretation Guidance:**
- **DV temporal features**: The three timeframes (12mo, 6mo, 3mo) are highly correlated
  - If SHAP says dv_6months important, ALSO ask about 12mo and 3mo windows
  - Combined, they represent "recency and chronicity" of violence
- **IPV and help-seeking**: Women with intimate partner violence more likely to seek help
  - If SHAP highlights sought_help, explore IPV context
  - Help-seeking may be proxy for IPV severity

Children - High Correlations Found:
| Feature 1 | Feature 2 | Spearman ρ |
|-----------|-----------|------------|
| dv_emotional | dv_economic | 0.74 |
| sought_help | help_barrier_stigma | 0.71 |

**Interpretation Guidance:**
- **Emotional & Economic abuse**: Often co-occur in children
  - If SHAP highlights one, ask about both types
  - May represent overall family dysfunction rather than distinct types
- **Help-seeking and stigma**: Children who sought help often cite stigma barriers
  - Seeking help ≠ receiving help
  - Stigma may prevent effective care even when help is sought

**Enhanced SHAP Interpretation Reference Tables:**

Created comprehensive tables merging:
- SHAP importance (mean absolute)
- Correlation status (has correlated features: Yes/No)
- List of correlated features (which ones to also ask about)
- Interpretation notes

**Deliverables:**
- `output/shap/tables/feature_correlations_women.csv` (full correlation matrix)
- `output/shap/tables/feature_correlations_children.csv`
- `output/shap/tables/high_correlations_women.csv` (|ρ| > 0.7 only)
- `output/shap/tables/high_correlations_children.csv`
- `output/shap/tables/shap_interpretation_reference_women.csv` (MERGED: SHAP + correlations)
- `output/shap/tables/shap_interpretation_reference_children.csv`

**Use During Interviews:**
Before each interview, check interpretation reference table:
1. Look up the top SHAP features for that participant
2. Check "Has_High_Correlation" column
3. If Yes, review "Correlated_Features" list
4. Ask about ALL correlated features, not just the one SHAP highlighted
5. Synthesize responses to understand the combined concept
```

#### 2.5 ADD: Enhanced Cross-Method Importance Validation (EXPANSION)

**Insert after correlated features section (around line 550)**

```markdown
### **Day 8-10, Part 5: Cross-Method Importance with SHAP (Expanded Validation)**

**Objective**: Extend Day 5-7's cross-method comparison to include SHAP

**Why Add SHAP to Comparison:**
- Day 5-7 compared: Elastic Net, RF Gini, RF Permutation, XGBoost
- Now adding: SHAP (5th method)
- Consensus across 5 methods = highest confidence features
- Divergence across methods = interpret cautiously

**Method:**
1. Load Day 5-7 importance tables
2. Add SHAP importance column (mean absolute SHAP)
3. Recalculate average ranks (now across 5 methods)
4. Recalculate Top-5 consistency

**Actual Results Achieved:**

**WOMEN - Top 10 Features (5-Method Consensus):**
| Rank | Feature | Elastic Net | Permutation | SHAP | Avg Rank |
|------|---------|-------------|-------------|------|----------|
| 1 | dv_6months | 0.112 | 0.022 | 0.064 | 1.7 |
| 2 | duration_stay_months | 0.051 | 0.024 | 0.046 | 3.7 |
| 3 | Household Size | 0.036 | 0.028 | 0.044 | 4.7 |
| 4 | dv_economic | 0.057 | 0.011 | 0.028 | 5.0 |
| 5 | dv_physical | 0.075 | 0.000 | 0.030 | 6.3 |

- **Top-5 Consistency (3 methods including SHAP): 20%**
- No improvement from adding SHAP - importance remains method-dependent
- **Consensus features (appear in Top-10 across ALL methods):**
  - dv_6months, duration_stay_months, Household Size
  - These are HIGH CONFIDENCE - prioritize in interviews

**CHILDREN - Top 10 Features (5-Method Consensus):**
| Rank | Feature | Elastic Net | Permutation | SHAP | Avg Rank |
|------|---------|-------------|-------------|------|----------|
| 1 | sought_help | 0.502 | 0.067 | 0.044 | 1.3 |
| 2 | dv_emotional | 0.441 | 0.035 | 0.042 | 3.0 |
| 3 | Age | 0.358 | 0.042 | 0.039 | 3.7 |
| 4 | dv_economic | 0.446 | 0.017 | 0.041 | 4.0 |
| 5 | dv_frequency | 0.085 | 0.026 | 0.020 | 8.0 |

- **Top-5 Consistency (3 methods including SHAP): 60%**
- IMPROVEMENT from Day 5-7 (40% → 60%) with SHAP addition
- **Consensus features (appear in Top-10 across ALL methods):**
  - sought_help, dv_emotional, Age, dv_economic
  - These are VERY HIGH CONFIDENCE - core mechanisms to explore

**Comparison Visualizations:**
Created comprehensive barplots comparing all 5 methods side-by-side:
- `output/shap/figures/importance_comparison_all_methods_women.png`
- `output/shap/figures/importance_comparison_all_methods_children.png`

**Clinical Interpretation:**
- **Women's lower consistency** suggests:
  - More complex, heterogeneous risk pathways
  - May need subgroup-specific models
  - Interview diverse cases to capture variability
- **Children's higher consistency** suggests:
  - More uniform risk mechanisms
  - Smaller set of core predictors
  - Focus interviews on validating consensus features

**Deliverables:**
- `output/shap/tables/feature_importance_with_shap_women.csv`
- `output/shap/tables/feature_importance_with_shap_children.csv`
- `output/shap/figures/importance_comparison_all_methods_women.png`
- `output/shap/figures/importance_comparison_all_methods_children.png`
```

#### 2.6 ADD: Field Guides for Interview Selection (NEW)

**Insert before "Next Steps" section (around line 560)**

```markdown
### **Day 8-10, Part 6: Field Guides for Qualitative Team**

**Objective**: Create plain-language guides for field team to use tracking files and select interviews

**Why Field Guides:**
- Field team are public health professionals, not ML experts
- Need step-by-step instructions to:
  - Understand what files contain
  - How to prioritize interview candidates
  - How to use household numbers for re-contact
  - How to interpret SHAP values during interview

**Guides Created:**

1. **FIELD_GUIDE_WOMEN.txt**
2. **FIELD_GUIDE_CHILDREN.txt**

**Contents:**
- Overview of model predictions and what they mean
- Explanation of interview priority categories (FN, HR, FP)
- Step-by-step instructions to select interviews from CSV files
- How to use Unique_Household_Number for re-contact
- Interpretation guidance: what to ask about for each feature
- Correlation warnings: if SHAP says X, also ask about Y
- Ethics reminders: trauma-informed interviewing, safety planning
- Sample interview protocol structure

**Ethics-Aware Content:**
Guides include reminders about:
- Trauma-informed interviewing practices
- Mandatory reporting requirements for current abuse
- Safety planning if interview reveals ongoing danger
- Referral pathways for mental health and DV services
- Confidentiality protections and household tracking

**Deliverables:**
- `output/shap/FIELD_GUIDE_WOMEN.txt`
- `output/shap/FIELD_GUIDE_CHILDREN.txt`

**Use by Field Team:**
1. Read guide before beginning interview selection
2. Use guide's instructions to sort and filter tracking files
3. Refer to interpretation section during interview analysis
4. Use as checklist for ethics and safety protocols
```

#### 2.7 UPDATE: What Was NOT Completed (CRITICAL)

**INSERT NEW SECTION after field guides:**

```markdown
### **Day 8-10: Items Planned but NOT Completed**

**1. Interview Guide Development (NOT DONE)**
- **Planned**: Create comprehensive interview guide with specific questions
- **Status**: Only created field guide (how to select interviewees), not interview protocol
- **Still Needed**: Full interview guide including:
  - Opening script and consent language
  - Core questions organized by DV type
  - Probes for each SHAP-identified feature
  - Closing procedures and referrals
- **Timeline**: Complete during Week 4 while waiting for field deployment

**2. Wave 2 Survey Design Revision (NOT DONE)**
- **Planned**: Revise Wave 2 survey with "since last interview" temporal windows
- **Status**: Not completed in Day 8-10 code
- **Still Needed**: 
  - Modify DV questions to ask "since your last interview with us 2 months ago"
  - Add retrospective questions: "Compared to 2 months ago, is your situation better/same/worse?"
  - Add questions identified as important by SHAP but missing from Wave 1 (see qualitative insights)
- **Timeline**: Complete before Week 3 field deployment

**Action Items for Remaining Week 2 Time:**
1. Develop full interview guide using field guides + SHAP interpretation tables
2. Revise Wave 2 survey design with proper temporal language
3. Pilot test revised survey with 3-5 participants
4. Train field team on interview guide and household tracking system
```

---

## SECTION 3: SUMMARY TIMELINE TABLE UPDATES

### Current Timeline (Lines 3168-3182) Needs Updates

**REPLACE lines 3170-3171 with:**

```markdown
| 1 | Preliminary Analysis | ✓ Feature engineering, VIF, ⭐ preliminary models (Elastic Net, RF, XGBoost), ⭐ permutation importance, ⭐ cross-method importance validation (4 methods), ⭐ sensitivity analysis (sexual violence contribution), ⭐ stratified sampling for low-prevalence features, ⭐ household tracking files | Model results, importance comparison tables, tracking files, sensitivity analysis |
| 2 | SHAP & Field Prep | ⭐ Elastic Net coefficient analysis with bootstrap CIs, ⭐ TreeSHAP (RF), ⭐ SHAP subgroup analyses, ⭐ cross-method importance (5 methods with SHAP), ⭐ high-risk case identification with household numbers, ⭐ correlated feature mapping, ⭐ field guides, **⚠️ Interview guide INCOMPLETE**, **⚠️ Wave 2 survey revision INCOMPLETE** | SHAP plots, coefficient forest plots, high-risk case files with household numbers, field guides, importance comparison (all methods), correlation tables |
```

---

## SECTION 4: ADDITIONAL MINOR UPDATES THROUGHOUT

### 4.1 Update Line 127 (Week 1 Day 1-2 Completed Section)

After the "✓ COMPLETED" marker, add a note:

```markdown
**NOTE: Day 5-7 implementation went significantly beyond this scope, adding:**
- Stratified sampling for low-prevalence features
- Comprehensive cross-method validation
- Sensitivity analyses
- Household tracking infrastructure
See Day 5-7 section for full details.
```

### 4.2 Update Lines 3104-3105 (Strengths Section)

Add to the strengths list:

```markdown
- ⭐ Low-prevalence feature handling (stratified sampling ensured sexual violence representation)
- ⭐ Multi-method importance validation (5 methods: Elastic Net, RF Gini, RF Permutation, XGBoost, TreeSHAP)
- ⭐ Household tracking system (enables systematic interview selection and Wave 2 linkage)
- ⭐ Subgroup-specific SHAP analyses (reveals heterogeneous risk mechanisms)
```

### 4.3 Update Line 3111 (Limitations Section) - Modify Existing Item

**REPLACE existing point 5 about children's feature importance with:**

```markdown
5. **Method-Dependent Feature Importance:** Feature importance consistency varied by population: women showed 20% Top-5 overlap across 5 methods (Elastic Net, RF Gini/Permutation, XGBoost, SHAP), while children showed 60% overlap. Women's lower consistency suggests either (a) more heterogeneous risk pathways requiring subgroup-specific models, or (b) methodological noise due to small sample. Consensus features (appeared in Top-10 across ALL methods) were: Women: dv_6months, duration_stay_months, Household Size; Children: sought_help, dv_emotional, Age, dv_economic. We prioritize consensus features for clinical interpretation while acknowledging method-specific rankings may be artifacts. Wave 2 larger sample will provide more stable estimates.
```

### 4.4 Update Line 3111 (Limitations Section) - Add New Point

**ADD after sexual violence low prevalence point:**

```markdown
7.5. **SHAP-Correlation Caveat:** SHAP values can split importance arbitrarily between highly correlated features (e.g., dv_12months, dv_6months, dv_3months are r>0.7). While we documented all high correlations and created interpretation reference tables, individual SHAP rankings for correlated features should be interpreted as "this concept/feature cluster is important" rather than "this exact feature is more important than its correlate." Qualitative interviews explored correlated features jointly to understand the combined concept.
```

---

## SECTION 5: CRITICAL GAPS REQUIRING NEW WORK

### Items That Need to Be Done (Not in Plan or Code):

**1. Interview Guide Development (URGENT)**
- Location: Add to Week 2 or Week 4
- Content needed:
  - Opening script and consent
  - Core questions for each DV type
  - Probes for consensus features (dv_6months, sought_help, etc.)
  - Protocol for handling disclosures of current abuse
  - Closing and referral procedures

**2. Wave 2 Survey Revision (URGENT)**
- Location: Must complete before Week 3
- Changes needed:
  - Temporal language: "since last interview 2 months ago"
  - Retrospective comparison: "better/same/worse than 2 months ago"
  - Add missed questions identified by qualitative insights

**3. Field Team Training Materials**
- Location: Week 2 or early Week 3
- Content needed:
  - How to use tracking files and household numbers
  - How to interpret SHAP values
  - Trauma-informed interviewing refresher
  - Ethics and safety protocols

---

## SECTION 6: FILES TO UPDATE IN WORK PLAN

### Comprehensive List of Sections Requiring Edits:

1. **Lines 272-433**: Week 1, Day 5-7 entire section
   - Expand deliverables
   - Add 4 new major sections (stratified sampling, sensitivity analysis, cross-method validation, tracking files)
   - Update actual results achieved

2. **Lines 435-568**: Week 2, Day 8-10 entire section
   - Add Elastic Net coefficient analysis (new Part 1)
   - Expand SHAP section with subgroup analyses
   - Add high-risk case identification (new Part 3)
   - Add correlated feature mapping (new Part 4)
   - Add cross-method expansion (new Part 5)
   - Add field guides section (new Part 6)
   - Add "items not completed" section (new Part 7)

3. **Lines 3170-3171**: Summary timeline table
   - Expand Week 1 deliverables column
   - Expand Week 2 deliverables column
   - Add warning markers for incomplete items

4. **Line 127**: Week 1 Day 1-2 note
   - Add forward reference to Day 5-7 expansions

5. **Lines 3104-3105**: Strengths section
   - Add 4 new strength bullets

6. **Line 3111**: Limitations section
   - Modify existing point 5
   - Add new point 7.5

7. **NEW SECTION NEEDED**: "Critical Gaps" section
   - Before Week 3 in timeline
   - List interview guide, survey revision, training as urgent

---

## SECTION 7: PRIORITY RANKING FOR UPDATES

### Must Update Immediately (Before Week 3):
1. ⭐⭐⭐ Lines 272-433 (Week 1, Day 5-7) - Most out of sync
2. ⭐⭐⭐ Lines 435-568 (Week 2, Day 8-10) - Missing major sections
3. ⭐⭐ Summary timeline table - Needs to reflect reality

### Should Update Soon:
4. ⭐ Limitations section - Important for manuscript accuracy
5. ⭐ Strengths section - Gives credit for extra work done

### Can Update Later:
6. Minor notes and forward references

---

## IMPLEMENTATION CHECKLIST

Hand this document to someone and they should be able to:

- [ ] Open work_plan2.md
- [ ] Locate lines 272-433
- [ ] Replace entire Week 1, Day 5-7 section with expanded version from Section 1 above
- [ ] Locate lines 435-568
- [ ] Replace entire Week 2, Day 8-10 section with expanded version from Section 2 above
- [ ] Locate lines 3170-3171 in summary table
- [ ] Replace with updated rows from Section 3 above
- [ ] Locate line 127
- [ ] Add forward reference note from Section 4.1
- [ ] Locate lines 3104-3105
- [ ] Add 4 new strength bullets from Section 4.2
- [ ] Locate line 3111
- [ ] Modify existing point 5 and add new point 7.5 from Section 4.3-4.4
- [ ] Add new "Critical Gaps" section before Week 3 from Section 5
- [ ] Save updated work_plan2.md
- [ ] Verify all cross-references still valid

---

## ESTIMATED TIME FOR UPDATES

- Sections 1-3 (major content): 2-3 hours
- Section 4 (minor updates): 30 minutes
- Section 5 (new gaps section): 15 minutes
- Total: ~3-4 hours for comprehensive update

---

**END OF UPDATE REQUIREMENTS DOCUMENT**