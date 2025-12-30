# COMPREHENSIVE WORK PLAN: Rohingya Refugee Mental Health Screening Tool
## Development and External Validation Study - REVISED FROM SCRATCH

---

## EXECUTIVE SUMMARY

### Study Evolution: From Longitudinal to External Validation Design

**Original Design (Planned):**
- Prospective longitudinal cohort study
- Wave 1 baseline (n=609) → Wave 2 follow-up at 2 months (re-contact same participants)
- Primary analysis: Baseline DV exposure → Future mental health outcomes (temporal precedence for causality)

**Critical Field Reality Check:**
1. **Survey fatigue in camps**: Rohingya refugees face multiple surveys daily from various NGOs and researchers
2. **Recall unreliability**: Participants cannot reliably remember previous survey responses or distinguish between similar surveys
3. **Population mobility**: Large-scale movements within and between camp blocks made re-contacting original participants infeasible
4. **Practical impossibility**: Field team reported that attempting to re-contact Wave 1 participants would yield unreliable data due to confusion with other surveys

**Adapted Design (Final):**
- **Dual-cohort cross-sectional study with temporal external validation**
- Wave 1 (n=609, collected earlier) → Development cohort
- Wave 2 (n=400-600, collected from DIFFERENT camp blocks) → Independent validation cohort
- **Key advantage**: True external validation on different population provides STRONGER evidence than longitudinal follow-up of same individuals (avoids optimism bias, tests model transportability)

### Final Study Structure
- **Development Cohort (Wave 1)**: 609 participants (300 women, 309 children) - COMPLETED
  - Original camp blocks (already collected)
  - 18 base features for women, 17 for children
  - Mental health prevalence: Women 77.0%, Children 59.9%

- **Validation Cohort (Wave 2)**: 400-600 participants (200-300 women, 200-300 children) + 20-30 interviews
  - **DIFFERENT camp blocks** (geographic external validation)
  - Same 18/17 base features PLUS 15+ new strategic questions
  - Expected mental health prevalence: ~70-80% (similar high-risk population)

- **Total Final Sample**: ~1,000-1,200 participants across TWO independent cohorts
- **Pre-Field Preparation**: 7 days (intensive analysis and preparation)
- **Field Collection**: 14 days
- **Post-Field Analysis & Writing**: 30-35 days
- **Total Timeline**: ~50-55 days from start to manuscript submission

### Research Questions (REVISED for Cross-Sectional Design)

**Primary Question:**
- Can DV exposure patterns predict current mental health conditions in Rohingya refugee women and children?
- Do models developed on Wave 1 (n=609) maintain performance on independent Wave 2 sample (n=400-600)?

**Secondary Questions:**
1. Which specific DV features are most important for identifying mental health conditions?
2. Are these feature importance rankings stable across two independent cohorts collected months apart?
3. Do new strategic predictors (relationship quality, coping strategies, pre-displacement trauma, socio-political factors) improve model performance?
4. What are the lived experiences behind statistical associations? (qualitative integration)

### Wave 1 Key Findings (Already Completed)
| Metric | Women (n=300) | Children (n=309) |
|--------|---------------|------------------|
| Any MH Condition | 77.0% | 59.9% |
| Depression (PHQ-9 ≥10) | 56.7% | 44.0% |
| Anxiety (GAD-7 ≥10) | 46.3% | 41.4% |
| PTSD (PCL-5 ≥33) | 55.7% | 41.1% |
| Sexual Violence | 9.0% (27 cases) | 2.3% (7 cases) |
| Help-Seeking Rate | 54.0% | 28.5% |

### Pre-Specified Analysis Plan

**Primary Outcome**: Any mental health condition (PHQ-9 ≥10 OR GAD-7 ≥10 OR PCL-5 ≥33)

**Secondary Outcomes**: 
- Moderate-severe depression (PHQ-9 ≥10)
- Moderate-severe anxiety (GAD-7 ≥10)
- Probable PTSD (PCL-5 ≥33)

**Primary Model**: Elastic Net logistic regression
- *Rationale*: Interpretability required for screening tool with explicit coefficient-based weights

**Secondary Models**: Random Forest, CatBoost, XGBoost, SVM, GBM
- *Rationale*: Comprehensive comparison for robustness; SHAP analysis for feature importance

### Target Publication
**Primary**: The Lancet Regional Health - Southeast Asia (IF 5.3) or BMC Medicine (IF 9.3)
**Secondary**: BMC Psychiatry (IF 4.4) or Social Science & Medicine (IF 5.4)

---

## 🎯 CURRENT PROJECT STATUS (Updated: November 22, 2025)

### ✅ PHASE 1 COMPLETE: Wave 1 Development Cohort Analysis (Days 1-5)

**Participants:** 609 total (300 women, 309 children)

**Key Achievements:**
1. ✅ Base features created (NO composite features to avoid multicollinearity)
2. ✅ Multicollinearity assessment completed - **0 features with VIF = ∞** (vs 11 in previous version)
3. ✅ 6 ML models trained successfully with strong performance
4. ✅ SHAP analysis completed - Feature importance rankings extracted
5. ✅ All models validated and ready for external validation
6. ✅ **Models LOCKED for external validation** (Day 5 - November 22, 2025)
7. ✅ Validation framework created with comprehensive documentation

**Mental Health Prevalence (Wave 1):**
| Population | Any MH Condition | Depression | Anxiety | PTSD |
|------------|------------------|------------|---------|------|
| Women (n=300) | 77.0% | 56.7% | 46.3% | 55.7% |
| Children (n=309) | 59.9% | 44.0% | 41.4% | 41.1% |

**DV Exposure Rates:**
| Population | 12 months | 6 months | 3 months |
|------------|-----------|----------|----------|
| Women | 69.3% | 52.0% | 41.0% |
| Children | 59.2% | 39.8% | 31.7% |

---

## 🔧 FINAL FEATURE SET (Base Features Only)

### Critical Design Decision
**NO composite features, NO interaction terms, NO derived flags**
- Reason: Previous version had 11 features with VIF = ∞ due to perfect collinearity
- Solution: Use ONLY base features; let ML models capture interactions naturally

### Women Features (18 total after dropping constants):

**Temporal (3):**
- `dv_12months` - DV in past 12 months (binary)
- `dv_6months` - DV in past 6 months (binary)
- `dv_3months` - DV in past 3 months (binary)

**DV Types (4):**
- `dv_physical` - Physical violence (binary)
- `dv_emotional` - Emotional/psychological abuse (binary)
- `dv_sexual` - Sexual violence (binary)
- `dv_economic` - Economic abuse (binary)

**Frequency (1):**
- `dv_frequency` - Ordinal scale 0-4 (never to very frequently)

**Perpetrators (4):** *(dropped perp_other_family - zero variance)*
- `perp_intimate_partner` - Husband/partner perpetrated (binary)
- `perp_parent` - Parent perpetrated (binary)
- `perp_inlaw` - In-law perpetrated (binary)
- `perp_other` - Other perpetrator (binary)

**Help-Seeking (3):** *(dropped help_barrier_no_access - zero variance)*
- `sought_help` - Sought any help for DV (binary)
- `help_barrier_stigma` - Stigma prevented help-seeking (binary)
- `help_barrier_fear` - Fear prevented help-seeking (binary)

**Demographics (3):**
- `Age` - Age in years
- `Household Size` - Number of people in household
- `duration_stay_months` - Months in camp

### Children Features (17 total after dropping constants):
Same as women EXCEPT:
- Remove: `Household Size`, `duration_stay_months`
- Add: `gender_numeric` (0=female, 1=male)

### Features DROPPED from Previous Version:
❌ `dv_recency_score` - Composite (caused VIF = ∞)
❌ `dv_severity_score` - Composite (caused VIF = ∞)
❌ `dv_type_count` - Composite (caused VIF = ∞)
❌ `high_risk_dv` - Derived flag
❌ `chronic_dv` - Derived flag
❌ `perp_other_family` - Zero variance (all zeros)
❌ `help_barrier_no_access` - Zero variance (all zeros)
❌ All interaction terms - Caused multicollinearity

---

## 📊 MULTICOLLINEARITY ASSESSMENT (Day 2 Results)

### Problem Solved ✅
**OLD VERSION:** 11 features with VIF = ∞ (perfect collinearity)
**NEW VERSION:** 0 features with VIF = ∞

### VIF Results Summary

**Women (18 features):**
| VIF Category | Count | Features |
|--------------|-------|----------|
| VIF = ∞ (Perfect) | 0 | None ✅ |
| VIF > 10 (Severe) | 0 | None ✅ |
| 5 < VIF ≤ 10 (Concerning) | 2 | dv_12months (9.60), sought_help (6.56) |
| VIF ≤ 5 (Acceptable) | 16 | All others |

**Children (17 features):**
| VIF Category | Count | Features |
|--------------|-------|----------|
| VIF = ∞ (Perfect) | 0 | None ✅ |
| VIF > 10 (Severe) | 1 | dv_12months (11.57) ⚠️ |
| 5 < VIF ≤ 10 (Concerning) | 0 | None |
| VIF ≤ 5 (Acceptable) | 16 | All others |

### Interpretation
- **Elastic Net** handles remaining multicollinearity through regularization ✅
- **Tree-based models** (RF, XGBoost, CatBoost) naturally robust to correlated features ✅
- `dv_12months` has higher VIF because it's correlated with `dv_frequency` and `dv_physical` - this is expected and acceptable for our models

### Highest Correlations (Spearman ρ > 0.70)

**Women:**
1. `dv_12months` ↔ `dv_frequency`: ρ = 0.83
2. `dv_12months` ↔ `dv_physical`: ρ = 0.73
3. `dv_12months` ↔ `sought_help`: ρ = 0.72
4. `dv_12months` ↔ `dv_emotional`: ρ = 0.70

**Children:**
1. `dv_12months` ↔ `dv_frequency`: ρ = 0.90 ⚠️
2. `dv_12months` ↔ `dv_physical`: ρ = 0.81
3. `dv_12months` ↔ `perp_parent`: ρ = 0.78

**Decision:** Proceed with all features - chosen ML algorithms handle these correlations appropriately.

---

## 🤖 MACHINE LEARNING MODEL PERFORMANCE (Day 3 Results)

### Study Design
- **Primary Outcome:** Any mental health condition (PHQ-9 ≥10 OR GAD-7 ≥10 OR PCL-5 ≥33)
- **Primary Model:** Elastic Net (for interpretability & screening tool development)
- **Secondary Models:** Random Forest, SVM, GBM, XGBoost, CatBoost
- **Validation Strategy:** 5-fold stratified cross-validation + 20% hold-out test set

### Performance Summary - WOMEN (n_train=240, n_test=60)

| Model | CV AUC (Mean ± SD) | Test AUC | Test Recall | Test Specificity |
|-------|-------------------|----------|-------------|------------------|
| **Elastic Net** ⭐ | **0.788 ± 0.087** | **0.826** | 0.717 | 0.857 |
| Random Forest | 0.809 ± 0.088 | 0.803 | 0.826 | 0.643 |
| SVM | 0.796 ± 0.094 | 0.762 | 0.739 | 0.714 |
| GBM | 0.760 ± 0.070 | 0.752 | 0.913 | 0.357 |
| XGBoost | 0.770 ± 0.079 | 0.771 | 0.935 | 0.500 |
| CatBoost | 0.793 ± 0.074 | 0.800 | 0.978 | 0.357 |

**Best Model:** Elastic Net (AUC = 0.826) ⭐
**Interpretation:** Excellent discrimination; balanced recall (71.7%) and specificity (85.7%)
**Features Used:** 18/18 (all features retained, including duration_stay_months)

### Performance Summary - CHILDREN (n_train=247, n_test=62)

| Model | CV AUC (Mean ± SD) | Test AUC | Test Recall | Test Specificity |
|-------|-------------------|----------|-------------|------------------|
| Elastic Net | 0.721 ± 0.040 | 0.781 | 0.514 | 0.880 |
| **Random Forest** ⭐ | 0.762 ± 0.053 | **0.789** | 0.595 | 0.800 |
| SVM | 0.720 ± 0.053 | 0.759 | 0.622 | 0.840 |
| GBM | 0.651 ± 0.105 | 0.774 | 0.649 | 0.680 |
| **XGBoost** ⭐ | 0.744 ± 0.080 | **0.789** | 0.622 | 0.760 |
| CatBoost | 0.732 ± 0.081 | 0.762 | 0.649 | 0.640 |

**Best Models:** Random Forest & XGBoost (both AUC = 0.789) ⭐
**Primary Model Performance:** Elastic Net (AUC = 0.781) - Good discrimination
**Features Used:** 17/17 (all features retained)

### Key Findings
✅ All models achieve AUC > 0.70 (acceptable to excellent discrimination)
✅ Primary model (Elastic Net) performs competitively with ensemble methods
✅ Models demonstrate generalization (CV AUC similar to test AUC)
✅ Ready for external validation on Wave 2 data

### Model Selection for Screening Tool
- **For Publication:** Report Elastic Net as primary (pre-specified, interpretable)
- **For Implementation:** May use XGBoost if SHAP analysis shows better clinical utility
- **Final decision:** After Day 4 SHAP analysis and external validation

---

## 🔍 DAY 4 RESULTS: SHAP FEATURE IMPORTANCE (Completed November 22, 2025)

### SHAP Analysis Overview
- **Method Used:** TreeSHAP for Random Forest, CatBoost, GBM; Native XGBoost method
- **Status:** ✅ All 4 tree models successfully analyzed for both populations
- **XGBoost Fix:** Used native `pred_contribs=True` method to bypass TreeExplainer issues

### Top 5 Most Important Features - WOMEN (Consensus Rankings)

| Rank | Feature | Mean Importance | Interpretation |
|------|---------|-----------------|----------------|
| 1 | **dv_6months** | 0.929 | DV in past 6 months - strongest temporal predictor |
| 2 | **dv_frequency** | 0.747 | Frequency of violence - dose-response relationship |
| 3 | **Household Size** | 0.681 | Household dynamics affect mental health risk |
| 4 | **duration_stay_months** | 0.575 | Time in camp - chronic displacement effect |
| 5 | **Age** | 0.574 | Age-related vulnerability patterns |

**Key Finding:** Temporal proximity of violence (6 months) is MORE important than 12-month window, suggesting recency matters more than distant exposure.

### Top 5 Most Important Features - CHILDREN (Consensus Rankings)

| Rank | Feature | Mean Importance | Interpretation |
|------|---------|-----------------|----------------|
| 1 | **sought_help** | 0.989 | Help-seeking paradox - marks crisis severity |
| 2 | **Age** | 0.801 | Developmental vulnerability (older children more aware) |
| 3 | **dv_economic** | 0.525 | Economic abuse - unique to children (household poverty) |
| 4 | **dv_frequency** | 0.333 | Frequency of violence exposure |
| 5 | **help_barrier_stigma** | 0.255 | Stigma prevents help-seeking, worsens outcomes |

**Key Finding:** Help-seeking is TOP predictor for children (unlike women) - suggests crisis-driven care patterns where children only seek help when symptoms are severe.

### Model Agreement Analysis

**Women:** High consensus across methods (SHAP rankings consistent across RF, XGBoost, CatBoost, GBM)
- Temporal features (dv_6months, dv_frequency) consistently rank #1-2
- Demographic features (Household Size, duration, Age) cluster at #3-5

**Children:** Moderate consistency with unique help-seeking dominance
- Help-seeking is #1 across ALL methods (extremely strong signal)
- Economic abuse emerges as #3 (not prominent in women)
- Emotional/physical DV types rank lower than expected

### Clinical Implications from SHAP Analysis

1. **Temporal Specificity Matters:** 6-month window outperforms 12-month window → Screening should focus on recent violence
2. **Help-Seeking Paradox Confirmed:** Positive predictor (especially children) → Waiting for help-seeking is NOT effective screening strategy
3. **Population Differences:** Women respond to temporal patterns; Children respond to help-seeking barriers and economic stress
4. **Household Dynamics:** Household size matters for women (crowding, in-law conflict) but not children

---

## 🎯 CLINICAL INTERPRETATION OF RESULTS

### Model Performance Benchmarks
- **AUC 0.90-1.00:** Outstanding
- **AUC 0.80-0.89:** Excellent ← **Women's Elastic Net = 0.826**
- **AUC 0.70-0.79:** Acceptable ← **Children's XGBoost = 0.789**
- **AUC 0.60-0.69:** Poor
- **AUC 0.50-0.59:** Fail

### What Does AUC = 0.826 Mean?
If you randomly select one woman WITH mental health condition and one woman WITHOUT, the model will correctly rank the first woman as higher risk **82.6% of the time**.

### Screening Tool Implications

**Women (AUC = 0.826):**
- Excellent discrimination
- High specificity (85.7%) → Few false positives
- Moderate recall (71.7%) → Misses ~28% of cases
- **Clinical use:** Good pre-screening tool; positive screens should receive full clinical assessment

**Children (AUC = 0.781-0.789):**
- Acceptable-to-good discrimination
- Performance varies by model
- **Clinical use:** Reasonable screening tool; may benefit from additional questions in Wave 2

### Comparison to Literature
Most mental health screening tools in humanitarian settings achieve AUC 0.70-0.85:
- **Our performance is competitive** ✅
- **Advantage:** Uses DV exposure as primary predictor (novel approach)
- **Next step:** External validation will determine real-world applicability

---

## 📁 OUTPUT FILES GENERATED (Days 1-5)

### Day 1 Outputs
```
output/
├── women_wave1_FINAL.csv              # Clean dataset with all features
├── children_wave1_FINAL.csv           # Clean dataset with all features
├── women_wave1_ml_ready.csv           # Features + outcomes only
├── children_wave1_ml_ready.csv        # Features + outcomes only
├── feature_dictionary_base_only.csv   # Feature definitions
├── women_descriptive_stats.csv        # Summary statistics
├── children_descriptive_stats.csv     # Summary statistics
└── figures/
    ├── figure1_dv_types_prevalence.png
    ├── figure2_mental_health_prevalence.png
    └── figure3_dv_frequency_distribution.png
```

### Day 2 Outputs
```
output/multicollinearity/
├── correlation_matrix_women_base.csv
├── correlation_matrix_children_base.csv
├── high_correlations_women_base.csv
├── high_correlations_children_base.csv
├── vif_table_women_base.csv
├── vif_table_children_base.csv
├── dropped_constant_features.csv
└── day2_summary_report.txt

output/figures/
├── correlation_heatmap_women_base.png
├── correlation_heatmap_children_base.png
└── vif_comparison_base.png
```

### Day 3 Outputs
```
output/models/
├── all_trained_models.pkl            # All 6 models (women + children)
├── feature_tracking.csv              # Feature usage tracking

output/performance/
├── model_comparison_all_metrics.csv  # Complete performance metrics

output/figures/
├── roc_curves_women.png
├── roc_curves_children.png
├── model_performance_comparison.png
└── comprehensive_metrics_heatmap.png
```

### Day 4 Outputs
```
output/elastic_net/
├── coefficients_women.csv            # Elastic Net coefficients & odds ratios
└── coefficients_children.csv         # Elastic Net coefficients & odds ratios

output/shap/
├── day4_summary_report.txt           # Day 4 summary report
├── shap_values_women_random_forest.npy
├── shap_values_women_xgboost.npy
├── shap_values_women_catboost.npy
├── shap_values_women_gbm.npy
├── shap_values_children_random_forest.npy
├── shap_values_children_xgboost.npy
├── shap_values_children_catboost.npy
└── shap_values_children_gbm.npy

output/shap/tables/
├── importance_women_Random_Forest.csv
├── importance_women_XGBoost.csv
├── importance_women_CatBoost.csv
├── importance_women_GBM.csv
├── importance_children_Random_Forest.csv
├── importance_children_XGBoost.csv
├── importance_children_CatBoost.csv
├── importance_children_GBM.csv
├── feature_importance_comparison_women.csv   # Consensus rankings
└── feature_importance_comparison_children.csv # Consensus rankings

output/shap/figures/
├── shap_summary_women_random_forest.png
├── shap_summary_children_random_forest.png
└── feature_importance_unified.png    # Consensus importance plot
```

### Day 5 Outputs
```
output/locked_models/
└── wave1_LOCKED_models_2025-11-22.pkl   # LOCKED models package for external validation

output/documentation/
├── model_lock_documentation.txt         # Comprehensive lock documentation
└── feature_specifications.json          # Machine-readable feature specs

scripts/
└── validation_analysis_template.py      # Pre-written validation script for Wave 2
```

**Day 5 Key Deliverables:**
- ✅ All 6 models (Elastic Net, Random Forest, XGBoost, CatBoost, SVM, GBM) locked with metadata
- ✅ Feature lists and scalers preserved in exact order for Wave 2 validation
- ✅ Wave 1 performance metrics documented (Women AUC=0.826, Children AUC=0.781)
- ✅ Validation analysis template ready for Wave 2 data
- ✅ Comprehensive documentation with validation targets and success criteria

---

## 💻 TECHNICAL ENVIRONMENT

### Python Version
- Python 3.8+

### Core Dependencies
```bash
# Data manipulation
pandas>=1.5.0
numpy>=1.23.0

# Machine Learning
scikit-learn>=1.2.0
xgboost>=1.7.0
catboost>=1.1.0

# Statistics
statsmodels>=0.13.0
scipy>=1.10.0

# Visualization
matplotlib>=3.6.0
seaborn>=0.12.0

# Model interpretation (for Day 4)
shap>=0.41.0
```

### Hardware Requirements
- Day 1-2: Standard laptop (4GB RAM)
- Day 3-4: Recommended 8GB+ RAM for model training
- Runtime: ~5-15 minutes per day's analysis

---

## ⚠️ CRITICAL DESIGN DECISIONS

### 1. Why Base Features Only?
**Problem:** Previous version created composite features (dv_recency_score, dv_severity_score, dv_type_count) that were perfect linear combinations of base features, causing:
- 11 features with VIF = ∞ (perfect multicollinearity)
- Unstable model coefficients
- Invalid statistical inference

**Solution:** Use ONLY base features and let ML algorithms learn complex relationships naturally.

### 2. Why These Specific ML Models?
- **Elastic Net:** Primary model for interpretable screening tool with explicit coefficients
- **Random Forest:** Robust to correlations, provides feature importance
- **XGBoost/CatBoost:** State-of-the-art performance for comparison
- **SVM:** Different algorithmic approach for robustness check
- **GBM:** Traditional gradient boosting baseline

### 3. Cross-Sectional vs Longitudinal Design
**Original Plan:** Longitudinal follow-up study
**Adapted Design:** Cross-sectional with temporal external validation
**Reason:** Large-scale population displacement made follow-up infeasible
**Advantage:** True external validation (different population) is stronger evidence than temporal follow-up of same individuals

### 4. Language: Association vs Causation (CRITICAL for Cross-Sectional Design)

**We CAN say:**
- "DV is associated with mental health conditions"
- "DV exposure predicts current mental health status"
- "DV correlates with higher prevalence of mental health conditions"
- "The model identifies individuals with mental health conditions based on DV patterns"
- "External validation demonstrates model transportability across different camp populations"

**We CANNOT say:**
- "DV causes mental health problems" ❌
- "DV leads to depression" ❌
- "DV results in PTSD" ❌
- "DV precedes mental health conditions" ❌ (no temporal data)
- "Baseline DV predicts future mental health" ❌ (no longitudinal follow-up)

**Reason:** Cross-sectional design measures DV and MH simultaneously; cannot establish temporal precedence, directionality, or rule out confounding. The study identifies *screening patterns*, not *causal pathways*.

**Correct framing for manuscript:**
> "This study develops and externally validates a machine learning screening tool to identify current mental health conditions among Rohingya refugee women and children based on domestic violence exposure patterns. While cross-sectional design precludes causal inference, the tool's performance across two independent cohorts collected from different camp blocks demonstrates geographic transportability and potential utility for population-level mental health screening in humanitarian settings."

---

## 🚀 NEXT STEPS

### ✅ COMPLETED (Days 1-5)
- [x] Day 1: Feature engineering with base features only
- [x] Day 2: Multicollinearity assessment
- [x] Day 3: Baseline ML model training & evaluation
- [x] Day 4: SHAP Analysis & Feature Importance
  - ✅ Feature importance rankings for all models (Elastic Net + 4 tree models)
  - ✅ Consensus rankings created
  - ✅ XGBoost native method successfully implemented
  - ✅ Clinical implications identified
- [x] **Day 5: Lock Models for External Validation (Completed November 22, 2025)**
  - ✅ All 6 models locked with comprehensive metadata
  - ✅ Feature lists and scalers preserved in exact order
  - ✅ Validation analysis script template created
  - ✅ Documentation saved: model_lock_documentation.txt
  - ✅ Locked models: wave1_LOCKED_models_2025-11-22.pkl

### 🔄 NEXT IMMEDIATE STEPS (Days 6-7)
- [ ] **Day 6: Interview Sampling Strategy & Field Materials**
  - Design interview sampling based on observable criteria
  - Finalize Wave 2 questionnaire with 7 new questions
  - Create interview eligibility cards for field teams
  - Prepare daily reporting templates and data entry protocols

- [ ] **Day 7: Write Methods Section**
  - Complete Introduction draft
  - Write Methods section with pre-specified analysis plan
  - Document study design adaptation (longitudinal → cross-sectional)
  - Prepare for 14-day field deployment (Days 8-21)

### 📋 UPCOMING (Weeks 2-3)
- [ ] **Days 8-21: Wave 2 Data Collection** (14 days field work by team)
  - Target: 400-600 participants + 20-30 interviews
  - Parallel work: Complete Development Results section
  - Literature review and create publication-quality tables

### 🔬 FUTURE (Weeks 3-8)
- [ ] **Days 8-21: Wave 2 Data Collection** (14 days)
  - 400-600 participants
  - 20-30 qualitative interviews
  - Concurrent: Write Introduction & Development Results

- [ ] **Days 22-24: Wave 2 Data Cleaning**
  - Apply identical preprocessing pipeline
  - Create same features in exact order

- [ ] **Days 25-34: External Validation**
  - Apply locked models to Wave 2 data
  - Calculate performance metrics with 95% CIs
  - Assess temporal stability of feature importance
  - Evaluate new predictors (social support, sleep, etc.)

- [ ] **Days 35-37: Qualitative Analysis**
  - Thematic analysis of interviews
  - Integration with quantitative findings

- [ ] **Days 38-55: Manuscript & Submission**
  - Complete manuscript writing
  - Create publication-quality figures
  - Co-author review & revisions
  - Submit to target journal

### Target Publication Timeline
- **Week 8:** Manuscript submission
- **Target Journal:** Lancet Regional Health - Southeast Asia or BMC Medicine

---

## STATISTICAL CONCEPTS FOR NON-STATISTICIANS

### Key Terms Referenced Throughout

**1. External Validation**
- **Plain English**: Testing if your model works on completely different people than it was trained on
- **Why it matters**: Most ML models fail when applied to new populations—demonstrating yours works is strong evidence for implementation
- **Our approach**: Wave 1 (n=609) = development; Wave 2 (n=400-600) = validation from different camp blocks; models LOCKED before seeing Wave 2 data

**2. Multicollinearity / VIF (Variance Inflation Factor)**
- **Plain English**: When two predictors give almost the same information (redundant)
- **What we learned**: Composite features (dv_severity_score, dv_type_count, dv_recency_score) had VIF = ∞
- **What we do now**: Do NOT create composite features; use only base features from the start

**3. SHAP (SHapley Additive exPlanations)**
- **Plain English**: For each person, shows how much each factor pushed their risk up or down
- **Important caveat**: With correlated features, SHAP can distribute importance arbitrarily—we use multiple methods to cross-validate

**4. Calibration**
- **Plain English**: Do predicted probabilities match actual outcomes?
- **Metrics**: Calibration slope (ideal = 1.0), calibration intercept (ideal = 0.0)
- **Why important**: A model can have good AUC but give misleading probability estimates

**5. Temporal Stability**
- **Plain English**: Do the same predictors remain important in Wave 2 as in Wave 1?
- **Metric**: Spearman correlation of feature importance rankings between cohorts
- **Target**: ρ > 0.70 = strong stability

**6. Causality vs. Association**
- **Critical distinction**: Cross-sectional data can show that DV exposure is **associated with** or **predicts** mental health conditions
- **Cannot claim**: DV "causes" or "leads to" mental health problems (would require longitudinal or experimental design)
- **Language to use**: "associated with," "predictor of," "correlates with"
- **Language to avoid**: "causes," "leads to," "results in"

---

## LESSONS LEARNED FROM WAVE 1 ANALYSIS (UPDATED NOVEMBER 22, 2025)

### What Worked Well ✅
1. **Data cleaning pipeline**: Standardized column names, Bengali text removal, age outlier detection
2. **Clinical scoring**: PHQ-9, GAD-7, PCL-5 implementation with validated cutoffs
3. **Base feature engineering**: Temporal, type, perpetrator, and help-seeking features - ALL features retained
4. **Stratified sampling**: Ensured sexual violence cases in both train/test sets
5. **Multiple model comparison**: All 6 models successfully trained with AUC > 0.70
6. **SHAP analysis**: Successfully implemented for all tree models including XGBoost (using native method)
7. **Feature stability**: No zero-variance features; duration_stay_months successfully retained

### What to Avoid (Lessons Learned)
1. **DO NOT create composite features** (dv_recency_score, dv_severity_score, dv_type_count)
   - These were dropped due to perfect multicollinearity (VIF = ∞)
   - They are linear combinations of base features
   
2. **DO NOT create interaction features** (sexual_violence_x_frequency, physical_violence_x_parent, etc.)
   - Also dropped due to multicollinearity
   - Let ML models capture interactions naturally
   
3. **DO NOT create derived flags** (high_risk_dv, chronic_dv)
   - Redundant with base features

### Final Base Feature Set (ACTUAL - All Retained in Day 3)

**For Women (18 features - ALL RETAINED):**
```
Temporal:    dv_12months, dv_6months, dv_3months
Types:       dv_physical, dv_emotional, dv_sexual, dv_economic
Frequency:   dv_frequency (0-4 ordinal)
Perpetrators: perp_intimate_partner, perp_parent, perp_inlaw, perp_other
Help-seeking: sought_help, help_barrier_stigma, help_barrier_fear
Demographics: Age, Household Size, duration_stay_months
```
**Note:** perp_other_family and help_barrier_no_access were dropped in earlier preprocessing due to zero variance, leaving 18 features. All 18 were retained in model training.

**For Children (17 features - ALL RETAINED):**
```
Temporal:    dv_12months, dv_6months, dv_3months
Types:       dv_physical, dv_emotional, dv_sexual, dv_economic
Frequency:   dv_frequency (0-4 ordinal)
Perpetrators: perp_intimate_partner, perp_parent, perp_inlaw, perp_other
Help-seeking: sought_help, help_barrier_stigma, help_barrier_fear
Demographics: Age, gender_numeric
```
**Note:** All 17 features successfully used in all models with no additional drops.

---

## WAVE 2 QUESTIONNAIRE: NEW STRATEGIC ADDITIONS

### Overview of Wave 2 Instrument

**Source**: `For_women_Rohingya_DV.pdf` (KoBoToolbox form)

**Structure**:
1. Same core questions as Wave 1 (demographics, DV exposure, PHQ-9, GAD-7, PCL-5)
2. **15+ NEW questions** strategically added to enhance prediction and understanding
3. All questions available in Bengali translation for field use

### Category 1: Relationship Quality & DV Context (NEW)

**Q1: Partner Relationship Quality**
"How would you describe your current relationship with your husband/partner?"
- □ Very good / Loving and supportive
- □ Good / Generally positive
- □ Fair / Some problems but manageable
- □ Poor / Frequent conflict
- □ Very poor / Constant conflict

*Feature name*: `relationship_quality` (ordinal 0-4)
*Rationale*: May explain false negatives (DV present but good overall relationship reduces MH impact)

**Q2: Forced Unwanted Intimate Acts** (Enhanced sexual violence question)
"Has anyone forced you into unwanted intimate acts?"
- □ Yes
- □ No
- □ Prefer not to answer

*Feature name*: `forced_intimate_acts` (binary), `refused_sexual_q` (flag for non-response analysis)
*Rationale*: More explicit sexual violence measure; "Prefer not to answer" captures stigma

**Q3: Sexual Harassment Perception**
"Do you think there is less sexual harassment in the Rohingya camps compared to other forms of gender-based violence?"
- □ Yes → Why? (multi-select: strict religious values, limited interaction in public spaces, fear of punishment, survivors afraid to report, fear of violence from perpetrator)
- □ No

*Feature names*: `less_sexual_harassment_perception` (binary), reason flags
*Rationale*: Social norms and reporting barriers context

**Q4: Which DV Form Most Severe?**
"Which form of domestic violence do you think is most severe or harmful?"
- □ Physical violence (beating, hitting)
- □ Emotional or psychological violence (insulting, threatening, humiliation)
- □ Economic violence (controlling money or resources)
- □ Sexual violence (forced sex or unwanted touching)

*Feature name*: `perceived_worst_dv_type` (categorical)
*Rationale*: Subjective severity may differ from actual impact; helps interpret objective DV measures

### Category 2: Coping Strategies (NEW)

**Q5: Stress Coping Methods** (Multi-select)
"When you feel stressed or upset, what do you usually do?"
- □ Pray / Read religious texts
- □ Talk to family or friends
- □ Try to solve the problem
- □ Try not to think about it
- □ Get angry or irritable
- □ Use substances (tobacco, betel nut, etc.)
- □ Physical activity or work
- □ Sleep or rest
- □ Seek professional help

*Feature names*: 9 binary variables (`coping_religious`, `coping_social_support`, `coping_problem_solving`, `coping_avoidance`, `coping_anger`, `coping_substances`, `coping_activity`, `coping_sleep`, `coping_professional`)
*Composite*: `adaptive_coping_count` (religious + social + problem-solving + activity + professional)
*Rationale*: Distinguish adaptive vs maladaptive coping; may explain resilience (false negatives)

**Q6: Help Effectiveness** (For those who sought help)
"How helpful was the support you received?"
- □ Made things much worse
- □ Made things somewhat worse
- □ No change
- □ Somewhat helpful
- □ Very helpful

*Feature name*: `help_effectiveness` (ordinal -2 to +2)
*Rationale*: Explains help-seeking paradox from Wave 1 SHAP (help-seeking was risk factor, likely because help was ineffective)

**Q7: Nighttime Sleep Duration** (For BOTH women and children)
"On average, how many hours do you sleep at night?"
- □ Less than 5 hours
- □ 5-6 hours
- □ 7-8 hours
- □ More than 8 hours

*Feature name*: `sleep_duration` (ordinal 0-3)
*Rationale*: Sleep disturbance is core symptom of depression, anxiety, and PTSD; also protective factor when adequate; highly actionable intervention target

**Q8: Physical Activity Status** (For BOTH women and children)
"Do you engage in prolonged physical activities (such as walking, work, or exercise)?"
- □ No
- □ Yes → How often?
  - □ Daily
  - □ Weekly (at least once per week)
  - □ Monthly (less than weekly)

*Feature names*: `physical_activity` (binary 0/1), `activity_frequency` (ordinal 0-3 where 0=None, 1=Monthly, 2=Weekly, 3=Daily)
*Rationale*: Physical activity is protective factor for mental health; modifiable intervention target; may explain resilience in high-DV/low-MH cases

### Category 3: Socio-Political Context & Displacement Trauma (NEW ENTIRE SECTION)

**Q7: Camp Belonging**
"I feel that I belong to the place where I currently live (the camp/community)"
- Strongly Disagree → Strongly Agree (5-point Likert)

*Feature name*: `camp_belonging` (ordinal 1-5)

**Q8: Past Month Stressors** (Multi-item, frequency scale)
"In the past month, how often have you experienced any of the following?"
- Never / Rarely / Sometimes / Often / Always
  - Feeling unsafe in your shelter
  - Worried you might be forced to return to Myanmar
  - Not enough food for your family
  - Unable to access needed healthcare
  - Conflicts with neighbors or camp residents

*Feature names*: `unsafe_shelter_freq`, `return_worry_freq`, `food_insecurity_freq`, `healthcare_access_freq`, `neighbor_conflict_freq` (each ordinal 0-4)
*Composite*: `camp_stressor_total` (sum of 5 items, range 0-20)

**Q9: Functional Disability** (WHO Disability Assessment Schedule 2.0 adapted)
"In the past 30 days, how much difficulty did you have in..."
- None / Mild / Moderate / Severe / Extreme
  - Standing for long periods such as 30 minutes
  - Taking care of household responsibilities
  - Learning a new task
  - Joining in community activities
  - Concentrating on doing something for ten minutes
  - How much emotionally affected by health problems

*Feature names*: 6 individual items (ordinal 0-4)
*Composite*: `functional_disability_score` (sum, range 0-24)
*Rationale*: Functional impairment may mediate DV→MH relationship

**Q10: Return to Myanmar Wishes**
"I want to return to Myanmar if it becomes safe for me and my family"
- Strongly Disagree → Strongly Agree (5-point Likert)

"If you could live safely and freely in Myanmar, do you think your mental well-being would improve?"
- □ Yes, I would feel much better mentally
- □ Somewhat better
- □ No change
- □ Worse than now
- □ I am not sure

*Feature names*: `return_desire` (ordinal), `return_mh_expectation` (ordinal)

**Q11: Pre-Displacement Trauma Exposure** (Multi-select checklist)
"Before coming to Bangladesh, did you or your family experience any of the following?"
- □ Witnessed killing of community members
- □ Family members killed or disappeared
- □ Home or property destroyed
- □ Forced labor
- □ Arbitrary detention
- □ Torture or severe beatings
- □ Sexual violence
- □ Denied emergency medical care
- □ Children prevented from attending school
- □ None of these
- □ I was never in Myanmar
- □ Prefer not to answer

*Feature names*: 9 binary trauma exposure variables
*Composite*: `pre_displacement_trauma_count` (sum 0-9)
*Rationale*: MAJOR unmeasured confounder in Wave 1; likely explains many false negatives (high DV but MH driven by Myanmar trauma, not current DV)

**Q12: Myanmar Memory Impact**
"How often did you have nightmares or unwanted memories about events in Myanmar?"
- Daily / Weekly / Monthly / Never / I was never in Myanmar

"How much do memories or experiences from Myanmar affect your current daily life?"
- Not at all → Extremely (5-point scale)

"Which affects your current mental health more: experiences in Myanmar or experiences in the camp?"
- □ Mostly Myanmar experiences
- □ Mostly camp experiences
- □ Both equally
- □ Not sure

*Feature names*: `myanmar_nightmare_freq` (ordinal), `myanmar_memory_impact` (ordinal), `myanmar_vs_camp_effect` (categorical)
*Rationale*: Partition MH variance between past trauma vs current camp stressors

**Q13: Trust & Political Views**
"I trust officials or institutions in Myanmar to protect my rights" (5-point Likert)
"I believe Rohingya people should have the right to vote and be represented in government" (5-point Likert)
"I feel hopeful about the future for my children" (5-point Likert)
"I feel safe discussing my political views openly here" (5-point Likert)

*Feature names*: `trust_myanmar`, `voting_rights_belief`, `hope_for_children`, `political_safety` (each ordinal 1-5)
*Composite*: `political_hopelessness` (reverse-coded composite)

**Q14: Religious Practice & Mental Strength**
"How would you describe yourself?"
- □ Non-practising / secular / atheist
- □ Not very religious
- □ Somewhat religious
- □ Religious
- □ Very religious

"Do you think your religious beliefs make you mentally strong?"
- Yes always / Sometimes / Rarely / No not at all / I am not sure

*Feature names*: `religiosity` (ordinal 0-4), `religion_mental_strength` (ordinal)
*Rationale*: Resilience factor; may interact with coping strategies

### Updated Feature Count for Wave 2

**Women:**
- 18 base DV features (Wave 1)
- 1 relationship quality
- 2 enhanced sexual violence
- 9 coping strategies (+ 1 composite)
- 1 help effectiveness
- 1 camp belonging
- 5 camp stressors (+ 1 composite)
- 6 functional disability items (+ 1 composite)
- 2 return to Myanmar
- 9 pre-displacement trauma (+ 1 composite)
- 3 Myanmar memory impact
- 4 political/trust items (+ 1 composite)
- 2 religious practice
- **TOTAL: ~55-60 individual features + 5 composites**

**Children:** Same structure, expected ~50-55 features

### Feature Engineering for Wave 2 Analysis

**Priority 1 (Add to base models for validation):**
- All base 18/17 features (identical to Wave 1)

**Priority 2 (Test incremental value):**
- Pre-displacement trauma count (likely MAJOR predictor)
- Adaptive coping count
- Camp stressor total
- Functional disability score
- Myanmar memory impact

**Priority 3 (Exploratory / manuscript discussion):**
- Relationship quality
- Help effectiveness (mediation analysis)
- Political hopelessness
- Religious coping interaction

### How to Process Wave 2 Data (Step-by-Step)

**Step 1: Replicate Wave 1 cleaning**
```python
# Use Code/day1_new.py as template
# Create identical 18/17 base features in EXACT order
# Apply same DataCleaner transformations
```

**Step 2: Create new Wave 2 features**
```python
# Coping strategies (9 binary variables)
df['coping_religious'] = df['coping_question'].str.contains('Pray|Read religious', case=False, na=False).astype(int)
# ... (8 more coping variables)
df['adaptive_coping_count'] = df[['coping_religious', 'coping_social_support',
                                    'coping_problem_solving', 'coping_activity',
                                    'coping_professional']].sum(axis=1)

# Pre-displacement trauma (9 binary + composite)
trauma_vars = ['trauma_witnessed_killing', 'trauma_family_killed', 'trauma_home_destroyed', ...]
df['pre_displacement_trauma_count'] = df[trauma_vars].sum(axis=1)

# Camp stressors (5 ordinal + composite)
stressor_map = {'Never': 0, 'Rarely': 1, 'Sometimes': 2, 'Often': 3, 'Always': 4}
df['unsafe_shelter_freq'] = df['unsafe_question'].map(stressor_map)
# ... (4 more stressors)
df['camp_stressor_total'] = df[['unsafe_shelter_freq', 'return_worry_freq', ...]].sum(axis=1)
```

**Step 3: Verify feature alignment**
```python
# CRITICAL: Features must be in EXACT same order as Wave 1 for model application
locked_models = pickle.load('wave1_LOCKED_models_2025-11-22.pkl')
wave1_features_women = locked_models['women_features']

# Check alignment
assert all(feat in wave2_women.columns for feat in wave1_features_women), "Missing Wave 1 features!"
```

**Step 4: Apply locked models (Priority 1)**
```python
# Extract ONLY the 18 Wave 1 features
X_val_women = wave2_women[wave1_features_women]

# Scale using Wave 1 scaler
X_val_scaled = locked_models['primary_model']['scaler_women'].transform(X_val_women)

# Predict
pred_proba = locked_models['primary_model']['model_women'].predict_proba(X_val_scaled)[:, 1]
```

**Step 5: Test new predictors (Priority 2)**
```python
# Compare performance: Base model vs Base + New predictors
expanded_features = wave1_features_women + ['pre_displacement_trauma_count',
                                             'adaptive_coping_count',
                                             'camp_stressor_total']

# Train new model on Wave 2
# Compare AUC: base_only vs expanded
```

---

## PHASE 1: PRE-FIELD INTENSIVE WORK (Days 1-7)

You have 7 days before field deployment. Here's what to accomplish:

---

### Day 1: Complete Re-Analysis of Wave 1 Data

**Morning: Re-run Data Cleaning & Feature Engineering WITHOUT Composite Features**

Create a new unified script that:
1. Loads raw Wave 1 data
2. Cleans and standardizes
3. Creates ONLY base features (no composites, no interactions)
4. Calculates mental health scores
5. Saves clean datasets

```python
# Key change: Do NOT create these features:
# - dv_recency_score (dropped)
# - dv_severity_score (dropped)
# - dv_type_count (dropped)
# - high_risk_dv (dropped)
# - All interaction features (dropped)

# Create ONLY (ACTUAL features used - after dropping zero-variance):
base_features_women = [
    'dv_12months', 'dv_6months', 'dv_3months',
    'dv_physical', 'dv_emotional', 'dv_sexual', 'dv_economic',
    'dv_frequency',
    'perp_intimate_partner', 'perp_parent', 'perp_inlaw', 'perp_other',
    'sought_help', 'help_barrier_stigma', 'help_barrier_fear',
    'Age', 'Household Size', 'duration_stay_months'
]  # 18 features

base_features_children = [
    'dv_12months', 'dv_6months', 'dv_3months',
    'dv_physical', 'dv_emotional', 'dv_sexual', 'dv_economic',
    'dv_frequency',
    'perp_intimate_partner', 'perp_parent', 'perp_inlaw', 'perp_other',
    'sought_help', 'help_barrier_stigma', 'help_barrier_fear',
    'Age', 'gender_numeric'
]  # 17 features

# Note: perp_other_family and help_barrier_no_access were dropped due to zero variance
```

**Afternoon: Verify VIF and Correlations**

Run multicollinearity check on base features only:
- Target: All VIF < 10
- Document any remaining high correlations (|ρ| > 0.80)

**Deliverables Day 1:**
- `output/women_wave1_FINAL.csv`
- `output/children_wave1_FINAL.csv`
- `output/vif_check_base_features.csv`
- `output/correlation_matrix_base_features.png`

---

### Day 3: Machine Learning Model Training (✅ COMPLETED)

**Trained 6 ML Models Successfully**

```python
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

models = {
    'Elastic_Net': LogisticRegression(penalty='elasticnet', solver='saga', l1_ratio=0.5, max_iter=5000, class_weight='balanced'),
    'Random_Forest': RandomForestClassifier(n_estimators=500, max_depth=10, min_samples_leaf=5, random_state=42, class_weight='balanced'),
    'SVM': SVC(kernel='rbf', probability=True, random_state=42, class_weight='balanced'),
    'GBM': GradientBoostingClassifier(n_estimators=200, max_depth=5, learning_rate=0.05, random_state=42),
    'XGBoost': XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.05, random_state=42, eval_metric='logloss'),
    'CatBoost': CatBoostClassifier(iterations=200, depth=5, learning_rate=0.05, random_state=42, verbose=0)
}
```

**Results:** All features retained (18/18 women, 17/17 children); All models achieved AUC > 0.70

**Use 5-Fold Stratified Cross-Validation**

```python
from sklearn.model_selection import StratifiedKFold, cross_val_score

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, model in models.items():
    # Cross-validation scores
    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=cv, scoring='roc_auc')
    print(f"{name}: CV AUC = {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
```

**Handle Class Imbalance**

Use SMOTE for training (since 77% women have MH condition):
```python
from imblearn.over_sampling import SMOTE

smote = SMOTE(random_state=42, k_neighbors=5)
X_train_balanced, y_train_balanced = smote.fit_resample(X_train_scaled, y_train)
```

**Calculate Extended Metrics**

For each model, calculate:
- AUC-ROC
- Accuracy
- Precision
- Recall (Sensitivity)
- Specificity
- F1-Score
- Brier Score (calibration)
- Log Loss

**Deliverables Day 3:**
- `output/models/all_trained_models.pkl`
- `output/models/feature_tracking.csv`
- `output/performance/model_comparison_all_metrics.csv`
- `output/figures/roc_curves_women.png`
- `output/figures/roc_curves_children.png`
- `output/figures/model_performance_comparison.png`
- `output/figures/comprehensive_metrics_heatmap.png`

---

### Day 4: SHAP Analysis & Feature Importance (✅ COMPLETED)

**SHAP Analysis Successfully Completed on 4 Tree-Based Models**

**Key Technical Achievement:** XGBoost analysis used native `pred_contribs=True` method to bypass TreeExplainer compatibility issues.

```python
import shap
import xgboost as xgb

# Standard TreeSHAP for Random Forest, CatBoost, GBM
explainer = shap.TreeExplainer(model, data=background, feature_names=features)
shap_values = explainer.shap_values(X_scaled, check_additivity=False)

# Native XGBoost method (bypasses SHAP library)
booster = xgboost_model.get_booster()
shap_values_xgb = booster.predict(
    xgb.DMatrix(X_scaled, feature_names=features),
    pred_contribs=True
)[:, :-1]  # Drop bias column
```

**Consensus Feature Importance Calculation**

```python
# Combine Elastic Net coefficients + SHAP from 4 tree models
# Normalize each method to 0-1 scale
# Calculate mean importance across 5 methods
# Rank by consensus importance
```

**Results:**
- **Women Top 5:** dv_6months, dv_frequency, Household Size, duration_stay_months, Age
- **Children Top 5:** sought_help, Age, dv_economic, dv_frequency, help_barrier_stigma

**Deliverables Day 4:**
- `output/elastic_net/coefficients_women.csv`
- `output/elastic_net/coefficients_children.csv`
- `output/shap/shap_values_women_random_forest.npy`
- `output/shap/shap_values_women_xgboost.npy`
- `output/shap/shap_values_women_catboost.npy`
- `output/shap/shap_values_women_gbm.npy`
- `output/shap/shap_values_children_*.npy` (4 files)
- `output/shap/tables/importance_*.csv` (8 files, 4 models × 2 populations)
- `output/shap/tables/feature_importance_comparison_women.csv`
- `output/shap/tables/feature_importance_comparison_children.csv`
- `output/shap/figures/shap_summary_women_random_forest.png`
- `output/shap/figures/shap_summary_children_random_forest.png`
- `output/shap/figures/feature_importance_unified.png`
- `output/shap/day4_summary_report.txt`

---

### Day 5: Lock Models & Prepare Validation Framework

**CRITICAL: Lock Wave 1 Models Before Field Deployment**

```python
import pickle
import json
from datetime import date

# Define locked model package
locked_models = {
    # Primary model (Elastic Net)
    'primary_model': {
        'name': 'Elastic_Net',
        'model_women': elastic_net_women,
        'model_children': elastic_net_children,
        'scaler_women': scaler_women,
        'scaler_children': scaler_children,
        'rationale': 'Pre-specified for interpretability and screening tool derivation'
    },
    
    # Secondary models
    'secondary_models': {
        'Random_Forest_women': rf_women,
        'Random_Forest_children': rf_children,
        'CatBoost_women': catboost_women,
        'CatBoost_children': catboost_children,
        'XGBoost_women': xgboost_women,
        'XGBoost_children': xgboost_children
    },
    
    # Feature specifications
    'women_features': base_features_women,
    'children_features': base_features_children,
    
    # Metadata
    'lock_date': str(date.today()),
    'wave1_performance': {
        'women_elastic_net_auc': 0.826,
        'women_rf_auc': 0.803,
        'children_elastic_net_auc': 0.781,
        'children_rf_auc': 0.789
    },
    
    # Analysis specifications
    'primary_outcome': 'any_mh_condition',
    'secondary_outcomes': ['depression', 'anxiety', 'ptsd']
}

# Save locked models
filename = f'wave1_LOCKED_models_{date.today()}.pkl'
with open(filename, 'wb') as f:
    pickle.dump(locked_models, f, protocol=4)

print(f"✓ Models locked: {filename}")
print("⚠️ DO NOT RETRAIN OR MODIFY THESE MODELS!")
```

**Create Validation Analysis Script Template**

Pre-write the validation script that will be run on Wave 2 data:
- Load locked models
- Apply to Wave 2 data
- Calculate all metrics
- Generate comparison tables

**Deliverables Day 5:**
- `wave1_LOCKED_models_YYYY-MM-DD.pkl`
- `scripts/validation_analysis_template.py`
- `output/model_lock_documentation.txt`

---

### Day 6: Interview Sampling Strategy & Field Materials (REVISED)

**Interview Sampling Based on Wave 2 Observable Criteria**

Since this is an independent validation cohort (NOT following up Wave 1 participants), use **field-calculable criteria** from Wave 2 survey responses:

```
FIELD SCORING (Calculate immediately after each Wave 2 survey):

DV EXPOSURE SCORE (0-8 points):
+ Number of DV types endorsed (0-4: physical, emotional, sexual, economic)
+ Frequency code: None=0, Rarely=1, Sometimes=2, Often=3, Very often=4

MENTAL HEALTH SEVERITY:
+ PHQ-9 TOTAL: Sum of 9 items (0-27)
+ GAD-7 TOTAL: Sum of 7 items (0-21)
+ PCL-5 TOTAL: Sum of 20 items (0-80)
+ ANY_MH: Flag if PHQ-9 ≥10 OR GAD-7 ≥10 OR PCL-5 ≥33

PRE-DISPLACEMENT TRAUMA COUNT:
+ Count Myanmar trauma types endorsed (checklist: 0-9)

COPING STRATEGIES:
+ Count adaptive methods (religious + social + problem-solving + activity + professional)
```

**Interview Categories (REVISED for Wave 2):**

| Category | Observable Criteria | Target n | Purpose |
|----------|---------------------|----------|---------|
| **A: High DV + High MH** | DV score ≥5 AND ANY_MH=Yes | 5-6 | Typical DV→MH pattern (true positives) |
| **B: Low DV + High MH** | DV score ≤2 AND ANY_MH=Yes | 4-5 | Non-DV pathways (false negatives from Wave 1) |
| **C: High DV + Low MH** | DV score ≥5 AND ANY_MH=No | 4-5 | Resilience factors (false positives from Wave 1) |
| **D: High Myanmar Trauma** | Pre-displacement trauma ≥5 types | 3-4 | Past trauma vs current DV impact |
| **E: Help-Seekers** | Sought help = Yes | 3-4 | Help-seeking experiences + effectiveness |
| **F: High Adaptive Coping** | Adaptive coping count ≥4 | 2-3 | Resilience mechanisms |
| **G: Sexual Violence** | Forced intimate acts = Yes (if willing) | 2-3 | Severe DV experiences (handle sensitively) |

**Total: 23-30 interviews**

**Rationale for Category Changes:**
- Categories A-C same as original plan (test model patterns)
- **NEW Category D**: Tests hypothesis that Myanmar trauma is major unmeasured confounder explaining Wave 1 false negatives
- **NEW Category F**: Identifies resilience mechanisms (adaptive coping) for qualitative exploration
- **NEW Category G**: Enhanced sexual violence question may identify cases who refused original question; interview only if participant explicitly consents to discuss sensitive topic

**Create Field Team Materials:**

1. **Survey Instrument**: `For_women_Rohingya_DV.pdf` (already prepared, 18 pages with Bengali translation)
2. **Interview Eligibility Scoring Card** (updated criteria below)
3. **Daily Sampling Tracker** (monitor category quotas to ensure diverse sampling)
4. **Data Entry Protocol** with new variable names and validation rules
5. **Sensitive Topic Protocol** for Category G interviews (trauma-informed approach)

**Updated Field Team Interview Eligibility Card:**

```
═══════════════════════════════════════════════════════════════
    INTERVIEW ELIGIBILITY - WAVE 2 (INDEPENDENT COHORT)
═══════════════════════════════════════════════════════════════

STEP 1: Calculate DV Score
□ DV types endorsed (0-4): ___
□ Frequency code (0-4): ___
→ DV SCORE = ___ (sum, range 0-8)

STEP 2: Calculate Mental Health Scores
□ PHQ-9 total (0-27): ___
□ GAD-7 total (0-21): ___
□ PCL-5 total (0-80): ___
→ ANY_MH? (YES if any score above cutoff): ___

STEP 3: Count Pre-Displacement Trauma
□ Number of Myanmar trauma types (0-9): ___

STEP 4: Count Adaptive Coping Strategies
□ Religious/prayer: ___
□ Talk to family/friends: ___
□ Problem-solving: ___
□ Physical activity: ___
□ Seek professional help: ___
→ ADAPTIVE COPING COUNT (0-5): ___

STEP 5: Assign Interview Category

□ Category A: DV ≥5 AND ANY_MH=Yes → High DV + High MH
□ Category B: DV ≤2 AND ANY_MH=Yes → Low DV + High MH (resilience?)
□ Category C: DV ≥5 AND ANY_MH=No → High DV + Low MH (protected?)
□ Category D: Myanmar trauma ≥5 → Past trauma impact
□ Category E: Sought help = Yes → Help-seeking experiences
□ Category F: Adaptive coping ≥4 → Resilience mechanisms
□ Category G: Forced intimate acts = Yes → Sexual violence (ask sensitive consent)

□ Not eligible for interview this time

STEP 6: If Eligible
- Explain purpose: "We're learning about mental health and support needs"
- Ask separate verbal consent for interview (different from survey consent)
- Schedule within 3-5 days while memory fresh
- Record contact info securely

═══════════════════════════════════════════════════════════════
```

**Deliverables Day 6:**
- `For_women_Rohingya_DV.pdf` (already exists - KoBoToolbox form)
- `field_materials/Interview_Eligibility_Card_Wave2.pdf` (updated criteria)
- `field_materials/Daily_Sampling_Tracker.xlsx` (quota monitoring)
- `field_materials/Data_Entry_Protocol_Wave2.pdf` (new variable names)
- `field_materials/Sensitive_Topic_Protocol.pdf` (trauma-informed interviewing guidelines)

---

### Day 7: Write Introduction & Methods Draft

**Introduction Outline:**

1. **Global burden** of mental health in displaced populations
2. **Rohingya context** - persecution, displacement, camp conditions
3. **DV-mental health link** in humanitarian settings
4. **Gap**: No validated screening tools for this population
5. **ML approach** - advantages over traditional methods
6. **Study aims**: Develop and externally validate screening tool

**Methods Sections to Draft:**

1. **Study Design & Setting**
   - Dual-cohort cross-sectional design
   - Study adaptation paragraph (why changed from longitudinal)
   - Camp description

2. **Participants**
   - Inclusion/exclusion criteria
   - Wave 1 and Wave 2 recruitment
   - Sample size justification

3. **Measures**
   - DV exposure assessment
   - PHQ-9, GAD-7, PCL-5 (with psychometric properties)
   - New strategic additions with rationale

4. **Statistical Analysis**
   - Traditional analysis (descriptive, chi-square, logistic regression)
   - ML models (6 algorithms with hyperparameters)
   - Model evaluation metrics
   - External validation approach
   - SHAP analysis
   - Qualitative analysis

5. **Ethical Considerations**

**Key Methods Language:**

> "We pre-specified elastic net logistic regression as the primary model because interpretability is required to derive a practical screening tool with explicit coefficient-based weights. Random Forest, CatBoost, XGBoost, SVM, and GBM were used secondarily for comprehensive model comparison and SHAP-based feature importance analysis."

> "This study was originally designed as a prospective longitudinal cohort. However, large-scale population movements within camps made longitudinal tracking infeasible. We adapted to a dual-cohort design with temporal external validation, which offers methodological advantages: true external validation avoids optimism bias, temporal separation tests stability, and independent samples better represent the target population."

**Deliverables Day 7:**
- `manuscript/01_Introduction_DRAFT.docx`
- `manuscript/02_Methods_DRAFT.docx`
- `manuscript/References_Collected.bib`

---

## PHASE 2: FIELD DATA COLLECTION (Days 8-21)

### Field Team Responsibilities

**Daily Survey Targets:**

| Days | Surveys/Day | Cumulative | Interviews |
|------|-------------|------------|------------|
| 8-9 | 30-35 | 60-70 | 0 |
| 10-16 | 35-40 | 305-350 | 0 |
| 17-21 | 30-35 + interviews | 450-525 | 22-28 |

**Geographic Strategy:**
- Recruit from **different camp blocks than Wave 1**
- Stay within **same camp system** (similar service environment)
- Record camp block for each participant

**Quality Control:**
- 10% random re-interviews for reliability
- Daily data entry check
- Weekly team debrief

### Your Parallel Work During Field Collection (Days 8-21)

**Days 8-10: Complete Development Results Section**

Write up Wave 1 findings:
- Table 1: Sample characteristics (demographics, DV exposure, MH outcomes)
- Table 2: Model performance comparison (6 models × multiple metrics)
- Table 3: Feature importance rankings across methods
- Figure 1: Prevalence comparison (women vs children)
- Figure 2: ROC curves for all models
- Figure 3: SHAP summary plots

**Days 11-14: Literature Review & Background**

Comprehensive review of:
- ML for mental health prediction in LMIC
- DV-mental health associations in refugees
- Screening tool validation studies
- Rohingya mental health literature

**Days 15-18: Create All Publication-Quality Tables**

- Table 4: Elastic Net coefficients with 95% CI
- Table 5: Effect sizes for key predictors
- Table 6: Calibration metrics

**Days 19-21: Prepare Validation Pipeline**

- Finalize validation analysis script
- Create data cleaning protocol for Wave 2
- Prepare visualization templates

---

## PHASE 3: POST-FIELD ANALYSIS (Days 22-45)

### Days 22-24: Wave 2 Data Cleaning

**Apply Identical Cleaning as Wave 1:**

```python
def clean_wave2_data(df):
    """
    Apply exact same cleaning steps as Wave 1
    """
    # 1. Standardize column names
    df.columns = df.columns.str.strip()
    
    # 2. Remove Bengali text
    # ... (same as Wave 1)
    
    # 3. Fix outliers using same rules
    # Age outlier: if Age > 100, likely typo
    
    # 4. Create features in EXACT SAME ORDER
    # This is critical for model application
    
    return df
```

**Create New Features for Wave 2 Strategic Additions:**

See complete feature engineering code in "WAVE 2 QUESTIONNAIRE: NEW STRATEGIC ADDITIONS" section above.

**Priority order for feature creation:**

```python
# Priority 1: Create all 18/17 base features (identical to Wave 1)
# Use Code/day1_new.py as template - MUST be exact match for model application

# Priority 2: Create new strategic features
# Relationship quality (ordinal 0-4)
relationship_map = {'Very poor / Constant conflict': 0, 'Poor / Frequent conflict': 1,
                    'Fair / Some problems but manageable': 2, 'Good / Generally positive': 3,
                    'Very good / Loving and supportive': 4}
df['relationship_quality'] = df['relationship_question'].map(relationship_map)

# Coping strategies (9 binary variables + composite)
df['coping_religious'] = df['coping_multiselect'].str.contains('Pray|Read religious', case=False, na=False).astype(int)
df['coping_social_support'] = df['coping_multiselect'].str.contains('Talk to family|friends', case=False, na=False).astype(int)
df['coping_problem_solving'] = df['coping_multiselect'].str.contains('Try to solve', case=False, na=False).astype(int)
df['coping_avoidance'] = df['coping_multiselect'].str.contains('Try not to think', case=False, na=False).astype(int)
df['coping_anger'] = df['coping_multiselect'].str.contains('angry|irritable', case=False, na=False).astype(int)
df['coping_substances'] = df['coping_multiselect'].str.contains('substances|tobacco|betel', case=False, na=False).astype(int)
df['coping_activity'] = df['coping_multiselect'].str.contains('Physical activity|work', case=False, na=False).astype(int)
df['coping_sleep'] = df['coping_multiselect'].str.contains('Sleep|rest', case=False, na=False).astype(int)
df['coping_professional'] = df['coping_multiselect'].str.contains('professional help', case=False, na=False).astype(int)

df['adaptive_coping_count'] = df[['coping_religious', 'coping_social_support',
                                    'coping_problem_solving', 'coping_activity',
                                    'coping_professional']].sum(axis=1)

# Pre-displacement trauma (9 binary + composite) - MAJOR NEW PREDICTOR
trauma_vars = ['trauma_witnessed_killing', 'trauma_family_killed', 'trauma_home_destroyed',
               'trauma_forced_labor', 'trauma_detention', 'trauma_torture',
               'trauma_sexual_violence', 'trauma_denied_medical', 'trauma_school_prevented']

for trauma_col in trauma_vars:
    # Parse from multi-select checklist question
    df[trauma_col] = df['myanmar_trauma_checklist'].str.contains(trauma_col.replace('trauma_', ''),
                                                                   case=False, na=False).astype(int)

df['pre_displacement_trauma_count'] = df[trauma_vars].sum(axis=1)

# Camp stressors (5 ordinal + composite)
stressor_freq_map = {'Never': 0, 'Rarely': 1, 'Sometimes': 2, 'Often': 3, 'Always': 4}
df['unsafe_shelter_freq'] = df['unsafe_shelter_question'].map(stressor_freq_map)
df['return_worry_freq'] = df['return_worry_question'].map(stressor_freq_map)
df['food_insecurity_freq'] = df['food_question'].map(stressor_freq_map)
df['healthcare_access_freq'] = df['healthcare_question'].map(stressor_freq_map)
df['neighbor_conflict_freq'] = df['conflict_question'].map(stressor_freq_map)

df['camp_stressor_total'] = df[['unsafe_shelter_freq', 'return_worry_freq',
                                  'food_insecurity_freq', 'healthcare_access_freq',
                                  'neighbor_conflict_freq']].sum(axis=1)

# Functional disability (6 items + composite)
disability_map = {'None': 0, 'Mild': 1, 'Moderate': 2, 'Severe': 3, 'Extreme': 4}
df['disability_standing'] = df['standing_difficulty'].map(disability_map)
df['disability_household'] = df['household_difficulty'].map(disability_map)
df['disability_learning'] = df['learning_difficulty'].map(disability_map)
df['disability_community'] = df['community_difficulty'].map(disability_map)
df['disability_concentration'] = df['concentration_difficulty'].map(disability_map)
df['disability_emotional'] = df['emotional_impact'].map(disability_map)

df['functional_disability_score'] = df[['disability_standing', 'disability_household',
                                          'disability_learning', 'disability_community',
                                          'disability_concentration', 'disability_emotional']].sum(axis=1)

# Myanmar memory impact (3 ordinal)
nightmare_map = {'Never': 0, 'Monthly': 1, 'Weekly': 2, 'Daily': 3, 'I was never in Myanmar': np.nan}
df['myanmar_nightmare_freq'] = df['nightmare_question'].map(nightmare_map)

impact_map = {'Not at all': 0, 'A little bit': 1, 'Moderately': 2, 'Quite a bit': 3, 'Extremely': 4}
df['myanmar_memory_impact'] = df['memory_impact_question'].map(impact_map)

myanmar_effect_map = {'Mostly Myanmar experiences': 2, 'Both equally': 1, 'Mostly camp experiences': 0, 'Not sure': np.nan}
df['myanmar_vs_camp_effect'] = df['myanmar_vs_camp_question'].map(myanmar_effect_map)

# Political hopelessness (4 items + composite, reverse-coded)
likert_map = {'Strongly Disagree': 1, 'Disagree': 2, 'Neutral': 3, 'Agree': 4, 'Strongly Agree': 5}
df['trust_myanmar'] = df['trust_question'].map(likert_map)
df['voting_rights_belief'] = df['voting_question'].map(likert_map)
df['hope_for_children'] = df['hope_question'].map(likert_map)
df['political_safety'] = df['safety_question'].map(likert_map)

# Reverse-code for hopelessness (higher = more hopeless)
df['political_hopelessness'] = (6 - df['hope_for_children']) + (6 - df['political_safety'])

# Religious practice (2 ordinal)
religiosity_map = {'Non-practising / secular / atheist': 0, 'Not very religious': 1,
                   'Somewhat religious': 2, 'Religious': 3, 'Very religious': 4}
df['religiosity'] = df['religiosity_question'].map(religiosity_map)

religion_strength_map = {'No, not at all': 0, 'Rarely': 1, 'Sometimes': 2, 'Yes, always': 3, 'I am not sure': np.nan}
df['religion_mental_strength'] = df['religion_strength_question'].map(religion_strength_map)
```

**Deliverables Days 22-24:**
- `output/wave2/women_wave2_cleaned.csv`
- `output/wave2/children_wave2_cleaned.csv`
- `output/wave2/data_quality_report_wave2.txt`

---

### Days 25-28: Apply Locked Models & Calculate Validation Metrics

**Load and Apply Locked Models:**

```python
import pickle

# Load locked models
with open('wave1_LOCKED_models_YYYY-MM-DD.pkl', 'rb') as f:
    locked = pickle.load(f)

print(f"Models locked on: {locked['lock_date']}")

# Extract models
elastic_net_women = locked['primary_model']['model_women']
scaler_women = locked['primary_model']['scaler_women']

# Prepare Wave 2 features in EXACT order
X_val_women = wave2_women[locked['women_features']]

# Scale and predict
X_val_women_scaled = scaler_women.transform(X_val_women)
pred_proba_women = elastic_net_women.predict_proba(X_val_women_scaled)[:, 1]
```

**Calculate Comprehensive Validation Metrics:**

```python
from sklearn.metrics import (
    roc_auc_score, accuracy_score, precision_score, recall_score,
    f1_score, brier_score_loss, log_loss, confusion_matrix
)

def calculate_all_metrics(y_true, y_pred_proba, threshold=0.5):
    y_pred = (y_pred_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    
    return {
        'AUC': roc_auc_score(y_true, y_pred_proba),
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred),
        'Recall': recall_score(y_true, y_pred),  # Sensitivity
        'Specificity': tn / (tn + fp),
        'F1': f1_score(y_true, y_pred),
        'PPV': tp / (tp + fp) if (tp + fp) > 0 else 0,
        'NPV': tn / (tn + fn) if (tn + fn) > 0 else 0,
        'Brier': brier_score_loss(y_true, y_pred_proba),
        'Log_Loss': log_loss(y_true, y_pred_proba)
    }
```

**Bootstrap Confidence Intervals:**

```python
def bootstrap_ci(y_true, y_pred_proba, metric_func, n_bootstrap=1000, ci=95):
    scores = []
    n = len(y_true)
    
    for _ in range(n_bootstrap):
        idx = np.random.randint(0, n, n)
        try:
            score = metric_func(y_true.iloc[idx], y_pred_proba[idx])
            scores.append(score)
        except:
            continue
    
    lower = np.percentile(scores, (100-ci)/2)
    upper = np.percentile(scores, 100 - (100-ci)/2)
    
    return np.mean(scores), lower, upper
```

**Calibration Analysis:**

```python
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression

def calculate_calibration(y_true, y_pred_proba):
    # Calibration curve
    prob_true, prob_pred = calibration_curve(y_true, y_pred_proba, n_bins=10)
    
    # Calibration slope and intercept (Cox method)
    eps = 1e-10
    logit_pred = np.log((y_pred_proba + eps) / (1 - y_pred_proba + eps))
    
    calib_model = LogisticRegression(penalty=None, solver='lbfgs')
    calib_model.fit(logit_pred.reshape(-1, 1), y_true)
    
    slope = calib_model.coef_[0][0]
    intercept = calib_model.intercept_[0]
    
    return slope, intercept, prob_true, prob_pred
```

**Deliverables Days 25-28:**
- `output/validation/validation_metrics_all_models.csv`
- `output/validation/calibration_analysis.csv`
- `output/figures/roc_curves_validation.png`
- `output/figures/calibration_plots.png`

---

### Days 29-31: Cross-Cohort Stability & SHAP Comparison

**Compare Feature Importance Across Two Independent Cohorts:**

**IMPORTANT**: This is NOT "temporal stability" in the longitudinal sense (we don't have follow-up of same people). This is **cross-cohort stability** - testing if the same features remain important when models are applied to a different camp population collected months later. High correlation indicates the screening tool is robust and transportable across subpopulations.

```python
from scipy.stats import spearmanr

# Load Wave 1 SHAP values
shap_w1 = np.load('output/shap/shap_values_women_rf.npy')
importance_w1 = np.abs(shap_w1).mean(axis=0)

# Calculate Wave 2 SHAP values
explainer = shap.TreeExplainer(locked['secondary_models']['Random_Forest_women'])
shap_w2 = explainer.shap_values(X_val_women)

# Handle list format for binary classification
if isinstance(shap_w2, list):
    shap_w2 = shap_w2[1]

importance_w2 = np.abs(shap_w2).mean(axis=0)

# Calculate Spearman correlation
rho, p_value = spearmanr(importance_w1, importance_w2)
print(f"Temporal Stability: ρ = {rho:.3f}, p = {p_value:.4f}")
```

**Create Stability Comparison Table:**

| Feature | Wave 1 Rank | Wave 2 Rank | Change |
|---------|-------------|-------------|--------|
| dv_6months | 1 | 2 | -1 |
| dv_frequency | 2 | 1 | +1 |
| ... | ... | ... | ... |

**Deliverables Days 29-31:**
- `output/validation/temporal_stability_analysis.csv`
- `output/figures/feature_importance_wave1_vs_wave2.png`
- `output/figures/shap_comparison.png`

---

### Days 32-34: New Predictors Analysis

**Analyze Predictive Value of New Questions:**

```python
# Add new features to model and compare performance
new_features = ['sleep_duration', 'social_support', 'perceived_mh_need', 
                'mh_need_fulfillment', 'physical_activity']

# Model with original features only
X_original = wave2_women[locked['women_features']]
auc_original = calculate_auc(X_original, y_wave2)

# Model with original + new features
X_expanded = wave2_women[locked['women_features'] + new_features]
auc_expanded = calculate_auc(X_expanded, y_wave2)

print(f"AUC improvement: {auc_original:.3f} → {auc_expanded:.3f} (+{auc_expanded-auc_original:.3f})")
```

**Individual Predictor Analysis:**

For each new variable:
- Univariate association with outcome (chi-square, odds ratio)
- Added predictive value (change in AUC)
- SHAP importance ranking
- Interaction with existing predictors

**Deliverables Days 32-34:**
- `output/validation/new_predictors_analysis.csv`
- `output/figures/new_predictors_importance.png`

---

### Days 35-37: Qualitative Data Analysis

**Rapid Thematic Analysis:**

1. **Transcription**: Ensure all 22-28 interviews are transcribed
2. **Familiarization**: Read all transcripts
3. **Initial coding**: Code segments related to:
   - Violence experiences and coping
   - Mental health symptoms and help-seeking
   - Resilience factors
   - Barriers to care
4. **Theme development**: Group codes into themes
5. **Integration**: Link qualitative themes to quantitative findings

**Integration Table Format:**

| Quantitative Finding | Qualitative Theme | Illustrative Quote |
|---------------------|-------------------|-------------------|
| Help-seeking positive predictor | Crisis-driven care | "I only went when I couldn't stop crying for three days..." |
| Sexual violence strong effect | Compounded trauma | "After that happened, nothing felt safe anymore..." |
| Low DV + High symptoms (FN) | Hidden stressors | "It's not violence at home, it's the memories that won't stop..." |

**Deliverables Days 35-37:**
- `output/qualitative/coding_framework.xlsx`
- `output/qualitative/theme_summary.docx`
- `output/qualitative/integration_table.docx`

---

### Days 38-42: Complete Manuscript Draft

**Results Section Structure:**

1. **Sample characteristics** (Table 1 - Demographics, Table 2 - DV exposure, Table 3 - MH outcomes)
2. **Traditional analysis** (chi-square, logistic regression - Table 4)
3. **ML model development** (6 models comparison - Table 5)
4. **Feature importance** (SHAP, Gain, Coefficients - Table 6, Figures)
5. **External validation** (Performance comparison - Table 7)
6. **Calibration** (Slope, intercept, calibration plots)
7. **Temporal stability** (Feature importance correlation)
8. **New predictors** (Value-added analysis)
9. **Qualitative findings** (Integration with quantitative)

**Discussion Section Structure:**

1. **Summary of findings**
2. **Comparison with literature** (BMC paper, other refugee studies)
3. **Help-seeking interpretation** (positive predictor explanation)
4. **Sexual violence findings** (despite low prevalence)
5. **New predictors value**
6. **Clinical and policy implications**
7. **Strengths** (external validation, mixed methods, pre-specification)
8. **Limitations** (cross-sectional, self-report, generalizability)
9. **Future directions**
10. **Conclusion**

**Key Discussion Points:**

> "Help-seeking was positively associated with mental health symptoms, contrary to hypotheses that help-seeking would be protective. This likely reflects crisis-driven care-seeking: those with more severe symptoms are more likely to seek help, but often in reaction to acute distress rather than as early prevention. This suggests that waiting for help-seeking behavior is not an effective screening strategy; proactive population-level screening is needed."

> "Sexual violence showed strong per-case associations with mental health outcomes despite low prevalence (9% women, 2.3% children). Given wide confidence intervals due to small numbers, we emphasize effect sizes: women reporting sexual violence had [X] times higher odds of any mental health condition (Cohen's d = [Y]). The consistency of this finding across multiple analytic methods strengthens confidence in its importance for clinical screening."

> "This study has several strengths. First, external validation in an independent sample from different camp blocks—rare in refugee mental health research—provides strong evidence of model transportability. Second, pre-specification of the primary model (elastic net) and outcome (any mental health condition) before examining validation data protects against selective reporting. Third, calibration analysis alongside discrimination (AUC) addresses implementation requirements. Fourth, integration of qualitative interviews with quantitative modeling provides mechanistic insight into statistical associations."

**Deliverables Days 38-42:**
- `manuscript/03_Results_COMPLETE.docx`
- `manuscript/04_Discussion_COMPLETE.docx`
- `manuscript/05_References_COMPLETE.bib`
- `manuscript/FULL_MANUSCRIPT_DRAFT_v1.docx`

---

### Days 43-45: Create Tables, Figures, Supplementary Materials

**Main Tables (6-8):**

1. Sample characteristics (Wave 1 & Wave 2)
2. DV exposure prevalence comparison
3. Mental health outcomes by population
4. Logistic regression results
5. ML model performance comparison
6. Feature importance rankings
7. External validation results
8. Calibration metrics

**Main Figures (4-6):**

1. Study flow diagram (STROBE)
2. Mental health prevalence comparison
3. ROC curves (development and validation)
4. SHAP summary plot
5. Feature importance comparison across methods
6. Calibration plots

**Supplementary Materials:**

- S1: Full variable definitions and coding
- S2: Model hyperparameters
- S3: All model performance metrics
- S4: Full correlation matrices
- S5: Qualitative interview guide
- S6: Complete theme codebook

**Deliverables Days 43-45:**
- `manuscript/Tables/Table1-8.docx`
- `manuscript/Figures/Figure1-6.pdf`
- `manuscript/Supplementary/S1-S6.docx`

---

## PHASE 4: REVIEW & SUBMISSION (Days 46-55)

### Days 46-48: Co-Author Review

- Send complete draft to all co-authors
- Request feedback within 3-5 days
- Focus areas: methodology, interpretation, clinical relevance

### Days 49-52: Revisions

- Incorporate co-author feedback
- Verify all numbers match between text and tables
- Check all citations
- Run plagiarism check

### Days 53-55: Final Formatting & Submission

- Format for target journal
- Write cover letter
- Prepare reviewer suggestions
- Submit!

---

## INTERVIEW QUESTION DEVELOPMENT

### When to Develop Interview Questions

**AFTER completing Days 1-4 analysis**, I will need:
1. Final feature importance rankings
2. Effect size analysis results
3. Key patterns in false negatives/positives
4. Specific questions about new predictors

### Information Needed for Interview Guide

Please provide:
1. **False negative patterns**: What characteristics do they share?
2. **Resilience cases**: What distinguishes high-DV/low-symptom cases?
3. **Help-seeking patterns**: Who seeks help and where?
4. **New predictor distributions**: How do Wave 2 participants score on new questions?

### Interview Guide Structure (To Be Developed)

Once you provide the above analysis, I will create:

1. **Opening questions** (rapport building)
2. **Violence experience exploration** (for DV+ participants)
3. **Mental health symptom probing** (cultural expressions)
4. **Coping and resilience** (what helps)
5. **Help-seeking journey** (barriers and facilitators)
6. **New predictor exploration** (sleep, social support, perceived need)
7. **Closing** (hopes, recommendations)

**Probes will be tailored to each interview category (A-E)**

---

## CONTINGENCY PLANS

### If Validation AUC Drops >0.10

1. **Investigate causes**: Prevalence differences? Data quality? Different population characteristics?
2. **Report honestly**: Some drop is expected in external validation
3. **Sensitivity analysis**: Pooled analysis (n≈1,100)
4. **Framing**: "Model showed [X]% reduction in performance when applied to new population, suggesting [interpretation]"
5. **Still publishable**: With appropriate framing and honest discussion

### If Sample Size <400

1. **Extend field collection** if possible
2. **Proceed with >300**: Still acceptable for validation
3. **Widen confidence intervals**: More uncertainty, still valid
4. **Transparent reporting**: "Limited sample size resulted in wide confidence intervals"

### If SHAP Stability ρ <0.50

1. **Report as finding**: This is informative, not a flaw
2. **Investigate**: Which features changed? Why?
3. **Interpretation**: May indicate population heterogeneity or temporal changes
4. **Discussion**: "Feature importance differed between development and validation cohorts, suggesting [interpretation]"

### If New Predictors Don't Add Value

1. **Report honestly**: "New variables did not significantly improve model performance"
2. **Still valuable**: Confirms model parsimony
3. **Qualitative insight**: May still be important for understanding

---

## EXPECTED OUTCOMES & PUBLICATION STRATEGY

### Realistic Assessment

**Strong validation (AUC drop <0.05)**:
- Target: Lancet Regional Health - Southeast Asia or BMC Medicine
- Frame as: Robust, transportable screening tool ready for implementation

**Moderate validation (AUC drop 0.05-0.10)**:
- Target: BMC Psychiatry or Social Science & Medicine
- Frame as: Promising tool with reasonable generalizability, needs further validation

**Weaker validation (AUC drop >0.10)**:
- Target: Conflict and Health or PLOS ONE
- Frame as: Context-specific tool with lessons for methodology

### Manuscript Components Checklist

**Before Submission:**
- [ ] STROBE checklist completed
- [ ] All tables formatted per journal guidelines
- [ ] Figures at required resolution
- [ ] Supplementary materials organized
- [ ] Data availability statement
- [ ] Ethics statement
- [ ] Author contributions
- [ ] Competing interests
- [ ] Funding acknowledgments

---

## SUMMARY TIMELINE

| Phase | Days | Key Activities | Deliverables |
|-------|------|----------------|--------------|
| **Pre-Field** | 1-7 | Re-analysis, model training, SHAP, lock models, field prep | Locked models, field materials, methods draft |
| **Field** | 8-21 | Team: 450-500 surveys + 22-28 interviews; You: Results writing, literature review | Wave 2 data, dev results complete |
| **Cleaning** | 22-24 | Clean Wave 2, create features | Cleaned datasets |
| **Validation** | 25-34 | Apply models, metrics, stability, new predictors | Validation results |
| **Qualitative** | 35-37 | Thematic analysis, integration | Qual findings |
| **Writing** | 38-45 | Complete manuscript, tables, figures | Full draft |
| **Review** | 46-52 | Co-author feedback, revisions | Revised manuscript |
| **Submit** | 53-55 | Format, cover letter, submit | Submitted! |

---

## FINAL CHECKLIST

### Before Field Deployment (Day 7)
- [x] Models locked with documentation ✅ **COMPLETED (Day 5 - Nov 22, 2025)**
- [x] Feature order saved and verified ✅ **COMPLETED (Day 5)**
- [x] All 6 models trained and saved ✅ **COMPLETED (Day 3 & Day 5)**
- [ ] Field team has updated survey with 7 new questions
- [ ] Field team has interview eligibility cards
- [ ] Daily reporting template distributed
- [ ] Data entry protocol established

### During Field (Day 21)
- [ ] Introduction drafted
- [ ] Methods complete with all specifications
- [ ] Development results written
- [ ] All tables and figures for Wave 1 created
- [ ] Validation analysis script finalized

### Before Validation Analysis (Day 24)
- [ ] Wave 2 data cleaned with identical procedures
- [ ] Feature creation verified (exact same order)
- [ ] No look at validation performance yet!

### Before Manuscript Finalization (Day 45)
- [ ] All validation metrics calculated with CIs
- [ ] Calibration analysis complete
- [ ] Temporal stability assessed
- [ ] New predictors analyzed
- [ ] Qualitative themes integrated
- [ ] All tables double-checked
- [ ] All figures publication-quality

### Before Submission (Day 55)
- [ ] STROBE checklist
- [ ] Co-author approvals
- [ ] Plagiarism check
- [ ] Data availability
- [ ] Cover letter
- [ ] SUBMITTED! 🚀

---

## 📊 PHASE 1 ACHIEVEMENTS SUMMARY (Days 1-5 COMPLETED)

### Model Performance Achieved

**WOMEN (n=300, n_train=240, n_test=60)**

| Performance Metric | Target | Achieved | Status |
|-------------------|--------|----------|--------|
| Best Model AUC | ≥0.80 | **0.826** (Elastic Net) | ✅ EXCELLENT |
| All Models AUC | ≥0.70 | 0.752-0.826 | ✅ ALL PASSED |
| Sensitivity | ≥0.70 | 0.717-0.978 | ✅ ACHIEVED |
| Specificity | Balanced | 0.357-0.857 | ✅ VARIES |
| Features Retained | Maximize | **18/18 (100%)** | ✅ PERFECT |

**CHILDREN (n=309, n_train=247, n_test=62)**

| Performance Metric | Target | Achieved | Status |
|-------------------|--------|----------|--------|
| Best Model AUC | ≥0.75 | **0.789** (RF/XGBoost) | ✅ EXCELLENT |
| Primary Model AUC | ≥0.70 | **0.781** (Elastic Net) | ✅ GOOD |
| All Models AUC | ≥0.70 | 0.759-0.789 | ✅ ALL PASSED |
| Features Retained | Maximize | **17/17 (100%)** | ✅ PERFECT |

### Key Feature Discoveries (Day 4 SHAP Analysis)

**For WOMEN:**
1. **dv_6months** (0.929) - Recent violence is stronger predictor than 12-month window
2. **dv_frequency** (0.747) - Dose-response relationship confirmed
3. **Household Size** (0.681) - Household dynamics matter significantly
4. **duration_stay_months** (0.575) - Chronic displacement effect validated
5. **Age** (0.574) - Age-related vulnerability confirmed

**For CHILDREN:**
1. **sought_help** (0.989) - Help-seeking paradox STRONGLY confirmed
2. **Age** (0.801) - Developmental vulnerability (older children more aware)
3. **dv_economic** (0.525) - Economic abuse unique to children
4. **dv_frequency** (0.333) - Frequency effect present but weaker than women
5. **help_barrier_stigma** (0.255) - Stigma barrier confirmed

### Clinical Insights Generated

1. **Temporal Specificity:** 6-month window > 12-month window for screening (women)
2. **Help-Seeking Paradox:** Crisis-driven pattern confirmed (especially children)
3. **Population Differences:** Women = temporal patterns; Children = help-seeking barriers
4. **Zero Multicollinearity:** Base-feature-only approach eliminated VIF = ∞ issues
5. **Model Stability:** All 6 models performed well; Elastic Net competitive with ensemble methods

### Technical Achievements

✅ **Feature Engineering:** 100% retention of base features (no zero-variance drops in training)
✅ **Model Training:** 12 models trained (6 types × 2 populations) - all successful
✅ **SHAP Analysis:** All 4 tree models analyzed including XGBoost (native method fix)
✅ **Consensus Rankings:** 5-method agreement (Elastic Net + 4 tree-based SHAP)
✅ **Models Locked (Day 5):** All models locked with comprehensive documentation for external validation
✅ **Validation Framework:** Pre-written validation script ready for Wave 2 data application

### Day 5 Model Lock Achievements (November 22, 2025)

✅ **Locked Model Package Created:**
   - All 6 models (Elastic Net, RF, XGBoost, CatBoost, SVM, GBM) preserved for both populations
   - Feature lists locked in exact order (Women: 18 features, Children: 17 features)
   - Scalers saved to ensure identical preprocessing for Wave 2
   - Wave 1 performance metrics documented (Women AUC=0.826, Children AUC=0.781)

✅ **Documentation Generated:**
   - Comprehensive model lock documentation (model_lock_documentation.txt)
   - Machine-readable feature specifications (feature_specifications.json)
   - Validation targets defined (Strong: AUC drop <0.05, Moderate: 0.05-0.10)

✅ **Validation Framework Prepared:**
   - Complete validation analysis script template created
   - Bootstrap CI calculation methods included
   - Calibration analysis procedures specified
   - Temporal stability assessment framework ready

### Next Critical Steps (Days 6-7)

1. ✅ ~~**Lock models** with versioning and metadata~~ **COMPLETED DAY 5**
2. **Prepare Wave 2 field instruments** informed by SHAP findings (Day 6)
3. **Design interview sampling** based on feature importance patterns (Day 6)
4. **Write Methods section** with pre-specified analysis plan (Day 7)
5. **Finalize field team materials** for 14-day deployment (Days 6-7)

---