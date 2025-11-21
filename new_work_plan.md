# COMPREHENSIVE WORK PLAN: Rohingya Refugee Mental Health Screening Tool
## Development and External Validation Study - REVISED FROM SCRATCH

---

## EXECUTIVE SUMMARY

### Study Evolution
- **Original Design**: Prospective longitudinal cohort with follow-up interviews
- **Adapted Design**: Dual-cohort cross-sectional study with temporal external validation
- **Reason for Adaptation**: Large-scale population movements within camps made longitudinal tracking infeasible; original participants cannot be re-contacted

### Final Study Structure
- **Development Cohort (Wave 1)**: 609 participants (300 women, 309 children) - COMPLETED
- **Validation Cohort (Wave 2)**: 400-600 participants (200-300 women, 200-300 children) + 20-30 interviews
- **Total Final Sample**: ~1,000-1,200 participants
- **Pre-Field Preparation**: 7 days (intensive analysis and preparation)
- **Field Collection**: 14 days
- **Post-Field Analysis & Writing**: 30-35 days
- **Total Timeline**: ~50-55 days from start to manuscript submission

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

## 🎯 CURRENT PROJECT STATUS (Updated: November 21, 2025)

### ✅ PHASE 1 COMPLETE: Wave 1 Development Cohort Analysis (Days 1-3)

**Participants:** 609 total (300 women, 309 children)

**Key Achievements:**
1. ✅ Base features created (NO composite features to avoid multicollinearity)
2. ✅ Multicollinearity assessment completed - **0 features with VIF = ∞** (vs 11 in previous version)
3. ✅ 6 ML models trained successfully with strong performance
4. ✅ Models ready for SHAP analysis (Day 4)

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

### Performance Summary - CHILDREN (n_train=247, n_test=62)

| Model | CV AUC (Mean ± SD) | Test AUC | Test Recall | Test Specificity |
|-------|-------------------|----------|-------------|------------------|
| Elastic Net | 0.721 ± 0.040 | 0.781 | 0.514 | 0.880 |
| Random Forest | 0.762 ± 0.053 | 0.789 | 0.595 | 0.800 |
| SVM | 0.720 ± 0.053 | 0.759 | 0.622 | 0.840 |
| GBM | 0.651 ± 0.105 | 0.774 | 0.649 | 0.680 |
| **XGBoost** ⭐ | 0.744 ± 0.080 | **0.789** | 0.622 | 0.760 |
| CatBoost | 0.732 ± 0.081 | 0.762 | 0.649 | 0.640 |

**Best Model:** XGBoost (AUC = 0.789) ⭐
**Primary Model Performance:** Elastic Net (AUC = 0.781) - Good discrimination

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

## 📁 OUTPUT FILES GENERATED (Days 1-3)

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
└── model_metadata.json               # Model configurations & feature lists

output/performance/
├── model_comparison_all_metrics.csv  # Complete performance metrics
└── day3_summary_report.txt           # Summary report

output/figures/
├── roc_curves_women.png
├── roc_curves_children.png
├── model_performance_comparison.png
└── comprehensive_metrics_heatmap.png
```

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

### 4. Language: Association vs Causation
**We CAN say:**
- "DV is associated with mental health conditions"
- "DV predicts mental health outcomes"
- "DV exposure correlates with higher risk"

**We CANNOT say:**
- "DV causes mental health problems" ❌
- "DV leads to depression" ❌
- "DV results in PTSD" ❌

**Reason:** Cross-sectional design cannot establish temporal precedence or rule out confounding.

---

## 🚀 NEXT STEPS

### ✅ COMPLETED (Days 1-3)
- [x] Day 1: Feature engineering with base features only
- [x] Day 2: Multicollinearity assessment
- [x] Day 3: Baseline ML model training & evaluation

### 🔄 IN PROGRESS
- [ ] **Day 4: SHAP Analysis** (Next immediate step)
  - Feature importance rankings for all 6 models
  - Temporal stability assessment preparation
  - Lock models and save for external validation

### 📋 UPCOMING (Week 2)
- [ ] **Days 5-7: Field Preparation**
  - Finalize Wave 2 questionnaire with 7 new questions
  - Create interview guides
  - Prepare field team materials
  - Write Methods section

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

## LESSONS LEARNED FROM WAVE 1 ANALYSIS

### What Worked Well
1. **Data cleaning pipeline**: Standardized column names, Bengali text removal, age outlier detection
2. **Clinical scoring**: PHQ-9, GAD-7, PCL-5 implementation with validated cutoffs
3. **Base feature engineering**: Temporal, type, perpetrator, and help-seeking features
4. **Stratified sampling**: Ensured sexual violence cases in both train/test sets
5. **Multiple model comparison**: RF and Elastic Net showed different strengths

### What to Avoid (Lessons Learned)
1. **DO NOT create composite features** (dv_recency_score, dv_severity_score, dv_type_count)
   - These were dropped due to perfect multicollinearity (VIF = ∞)
   - They are linear combinations of base features
   
2. **DO NOT create interaction features** (sexual_violence_x_frequency, physical_violence_x_parent, etc.)
   - Also dropped due to multicollinearity
   - Let ML models capture interactions naturally
   
3. **DO NOT create derived flags** (high_risk_dv, chronic_dv)
   - Redundant with base features

### Final Base Feature Set (Use These Only)

**For Women (20 features):**
```
Temporal:    dv_12months, dv_6months, dv_3months
Types:       dv_physical, dv_emotional, dv_sexual, dv_economic
Frequency:   dv_frequency (0-4 ordinal)
Perpetrators: perp_intimate_partner, perp_parent, perp_inlaw, perp_other_family, perp_other
Help-seeking: sought_help, help_barrier_stigma, help_barrier_fear, help_barrier_no_access
Demographics: Age, Household Size, duration_stay_months
```

**For Children (19 features):**
```
Same as women EXCEPT:
- No Household Size
- No duration_stay_months  
- ADD gender_numeric
```

---

## NEW QUESTIONS FOR WAVE 2 QUESTIONNAIRE

Based on findings from BMC Psychiatry paper (Das et al., 2025) and literature review, add these 7 new questions to both women and children questionnaires:

### Section: NEW STRATEGIC ADDITIONS (Add after help-seeking questions)

**NEW Q1: Social Support Network**
"How many people can you rely on if you have a serious personal problem?"
□ 0 (No one) □ 1-2 people □ 3-4 people □ 5 or more people

*Rationale*: Social support is a key resilience factor; helps explain false negatives

**NEW Q2: Perceived Need for Mental Health Support**
"How much do you feel you need help for emotional or mental health problems?"
□ Not at all □ A little bit □ Moderately □ Quite a bit □ Extremely

*Rationale*: Top predictor in BMC paper (AOR = 0.65); indicates mental health literacy

**NEW Q3: Fulfillment of Mental Healthcare Needs**
"If you felt you needed mental health support, were your needs met?"
□ Fully met □ Partially met □ Not met □ Did not need support

*Rationale*: Top predictor in BMC paper (AOR = 0.39 for fully met); highly policy-relevant

**NEW Q4: Current Mental Health Service Use**
"Are you currently receiving any mental health care?"
□ Yes → Where? ___________ □ No

*Rationale*: Identifies those already in treatment; useful for intervention planning

**NEW Q5: Nighttime Sleep Duration**
"On average, how many hours do you sleep at night?"
□ Less than 5 hours □ 5-6 hours □ 7-8 hours □ More than 8 hours

*Rationale*: Significant predictor in BMC paper (AOR = 0.67 for 7-9h vs <7h); clinically actionable

**NEW Q6: Physical Activity Status**
"Do you engage in prolonged physical activities (walking, work, exercise)?"
□ No □ Yes → How often? □ Daily □ Weekly □ Monthly

*Rationale*: Protective factor in BMC paper (AOR = 0.51); modifiable risk factor

**NEW Q7: Camp Block/Zone & Residential Stability**
"Which camp block or zone do you live in?" Block/Zone: ________________
"How many months have you lived at your current shelter?" Months: _______

*Rationale*: Essential for geographic validation; residential stability affects outcomes

### Updated Feature Count for Wave 2
- Women: 20 base features + 6 new features = **26 features**
- Children: 19 base features + 6 new features = **25 features**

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

# Create ONLY:
base_features_women = [
    'dv_12months', 'dv_6months', 'dv_3months',
    'dv_physical', 'dv_emotional', 'dv_sexual', 'dv_economic',
    'dv_frequency',
    'perp_intimate_partner', 'perp_parent', 'perp_inlaw', 'perp_other_family', 'perp_other',
    'sought_help', 'help_barrier_stigma', 'help_barrier_fear', 'help_barrier_no_access',
    'Age', 'Household Size', 'duration_stay_months'
]

base_features_children = [
    'dv_12months', 'dv_6months', 'dv_3months',
    'dv_physical', 'dv_emotional', 'dv_sexual', 'dv_economic',
    'dv_frequency',
    'perp_intimate_partner', 'perp_parent', 'perp_inlaw', 'perp_other_family', 'perp_other',
    'sought_help', 'help_barrier_stigma', 'help_barrier_fear', 'help_barrier_no_access',
    'Age', 'gender_numeric'
]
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

### Day 2: Expanded Machine Learning Model Training

**Train 6 ML Models (Following BMC Paper Methodology)**

```python
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

models = {
    'Logistic_Regression': LogisticRegression(penalty='elasticnet', solver='saga', l1_ratio=0.5, max_iter=5000),
    'Random_Forest': RandomForestClassifier(n_estimators=500, max_depth=10, min_samples_leaf=5, random_state=42, class_weight='balanced'),
    'SVM': SVC(kernel='rbf', probability=True, random_state=42, class_weight='balanced'),
    'GBM': GradientBoostingClassifier(n_estimators=200, max_depth=5, learning_rate=0.05, random_state=42),
    'XGBoost': XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.05, random_state=42, use_label_encoder=False, eval_metric='logloss'),
    'CatBoost': CatBoostClassifier(iterations=200, depth=5, learning_rate=0.05, random_state=42, verbose=0)
}
```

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

**Deliverables Day 2:**
- `output/models/model_comparison_cv_results.csv`
- `output/models/all_trained_models.pkl`
- `output/figures/roc_curves_all_models.png`
- `output/figures/model_performance_comparison.png`

---

### Day 3: SHAP Analysis & Feature Importance Comparison

**Run SHAP on Multiple Models**

```python
import shap

# SHAP for Random Forest (TreeSHAP)
rf_explainer = shap.TreeExplainer(rf_model)
shap_values_rf = rf_explainer.shap_values(X)

# SHAP for CatBoost (TreeSHAP)
cb_explainer = shap.TreeExplainer(catboost_model)
shap_values_cb = cb_explainer.shap_values(X)

# SHAP for XGBoost (TreeSHAP)
xgb_explainer = shap.TreeExplainer(xgboost_model)
shap_values_xgb = xgb_explainer.shap_values(X)
```

**Compare Feature Importance Across Methods**

Create concordance table:
```python
# For each model, rank features by importance
# Calculate Spearman correlation between rankings
# Features that rank consistently high across methods are most reliable
```

**Generate Visualizations**

1. SHAP summary plot (beeswarm) for top model
2. SHAP feature importance bar plot
3. XGBoost Gain-based importance
4. Elastic Net coefficient forest plot with CIs
5. Feature importance concordance heatmap

**Deliverables Day 3:**
- `output/shap/shap_values_women_rf.npy`
- `output/shap/shap_values_children_rf.npy`
- `output/shap/feature_importance_comparison.csv`
- `output/figures/shap_summary_women.png`
- `output/figures/shap_summary_children.png`
- `output/figures/feature_importance_concordance.png`

---

### Day 4: Deep Dive Analysis & Effect Sizes

**Calculate Effect Sizes for Key Predictors**

For each significant predictor, calculate:
```python
import scipy.stats as stats

def calculate_effect_sizes(df, predictor, outcome):
    """Calculate Cohen's d and odds ratio"""
    group1 = df[df[predictor] == 1][outcome]
    group0 = df[df[predictor] == 0][outcome]
    
    # Cohen's d
    pooled_std = np.sqrt(((len(group1)-1)*group1.std()**2 + (len(group0)-1)*group0.std()**2) / (len(group1)+len(group0)-2))
    cohens_d = (group1.mean() - group0.mean()) / pooled_std
    
    # Odds ratio
    a = ((df[predictor] == 1) & (df[outcome] == 1)).sum()
    b = ((df[predictor] == 1) & (df[outcome] == 0)).sum()
    c = ((df[predictor] == 0) & (df[outcome] == 1)).sum()
    d = ((df[predictor] == 0) & (df[outcome] == 0)).sum()
    odds_ratio = (a * d) / (b * c)
    
    return cohens_d, odds_ratio
```

**Sexual Violence Deep Dive**

Despite low prevalence (27 women, 7 children), analyze:
- Effect size for each outcome
- Bootstrap confidence intervals
- Compare with/without sexual violence cases

**Help-Seeking Pattern Analysis**

Investigate why sought_help is a POSITIVE predictor (β = +0.044):
- Crisis-driven vs. preventive help-seeking
- Relationship with symptom severity
- Implications for screening strategy

**Deliverables Day 4:**
- `output/analysis/effect_sizes_all_predictors.csv`
- `output/analysis/sexual_violence_deep_dive.csv`
- `output/analysis/help_seeking_pattern_analysis.csv`
- `output/figures/effect_sizes_forest_plot.png`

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
        'women_elastic_net_auc': 0.829,
        'women_rf_auc': 0.885,
        'children_elastic_net_auc': 0.780,
        'children_rf_auc': 0.814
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

### Day 6: Interview Sampling Strategy & Field Materials

**Interview Sampling Based on Observable Criteria**

Since we cannot apply model predictions in the field (Wave 2 data not yet collected), use observable criteria:

```
FIELD SCORING (Calculate immediately after each survey):

DV EXPOSURE SCORE (0-8 points):
+ Number of DV types endorsed (0-4 points)
+ Frequency code: None=0, Rarely=1, Sometimes=2, Often=3, Very often=4

PHQ-9 TOTAL: Sum of 9 items (0-27)
```

**Interview Categories:**

| Category | Observable Criteria | Target n | Purpose |
|----------|---------------------|----------|---------|
| **A: High DV + High Symptoms** | DV score ≥5 AND PHQ-9 ≥10 | 6-8 | Typical high-risk pattern |
| **B: Low DV + High Symptoms** | DV score ≤2 AND PHQ-9 ≥10 | 4-5 | Non-DV pathways to MH problems |
| **C: High DV + Low Symptoms** | DV score ≥5 AND PHQ-9 <10 | 4-5 | Resilience pattern |
| **D: Help-Seekers** | Sought help = Yes | 4-5 | Help-seeking experiences |
| **E: New Question Insights** | Extreme values on new questions | 4-5 | Validate new predictors |

**Total: 22-28 interviews**

**Create Field Team Materials:**

1. **Updated Survey Instrument** with 7 new questions
2. **Interview Eligibility Card** for field calculation
3. **Daily Reporting Template**
4. **Data Entry Protocol**

**Field Team Interview Eligibility Card:**

```
═══════════════════════════════════════════════════════════════
        INTERVIEW ELIGIBILITY - CALCULATE AFTER SURVEY
═══════════════════════════════════════════════════════════════

STEP 1: Calculate DV Score
□ Number of DV types (0-4): ___
□ Frequency code (0-4): ___
→ DV SCORE = ___ (sum, range 0-8)

STEP 2: Calculate PHQ-9 Total
→ PHQ-9 TOTAL = ___ (range 0-27)

STEP 3: Check New Questions for Extremes
□ Sleep < 5 hours OR > 8 hours? ___
□ Social support = 0 (No one)? ___
□ MH needs "Extremely" unmet? ___

STEP 4: Assign Category

□ Category A: DV ≥5 AND PHQ-9 ≥10
   → High DV + High Symptoms
   
□ Category B: DV ≤2 AND PHQ-9 ≥10
   → Low DV + High Symptoms
   
□ Category C: DV ≥5 AND PHQ-9 <10
   → High DV + Low Symptoms (Resilient)
   
□ Category D: Sought help = Yes
   → Help-Seeker

□ Category E: Extreme new question values
   → New predictor validation

□ Not eligible for interview

If eligible: Record contact info, ask consent for interview

═══════════════════════════════════════════════════════════════
```

**Deliverables Day 6:**
- `field_materials/Wave2_Survey_Instrument_FINAL.pdf`
- `field_materials/Interview_Eligibility_Card.pdf`
- `field_materials/Daily_Reporting_Template.xlsx`
- `field_materials/Data_Entry_Protocol.pdf`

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

**Create New Features for Wave 2 Questions:**

```python
# Sleep duration (ordinal)
sleep_map = {'Less than 5 hours': 0, '5-6 hours': 1, '7-8 hours': 2, 'More than 8 hours': 3}
df['sleep_duration'] = df['sleep_question'].map(sleep_map)

# Social support (ordinal)
support_map = {'0 (No one)': 0, '1-2 people': 1, '3-4 people': 2, '5 or more people': 3}
df['social_support'] = df['support_question'].map(support_map)

# Perceived need (ordinal)
need_map = {'Not at all': 0, 'A little bit': 1, 'Moderately': 2, 'Quite a bit': 3, 'Extremely': 4}
df['perceived_mh_need'] = df['need_question'].map(need_map)

# Fulfillment (ordinal)
fulfill_map = {'Fully met': 2, 'Partially met': 1, 'Not met': 0, 'Did not need support': np.nan}
df['mh_need_fulfillment'] = df['fulfill_question'].map(fulfill_map)

# Physical activity (binary + frequency)
df['physical_activity'] = (df['activity_question'] == 'Yes').astype(int)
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

### Days 29-31: Temporal Stability & SHAP Comparison

**Compare Feature Importance Wave 1 vs Wave 2:**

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
- [ ] Models locked with documentation
- [ ] Feature order saved and verified
- [ ] All 6 models trained and saved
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

## APPENDIX: DETAILED README UPDATE INSTRUCTIONS

### Overview
After completing Days 1-3 of the analysis, the project README should be comprehensively updated to reflect current status, key findings, and technical achievements. This section provides detailed instructions for updating every relevant section of the README.

---

### SECTION 1: Update Project Status & Key Findings

**Location:** Near the top of README (after title/introduction)

**Add this new section:**

```markdown
## 🎯 Current Project Status (Updated: November 21, 2025)

### ✅ PHASE 1 COMPLETE: Wave 1 Development Cohort Analysis (Days 1-3)

**Participants:** 609 total (300 women, 309 children)

**Key Achievements:**
1. ✅ Base features created (NO composite features to avoid multicollinearity)
2. ✅ Multicollinearity assessment completed - **0 features with VIF = ∞** (vs 11 in previous version)
3. ✅ 6 ML models trained successfully with strong performance
4. ✅ Models ready for SHAP analysis (Day 4)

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
```

---

### SECTION 2: Update Feature Engineering Section

**Location:** In the methods/technical details section

**REPLACE the old feature list with:**

```markdown
## 🔧 Final Feature Set (Base Features Only)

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
```

---

### SECTION 3: Add Multicollinearity Results Section

**Location:** After feature engineering, before ML models section

**Add this new section:**

```markdown
## 📊 Multicollinearity Assessment (Day 2 Results)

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
```

---

### SECTION 4: Update ML Model Performance Section

**Location:** In results section

**REPLACE existing model performance with:**

```markdown
## 🤖 Machine Learning Model Performance (Day 3 Results)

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

### Performance Summary - CHILDREN (n_train=247, n_test=62)

| Model | CV AUC (Mean ± SD) | Test AUC | Test Recall | Test Specificity |
|-------|-------------------|----------|-------------|------------------|
| Elastic Net | 0.721 ± 0.040 | 0.781 | 0.514 | 0.880 |
| Random Forest | 0.762 ± 0.053 | 0.789 | 0.595 | 0.800 |
| SVM | 0.720 ± 0.053 | 0.759 | 0.622 | 0.840 |
| GBM | 0.651 ± 0.105 | 0.774 | 0.649 | 0.680 |
| **XGBoost** ⭐ | 0.744 ± 0.080 | **0.789** | 0.622 | 0.760 |
| CatBoost | 0.732 ± 0.081 | 0.762 | 0.649 | 0.640 |

**Best Model:** XGBoost (AUC = 0.789) ⭐
**Primary Model Performance:** Elastic Net (AUC = 0.781) - Good discrimination

### Key Findings
✅ All models achieve AUC > 0.70 (acceptable to excellent discrimination)
✅ Primary model (Elastic Net) performs competitively with ensemble methods
✅ Models demonstrate generalization (CV AUC similar to test AUC)
✅ Ready for external validation on Wave 2 data

### Model Selection for Screening Tool
- **For Publication:** Report Elastic Net as primary (pre-specified, interpretable)
- **For Implementation:** May use XGBoost if SHAP analysis shows better clinical utility
- **Final decision:** After Day 4 SHAP analysis and external validation
```

---

### SECTION 5: Update Next Steps / Roadmap

**Location:** Near end of README

**REPLACE existing next steps with:**

```markdown
## 🚀 Next Steps

### ✅ COMPLETED (Days 1-3)
- [x] Day 1: Feature engineering with base features only
- [x] Day 2: Multicollinearity assessment
- [x] Day 3: Baseline ML model training & evaluation

### 🔄 IN PROGRESS
- [ ] **Day 4: SHAP Analysis** (Next immediate step)
  - Feature importance rankings for all 6 models
  - Temporal stability assessment preparation
  - Lock models and save for external validation

### 📋 UPCOMING (Week 2)
- [ ] **Days 5-7: Field Preparation**
  - Finalize Wave 2 questionnaire with 7 new questions
  - Create interview guides
  - Prepare field team materials
  - Write Methods section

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
```

---

### SECTION 6: Add Data Files Documentation

**Location:** After methods section or as new section

**Add this:**

```markdown
## 📁 Output Files Generated (Days 1-3)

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
└── model_metadata.json               # Model configurations & feature lists

output/performance/
├── model_comparison_all_metrics.csv  # Complete performance metrics
└── day3_summary_report.txt           # Summary report

output/figures/
├── roc_curves_women.png
├── roc_curves_children.png
├── model_performance_comparison.png
└── comprehensive_metrics_heatmap.png
```
```

---

### SECTION 7: Update Technical Requirements

**Location:** In setup/installation section

**Add/update:**

```markdown
## 💻 Technical Environment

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
```

---

### SECTION 8: Add Important Notes Section

**Location:** Near beginning or in methodology section

**Add this:**

```markdown
## ⚠️ Critical Design Decisions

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

### 4. Language: Association vs Causation
**We CAN say:**
- "DV is associated with mental health conditions"
- "DV predicts mental health outcomes"
- "DV exposure correlates with higher risk"

**We CANNOT say:**
- "DV causes mental health problems" ❌
- "DV leads to depression" ❌
- "DV results in PTSD" ❌

**Reason:** Cross-sectional design cannot establish temporal precedence or rule out confounding.
```

---

### SECTION 9: Update Results Interpretation

**Location:** After model performance section

**Add this:**

```markdown
## 🎯 Clinical Interpretation of Results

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
```

---

### SUMMARY CHECKLIST FOR README UPDATES

Use this checklist when making the updates:

```markdown
- [ ] Section 1: Add project status banner with Wave 1 completion
- [ ] Section 2: Replace feature list with final base features (18 women, 17 children)
- [ ] Section 3: Add multicollinearity results section
- [ ] Section 4: Update ML model performance with Day 3 results
- [ ] Section 5: Update roadmap/next steps
- [ ] Section 6: Document all output files created
- [ ] Section 7: Update technical requirements
- [ ] Section 8: Add critical design decisions section
- [ ] Section 9: Add clinical interpretation section
- [ ] Section 10: Update any old performance numbers throughout document
- [ ] Section 11: Add "Last Updated: November 21, 2025" at top of README
```

---

**This work plan provides a comprehensive roadmap. Execute it carefully, report honestly, and you'll have a strong submission.**

Good luck, Rafi! You've got this. 🎯
