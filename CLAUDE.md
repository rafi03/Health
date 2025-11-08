# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a prospective longitudinal cohort study using machine learning to predict mental health conditions in Rohingya refugees based on domestic violence exposure and demographic data. The project follows a 12-week comprehensive work plan with mixed methods integration.

**Study Design:** Prospective longitudinal cohort + qualitative embedded design
- **Wave 1 (Baseline):** 609 participants already collected (300 women, 309 children aged 10-17)
- **Wave 2 (2-month follow-up):** Panel re-contact (~480 retained) + ~600 new participants
- **Total sample:** ~1,200 participants + 20-25 in-depth interviews
- **Location:** Cox's Bazar refugee camps, Bangladesh

**Research Questions:**
1. **Cross-sectional (Screening):** Which DV experiences best identify current mental health conditions?
2. **Longitudinal (Prognosis):** Can baseline DV predict mental health problems 2 months later?
3. **Qualitative (Understanding):** Why do certain DV patterns lead to worse outcomes?

**Primary Outcome:** Binary mental health condition (depression, anxiety, or PTSD)
**Co-Primary Outcomes:** Severity categories for PHQ-9, GAD-7, PCL-5
**Approach:** Machine learning with explainable AI (TreeSHAP) + qualitative triangulation

## Environment Setup

### Conda Environment
The project uses a conda environment named `health_env` with Python 3.11.14:

```bash
# Create environment from file
conda env create -f environment.yml

# Activate environment
conda activate health_env

# Or install requirements with pip
pip install -r requirements.txt
```

### Key Dependencies
- **Data Analysis:** pandas, numpy, scipy, statsmodels
- **Machine Learning:** scikit-learn (planned: XGBoost, LightGBM for Week 3+)
- **Visualization:** matplotlib, seaborn
- **Notebooks:** jupyter, jupyterlab
- **Data Processing:** openpyxl (for Excel files)

## Code Architecture

### Directory Structure

```
Health/
├── Code/                          # Main analysis scripts
│   ├── week1.py                   # Week 1: Data cleaning, clinical scoring
│   ├── day8_10.py                 # Week 2: Feature engineering (Days 8-10)
│   ├── Dataset/                   # Raw data files (Excel)
│   ├── Notebooks/                 # Jupyter notebooks for exploration
│   │   ├── week1.ipynb
│   │   └── week2-day8.ipynb
│   └── output/                    # Generated outputs
│       ├── figures/               # Publication-ready plots (300 DPI)
│       ├── tables/                # CSV tables for manuscript
│       ├── logs/                  # Audit trails and reports
│       └── models/                # Saved ML models (Week 3+)
├── Paper Review/                  # Literature review documents
├── workplan.md                    # 12-week comprehensive work plan
├── environment.yml                # Conda environment specification
└── requirements.txt               # Python dependencies
```

### Code Organization

**Phase 1: Preliminary Analysis (Weeks 1-2)**

**Week 1 - Feature Engineering & Preliminary Models:**
- `week1_day1-2_feature_engineering.py`: Creates 28 features from cleaned data
  - DV temporal features (recency scores)
  - DV type features (physical, emotional, sexual, economic)
  - Composite risk features (theory-driven severity score)
  - Interaction terms (sexual × frequency, physical × parent)
  - **Output:** `women_wave1_features.csv`, `children_wave1_features.csv`, feature dictionary

- `week1_day3-4_multicollinearity.py`: Assesses feature redundancy
  - Calculates Spearman correlations (for mixed data types)
  - Calculates VIF for all features
  - Documents correlated pairs (|ρ| > 0.80) but keeps them for Elastic Net
  - **Output:** Correlation matrices, VIF tables, heatmaps

- `week1_day5-7_preliminary_models.py`: Initial models on n=609 for field guidance
  - Elastic Net Logistic Regression (primary for interpretable coefficients)
  - Random Forest (for TreeSHAP)
  - XGBoost (if time permits)
  - **Cross-method validation:** Permutation importance to validate rankings
  - **Output:** Model objects, confusion matrices, ROC curves, feature importance comparison

**Week 2 - SHAP Analysis & Field Preparation:**
- `week2_day8-10_shap_analysis.py`: Model interpretation with multicollinearity handling
  - **Elastic Net:** Use standardized coefficients with bootstrap CIs (NOT SHAP)
  - **Random Forest:** Use TreeSHAP (robust to correlated features)
  - Groups correlated features (|ρ| > 0.80) in interpretation
  - Error analysis (false negatives, false positives)
  - **Output:** Coefficient plots, SHAP summary plots, interview candidate list

- Field instruments (Days 11-14):
  - `qualitative_interview_guide.docx`: Semi-structured protocol informed by SHAP
  - `wave2_panel_survey.docx`: **CRITICAL - Uses "since last interview" temporal windows**
  - `wave2_new_survey.docx`: Standard baseline survey for new participants
  - `risk_scoring_field_guide.pdf`: Point weights derived from Elastic Net coefficients

**Phase 2: Field Deployment (Week 3) + Manuscript Drafting (Week 3-4)**

**Week 3:** Field team collects Wave 2 data (not you)
**Week 3.5-4.5:** Draft Methods and Introduction sections while waiting

**Phase 3: Final Analysis (Weeks 5-12)**

**Week 5 (`week5_data_cleaning.py`):** Data merging and trajectory classification
- Cleans Wave 2 data
- Creates longitudinal panel dataset with DV trajectories (chronic, recent onset, resolved, none)
- Calculates change scores (MH_T2 - MH_T1)
- Attrition analysis with STROBE diagram

**Week 6 (`week6_final_cross_sectional_models.py`):** Screening models (n=~1,200)
- Same algorithms as Week 1 but larger sample
- Subgroup analyses (women vs children, age groups)
- Decision curve analysis for optimal threshold
- Calibration assessment

**Week 7 (`week7_final_longitudinal_models.py`):** Prognostic models (n=~480)
- **Analysis 1:** Baseline DV → Wave 2 MH (controlling for baseline MH)
- **Analysis 2:** NEW DV since baseline → symptom change
- **Analysis 3:** DV trajectory groups → MH outcomes (ANOVA)

**Week 8 (`week8_final_shap_analysis.py`):** Final interpretation
- Elastic Net: Standardized coefficients with bootstrap CIs
- Random Forest: TreeSHAP with correlated feature grouping
- Stability check: Compare preliminary (n=609) vs final (n=1,200) findings

**Week 9 (`week9_qualitative_analysis.py`):** Mixed methods integration
- Code 20-25 interview transcripts
- Create triangulation matrix linking quantitative findings to qualitative themes

**Week 10 (`week10_screening_tool.py`):** Tool development
- Transform Elastic Net coefficients → integer points (proportional scaling)
- Create 8-item field tool (0-28 range)
- Validate on independent test set

**Week 11 (`week11_sensitivity_analyses.py`):** Robustness checks
- Theory-driven vs data-driven composite validation
- Attrition bias handling (multiple imputation, IPW)
- Alternative cutoffs, subgroups, algorithms

**Week 12:** Manuscript finalization and submission

**DataCleaner Class:** Encapsulates data quality audit with edit logging
- Removes Bengali Unicode characters: `[\u0980-\u09FF]+`
- Standardizes column names and text responses
- Logs all edits with timestamp, reason, old/new values for transparency

## Common Commands

### Running Analysis Scripts

```bash
# Activate environment first
conda activate health_env

# Run Week 1 data cleaning and scoring
cd Code
python week1.py

# Run Week 2 feature engineering (Days 8-10)
python day8_10.py

# Launch Jupyter for interactive analysis
jupyter lab
```

### Output Validation

After running scripts, check:
- `output/logs/data_quality_report.txt` - Comprehensive summary of data processing
- `output/logs/edits_log.csv` - Audit trail of all data modifications
- `output/figures/*.png` - All figures are 300 DPI for publication
- `output/tables/*.csv` - Tables formatted for manuscript

## Mental Health Scoring

### Clinical Scales

**PHQ-9 (Depression):** 9 items, 0-3 Likert scale
- Total range: 0-27
- Clinical cutoff: ≥10 (moderate depression)
- Severity: Minimal (0-4), Mild (5-9), Moderate (10-14), Moderately Severe (15-19), Severe (20-27)

**GAD-7 (Anxiety):** 7 items, 0-3 Likert scale
- Total range: 0-21
- Clinical cutoff: ≥10 (moderate anxiety)
- Severity: Minimal (0-4), Mild (5-9), Moderate (10-14), Severe (15-21)

**PCL-5 (PTSD):** 20 items, 0-4 Likert scale
- Total range: 0-80
- Clinical cutoff: ≥33 (probable PTSD)
- Severity: None/Minimal (0-10), Mild (11-20), Moderate (21-40), Severe (41-60), Very Severe (61-80)

### Likert Scale Mappings

```python
# 0-3 scale (PHQ-9, GAD-7)
{
    'Not at all': 0,
    'Several days': 1,
    'More than half the days': 2,
    'Nearly every day': 3
}

# 0-4 scale (PCL-5)
{
    'Not at all': 0,
    'A little bit': 1,
    'Moderately': 2,
    'Quite a bit': 3,
    'Extremely': 4
}
```

## Longitudinal Design & Temporal Windows

### Critical Temporal Design Element

**Problem:** If Wave 2 (2 months after baseline) asks "DV in past 12 months," there's 10-month overlap with Wave 1 → measurement redundancy, inflated correlations, breaks temporal logic.

**Solution:** Wave 2 panel survey uses **"since last interview"** temporal anchoring:
- `dv_new_since_baseline`: "Since our last interview approximately [X] days ago, have you experienced any domestic violence?"
- This eliminates recall overlap and captures NEW exposure cleanly
- Enables proper temporal sequencing for causal inference

### DV Trajectory Classification

**Four groups based on exposure across both waves:**
1. **Chronic DV:** Violence at Wave 1 AND new violence since baseline
2. **Recent Onset:** No violence at Wave 1 BUT new violence since baseline
3. **Resolved:** Violence at Wave 1 BUT NO new violence since baseline
4. **No DV:** No violence at either wave

**Comparison:** ANOVA to compare mental health outcomes across groups

### Longitudinal Analyses

**Analysis 1 - Prognostic (Baseline → Future):**
- Predictors: Wave 1 DV features + demographics + baseline MH
- Outcome: Wave 2 mental health status
- Purpose: Test temporal precedence for causality

**Analysis 2 - Change Score (Recent DV → Symptom Change):**
- Predictors: NEW DV since baseline (from revised survey)
- Outcome: MH change score (MH_T2 - MH_T1)
- Purpose: Isolate effect of recent exposure

**Analysis 3 - Trajectory (DV Patterns → MH Outcomes):**
- Groups: Chronic, Recent Onset, Resolved, No DV
- Outcome: Wave 2 MH prevalence and severity
- Purpose: Understand how DV patterns affect trajectories

## Key Variables

### Primary Outcome
- `any_mh_condition`: Binary indicator (1 if depression=1 OR anxiety=1 OR ptsd=1)

### Individual Conditions
- `depression`: PHQ-9 ≥ 10
- `anxiety`: GAD-7 ≥ 10
- `ptsd`: PCL-5 ≥ 33

### Severity Categories (Co-Primary Outcomes)
- `phq9_severity`: 0-4 (ordinal)
- `gad7_severity`: 0-3 (ordinal)
- `pcl5_severity`: 0-4 (ordinal)

### Domestic Violence Features (Baseline/Wave 1)
- `dv_12months`: Any DV in past 12 months
- `dv_physical`, `dv_emotional`, `dv_sexual`, `dv_economic`: Type indicators
- `dv_frequency`: Ordinal encoding (0=None, 1=Rarely, 2=Sometimes, 3=Often, 4=Very often)
- `dv_severity_score`: Theory-driven composite = (type_count × 2) + (frequency × 3) + (sexual × 5)
- `dv_recency_score`: Weighted temporal score (3×DV_3m + 2×DV_6m + 1×DV_12m)
- `sought_help`: Binary indicator for help-seeking

### Domestic Violence Features (Wave 2 Panel - NEW)
- `dv_new_since_baseline`: Any DV since last interview (eliminates recall overlap)
- `dv_new_frequency`: Frequency of NEW violence since baseline
- `dv_new_types`: Types of NEW violence since baseline
- `dv_trajectory`: Classification (chronic, recent onset, resolved, none)

### Longitudinal Variables
- `mh_change_score`: MH_T2 - MH_T1 (continuous change)
- `mh_worsened`: Binary flag if change ≥ clinically meaningful threshold (e.g., ≥5 PHQ-9 points)
- `time_diff_days`: Days between Wave 1 and Wave 2 interviews

## Data Quality Standards

### Expected Score Ranges (Trauma Population)
- PHQ-9 mean: 9-12
- GAD-7 mean: 8-11
- PCL-5 mean: 28-35
- Binary prevalence: 50-80%

### Missing Data Thresholds
- Mental health items: <2% true missing acceptable
- If missing >5%: Use MICE imputation instead of simple imputation
- Skip logic NaN values are NOT missing (they are "Not Applicable")

### Age Validation
- Women: 18-60 years
- Children: 10-17 years
- Flag and investigate outliers (e.g., 395 should be 39)

## Workflow Guidelines

### Reproducibility
All scripts use `random.seed(42)` and `np.random.seed(42)` for reproducibility. Machine learning code (Week 3+) should maintain this practice.

### File Naming Convention
- Scripts: `week{N}.py` or `day{X}_{Y}.py`
- Outputs: Descriptive names with context (e.g., `figure1_prevalence.png`, `table1_characteristics.csv`)
- Notebooks: Match corresponding week/day (e.g., `week1.ipynb`)

### Output Standards
- **Figures:** 300 DPI PNG format, publication-ready with clear labels
- **Tables:** CSV format with clear headers
- **Logs:** All data edits must be logged with timestamp and reason

## Statistical Methods & Best Practices

### Handling Multicollinearity

**Expected in this project:** Composite features (e.g., `dv_severity_score` VIF=90) are mathematically correlated with components.

**Strategy:**
1. **Assessment:** Calculate Spearman correlations (handles mixed data types) and VIF
2. **Documentation:** Track pairs with |ρ| > 0.80 but DON'T drop features
3. **Solution:** Use Elastic Net regression (handles multicollinearity mathematically through penalization)
4. **Interpretation:** Group highly correlated features conceptually (see below)

**Why Spearman?** Data mixes binary, ordinal, and continuous variables - Spearman handles this better than Pearson.

### Machine Learning Models

**Primary Models (used throughout):**
1. **Elastic Net Logistic Regression** - Primary for interpretable coefficients
   - Combines L1 (Lasso) + L2 (Ridge) penalties
   - Handles multicollinearity while maintaining interpretability
   - Hyperparameters: α (mixing ratio), λ (regularization strength)
   - Tune using 5-fold cross-validation

2. **Random Forest** - For non-linear patterns and TreeSHAP
   - Captures interactions automatically
   - Less affected by multicollinearity
   - Use for SHAP analysis (more stable than linear models)

3. **XGBoost** - Gradient boosting alternative (optional)

**Evaluation metrics:**
- AUC-ROC (primary metric)
- Sensitivity (priority for screening tools)
- Specificity
- Calibration (Hosmer-Lemeshow test, calibration plots)
- Clinical utility (decision curve analysis)

### Cross-Method Validation (CRITICAL)

**Purpose:** Ensure feature importance findings are stable, not artifacts of single method.

**Process:**
1. **Elastic Net:** Extract standardized coefficients
2. **Random Forest:** Calculate TreeSHAP values
3. **Permutation Importance:** Shuffle each feature, measure performance drop
4. **Compare rankings:** Only trust features in top ranks across ALL three methods

**Example output:**
```
Feature            | Elastic_Net_β | Rank | RF_SHAP | Rank | Perm_Imp | Rank | Consensus
-------------------|---------------|------|---------|------|----------|------|----------
dv_sexual          | 0.48          | 1    | 0.16    | 1    | 0.18     | 1    | ✓ STRONG
dv_severity_score  | 0.31          | 2    | 0.14    | 2    | 0.15     | 2    | ✓ STRONG
sought_help        | 0.22          | 3    | 0.11    | 4    | 0.12     | 3    | ✓ MODERATE
```

**Interpretation confidence:**
- **STRONG:** Top 5 in all 3 methods → High confidence for interviews/manuscript
- **MODERATE:** Top 10 in 2/3 methods → Moderate confidence, include but note
- **WEAK:** Inconsistent rankings → Exploratory only

### Model Interpretation Strategy

**CRITICAL: Different methods for different models**

#### For Elastic Net (Linear Models):
**DO NOT use SHAP** - Coefficients are already interpretable!

**Process:**
1. Standardize features (mean=0, SD=1) before fitting
2. Extract coefficients (now comparable across features)
3. Bootstrap for 95% confidence intervals (1,000 iterations)
4. Create forest plot

**Interpretation:**
- β coefficient = change in log-odds per 1 SD increase in predictor
- Positive β = risk factor, Negative β = protective factor
- Larger |β| = stronger association

#### For Random Forest (Non-Linear Models):
**USE TreeSHAP** (NOT KernelSHAP) - More robust with correlated features

**Process:**
1. Fit Random Forest model
2. Calculate TreeSHAP values (built-in algorithm)
3. Create summary plots (beeswarm, bar charts)
4. Dependence plots for top features

**Interpretation:**
- SHAP value = contribution to prediction for each person
- Positive SHAP = increases risk, Negative SHAP = decreases risk
- Average |SHAP| across all people = feature importance

### Handling Correlated Features in SHAP

**Problem:** When features are highly correlated (|ρ| > 0.80), SHAP may arbitrarily distribute importance between them.

**Example:** `dv_sexual` and `sexual_violence_x_frequency` with ρ=0.999 are essentially the same feature.

**Solution:**

1. **Identify correlated pairs** from Week 1 correlation matrix
2. **Group conceptually** when interpreting:
   - If dv_sexual and sexual_violence_x_frequency both rank high → Report as "sexual violence (presence/pattern)"
   - Sum their SHAP values for true total importance
3. **Watch for artifacts:**
   - Two correlated features with OPPOSITE SHAP directions → Likely artifact, treat as single construct
   - Dramatic ranking changes between train/test → Model unstable

**Documentation for team:**
```
CORRELATED FEATURE INTERPRETATION GUIDE:

Sexual Violence Features (ρ = 0.999):
- dv_sexual (binary) + sexual_violence_x_frequency (interaction)
- These are mathematically redundant
- INTERPRETATION: Treat as "sexual violence (presence/pattern)" construct
- For interviews: Focus on sexual violence generally, not splitting hairs

Severity Score vs Components:
- dv_severity_score is composite of types, frequency, sexual violence
- If severity_score ranks high: "overall DV burden matters"
- If individual components rank high: "specific aspects matter uniquely"
- Both can be true (complementary information)
```

### Theory-Driven vs Data-Driven Validation (Week 11)

**Purpose:** Test if your theory-driven composite (`dv_severity_score`) performs better than letting the model learn weights.

**Three models compared:**
- **Model A:** Theory-driven (severity_score with sexual×5 weight)
- **Model B:** Data-driven components (Elastic Net learns weights for types, frequency, sexual separately)
- **Model C:** Fully data-driven (all raw features, no composites)

**Evaluation:** Compare AUC, calibration, clinical utility

**Interpretation:**
- If Model A ≈ Model B: Theory validated, use simpler composite
- If Model B > Model A: Data-driven weights better, report Elastic Net coefficients
- Week 11 sensitivity analysis will determine which approach to use

### Qualitative Integration

**Sampling strategy (n=20-25 interviews):**
- **High-risk (50%):** Top 20% predicted probability from preliminary model
- **False negatives (20%):** High symptoms but low predicted risk (what are we missing?)
- **Resilience cases (15%):** High DV but no symptoms (protective factors)
- **Children subgroups (15%):** Parental violence, help-seeking barriers

**Interview guide:** Informed by preliminary Elastic Net coefficients + SHAP findings

**Analysis approach:**
- **Deductive codes:** From SHAP-identified themes (sexual violence impact, help-seeking paradox, etc.)
- **Inductive codes:** Emergent themes from interviews
- **Triangulation matrix:** Links quantitative findings to qualitative themes

**Example triangulation:**
```
| Quant Finding (Elastic Net + SHAP) | Qual Theme | Integrated Interpretation |
|-------------------------------------|------------|---------------------------|
| Sexual violence β=0.48 (highest)    | Profound shame, isolation, self-blame | Model correctly weights sexual violence; interviews reveal *why* (stigma → untreated → severe symptoms) |
| Help-seeking β=+0.22 (risk factor)  | Help sought after crisis; services ineffective | Help-seeking marks severity, not protection; need earlier intervention |
```

### Screening Tool Development (Week 10)

**Method:** Convert Elastic Net coefficients to integer points (Sullivan's proportional scaling)

**Process:**
1. Fit Elastic Net on training set (80%)
2. Extract standardized coefficients
3. Scale proportionally: Largest coefficient → 5 points, others scaled accordingly
4. Round to integers for field usability
5. Validate on independent test set (20%)

**Example:**
```
Sexual violence: β=0.48 → 5 points (highest)
Severity score: β=0.31 → 3 points
Sought help: β=0.24 → 2 points
PHQ-9 item 9 (suicidal thoughts): β=0.43 → Scale 0-5 by frequency
PCL-5 total: β=0.012 per point → Divide by 5
```

**Final tool:** 8 items, 0-28 range, cutoff determined by decision curve analysis

**Validation criteria:**
- AUC loss from full model < 5%
- Sensitivity ≥ 75% (priority for screening)
- Calibration adequate (Hosmer-Lemeshow p > 0.05)

## Project-Specific Considerations

### Cultural Context
This is research with a vulnerable refugee population experiencing trauma. Code should:
- Maintain sensitivity in variable naming and documentation
- Preserve data privacy (all data should be de-identified)
- Follow ethical guidelines outlined in the work plan

### Data Files
Raw data files are Excel format (`.xlsx`) located in `Code/Dataset/`:
- Women: `For_women_Rohingya_DV_-v1.xlsx`
- Children: `For_children_Rohingya_Dv_-_all_versions_-_labels_-_2025-08-01-13-57-11.xlsx`

**Note:** These files contain Bengali Unicode characters that need cleaning.

### Text Processing
Common data issues to handle:
- Bengali Unicode: `[\u0980-\u09FF]+`
- Typos: "Nearly every days" → "Nearly every day", "couldhave" → "could have"
- Multi-select fields: Inconsistent separators (commas, semicolons)
- Whitespace in column names

## Expected Key Findings (from preliminary analysis)

Based on the comprehensive work plan and preliminary modeling strategy, these are the anticipated findings to guide analysis:

**Cross-Method Validated Predictors (HIGH CONFIDENCE):**
- **Sexual violence:** Strongest predictor (β≈0.48, consistent across Elastic Net, RF SHAP, permutation importance)
- **DV severity score:** Second strongest (β≈0.31)
- **Help-seeking:** Paradoxical risk factor (β≈+0.22) - marks crisis point, not protection

**Help-Seeking Paradox:** People seek help BECAUSE they're severe, not before. Services often ineffective or cause retaliation. This requires interview exploration.

**Longitudinal Findings (EXPECTED):**
- **Chronic DV trajectory:** Worst mental health outcomes at Wave 2
- **Resolved DV:** Shows improvement in symptoms
- **Recent Onset:** Shows worsening from baseline
- **Cross-sectional AUC > Prognostic AUC:** Expected due to sample size and temporal uncertainty

**Underpredicted by Models (FALSE NEGATIVES):**
- Chronic emotional/verbal abuse without physical violence
- Pre-displacement trauma (unmeasured confounder)
- Economic stressors not captured

**Resilience Factors (from interviews):**
- Strong social support networks
- Religious faith and coping
- Future hope and pre-displacement strengths

**Model Performance Targets:**
- Cross-sectional model (n=1,200): AUC ≥ 0.82, Sensitivity ≥ 80%
- Prognostic model (n=480): AUC ≥ 0.75, Sensitivity ≥ 75%
- 8-item screening tool: AUC within 5% of full model

**Qualitative Themes (EXPECTED):**
- Sexual violence: Profound shame, isolation, self-blame, rarely disclosed
- Emotional abuse: Described as "worse than hitting" due to daily cumulative nature
- Children with parental violence: Normalization, belief they deserved it
- Pre-displacement trauma: Major unmeasured factor affecting current symptoms

## Critical Implementation Reminders

### Temporal Windows (CRITICAL - DO NOT DEVIATE)
- **Wave 2 Panel Survey MUST use "since last interview" language**
- DO NOT ask "DV in past 12 months" at 2-month follow-up (creates 10-month overlap)
- Correct: "Since our last interview approximately [X] days ago, have you experienced any domestic violence?"
- This is essential for temporal validity and proper longitudinal analysis

### SHAP Interpretation Rules
- **Elastic Net:** Use coefficients, NOT SHAP
- **Random Forest:** Use TreeSHAP (more stable with correlated features)
- **Correlated features (|ρ| > 0.80):** Group conceptually, report as single construct
- **Cross-validate:** Feature must rank high in ALL three methods (coefficients, SHAP, permutation) for HIGH confidence

### Multicollinearity Strategy
- **DO NOT drop correlated features** - Elastic Net handles them mathematically
- **DO document** correlation matrix and VIF values
- **DO group** correlated features when interpreting results
- VIF > 10 is EXPECTED for composite scores - this is OK

### Model Comparison Framework
- **Cross-sectional model:** Identifies who currently has condition (screening)
- **Prognostic model:** Predicts who will develop condition (stronger causality)
- **Change score model:** Isolates effect of recent exposure (temporal specificity)
- All three provide complementary evidence

### Screening Tool Development
- **Derive points from Elastic Net coefficients** (Sullivan's proportional scaling)
- Largest coefficient → 5 points, others scaled proportionally
- This is DATA-DRIVEN, not arbitrary
- Validate on independent 20% test set
- Acceptable AUC loss: < 5% from full model

### Reproducibility Requirements
- All scripts: `random.seed(42)` and `np.random.seed(42)`
- Document exact package versions used
- Save all model objects with timestamps
- Log all data transformations with DataCleaner class

## Reference Documentation

For detailed methodology and week-by-week implementation plan, see:
- **`work_plan2.md`**: Complete 12-week prospective longitudinal study plan with:
  - Statistical concepts explained for non-statisticians
  - Revised temporal windows ("since last interview" design)
  - Cross-method validation strategy (Elastic Net + SHAP + permutation)
  - Data-driven screening tool development (coefficient-derived points)
  - Qualitative integration with triangulation matrix
  - Six sensitivity analyses including theory vs data-driven validation
  - Week-by-week deliverables and code specifications

- **`workplan.md`**: Original work plan (superseded by work_plan2.md but kept for reference)
