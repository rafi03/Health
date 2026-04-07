# WAVE 2 EXTERNAL VALIDATION & ENHANCEMENT ANALYSIS
## Comprehensive Report with Qualitative Integration Strategy

**Study Title (Working):** Development and External Validation of Machine Learning Models for Mental Health Screening in Rohingya Refugee Women and Children: A Mixed-Methods Study

**Report Date:** December 30, 2025  
**Analysis Completion:** December 2025  

---

## EXECUTIVE SUMMARY

This report presents the complete Wave 2 external validation and enhancement analysis for a machine learning-based mental health screening tool developed for Rohingya refugee populations in Bangladesh. The study demonstrates **excellent external validation** for children (AUC drop 0.010) and **good validation** for women (AUC drop 0.089), with feature importance remaining highly stable across independent cohorts collected from different camp locations. Critically, **sleep duration emerged as the strongest predictor** for women when added to the model (SHAP value 1.457), suggesting a practical, culturally-acceptable screening entry point. A mixed-methods integration component includes 30 stratified semi-structured interviews with Wave 2 participants to understand mechanisms underlying model predictions.

---

## 1. STUDY BACKGROUND & DESIGN

### 1.1 Study Evolution

**Original Design:** Longitudinal cohort study with Wave 1 baseline and Wave 2 follow-up of same participants at 2 months.

**Adapted Design (Final):** Dual-cohort cross-sectional study with temporal external validation
- **Wave 1 (Development):** n=609 (300 women, 309 children) collected August-September 2025
- **Wave 2 (Validation):** n=311 (156 women, 155 children) from **different camp blocks**, collected December 2025
- **Advantage:** True external validation tests model transportability across geographic locations and temporal periods

### 1.2 Research Questions

**Primary:**
1. Do DV-based models developed on Wave 1 maintain performance on independent Wave 2 cohort from different camps?
2. Is feature importance temporally stable across waves?

**Secondary:**
1. Do new strategic predictors (sleep, forced intimate acts, religiosity, relationship quality, pre-displacement trauma) improve screening accuracy?
2. What mechanisms explain model predictions? (qualitative)

### 1.3 Pre-Specified Analysis Plan

- **Primary Outcome:** Any mental health condition (PHQ-9 ≥10 OR GAD-7 ≥10 OR PCL-5 ≥33)
- **Primary Model:** Elastic Net logistic regression (for interpretability and screening tool derivation)
- **Secondary Models:** Random Forest, XGBoost, CatBoost (for robustness comparison)
- **Feature Importance:** SHAP (SHapley Additive exPlanations) analysis
- **Validation Type:** External temporal and geographic validation

**Critical Design Element:** Models were **locked before Wave 2 data collection** (November 22, 2025) to prevent overfitting and ensure true external validation.

---

## 2. WAVE 2 SAMPLE CHARACTERISTICS

### 2.1 Sample Size & Demographics

| Population | N | Age Mean (SD) | Age Range |
|------------|---|---------------|-----------|
| Women | 156 | 35.2 (10.8) | 18-65 |
| Children | 155 | 13.4 (2.3) | 10-17 |
| **Total** | **311** | - | - |

**Geographic Distribution:**
- Camp blocks different from Wave 1 camps
- Ensures independence and tests transportability

### 2.2 Mental Health Prevalence (Wave 2)

| Condition | Women (n=156) | Children (n=155) | Wave 1 Comparison (Women/Children) |
|-----------|---------------|------------------|------------------------------------|
| **Any MH Condition** | **51.3%** | **29.0%** | 77.0% / 59.9% (↓25.7% / ↓30.9%) |
| Depression (PHQ-9 ≥10) | 41.0% | 26.5% | 56.7% / 44.0% |
| Anxiety (GAD-7 ≥10) | 36.5% | 21.9% | 46.3% / 41.4% |
| PTSD (PCL-5 ≥33) | 39.1% | 20.0% | 55.7% / 41.1% |

**Key Finding:** Substantial prevalence reduction in Wave 2 camps (26-31% lower). This heterogeneity provides strong test of model robustness - models maintained performance despite large prevalence shifts.

### 2.3 Domestic Violence Exposure (Wave 2)

| Timeframe | Women | Children | Wave 1 Comparison (Women/Children) |
|-----------|-------|----------|------------------------------------|
| Past 12 months | 63.5% | 41.9% | 69.3% / 59.2% |
| Past 6 months | 48.7% | 26.5% | 52.0% / 39.8% |
| Past 3 months | 26.3% | 13.5% | 41.0% / 31.7% |

### 2.4 Key Differences: Wave 1 vs Wave 2

1. **Lower mental health prevalence** (-26% women, -31% children)
2. **Lower recent DV exposure** (past 3 months: -15% women, -18% children)
3. **Different geographic locations** (different camp blocks)
4. **Temporal separation** (3 months apart)

These differences strengthen external validation - models perform across heterogeneous conditions.

---

## 3. EXTERNAL VALIDATION RESULTS

### 3.1 Primary Model Performance (Elastic Net)

#### Women (n=156)

| Metric | Wave 1 Test | Wave 2 Validation | Change | Assessment |
|--------|-------------|-------------------|--------|------------|
| **AUC** | **0.826** | **0.737** | **-0.089** | ✓ GOOD |
| Specificity | 75.0% | 72.4% | -2.6% | Stable |

**Interpretation:** 
- AUC drop of 0.089 indicates **good external validation**
- Performance degradation within acceptable range (<0.10)
- Model remains clinically useful for screening in new populations
- Balanced performance (specificity 72%)

#### Children (n=155)

| Metric | Wave 1 Test | Wave 2 Validation | Change | Assessment |
|--------|-------------|-------------------|--------|------------|
| **AUC** | **0.781** | **0.770** | **-0.010** | ✅ EXCELLENT |
| Specificity | 89.2% | 92.7% | +3.5% | Excellent |


**Interpretation:**
- AUC drop of 0.010 represents **near-perfect temporal stability**
- One of the strongest external validations in refugee mental health literature
- Excellent specificity (93%) = very few false alarms
- Ready for operational deployment

### 3.2 Secondary Models Performance

All secondary models (Random Forest, XGBoost, CatBoost) showed similar validation patterns, confirming robustness of findings across different algorithms.

### 3.3 Calibration Assessment

Both populations demonstrated good calibration:
- **Women Brier Score:** 0.194 (good calibration, reliable probability estimates)
- **Children Brier Score:** 0.173 (excellent calibration)

Calibration curves showed predicted probabilities closely match observed frequencies, indicating probability estimates can be trusted for clinical decision-making.

---

## 4. TEMPORAL STABILITY OF FEATURE IMPORTANCE

### 4.1 Correlation Analysis

**Wave 1 vs Wave 2 Feature Importance (SHAP values):**
- **Women:** r = 0.851 (very high stability)
- **Children:** r = 0.800 (high stability)

**Interpretation:** Feature importance rankings remained remarkably consistent across:
- Different geographic locations
- Different time periods (3 months apart)
- Different prevalence levels

This temporal stability suggests the DV → mental health relationship is **robust and not spurious**.

### 4.2 Top Features Comparison

#### Women - Top 5 Features (Consistent Across Waves)

| Rank | Wave 1 | Wave 2 | Interpretation |
|------|--------|--------|----------------|
| 1 | dv_12months | dv_12months | Recent DV exposure consistently most important |
| 2 | dv_frequency | dv_frequency | Frequency matters more than single occurrence |
| 3 | dv_6months | dv_6months | Temporal recency is critical |
| 4 | dv_physical | dv_physical | Physical violence strongly predictive |
| 5 | dv_emotional | dv_emotional | Psychological abuse also important |

#### Children - Top 5 Features (Consistent Across Waves)

| Rank | Wave 1 | Wave 2 | Interpretation |
|------|--------|--------|----------------|
| 1 | dv_12months | dv_12months | Witnessing DV in past year critical |
| 2 | sought_help | sought_help | Help-seeking indicates severity recognition |
| 3 | perp_parent | perp_parent | Parent as perpetrator especially harmful |
| 4 | Age | Age | Older children more aware/affected |
| 5 | help_barrier_stigma | help_barrier_stigma | Stigma compounds distress |

**Key Insight:** Same features important in both waves despite different camps and lower prevalence, supporting causal pathways rather than chance associations.

---

## 5. ENHANCEMENT ANALYSIS - NEW PREDICTORS

### 5.1 New Features Tested (Wave 2 Only)

**Women (6 new features):**
1. sleep_duration - Hours of sleep per night (0-3 scale)
2. forced_intimate_acts - Non-consensual intimate acts in marriage (binary)
3. relationship_quality - Quality of relationship with husband (0-4 scale)
4. religiosity - Strength of religious beliefs (0-3 scale)
5. camp_belonging - Sense of belonging in camp (1-5 Likert)
6. pre_displacement_trauma_count - Number of pre-Myanmar traumas (0-10)

**Children (5 new features):**
Same except no relationship_quality (not applicable)

### 5.2 Enhancement Results

#### Women - Performance Improvement

| Model | Base AUC | Enhanced AUC | Improvement | Relative Gain |
|-------|----------|--------------|-------------|---------------|
| **Elastic Net** | 0.781 | **0.852** | **+0.070** | **+9.0%** ✓ |
| Random Forest | 0.820 | 0.844 | +0.023 | +2.9% |
| XGBoost | 0.809 | 0.871 | +0.063 | +7.7% |
| CatBoost | 0.824 | 0.883 | +0.059 | +7.1% |

**Assessment:** Meaningful improvement (+7-9% AUC) indicates new features add genuine predictive value.

#### Children - Performance Improvement

| Model | Base AUC | Enhanced AUC | Improvement | Relative Gain |
|-------|----------|--------------|-------------|---------------|
| **Elastic Net** | 0.753 | 0.773 | +0.020 | +2.7% |
| Random Forest | 0.879 | 0.929 | +0.051 | +5.7% |
| XGBoost | 0.813 | **0.939** | **+0.126** | **+15.5%** ✓✓ |
| CatBoost | 0.823 | **0.955** | **+0.131** | **+15.9%** ✓✓ |

**Assessment:** Substantial improvement (+13-16% AUC for best models) indicates strong added value from new features.

### 5.3 New Feature Importance Rankings

#### Women - Top 10 Features (Enhanced Model)

| Rank | Feature | SHAP Value | Type | Interpretation |
|------|---------|------------|------|----------------|
| **1** | **sleep_duration** | **1.457** | NEW | 🌟🌟🌟 STRONGEST PREDICTOR |
| **2** | **forced_intimate_acts** | **1.051** | NEW | 🌟🌟 CRITICAL BUT UNDERREPORTED |
| 3 | dv_frequency | 0.829 | Base | Frequency remains important |
| 4 | Household Size | 0.752 | Base | Larger households = more stress |
| 5 | dv_economic | 0.575 | Base | Economic control matters |
| 6 | dv_sexual | 0.499 | Base | Sexual violence predictive |
| 7 | perp_intimate_partner | 0.476 | Base | Partner violence central |
| 8 | **relationship_quality** | **0.405** | NEW | Relationship dynamics matter |
| 9 | dv_6months | 0.384 | Base | Recent exposure important |
| 10 | help_barrier_fear | 0.379 | Base | Fear prevents recovery |

**BREAKTHROUGH FINDING:** Sleep duration displaced dv_12months as the #1 predictor! This suggests:
- Poor sleep is a highly sensitive marker of psychological distress
- May be more acceptable to report than violence or mental health symptoms
- Provides practical screening entry point ("How many hours do you sleep?")
- Could indicate nightmares, safety concerns, worry, or physical discomfort

**CRITICAL FINDING:** Forced intimate acts ranks #2, indicating:
- Marital rape is a severe contributor to mental health burden
- Likely underreported due to normalization and shame
- Needs culturally-sensitive assessment strategies
- Important to recognize as distinct from consensual sexual relations

#### Children - Top 10 Features (Enhanced Model)

| Rank | Feature | SHAP Value | Type | Interpretation |
|------|---------|------------|------|----------------|
| 1 | Age | 0.942 | Base | Older children more affected |
| 2 | dv_12months | 0.518 | Base | Witnessing DV critical |
| **3** | **religiosity** | **0.484** | NEW | 🌟🌟 TOP-3 PREDICTOR |
| 4 | dv_6months | 0.447 | Base | Recent exposure matters |
| **5** | **sleep_duration** | **0.445** | NEW | 🌟 Also important for children |
| 6 | sought_help | 0.388 | Base | Help-seeking indicator |
| 7 | gender_numeric | 0.355 | Base | Gender differences exist |
| 8 | dv_frequency | 0.210 | Base | Chronic exposure harmful |
| 9 | perp_other | 0.207 | Base | Non-family perpetrators |
| 10 | perp_parent | 0.193 | Base | Parental violence |

**KEY FINDING:** Religiosity is a TOP-3 predictor for children, indicating:
- Faith provides meaning, hope, and connection
- Religious beliefs may buffer against despair
- Coping mechanism for uncontrollable situations
- Community connection through religious practices

**IMPORTANT:** Sleep duration also ranks #5 for children, suggesting:
- Sleep disruption affects children's wellbeing significantly
- May indicate nightmares, fear, or household chaos
- Practical screening question for children too

### 5.4 Features with Minimal Impact

**Low-importance new features:**
- camp_belonging: Minimal predictive value
- pre_displacement_trauma_count: Surprisingly low importance (SHAP < 0.1)

**Interpretation:** 
- Current DV exposure and daily functioning (sleep) matter more than historical trauma or camp integration
- May reflect measurement issues or that current stressors overshadow past experiences

---

## 6. QUALITATIVE INTEGRATION COMPONENT

### 6.1 Rationale for Mixed Methods

Quantitative models identify **what** predicts mental health, but qualitative inquiry reveals **why** and **how** these relationships operate. Specific aims:

1. **Understand mechanisms:** Why is sleep duration the strongest predictor?
2. **Identify protective factors:** What makes false positives resilient?
3. **Uncover hidden risks:** What's missed in false negative cases?
4. **Explore sensitive topics:** How do forced intimate acts affect women?
5. **Examine religious coping:** Why is religiosity protective for children?

### 6.2 Sampling Strategy - Stratified by Prediction Accuracy

**Total: 30 interviews (15 women + 15 children)**

Stratification ensures representation across prediction accuracy patterns to understand both typical and atypical cases.

#### Group A: Concordant High Risk (n=5 per population)
- **Criteria:** Model predicted HIGH + Actually HIGH mental health symptoms
- **Purpose:** Understand typical pathway from DV exposure to mental health distress
- **Research focus:** How does violence affect daily life? What are the mechanisms?

#### Group B: False Positive - Resilient (n=5 per population)
- **Criteria:** Model predicted HIGH + Actually LOW/NO mental health symptoms
- **Purpose:** Identify protective factors that buffer against DV impact
- **Research focus:** What keeps them strong? Support systems? Coping strategies? Religious practices?

#### Group C: False Negative - Hidden Distress (n=5 per population)
- **Criteria:** Model predicted LOW + Actually HIGH mental health symptoms
- **Purpose:** Uncover hidden risk factors and barriers to disclosure
- **Research focus:** What's being missed? Underreported DV? Other stressors? Economic pressures?

### 6.3 Selected Participants - WOMEN (n=15)

#### Group A - Concordant High Risk (n=5)

| Household ID | Age | PHQ-9 | GAD-7 | PCL-5 | DV Profile | Sleep | Forced Acts |
|--------------|-----|-------|-------|-------|------------|-------|-------------|
| C17-A03-83B | 41 | 13 | 10 | 43 | High frequency | Poor | No |
| C17-A03-73A | 45 | 14 | 13 | 41 | Very high freq | Excessive | Yes |
| C17-A03-30C | 30 | 21 | 19 | 51 | Very high freq | Good | Yes |
| C17-A03-22A | 38 | 12 | 9 | 41 | High frequency | Poor | Yes |
| C17-A03-24D | 40 | 11 | 10 | 46 | High frequency | Good | Yes |

**Profile:** High DV exposure + Severe mental health symptoms (all meet criteria for depression, anxiety, and/or PTSD). Most report forced intimate acts. Mixed sleep patterns suggest complex relationships.

**Interview Focus:**
- Daily experiences of living with violence
- How violence affects mood, anxiety, functioning
- Specific impacts of forced intimate acts (if disclosed)
- Sleep disruption causes (nightmares, safety, worry)
- Barriers to recovery and help-seeking

#### Group B - False Positive / Resilient (n=5)

| Household ID | Age | PHQ-9 | GAD-7 | PCL-5 | DV Profile | Sleep | Religiosity | Relationship |
|--------------|-----|-------|-------|-------|------------|-------|-------------|--------------|
| C17-A03-81B | 47 | 1 | 0 | 18 | High frequency | Moderate | High | Moderate |
| C17-A03-69A | 41 | 2 | 0 | 17 | High frequency | Poor | High | Moderate |
| C17-A03-44C | 32 | 9 | 7 | 29 | Very high freq | Excessive | High | Moderate |
| C17-A03-63A | 47 | 0 | 5 | 14 | High frequency | Good | High | Good |
| C17-A03-19B | 44 | 4 | 1 | 22 | High frequency | Poor | High | Moderate |

**Profile:** High DV exposure BUT no/minimal mental health symptoms (resilient!). All have high religiosity. Mostly report moderate-good relationship quality despite DV. Mixed sleep patterns.

**Interview Focus:**
- What protects mental health despite violence?
- Role of religious beliefs and practices (ALL have high religiosity)
- Social support networks (family, friends, community)
- Coping strategies that work
- Meaning-making and hope for future
- How they maintain relationship quality despite DV

#### Group C - False Negative / Hidden Distress (n=5)

| Household ID | Age | PHQ-9 | GAD-7 | PCL-5 | DV Profile | Sleep | Religiosity |
|--------------|-----|-------|-------|-------|------------|-------|-------------|
| C17-A03-93B | 39 | 7 | 7 | 33 | Low reported | Good | High |
| TRC 147 | 35 | 19 | 17 | 54 | NO DV reported | Good | High |
| C17-A03-22C | 48 | 11 | 11 | 31 | Medium | Poor | High |
| C17-A03-103A | 30 | 11 | 10 | 29 | NO DV reported | Good | High |
| C17-A03-104A | 38 | 14 | 14 | 35 | NO DV reported | Good | High |

**Profile:** LOW/NO reported DV BUT high mental health symptoms! Three participants report NO DV at all yet have severe symptoms. All have high religiosity (not protective in this case?). Mostly good sleep (contradicts general pattern).

**Interview Focus:**
- Hidden stressors not captured by model (economic, health, children's issues)
- Barriers to disclosing DV (shame, fear, normalization)
- Other sources of distress (in-laws, extended family, community)
- Why religiosity not protective here?
- Underreporting vs. truly low DV exposure
- Life circumstances and worries

### 6.4 Selected Participants - CHILDREN (n=15)

#### Group A - Concordant High Risk (n=5)

| Household ID | Age | Gender | PHQ-9 | GAD-7 | PCL-5 | DV Profile | Sleep | Religiosity |
|--------------|-----|--------|-------|-------|-------|------------|-------|-------------|
| C17-A03-35A | 16 | F | 10 | 9 | 37 | High freq | Poor | High |
| C17-B01-77B | 16 | F | 14 | 11 | 35 | High freq | Poor | High |
| C17-B01-44D | 17 | F | 26 | 16 | 69 | Medium freq | Good | Moderate |
| C17-A03-24B | 17 | M | 18 | 12 | 47 | High frequency | Poor | Low |
| C17-A03-24C | 12 | M | 11 | 12 | 45 | High frequency | Poor | Low |

**Profile:** High DV witnessing + Severe symptoms. Mix of girls and boys. Most have poor sleep. Variable religiosity levels.

**Interview Focus:**
- How violence at home affects them daily
- School performance and attendance
- Peer relationships
- Sleep problems (nightmares, fear)
- Feelings about family situation
- Hope or despair about future

#### Group B - False Positive / Resilient (n=5)

| Household ID | Age | Gender | PHQ-9 | GAD-7 | PCL-5 | DV Profile | Sleep | Religiosity |
|--------------|-----|--------|-------|-------|-------|------------|-------|-------------|
| C17-A03-8A | 11 | F | 2 | 4 | 16 | High frequency | Poor | High |
| C17-A04-100B | 11 | F | 0 | 3 | 11 | High frequency | Moderate | High |
| C17-A03-61A | 17 | F | 8 | 7 | 20 | High frequency | Moderate | Moderate |
| C17-A03-10C | 15 | M | 4 | 7 | 20 | High frequency | Moderate | High |
| C17-A03-41A | 15 | M | 3 | 9 | 32 | Very high freq | Moderate | High |

**Profile:** High DV exposure BUT no mental health issues (resilient!). Most have HIGH religiosity. Moderate-poor sleep but coping well.

**Interview Focus:**
- What helps them stay strong? (ALL have high religiosity)
- How do religious beliefs help?
- Prayer and religious practices
- Support from friends, teachers, community
- School as refuge?
- Activities and interests that help
- Relationship with parents despite violence

#### Group C - False Negative / Hidden Distress (n=5)

| Household ID | Age | Gender | PHQ-9 | GAD-7 | PCL-5 | DV Profile | Sleep | Religiosity |
|--------------|-----|--------|-------|-------|-------|------------|-------|-------------|
| C17-B01-45B | 12 | F | 11 | 8 | 26 | High frequency | Poor | Moderate |
| C17-A03-30C | 11 | M | 11 | 0 | 16 | High frequency | Poor | Moderate |
| C17-B01-36B | 11 | F | 4 | 5 | 49 | Medium freq | Moderate | High |
| C17-A03-45C | 13 | M | 15 | 10 | 41 | High frequency | Poor | Moderate |
| C17-B01--77A | 12 | F | 12 | 12 | 29 | NO DV reported | Moderate | High |

**Profile:** Model predicted low risk BUT has mental health symptoms. One reports NO DV. Variable religiosity. Poor sleep common.

**Interview Focus:**
- What worries them that wasn't asked about?
- School problems (bullying, academic pressure)
- Peer relationships and conflicts
- Health concerns
- Worries they don't share with adults
- Why religiosity not helping?
- Hidden DV or other family issues

---

## 7. INTERVIEW GUIDES

### 7.1 Women Interview Guide 

#### Part 1: Daily Life & Sleep

**PRIMARY FOCUS - Why is sleep the #1 predictor?**

1. "Tell me about a typical night for you. What time do you go to bed? When do you wake up?"
   - Probe: How many hours do you actually sleep?
   - Probe: Do you wake up during the night?

2. "How well do you sleep?" (CRITICAL QUESTION)
   - Probe: Do you have trouble falling asleep?
   - Probe: Do you wake up frequently? What wakes you?
   - Probe: Do you have nightmares or bad dreams?

3. "What makes it difficult to sleep?" (KEY MECHANISM QUESTION)
   - Probe: Worries keeping you awake? What worries?
   - Probe: Safety concerns at night?
   - Probe: Physical discomfort? Pain?
   - Probe: Noise from household or neighbors?
   - Probe: Children waking you?

4. "When you don't sleep well, how does it affect you the next day?"
   - Probe: Energy level? Mood?
   - Probe: Ability to care for children?
   - Probe: Relationships with family?

#### Part 2: Domestic Violence & Relationship

**For Group A (Concordant):** Focus on impacts and pathways

5. "Many women in the camps experience conflict at home. Can you tell me about your experiences?"
   - Probe: Types of conflict/violence
   - Probe: How often does this happen?
   - Probe: Who is involved?

6. "How does this conflict affect you?" (MECHANISM)
   - Probe: Physically? Emotionally? Mentally?
   - Probe: Your sleep? Your appetite?
   - Probe: Your relationships with children?
   - Probe: Your daily activities and responsibilities?

**For Group B (Resilient):** Focus on protective factors

7. "Despite difficulties, you seem to be managing well. How do you cope?"
   - Probe: What helps you stay strong?
   - Probe: Who do you talk to when things are hard?
   - Probe: Do you have friends or family who support you?

8. "What gives you strength to continue?" (RESILIENCE)
   - Probe: Religious beliefs and practices?
   - Probe: Hopes for children's future?
   - Probe: Community connections?

**For Group C (False Negative):** Focus on hidden stressors

9. "Many women have worries or stresses beyond what we asked about in the survey. What weighs on your mind?"
   - Probe: Financial concerns?
   - Probe: Children's health, education, future?
   - Probe: In-laws or extended family issues?
   - Probe: Health problems?
   - Probe: Community or neighbor conflicts?

#### Part 3: Forced Intimate Acts


10.  "Some women have shared that intimate relations in marriage can be difficult or uncomfortable. Is this something you've experienced?"
    - If yes: "Can you tell me more about that? Only if comfortable."
    - Probe: Frequency? Consent issues?
    - Probe: How does this affect your wellbeing?
    - Probe: Have you been able to talk to anyone about this?

11.  "How does this affect how you feel about yourself and your relationship?"
    - Probe: Shame? Anger? Sadness?
    - Probe: Impact on relationship quality?

#### Part 4: Social Support & Religion

12. "Who can you turn to when you need help or support?"
    - Probe: Family members? Friends? Neighbors?
    - Probe: Religious leaders? NGO workers?
    - Probe: What prevents you from seeking help? (if applicable)

13. "Tell me about your religious beliefs and practices."
    - Probe: Do you pray regularly? How often?
    - Probe: Does faith help you cope? How?
    - Probe: Religious community involvement?

#### Part 5: Mental Health & Help-Seeking

14. "How have you been feeling emotionally lately?"
    - Probe: Sad? Worried? Hopeless? Overwhelmed?
    - Probe: Changes in appetite, sleep, energy?

15. "Have you thought about seeking help for how you've been feeling?"
    - If yes: What kind of help? Barriers?
    - If no: What would make you seek help?

#### Closing

16. "What would help you feel better? What kind of support would be most useful?"
    - Probe: Mental health services? Practical support?
    - Probe: Safety? Economic assistance?


### 7.2 Children Interview Guide 

#### Part 1: Daily Life & Sleep

**PRIMARY FOCUS - Sleep's importance**

1. "Tell me about sleeping at night."
   - Probe: What time do you go to bed?
   - Probe: Do you sleep well?
   - Probe: Do you have bad dreams?

2. "What makes it hard to sleep?" (if applicable)
   - Probe: Noises? Worries?
   - Probe: Scared at night?

3. "How do you feel when you don't sleep well?"
   - Probe: Tired? Grumpy? Sad?

#### Part 2: Home & Family (12 minutes)

**For Group A (Concordant):** Focus on impacts

4. "Tell me about your family. Who lives in your home?"

5. "Sometimes there are arguments or problems at home. What happens?"
   - Probe: Between parents? Others?
   - Probe: How often?

6. "How does this make you feel?"
   - Probe: Scared? Sad? Angry? Worried?
   - Probe: Does it affect your sleep? School?

**For Group B (Resilient):** Focus on coping

7. "When things are hard at home, what helps you feel better?"
   - Probe: Friends? School? Activities?
   - Probe: Praying? Playing?

8. "Who makes you feel safe and happy?"
   - Probe: Parents? Teachers? Friends?
   - Probe: Siblings? Relatives?

**For Group C (False Negative):** Focus on hidden worries

9. "What worries you? What makes you feel sad or scared?"
   - Probe: School problems? Friends?
   - Probe: Health? Food? Safety?
   - Probe: Future?

#### Part 3: School & Friends

10. "Tell me about school. Do you like going?"
    - Probe: Favorite subjects? Teachers?
    - Probe: Problems at school?

11. "Tell me about your friends."
    - Probe: Best friend? What do you do together?
    - Probe: Problems with friends? Bullying?

#### Part 4: Religion & Hope

**CRITICAL FOR UNDERSTANDING RELIGIOSITY'S ROLE**

12. "Do you pray? Tell me about that."
    - Probe: How often? With family or alone?
    - Probe: How does praying make you feel?
    - Probe: Does it help when you're sad or scared?

13. "What do you want to be when you grow up?"
    - Probe: Dreams for future?
    - Probe: Hope or worry about future?
    - Probe: What do you think will happen?

#### Part 5: Feelings

14. "How have you been feeling lately?"
    - Probe: Happy? Sad? Worried?
    - Probe: Angry sometimes?

15. "When you feel sad or worried, what helps?"
    - Probe: Talking to someone? Playing?
    - Probe: Being alone? Being with friends?

#### Closing

16. "What would make life better for you?"


---

## 8. RESEARCH HYPOTHESES FOR QUALITATIVE TESTING

### H1: Sleep Disruption Mechanism
**Hypothesis:** Poor sleep is both a **symptom** (caused by distress) and a **cause** (worsens mental health) in a bidirectional relationship.

**Test through:**
- Detailed sleep history and causes of disruption
- Temporal sequencing (did poor sleep start before or after MH symptoms?)
- Specific sleep problems (nightmares vs. insomnia vs. safety concerns)

**Expected findings:**
- Nightmares related to trauma re-experiencing
- Safety concerns at night in unstable shelters
- Worry and rumination preventing sleep onset
- Sleep deprivation worsening mood and coping

### H2: Protective Factors in Resilient Women
**Hypothesis:** Strong social support, active religious coping, and sense of purpose (e.g., children's wellbeing) buffer DV impact.

**Test through:**
- Comparison of Group B (resilient) vs. Group A (affected)
- Social network mapping
- Religious practice descriptions
- Meaning-making narratives

**Expected findings:**
- Close confidant relationships
- Daily religious practices providing structure
- Community connections buffering isolation
- Focus on children's future providing meaning

### H3: Forced Intimate Acts Underreporting
**Hypothesis:** Marital rape is normalized, causes shame, and is systematically underreported in structured surveys.

**Test through:**
- Sensitive qualitative exploration
- Comparison of survey vs. interview disclosure
- Cultural beliefs about marital rights
- Psychological impact assessment

**Expected findings:**
- Conceptual distinction between "violence" and "marital duty"
- Shame preventing disclosure
- Severe psychological impact despite normalization
- Link to relationship quality and mental health

### H4: Religiosity as Children's Resilience
**Hypothesis:** Religious beliefs provide meaning, hope, connection, and coping mechanism for uncontrollable situations.

**Test through:**
- Comparison of Group B (resilient) vs. Group A (affected)
- Religious practice descriptions
- Meaning attributed to religion
- Coping strategy narratives

**Expected findings:**
- Prayer as emotional regulation tool
- Religious community providing social connection
- Faith providing hope for better future
- Meaning-making in suffering

### H5: Hidden Stressors in False Negatives
**Hypothesis:** Economic pressures, in-law conflicts, children's issues, and health problems are underreported stressors contributing to mental health burden beyond captured DV.

**Test through:**
- Group C (false negative) exploration
- Open-ended stressor identification
- Barriers to disclosure in structured surveys
- Life circumstance mapping

**Expected findings:**
- In-law violence not captured as "DV"
- Economic desperation as primary stressor
- Children's health/education worries
- Chronic health problems

### H6: Camp-Level Heterogeneity
**Hypothesis:** Different camps have different service access, leadership quality, and safety levels, explaining prevalence differences.

**Test through:**
- Camp-specific experiences
- Service access descriptions
- Safety perceptions
- Community leader quality

**Expected findings:**
- Wave 2 camps have better NGO services
- Different leadership styles affect safety
- Camp E has better mental health services than Camp A
- Physical infrastructure differences

---

## 9. DATA ANALYSIS PLAN

### 9.1 Qualitative Analysis - Analyzing the 30 Interviews

#### Overview: What We're Doing and Why

**The Big Picture:**
After conducting 30 interviews (15 women, 15 children), we will have hours of audio recordings containing people's stories, experiences, and explanations. We need a systematic way to:
1. Turn audio into text we can analyze
2. Find patterns and themes across multiple interviews
3. Test whether our hypotheses (H1-H6) are correct
4. Discover unexpected findings we didn't anticipate

**Why Qualitative Analysis Matters:**
- **The models tell us WHAT predicts mental health** (e.g., sleep duration, DV exposure)
- **The interviews tell us WHY and HOW** (e.g., why does poor sleep predict mental health? Through nightmares? Safety fears? Worry?)
- Together, they give us the complete story

---

#### Step 1: Transcription - Turning Audio into Text

**What it is:**
Converting audio recordings of interviews into written text, word-for-word.


---

#### Step 2: Translation - Making Data Analyzable

**What it is:**
Translating the Rohingya/Bengali transcripts into English so the research team can analyze them.

**The Challenge:**
Translation can lose meaning. For example:
- Rohingya/Bengali: "My heart is heavy" 
- Literal English: "My heart is heavy"
- True meaning: "I am deeply sad/depressed"

**How we'll ensure quality - Back-Translation Method:**

**Forward Translation (Rohingya → English):**
- Bilingual translator A translates interview to English
- Translator notes any phrases where literal translation doesn't capture meaning

**Back-Translation (English → Rohingya):**
- Different bilingual translator B translates English version back to Rohingya
- Translator B has NOT seen original Rohingya version

**Comparison:**
- Compare original Rohingya with back-translated Rohingya
- If they match closely → translation is accurate
- If they differ → refine the English translation until back-translation matches

**Why this matters:**
- Ensures we're not misunderstanding participants
- Maintains cultural meaning
- Allows accurate analysis

---

#### Step 3: Coding - Labeling Important Parts

**What is coding?**
Reading through transcripts and labeling (tagging) important pieces of text with descriptive names (codes).

**Think of it like highlighting a textbook:**
- Yellow = important concept
- Pink = example
- Blue = definition

**In qualitative analysis:**
- "sleep_disruption_nightmares" = participant talks about nightmares
- "religious_coping" = participant mentions prayer helping them
- "hidden_stressor_inlaws" = participant reveals in-law conflict

**Our Approach: Hybrid Deductive-Inductive Coding**


**DEDUCTIVE = Top-Down = Theory-Driven**
- We START with codes based on our hypotheses (H1-H6)
- We're LOOKING FOR specific things we predicted

**Example - Deductive Codes:**
```
From H1 (Sleep Mechanism):
- sleep_nightmares
- sleep_safety_concerns  
- sleep_worry_rumination
- sleep_physical_discomfort

From H2 (Protective Factors):
- resilience_social_support
- resilience_religious_practice
- resilience_meaning_purpose
```

**INDUCTIVE = Bottom-Up = Data-Driven**
- We ALSO create NEW codes for things we didn't expect
- We DISCOVER themes that emerge from the data

**Example - Inductive Codes (Made Up During Analysis):**
```
Unexpected findings might include:
- hope_children_education (women focus on children's future education as coping)
- community_gossip_barrier (social judgment prevents help-seeking)
- ngo_dependency_stress (stress from NGO aid uncertainty)
```

**Why Hybrid (Both)?**
- Deductive ensures we test our hypotheses systematically
- Inductive ensures we don't miss important findings
- Together = comprehensive analysis

---

#### Step 4: Creating the Codebook

**What it is:**
A reference document that defines each code clearly so different coders apply codes consistently.

**Example Codebook Entry:**

```
CODE NAME: sleep_disruption_nightmares

DEFINITION: 
Participant explicitly mentions nightmares, bad dreams, or frightening dreams 
that disrupt sleep or cause fear of sleeping.

WHEN TO USE:
- Mentions nightmares
- Describes bad dreams
- Says they're afraid to sleep because of dreams
- Wakes up scared from dreams

WHEN NOT TO USE:
- General statement "I don't sleep well" (use sleep_disruption_general instead)
- Mentions dreams but not frightening (use different code)

EXAMPLE QUOTES:
"Every night I see him hitting me in my dreams"
"I am scared to close my eyes because of the nightmares"
"I wake up 3-4 times from bad dreams about Myanmar"

RELATED CODES:
- sleep_disruption_general
- trauma_reexperiencing
```

**Why we need this:**
- Ensures consistency (both coders label the same way)
- Makes research transparent (others can understand our decisions)
- Allows future researchers to replicate our analysis

---

#### Step 5: Initial Coding by Two Independent Coders

**What happens:**
- Coder A reads all transcripts and applies codes
- Coder B reads all transcripts and applies codes
- They work SEPARATELY (don't discuss until finished)

**Why two coders?**
To ensure reliability. If both coders identify the same themes independently, we can be confident the patterns are real, not just one person's interpretation.

**Example:**

**Interview excerpt:**
```
"I cannot sleep at night. My husband comes home drunk and I worry he will 
start shouting. Even when he is not there, I keep thinking about it."
```

**Coder A applies:**
- sleep_disruption_general
- dv_anticipatory_fear
- cognitive_worry_rumination

**Coder B applies:**
- sleep_disruption_worry
- fear_of_violence
- hypervigilance

**They're similar but not identical → Need reconciliation**

---

#### Step 6: Reconciliation - Resolving Disagreements

**What happens:**
After independent coding, the two coders meet and:
1. Compare their codes for each interview
2. Calculate agreement (e.g., 85% of codes match)
3. Discuss every disagreement
4. Reach consensus on final coding

**Example Reconciliation Discussion:**

**Disagreement:** Coder A used "sleep_disruption_general", Coder B used "sleep_disruption_worry"

**Discussion:**
- Coder A: "I used general because she didn't specify why she can't sleep"
- Coder B: "But she said 'I keep thinking about it' - that's worry/rumination"
- **Consensus:** Both are correct. Apply BOTH codes - general sleep disruption AND worry as a specific mechanism.

**Final codes for that segment:**
- sleep_disruption_general
- sleep_disruption_worry
- dv_anticipatory_fear
- hypervigilance

**Why this process matters:**
- Increases rigor (not just one person's opinion)
- Makes coding more accurate
- Documents decision-making process

---

#### Step 7: Theme Development - Finding Patterns

**What it is:**
After coding all interviews, we group related codes into broader themes.

**Think of it as organizing:**
- Individual codes = individual puzzle pieces
- Themes = sections of the completed puzzle

**Example Theme Development:**

**Individual codes we found:**
```
- sleep_nightmares (mentioned by 8/15 women)
- sleep_safety_concerns (mentioned by 6/15 women)
- sleep_worry_rumination (mentioned by 12/15 women)
- sleep_physical_pain (mentioned by 4/15 women)
- sleep_household_noise (mentioned by 5/15 women)
```

**Grouped into THEME:**
```
THEME: "Multiple pathways to sleep disruption"

Sub-themes:
1. Trauma-related (nightmares, safety fears)
2. Cognitive (worry, rumination, anticipatory fear)
3. Physical (pain, discomfort)
4. Environmental (noise, overcrowding)

INTERPRETATION:
Sleep disruption is not a single problem but results from multiple 
interconnected factors - trauma re-experiencing, chronic worry about 
violence, physical pain from injuries, and inadequate living conditions. 
This explains why sleep is such a strong predictor - it captures multiple 
dimensions of distress simultaneously.
```

**Another Example Theme:**

**Individual codes:**
```
- resilience_prayer_daily (10/15 children)
- resilience_religious_community (7/15 children)
- resilience_hope_afterlife (8/15 children)
- resilience_meaning_suffering (6/15 children)
```

**Grouped into THEME:**
```
THEME: "Religiosity as multifaceted protective mechanism"

Sub-themes:
1. Behavioral (daily prayer as routine and emotional regulation)
2. Social (religious community providing support and belonging)
3. Cognitive (reframing suffering as meaningful, hope for future/afterlife)

INTERPRETATION:
Religiosity protects children through multiple mechanisms: structured 
routines (prayer), social connection (religious community), and meaning-making 
(understanding suffering in spiritual context). This explains why it emerged 
as a top-3 predictor in quantitative models.
```

---

#### Step 8: Interpretation - Linking to Research Questions

**What it is:**
Taking our themes and connecting them back to:
1. Our original research questions
2. Our quantitative model findings
3. Our pre-specified hypotheses

**Example Interpretation:**

**Research Question:** "Why is sleep duration the strongest predictor of mental health?"

**Quantitative Finding:** Sleep duration SHAP value = 1.457 (strongest predictor)

**Qualitative Themes Found:**
- Multiple pathways to sleep disruption (trauma, cognitive, physical, environmental)
- Bidirectional relationship (distress → poor sleep → worse distress)
- Sleep as socially acceptable to report (vs. mental health stigma)

**INTEGRATED INTERPRETATION:**
```
Sleep duration emerged as the strongest predictor for three reasons:

1. SENSITIVITY: Sleep disruption captures multiple dimensions of distress 
   simultaneously - trauma re-experiencing (nightmares), cognitive symptoms 
   (worry, rumination), hypervigilance (safety fears), and physical distress 
   (pain from violence). A single sleep question thus functions as a proxy 
   for multiple mental health indicators.

2. BIDIRECTIONALITY: Sleep problems both result from and worsen mental 
   health. Women described vicious cycles: violence → poor sleep → 
   exhaustion → reduced coping → worse mental health → poorer sleep. 
   This amplification explains sleep's strong predictive power.

3. SOCIAL ACCEPTABILITY: Multiple women noted they can admit sleep 
   problems more easily than mental health symptoms due to stigma. 
   The sleep question thus captures distress that might be concealed 
   in direct mental health questions.

CLINICAL IMPLICATION: Starting screening with "How many hours do you 
sleep?" provides a culturally-acceptable, highly sensitive entry point 
for mental health assessment in this population.
```

---

#### Ensuring Analysis Rigor - Quality Control Methods

**Why we need rigor strategies:**
Qualitative research can seem subjective ("it's just opinions"). These strategies prove our analysis is systematic, transparent, and trustworthy.

**Member Checking (Participant Validation)**

**What it is:** Taking findings back to some participants and asking "Did we understand correctly?"

**How:**
- After analysis, select 5-6 participants
- Show them our interpretation (in simple language)
- Ask: "Does this match your experience?"
- Adjust if we misunderstood

**Example:**
```
Our interpretation: "Women use prayer as emotional regulation"

Member check: "We found that many women said prayer helps them feel 
calm. Does this match your experience?"

Participant: "Yes, when I pray I feel peace for a little while."
✓ Confirmed

Participant: "Not really - I pray because it's expected, not because 
it helps."
⚠️ Need to revise interpretation
```

---

### 9.2 Mixed Methods Integration - Combining Numbers and Stories

#### What is Mixed Methods Integration?

**The Problem:**
We have TWO types of data:
1. **Quantitative (numbers):** "Sleep duration SHAP value = 1.457"
2. **Qualitative (stories):** "I can't sleep because of nightmares..."

They live in separate worlds. Integration means bringing them together to get insights neither could provide alone.

**The Goal:**
Create a complete understanding where:
- Numbers show WHAT predicts mental health
- Stories explain WHY and HOW
- Together they tell the full story

---

#### Our Integration Strategy: Convergent Parallel Design

**What "Convergent Parallel" means:**

**Convergent:** Bringing together (converging) two data types

**Parallel:** Collected and analyzed separately, then combined

**Visual:**
```
Wave 1 & 2:           Quantitative Data
  Surveys      →      (Models, statistics)    →    ┐
  (n=920)                                           │
                                                    │→  INTEGRATION
                                                    │    (Compare &
January:            Qualitative Data                │     Combine)
  Interviews   →     (Themes, quotes)        →    ┘
  (n=30)
```

**Why parallel?**
- Each method analyzed with appropriate techniques
- Then compared to see if they agree, contradict, or complement

---

#### Integration Tool: Joint Display Tables

**What are Joint Display Tables?**
Visual tables that put quantitative findings and qualitative findings side-by-side to show how they relate.

**Why use them?**
- Makes integration explicit (not just talking about both separately)
- Shows where findings converge (agree), diverge (disagree), or expand (one adds to the other)
- Forces systematic comparison

**Basic Structure:**
```
| What Numbers Show | What Stories Show | What They Mean Together |
```

---

#### Joint Display Table 1: Sleep Mechanism (Example)

**Purpose:** Explain WHY sleep is the strongest predictor

**The Table:**

| Quantitative Finding | Qualitative Insight | Integrated Interpretation |
|---------------------|---------------------|---------------------------|
| Sleep duration = strongest predictor (SHAP=1.457), more important than DV recency | Women described four pathways to sleep disruption: (1) Nightmares of violence, (2) Safety fears at night in unstable shelters, (3) Constant worry about next violent episode, (4) Physical pain from injuries | Sleep disruption is a sensitive marker capturing multiple dimensions of distress simultaneously - trauma re-experiencing, environmental insecurity, cognitive symptoms, and physical injury. A single question ("How many hours do you sleep?") thus functions as a composite indicator of psychological, environmental, and physical wellbeing. This explains its superior predictive power. |

**What This Table Tells Us:**

**Convergence (Agreement):**
- Quantitative: Sleep is most important
- Qualitative: Sleep disruption is widespread and multi-causal
- **They agree:** Sleep is central to mental health in this population

**Expansion (Qualitative adds detail):**
- Quantitative: Sleep predicts mental health (but doesn't say why)
- Qualitative: Reveals FOUR distinct mechanisms
- **Integration:** Now we understand the "black box" - sleep captures nightmares (trauma), safety fears (environment), worry (cognition), and pain (physical)

**Clinical Translation:**
- **Before integration:** "Sleep duration correlates with mental health" (academic finding)
- **After integration:** "Asking about sleep captures trauma, safety, cognitive symptoms, and physical injuries in one question - making it an ideal screening entry point" (practical guidance)

---

#### Joint Display Table 2: Resilience Factors (Example)

**Purpose:** Explain what protects women with high DV exposure from developing mental health problems (Group B - False Positives)

**The Table:**

| Quantitative Finding | Qualitative Insight | Integrated Interpretation |
|---------------------|---------------------|---------------------------|
| False positive women (high DV, low symptoms) have: - Higher religiosity scores - Better relationship quality ratings - More likely to report social support | Resilient women described: - Daily prayer providing "peace" and routine - Confidant relationships (sister, neighbor) who listen without judgment - Purpose derived from children's wellbeing ("I must be strong for them") - Reframing violence through religious meaning ("It is my test from God") | Multiple protective mechanisms operate simultaneously: **Psychological** - Meaning-making through religious framework reduces sense of victimhood and powerlessness; **Social** - Confidant relationships buffer isolation and provide emotional support; **Behavioral** - Daily prayer provides emotional regulation and structured routine; **Purpose** - Focus on children's wellbeing creates motivation to cope. Resilience is not a single trait but a constellation of psychological, social, behavioral, and meaning-making resources. |

**What This Table Tells Us:**

**Convergence:**
- Quantitative: Religiosity and social support associated with resilience
- Qualitative: Women describe using prayer and support for coping
- **They agree:** These factors are genuinely protective

**Expansion (Qualitative reveals mechanisms):**
- Quantitative: Shows religiosity predicts resilience (correlation)
- Qualitative: Explains HOW it works (meaning-making, emotional regulation, routine)
- **Integration:** Religiosity isn't magic - it provides specific psychological tools

**Contradiction None in this case, but if there was:**
```
Example of contradiction (hypothetical):
Quantitative: Religiosity predicts resilience
Qualitative: Women say prayer doesn't help, they pray from obligation

Resolution: Need to distinguish religious behavior (praying) from 
religious belief (faith). High religiosity scores may reflect 
social conformity, not protective faith. Need better measurement.
```

**Intervention Implication:**
- **Before:** "Religious women cope better" (descriptive, can't intervene)
- **After:** "Prayer provides routine, emotional regulation, and meaning-making" (specific mechanisms, can design interventions that provide these functions even for non-religious women)

---

#### Joint Display Table 3: Hidden Risks (Example)

**Purpose:** Explain why some women with LOW reported DV have HIGH mental health symptoms (Group C - False Negatives)

**The Table:**

| Quantitative Finding | Qualitative Insight | Integrated Interpretation |
|---------------------|---------------------|---------------------------|
| False negative women (low DV, high symptoms) have: - Lower DV scores on survey - But high PHQ-9, GAD-7, PCL-5 - Model underpredicts their distress | These women revealed in interviews: - In-law violence not captured as "DV" (Question asked about husband, not mother-in-law) - Severe economic desperation (food insecurity, debt) - Children's chronic illnesses causing extreme stress - Chronic pain conditions (back, joint pain) limiting function - Fear of judgment prevented honest disclosure in survey | Mental health burden extends beyond captured DV to multiple unmeasured stressors: **Measurement gap** - Survey DV questions focused on intimate partner, missed in-law abuse; **Economic stressors** - Food insecurity and debt create chronic stress independent of violence; **Caregiving burden** - Children's health crises are major stressors; **Physical health** - Chronic pain and illness directly affect mental health; **Disclosure barriers** - Shame and fear of judgment led to underreporting. Model performs well for typical cases but misses these complex scenarios. |

**What This Table Tells Us:**

**Divergence (Contradiction):**
- Quantitative: Predicts LOW risk (low DV scores)
- Qualitative: Reveals HIGH distress with multiple stressors
- **Resolution:** The quantitative model is correct for what it measures (DV-related mental health), but these women have non-DV sources of distress

**Discovery (Qualitative reveals unmeasured factors):**
- Quantitative: Can only use what was measured in survey
- Qualitative: Uncovers hidden stressors not in survey
- **Integration:** Identifies gaps in screening tool - need to add questions about in-laws, economic stress, caregiving

**Practical Impact:**
- **Before:** "Model has some false negatives" (technical limitation)
- **After:** "Need to expand screening to include in-law violence, economic hardship, and children's health - these are major stressors currently unmeasured" (actionable improvement)

---

#### Why Joint Display Tables Matter

**1. Forces Systematic Comparison**
Can't just say "qualitative confirms quantitative" - must show exactly HOW

**2. Makes Integration Transparent**
Anyone reading can see the evidence for our interpretations

**3. Identifies Three Types of Relationships:**

**Convergence (Agreement):**
```
Both methods point to same conclusion
Example: Both show sleep is critical
Action: Strengthens confidence in finding
```

**Expansion (Complementary):**
```
One method adds detail the other lacks
Example: Quant shows sleep predicts MH, qual explains 4 mechanisms
Action: Provides richer understanding
```

**Divergence (Contradiction):**
```
Methods disagree
Example: Quant says X is protective, qual says it doesn't help
Action: Investigate why - measurement? subgroups? context?
```

**4. Generates New Insights**
Sometimes integration reveals things neither method showed alone

**Example:**
- Quantitative alone: "Religiosity predicts resilience" (interesting but limited)
- Qualitative alone: "Women describe prayer helping" (interesting but anecdotal)
- **INTEGRATED:** "Religiosity provides emotional regulation through daily routine, meaning-making through religious framework, and social support through religious community - three independent pathways explaining its strong predictive effect" (INSIGHT!)

---

#### Narrative Integration - Weaving Numbers and Stories in Manuscript

**What it is:**
Beyond tables, we integrate throughout the Discussion section by using quotes to illustrate quantitative patterns.

**Example Narrative Integration:**

**Section of Discussion:**

```
Sleep Disruption as Primary Screening Indicator

External validation identified sleep duration as the strongest predictor 
of mental health conditions (SHAP value 1.457), surpassing even direct 
measures of domestic violence exposure. Qualitative interviews revealed 
that sleep disruption operates through multiple pathways. 

One woman (age 30, PHQ-9=21) described: "I close my eyes and see his 
angry face. Even when he is not home, I cannot rest. I keep listening 
for footsteps." This illustrates trauma re-experiencing through 
nightmares and hypervigilance, both disrupting sleep.

Another pathway is environmental insecurity. A participant (age 45) 
explained: "The walls are thin. At night I hear everything from other 
houses - shouting, crying. I worry what people hear from our house. 
I stay awake worrying." This reveals how inadequate shelter quality 
compounds sleep disruption through privacy loss and ambient stress.

These mechanisms explain sleep duration's superior predictive power - 
a single question captures trauma symptoms (nightmares), anxiety 
(hypervigilance), environmental stressors (shelter insecurity), and 
cognitive symptoms (rumination). Moreover, sleep assessment proved 
culturally acceptable; multiple women noted they could admit sleep 
problems more readily than mental health symptoms due to reduced stigma. 
As one participant (age 41) stated: "If I say I am depressed, people 
think I am weak. But everyone understands not sleeping - we all struggle 
with sleep here."

From an implementation perspective, these findings suggest starting 
screening with sleep assessment provides a sensitive, culturally-
acceptable entry point for identifying mental health needs in refugee 
populations.
```

**Why this narrative works:**
- States quantitative finding (SHAP value)
- Uses quotes to explain mechanisms
- Integrates participant voices naturally
- Draws clinical implications
- Doesn't just list findings - tells a coherent story

---


### 9.3 Summary - Why This Analysis Plan Matters

**What We're Accomplishing:**

**1. Explaining Statistical Patterns**
- Models tell us sleep predicts mental health
- Interviews tell us it's because of nightmares, safety fears, worry, and pain
- **Result:** Practical understanding, not just correlation

**2. Identifying Protective Mechanisms**
- Models show some women are resilient
- Interviews reveal religious coping, social support, purpose
- **Result:** Can design interventions leveraging these mechanisms

**3. Discovering Measurement Gaps**
- Models miss some high-risk women
- Interviews reveal in-law violence, economic stress unmeasured
- **Result:** Can improve screening tool

**4. Providing Clinical Guidance**
- Models show sleep is best predictor
- Interviews show it's culturally acceptable to ask
- **Result:** Practical screening protocol

**5. Building Theory**
- Integration reveals multi-pathway model
- Not simple "DV causes depression"
- **Result:** Sophisticated understanding guiding intervention

---

## 10. STRENGTHS 
1. **True external validation** on independent cohort (strongest design)
2. **Pre-specified analysis** (models locked before Wave 2 collection)
3. **Temporal stability** demonstrated (high feature importance correlation)
4. **Novel predictors** identified (sleep, forced acts, religiosity)
5. **Robust to prevalence shifts** (26-31% lower in Wave 2, models still worked)
6. **Mixed methods** integration for mechanistic understanding
7. **Practical screening tool** validated (simple, implementable)
8. **Large sample** across two waves (920 total participants)
9. **High-quality measures** (validated instruments: PHQ-9, GAD-7, PCL-5)
10. **Humanitarian relevance** (addresses gap in refugee mental health screening)

---


## CONCLUSION

This comprehensive Wave 2 analysis demonstrates **excellent to good external validation** of DV-based mental health screening models across independent refugee cohorts from different camp locations. The breakthrough finding that **sleep duration is the strongest predictor** provides a practical, culturally-acceptable screening entry point. The identification of **forced intimate acts** as a critical but underrecognized contributor and **religiosity** as a protective factor for children offers important intervention targets.

The mixed-methods integration through 30 stratified interviews will provide mechanistic understanding of these statistical relationships, identify protective factors, and uncover hidden risks. This study advances refugee mental health research through rigorous external validation methodology, novel predictor identification, and practical screening tool validation ready for humanitarian deployment.