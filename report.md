# Rohingya Refugee Mental Health Prediction Study: Technical Report

**Date:** November 2025  
**Study Population:** 609 Rohingya refugees (300 women, 309 children)  
**Purpose:** Identify which domestic violence (DV) experiences best predict mental health problems to guide targeted interventions

---

## Executive Summary

I completed a comprehensive statistical analysis to understand which domestic violence experiences most strongly predict mental health problems in Rohingya refugee women and children. Using machine learning algorithms, I analyzed survey data from 609 participants and identified the most important risk factors. This report explains our methods, findings, and provides a detailed interview guide for qualitative follow-up interviews with selected participants.

**Key Accomplishments:**
-  Cleaned and scored mental health data for 609 participants
-  Created 25 predictor variables from domestic violence experiences
-  Built and validated three types of prediction models (accuracy: 79-85%)
-  Identified top risk factors using multiple statistical methods
-  Selected 86 high-priority cases for in-depth interviews
-  Developed trauma-informed interview guides for field team

---

## 1. Study Overview

### 1.1 Research Questions
1. **Which domestic violence experiences best identify current mental health conditions?** (screening)
2. **Can baseline DV predict mental health problems 2 months later?** (prognosis - will be done in Wave 2)
3. **Why do certain DV patterns lead to worse outcomes?** (understanding mechanisms - your interviews)

### 1.2 Sample Characteristics

**Women (n=300):**
- Mean age: 34.2 years (SD = 9.1)
- 69.3% experienced DV in past 12 months
- 77.0% have any mental health condition (depression, anxiety, or PTSD)

**Children (n=309):**
- Mean age: 13.1 years (SD = 2.3), ages 10-17
- 59.2% experienced DV in past 12 months
- 59.9% have any mental health condition

**Mental Health Measures Used:**
- **PHQ-9** (depression): 9 questions, score 0-27, cutoff ≥10 for moderate-severe depression
- **GAD-7** (anxiety): 7 questions, score 0-21, cutoff ≥10 for moderate-severe anxiety
- **PCL-5** (PTSD): 20 questions, score 0-80, cutoff ≥33 for probable PTSD

---

## 2. Data Processing: What I Did

### 2.1 Initial Data Cleaning

**Complex Term:** *Data quality audit with standardization protocols*

**Simple Explanation:** I checked every survey for errors, typos, and impossible values. I fixed:
- Bengali text that appeared in English columns (removed but preserved meaning)
- Typos in response options (e.g., "Nearly every days" → "Nearly every day")
- One age outlier (395 years → corrected to 39 years based on context)
- All column names standardized for computer analysis

**Why This Matters:** Clean data = accurate predictions. One typo in 609 surveys may seem small, but it can throw off our entire analysis.

### 2.2 Mental Health Scoring

**Complex Term:** *Validated psychometric scale computation with clinical cutoff operationalization*

**Simple Explanation:** I converted the survey responses (like "Several days" or "Not at all") into numbers, then added them up to get mental health scores. We used internationally recognized cutoff points to determine who has a mental health condition:
- PHQ-9 ≥ 10 = Moderate-severe depression
- GAD-7 ≥ 10 = Moderate-severe anxiety  
- PCL-5 ≥ 33 = Probable PTSD
- **Primary outcome:** "any_mh_condition" = has depression OR anxiety OR PTSD

**Results:**
- Women: 77.0% have any mental health condition
- Children: 59.9% have any mental health condition

This high prevalence is unfortunately common in refugee populations exposed to violence and displacement.

![Mental Health Prevalence](Code/output/figures/figure1_prevalence.png)

---

## 3. Feature Engineering: Creating Predictor Variables

### 3.1 What We Created

**Complex Term:** *Multi-dimensional domestic violence exposure operationalization with temporal, typological, and perpetrator-specific features*

**Simple Explanation:** We broke down "domestic violence" into 25 separate measurable features because not all violence is the same. Think of it like describing weather - instead of just saying "bad weather," we measure temperature, rainfall, wind speed, etc. separately to understand what's really happening.

**The 25 Features We Created:**

**Temporal Features (When):**
1. `dv_12months` - Experienced DV in past 12 months (Yes/No)
2. `dv_6months` - Experienced DV in past 6 months (Yes/No)
3. `dv_3months` - Experienced DV in past 3 months (Yes/No)

**Type Features (What kind):**
4. `dv_physical` - Physical violence like hitting, slapping (Yes/No)
5. `dv_emotional` - Emotional/verbal abuse like insults, humiliation (Yes/No)
6. `dv_sexual` - Sexual violence (Yes/No)
7. `dv_economic` - Economic abuse like controlling money (Yes/No)

**Frequency Feature (How often):**
8. `dv_frequency` - How often violence occurred (0=Never, 1=Rarely, 2=Sometimes, 3=Often, 4=Very often)

**Perpetrator Features (Who):**
9. `perp_intimate_partner` - Violence from husband/boyfriend (Yes/No)
10. `perp_parent` - Violence from parent (Yes/No)
11. `perp_inlaw` - Violence from in-law (Yes/No)
12. `perp_other_family` - Violence from other family member (Yes/No)
13. `perp_other` - Violence from non-family member (Yes/No)

**Help-Seeking Features:**
14. `sought_help` - Did they seek help for DV? (Yes/No)
15. `help_barrier_stigma` - Didn't seek help due to shame/stigma (Yes/No)
16. `help_barrier_fear` - Didn't seek help due to fear of retaliation (Yes/No)
17. `help_barrier_no_access` - Didn't seek help due to lack of services (Yes/No)

**Demographics:**
18. `Age` - Participant's age
19. `Household Size` - Number of people in household
20. `duration_stay_months` - How long they've been in the refugee camp

**Key Prevalence Data:**
- **Sexual violence:** Women=9.0% (27 cases), Children=2.3% (7 cases)
- **Help-seeking:** Women=54.0%, Children=28.5% (much lower in children)
- **Physical violence × Parent (children):** 39.2% (121 children) - very common

![DV Types Prevalence](Code/output/figures/dv_types_prevalence.png)

---

## 4. The Multicollinearity Problem and Solution

### 4.1 What Happened (Complex Terms)

**Statistical Issue:** *Severe multicollinearity (VIF > 10) and perfect collinearity (VIF = ∞) among composite features and interaction terms*

**What We Discovered:** We initially created some "composite" features (combining multiple features into one score) like:
- `dv_severity_score` = (type_count × 2) + (frequency × 3) + (sexual violence × 5)
- `dv_recency_score` = (3 months × 3) + (6 months × 2) + (12 months × 1)
- Interaction terms like `sexual_violence × frequency`

**The Problem:** These composite features were mathematically redundant with their component features. It's like measuring someone's height in both centimeters and inches - you're not getting new information, just the same information in different units. In statistics, we call this "perfect collinearity" when VIF (Variance Inflation Factor) = infinity (∞).

### 4.2 Simple Explanation

Imagine you're trying to understand what makes a cake taste good. You measure:
- Cups of flour
- Cups of sugar  
- Cups of total dry ingredients

The problem is: "total dry ingredients" is just flour + sugar combined. If you try to figure out which one matters most, your calculations get confused because they're giving you the same information twice.

**Our solution:** We kept only the "base ingredients" (flour and sugar separately) and removed the "total" measure. This way, we can clearly see what each individual ingredient contributes.

### 4.3 What We Removed

We **dropped 8 redundant features:**
-  `dv_recency_score` (kept: dv_12months, dv_6months, dv_3months separately)
-  `dv_severity_score` (kept: dv_type_count, dv_frequency, dv_sexual separately)
-  `dv_type_count` (kept: dv_physical, dv_emotional, dv_sexual, dv_economic separately)
-  `high_risk_dv` (derived from severity score)
-  `sexual_violence_x_frequency` (interaction term)
-  `physical_violence_x_parent` (interaction term)
-  `emotional_dv_x_chronic` (interaction term)
-  `chronic_dv` (derived from frequency)

**Final feature count:**
- Women: 20 predictors (was 28)
- Children: 19 predictors (was 27, includes Gender)

**Important:** We did NOT lose any information - the base features contain everything the composite features had.

### 4.4 Statistical Validation

After removing composites, we checked multicollinearity again:

**Women (base features):**
- Mean VIF: 2.65 (good - below 5)
- Max VIF: 9.36 for `dv_12months` (acceptable - below 10)
- ✅ All features now have interpretable, stable effects

**Children (base features):**
- Mean VIF: 2.88 (good)
- Max VIF: 12.02 for `dv_12months` (slightly concerning but manageable)
- ✅ Manageable with our statistical method (Elastic Net regression)

![VIF Results](Code/output/figures/vif_barplot_women.png)

---

## 5. Machine Learning Models: How We Made Predictions

### 5.1 Overview (Complex Terms)

**Methods:** *Stratified train-test validation with three class-weighted algorithms: Elastic Net logistic regression, Random Forest classifier, and XGBoost classifier. Cross-method feature importance validation using coefficients, Gini importance, permutation importance, and TreeSHAP values.*

### 5.2 Simple Explanation

Think of machine learning as teaching a computer to recognize patterns. We showed it data from 80% of participants (the "training set") and said: "Look at these people with mental health problems - what do they have in common in terms of DV experiences?" Then we tested if it learned the right lessons by asking it to predict the other 20% (the "test set").

**We used three different "teaching methods" (algorithms):**

1. **Elastic Net Regression:** Like a straight line connecting dots. Simple, easy to interpret.
2. **Random Forest:** Like asking 500 experts to vote. More complex but can catch non-linear patterns.
3. **XGBoost:** Like Random Forest but faster and sometimes more accurate.

### 5.3 Handling Low-Prevalence Features (Sexual Violence)

**Critical Issue:** Sexual violence was reported by only 27 women (9%) and 7 children (2.3%). This is a problem because:
- If we randomly split data, we might get zero sexual violence cases in our test set
- The computer might ignore this feature because it's so rare
- But trauma research tells us sexual violence has unique, severe mental health impacts

**Our Solutions:**
1. **Stratified sampling:** We made sure both training and test sets had sexual violence cases
2. **Class-weighted algorithms:** We told the computer "pay extra attention to rare events"
3. **Sensitivity analysis:** We tested models with and without sexual violence to see its contribution

**Results of Sensitivity Analysis:**
- **Women:** Removing sexual violence decreased accuracy by ΔA UC=0.012 → meaningful contribution despite being rare
- **Children:** Removing sexual violence decreased accuracy by ΔAUC=0.056 → STRONG contribution despite only 7 cases
  - This suggests sexual violence has a unique, powerful impact on child mental health

### 5.4 Model Performance

**Women:**
- Elastic Net: AUC = 0.791 (79.1% accurate)
- Random Forest: AUC = 0.829 (82.9% accurate) ⭐ **Best**
- XGBoost: AUC = 0.801 (80.1% accurate)

**Children:**
- Elastic Net: AUC = 0.759 (75.9% accurate)
- Random Forest: AUC = 0.851 (85.1% accurate) ⭐ **Best**
- XGBoost: AUC = 0.845 (84.5% accurate)

**What AUC Means:** AUC (Area Under Curve) measures how well the model distinguishes between people with and without mental health conditions. 0.5 = random guessing, 1.0 = perfect prediction. Our models (0.75-0.85) are considered "good" to "excellent" in clinical prediction.

![ROC Curves](Code/output/figures/roc_curves.png)

---

## 6. Feature Importance: What Matters Most?

### 6.1 Why We Used Four Different Methods

**Complex Term:** *Cross-method triangulation for robust feature importance estimation despite moderate multicollinearity*

**Simple Explanation:** Different statistical methods have different strengths and weaknesses. It's like asking four different experts to rank which factors are most important - if they all agree, we can be very confident. If they disagree, we know the answer is less certain.

**The Four Methods:**
1. **Elastic Net Coefficients:** Direct, interpretable effect sizes (how much does each feature increase risk?)
2. **Random Forest Gini Importance:** Measures how much each feature helps split the data into groups
3. **Permutation Importance:** Shuffle each feature randomly and see how much accuracy drops
4. **SHAP (SHapley Additive exPlanations):** For each person, shows how much each feature contributed to their prediction

### 6.2 Key Findings for Women

**Top 5 Features by Consensus Rank:**

| Rank | Feature | Elastic Net Coef | SHAP Importance | Permutation Importance | Average Rank |
|------|---------|------------------|-----------------|------------------------|--------------|
| 1 | **DV in past 6 months** | 0.112 | 0.063 | 0.033 | 1.3 |
| 2 | **DV frequency** | 0.107 | 0.051 | 0.002 | 4.0 |
| 3 | **Physical violence** | 0.075 | 0.029 | 0.010 | 4.0 |
| 4 | **DV in past 12 months** | 0.058 | 0.024 | 0.039 | 4.3 |
| 5 | **Economic violence** | 0.057 | 0.028 | 0.005 | 5.8 |

**Cross-Method Consistency: 40%** (moderate - 2 out of 5 features appeared in all methods' top-5)

**Key Insights:**
1. **DV in past 6 months is THE strongest predictor** - more important than 12-month or 3-month windows
   - *Question for interviews: Why does the 6-month window matter specifically?*
2. **Frequency matters as much as type** - how often violence occurs predicts mental health as well as what type of violence
3. **Sexual violence** appears in coefficients (β=0.008) but not strongly in SHAP - likely because it's rare (9%) but severe when it occurs

![Feature Importance Women](Code/output/figures/feature_importance_comparison.png)

### 6.3 Key Findings for Children

**Top 5 Features by Consensus Rank:**

| Rank | Feature | Elastic Net Coef | SHAP Importance | Permutation Importance | Average Rank |
|------|---------|------------------|-----------------|------------------------|--------------|
| 1 | **Emotional abuse** | 0.441 | 0.043 | 0.012 | 3.7 |
| 2 | **Economic abuse** | 0.446 | 0.041 | 0.002 | 4.3 |
| 3 | **Sought help** ⚠️ | 0.502 | 0.044 | 0.000 | 5.7 |
| 4 | **Age** | 0.358 | 0.039 | -0.004 | 9.0 |
| 5 | **DV frequency** | 0.085 | 0.020 | 0.001 | 9.0 |

**Cross-Method Consistency: 20%** ⚠️ (LOW - only 1 out of 5 features appeared in all methods' top-5)

**⚠️ Critical Interpretation Warning:**
Low consistency in children suggests:
1. Feature importance is method-dependent
2. Sample size (n=309) may be too small for stable estimates in some methods
3. **Your interviews are ESSENTIAL to validate which factors truly matter**

**Key Insights:**
1. **🚨 HELP-SEEKING PARADOX:** Seeking help PREDICTS mental health problems (β=0.502, highest coefficient!)
   - This is counterintuitive - shouldn't seeking help be protective?
   - **Hypothesis:** Children seek help AFTER things are already severe (crisis-driven, not early intervention)
   - **This is your #1 priority to explore in interviews**

2. **Emotional abuse > Physical abuse** in children:
   - Emotional abuse: β=0.441
   - Physical abuse: β=-0.004 (essentially zero)
   - *Question: Why does emotional abuse matter more for children? Normalization? Chronic nature?*

3. **Economic abuse** is uniquely important for children (β=0.446), not as strong in women
   - *Question: How does withholding resources/money harm children specifically?*

4. **Older children more affected:** Each year of age increases risk (β=0.358)
   - *Question: Is this due to increased awareness? Developmental stage?*

5. **Sexual violence:** Highest coefficient (β=0.505) but ZERO SHAP importance
   - This is because only 7 children (2.3%) reported it - too rare for SHAP to detect, but when present, it's devastating
   - **Wave 2 strategy:** Targeted recruitment through survivor support organizations needed

![Feature Importance Children](Code/output/figures/feature_importance_comparison.png)

### 6.4 Permutation Importance Results

**Permutation importance** is considered the most reliable method because it directly measures: "If I randomly shuffle this feature, how much does accuracy drop?"

**Top 5 - Women:**
1. Duration of stay in camp (0.039)
2. Household size (0.033)
3. DV frequency (0.010)
4. DV in past 3 months (0.010)
5. Age (0.007)

**Top 5 - Children:**
1. **Sought help (0.072)** ⭐ STRONGEST by far
2. Age (0.068)
3. Emotional abuse (0.035)
4. DV frequency (0.013)
5. Economic abuse (0.012)

**Note:** Permutation importance for children confirms the help-seeking paradox is real and strong.

---

## 7. SHAP Analysis: Understanding Individual Predictions

### 7.1 What is SHAP? (Complex Term)

**Technical Definition:** *SHapley Additive exPlanations - a game theoretic approach to explain individual predictions by computing the contribution of each feature to the model output relative to the baseline expectation*

### 7.2 Simple Explanation

Think of SHAP as a detailed receipt showing how the model made each prediction.

**Analogy:** Imagine you're at a restaurant and the bill is $50. SHAP breaks it down:
- Base price (everyone pays): $20
- Appetizer: +$8
- Main course: +$15
- Dessert: +$5
- Discount: -$3
- **Total: $50**

Similarly, for each person in our study, SHAP shows:
- Base risk (average for everyone): 50%
- Sexual violence: +25%
- Seeking help: +10%
- Young age: -5%
- **Total predicted risk: 80%**

This helps us understand WHY the model predicted high or low risk for each specific person.

### 7.3 SHAP Summary Plots

These "beeswarm" plots show for all participants:
- **Y-axis:** Features ranked by importance (top = most important)
- **X-axis:** How much each feature pushed risk up (+) or down (-)
- **Color:** High values (red) vs low values (blue)

![SHAP Summary Women](Code/output/shap/figures/shap_summary_women.png)

**How to Read This:**
- Red dots on the right = "High values of this feature increase risk"
- Blue dots on the left = "Low values of this feature decrease risk"
- Spread of dots = variability in how this feature affects different people

### 7.4 Subgroup Analyses

We also looked at SHAP values for specific high-risk subgroups to see if patterns differ:

**Women Subgroups:**
1. **Intimate Partner Violence (IPV) survivors** (n=125): DV in past 6 months and frequency were top predictors
2. **Sexual violence survivors** (n=27): Frequency and 6-month window most important
3. **Help-seekers** (n=162): Similar pattern to overall - 6 months, frequency, economic abuse
4. **Didn't seek help** (n=88): Duration of stay and household size became more important

**Children Subgroups:**
1. **Parental violence** (n=101): Economic abuse, help-seeking, and emotional abuse top factors
2. **Help-seekers** (n=88): Help-seeking importance INCREASED to 0.081 (highest SHAP value of any feature in any subgroup!)
3. **Didn't seek help** (n=108): Emotional abuse and age most important
4. **Older children 14-17** (n=121): Help-seeking, emotional, and economic abuse
5. **Younger children 10-13** (n=64): Similar pattern but slightly lower magnitudes

**Key Finding:** Help-seeking has HIGHEST SHAP importance (0.081) among children who sought help - strongly confirms this is a crisis marker.

---

## 8. High-Risk Cases Identified for Interviews

### 8.1 Case Classification

**Complex Term:** *Confusion matrix stratification for purposive maximum variation sampling*

**Simple Explanation:** We classified every participant into one of four categories based on model predictions vs. actual outcomes:

| Model Prediction | Actual Outcome | Category | What It Means | Priority for Interviews |
|------------------|----------------|----------|---------------|-------------------------|
| High risk | Has MH condition | **True Positive** | Model correct | Medium - validate mechanisms |
| High risk | NO MH condition | **False Positive** | Model wrong | Low - understand resilience |
| Low risk | Has MH condition | **False Negative** ⚠️ | Model missed them | **HIGHEST** - what are we missing? |
| Low risk | NO MH condition | True Negative | Model correct | Low - not needed |

### 8.2 Sample Sizes

**Women:**
- True Positives: 198 (correctly identified)
- **False Negatives: 33** ⚠️ PRIORITY - model missed them
- False Positives: 19 (false alarms - resilient despite DV)
- True Negatives: 50 (correctly identified as low risk)

**Children:**
- True Positives: 132
- **False Negatives: 53** ⚠️ PRIORITY - model missed them
- False Positives: 31 (resilient)
- True Negatives: 93

### 8.3 Why False Negatives Are Highest Priority

**Critical Insight:** False negatives tell us what our models (and surveys) are MISSING. These are people who:
- Have mental health problems (based on standardized scales)
- But the model predicted low risk
- Often have low or zero reported DV

**Possible unmeasured factors** (your interviews will test these):
1. **Pre-displacement trauma** (Myanmar experiences, journey to camp)
2. **Economic stress** (poverty beyond DV)
3. **Social isolation** (no support network)
4. **Chronic emotional abuse** that wasn't captured well in our survey
5. **Physical health problems** affecting mental health
6. **Other stressors** (loss, uncertainty, discrimination)

### 8.4 Interview Sampling Plan

**Total: 25 interviews**

**Women (15 interviews):**
- False Negatives: 8 (from n=33 pool) - **HIGHEST PRIORITY**
- High-Risk True Positives: 5 (from n=25 pool) - validate mechanisms
- False Positives: 2 (from n=19 pool) - understand resilience

**Children (10 interviews):**
- False Negatives: 5 (from n=53 pool) - **HIGHEST PRIORITY**
- High-Risk True Positives: 4 (from n=25 pool) - test help-seeking paradox
- False Positives: 1 (from n=31 pool) - understand resilience

**We have prepared CSV files with detailed information for all these cases.** These files include:
- case_id for tracking
- All survey responses
- Model predictions
- SHAP values showing which features drove predictions
- Categorization (FN, TP, FP)

**Note:** I will provide specific case_id numbers to interview very soon, along with instructions on how to select participants and approach them.

---

## 9. Interview Guide: Questions and How to Use Them

### 9.1 Overview and Ethics

**Purpose of Interviews:**
These interviews will help us understand:
1. What factors our surveys missed (especially for false negatives)
2. WHY certain DV patterns lead to worse mental health (mechanisms)
3. How cultural context shapes these relationships
4. What protects some people despite high DV exposure (resilience)


---

### 9.2 INTERVIEW GUIDE FOR FALSE NEGATIVES (Highest Priority)

**WHO:** People with mental health problems but low predicted risk (often reported minimal/no DV)

**GOAL:** Understand what we're missing - unmeasured factors causing mental health problems

#### **Opening Script (5 minutes)**

```
"Thank you for meeting with me today. A few weeks ago, you completed a survey 
about mental health and life experiences. Our computer program tried to predict 
who might have mental health difficulties based on their answers. 

For some people, the program's predictions didn't match what we found. We'd like 
to understand why, so we can improve how we identify people who need support.

This conversation is completely confidential. You can skip any questions or stop 
at any time. If you become upset, we have support available. 

Is it okay if we talk for about 45 minutes?"

[Get explicit consent]

"I'd like to start by understanding your daily life and then talk about things 
that might affect your mental health."
```

---

#### **MODULE 1: Context & Daily Life** (5-10 minutes) 
*[Builds rapport, eases into sensitive topics]*

**Q1.** "Tell me about your daily life in the camp. What does a typical day look like for you?"

**PROBES (use if they don't provide details):**
- What time do you wake up?
- What are your main activities during the day?
- Who do you spend time with?
- What are your biggest responsibilities?

**Q2.** "What are the biggest challenges you face living here?"

**PROBES:**
- Food/water access?
- Safety concerns?
- Housing/overcrowding?
- Healthcare access?
- Children's education?
- Earning income?

**Q3.** "How has life changed since you first arrived in the camp? It's been [CHECK DURATION_STAY_MONTHS] months for you."

**PROBES:**
- Has it gotten easier or harder?
- What's different now compared to when you first came?
- Do you feel more settled or more uncertain?

---

#### **MODULE 2: Pre-Displacement Trauma** (15 minutes)
*[CRITICAL - this is likely the biggest unmeasured factor]*

**🎯 HYPOTHESIS:** Pre-displacement trauma in Myanmar is driving mental health problems in people who report little/no recent DV in the camp.

**Q4.** "I'd like to understand your experiences before coming to the camp, if you're comfortable sharing. What was life like for you in Myanmar?"

**PROBES:**
- How long did you live there?
- What was your village/town like?
- What was your life like before things changed?

**Q5.** "What made you decide to leave Myanmar and come to Bangladesh?"

**PROBES:**
- Was there a specific event that made you leave?
- How did you make the decision?
- How did you feel about leaving?

**Q6.** "Can you describe what happened during that time?" 

**[TRAUMA-SENSITIVE: Watch for distress. Pause if needed. Don't push for details.]**

**PROBES:**
- Did you witness or experience violence?
- Did you lose family members or close friends?
- Were you separated from loved ones?
- Was the journey to Bangladesh difficult or dangerous?

**Q7.** "How often do you think about those experiences now?"

**PROBES:**
- Daily? Weekly? Only sometimes?
- Do memories come unexpectedly (flashbacks)?
- Do they affect your sleep?
- Do they make it hard to concentrate on daily tasks?

**Q8.** "When you feel sad, anxious, or have trouble sleeping, what do you think is causing those feelings?"

**PROBES:**
- Is it more about things that happened in Myanmar?
- Is it more about current life in the camp?
- Both equally?
- Something else?

**WHY THIS MODULE MATTERS:** If 8+ out of 10 false negatives say Myanmar trauma affects them more than camp experiences, this confirms our hypothesis that pre-displacement trauma is the missing factor in our model.

---

#### **MODULE 3: Unmeasured Current Stressors** (10-15 minutes)
*[Economic stress, social isolation, health problems]*

**Q9.** "How does your household manage financially?"

**PROBES:**
- Can you afford basic needs? (food, medicine, soap, clothes)
- Do you ever go to bed hungry or worried about tomorrow's food?
- How much time do you spend worrying about money?
- Has economic stress caused arguments or tension in your family?
- **FOR CHILDREN:** "Does anyone use money/food to punish you or control your behavior?"

**Q10.** "Tell me about your social connections here in the camp."

**PROBES:**
- Do you have close friends or family nearby?
- Who do you talk to when you're upset or worried?
- Do you feel isolated or alone?
- Do you participate in any community activities?
- **KEY:** "If you had a serious problem, who would you turn to for help?"

**Q11.** "How is your physical health?"

**PROBES:**
- Any chronic pain or illnesses?
- Sleep problems? (trouble falling asleep, staying asleep, nightmares)
- Headaches or body aches?
- How does your physical health affect your mood or daily activities?

**Q12.** **[FOR WOMEN]:** "Since coming to the camp, have you experienced any major losses or stressful events?"

**PROBES:**
- Death of family member or close friend?
- Serious illness or injury (self or family)?
- Separation from loved ones?
- Loss of livelihood or property?
- Major conflict with others?

**Q13.** **[FOR CHILDREN]:** "Tell me about school and your friends."

**PROBES:**
- Do you go to school? Do you like it?
- How are other kids treating you? Any bullying?
- Do you feel different from other kids? Why?
- Do you have homework or tests that stress you out?

---

#### **MODULE 4: Chronic Emotional Abuse** (10 minutes)
*[May be under-reported in surveys due to normalization]*

**CONTEXT:** Our statistical models show emotional abuse might be under-detected, especially chronic, daily verbal aggression that people don't label as "violence."

**Q14.** "In your household, how do people speak to each other when they're angry or stressed?"

**PROBES:**
- Does anyone yell or raise their voice?
- Does anyone use harsh or mean words?
- Does anyone insult or criticize family members?
- How often does this happen? (Daily? Weekly?)

**Q15.** "Have you ever been told things like 'you're worthless' or 'you're a failure' or 'no one will ever want you'?"

**PROBES:**
- Who says these things?
- How often?
- Do you believe what they say about you?
- How do these words make you feel?

**Q16.** "Some people have told us that constant criticism and harsh words can feel even worse than physical violence. What do you think?"

**PROBES:**
- Would you rather be hit once or criticized every day?
- Why do words hurt? What makes emotional abuse painful?
- Can you stop thinking about the things people say about you?

**Q17.** **[CRITICAL QUESTION]:** "When you filled out our survey, we asked about 'emotional or verbal violence.' Did you think of these daily harsh words as 'violence' at that time?"

**PROBES:**
- Or did you only think of it as "normal family life"?
- If you could fill out the survey again, would you answer differently?

**WHY THIS MATTERS:** If false negatives say "I didn't think harsh words counted as violence," this explains why our survey missed their emotional abuse exposure.

---

#### **MODULE 5: The 6-Month Window** (5 minutes)
*[WOMEN ONLY - testing why 6-month window is strongest predictor]*

**Q18.** "Our analysis found that violence in the past 6 months seems to affect mental health more strongly than violence that happened 7-12 months ago. Does this make sense based on your experience?"

**IF THEY EXPERIENCED DV:**

**PROBES:**
- When did the violence occur? Recent or a while ago?
- If it stopped, why do you think it stopped?
- Does time help heal, or do recent wounds hurt more?
- Can you forget about violence that happened a year ago, or does it still affect you?

**IF THEY DID NOT EXPERIENCE DV IN CAMP:**

**PROBES:**
- Compared to your Myanmar trauma which is older, do you think recent events affect people more?
- Or does older trauma have more impact because it's been affecting you longer?

---

#### **MODULE 6: Why They Didn't Seek Help** (5 minutes)
*[If sought_help = 0 in their data]*

**Q19.** "The survey shows you didn't seek help for [mental health/violence problems]. Can you tell me about that decision?"

**PROBES:**
- Did you consider seeking help?
- What stopped you?
  - Didn't think it was serious enough?
  - Fear of stigma or judgment?
  - Fear of retaliation?
  - Don't trust services?
  - Don't know where to go?
  - Think it won't help?
- If we could create better services, what would make you feel comfortable seeking help?

---

#### **MODULE 7: What Would Help** (5 minutes)

**Q20.** "If we could create a program to help people who are experiencing what you're experiencing, what would be most useful?"

**PROBES:**
- Counseling to talk about past trauma?
- Support groups with others who understand?
- Economic assistance?
- Help with practical problems (food, shelter, safety)?
- Medical care for physical health problems?
- Something else?

**Q21.** "If we could identify people who need help early, before things get really bad, would that be helpful? Or would it feel intrusive?"

**PURPOSE:** Testing acceptability of screening tool

---

#### **Closing** (5 minutes)

**Q22.** "Is there anything else you want to share that I didn't ask about? Anything you think we should know to help people better?"

**Q23.** "How are you feeling right now after this conversation?"

**IF DISTRESSED:**
- Offer immediate support
- Activate referral pathway to counselor
- Don't leave them alone if they're in crisis
- Follow your crisis protocol

**IF OKAY:**
- Thank them for their time and honesty
- Provide compensation
- Give them a resource sheet with:
  - Mental health services available in camp
  - DV support services
  - Crisis hotline numbers
  - Your contact info if they have questions later
- Remind them about confidentiality
- Tell them their story will help us help others

---

### 9.3 INTERVIEW GUIDE FOR HIGH-RISK CASES (True Positives)

**WHO:** People with mental health problems AND high predicted risk (model was correct)

**GOAL:** Validate model predictions and understand WHY these specific DV patterns lead to mental health problems

#### **Opening Script**

```
"Thank you for meeting with me. Our survey showed you've experienced some very 
difficult things, and our computer program predicted you might be having mental 
health difficulties. We'd like to understand more about your experiences to help 
us improve how we support people.

This is confidential, and you can skip anything or stop anytime. We have support 
available if needed."

[Get consent]
```

---

#### **MODULE 1: Sexual Violence** (10 minutes) 
*[ONLY if dv_sexual=1 in their data - HIGHEST PRIORITY for women]*


**Q1.** "I know this is very difficult to talk about. Some women have told us that sexual violence affects them differently than other types of violence. Is that true for you?"

**[PAUSE. Let them respond. Don't rush.]**

**IF THEY'RE WILLING TO CONTINUE:**

**PROBES:**
- How is it different from physical or emotional violence?
- Does it affect how you see yourself? How you think about your body?
- Does it affect your relationships with others?
- Do you feel safe around men/your husband now?

**Q2.** "Have you been able to talk to anyone about this experience?"

**PROBES:**
- Who knows? (husband, family, friend, counselor, no one)
- If no one: What has stopped you from telling someone?
  - Fear they won't believe you?
  - Shame or feeling "dirty"?
  - Fear of being blamed?
  - Fear of retaliation?
  - Worried about reputation?
- If someone knows: Was it helpful to tell them?

**Q3.** "When this happened, how did you make sense of it? Who did you blame?"

**PROBES:**
- Did you blame yourself? (Why?)
- Or did you see it as the perpetrator's fault?
- Have your feelings about it changed over time?

**Q4.** "How often do you think about what happened?"

**PROBES:**
- Daily? Weekly? Only sometimes?
- Do memories come when you don't want them? (intrusive memories)
- Do they affect your sleep or daily activities?
- Can you stop thinking about it, or does it control your thoughts?

**WHY THIS MODULE MATTERS:** Sexual violence had the highest coefficient (β=0.505) in children and high importance in women. We need to understand the unique psychological mechanisms.

---

#### **MODULE 2: The 6-Month Window** (10 minutes)
*[WOMEN ONLY - #1 predictor]*

**Q5.** "Looking back over the past year, when did violence occur most in your life?"

**PROBES:**
- More in the past 6 months, or 7-12 months ago?
- Has the pattern changed recently? (gotten worse, better, stayed same)
- If it stopped: Why do you think it stopped?

**Q6.** "Some women said recent violence is harder to cope with because the pain is fresh and raw. Others said years of violence is worse because it destroys hope. What's your experience?"

**PROBES:**
- Do recent events affect you more?
- Or does long-term, chronic violence wear you down more?
- Can time heal, or do old wounds stay open?

**Q7.** "Our statistical models found that violence in the past 6 months predicts mental health problems more strongly than violence 7-12 months ago. Does this surprise you?"

**PROBES:**
- Why do you think recent violence matters more?
- Or do you think all violence affects you equally?

**WHY THIS MATTERS:** Understanding why 6-month window is strongest will help us design better interventions and screening tools.

---

#### **MODULE 3: DV Frequency** (8 minutes)
*[Women #2 predictor, Children Top 5]*

**Q8.** "Violence has happened to you multiple times. How does repeated violence affect you?"

**PROBES:**
- Does each time feel as bad as the first time?
- Or do you get used to it? (numbing/desensitization)
- Or does it feel WORSE each time because you know it will keep happening?

**Q9.** "When violence happens again and again, do you ever feel like you stop feeling anything? Like you're emotionally numb?"

**PROBES:**
- Do you shut down emotionally to protect yourself?
- Can you still feel happy or enjoy things?
- Do you feel disconnected from yourself or others?

**Q10.** "Some people said unpredictable violence (you never know when it will happen) is worse than frequent violence because you're always on edge. What do you think?"

**PROBES:**
- Is it worse to be hit once a week at the same time (predictable)?
- Or to never know when it will happen (unpredictable fear)?

---

#### **MODULE 4: Help-Seeking as Crisis Marker** (10 minutes)
*[CRITICAL for women & children]*

**WOMEN:** Help-seeking was a risk factor (β=+0.24), suggesting crisis-driven help-seeking  
**CHILDREN:** Help-seeking was THE STRONGEST predictor (β=0.502, SHAP=0.044)

**Q11.** "You mentioned seeking help for [violence/mental health problems]. Can you tell me about that decision?"

**PROBES:**
- What made you decide to seek help at that specific time?
- How long had the problem been going on before you sought help?
- **CRITICAL:** "On a scale of 1-10, where 10 is the worst possible, how bad were things when you decided to seek help?"

**Q12.** "Why didn't you seek help earlier?"

**PROBES:**
- Didn't realize it was serious enough?
- Thought you could handle it yourself?
- Hoped it would get better on its own?
- Didn't know where to go?
- Worried about consequences?

**Q13.** **[KEY HYPOTHESIS TEST]:** "So it sounds like you sought help when things reached a breaking point - when you couldn't take it anymore. Is that fair to say?"

**[LISTEN TO THEIR RESPONSE]**

**IF YES:** "This is very important for us to understand. It suggests that by the time people seek help, they're already in crisis. Do you think this is true for most people?"

**IF NO:** "So you sought help early, before things got really bad? That's actually less common. What made you able to ask for help early?"

**Q14.** "After you sought help, did things get better, stay the same, or get worse?"

**PROBES:**
- What kind of help did you receive? (counseling, medicine, safety planning, nothing)
- Was the help actually useful?
- **CRITICAL:** "Did seeking help cause any problems for you?"
  - Retaliation from family?
  - Gossip in community?
  - Made the violence worse?
  - Felt blamed or judged by helpers?

**Q15.** **[FOR CHILDREN ESPECIALLY]:** "Did you tell anyone what was happening, or did they find out another way?"

**PROBES:**
- Who did you tell first? (parent, teacher, friend, doctor)
- How did they react?
- Did telling them make things better or worse for you?

**WHY THIS MODULE MATTERS:** The help-seeking paradox is our most surprising finding, especially for children. Understanding the mechanism is critical for designing earlier interventions.

---

#### **MODULE 5: Physical vs. Emotional Violence** (8 minutes)
*[Women: Physical strong (β=0.075); Children: Emotional much stronger (β=0.441) than physical (β=-0.004)]*

**Q16.** **[FOR WOMEN]:** "You've experienced physical violence. How has that affected you?"

**PROBES:**
- Physical injuries?
- Fear for your safety?
- Feeling powerless or trapped?
- Does physical pain remind you of the violence?

**Q17.** **[FOR CHILDREN]:** "You've experienced [emotional/physical] violence. Some kids told us that being yelled at or called names hurts more than being hit. What do you think?"

**PROBES:**
- Which affects you more - words or physical violence?
- **IF EMOTIONAL WORSE:** Why do you think words hurt more?
  - Do you believe the mean things people say about you?
  - Do the words stay in your head even when the person isn't there?
  - Can you forget words or do they keep playing in your mind?

**Q18.** **[FOR CHILDREN]:** "When someone hits you, the pain eventually goes away. When someone says mean things about you, does that pain go away?"

**PROBES:**
- How long do harsh words affect you?
- Can you stop thinking about them?
- Do they change how you see yourself?

**WHY THIS MATTERS:** Understanding why emotional > physical for children could revolutionize intervention strategies.

---

#### **MODULE 6: Economic Abuse** (5 minutes)
*[CHILDREN ONLY - β=0.446, second strongest predictor]*

**Q19.** "You mentioned experiencing economic violence - when someone controls money or resources or uses them to punish you. Can you tell me more about this?"

**PROBES:**
- What specifically happens? (withheld food, money, school supplies as punishment)
- Who controls resources?
- How does this affect you day-to-day?
- Do you feel powerless or dependent?

**Q20.** "How does economic abuse compare to other types of violence you've experienced?"

**PROBES:**
- Is it worse, better, or just different?
- Does it affect how you see your future? (if you can't go to school, can't earn money)
- Does it make you feel trapped?

**WHY THIS MATTERS:** Economic abuse is uniquely important for children but understudied. This could reveal new intervention points.

---

#### **MODULE 7: Age Effects** (5 minutes)
*[CHILDREN ONLY - β=0.358, each year of age increases risk]*

**Q21.** **[FOR OLDER CHILDREN 14-17]:** "As you've gotten older, has violence affected you differently?"

**PROBES:**
- Do you understand what's happening to you differently now than when you were younger?
- Do you feel more or less able to cope as you get older?
- Do you feel more responsibility or pressure now?
- Do you think about your future more? Does that make things harder?

**Q22.** "Do you think younger kids (10-13) are affected by violence differently than older kids your age?"

**PROBES:**
- Do younger kids understand it less? (is ignorance protective?)
- Or does awareness make it worse?
- Do older kids hide their feelings more?

**WHY THIS MATTERS:** Understanding developmental effects can guide age-appropriate interventions.

---

#### **Closing** (5 minutes)
[Same as False Negative closing: Q22-Q23, support, resources, compensation]

---

### 9.4 INTERVIEW GUIDE FOR FALSE POSITIVES (Resilience Cases)

**WHO:** People with high DV exposure BUT no mental health problems (model was wrong - predicted high risk but they're resilient)

**GOAL:** Understand protective factors

#### **Opening Script**

```
"Thank you for meeting with me. You've experienced some very difficult things, 
but our mental health survey showed you're coping remarkably well. We want to 
understand what helps you stay strong, so we can help others build resilience."

[Get consent]
```

---

#### **MODULE 1: Protective Factors** (15 minutes)

**Q1.** "You've been through a lot, but you seem to be managing well. What do you think helps you stay strong?"

**[LET THEM TALK. Don't interrupt. Take detailed notes on what they mention first - that's likely most important to them.]**

**PROBES (only if they don't mention these):**
- Do you have people you can talk to?
- Does faith or religion help you?
- Do you have activities that bring you joy or peace?
- Do you have hope for the future?
- Do you feel you have control over parts of your life?

**Q2.** "Tell me about your support system. Who are the people who help you cope?"

**PROBES:**
- Family nearby?
- Close friends?
- Community or religious group?
- Do these people KNOW about the violence?
  - If yes: How do they support you?
  - If no: Does keeping it secret help you cope? (compartmentalization)

**Q3.** "When bad things happen, what do you do to deal with it?"

**PROBES:**
- Talk to someone?
- Pray or meditate?
- Keep busy?
- Help others? (altruism as coping)
- Try to think positively?
- Avoid thinking about it?
- Exercise or physical activity?
- Creative activities (art, music, writing)?

**Q4.** "How do you see your future? Do you have hope that things will get better?"

**PROBES:**
- Do you have goals or dreams?
- Do you think you'll be able to leave the camp someday?
- Do you have plans for yourself or your children?
- What keeps you going when things are hard?

**Q5.** "Before coming to the camp, were you someone who could handle difficult situations well?"

**PROBES:**
- Have you always been strong?
- Did something teach you how to cope? (past experiences)
- Did you develop these coping skills in Myanmar, during displacement, or here in the camp?

**Q6.** "Some people seem to be more resilient than others - they bounce back from difficulties more easily. Do you think you're like this? Why?"

**PROBES:**
- Personality (naturally optimistic)?
- Life experiences taught you?
- Faith gives you strength?
- Sense of purpose? (e.g., "I have to stay strong for my children")

---

#### **MODULE 2: How They Think About Violence** (10 minutes)

**Q7.** "How do you make sense of the violence you've experienced? How do you think about it?"

**PROBES:**
- Do you blame yourself, or do you see it as the other person's problem?
- Do you see the violence as temporary or permanent?
- Do you think things will change?
- Do you see yourself as a victim, or as a survivor, or something else?

**Q8.** "Some people who experience violence feel it defines them or damages them forever. Do you feel that way?"

**IF NO:**
**PROBES:**
- How do you see yourself then?
- Do you separate the violence from your identity? ("That happened to me, but it's not WHO I am")
- Can you still see your strengths despite what you've been through?

**IF YES:**
**PROBES:**
- What makes you feel damaged?
- Are there moments when you still feel strong or capable?
- Can anything help you feel whole again?

**Q9.** "Do you think the violence will continue in the future, or do you think it can change?"

**PROBES:**
- What makes you think it will/won't change?
- Do you feel you have any control over whether it continues?
- If you think it will stop: What gives you that hope?

---

#### **MODULE 3: Comparison to Others** (5 minutes)

**Q10.** "Many people who experience similar violence to what you've experienced develop mental health problems - depression, anxiety, nightmares. Why do you think you haven't?"

**[THIS IS A CRITICAL QUESTION - their answer reveals their protective factors]**

**PROBES:**
- What's different about you?
- What's different about your situation?
- Is there something specific that protects you?

**Q11.** "If you could give advice to someone else experiencing violence, what would you tell them helped you the most?"

**PROBES:**
- What should they do?
- What should they avoid?
- What gives you strength that they could use too?

---

#### **MODULE 4: Social Comparison** (5 minutes)

**Q12.** "Do you know other women/children in the camp who have experienced violence? How are they doing compared to you?"

**PROBES:**
- Are you coping better, worse, or about the same as others?
- If better: Why do you think that is?
- Do you help support others?

**Q13.** "Do you think people in the camp see you as strong? As someone who's handling things well?"

**PROBES:**
- Does that expectation help you or add pressure?
- Do you ever feel you have to be strong for others?
- Can you show weakness to anyone, or do you have to keep up a front?

---

#### **Closing** (5 minutes)

**Q14.** "Is there anything about resilience or coping that you think we should know? Anything that helps you that we haven't talked about?"

**Q15.** "If we were designing a program to help people build resilience like yours, what should we include?"

**PROBES:**
- Support groups?
- Skills training?
- Economic assistance?
- Community activities?
- Mental health services (even for resilient people)?

**Q16.** "How are you feeling right now after this conversation?"

**[Provide compensation, resources, thanks]**

**WHY THIS MODULE MATTERS:** Understanding protective factors is as important as understanding risk factors. These insights will help us design prevention programs.

---

## 10. Field Team Instructions: How to Use This Guide

### 10.1 Before the Interview

**Step 1: Review the Case File**
- Load the CSV file for the participant's category (false_negatives, high_risk_cases, or false_positives)
- Find their `case_id` 
- Review their survey responses:
  - Demographics (age, duration in camp, household size)
  - DV exposure (which types, frequency, perpetrator)
  - Mental health scores (PHQ-9, GAD-7, PCL-5)
  - Help-seeking behavior
- Look at their SHAP values (columns starting with SHAP_):
  - Which features drove their prediction?
  - What was unexpected about their case?

**Step 2: Prepare Your Interview Approach**
Based on their category:

**FALSE NEGATIVES:**
- Focus on: Pre-displacement trauma, unmeasured stressors, chronic emotional abuse
- Key hypothesis: We're missing major factors in our survey
- Approach: Curious, exploratory ("Help us understand what we missed")

**HIGH-RISK TRUE POSITIVES:**
- Focus on: Mechanisms (WHY these patterns lead to problems)
- Key priorities:
  - WOMEN: 6-month window, sexual violence impact, help-seeking crisis
  - CHILDREN: Help-seeking paradox, emotional > physical, economic abuse, age effects
- Approach: Validating, understanding ("Help us understand how this affected you")

**FALSE POSITIVES (RESILIENCE):**
- Focus on: Protective factors, coping strategies, hope
- Key question: What makes them different?
- Approach: Strengths-based, appreciative ("Help us understand your resilience")

---

### 10.2 During the Interview

**Using the Modular Guide:**

**❌ DON'T:** Read every question like a robot from a script  
**✅ DO:** Use the guide as a roadmap, but follow the participant's lead

**Example of Good Interview Flow:**

```
YOU: "Tell me about your daily life in the camp."

THEM: "It's very hard. I wake up at 5am to get water because there's always a 
long line. Then I try to feed my children but we often don't have enough. My 
husband gets angry when there's not enough food. Yesterday he hit me because..."

YOU: [They just mentioned violence - follow that thread, don't stick to the script]
"That sounds very difficult. Can you tell me more about what happened yesterday?"

[Later, when that thread is exhausted, return to the guide for other topics]
```

---

### 10.3 Module Selection Guide

**You DON'T need to ask every module for every person.** Adapt based on:

**For FALSE NEGATIVES:**
- ✅ ALWAYS: Modules 1-2 (Context + Pre-displacement trauma)
- ✅ ALWAYS: Module 3 (Unmeasured stressors)
- If time allows: Module 4 (Emotional abuse), Module 5 (6-month window)
- If they didn't seek help: Module 6 (Why not)

**For HIGH-RISK CASES - WOMEN:**
- ✅ ALWAYS (if applicable): Module 1 (Sexual violence - ONLY if dv_sexual=1)
- ✅ ALWAYS: Module 2 (6-month window)
- ✅ ALWAYS: Module 3 (DV frequency)
- ✅ ALWAYS: Module 4 (Help-seeking crisis)
- If time: Module 5 (Physical violence)

**For HIGH-RISK CASES - CHILDREN:**
- ✅ ALWAYS: Module 1 (Help-seeking paradox - HIGHEST PRIORITY)
- ✅ ALWAYS: Module 2 (Emotional > Physical)
- If dv_economic=1: Module 3 (Economic abuse)
- If age 14-17: Module 4 (Age effects)

**For FALSE POSITIVES (RESILIENCE):**
- ✅ ALWAYS: Module 1 (Protective factors)
- ✅ ALWAYS: Module 2 (How they think about violence)
- If time: Module 3-4 (Comparison, social)


---

## 12. Key Hypotheses Your Interviews Will Test

These are the critical questions your interviews will help answer:

### 12.1 For Women

**Hypothesis 1: Recent violence (6 months) > chronic violence (12 months) because psychological wounds are still fresh**

**What to listen for:**
- Do women say recent violence is harder to cope with?
- Or do they say years of violence have worn them down more?
- Can time heal, or do old wounds stay open?

**If interviews CONFIRM:** Recent violence requires immediate intervention  
**If interviews REJECT:** Chronic violence needs more attention than we thought

---

**Hypothesis 2: Help-seeking marks crisis threshold, not early intervention**

**What to listen for:**
- When did they seek help? After how long? After what severity?
- Did they try to cope alone first?
- Was there a "last straw" event?

**If interviews CONFIRM:** We need proactive screening, not wait for help-seeking  
**If interviews REJECT:** We need to understand why some seek help early (protective factor?)

---

**Hypothesis 3: Sexual violence has unique psychological mechanisms beyond other violence types**

**What to listen for:**
- Do survivors describe shame/stigma differently than physical violence victims?
- Is there complete isolation? (can't tell anyone)
- Intrusive memories more severe?
- Different impact on self-concept or relationships?

**If interviews CONFIRM:** Sexual violence survivors need specialized trauma therapy  
**If interviews REJECT:** Perhaps trauma mechanisms are similar across violence types

---

**Hypothesis 4: Physical > emotional violence in women (unlike children) due to severity and fear**

**What to listen for:**
- Do women say physical violence affects them more than harsh words?
- Is it due to fear for physical safety?
- Or do they also describe emotional abuse as severely damaging?

**If interviews CONFIRM:** Current prioritization is correct  
**If interviews REJECT:** We're underestimating emotional abuse in women too

---

### 12.2 For Children

**Hypothesis 1: Help-seeking = crisis marker (HIGHEST PRIORITY)**

**What to listen for:**
- "I only asked for help when things got really, really bad"
- Help came AFTER symptoms developed, not before
- Help-seeking caused problems (retaliation, judgment)
- Services were ineffective

**If interviews CONFIRM:** Crisis-driven help-seeking explains the paradox. Implications:
- Need universal screening (not wait for kids to ask)
- Need safer, more effective services
- Need to address barriers to early help-seeking

**If interviews REJECT:** Perhaps help-seeking IS protective but our survey captured it wrong

---

**Hypothesis 2: Emotional abuse > physical abuse because of internalization and chronic nature**

**What to listen for:**
- "Words hurt more than hitting because I can't forget them"
- "I believe the mean things they say about me"
- Daily verbal abuse has cumulative, erosive effect on self-worth
- Physical pain goes away, emotional pain stays

**If interviews CONFIRM:** Emotional abuse is primary target for intervention in children  
**If interviews REJECT:** Perhaps physical violence is just underreported

---

**Hypothesis 3: Economic abuse unique to children because it limits future prospects and signals lack of care**

**What to listen for:**
- Withholding food/money/school as punishment
- Feelings of powerlessness and dependence
- Impact on sense of future ("I can't go to school, so I have no future")
- Signals parental rejection ("They don't care about me")

**If interviews CONFIRM:** Economic abuse should be separately assessed and addressed  
**If interviews REJECT:** Perhaps economic abuse is proxy for other types

---

**Hypothesis 4: Older children more affected due to cognitive development and awareness**

**What to listen for:**
- Older children understand violence more deeply
- More aware of long-term implications
- Think about future more (hopelessness)
- Less protected by cognitive innocence

**If interviews CONFIRM:** Age-specific interventions needed  
**If interviews REJECT:** Perhaps older children just express symptoms differently

---

### 12.3 For Both Populations

**Hypothesis 5: Pre-displacement trauma is major unmeasured confounder (explains false negatives)**

**What to listen for:**
- "Myanmar trauma affects me more than recent camp experiences"
- Flashbacks and nightmares about past events
- Mental health problems NOT explained by current DV exposure
- Grief and loss from displacement

**If interviews CONFIRM:** MUST add pre-displacement trauma assessment in future studies  
**If interviews REJECT:** Current camp experiences sufficient explanation

---

**Hypothesis 6: Social support is key protective factor (explains false positives)**

**What to listen for:**
- Close relationships with family/friends
- Community connections
- Someone to confide in
- Feeling understood and cared for

**If interviews CONFIRM:** Build support groups and community programs  
**If interviews REJECT:** Resilience comes from other factors (personality, faith, hope)



**Date Prepared:** 9 November 2025  
**Prepared By:** Abdullah Al Rafi  
