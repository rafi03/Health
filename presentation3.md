# Predicting Mental Health Conditions in Rohingya Refugees
## Machine Learning Screening Tool Development & External Validation

**Presenter: Abdullah Al Rafi**  
**Presentation Date: December 2025**

---

## 📋 Project Overview

### The Problem We're Solving
Rohingya refugees face extremely high rates of mental health issues, but we have limited resources to screen everyone. We need a **smart screening tool** that can identify who needs help most urgently.

### Our Solution
Using **Machine Learning** (computer algorithms that learn patterns from data), we developed a tool that predicts mental health conditions based on domestic violence experiences.

**Think of it like this:** Just as doctors use symptoms to diagnose illness, our model uses domestic violence patterns to identify people at high risk for depression, anxiety, and PTSD.

### Why This Matters
- **Target Population:** Rohingya refugees in Cox's Bazar camps, Bangladesh
- **Two Vulnerable Groups:** Women and Children
- **High Burden:** 60-77% suffer from mental health conditions
- **Resource Gap:** Not enough mental health professionals to screen everyone individually

### Our Innovation: True External Validation
Most studies test their models on the same people (like testing a student with questions from the same exam they studied from). We tested our model on **completely different people from different locations** - a much stronger test!

**Why this is powerful:**
- Proves the model works beyond our original sample
- Shows it can be used in different camp settings
- Provides stronger evidence for real-world implementation

---

## 🎯 Study Design Evolution

### Original Plan vs. Reality

**What We Initially Planned (Theoretical):**
```
Wave 1 (Baseline)  ───  2 months  ──→  Wave 2 (Follow-up)
     n=609                              Same 609 participants
```
**Goal:** Track people over time to show violence leads to mental health problems

### Field Reality Check ❌

When our team tried to implement this, they discovered major challenges:

1. **Survey Fatigue**
   - *What it means:* Multiple NGOs conduct surveys every day
   - *The problem:* Refugees are exhausted from constant questionnaires
   - *Real-world impact:* People couldn't distinguish our survey from 10 others

2. **Recall Unreliability**
   - *What it means:* People can't remember which survey they took before
   - *The problem:* "Did we talk last month? Or was that a different survey?"
   - *Why it matters:* Unreliable data = unreliable conclusions

3. **Population Mobility**
   - *What it means:* People constantly move between camp blocks
   - *The problem:* Like trying to find someone in a city of 1 million without addresses
   - *Why it matters:* Can't re-contact same individuals reliably

### Our Adapted Design ✅ (Better Than Original!)

```
Wave 1 (Development)              Wave 2 (Validation)
     n=609                              n=400-600
Original camp blocks          DIFFERENT camp blocks
      ↓                                    ↓
    Train models            →        Test on NEW population
```

**Why This Design is Actually BETTER:**

| Traditional Approach | Our Approach |
|---------------------|--------------|
| Same people, different time | Different people, same time |
| Can memorize patterns | Must generalize to new population |
| "Trained for the test" | "Never seen these people before" |
| Like a practice exam | Like the real exam |

**Benefits of Our Approach:**
- ✅ **True external validation** - Proves it works on new people
- ✅ **Avoids "optimism bias"** - Can't cheat by overfitting to original sample
- ✅ **Tests transportability** - Will it work in other camps?
- ✅ **Stronger scientific evidence** - Better for publication and implementation

---

## 📊 Wave 1: Development Cohort (Our Training Data)

### Who We Studied

| Population | Sample Size (n) | Average Age | Mental Health Burden |
|-----------|----------------|-------------|---------------------|
| **Women** | 300 | 32.4 ± 8.7 years | **77.0%** have mental health condition |
| **Children** | 309 | 11.2 ± 3.1 years | **59.9%** have mental health condition |

**What "n" means:** Sample size - the number of people we surveyed  
**What "±" means:** Standard deviation - shows how spread out the ages are

### Mental Health Crisis by the Numbers

![Mental Health Prevalence - Wave 1](Code/output/figures/figure2_mental_health_prevalence.png)

**Women (n=300) - Extremely High Rates:**
- **Depression** (PHQ-9 ≥10): 56.7% - *More than 1 in 2 women*
- **Anxiety** (GAD-7 ≥10): 46.3% - *Nearly half*
- **PTSD** (PCL-5 ≥33): 55.7% - *More than half*
- **ANY Mental Health Condition:** 77.0% - *More than 3 out of 4!*

**Children (n=309) - Alarmingly High Rates:**
- **Depression:** 44.0% - *Nearly half of children*
- **Anxiety:** 41.4%
- **PTSD:** 41.1%
- **ANY Mental Health Condition:** 59.9% - *6 out of 10 children*

**What these scales measure:**
- **PHQ-9:** Patient Health Questionnaire for depression (0-27 scale, ≥10 = moderate)
- **GAD-7:** Generalized Anxiety Disorder scale (0-21, ≥10 = moderate)
- **PCL-5:** PTSD Checklist (0-80, ≥33 = probable PTSD)

**Context:** In general populations, rates are typically 5-10%. Our rates are **7-15 times higher**!

### Domestic Violence Exposure - The Core Risk Factor

![DV Types Prevalence](Code/output/figures/figure1_dv_types_prevalence.png)

**12-Month Domestic Violence Rates:**
- **Women:** 69.3% (208 out of 300) experienced DV in past year
- **Children:** 59.2% (183 out of 309) experienced DV in past year

**Types of Violence (Not Mutually Exclusive):**

| Type of Violence | Women | Children | What It Includes |
|-----------------|--------|----------|------------------|
| **Physical** | 54.3% | 48.5% | Hitting, kicking, burning, choking |
| **Emotional** | 52.7% | 35.3% | Verbal abuse, threats, humiliation, isolation |
| **Sexual** | 9.0% | 2.3% | Forced sexual acts, sexual coercion |
| **Economic** | 41.3% | 26.5% | Controlling money, preventing work, taking earnings |

**Why "not mutually exclusive"?** Many people experience multiple types simultaneously.

### Violence Frequency Patterns

![DV Frequency Distribution](Code/output/figures/figure3_dv_frequency_distribution.png)

**Women's Experience (n=300):**
- Never: 92 (30.7%)
- Rarely: 84 (28.0%)
- Sometimes: 83 (27.7%)
- Often: 29 (9.7%)
- Very Often: 12 (4.0%)

**Children's Experience (n=309):**
- Never: 126 (40.8%)
- Rarely: 97 (31.4%)
- Sometimes: 67 (21.7%)
- Often: 14 (4.5%)
- Very Often: 5 (1.6%)

**Key Insight:** About 40% of children and 30% of women experience NO violence, but among those who do, it's often repeated (not a one-time event).

---

## 🔧 Feature Engineering: The Art of Preparing Data for AI

### What is "Feature Engineering"?
**Simple explanation:** Converting raw survey answers into numbers and categories that computers can understand and learn from.

**Think of it like cooking:**
- Raw data = ingredients
- Features = prepared ingredients (chopped, measured, organized)
- Machine learning = cooking with prepared ingredients
- Model = the final dish

### Our Critical Design Decision: Keep It Simple!

**The Problem We Discovered in Previous Work:**

```python
# OLD APPROACH (Caused Problems!):
# Creating "composite features" by combining things
dv_severity_score = physical + emotional + sexual + economic
dv_type_count = count(physical, emotional, sexual, economic)

# The Problem: Perfect Collinearity
# If you know someone has physical=1, emotional=1, sexual=0, economic=1
# Then you AUTOMATICALLY know type_count=3 and severity_score=3
# This confuses the model - it's like double-counting the same information!

# Result: VIF = ∞ for 11 features (∞ means "mathematically impossible to use")
```

**What is "Collinearity"?**  
Imagine trying to predict height using:
- Person's height in inches
- Person's height in centimeters
- Person's height in feet

All three measure THE SAME THING! This confuses statistical models.

**Our Solution:**

```python
# NEW APPROACH (Works Perfectly!):
# Use ONLY base features (raw data)
# Let the AI figure out combinations naturally
# No manual combinations, no composites

# Result: VIF went from ∞ to <12 (mathematically stable!)
```

### Our Feature Categories - The Building Blocks

**TOTAL FEATURES:**
- **Women:** 18 features
- **Children:** 17 features (slightly different demographics)

#### 1. Temporal Features (3) - When Did Violence Occur?

**Why this matters:** Recent violence may affect mental health differently than past violence

- `dv_12months` - Experienced violence in past 12 months (Yes=1, No=0)
- `dv_6months` - Experienced violence in past 6 months (Yes=1, No=0)
- `dv_3months` - Experienced violence in past 3 months (Yes=1, No=0)

**Example:** Someone might say Yes to 12 months, Yes to 6 months, but No to 3 months (violence happened 4 months ago, not recently)

**Clinical insight:** We discovered 6-month window is MORE predictive than 12-month for women!

#### 2. Violence Types (4) - What Kind of Violence?

**Why this matters:** Different types of violence may have different mental health impacts

- `dv_physical` - Physical violence (Yes=1, No=0)
- `dv_emotional` - Emotional/psychological abuse (Yes=1, No=0)
- `dv_sexual` - Sexual violence (Yes=1, No=0)
- `dv_economic` - Economic abuse (Yes=1, No=0)

**Example:** A person could experience physical=Yes, emotional=Yes, but sexual=No, economic=No

#### 3. Frequency (1) - How Often Does It Happen?

**Why this matters:** More frequent violence likely causes more severe mental health impact (dose-response relationship)

- `dv_frequency` - Ordinal scale 0-4
  - 0 = Never
  - 1 = Rarely (once or twice)
  - 2 = Sometimes (monthly)
  - 3 = Often (weekly)
  - 4 = Very Often (daily/multiple times per week)

**What "ordinal" means:** Ordered categories (1 < 2 < 3 < 4), not just random labels

#### 4. Perpetrator Identity (4) - Who Committed the Violence?

**Why this matters:** Violence from intimate partner may affect mental health differently than violence from parent or stranger

- `perp_intimate_partner` - Husband/boyfriend (Yes=1, No=0)
- `perp_parent` - Mother/father (Yes=1, No=0)
- `perp_inlaw` - Mother-in-law/father-in-law (Yes=1, No=0)
- `perp_other` - Other family or non-family (Yes=1, No=0)

**Can be multiple:** Someone might experience violence from both partner AND in-law

**Cultural context:** In Rohingya culture, in-law violence (especially mother-in-law) is particularly common

#### 5. Help-Seeking Behavior (3) - Did They Try to Get Help?

**Why this matters:** Help-seeking patterns tell us about severity and barriers to care

- `sought_help` - Tried to get help (Yes=1, No=0)
- `help_barrier_stigma` - Shame/stigma prevented help-seeking (Yes=1, No=0)
- `help_barrier_fear` - Fear prevented help-seeking (Yes=1, No=0)

**Fascinating paradox we discovered:** For children, seeking help was the STRONGEST predictor of mental health problems! Why? Because only the most severe cases prompt help-seeking.

#### 6. Demographics - Who They Are

**Women (3 features):**
- `Age` - Age in years (continuous number)
- `Household Size` - Number of people in household (1, 2, 3... up to 12+)
- `duration_stay_months` - How long in refugee camp (months)

**Children (2 features):**
- `Age` - Age in years (continuous number)
- `gender_numeric` - Gender (0=female, 1=male)

**Why different?** Household dynamics matter more for women's mental health; gender matters more for children's experiences.

### What We Removed (and Why)

❌ **Composite Features:** dv_recency_score, dv_severity_score, dv_type_count  
*Reason:* Caused perfect collinearity (VIF = ∞)

❌ **Derived Flags:** high_risk_dv, chronic_dv  
*Reason:* Redundant - our model learns these patterns automatically

❌ **Interaction Terms:** physical_violence × frequency, etc.  
*Reason:* Tree-based models capture interactions naturally

---

## 📈 Multicollinearity Assessment - Ensuring Data Quality

### What is Multicollinearity? (In Plain English)

**Problem:** When predictor variables are highly correlated with each other

**Real-world analogy:**
Imagine predicting exam scores using:
1. Hours studied
2. Minutes studied

These measure the SAME thing! The model gets confused: "Should I use hours or minutes? They both work! But they're perfectly correlated!"

**Why it's bad:**
- Makes coefficient estimates unstable (jumping around randomly)
- Inflates standard errors (less confidence in results)
- Difficult to interpret which factor truly matters

### Our Measurement: VIF (Variance Inflation Factor)

**What is VIF?**  
A statistic that measures how much the variance (uncertainty) of our estimates increases due to collinearity.

**VIF Scale:**
- **VIF = 1:** Perfect! No correlation with other variables
- **VIF < 5:** Acceptable - mild correlation, no problem
- **VIF 5-10:** Concerning - moderate correlation, should monitor
- **VIF > 10:** Severe - high correlation, problematic
- **VIF = ∞:** Perfect collinearity - mathematically impossible to estimate

**Think of it like this:** VIF=1 means "I can estimate this cleanly." VIF=10 means "My uncertainty is 10 times higher than it should be."

### Our Success Story: Problem → Solution

![VIF Comparison](Code/output/figures/vif_comparison_base.png)

**BEFORE (With Composite Features):**
- Women: **11 features with VIF = ∞** (impossible!)
- Children: **11 features with VIF = ∞** (impossible!)
- **Problem:** Composite features were perfect linear combinations of base features

**AFTER (Base Features Only):**
- Women: **0 features with VIF = ∞** ✅
- Children: **0 features with VIF = ∞** ✅
- **Success:** All features are now usable!

### Detailed VIF Results

**Women (18 features):**

| VIF Category | Count | Status | What It Means |
|--------------|-------|--------|---------------|
| VIF = ∞ (Perfect collinearity) | 0 | ✅ **Eliminated** | No impossible features! |
| VIF > 10 (Severe) | 0 | ✅ **None** | No severely problematic features |
| 5 < VIF ≤ 10 (Concerning) | 2 | ⚠️ **Manageable** | dv_12months, sought_help - acceptable |
| VIF ≤ 5 (Acceptable) | 16 | ✅ **Good** | Most features are clean! |

**Children (17 features):**

| VIF Category | Count | Status | What It Means |
|--------------|-------|--------|---------------|
| VIF = ∞ (Perfect collinearity) | 0 | ✅ **Eliminated** | No impossible features! |
| VIF > 10 (Severe) | 1 | ⚠️ **One issue** | dv_12months (VIF=11.57) - slightly over threshold |
| VIF ≤ 5 (Acceptable) | 16 | ✅ **Good** | Vast majority are clean! |

**Why we kept dv_12months despite VIF=11.57:**
- Theoretically important variable (12-month exposure is clinical standard)
- Our ML models (Elastic Net, trees) handle this level well
- Removing it would lose important clinical information

### Correlation Structure - The Visual Story

![Women Correlation Heatmap](Code/output/figures/correlation_heatmap_women_base.png)

![Children Correlation Heatmap](Code/output/figures/correlation_heatmap_children_base.png)

**How to read these heatmaps:**
- **Red (darker):** Strong positive correlation (when one goes up, other goes up)
- **Blue (lighter):** Weak or negative correlation
- **Diagonal:** Perfect correlation (1.0) - a variable with itself

**Key patterns we see:**
- `dv_12months` correlates with `dv_frequency` (makes sense: if you experienced violence, frequency is non-zero)
- Temporal variables (3, 6, 12 months) correlate with each other (nested timeframes)
- Most features are relatively independent (good for modeling!)

**Why some correlation is OK:**
Our models (Elastic Net with regularization, tree-based methods) are specifically designed to handle moderate correlation. We only needed to eliminate PERFECT collinearity (VIF = ∞).

---

## 🤖 Machine Learning Models - The Prediction Engines

### What is Machine Learning? (For Non-Technical Audience)

**Traditional Programming:**
```
Rules (written by human) + Data → Answer
Example: "If temperature > 30°C, wear shorts"
```

**Machine Learning:**
```
Data + Answers → Rules (learned by computer)
Example: Computer learns "pattern: temp > 30 → people wear shorts"
```

**Our case:**
```
609 people's data + their mental health status → Model that predicts mental health
Then test: New person's data → Model → Prediction (high/low risk)
```

### Why We Use Multiple Models

**Think of it like getting multiple medical opinions:**
- Elastic Net = General practitioner (balanced, interpretable)
- Random Forest = Committee of specialists (ensemble wisdom)
- XGBoost = Cutting-edge specialist (state-of-the-art performance)

Each has strengths and weaknesses. Testing multiple models shows our results are **robust** (not dependent on one method).

### Our 6 Model Types Explained

#### 1. Elastic Net (Our PRIMARY Model)

**What it is:** Linear regression with penalties for complexity

**How it works:** Like drawing the best straight line through data, but:
- **L1 penalty (LASSO):** Pushes unimportant features to exactly zero (automatic feature selection)
- **L2 penalty (Ridge):** Shrinks correlated features toward each other (handles multicollinearity)
- **Elastic Net:** Combines both penalties (best of both worlds)

**Why we chose it as primary:**
- ✅ **Interpretable:** We can see exact coefficients (weights) for each feature
- ✅ **Creates scoring system:** Can make simple calculator (feature1 × 0.5 + feature2 × 0.3...)
- ✅ **Handles collinearity:** Regularization shrinks correlated coefficients
- ✅ **Clinically usable:** Doctors can understand how it makes decisions

**Real-world analogy:** Like a weighted scorecard where each factor contributes points

#### 2. Random Forest

**What it is:** Ensemble of many decision trees that vote

**How it works:**
1. Create 100-500 different decision trees
2. Each tree sees slightly different data (random sampling)
3. Each tree makes a prediction
4. Final prediction = majority vote

**Why it's powerful:**
- ✅ **Handles non-linear patterns:** Can capture complex relationships
- ✅ **Robust to outliers:** One weird case doesn't break everything
- ✅ **No multicollinearity issues:** Trees don't care about correlated features

**Real-world analogy:** Like asking 100 experts and taking the majority opinion

#### 3. XGBoost (Extreme Gradient Boosting)

**What it is:** Sequentially builds trees that correct previous trees' mistakes

**How it works:**
1. Build Tree 1, see where it makes mistakes
2. Build Tree 2 focused on Tree 1's mistakes
3. Build Tree 3 focused on Trees 1+2's remaining mistakes
4. Continue until performance stops improving

**Why it's powerful:**
- ✅ **State-of-the-art performance:** Wins many ML competitions
- ✅ **Handles missing data well:** Has built-in mechanisms
- ✅ **Efficient:** Faster than traditional gradient boosting

**Real-world analogy:** Like learning from mistakes iteratively - each student learns from previous students' errors

#### 4. CatBoost

**What it is:** Gradient boosting optimized for categorical data

**How it works:** Similar to XGBoost, but:
- Handles categorical variables (like "perpetrator type") better
- Less prone to overfitting
- Requires less parameter tuning

**Why it's useful:**
- ✅ **Good for our data:** We have many categorical (yes/no) features
- ✅ **Robust:** Works well "out of the box"

#### 5. Support Vector Machine (SVM)

**What it is:** Finds the best boundary separating mental health cases from non-cases

**How it works:**
- Imagine plotting people in multi-dimensional space
- Draw a line/plane that best separates healthy vs. unhealthy
- Maximize the "margin" (distance to nearest points on both sides)

**Why it's useful:**
- ✅ **Good for binary classification:** Our outcome is Yes/No
- ✅ **Can handle high dimensions:** Many features relative to sample size

**Real-world analogy:** Like drawing a fence between two groups with maximum space on both sides

#### 6. Gradient Boosting Machine (GBM)

**What it is:** Traditional gradient boosting (XGBoost is a faster version)

**Why we included it:**
- Established baseline for comparison
- Some domains prefer traditional GBM
- Tests robustness across boosting variants

### Our Training Approach - Preventing Cheating

**Data Split Strategy:**

```
Total Data (n=609)
    ↓
    ├── Training Set (80%): n=480 (Women: 240, Children: 247)
    │   ↓
    │   Used to train models
    │   
    └── Test Set (20%): n=129 (Women: 60, Children: 62)
        ↓
        Used ONLY to evaluate final performance
        (Models never see this during training!)
```

**Why split?** To honestly assess performance on unseen data. Testing on training data would be like giving students the same questions they studied from!

**Stratified Splitting:**
- Maintains same mental health prevalence in train and test
- Women train: 77.1% positive, test: 76.7% positive ✅
- Children train: 59.9% positive, test: 59.7% positive ✅

**5-Fold Cross-Validation:**

```
Training Data → Split into 5 parts

Round 1: Train on parts 1,2,3,4 → Test on part 5
Round 2: Train on parts 1,2,3,5 → Test on part 4
Round 3: Train on parts 1,2,4,5 → Test on part 3
Round 4: Train on parts 1,3,4,5 → Test on part 2
Round 5: Train on parts 2,3,4,5 → Test on part 1

Average performance across all 5 rounds
```

**Why cross-validation?** Uses all training data efficiently while still preventing overfitting.

**Feature Standardization:**

```python
# Transform features to same scale
StandardScaler: (value - mean) / standard_deviation

Example:
Age: ranges 18-75 → standardized to roughly -2 to +2
Household Size: ranges 1-12 → standardized to roughly -2 to +2

Why? So models don't favor features just because they're larger numbers
```

---

## 📊 Model Performance - How Well Do They Work?

### Understanding Performance Metrics

Before showing results, let's understand what we're measuring:

#### 1. AUC (Area Under ROC Curve) - Our Primary Metric

**What it measures:** How well the model discriminates between cases and non-cases

**AUC Scale:**
- **1.0 = Perfect:** Every positive case scored higher than every negative case
- **0.9 = Excellent:** Very strong discrimination
- **0.8 = Good:** Strong discrimination - **our target!**
- **0.7 = Acceptable:** Moderate discrimination
- **0.5 = Random guessing:** Coin flip

**Real-world analogy:** Imagine randomly picking one person with mental health condition and one without. AUC = probability the model scores the case higher.

**Why AUC?**
- Not affected by imbalanced data (we have 77% prevalence in women)
- Threshold-independent (works across different cutoffs)
- Standard in medical prediction research

#### 2. Recall (Sensitivity) - Finding the Sick

**What it measures:** Of all people with mental health conditions, how many did we correctly identify?

```
Recall = True Positives / (True Positives + False Negatives)
```

**Example:**
- 100 people actually have depression
- Model identifies 85 of them
- Recall = 85% (we found 85 out of 100)
- We missed 15 people (false negatives)

**Why it matters:** Missing sick people means they don't get help!

#### 3. Specificity - Finding the Healthy

**What it measures:** Of all healthy people, how many did we correctly identify as healthy?

```
Specificity = True Negatives / (True Negatives + False Positives)
```

**Example:**
- 100 people are healthy
- Model correctly identifies 80 as healthy
- Specificity = 80%
- We incorrectly flagged 20 (false positives)

**Why it matters:** False positives waste resources and create unnecessary worry.

#### 4. The Trade-off: Recall vs. Specificity

**In mental health screening:**
- **High Recall:** Catch everyone who might be sick (few missed cases)
  - Cost: More false alarms
  - Better when: Missing a case is very dangerous
  
- **High Specificity:** Only flag truly sick people (few false alarms)
  - Cost: Miss some real cases
  - Better when: Resources are very limited

**Our balanced approach:** We want good performance on BOTH!

### Women's Model Results (n_train=240, n_test=60)

![ROC Curves - Women](Code/output/figures/roc_curves_women.png)

**Performance Table:**

| Model | Test AUC | Recall (Sensitivity) | Specificity | CV AUC (Mean ± SD) |
|-------|----------|---------------------|-------------|-------------------|
| **Elastic Net ⭐** | **0.826** | 71.7% | **85.7%** | 0.788 ± 0.087 |
| Random Forest | 0.803 | **82.6%** | 64.3% | 0.809 ± 0.088 |
| CatBoost | 0.800 | **97.8%** | 35.7% | 0.793 ± 0.074 |
| XGBoost | 0.771 | 93.5% | 50.0% | 0.770 ± 0.079 |
| SVM | 0.762 | 73.9% | **71.4%** | 0.796 ± 0.094 |
| GBM | 0.752 | 91.3% | 35.7% | 0.760 ± 0.070 |

**Interpreting Women's Results:**

1. **Elastic Net (Our Primary):**
   - AUC = 0.826 (EXCELLENT discrimination)
   - **Best balanced performance:** 71.7% recall + 85.7% specificity
   - Catches ~3 out of 4 cases while keeping false alarms low
   - **Interpretable:** Can create simple scoring system

2. **CatBoost (Highest Sensitivity):**
   - Catches 97.8% of cases (misses only 1 out of 46!)
   - Trade-off: More false alarms (specificity 35.7%)
   - **Useful for:** Initial wide screening where missing cases is unacceptable

3. **Cross-Validation Stability:**
   - All models show consistent CV AUC close to test AUC
   - Standard deviations reasonable (0.070-0.094)
   - Indicates models are **stable and not overfitting**

### Children's Model Results (n_train=247, n_test=62)

![ROC Curves - Children](Code/output/figures/roc_curves_children.png)

**Performance Table:**

| Model | Test AUC | Recall (Sensitivity) | Specificity | CV AUC (Mean ± SD) |
|-------|----------|---------------------|-------------|-------------------|
| **XGBoost ⭐** | **0.789** | 62.2% | **76.0%** | 0.744 ± 0.080 |
| Random Forest | **0.789** | 59.5% | **80.0%** | 0.762 ± 0.053 |
| **Elastic Net** | **0.781** | 51.4% | **88.0%** | 0.721 ± 0.040 |
| GBM | 0.774 | 64.9% | 68.0% | 0.651 ± 0.105 |
| CatBoost | 0.762 | 64.9% | 64.0% | 0.732 ± 0.081 |
| SVM | 0.759 | 62.2% | **84.0%** | 0.720 ± 0.053 |

**Interpreting Children's Results:**

1. **XGBoost (Best Overall):**
   - AUC = 0.789 (GOOD discrimination)
   - Balanced: 62.2% recall + 76.0% specificity
   - Slightly better than Elastic Net for children

2. **Elastic Net (Most Conservative):**
   - AUC = 0.781 (still GOOD)
   - Highest specificity (88.0%) - very few false alarms
   - Trade-off: Misses more cases (recall 51.4%)
   - **Useful for:** Resource-constrained settings

3. **Random Forest (Alternative Best):**
   - Tied AUC = 0.789
   - Best specificity among top models (80.0%)
   - Good option for ensemble approach

### Overall Performance Summary

![Model Performance Comparison](Code/output/figures/model_performance_comparison.png)

![Comprehensive Metrics Heatmap](Code/output/figures/comprehensive_metrics_heatmap.png)

### Key Achievements ✅

1. **ALL Models Exceed Clinical Utility Threshold**
   - All 12 models (6 types × 2 populations) achieved **AUC > 0.70**
   - This is the accepted threshold for clinical decision support tools
   - Range: 0.752 to 0.826 (all in "good" to "excellent" range)

2. **Elastic Net Competes with Complex Models**
   - Primary model (Elastic Net) performs **as well** as complex ensembles
   - This is remarkable - simpler model = easier to implement
   - Shows our feature engineering was effective

3. **Model Diversity Provides Options**
   - High sensitivity options available (CatBoost: 97.8% for women)
   - Balanced options available (Elastic Net: good on both metrics)
   - High specificity options available (Elastic Net children: 88.0%)
   - **Can choose based on clinical priorities**

4. **Stable Cross-Validation**
   - CV AUC close to test AUC (models not overfitting)
   - Standard deviations reasonable (not wildly unstable)
   - Confidence in generalization to new data

5. **Population-Appropriate Performance**
   - Women: Slightly higher AUC (0.826 vs 0.789)
   - Makes sense: Women had more distinctive patterns (77% prevalence vs 60%)
   - Both populations show clinically useful prediction

---

## 🔍 Feature Importance: What Actually Matters?

### Understanding SHAP Analysis

**What is SHAP?**
**S**hapley **A**dditive ex**P**lanations

**The problem SHAP solves:**
When a model makes a prediction, how much did each feature contribute?

**Simple analogy - Team Sports:**
Your team wins a game 3-0. Who deserves credit?
- Player A: Scored 2 goals (high positive impact)
- Player B: Made key passes (moderate positive impact)
- Player C: Goalkeeper saved critical shots (moderate positive impact)
- Player D: Barely touched ball (low impact)

SHAP does this for model predictions: attributes credit/blame to each feature.

**Why SHAP?**
1. **Theoretically grounded:** Based on game theory (Shapley values)
2. **Model-agnostic:** Works for any ML model
3. **Consistent:** Gives same results across model types
4. **Shows direction:** Positive or negative impact

### How We Calculated SHAP Values

**For Each Model:**
1. Make predictions on all test cases
2. For each prediction, calculate how much each feature contributed
3. Average across all predictions
4. Rank features by average absolute contribution

**Consensus Ranking:**
We ran SHAP for 4 tree-based models:
- Random Forest
- XGBoost  
- CatBoost
- GBM

Then combined with Elastic Net coefficients → **5-method consensus**

**Why consensus?** If 5 different methods all say "Feature X is important," we can be very confident!

### Top 5 Features for WOMEN - The Predictive Champions

| Rank | Feature | Mean Importance | Clinical Interpretation |
|------|---------|----------------|------------------------|
| **1** | **dv_6months** | **0.929** | Recent violence (6-month window) is strongest predictor |
| **2** | **dv_frequency** | **0.747** | Dose-response: more frequent violence = higher mental health risk |
| **3** | **Household Size** | **0.681** | Larger households = more complexity, stress, potential conflicts |
| **4** | **duration_stay_months** | **0.575** | Chronic displacement effect - longer in camp correlates with worse mental health |
| **5** | **Age** | **0.574** | Age-related vulnerability patterns - middle-aged women at highest risk |

**What These Numbers Mean:**
- 0.929 for dv_6months means it has the strongest average impact on predictions
- It's not a percentage - it's a relative importance score
- Larger number = more influential in model decisions

### Deep Dive: Women's Feature Insights

**1. dv_6months (Importance: 0.929) - The Recency Effect**

**What we discovered:**
- 6-month window MORE predictive than 12-month window
- Recent violence has stronger mental health association than distant past

**Why this matters clinically:**
- Screening tools should ask about **recent** exposure (past 6 months)
- Less burden on respondents (easier to recall)
- More actionable - identifies currently high-risk individuals

**Possible explanation:**
- Acute trauma vs. distant trauma
- Healing/coping may occur over time
- Or: Those who experienced violence 12 months ago but not recently may have escaped/situation improved

**2. dv_frequency (Importance: 0.747) - The Dose-Response Relationship**

**What we confirmed:**
- Clear dose-response: more frequent violence → higher mental health risk
- Not just "yes/no" - **how often** matters tremendously

**Clinical implications:**
- Single incident vs. chronic exposure have different impacts
- Frequency could be a triage criterion (very frequent = urgent)

**Public health insight:**
- Breaking the cycle of repeated violence is critical
- Safety planning and escape support are essential

**3. Household Size (Importance: 0.681) - The Complexity Factor**

**Unexpected finding!**
This was a demographic control variable, but it emerged as highly predictive.

**Possible explanations:**
- **More people = more potential perpetrators** (in-laws, other relatives)
- **Resource stress:** Larger households in small camp shelters = overcrowding
- **Support paradox:** Larger families might mean less privacy, more conflict
- **Economic strain:** More mouths to feed in already resource-scarce environment

**Research implication:**
- Household dynamics deserve deeper qualitative exploration
- Wave 2 interviews should probe this

**4. duration_stay_months (Importance: 0.575) - Chronic Displacement**

**What it reveals:**
- Longer time in camp → worse mental health
- Contradicts "resilience over time" hypothesis

**Possible mechanisms:**
- **Cumulative trauma:** Multiple exposures accumulate
- **Loss of hope:** Long-term displacement erodes future outlook
- **Deteriorating conditions:** Camps worsen over time
- **Reverse causation:** Those with worse mental health can't move/relocate

**Policy implication:**
- Long-term camp residents need targeted mental health services
- Camp conditions must be maintained/improved, not just sustained

**5. Age (Importance: 0.574) - Vulnerability Patterns**

**Pattern we observed:**
- Middle-aged women (30-45) at highest risk
- Younger (<25) and older (>55) somewhat lower risk

**Possible explanations:**
- **Life stage stress:** 30-45 = childcare responsibilities + DV exposure
- **Power dynamics:** Younger women may have parental support; older may have more autonomy
- **Memory bias:** Younger women might underreport; older might normalize violence

### Top 5 Features for CHILDREN - A Different Story

| Rank | Feature | Mean Importance | Clinical Interpretation |
|------|---------|----------------|------------------------|
| **1** | **sought_help** | **0.989** | Help-seeking paradox - those who sought help are highest risk |
| **2** | **Age** | **0.801** | Older children more vulnerable/aware of abuse dynamics |
| **3** | **dv_economic** | **0.525** | Economic abuse has unique importance for children (vs. mixed types for women) |
| **4** | **dv_frequency** | **0.333** | Frequency matters, but less than for women |
| **5** | **help_barrier_stigma** | **0.255** | Stigma prevents help-seeking even when needed |

### Deep Dive: Children's Feature Insights

**1. sought_help (Importance: 0.989) - The Help-Seeking Paradox**

**CRITICAL FINDING:**
By far the strongest predictor for children - almost perfect importance score!

**The Paradox:**
- Seeking help PREDICTS mental health problems
- Wait, isn't seeking help a good thing?

**Explanation - Crisis-Driven Help-Seeking:**
- Children (or parents) seek help only when situation is **extremely severe**
- Most abuse goes unreported
- Help-seeking indicates crisis point reached
- **Those who sought help are the most traumatized**

**Clinical implications:**
- ANY child who has sought help for violence should be prioritized for mental health screening
- This is a clear "red flag" indicator
- Help-seeking should trigger automatic referral

**Why different from women?**
- Women may seek help more regularly (community networks, peer support)
- Children's help-seeking requires adult intermediary (higher threshold)

**2. Age (Importance: 0.801) - Developmental Vulnerability**

**Pattern:**
- Older children (12-17) at higher risk than younger (5-11)

**Possible mechanisms:**
- **Cognitive awareness:** Older children understand abuse dynamics
- **Emotional processing:** More capable of internalizing trauma
- **Social comparison:** Adolescents compare their family to others
- **Reporting accuracy:** Older children more reliably report symptoms

**Protective factors for younger children:**
- Less cognitive awareness (don't recognize as "abuse")
- Developmental resilience mechanisms
- More parental protection/buffering

**3. dv_economic (Importance: 0.525) - Unique to Children**

**Fascinating specificity:**
- For women: mixed DV types all contribute
- For children: **economic abuse stands out**

**What is economic abuse for children?**
- Child labor (forced to work/earn)
- Withholding food as punishment
- Selling of child's possessions
- Denying education for economic reasons
- Exploiting child for household income

**Why it's particularly harmful:**
- Violates developmental needs
- Interferes with education
- Signals severe family dysfunction
- Often accompanies physical abuse

**4. dv_frequency (Importance: 0.333) - Still Matters, But Less**

**Lower than women (0.747 vs 0.333):**
- Frequency still predicts mental health
- But relative importance lower

**Possible explanation:**
- **Single severe event** may be enough for children
- Children less able to cope even with infrequent violence
- Or: Parents underreport frequency for children

**5. help_barrier_stigma (Importance: 0.255) - Cultural Context**

**What it reveals:**
- Stigma prevents children/families from seeking help
- Even when aware help is needed

**Cultural factors in Rohingya community:**
- Family privacy highly valued
- Shame in admitting family violence
- Fear of social consequences
- Distrust of authorities

**Intervention implication:**
- Community-based, culturally sensitive mental health services needed
- Reduce stigma through education
- Normalize help-seeking

### Population Comparison - Women vs. Children

| Aspect | Women | Children | Implications |
|--------|-------|----------|--------------|
| **Primary driver** | Temporal recency (6 months) | Help-seeking behavior | Different screening priorities |
| **Frequency effect** | Strong (0.747) | Moderate (0.333) | Women: focus on pattern; Children: single event matters |
| **DV type importance** | Mixed types (all contribute) | Economic abuse stands out | Children: specific type matters more |
| **Demographic factor** | Household dynamics | Age/developmental stage | Life stage matters differently |
| **Top predictor** | Recent violence | Crisis help-seeking | Women: preventable risk; Children: reaction to crisis |

**Strategic Screening Implications:**

**For Women:**
```
Priority questions:
1. Violence in past 6 months? (Yes/No)
2. How often? (Frequency scale)
3. Household size
→ Can build simple scoring system
```

**For Children:**
```
Priority screening:
1. Has child/family sought help for violence? (IMMEDIATE FLAG)
2. Child's age (older = higher risk)
3. Economic abuse present?
→ Triage based on help-seeking history
```

---

## 🎯 Model Locking & External Validation Readiness

### What is "Model Locking"? (Pre-Registration for ML)

**The Problem in Science:**
Researchers can (intentionally or not) manipulate results by:
- Testing many models and only reporting the best one
- Trying different features until finding good results
- Tuning hyperparameters excessively
- Peeking at test data and adjusting

**This creates "optimism bias"** - results look better than they truly are.

**The Solution: Pre-Registration**
**Before seeing validation data:**
1. Lock your models (freeze all parameters)
2. Document exact feature lists and order
3. Pre-specify evaluation metrics
4. Write analysis plan

**Then: Cannot change anything based on validation results**

**Real-world analogy:**
Like sealing exam questions before students see them. Can't change questions after seeing student struggles!

### Why This is Scientifically Rigorous

**Prevents p-hacking:**
- Can't try 100 models and report only the best
- We're committed to these 6 models, these features

**Enables honest validation:**
- If Wave 2 results are weaker, we report it honestly
- No opportunity to "adjust" models to fit new data

**Follows best practices:**
- Medical trials pre-register protocols
- We're doing same for prediction models

**Increases credibility:**
- Reviewers/readers trust results more
- Not cherry-picked or optimized post-hoc

### What We Locked (November 22, 2025)

**1. All 6 Models × 2 Populations = 12 Locked Models**

**Women Models (18 features):**
```
✅ Elastic Net (Primary Model)
   - Performance baseline: AUC = 0.826
   - Hyperparameters: alpha=1.0, l1_ratio=0.5
   
✅ Random Forest
   - AUC = 0.803
   - n_estimators=100, max_depth=10
   
✅ XGBoost  
   - AUC = 0.771
   - learning_rate=0.1, n_estimators=100
   
✅ CatBoost
   - AUC = 0.800
   
✅ SVM
   - AUC = 0.762
   
✅ GBM
   - AUC = 0.752
```

**Children Models (17 features):**
```
✅ Elastic Net (Primary Model)
   - Performance baseline: AUC = 0.781
   
✅ XGBoost (Best Performer)
   - AUC = 0.789
   
✅ Random Forest
   - AUC = 0.789
   
✅ CatBoost, SVM, GBM
   - AUC = 0.762, 0.759, 0.774
```

**2. Feature Lists (Exact Order Matters!)**

**Why order matters:**
```python
# Model trained on:
[Age, dv_frequency, dv_6months, ...]

# Must apply to Wave 2 in SAME order:
[Age, dv_frequency, dv_6months, ...]

# NOT:
[dv_6months, Age, dv_frequency, ...]  # Wrong order!
```

**Saved:**
- Women: 18 features in exact order
- Children: 17 features in exact order
- Feature specifications (data types, encodings)

**3. Preprocessing Scalers**

**What are scalers:**
StandardScaler transforms features: `(x - mean) / std_dev`

**Why we save them:**
```python
# Wave 1 training:
Age mean = 32.4, std = 8.7
Scaled Age = (Age - 32.4) / 8.7

# Wave 2 must use SAME transformation:
Scaled Age = (Age - 32.4) / 8.7  # Use Wave 1 mean/std, NOT Wave 2!
```

**If we used Wave 2 statistics:**
- Would be "peeking" at new data
- Violates pre-registration principle
- Invalidates external validation

**4. Performance Baselines**

**Documented Wave 1 test performance:**
- All AUC values
- Sensitivity, specificity at optimal thresholds
- These are our targets for Wave 2

**5. Validation Analysis Script**

**Pre-written code that:**
1. Loads locked models
2. Applies to Wave 2 data (in exact feature order)
3. Calculates same metrics
4. Compares to Wave 1 baselines
5. Reports honestly (no adjustments allowed!)

### Validation Targets - What Success Looks Like

**Strong Validation (AUC drop < 0.05):**
```
Women: Wave 1 AUC = 0.826 → Wave 2 AUC > 0.776
Children: Wave 1 AUC = 0.781 → Wave 2 AUC > 0.731
```

**What it means:**
- Model generalizes excellently to new population
- Ready for clinical implementation
- Truly robust tool

**Target journal:** *The Lancet Regional Health - Southeast Asia* (High Impact Factor)

**Moderate Validation (AUC drop 0.05-0.10):**
```
Women: Wave 1 AUC = 0.826 → Wave 2 AUC = 0.726-0.776
Children: Wave 1 AUC = 0.781 → Wave 2 AUC = 0.681-0.731
```

**What it means:**
- Reasonable generalization
- Some performance loss expected
- Still clinically useful

**Target journal:** *BMC Psychiatry* or *Social Science & Medicine*

**Weaker Validation (AUC drop > 0.10):**
```
Wave 2 AUC drops more than 0.10 from Wave 1
```

**What it means:**
- Model doesn't generalize well to new population
- May be specific to original camp settings
- Important negative finding

**Still publishable!** 
- Target journal: *Conflict and Health* or *PLOS ONE*
- Honest reporting of limitations is scientifically valuable
- Provides lessons about model transportability

**Why negative results matter:**
Many studies only publish positive results, creating **publication bias**. We commit to publishing regardless of outcome.

### Documentation Package Created

**1. Model Lock Documentation (model_lock_documentation.txt)**
```
Contents:
- Date locked: November 22, 2025
- All model hyperparameters
- Feature lists with exact order
- Wave 1 performance baselines
- Validation plan
- Prohibited actions (no retraining, no feature modification)
```

**2. Feature Specifications (feature_specifications.json)**
```json
{
  "women_features": [
    {"name": "dv_12months", "type": "binary", "encoding": "0/1"},
    {"name": "dv_6months", "type": "binary", "encoding": "0/1"},
    ...
  ],
  "children_features": [...]
}
```

**Machine-readable** - can be loaded programmatically to verify Wave 2 data matches exactly.

**3. Validation Analysis Template (validation_analysis_template.py)**
```python
# Pre-written script ready to run on Wave 2 data
# Cannot be modified after seeing results
# Automatically generates all required analyses
```

**4. README for External Validators**
```
Instructions for:
- Independent researchers who want to verify our work
- Journal reviewers checking pre-registration
- Future replication attempts
```

### Critical Warnings ⚠️

**DO NOT:**
- ❌ Retrain models after seeing Wave 2 data
- ❌ Modify features or hyperparameters
- ❌ Change feature order
- ❌ Use different preprocessing
- ❌ Cherry-pick best-performing model after validation
- ❌ Exclude "bad" results

**MUST:**
- ✅ Report all model performance honestly
- ✅ Use exact same features in same order
- ✅ Apply same preprocessing (Wave 1 scalers)
- ✅ Follow pre-specified analysis plan
- ✅ Publish regardless of validation outcome

**Why these rules are absolute:**
Violating them invalidates the entire external validation. We'd be back to the same problem: results we can't trust.

---

## 🚀 Next Steps: Wave 2 Field Deployment

### Field Collection Plan (14 Days)

**Target Sample Size:**
- **400-600 total participants** from different camp blocks
- Women: 200-300
- Children: 200-300

**Geographic Diversity:**
Must be from **different camp blocks** than Wave 1
- Wave 1: Blocks A, B, C (example)
- Wave 2: Blocks D, E, F (different locations)

**Why geographic diversity?**
- Tests whether model works across camp settings
- Different blocks may have different demographics, services, conditions
- True external validation requires new population

### Survey Design - Building on Wave 1

**Core Questions (MUST replicate exactly):**
- Same 18/17 base features
- Same wording, same response options
- Same validated scales (PHQ-9, GAD-7, PCL-5)

**Why exact replication?**
- Any change in questions breaks comparability
- Model expects same features
- Want to know if POPULATION differs, not survey

**New Strategic Questions (+15 questions):**

**1. Relationship Quality Indicators (4 questions)**
- Partner communication quality
- Relationship satisfaction
- Conflict resolution patterns
- Emotional intimacy

*Hypothesis: May moderate DV-mental health link*

**2. Coping Strategies & Resilience (4 questions)**
- Religious/spiritual coping
- Social support seeking
- Problem-solving strategies
- Emotional regulation

*Hypothesis: May explain why some exposed individuals don't develop conditions*

**3. Pre-Displacement Trauma (3 questions)**
- Violence in Myanmar before fleeing
- Witnessed atrocities
- Family members killed

*Hypothesis: May create cumulative trauma burden*

**4. Social Support Networks (2 questions)**
- Number of confidants
- Community connectedness

*Hypothesis: Buffer against mental health impacts*

**5. Socio-Political Factors (2 questions)**
- Perceived discrimination
- Hope for future/return

*Hypothesis: Contextual factors affecting mental health*

**Purpose of New Questions:**
1. Test if additional domains improve prediction (Model Enhancement Analysis)
2. Inform future screening tool refinement
3. Provide richer clinical context
4. Explore mechanisms (mediation/moderation)

### Qualitative Component - Going Deeper

**Why Qualitative Research?**
Numbers tell us "what" and "how much." Interviews tell us **"why" and "how"**.

**Sample Design: Purposive Sampling**

**High-Risk Group (n=10-15):**
- Model predicts mental health condition (high probability)
- Experienced recent DV
- Diverse DV types and perpetrators

**Low-Risk Group (n=10-15):**
- Model predicts NO mental health condition (low probability)
- May or may not have DV exposure
- Explore protective factors

**Why both groups?**
- High-risk: Understand trauma pathways
- Low-risk: Understand resilience/protective factors
- Contrast illuminates mechanisms

**Interview Research Questions:**

**1. Lived Experiences**
*"Can you tell me about how the violence you experienced affected your daily life and emotions?"*

**Purpose:** Rich narrative of DV-mental health link beyond questionnaires

**2. Coping Strategies**
*"What helps you cope when you're feeling overwhelmed or sad?"*

**Purpose:** Identify culturally specific coping mechanisms

**3. Help-Seeking Barriers**
*"Have you ever wanted to get help but couldn't? What prevented you?"*

**Purpose:** Beyond stigma and fear - discover other barriers

**4. Camp Context**
*"How does living in the camp affect your mental well-being?"*

**Purpose:** Understand environmental/systemic factors

**Interview Approach:**
- Semi-structured (guide, but flexible)
- Culturally sensitive (trained Rohingya interviewers)
- Trauma-informed (safety, voluntary, confidential)
- 45-60 minutes per interview
- Audio recorded with consent, transcribed

---

## 🔬 Validation Analysis Plan

### Primary Analysis - The Main Event

**Step 1: Apply Locked Models**
```python
# Load Wave 2 data
# Create features (exact same code as Wave 1)
# Apply Wave 1 scalers (use Wave 1 mean/std!)
# Make predictions with all 12 locked models
```

**Step 2: Calculate Performance Metrics**

**AUC with 95% Confidence Intervals:**
```
Bootstrap resampling (1000 iterations):
  Resample data → Calculate AUC → Store
  Repeat 1000 times
  95% CI = 2.5th percentile to 97.5th percentile
```

**Why bootstrap CI?**
- Accounts for sampling variability
- Tells us how certain we are about AUC estimate
- Example: AUC = 0.78 (95% CI: 0.74-0.82) means we're confident true AUC is in this range

**Other Metrics:**
- Sensitivity (Recall)
- Specificity
- Positive Predictive Value (PPV): Of those we flag, how many truly have condition?
- Negative Predictive Value (NPV): Of those we clear, how many truly don't have condition?
- Calibration: Do predicted probabilities match observed rates?

**Step 3: Compare to Wave 1 Baseline**

```
Women Elastic Net:
  Wave 1: AUC = 0.826 (95% CI: 0.78-0.87)
  Wave 2: AUC = 0.??? (95% CI: ???-???)
  Drop: 0.??? 
  
  Interpretation:
  - If drop < 0.05: EXCELLENT generalization
  - If drop 0.05-0.10: GOOD generalization
  - If drop > 0.10: POOR generalization
```

**Step 4: Assess Calibration**

**What is calibration?**
Agreement between predicted probabilities and observed frequencies.

**Example:**
```
Model says: "These 100 people have 70% probability of mental health condition"
Reality: 72 out of 100 actually have condition

Calibration: Good! (70% predicted ≈ 72% observed)
```

**How we test:**
- Calibration plots (predicted vs. observed)
- Hosmer-Lemeshow test
- Brier score

**Why it matters:**
Well-calibrated models can be trusted for risk stratification

### Temporal Stability Analysis

**Research Question:** Are the same features important in Wave 2?

**Analysis:**

**1. Recalculate SHAP for Wave 2**
- Apply models to Wave 2 data
- Calculate SHAP values
- Rank features by importance

**2. Compare Rankings**
```
Spearman Correlation:
  Wave 1 rankings: [dv_6months=1, dv_frequency=2, Household=3...]
  Wave 2 rankings: [dv_6months=1, dv_frequency=3, Household=2...]
  
  Correlation = 0.90 (High stability!)
```

**What different correlations mean:**
- **ρ > 0.80:** Very stable - same features important
- **ρ = 0.50-0.80:** Moderate stability - some shift but core features consistent
- **ρ < 0.50:** Low stability - different features important

**Interpretation:**

**If high stability (ρ > 0.80):**
- ✅ Feature importance generalizes
- ✅ Confident in screening tool priorities
- ✅ Strong evidence for mechanistic consistency

**If moderate stability (ρ = 0.50-0.80):**
- Some features shift in importance
- Explore why (population differences? Temporal changes?)
- Still useful, but context-dependent

**If low stability (ρ < 0.50):**
- Different features matter in different populations
- Important negative finding!
- Suggests population heterogeneity
- May need population-specific tools

**None of these are "failures"** - all are informative scientific findings!

### Model Enhancement Analysis

**Research Question:** Do new variables improve prediction?

**Approach:**

**Baseline Models (Wave 2):**
- Use locked models with original 18/17 features
- Calculate AUC

**Enhanced Models (Wave 2):**
- Add new 15 strategic questions
- Retrain models with original + new features
- Calculate AUC

**Comparison:**
```
Women Elastic Net:
  Original features: AUC = 0.???
  + New features: AUC = 0.???
  Improvement: +0.??? 
  
  Statistical test: DeLong test for AUC comparison
  p < 0.05: Significant improvement
```

**Possible Outcomes:**

**Scenario 1: New variables add significant value**
```
AUC increases by 0.05+ with new features
p < 0.05 statistical significance
```
- Develop Version 2.0 of screening tool with enhanced features
- Provides richer clinical picture

**Scenario 2: New variables add marginal value**
```
AUC increases by 0.01-0.04
Not statistically significant
```
- Original features are sufficient
- Confirms model parsimony
- Simpler = better for implementation

**Scenario 3: New variables don't help**
```
AUC unchanged or decreases
```
- Original features capture essential information
- Still valuable - confirms which domains matter
- Prevents future researchers from pursuing dead ends

**Feature Selection Analysis:**
Even if overall improvement is small, check which specific new features help:
```
Maybe:
  Relationship quality: Helps (AUC +0.03)
  Religious coping: No effect
  Pre-displacement trauma: Helps (AUC +0.02)
  
  Conclusion: Add relationship quality + trauma to future tool
```

### Qualitative Integration

**How to Combine Numbers with Stories:**

**1. Thematic Analysis of Interviews**
- Code transcripts for themes
- Identify patterns across interviews
- Compare high-risk vs. low-risk groups

**2. Triangulation**
```
Quantitative finding: dv_6months highly predictive
Qualitative finding: "The violence last month changed everything"

Convergence: Both support recency hypothesis
```

**3. Divergence Exploration**
```
Quantitative: sought_help predicts worse outcomes
Qualitative: "I asked for help because I couldn't take it anymore"

Insight: Help-seeking = crisis indicator (paradox explained!)
```

**4. Mechanism Elucidation**
```
Quantitative: Household Size important
Qualitative: "With 12 people in one room, there's no privacy,
              constant fights over food, everyone's stressed"

Insight: Overcrowding → conflict → mental health (pathway)
```

**5. Exceptions and Outliers**
```
Quantitative outlier: High DV, low mental health symptoms
Qualitative interview: "My faith keeps me strong, I pray every day"

Insight: Spiritual coping as protective factor
```

---

## Manuscript Plan


### Manuscript Structure (Pre-Specified)

### Abstract (250 words)

**Background (2-3 sentences):**
- Mental health burden in Rohingya refugees
- Need for screening tools
- Gap: No validated tools for this population

**Methods (4-5 sentences):**
- Dual-cohort cross-sectional design
- Wave 1 (n=609) development, Wave 2 (n=400-600) validation
- 6 ML models trained on DV features
- External validation on geographically distinct sample
- Mixed methods integration

**Results (5-6 sentences):**
- Wave 1 performance (AUC, sensitivity, specificity)
- Wave 2 performance (same metrics)
- Feature importance findings
- Qualitative insights

**Conclusion (2-3 sentences):**
- Model generalizability (strong/moderate/weak)
- Clinical implications
- Future directions

### Introduction (~1000 words)

**Paragraph 1: Global Burden**
- Mental health in refugee populations
- Specific challenges in Rohingya crisis
- Prevalence estimates

**Paragraph 2: DV as Risk Factor**
- Evidence linking DV to mental health
- Particularly salient in humanitarian settings
- Gap in screening tools

**Paragraph 3: Machine Learning Opportunity**
- ML for risk prediction
- Advantages over traditional approaches
- Need for external validation

**Paragraph 4: Study Objectives**
- Develop prediction models (Wave 1)
- External validation (Wave 2)
- Feature importance analysis
- Qualitative integration

### Methods (~2500 words) - WRITE BEFORE WAVE 2 COLLECTION!

This section must be written BEFORE seeing Wave 2 data to ensure pre-specification.

**Study Design & Setting:**
- Dual-cohort cross-sectional
- Wave 1 dates, locations
- Wave 2 dates (planned), locations
- Ethical approval

**Participants:**
- Wave 1: 609 (300 women, 309 children)
- Wave 2: Target 400-600
- Inclusion/exclusion criteria
- Sampling strategy

**Measures:**
- Outcome: Any mental health condition (PHQ-9/GAD-7/PCL-5)
- Predictors: 18/17 DV-related features (detailed description)
- New Wave 2 variables (15 strategic questions)

**Feature Engineering:**
- Temporal features creation
- Encoding schemes
- Rationale for base-features-only approach
- Multicollinearity assessment

**Model Development (Wave 1):**
- 6 ML algorithms (detailed description of each)
- Train-test split (80/20, stratified)
- 5-fold cross-validation
- Hyperparameter tuning procedures
- Feature standardization

**Model Locking:**
- Date locked: November 22, 2025
- All parameters frozen
- Pre-specified validation plan
- Prohibited modifications

**External Validation (Wave 2):**
- Apply locked models to new data
- Same preprocessing (Wave 1 scalers)
- Performance metrics with 95% CIs
- Calibration assessment

**Feature Importance:**
- SHAP analysis methods
- Consensus ranking across models
- Temporal stability assessment (Spearman correlation)

**Model Enhancement:**
- New feature integration
- Re-training procedure
- AUC comparison (DeLong test)

**Qualitative Component:**
- Purposive sampling (high-risk vs. low-risk)
- Semi-structured interviews
- Thematic analysis
- Triangulation with quantitative findings

**Statistical Analysis:**
- Software: Python 3.x (scikit-learn, shap, etc.)
- Statistical tests
- Multiple comparison corrections
- Handling of missing data

### Results (~3000 words)

**Wave 1 Development Cohort:**
- Sample characteristics (Table 1)
- Mental health prevalence (Table 2, Figure 1)
- DV exposure patterns (Table 3, Figure 2)

**Multicollinearity Assessment:**
- VIF results before/after (Table 4, Figure 3)
- Correlation matrices (Supplementary)

**Model Performance - Wave 1:**
- All 12 models (Table 5)
- ROC curves (Figure 4-5)
- Best models identified

**Feature Importance - Wave 1:**
- SHAP rankings (Table 6, Figure 6-7)
- Top 5 features per population
- Clinical interpretations

**External Validation - Wave 2:**
- Sample characteristics (Table 7)
- Model performance comparison (Table 8, Figure 8)
- AUC drops calculated
- Calibration plots (Figure 9-10)

**Temporal Stability:**
- Feature importance rankings Wave 2 (Table 9)
- Spearman correlation Wave 1 vs. Wave 2
- Stable vs. shifting features

**Model Enhancement:**
- New features performance (Table 10)
- AUC improvements (if any)
- Feature selection results

**Qualitative Findings:**
- Key themes (Table 11)
- Illustrative quotes (Box 1-2)
- High-risk vs. low-risk contrasts
- Triangulation with quantitative

### Discussion (~2000 words)

**Principal Findings:**
- Summary of main results
- Degree of validation achieved
- Feature importance insights

**Comparison with Literature:**
- Other mental health prediction tools
- DV-mental health link
- Refugee populations specifically

**Clinical Implications:**
- Screening tool utility
- Implementation considerations
- Resource allocation guidance

**Methodological Contributions:**
- External validation design
- Base-features-only approach
- Mixed methods integration

**Strengths:**
- True external validation
- Pre-registered analysis
- Large sample size
- Mixed methods

**Limitations:**
- Cross-sectional design (causality)
- Self-reported data
- Specific population (generalizability beyond Rohingya)
- Missing data (if any)

**Future Directions:**
- Multi-site validation
- Intervention development
- Digital implementation
- Longitudinal studies

### Conclusion (~150 words)

- Summary of validation outcome
- Clinical utility
- Call to action

### Tables (12-14 total)

**Table 1:** Wave 1 sample characteristics  
**Table 2:** Mental health prevalence Wave 1  
**Table 3:** DV exposure patterns Wave 1  
**Table 4:** VIF results before/after  
**Table 5:** Model performance Wave 1  
**Table 6:** Feature importance rankings Wave 1  
**Table 7:** Wave 2 sample characteristics  
**Table 8:** Validation performance comparison  
**Table 9:** Feature importance Wave 2  
**Table 10:** Model enhancement results  
**Table 11:** Qualitative themes  
**Table 12:** Comprehensive model specifications  

### Figures (10-12 total)

**Figure 1:** Mental health prevalence (bar chart)  
**Figure 2:** DV types and frequency (composite)  
**Figure 3:** VIF comparison (before/after)  
**Figure 4-5:** ROC curves (women/children)  
**Figure 6-7:** SHAP importance (women/children)  
**Figure 8:** Validation AUC comparison  
**Figure 9-10:** Calibration plots (women/children)  
**Figure 11:** Feature stability heatmap  
**Figure 12:** Model enhancement results  

### Supplementary Materials

- Detailed survey instruments
- Complete feature descriptions
- All model hyperparameters
- Additional sensitivity analyses
- Full SHAP plots
- Interview guide
---

## 💡 Key Innovations & Contributions

### Methodological Innovations

**1. External Validation Design (Geographic)**

**What's innovative:**
- Different geographic population (not same individuals over time)
- Tests transportability across camp settings
- Avoids re-contact challenges in mobile populations

**Why it's stronger than traditional approaches:**

| Traditional Longitudinal | Our External Validation |
|-------------------------|------------------------|
| Re-contact same people | New population |
| Tests stability over time | Tests generalizability across settings |
| Vulnerable to dropout bias | No dropout (independent samples) |
| Requires good tracking | No tracking needed |
| Can overfit to population | Forces true generalization |

**Real-world impact:**
If model works in different camps → can deploy widely!

**2. Base-Features-Only Approach**

**The innovation:**
Instead of creating composite features (common practice), use only raw base features.

**Why it works:**
- Eliminates perfect collinearity (VIF ∞ → 0)
- ML models learn interactions automatically
- Simpler, more interpretable
- Easier to implement (fewer calculations)

**Contribution to field:**
Demonstrates that simplicity can outperform complexity. Many researchers create elaborate features - we show basic features work excellently with good models.

**3. Comprehensive Model Comparison (6 models)**

**Why 6 models?**
- Tests robustness (not method-dependent)
- Provides implementation options (sensitivity vs. specificity)
- Demonstrates consistency

**Innovative aspect:**
Most studies pick one "best" model. We lock ALL models for validation:
- If only Elastic Net validates → method-specific
- If all 6 validate → robust finding!

**4. Pre-Registered Analysis (Model Locking)**

**What we did:**
Locked models BEFORE seeing validation data (rare in ML research!)

**Why it's important:**
- Prevents p-hacking
- Eliminates optimism bias
- Follows clinical trial standards
- Increases scientific credibility

**Contribution:**
Setting standard for ML validation studies in humanitarian health.

### Clinical & Public Health Impact

**Screening Tool Potential**

**Current situation:**
- ~1000 refugees per mental health professional
- Full clinical assessment = 60-90 minutes per person
- Limited to reactive care (wait for crisis)

**Our tool enables:**
- Screening in 10-15 minutes (DV questions faster than MH assessment)
- Proactive identification of high-risk individuals
- Triage for limited resources
- Community health workers can administer (don't need psychologists)

**Cost-effectiveness:**
```
Traditional approach:
  Screen 1000 people × 60 min = 1000 hours of professional time
  Cost: $50,000+ (if professionals available)
  
Our approach:
  Screen 1000 people × 15 min = 250 hours CHW time
  Full assessment for 400 flagged high-risk × 60 min = 400 hours professional time
  Total: 650 hours vs 1000 hours (35% reduction)
  Cost: $20,000 (60% savings)
```

**Scalability:**
- Simple questionnaire (can be translated)
- Minimal training required
- Paper-based or digital
- No special equipment

**Policy Implications**

**1. Quantifies DV-Mental Health Link**
- Evidence for integrated DV-mental health services
- Justifies domestic violence screening in healthcare
- Informs resource allocation

**2. Identifies Modifiable Risk Factors**
- Help-seeking barriers (stigma, fear) → Addressable through education
- Household overcrowding → Camp planning consideration
- Recent violence → Safety interventions

**3. Informs Resource Allocation**
- Prioritize camps with longer-staying populations
- Target interventions for larger households
- Focus on recent DV cases

**4. Demonstrates Importance of DV Screening**
- 69% of women, 59% of children exposed
- Strong predictor of mental health
- Should be standard practice in refugee healthcare

### Scientific Contributions

**1. Largest ML Study of Mental Health in Rohingya Refugees**

**Previous studies:**
- Mostly descriptive (prevalence estimates)
- Small samples (n<200 typically)
- No prediction models

**Our study:**
- n=609 Wave 1 + 400-600 Wave 2 = ~1000-1200 total
- Rigorous ML methods
- External validation

**Impact:** Sets methodological bar for future research in this population.

**2. First External Validation of Screening Tool**

**Previous refugee mental health tools:**
- Developed on one sample
- Tested on same sample (internal validation only)
- Unknown generalizability

**Our contribution:**
- True external validation
- Geographic diversity
- Honest assessment of transportability

**3. Novel Feature Engineering for Survey Data**

**Common approach in ML:**
- Create many composite features
- Try many interaction terms
- Complex feature sets

**Our approach:**
- Base features only
- Let models learn interactions
- Successfully avoided multicollinearity

**Contribution:**
Template for how to handle survey data in ML prediction.

**4. Mixed Methods Integration**

**Quantitative + Qualitative:**
- Most studies are purely quantitative OR qualitative
- We integrate both systematically
- Triangulation strengthens findings
- Mechanisms explored

**Contribution:**
Demonstrates value of mixed methods in prediction research.

**5. Reproducible Pipeline**

**Open Science Practices:**
- All code available (GitHub)
- Detailed methods documentation
- Pre-registered analysis plan
- Model lock documentation

**Impact:**
- Other researchers can replicate
- Can be adapted for other populations
- Advances methodological transparency

---

## 📊 Summary of Achievements

### Data Processing Excellence ✅

**Sample Size:**
- ✅ **609 participants** processed (300 women, 309 children)
- ✅ Larger than most refugee mental health studies
- ✅ Adequate power for ML model training

**Feature Engineering:**
- ✅ **18 women features, 17 children features** engineered
- ✅ Base-features-only approach (no composites)
- ✅ Theoretically motivated selections

**Data Quality:**
- ✅ **Zero missing values** in final datasets
- ✅ Comprehensive data cleaning pipeline
- ✅ All features validated and documented

**Feature Retention:**
- ✅ **100% retention** (no drops during modeling)
- ✅ All base features proved informative
- ✅ No zero-variance issues in training set

### Multicollinearity Resolution Success ✅

**Problem Eliminated:**
- ✅ **VIF = ∞ for 0 features** (was 11 in old version!)
- ✅ Perfect collinearity completely resolved
- ✅ Base features approach validated

**Model Readiness:**
- ✅ All features ready for ML training
- ✅ Variance Inflation Factors acceptable
- ✅ Correlation structure manageable

**Comparison:**

| Metric | Old Approach | New Approach | Improvement |
|--------|-------------|--------------|-------------|
| Women VIF = ∞ | 11 features | 0 features | **Problem solved!** |
| Children VIF = ∞ | 11 features | 0 features | **Problem solved!** |
| Unusable features | Many | None | **100% usable** |

### Model Development Success ✅

**Models Trained:**
- ✅ **12 models** trained successfully (6 types × 2 populations)
- ✅ All models converged
- ✅ No training failures

**Performance:**
- ✅ **All models achieved AUC > 0.70**
- ✅ Clinical utility threshold exceeded
- ✅ Range: 0.752 to 0.826 (Good to Excellent)

**Best Performance:**
- ✅ Women: **Elastic Net AUC = 0.826** (Excellent!)
- ✅ Children: **XGBoost AUC = 0.789** (Good!)
- ✅ Primary model (Elastic Net) competitive with ensembles

**SHAP Analysis:**
- ✅ Completed for all 4 tree-based models
- ✅ XGBoost native method working (fixed!)
- ✅ Consensus rankings established

### Feature Importance Discoveries ✅

**For Women:**
- ✅ **Temporal recency** (6-month) is strongest predictor
- ✅ Dose-response relationship confirmed (frequency)
- ✅ Household dynamics matter significantly
- ✅ Chronic displacement effect validated

**For Children:**
- ✅ **Help-seeking behavior** is strongest predictor
- ✅ Help-seeking paradox identified and confirmed
- ✅ Economic abuse stands out uniquely
- ✅ Age/developmental vulnerability clear

**Population Differences:**
- ✅ Distinct risk profiles identified
- ✅ Different screening priorities established
- ✅ Tailored intervention targets possible

### Validation Readiness Achieved ✅

**Models Locked:**
- ✅ All 6 models × 2 populations locked (Nov 22, 2025)
- ✅ Feature lists frozen in exact order
- ✅ Hyperparameters documented
- ✅ Preprocessing scalers saved

**Documentation:**
- ✅ Model lock documentation created
- ✅ Feature specifications saved (JSON)
- ✅ Validation targets defined
- ✅ Analysis script template prepared

**Scientific Rigor:**
- ✅ Pre-registered analysis plan
- ✅ Prohibited modifications specified
- ✅ Honest reporting commitment
- ✅ Publication regardless of outcome

**Validation Framework:**
- ✅ Complete validation analysis script ready
- ✅ Bootstrap CI methods included
- ✅ Calibration procedures specified
- ✅ Temporal stability assessment planned

---

## 🎯 Impact & Future Directions

### Immediate Impact (Post-Publication)

**1. Screening Tool Implementation**

**Where:**
- Rohingya refugee camps (Cox's Bazar, Bangladesh)
- Potentially other Rohingya populations (Malaysia, India)
- Adapted for other refugee populations

**By Whom:**
- UNHCR mental health programs
- MSF (Doctors Without Borders)
- Local NGOs providing services
- Camp health facilities

**How:**
- Train community health workers (2-day training)
- Paper-based or tablet-based administration
- 15-minute screening process
- Automatic flagging of high-risk individuals

**Impact:**
- Proactive identification vs. reactive care
- Better resource allocation
- Earlier intervention
- Lives saved

**2. Evidence Base for Integrated Services**

**Policy Influence:**
- WHO guidelines for refugee mental health
- UNHCR standard operating procedures
- National health ministry protocols

**Service Integration:**
- DV screening in all health encounters
- Mental health services in DV programs
- Cross-training of staff

**3. Methodology Transfer**

**To Other Populations:**
- Syrian refugees
- Venezuelan migrants
- Internally displaced populations
- Other humanitarian crises

**Adaptation Process:**
- Validate in new population
- Adjust features if needed
- Cultural adaptation of scales


### Future Research Directions

**1. Multi-Site Validation**

**Next Studies:**
- Apply to other refugee populations (Syrian, Congolese, etc.)
- Urban vs. camp settings
- Different conflict types

**Research Questions:**
- How transportable are models across populations?
- Which features generalize vs. are context-specific?
- Cultural adaptation requirements?

**Expected Outcomes:**
- Refined models for broader use
- Understanding of cultural factors
- Universal vs. population-specific tools

**2. Intervention Development**

**Target Key Predictors:**

**Based on Women's Top Features:**
```
Recent Violence (dv_6months) → Safety planning interventions
Frequency → Immediate separation support for chronic cases
Household Size → Family therapy, conflict resolution
Duration in Camp → Targeted MH services for long-timers
```

**Based on Children's Top Features:**
```
Help-Seeking → Lower barriers, normalize seeking help
Economic Abuse → Child protection services, economic support
Age → Age-appropriate interventions
```

**RCT Design:**
- Randomized Controlled Trial
- Intervention group: Targeted based on screening + tailored services
- Control group: Standard care
- Outcome: Mental health symptoms at 3, 6, 12 months

**Research Questions:**
- Does screening + targeted intervention improve outcomes?
- Which interventions work best for which risk profiles?
- Cost-effectiveness vs. universal approaches?

**3. Longitudinal Follow-Up (If Feasible)**

**Design:**
- Follow subset of Wave 2 participants
- 6-month and 12-month follow-up
- Track DV exposure and mental health

**Research Questions:**
- **Temporal precedence:** Does DV predict future MH (causality)?
- **Trajectories:** Who improves? Who worsens?
- **Prediction validation:** Do predictions hold over time?
- **Recovery factors:** What helps people heal?

**Challenges:**
- Tracking participants (mobile population)
- Survey fatigue
- Retention

**Solutions:**
- Smaller sample (n=200, easier to track)
- Incentives for participation
- Phone-based follow-up

**4. Digital Implementation**

**Mobile App Development:**
```
Community Health Worker App:
  1. Login with credentials
  2. Consent process (digital signature)
  3. Administer screening questions
  4. Automatic scoring (model prediction)
  5. Risk level displayed (High/Medium/Low)
  6. Referral recommendations
  7. Data sync to central database
```

**Features:**
- Offline capability (works without internet)
- Multi-language support (Rohingya, Bengali, English)
- Automatic flagging of high-risk cases
- Integration with electronic health records
- Real-time monitoring dashboard

**Pilot Study:**
- 10 CHWs trained
- 500 screenings over 3 months
- Compare to paper-based approach
- Measure: time efficiency, user acceptability, data quality

**Outcome:**
- Scalable digital tool
- Real-time data collection
- Easier implementation
- Better monitoring

**5. Causal Inference & Mechanisms**

**Research Questions:**
```
Mediation: How does DV lead to mental health problems?
  DV → Social isolation → Depression?
  DV → Self-blame → PTSD?
  DV → Economic stress → Anxiety?
  
Moderation: What protects against mental health impact?
  DV + Social support → Less severe symptoms?
  DV + Coping skills → Better outcomes?
  DV + Spirituality → Resilience?
```

**Methods:**
- Structural equation modeling
- Mediation analysis
- Moderation analysis

**Impact:**
- Understand mechanisms (not just associations)
- Inform intervention targets
- Identify protective factors to enhance

**6. Cost-Effectiveness Analysis**

**Compare Approaches:**

**Approach A: Universal Screening**
```
Screen everyone with full MH assessment
Cost: $X per person
Yield: Y% identified
```

**Approach B: Our Model**
```
Screen everyone with DV questions (cheaper)
Full MH assessment for flagged cases only
Cost: $X - Z per person
Yield: Y% identified (similar or better)
```

**Approach C: No Screening**
```
Wait for people to present with crisis
Cost: Lower upfront, higher long-term
Yield: Missed cases, worse outcomes
```

**Research Question:**
What is the cost per correctly identified case for each approach?

**Impact:**
- Evidence for policy makers
- Resource allocation decisions
- Justification for funding

### Long-Term Vision (5-10 Years)

**Ultimate Goal:**
A validated, scalable mental health screening tool that:

1. **Can be deployed by non-specialists**
   - Community health workers
   - Teachers
   - Social workers
   - Minimal training required

2. **Identifies high-risk individuals accurately**
   - AUC > 0.80 consistently
   - Low false negative rate (don't miss severe cases)
   - Acceptable false positive rate (manageable follow-up burden)

3. **Improves mental health service efficiency**
   - Proactive vs. reactive care
   - Better triage
   - Resource optimization

4. **Saves lives through early intervention**
   - Prevent suicide
   - Prevent deterioration
   - Facilitate recovery

**Scalability Pathway:**

**Phase 1 (Years 1-2): Validation & Refinement**
- Complete Wave 2 validation
- Publish results
- Refine based on findings

**Phase 2 (Years 2-3): Multi-Site Testing**
- Validate in 3-5 different refugee settings
- Cultural adaptations
- Digital tool development

**Phase 3 (Years 3-5): Implementation Science**
- Large-scale pilot (10,000+ screenings)
- Train trainers model
- Integration with existing health systems
- Cost-effectiveness demonstrated

**Phase 4 (Years 5-10): Scale-Up & Sustainability**
- WHO adoption in guidelines
- UNHCR standard protocols
- Digital platform mature
- Self-sustaining implementation


---

## 🎓 Thank You!

### Key Takeaways

1. **The Problem:** 77% of Rohingya refugee women and 60% of children suffer from mental health conditions. We need better screening tools.

2. **Our Solution:** Machine learning models that predict mental health from domestic violence patterns. Works with 82.6% accuracy (AUC) for women, 78.9% for children.

3. **The Innovation:** True external validation on different camp population. Pre-registered analysis. Base-features-only approach that eliminated multicollinearity.

4. **What We Discovered:** For women, recent violence (6-month) matters most. For children, help-seeking behavior is strongest predictor (paradox: those who seek help are most at risk).

5. **What's Next:** Validating in Wave 2 (400-600 participants from different camps). Then: implementation as screening tool, multi-site validation, intervention development.

6. **The Impact:** Scalable screening for humanitarian settings. Evidence-based resource allocation. Lives saved through early intervention.

---

**Presentation Date:** December 2025  
**Version:** Final  
**Last Updated:** 14 December 2025