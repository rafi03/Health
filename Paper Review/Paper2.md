# Comprehensive Overview: Rwanda Mental Health ML Study

## **Paper Summary**

This paper applies machine learning to predict mental health outcomes among Rwandan youth (ages 15-24, n=5,221) using data from the 2018 Rwanda Mental Health Survey. It's a strong reference for your Rohingya research.

---

## **Key Findings**

### **Best Model Performance:**
- **Random Forest outperformed all models:**
  - 88.8% accuracy for mental health vulnerability prediction
  - 75% accuracy for comorbidity prediction (single vs. multiple disorders)
  - AUC: 83.59%

### **Top Risk Factors Identified:**
1. **Traumatic experiences** (highest importance)
2. **Violence exposure** 
3. **Heavy drinking**
4. **Family history of mental illness**
5. Being female and young adult status

### **Mental Health Prevalence:**
- 14.48% of youth had at least one mental disorder
- Most common: Major Depression (6.65%), Panic Disorder (5.94%), OCD (2.57%), PTSD (1.99%)
- 67% had single disorder, 20% had two, 13% had 3+ (comorbidity)

---

## **How This Aligns with YOUR Research**

### **🎯 Direct Alignments:**

| **Aspect** | **Rwanda Paper** | **Your Rohingya Research** |
|------------|------------------|----------------------------|
| **Population** | Trauma-exposed youth (genocide survivors) | Trauma-exposed refugees (women & children) |
| **Approach** | Cross-sectional survey + ML | Cross-sectional survey + ML |
| **Mental Health Focus** | Depression, Anxiety, PTSD | Depression (PHQ-9), Anxiety (GAD-7), PTSD (PCL-5) |
| **Risk Factors** | Violence, trauma, social factors | **Domestic violence (detailed)**, trauma, social factors |
| **Publication Goal** | Q1 journal (Scientific Reports) | Q1 journal |
| **Context** | Low-resource, vulnerable population | Low-resource, displaced population |

### **✅ Why This Paper is HIGHLY Relevant:**

1. **Same vulnerable population context**: Both studies focus on trauma-exposed populations in developing countries
2. **Same ML methodology**: You can replicate their model comparison approach
3. **Similar mental health constructs**: Depression, anxiety, PTSD are core to both studies
4. **Violence as key predictor**: Their finding that violence is a top predictor directly validates your domestic violence data collection
5. **Successfully published in Q1 journal**: Provides a template for structure and argumentation

---

## **What You Can Learn & Apply**

### **1. Methodological Framework (Copy This):**

```
Your Research Pipeline:
┌─────────────────────────────────────────┐
│ 1. Data Preprocessing                    │
│    - Handle missing data                 │
│    - Encode categorical variables        │
│    - Create binary outcomes from PHQ-9,  │
│      GAD-7, PCL-5 scores                │
└─────────────────────────────────────────┘
           ↓
┌─────────────────────────────────────────┐
│ 2. Feature Selection                     │
│    - Demographic variables               │
│    - Domestic violence variables         │
│    - Use correlation/filtering methods   │
└─────────────────────────────────────────┘
           ↓
┌─────────────────────────────────────────┐
│ 3. Train Multiple ML Models              │
│    - Logistic Regression (baseline)      │
│    - Random Forest                       │
│    - Gradient Boosting (XGBoost)        │
│    - SVM                                 │
└─────────────────────────────────────────┘
           ↓
┌─────────────────────────────────────────┐
│ 4. Use 70-30 Train-Test Split            │
│    + 10-fold Cross-Validation           │
└─────────────────────────────────────────┘
           ↓
┌─────────────────────────────────────────┐
│ 5. Evaluate with Multiple Metrics        │
│    - Accuracy                            │
│    - Precision, Recall, F1-Score        │
│    - AUC-ROC                            │
│    - Confusion Matrix                    │
└─────────────────────────────────────────┘
           ↓
┌─────────────────────────────────────────┐
│ 6. Feature Importance Analysis           │
│    - Identify top predictors             │
│    - Plot feature contributions          │
└─────────────────────────────────────────┘
```

### **2. Create Binary Outcomes from Your Scales:**

**From Rwanda paper approach, you should:**

- **PHQ-9**: Score ≥10 = Depression (binary: yes/no)
- **GAD-7**: Score ≥10 = Anxiety (binary: yes/no)  
- **PCL-5**: Score ≥33 = PTSD (binary: yes/no)
- **"Any mental health condition"**: If ANY of the above = 1, then positive

### **3. Model Comparison Table (Replicate This):**

```
Model Performance Comparison:
┌──────────────────┬───────────┬────────┬──────────┬──────────┐
│ Model            │ Accuracy  │ Recall │ Precision│ F1-Score │
├──────────────────┼───────────┼────────┼──────────┼──────────┤
│ Random Forest    │ 0.888     │ 0.888  │ 0.877    │ 0.873    │
│ Logistic Reg     │ 0.880     │ 0.880  │ 0.870    │ 0.857    │
│ Gradient Boost   │ 0.872     │ 0.872  │ 0.859    │ 0.844    │
│ SVM              │ 0.870     │ 0.870  │ 0.862    │ 0.835    │
└──────────────────┴───────────┴────────┴──────────┴──────────┘
```

You should create a similar table for your results.

### **4. Key Analyses to Perform:**

#### **A. Binary Classification (Primary Analysis):**
- **Outcome**: Any mental health condition (Depression OR Anxiety OR PTSD)
- **Predictors**: All demographic + domestic violence variables
- **Models**: Test 4 models like Rwanda paper
- **Expected**: Domestic violence variables will likely be top predictors

#### **B. Comorbidity Analysis (Secondary - High Impact!):**
- **Outcome Categories**:
  - No disorder
  - Single disorder (only depression OR anxiety OR PTSD)
  - Two disorders
  - Three disorders (all three)
- **This is what made the Rwanda paper stronger** - do this!

#### **C. Separate Models by Population:**
- **Women-specific model** (n=500)
- **Children-specific model** (n=500)
- Compare which risk factors differ between groups

#### **D. Violence-Specific Analysis (YOUR UNIQUE CONTRIBUTION):**
The Rwanda paper didn't have detailed domestic violence data. You do! This is your advantage:

```
Domestic Violence Deep Dive:
1. Compare mental health outcomes by:
   - Type of violence (physical, emotional, sexual, economic)
   - Perpetrator (husband, father, mother, in-laws)
   - Frequency (rarely to very often)
   - Help-seeking behavior

2. Create violence severity score:
   - Number of violence types experienced
   - Frequency × types interaction
   - Use this as predictor
```

---

## **Feature Engineering Ideas from the Paper**

### **Variables to Create:**

1. **Violence Severity Index**:
   ```python
   violence_severity = (number_of_violence_types × frequency_score) + 
                       (sexual_violence × 2)  # Weight sexual violence higher
   ```

2. **Comorbidity Score**: Sum of positive screens (0-3)

3. **Social Support Index**: 
   - Has prosocial group affiliation
   - Sought help for violence
   - Family support indicators

4. **Trauma Exposure Cumulative Score**:
   - Duration in camp
   - Violence exposure
   - Witnessed violence

---

## **Bivariate Analysis (Do This First)**

The Rwanda paper did chi-square tests for all variables. You should create a similar table:

```
Association with Mental Health (p < 0.05):
┌─────────────────────────┬────────────────┬──────────┐
│ Variable                 │ % with MH issue│ p-value  │
├─────────────────────────┼────────────────┼──────────┤
│ Physical violence: Yes   │ 45.2%          │ < 0.001  │
│ Physical violence: No    │ 12.3%          │          │
│ Sought help: Yes         │ 38.1%          │ < 0.001  │
│ Sought help: No          │ 28.7%          │          │
└─────────────────────────┴────────────────┴──────────┘
```

This will be Table 1 in your paper.