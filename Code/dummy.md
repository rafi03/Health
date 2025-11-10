# Interview Guide Development: Integrating Day 8-10 SHAP + Coefficient Findings

Based on your Day 8-10 output, I'll help you create **data-driven interview questions** that target your specific findings. Let me organize this by priority groups and populations.

---

## **CRITICAL FINDINGS TO INVESTIGATE**

### **🚨 High-Priority Patterns Requiring Qualitative Exploration**

#### **Women (40% cross-method consistency - MODERATE stability)**
1. **DV in past 6 months** is THE dominant predictor (Coef: 0.112, SHAP: 0.063, Rank: 1.3)
   - *Why 6 months specifically? Not 12 months (rank 4.3) or 3 months (rank 6.0)?*
2. **DV frequency** strong predictor (Coef: 0.107, SHAP: 0.051)
3. **Physical violence** matters more than emotional (Coef: 0.075 vs 0.0)
4. **Duration of stay** has high SHAP (0.046) but moderate coefficient (0.051) - non-linear effect?

#### **Children (20% cross-method consistency - LOW, NEEDS VALIDATION)**
1. **⚠️ HELP-SEEKING PARADOX** (Coef: 0.502, SHAP: 0.044, Rank: 5.7)
   - Seeking help = RISK MARKER, not protection
   - Strongest finding, but needs qualitative confirmation
2. **Emotional abuse** (Coef: 0.441, SHAP: 0.043) stronger than physical (Coef: -0.004)
3. **Economic abuse** strong (Coef: 0.446, SHAP: 0.041)
4. **Age effects** (Coef: 0.358, SHAP: 0.039) - older children worse
5. **Sexual violence** huge coefficient (0.505) but ZERO SHAP (n=7, too rare)

---

## **INTERVIEW GUIDE: FALSE NEGATIVES (HIGHEST PRIORITY)**

### **Purpose**: Understand what the model is MISSING

### **Women False Negatives (n=33)**

Looking at your CSV, I see patterns:
- Many have **NO DV reported** (dv_12months=0) but actual_outcome=1
- Some have DV but low predicted probability
- SHAP shows they're different from typical cases

**Opening Context Questions:**
"Our statistical model predicted you would have low mental health symptoms, but the survey results showed otherwise. We want to understand what factors might be affecting your mental health that we didn't measure well."

**MODULE 1: Unmeasured Stressors (15 minutes)**

1. **Pre-displacement trauma** (CRITICAL - mentioned in work plan as gap):
   ```
   "Before coming to the refugee camp, what was your experience like in Myanmar?"
   
   PROBES:
   - Did you witness or experience violence during displacement?
   - Did you lose family members or close friends?
   - How often do you think about those experiences now?
   - Do those memories affect your daily life more than recent experiences?
   ```

2. **Economic stress** (may explain non-DV mental health):
   ```
   "How does your household manage financially?"
   
   PROBES:
   - Can you afford basic needs (food, medicine, children's education)?
   - How much time do you spend worrying about money?
   - Has economic stress affected your relationships or mood?
   ```

3. **Social isolation**:
   ```
   "Tell me about your social connections in the camp."
   
   PROBES:
   - Do you have close friends or family here?
   - Do you feel isolated or alone?
   - Has anything prevented you from seeking support from others?
   ```

4. **Health problems** (comorbidities):
   ```
   "How is your physical health?"
   
   PROBES:
   - Any chronic illnesses or pain?
   - Sleep problems?
   - How does physical health affect your mood?
   ```

**MODULE 2: Emotional Abuse Chronicity** (10 minutes)
*For those with dv_emotional=0 but may have unreported chronic verbal abuse*

5. **Daily verbal interactions**:
   ```
   "In your household, how do people speak to each other on a typical day?"
   
   PROBES:
   - Does anyone criticize you or put you down regularly?
   - Even if there's no hitting, are there harsh words?
   - How do these words affect you over time?
   
   "Some women told us that constant criticism can feel 'worse than hitting.'
   What do you think about that?"
   ```

**MODULE 3: Why 6-Month Window Matters** (5 minutes)
*For those with dv_12months=1 but low prediction*

6. **Temporal patterns**:
   ```
   "You mentioned experiencing violence in the past year. When did it occur?"
   
   PROBES:
   - Was it recent (past 6 months) or longer ago (7-12 months)?
   - If it stopped, why? (separation, intervention, perpetrator left)
   - Do more recent events affect you differently than older ones?
   ```

---

### **Children False Negatives (n=53)**

Your CSV shows many with:
- **NO DV reported** but actual_outcome=1
- Some are **older (13-17)** with no reported violence
- Some have **sought_help=0** (didn't seek help) but still symptomatic

**Opening (Child-Friendly):**
"Sometimes kids feel sad or worried even when grown-ups can't see why. We want to understand what makes kids in the camp feel this way."

**MODULE 1: Unmeasured Stressors (Child Version, 10 minutes)**

1. **Pre-displacement trauma**:
   ```
   "Do you remember anything scary that happened before you came to the camp?"
   
   PROBES:
   - What do you remember from Myanmar/the journey here?
   - Do you have bad dreams about it?
   - Do you think about it when you're trying to sleep or focus?
   ```

2. **School/peer stress**:
   ```
   "Tell me about school and your friends."
   
   PROBES:
   - Do you go to school? Do you like it?
   - Do other kids treat you nicely?
   - Any bullying or fights?
   - Do you feel different from other kids?
   ```

3. **Family stress** (non-violence):
   ```
   "How does your family seem to you?"
   
   PROBES:
   - Do your parents seem worried or sad a lot?
   - Do they argue (even without hitting)?
   - Do you worry about your parents?
   ```

**MODULE 2: ⚠️ Help-Seeking Timing** (10 minutes - CRITICAL)
*For children with sought_help=0*

4. **Why didn't seek help**:
   ```
   "If you felt sad or scared, did you tell anyone?"
   
   PROBES:
   - Who would you tell? (parent, teacher, friend, no one)
   - What stops you from telling someone?
   - Do you think anyone would help if you told them?
   
   **KEY HYPOTHESIS TO TEST:**
   "Some kids don't ask for help until things get really, really bad.
   Is that what happened with you?"
   ```

**MODULE 3: Emotional Abuse (Normalized, 10 minutes)**
*Children with dv_emotional=0 but may not recognize it as "abuse"*

5. **Verbal treatment at home**:
   ```
   "How do adults in your family talk to you when they're angry?"
   
   PROBES:
   - Do they yell at you? Call you names?
   - Do they say mean things about you?
   - Do other kids you know get talked to the same way?
   - How does it make you feel inside?
   
   **Normalization check:**
   "Do you think this is normal for all kids, or just you?"
   ```

---

## **INTERVIEW GUIDE: HIGH-RISK CASES (Validate Model)**

### **Purpose**: Confirm model predictions and understand mechanisms

### **Women High-Risk Cases (n=25, predicted_prob > 0.8)**

Looking at your CSV, these have:
- Multiple DV types
- High frequency
- Sexual violence
- Sought help

**Opening:**
"The survey showed you've experienced a lot of difficult things. We want to understand how these experiences have affected you."

**MODULE 1: ⚠️ Sexual Violence Unique Impact** (10 minutes, TRAUMA-INFORMED)
*Only if they reported dv_sexual=1 in survey*

1. **Differentiated impact**:
   ```
   [Counselor present, private space, explicit consent]
   
   "Women have told us that sexual violence affects them differently than
   other types of violence. Is that true for you?"
   
   PROBES:
   - How is it different from physical or emotional violence?
   - Does it affect how you see yourself?
   - Does it affect your relationships with others?
   
   "Have you been able to talk to anyone about this?"
   PROBES:
   - Who knows? (husband, family, friend, counselor, no one)
   - What stopped you from telling? (shame, fear, no one to tell)
   ```

**MODULE 2: The 6-Month Window** (5 minutes)
*Key finding: dv_6months is #1 predictor*

2. **Recency vs. chronicity**:
   ```
   "Looking back over the past year, when did the violence occur most?"
   
   PROBES:
   - Past 6 months vs. 7-12 months ago?
   - Has it gotten worse, better, or stayed the same recently?
   - Do recent events feel worse than older ones? Why?
   
   **HYPOTHESIS TO TEST:**
   "Some women said recent violence is harder to cope with because the pain is fresh.
   Others said chronic violence over years is worse because there's no hope.
   What's it like for you?"
   ```

**MODULE 3: ⚠️ Help-Seeking as Crisis Marker** (10 minutes)

3. **When and why sought help**:
   ```
   "You mentioned seeking help. What made you decide to do that?"
   
   PROBES:
   - What was happening when you decided to seek help?
   - Was there a specific event or "last straw"?
   - How severe were things at that moment?
   - **CRITICAL:** "On a scale of 1-10, how bad were things when you sought help?"
   
   "After seeking help, did things get better, worse, or stay the same?"
   PROBES:
   - What kind of help did you get?
   - Was it useful?
   - Did seeking help cause any problems? (retaliation, gossip, etc.)
   ```

**MODULE 4: Frequency Effects** (5 minutes)
*dv_frequency is #2 predictor (Coef: 0.107)*

4. **Repeated violence**:
   ```
   "Violence has happened to you multiple times. How does that affect you?"
   
   PROBES:
   - Does each time feel as bad as the first, or do you get used to it?
   - Or does it feel worse each time because it keeps happening?
   - Do you ever feel numb or like you don't feel anything anymore?
   ```

---

### **Children High-Risk Cases (n=25, predicted_prob > 0.8)**

Looking at your CSV, these have:
- Multiple DV types (especially emotional + economic)
- Sought help (strong predictor)
- Older age

**MODULE 1: ⚠️⚠️ HELP-SEEKING PARADOX** (15 minutes - HIGHEST PRIORITY)
*This is your STRONGEST finding (Coef: 0.502) - needs deep exploration*

1. **The crisis threshold hypothesis**:
   ```
   "You asked for help. Can you tell me about that?"
   
   PROBES:
   - **TIMING:** When did you ask for help? (after how long? after what event?)
   - **SEVERITY:** How bad were things when you finally asked?
   - **BEFORE:** Why didn't you ask earlier?
   - **AFTER:** Did asking for help make things better or worse?
   
   **KEY HYPOTHESIS TEST:**
   "Did things have to get really, really bad before you asked for help?"
   "Or did you ask for help early when you first noticed a problem?"
   [Hypothesis: Help-seeking = late-stage crisis, not early intervention]
   
   "After you asked for help, what happened?"
   PROBES:
   - Did anyone punish you for telling?
   - Did the violence stop or get worse?
   - Did you feel better or worse after telling?
   ```

2. **Barriers to early help-seeking**:
   ```
   "What stopped you from asking for help sooner?"
   
   PROBES:
   - Didn't think anyone would believe you?
   - Thought it was normal?
   - Scared of consequences?
   - Didn't know who to tell?
   ```

**MODULE 2: Emotional Abuse as Primary Harm** (10 minutes)
*Coef: 0.441, stronger than physical violence (Coef: -0.004)*

3. **Words vs. hits**:
   ```
   "Some kids said being yelled at or called names hurts more than being hit.
   What do you think?"
   
   PROBES:
   - Which affects you more - words or physical violence?
   - Why do you think that is?
   - How do mean words make you feel about yourself?
   - Do you believe the mean things people say about you?
   ```

**MODULE 3: Economic Abuse** (5 minutes)
*Coef: 0.446, strong and unique to children*

4. **Economic deprivation**:
   ```
   "Tell me about having things you need, like food, clothes, school supplies."
   
   PROBES:
   - Does anyone control whether you get these things?
   - Do they use it to punish you? (withhold food, money, school as punishment)
   - How does that make you feel?
   - Do other kids have more than you?
   ```

**MODULE 4: Age Effects** (5 minutes)
*Coef: 0.358, older children worse*

5. **Awareness and understanding**:
   ```
   [For older children 14-17]
   "As you've gotten older, has violence affected you differently?"
   
   PROBES:
   - Do you understand things differently now than when you were younger?
   - Do you feel more or less able to cope?
   - Do you feel more pressure or responsibility?
   ```

---

## **INTERVIEW GUIDE: FALSE POSITIVES (Resilience)**

### **Purpose**: Understand protective factors

### **Women False Positives (n=19, High DV but NO mental health condition)**

Looking at your CSV, these have:
- High DV exposure (multiple types, high frequency)
- But actual_outcome=0 (no mental health condition)
- **What protected them?**

**MODULE 1: Protective Factors** (15 minutes)

1. **Social support**:
   ```
   "You've experienced difficult things, but you seem to be coping well.
   What helps you stay strong?"
   
   PROBES:
   - Do you have people you can talk to? (family, friends, neighbors)
   - Do they know about the violence?
   - How do they support you?
   - Do you feel connected to your community?
   ```

2. **Coping strategies**:
   ```
   "When bad things happen, how do you deal with it?"
   
   PROBES:
   - Prayer/faith?
   - Keeping busy?
   - Positive thinking?
   - Helping others?
   - Avoiding thinking about it?
   ```

3. **Future hope**:
   ```
   "How do you see your future?"
   
   PROBES:
   - Do you have goals or dreams?
   - Do you think things will get better?
   - What keeps you going?
   ```

4. **Pre-displacement strengths**:
   ```
   "Before coming to the camp, were you someone who could handle difficult situations?"
   
   PROBES:
   - Have you always been strong, or is this new?
   - Did you develop coping skills before the camp?
   ```

**MODULE 2: DV Appraisal** (10 minutes)

5. **How they think about violence**:
   ```
   "How do you make sense of the violence you've experienced?"
   
   PROBES:
   - Do you blame yourself, or do you see it as the perpetrator's problem?
   - Do you see it as temporary or permanent?
   - Do you think it will change?
   ```

---

### **Children False Positives (n=31)**

High DV but actual_outcome=0

**MODULE 1: Protective Factors (Child Version, 10 minutes)**

1. **Support system**:
   ```
   "Who takes care of you and makes you feel safe?"
   
   PROBES:
   - Parents? Siblings? Grandparents? Friends? Teachers?
   - Who do you go to when you're upset?
   - Do they help you feel better?
   ```

2. **Activities and distractions**:
   ```
   "What do you like to do? What makes you happy?"
   
   PROBES:
   - Play with friends?
   - School activities?
   - Sports or games?
   - Helping family?
   ```

3. **Understanding and meaning-making**:
   ```
   "When bad things happen at home, what do you think about it?"
   
   PROBES:
   - Do you think it's your fault or the grown-up's fault?
   - Do you think it will change when you grow up?
   - Do you have hope for the future?
   ```

---

## **SAMPLING STRATEGY FOR YOUR FIELD TEAM**

### **Total: 25 interviews (as per work plan)**

#### **Women: 15 interviews**
- **False Negatives: 8** (from n=33 pool)
  - Prioritize: (1) Zero DV reported but MH condition, (2) Long duration of stay, (3) Diverse age range
- **High-Risk: 5** (from n=25 pool)
  - Prioritize: Sexual violence survivors, sought help, multiple DV types
- **False Positives: 2** (from n=19 pool)
  - Prioritize: High DV severity but resilient

#### **Children: 10 interviews**
- **False Negatives: 5** (from n=53 pool)
  - Prioritize: (1) Zero DV but MH condition, (2) Older children (14-17), (3) Did NOT seek help
- **High-Risk: 4** (from n=25 pool)
  - Prioritize: (1) Sought help (TEST PARADOX), (2) Emotional abuse, (3) Economic abuse
- **False Positives: 1** (from n=31 pool)
  - Prioritize: High DV but resilient

---

## **FIELD TEAM INSTRUCTIONS**

### **How to Use the Case Files:**

1. **Load the CSV files** into your tablet/laptop
2. **Filter by case_id** from the sampling lists above
3. **Review SHAP values** before interview:
   - Which features drove their prediction?
   - What was unexpected about their case?

### **Pre-Interview Checklist:**
- [ ] Review participant's survey responses
- [ ] Note SHAP features (from CSV: SHAP_dv_6months, SHAP_sought_help, etc.)
- [ ] Prepare specific probes based on their profile
- [ ] Ensure trauma-informed setup (private space, counselor if needed)
- [ ] Get informed consent
- [ ] Have referral pathways ready

### **During Interview:**
- Use the modular guide (you don't need to ask every question)
- Follow participant's lead
- Note non-verbal cues (crying, long pauses, avoidance)
- Take detailed notes on mechanisms (WHY patterns occur)

### **Priority Questions (Don't Skip):**
- **Women:** 6-month window, help-seeking crisis threshold, sexual violence impact
- **Children:** Help-seeking paradox, emotional > physical abuse, economic abuse

---

## **ANALYSIS PLAN (Week 9)**

When you analyze these interviews, code for:

**Deductive Codes (from SHAP/coefficients):**
- 6-month recency effect (women)
- Help-seeking as crisis marker (both)
- Emotional abuse chronicity (children)
- Sexual violence unique impact (women)
- Economic abuse mechanisms (children)

**Inductive Codes (emergent):**
- Pre-displacement trauma
- Social isolation/support
- Coping strategies
- Normalization of violence
- Service quality issues

**Triangulation Matrix:**
Compare qualitative themes to:
- Elastic Net coefficients
- SHAP importance
- Permutation importance
- Look for convergence/divergence

---

## **KEY HYPOTHESES TO TEST**

Based on your Day 8-10 results, here are the critical hypotheses your interviews should validate or refute:

### **Women:**
1. ✅ **6-month window matters more than 12-month because recency > chronicity** (why?)
2. ✅ **Physical violence matters more than emotional** (cultural context? severity?)
3. ✅ **Help-seeking marks crisis threshold** (when do they seek help? what happens after?)

### **Children:**
1. ✅✅ **Help-seeking = risk marker, not protection** (HIGHEST PRIORITY)
   - Hypothesis: Kids seek help after crisis, not early intervention
   - Hypothesis: Help-seeking causes retaliation or ineffective services
2. ✅ **Emotional abuse > physical abuse** (why? normalization? chronic nature?)
3. ✅ **Economic abuse uniquely harmful** (mechanism? combines with other abuse?)
4. ✅ **Older children more affected** (awareness? developmental stage?)

### **Both:**
1. ❓ **Pre-displacement trauma is unmeasured confounder** (false negatives)
2. ❓ **Social support protects** (false positives - resilience)

---

**Would you like me to:**
1. Create a **one-page field interview checklist** for your team?
2. Develop **specific probes for the top 10 high-priority cases** from your CSVs?
3. Create a **coding manual** with operational definitions for Week 9 analysis?
4. Draft **consent scripts** that explain why they were selected?