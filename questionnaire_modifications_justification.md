# QUESTIONNAIRE MODIFICATIONS - DETAILED JUSTIFICATION
---

## **EXECUTIVE SUMMARY**

Our ML models achieved good performance (AUC 0.78-0.88) but revealed critical gaps. The modifications below address specific weaknesses identified through SHAP analysis, false negative examination, and cross-method validation.

---

## **SECTION 1: CRITICAL ADDITIONS BASED ON ML FINDINGS**

### **1.1 PRE-DISPLACEMENT TRAUMA ASSESSMENT**
**Why Critical**: This is likely our biggest unmeasured confounder

**ML Evidence**:
- False negatives (33 women, 53 children) have mental health conditions our model missed
- SHAP analysis shows `duration_stay_months` important but doesn't capture trauma history
- Qualitative hypothesis: Myanmar experiences independently affect current mental health

**New Questions to Add**:
```
=== Pre-Displacement Experiences Section ===
[ADD BEFORE PHQ-9 SECTION]

Q1. Before coming to Bangladesh, did you or your family experience any of the following in Myanmar? 
[MULTIPLE SELECTION - Read all options]
□ Witnessed killing of community members
□ Family members killed or disappeared  
□ Home or property destroyed
□ Forced labor/portering
□ Arbitrary detention
□ Torture or severe beatings
□ Sexual violence (don't need details)
□ Forced displacement multiple times
□ Denied medical care for emergencies
□ Children prevented from school
□ None of these
□ Prefer not to answer

Q2. How much do memories or experiences from Myanmar affect your current daily life?
○ Not at all (0)
○ A little bit (1)
○ Moderately (2)
○ Quite a bit (3)
○ Extremely (4)

Q3. In the past month, how often have you had unwanted memories or nightmares specifically about events in Myanmar?
○ Never (0)
○ Once or twice (1)
○ Weekly (2)
○ Several times a week (3)
○ Daily or almost daily (4)

Q4. Do you avoid talking or thinking about what happened in Myanmar?
○ Never (0)
○ Rarely (1)
○ Sometimes (2)
○ Often (3)
○ Always (4)
```

**How This Improves Model**:
- Creates "pre_displacement_trauma_score" (0-20 scale)
- Allows separation of Myanmar vs. camp-based trauma effects
- May explain why some with low DV still have high mental health problems

---

### **1.2 TEMPORAL VIOLENCE ASSESSMENT FOR WAVE 1 RETURNS**
**Why Critical**: Longitudinal analysis requires clean temporal separation

**ML Evidence**:
- Current model uses overlapping timeframes (12mo, 6mo, 3mo all include same events)
- Need clean "since last interview" data for causal inference
- SHAP shows `dv_6months` most important - need to understand recency better

**New Questions for Wave 1 Returnees**:
```
[ONLY ASK IF PARTICIPANT WAS IN WAVE 1]

Q5. Our records show we interviewed you approximately 2 months ago. Since that last interview, have you experienced any form of domestic violence?
○ Yes
○ No
○ Don't remember last interview [PROBE: "Around [specific month]"]

[IF YES]
Q6. Since our last interview, which types of domestic violence have you experienced?
□ Physical violence (hitting, beating, pushing)
□ Emotional/psychological (insults, threats, humiliation)
□ Sexual violence (forced sexual acts)
□ Economic violence (taking money, preventing work)

Q7. Since our last interview, approximately how many times did this occur?
○ Once
○ 2-3 times
○ 4-5 times  
○ More than 5 times
○ Ongoing/daily

Q8. Is this more, less, or about the same as before our last interview?
○ Much less than before
○ Somewhat less
○ About the same
○ Somewhat more
○ Much more than before
```

**How This Improves Model**:
- Creates clean "new_exposure" variable for longitudinal analysis
- Enables trajectory modeling (improving, stable, worsening)
- Reduces recall bias through shorter timeframe

---

### **1.3 HELP-SEEKING PATHWAYS & EFFECTIVENESS**
**Why Critical**: Help-seeking paradoxically associated with worse outcomes

**ML Evidence**:
- `sought_help` coefficient positive (0.044 women, 0.502 children) - opposite of expected
- SHAP values confirm help-seeking associated with worse mental health
- Hypothesis: Help-seeking is severity marker, not protective factor

**New Questions to Add**:
```
[IF SOUGHT HELP = YES]

Q9. When you sought help for domestic violence, who did you approach FIRST?
○ Husband/partner (for negotiation)
○ Own family members
○ In-laws/husband's family
○ Community elders/majhi
○ Religious leaders
○ NGO/health workers
○ Camp authorities (CiC)
○ Police/legal services
○ Friends/neighbors

Q10. What made you decide to seek help at that specific time?
○ Violence became life-threatening
○ Children were affected/witnessed
○ Injuries needed medical care
○ Could no longer tolerate
○ Someone else reported for me
○ Learned about available services
○ Other: ___________

Q11. How helpful was the support you received?
○ Made things much worse
○ Made things somewhat worse  
○ No change
○ Somewhat helpful
○ Very helpful

Q12. Are you still receiving support/follow-up?
○ Yes, regularly
○ Yes, occasionally
○ No, but I need it
○ No, and I don't need it

[IF SOUGHT HELP = NO]

Q13. What is the MAIN reason you haven't sought help? [SELECT ONE]
○ Problem not serious enough
○ Can handle myself
○ Fear of making it worse
○ Shame/what people would say
○ Don't know where to go
○ Services too far/difficult
○ Don't trust services
○ No point/won't help
```

**How This Improves Model**:
- Distinguishes crisis-driven vs. preventive help-seeking
- Measures help effectiveness (mediator variable)
- Identifies high-risk non-help-seekers for outreach

---

### **1.4 CHRONIC STRESS & DAILY STRESSORS**
**Why Critical**: Current model focuses on violence but misses chronic stress

**ML Evidence**:
- `Household Size` important in SHAP (overcrowding stress?)
- `duration_stay_months` important but unclear mechanism
- May explain some false negatives with high mental health issues

**New Questions to Add**:
```
=== Daily Life Stressors Section ===
[ADD AFTER DOMESTIC VIOLENCE SECTION]

In the past month, how often have you experienced:

Q14. Not enough food for your family?
○ Never (0)
○ Rarely (1)
○ Sometimes (2)
○ Often (3)
○ Always (4)

Q15. Felt unsafe in your current shelter/block?
○ Never (0)
○ Rarely (1)
○ Sometimes (2)
○ Often (3)
○ Always (4)

Q16. Worried you might be forced to return to Myanmar?
○ Never (0)
○ Rarely (1)
○ Sometimes (2)
○ Often (3)
○ Always (4)

Q17. Unable to access needed healthcare?
○ Never (0)
○ Rarely (1)
○ Sometimes (2)
○ Often (3)
○ Always (4)

Q18. Conflicts with neighbors or other camp residents?
○ Never (0)
○ Rarely (1)
○ Sometimes (2)
○ Often (3)
○ Always (4)
```

**How This Improves Model**:
- Creates "chronic_stress_score" (0-20)
- May explain variance beyond domestic violence
- Identifies modifiable camp-level factors

---

## **SECTION 2: MODIFICATIONS TO EXISTING QUESTIONS**

### **2.1 Sexual Violence - Indirect Assessment**
**Current Problem**: Only 9% women, 2.3% children reported - likely severe underreporting

**ML Evidence**:
- Sexual violence has huge effect when reported (β=0.505 children)
- But low prevalence limits model power
- Qualitative hypothesis: Shame prevents disclosure

**REPLACE** current question:
```
OLD: "Have you experienced sexual violence?"

NEW: "Some sensitive issues affect women's wellbeing. Without any details:
- Has anyone forced you into unwanted intimate acts? 
  ○ Yes ○ No ○ Prefer not to answer
  
- Do you know other women who have experienced this?
  ○ None ○ A few ○ Many ○ Prefer not to answer
  
- What prevents women from reporting such experiences? [SELECT ALL]
  □ Fear of divorce/abandonment
  □ Family honor/shame
  □ Fear of violence from perpetrator
  □ Community judgment
  □ Nothing will be done anyway
  □ Don't know where to report
  □ Other: _______"
```

**Why This Helps**:
- Reduces direct disclosure pressure
- Network question estimates true prevalence
- Barriers inform intervention design

---

### **2.2 Violence Frequency - More Granular**
**Current Problem**: Frequency crucial but current scale too broad

**ML Evidence**:
- `dv_frequency` top-2 importance across methods
- Chronic exposure worse than severe single incidents
- Need to distinguish daily from weekly from monthly

**MODIFY** frequency options:
```
OLD: 
○ None
○ Rarely (1-2 times)
○ Sometimes (3-5 times)
○ Often (6-10 times)
○ Very often (more than 10)

NEW:
○ Never (0)
○ Once ever (1)
○ Few times per year (2)
○ Monthly (3)
○ Weekly (4)
○ Few times per week (5)
○ Daily or almost daily (6)
```

**Why This Helps**:
- Better captures chronicity
- More variance for model discrimination

---

### **2.3 Perpetrator Specification**
**Current Problem**: Multiple perpetrators conflated

**ML Evidence**:
- Need clearer perpetrator-specific patterns

**ADD** follow-up:
```
[IF MULTIPLE PERPETRATORS SELECTED]

Q19. Who is the MAIN person causing violence?
[Select only one - most frequent/severe]

Q20. Is this person:
○ Living in same shelter
○ Same block but different shelter
○ Different block/camp
○ Comes from outside camp

Q21. Can you avoid this person?
○ No, must interact daily
○ Sometimes can avoid
○ Usually can avoid
○ Have successfully avoided recently
```

**Why This Helps**:
- Identifies unavoidable vs. avoidable exposure
- Informs safety planning
- May explain help-seeking patterns

---

## **SECTION 3: VALIDATION QUESTIONS**

### **3.1 Model Prediction Validation**
**Purpose**: Test if our risk scores align with self-perception

**Add at END of survey**:
```
Q22. Compared to other women/families in the camp, would you say your stress level is:
○ Much lower
○ Somewhat lower
○ About average
○ Somewhat higher
○ Much higher

Q23. If support services had limited space, should your family be prioritized?
○ No, others need more
○ Maybe
○ Yes, we need help
○ Urgently need help
```

**Why This Helps**:
- Validates model against self-assessment
- Identifies perception-reality gaps
- May explain help-seeking behavior

---

## **SECTION 4: QUESTIONS TO KEEP AS-IS**

### **DO NOT MODIFY**:
1. **PHQ-9** - Validated scale, don't change
2. **GAD-7** - Validated scale, don't change  
3. **PCL-5** - Validated scale, don't change
4. **Basic demographics** - Need consistency with Wave 1
