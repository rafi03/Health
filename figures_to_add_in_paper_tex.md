# Final Manuscript Review and Recommendations

## Figures: What You Need to Create

### Already Generated (From Analysis Pipeline):
1. ✅ Mental health prevalence - `figure2_mental_health_prevalence.png`
2. ✅ DV types prevalence - `figure1_dv_types_prevalence.png`  
3. ✅ ROC comparison - `roc_comparison.png`
4. ✅ Calibration curves - `calibration_curves.png`
5. ✅ AUC enhancement - `auc_comparison.png`
6. ✅ SHAP women - `shap_summary_women.png`
7. ✅ SHAP children - `shap_summary_children.png`

### Need to Create (3 New Figures):

#### **Figure 1: Study Design Flowchart**
**Purpose:** Show temporal sequence and prevent reviewer confusion about design adaptation

**Elements to include:**
```
ORIGINAL PLAN (crossed out/grayed)
    Wave 1 (n=609) ──2 months──> Same participants

ACTUAL DESIGN (bold/colored)
    Wave 1                    Wave 2
    (Aug-Sep 2025)           (Dec 2025)
    n=609                    n=311
    Camp blocks A,B,C        Camp blocks D,E,F
         |                        |
         v                        v
    Model Development      External Validation
         |
         v
    MODEL LOCKING
    (Nov 22, 2025)
    ⚠️ BEFORE Wave 2
         |
         v
    Qualitative Interviews (n=22)
    Stratified by prediction accuracy
```

**Design specs:**
- Use flowchart shapes (rectangles for cohorts, diamond for decision point)
- Color code: Blue=Wave 1, Green=Model locking, Orange=Wave 2, Purple=Qualitative
- Show participant flow: 609→(80/20)→Train/Test→Lock→Apply to 311
- Include dates prominently
- Add note: "Ensures true prospective validation"

---

#### **Figure 9: Mixed-Methods Integration Diagram**
**Purpose:** Visually demonstrate how qualitative explains quantitative

**Layout:** Hub-and-spoke or matrix design

**Structure:**
```
          QUANTITATIVE FINDINGS
                  ↓
         ┌────────┴────────┐
         ↓                 ↓
    CONVERGENCE      EXPLANATION
         ↓                 ↓
         └────────┬────────┘
                  ↓
          QUALITATIVE THEMES
```

**Specific mappings to show:**

| Quantitative Finding | → | Qualitative Theme | → | Integration Insight |
|---------------------|---|-------------------|---|-------------------|
| Sleep = strongest predictor (SHAP 1.457) | → | Theme 1: Bidirectional pathway | → | Mechanism confirmed |
| DV frequency > single event | → | Theme 2: Chronic fear | → | Impact pathway explained |
| Pre-displacement low importance | → | Theme 3: Current > past | → | Temporal salience confirmed |
| False negatives exist | → | Theme 4 & 6: Hidden risks | → | Measurement gaps identified |
| Religiosity protective | → | Theme 5: Coping | → | Resilience mechanism |

**Design specs:**
- Use connecting arrows showing information flow
- Include sample quotes in small text boxes
- Color code by convergence type (green=confirms, yellow=explains, red=contradicts)
- Add legend explaining relationship types

---

#### **Figure 10: Proposed Two-Stage Screening Protocol Flowchart**
**Purpose:** Practical implementation guide for health workers

**Flow structure:**
```
                    ALL WOMEN AT HEALTH FACILITY
                              ↓
                    ┌─────────────────────┐
                    │  STAGE 1: SLEEP     │
                    │  "How many hours    │
                    │   do you sleep?"    │
                    └─────────┬───────────┘
                              ↓
                    ≥5 hours? ←──┐ Yes → Routine care
                              ↓   │       (75% screened out)
                              No  │
                              ↓   │
                    ┌─────────────────────┐
                    │  STAGE 2: DV BRIEF  │
                    │  5 questions:       │
                    │  - 12mo exposure    │
                    │  - Frequency        │
                    │  - Physical/Emot.   │
                    │  - Help-seeking     │
                    └─────────┬───────────┘
                              ↓
                    ML Risk Score Calculated
                              ↓
                    ┌──────────┴──────────┐
                    ↓                     ↓
              High Risk              Low-Moderate Risk
              (Top 20%)              
                    ↓                     ↓
         ┌──────────────────┐    Psychoeducation +
         │  STAGE 3:        │    Safety planning
         │  COMPREHENSIVE   │    
         │  PHQ-9, GAD-7,   │
         │  PCL-5           │
         │  + Referral      │
         └──────────────────┘
```

**Design specs:**
- Use standard flowchart symbols (rectangles=process, diamonds=decision)
- Include percentages at each stage showing screening efficiency
- Color code by severity: Green (low risk) → Yellow (moderate) → Red (high)
- Include time estimates: Stage 1 (30 sec), Stage 2 (3 min), Stage 3 (15 min)
- Add note: "Reduces screening burden by 75% while maintaining sensitivity"


## Minor Refinements Needed

### 1. Verify All File Paths
Currently referenced files:
- `output/figures/figure2_mental_health_prevalence.png` ✅
- `output/figures/figure1_dv_types_prevalence.png` ✅
- `output/wave2_validation/figures/roc_comparison.png` ✅
- `output/wave2_validation/figures/calibration_curves.png` ✅
- `output/wave2_enhancement/figures/auc_comparison.png` ✅
- `output/wave2_validation/shap/shap_summary_women.png` ✅
- `output/wave2_validation/shap/shap_summary_children.png` ✅
- `output/figures/correlation_heatmap_women_base.png` (optional)
- `output/figures/correlation_heatmap_children_base.png` (optional)
