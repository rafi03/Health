# Image Placeholder Guide for Presentations

## Overview
This document lists all placeholder images used in the slide presentation and where to find the actual images from your analysis outputs.

## Image Categories and Locations

### 1. Data Visualizations (From Your Analysis)
These images already exist in your `output/figures/` directory:

| Placeholder Name | Actual File | Location |
|-----------------|-------------|----------|
| `figure2_mental_health_prevalence.png` | ✅ EXISTS | `output/figures/figure2_mental_health_prevalence.png` |
| `figure1_dv_types_prevalence.png` | ✅ EXISTS | `output/figures/figure1_dv_types_prevalence.png` |
| `figure3_dv_frequency_distribution.png` | ✅ EXISTS | `output/figures/figure3_dv_frequency_distribution.png` |
| `vif_comparison_base.png` | ✅ EXISTS | `output/figures/vif_comparison_base.png` |
| `correlation_heatmap_women_base.png` | ✅ EXISTS | `output/figures/correlation_heatmap_women_base.png` |
| `correlation_heatmap_children_base.png` | ✅ EXISTS | `output/figures/correlation_heatmap_children_base.png` |
| `roc_curves_women.png` | ✅ EXISTS | `output/figures/roc_curves_women.png` |
| `roc_curves_children.png` | ✅ EXISTS | `output/figures/roc_curves_children.png` |
| `model_performance_comparison.png` | ✅ EXISTS | `output/figures/model_performance_comparison.png` |
| `comprehensive_metrics_heatmap.png` | ✅ EXISTS | `output/figures/comprehensive_metrics_heatmap.png` |

### 2. Conceptual Diagrams (Need to Create)
These are placeholder images for concepts you'll need to create:

#### Study Design & Methodology

| Placeholder Name | Description | Suggested Content |
|-----------------|-------------|-------------------|
| `title_background.png` | Title slide background | Professional background with refugee camp or mental health theme |
| `crisis_stats.png` | Mental health crisis statistics | Infographic showing 77% women, 60% children burden |
| `problem_solution.png` | Current vs needed approach | Visual comparing 60-min assessment vs 15-min screening |
| `ml_concept.png` | Machine learning workflow | Simple diagram: Data → Training → Model → Prediction |
| `field_challenges.png` | Field reality challenges | Icons or photos showing survey fatigue, mobility, recall issues |
| `study_design.png` | Two-wave design diagram | Visual showing Wave 1 (development) and Wave 2 (validation) with geographic separation |
| `sample_characteristics.png` | Demographic infographic | Age, sample size, mental health burden visualization |

#### Technical Concepts

| Placeholder Name | Description | Suggested Content |
|-----------------|-------------|-------------------|
| `collinearity_problem.png` | Multicollinearity issue | Visual showing problem of composite features creating VIF = ∞ |
| `solution_base_features.png` | Clean features approach | Visual showing base features with no composites |
| `feature_categories.png` | 6 feature categories | Icon-based visual: temporal, types, frequency, perpetrator, help-seeking, demographics |
| `vif_bars.png` | VIF distributions | Bar chart showing VIF categories for women and children |
| `training_methodology.png` | Data split and CV | Diagram showing 80/20 split and 5-fold cross-validation process |
| `auc_explanation.png` | ROC curve explanation | Visual showing what AUC measures with example ROC curve |
| `sensitivity_specificity.png` | Trade-off visualization | 2×2 confusion matrix showing TP, FP, TN, FN |

#### Analysis & Results

| Placeholder Name | Description | Suggested Content |
|-----------------|-------------|-------------------|
| `women_top_features.png` | Women's top 5 features | Horizontal bar chart with importance scores |
| `children_top_features.png` | Children's top 5 features | Horizontal bar chart with importance scores |
| `population_comparison.png` | Women vs children comparison | Side-by-side comparison of risk profiles |
| `model_lock.png` | Model locking concept | Lock icon with documentation imagery |
| `validation_process.png` | Validation steps flowchart | Step-by-step diagram of validation analysis |
| `temporal_stability.png` | Wave 1 vs Wave 2 comparison | Comparison bars or correlation plot |
| `model_enhancement.png` | Before/after AUC comparison | Bar chart showing AUC with original vs enhanced features |

#### Impact & Vision

| Placeholder Name | Description | Suggested Content |
|-----------------|-------------|-------------------|
| `wave2_plan.png` | Field deployment timeline | Timeline and map showing different camp blocks |
| `qualitative_methods.png` | Interview process icons | Icons showing interview, recording, transcription, analysis |
| `shap_explanation.png` | SHAP concept visual | Sports team or cooking analogy visual |
| `innovations.png` | Key innovations | Icons for each of 5 innovations |
| `clinical_impact.png` | Cost comparison | Bar chart showing time/cost savings |
| `policy_impact.png` | Policy recommendations | Infographic of 4 policy implications |
| `scientific_contributions.png` | Academic impact | Publication metrics, sample size comparison |
| `achievements.png` | Checkmark infographic | Visual checklist of Phase 1 achievements |
| `future_roadmap.png` | Timeline visualization | 5-10 year roadmap with milestones |
| `vision.png` | Aspirational implementation | Community health worker using tool in camp |
| `human_story.png` | Emotional impact | Refugee family or hope-themed image |
| `takeaways.png` | Numbered list | 5 key takeaways with icons |
| `acknowledgments.png` | Thank you collage | Photos of field team, participants (with permission) |
| `contact.png` | Contact information | Professional contact graphic |
| `closing.png` | Closing inspiration | Inspiring image of hope/impact |

#### Additional Supporting Visuals

| Placeholder Name | Description | Suggested Content |
|-----------------|-------------|-------------------|
| `model_icons.png` | 6 model type icons | Icons representing each ML model |

## How to Use This Guide

### For PowerPoint Creation:

1. **Copy the slide markdown** from `presentation_slides.md`

2. **For existing figures:**
   - Navigate to your `output/figures/` folder
   - Copy the actual image files
   - Insert into corresponding slides

3. **For placeholder images:**
   - Use PowerPoint shapes/SmartArt to create conceptual diagrams
   - Use Canva/Adobe Illustrator for professional infographics
   - Use stock images (Unsplash, Pexels) for backgrounds
   - Follow the descriptions in the "Suggested Content" column

### Design Tips:

**Consistent Color Scheme:**
- Primary: Blue (trust, professionalism)
- Secondary: Teal/Green (hope, growth)
- Accent: Orange/Yellow (urgency, attention)
- Neutral: Grey/White (clarity)

**Font Recommendations:**
- Headers: Bold sans-serif (Arial, Calibri, Helvetica)
- Body: Clean sans-serif (same as headers)
- Code/Data: Monospace (Courier New, Consolas)

**Chart Styling:**
- Clean, minimal design
- High contrast for readability
- Clear labels and legends
- Consistent formatting across all charts

### Quick Creation Tools:

**Free Tools:**
- **Canva** - Great for infographics and diagrams
- **Google Slides** - Built-in shapes and SmartArt
- **Draw.io** - Flow charts and technical diagrams
- **Unsplash/Pexels** - Free stock photos

**Professional Tools:**
- **Adobe Illustrator** - Vector graphics
- **Adobe Photoshop** - Image editing
- **Microsoft PowerPoint** - Built-in design tools

## Priority Images (Create First)

If time is limited, prioritize creating these 10 images:

1. **title_background.png** - First impression matters
2. **ml_concept.png** - Core concept explanation
3. **study_design.png** - Essential methodology visual
4. **collinearity_problem.png** - Shows technical achievement
5. **feature_categories.png** - Helps audience understand data
6. **sensitivity_specificity.png** - Critical metrics explanation
7. **women_top_features.png** - Key findings
8. **children_top_features.png** - Key findings
9. **clinical_impact.png** - Real-world value
10. **vision.png** - Inspiring closing

## File Naming Convention

When you create actual images, save them with these exact names (matching the placeholders) for easy replacement.

**Example:**
- Placeholder in markdown: `![Crisis Stats](crisis_stats.png)`
- Your file: `crisis_stats.png`
- PowerPoint: Insert → Picture → Select `crisis_stats.png`

## Notes

- **Actual data figures** (from your analysis) should be used as-is - they're already professional quality
- **Conceptual diagrams** can be simple - clarity matters more than complexity
- **Keep it consistent** - use same color scheme, fonts, and style throughout
- **Test readability** - can text be read from back of room?

## Image Resolution Guidelines

- **Minimum:** 1920×1080 (Full HD)
- **Recommended:** 3840×2160 (4K) for projection
- **DPI:** 300 for print materials
- **Format:** PNG for images with transparency, JPG for photos

---

Good luck with your presentation! The content is strong - the visuals will bring it to life. 🎨✨

