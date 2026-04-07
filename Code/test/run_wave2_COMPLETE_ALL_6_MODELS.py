#!/usr/bin/env python3
"""
================================================================================
WAVE 2 COMPLETE ANALYSIS PIPELINE - ALL 6 MODELS
================================================================================
Master script that runs the complete Wave 2 analysis in sequence:

1. Preprocessing: Prepare base and enhanced datasets
2. External Validation: Validate all 6 locked Wave 1 models
3. Enhancement Analysis: Train all 6 models with new features

Author: Rafi
Date: December 2025
Version: 2.0 - Complete with all 6 models
================================================================================
"""

import subprocess
import sys
from datetime import datetime
from pathlib import Path

print("=" * 80)
print("WAVE 2 COMPLETE ANALYSIS PIPELINE - ALL 6 MODELS")
print("=" * 80)
print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

print("This pipeline will:")
print("  1. Preprocess Wave 2 data (base + enhanced datasets)")
print("  2. Validate ALL 6 locked Wave 1 models on Wave 2 data")
print("  3. Train ALL 6 models with Wave 2 enhanced features")
print("\n" + "=" * 80 + "\n")

# Scripts to run in sequence
scripts = [
    ('wave2_preprocessing_COMPLETE.py', 'Wave 2 Data Preprocessing'),
    ('wave2_external_validation_COMPLETE.py', 'External Validation (All 6 Models)'),
    ('wave2_enhancement_analysis_COMPLETE.py', 'Enhancement Analysis (All 6 Models)')
]

# Run each script
for script, description in scripts:
    print("=" * 80)
    print(f"RUNNING: {description}")
    print("=" * 80)
    print(f"Script: {script}\n")
    
    try:
        # Check script exists
        if not Path(script).exists():
            print(f"\n❌ ERROR: Script not found: {script}")
            sys.exit(1)
        
        # Run script
        result = subprocess.run(
            [sys.executable, script],
            check=True,
            capture_output=False
        )
        
        print(f"\n✅ {description} completed successfully\n")
        
    except subprocess.CalledProcessError as e:
        print(f"\n❌ ERROR: {description} failed!")
        print(f"Error code: {e.returncode}")
        sys.exit(1)

# Final summary
print("\n" + "=" * 80)
print("WAVE 2 COMPLETE ANALYSIS FINISHED - ALL 6 MODELS")
print("=" * 80)
print(f"Completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

print("📊 OUTPUTS GENERATED:")

print("\n1. Preprocessing:")
print("   - output/wave2/women_wave2_base.csv")
print("   - output/wave2/children_wave2_base.csv")
print("   - output/wave2/women_wave2_enhanced.csv")
print("   - output/wave2/children_wave2_enhanced.csv")
print("   - output/wave2/PREPROCESSING_REPORT.txt")

print("\n2. External Validation (All 6 Models):")
print("   - output/wave2_validation/VALIDATION_REPORT_ALL_MODELS.txt")
print("   - output/wave2_validation/tables/validation_metrics_ALL_MODELS.csv")
print("   - output/wave2_validation/figures/roc_comparison_ALL_MODELS.png")
print("   - output/wave2_validation/figures/calibration_curves_ALL_MODELS.png")

print("\n3. Enhancement Analysis (All 6 Models):")
print("   - output/wave2_enhancement/ENHANCEMENT_REPORT_ALL_MODELS.txt")
print("   - output/wave2_enhancement/tables/auc_improvement_summary_ALL_MODELS.csv")
print("   - output/wave2_enhancement/figures/auc_comparison_ALL_MODELS.png")
print("   - output/wave2_enhancement/models/enhanced_models_package_ALL_6.pkl")

print("\n" + "=" * 80)
print("MODELS ANALYZED")
print("=" * 80)
print("\nAll 6 models successfully validated and trained:")
print("  1. ✓ Elastic_Net (Logistic Regression)")
print("  2. ✓ Random_Forest")
print("  3. ✓ XGBoost")
print("  4. ✓ CatBoost")
print("  5. ✓ SVM (Support Vector Machine)")
print("  6. ✓ GBM (Gradient Boosting Machine)")

print("\n" + "=" * 80)
print("NEXT STEPS")
print("=" * 80)

print("\n1. Review the comprehensive reports:")
print("   - PREPROCESSING_REPORT.txt")
print("   - VALIDATION_REPORT_ALL_MODELS.txt")
print("   - ENHANCEMENT_REPORT_ALL_MODELS.txt")

print("\n2. Examine key findings:")
print("   - Which models validated best on Wave 2?")
print("   - Which models improved most with new features?")
print("   - Are there population-specific patterns?")

print("\n3. Review visualizations:")
print("   - ROC curves comparing all 6 models")
print("   - Calibration curves for model reliability")
print("   - AUC improvement charts")

print("\n4. Prepare manuscript materials:")
print("   - Performance tables for all 6 models")
print("   - Model comparison figures")
print("   - Feature importance analysis")

print("\n" + "=" * 80)
print("\n🎉 SUCCESS! Complete Wave 2 analysis with all 6 models finished.")
print("\n" + "=" * 80)
