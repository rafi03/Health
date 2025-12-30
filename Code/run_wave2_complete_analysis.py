#!/usr/bin/env python3
"""
================================================================================
WAVE 2 MASTER ANALYSIS SCRIPT
================================================================================
Runs both external validation and enhancement analysis in sequence

Usage:
    python run_wave2_complete_analysis.py

This script will:
1. Apply locked Wave 1 models to Wave 2 data (external validation)
2. Train new models with enhanced features (enhancement analysis)
3. Generate all reports, tables, and figures
================================================================================
"""

import subprocess
import sys
from datetime import datetime
from pathlib import Path

print("=" * 80)
print("WAVE 2 COMPLETE ANALYSIS PIPELINE")
print("=" * 80)
print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

# Check that required files exist
required_files = [
    'output/wave2/women_wave2_ml_ready.csv',
    'output/wave2/children_wave2_ml_ready.csv',
    'output/wave2/women_wave2_ml_enhanced.csv',
    'output/wave2/children_wave2_ml_enhanced.csv'
]

missing_files = [f for f in required_files if not Path(f).exists()]
if missing_files:
    print("❌ ERROR: Missing required Wave 2 data files:")
    for f in missing_files:
        print(f"  - {f}")
    print("\nPlease run wave2_preprocessing_CORRECTED.py first!")
    sys.exit(1)

print("✓ All required Wave 2 data files found\n")

# Run scripts
scripts = [
    ('wave2_external_validation.py', 'External Validation'),
    ('wave2_enhancement_analysis.py', 'Enhancement Analysis')
]

for script, description in scripts:
    print("=" * 80)
    print(f"RUNNING: {description}")
    print("=" * 80)
    
    try:
        result = subprocess.run(
            [sys.executable, script],
            check=True,
            capture_output=False
        )
        print(f"\n✓ {description} completed successfully\n")
    except subprocess.CalledProcessError as e:
        print(f"\n❌ ERROR: {description} failed!")
        print(f"Error code: {e.returncode}")
        sys.exit(1)
    except FileNotFoundError:
        print(f"\n❌ ERROR: Script not found: {script}")
        sys.exit(1)

# Final summary
print("\n" + "=" * 80)
print("WAVE 2 COMPLETE ANALYSIS FINISHED")
print("=" * 80)
print(f"Completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

print("📊 OUTPUTS GENERATED:")
print("\n1. External Validation:")
print("   - output/wave2_validation/VALIDATION_REPORT.txt")
print("   - output/wave2_validation/tables/validation_metrics.csv")
print("   - output/wave2_validation/figures/roc_comparison.png")
print("   - output/wave2_validation/figures/calibration_curves.png")
print("   - output/wave2_validation/shap/*.csv and *.png")

print("\n2. Enhancement Analysis:")
print("   - output/wave2_enhancement/ENHANCEMENT_REPORT.txt")
print("   - output/wave2_enhancement/tables/auc_improvement_summary.csv")
print("   - output/wave2_enhancement/figures/auc_comparison.png")
print("   - output/wave2_enhancement/shap/*.csv and *.png")
print("   - output/wave2_enhancement/models/enhanced_models_package.pkl")

print("\n" + "=" * 80)
print("NEXT STEPS")
print("=" * 80)
print("\n1. Review both reports:")
print("   - VALIDATION_REPORT.txt")
print("   - ENHANCEMENT_REPORT.txt")

print("\n2. Use the analysis prompt template:")
print("   - Open: ANALYSIS_PROMPT_TEMPLATE.md")
print("   - Follow instructions to get comprehensive interpretation")

print("\n3. Examine key figures:")
print("   - ROC curves (validation quality)")
print("   - AUC comparison (enhancement value)")
print("   - SHAP plots (feature importance)")

print("\n" + "=" * 80)
