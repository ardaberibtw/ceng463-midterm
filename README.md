# CENG 463 – Machine Learning Take-Home Midterm Examination

**Student:** Arda Beri (300206011)  
**Course:** CENG 463 – Machine Learning  
**Instructor:** Prof. Dr. Aytuğ Onan  
**Repository Link:** `https://github.com/ardaberibtw/ceng463-midterm`

---

## 1. Archive Contents

```text
CENG463_Midterm_300206011/
├── CENG463_Midterm_Report.tex       # LaTeX source report (Sections 1–9)
├── CENG463_Midterm_Report.pdf       # Compiled PDF report
├── CENG463_Midterm_Notebook.ipynb   # Executable Jupyter Notebook for Questions 1–5
├── run_all_experiments.py           # End-to-end Python script generating all tables and figures
├── fetch_data.py                    # Script to download raw UCI datasets into data/
├── requirements.txt                 # Python package versions
├── README.md                        # Instructions to reproduce the results
├── data/                            # Raw datasets (cached locally for offline execution)
│   ├── uci_heart_disease_raw.csv    # Questions 1, 2, 4, 5: UCI Heart Disease (N=920 raw, N=918 deduplicated)
│   └── uci_auto_mpg.data            # Question 3: UCI Auto MPG regression dataset (N=398)
├── figures/                         # Saved plots (PNG)
│   ├── q1_partition_and_leakage.png
│   ├── q1_protocol_diagram.png
│   ├── q2_confusion_matrices.png
│   ├── q2_roc_pr_curves.png
│   ├── q3_complexity_curves.png
│   ├── q3_regularization_paths.png
│   ├── q3_residuals_analysis.png
│   ├── q4_small_tree_visualization.png
│   ├── q4_ensemble_complexity_curves.png
│   ├── q4_feature_importance_comparison.png
│   ├── q5_robustness_curves.png
│   └── q5_bootstrap_ci.png
└── tables/                          # Saved tables (CSV and JSON summary)
    ├── all_results_summary.json
    ├── q1_dataset_audit.csv
    ├── q1_center_prevalence.csv
    ├── q1_partition_comparison.csv
    ├── q1_leakage_demonstration.csv
    ├── q2_lr_tuning.csv
    ├── q2_nb_tuning.csv
    ├── q2_knn_tuning.csv
    ├── q2_validation_metrics.csv
    ├── q2_imbalance_study.csv
    ├── q2_misclassified_top12.csv
    ├── q2_misclassified_validation_all.csv
    ├── q3_mpg_audit.csv
    ├── q3_correlation_matrix.csv
    ├── q3_regression_metrics.csv
    ├── q3_poly_complexity.csv
    ├── q3_dt_complexity.csv
    ├── q3_coefficients_comparison.csv
    ├── q3_top_validation_residuals.csv
    ├── q4_dt_tuning_top25.csv
    ├── q4_gini_vs_entropy.csv
    ├── q4_rf_tuning_top25.csv
    ├── q4_rf_correlation_study.csv
    ├── q4_adaboost_tuning.csv
    ├── q4_gradboost_tuning.csv
    ├── q4_model_comparison.csv
    ├── q4_feature_importance.csv
    ├── q5_cv_comparison.csv
    ├── q5_robustness_noise.csv
    ├── q5_robustness_missing.csv
    ├── q5_paired_bootstrap.csv
    ├── q5_multicriteria_selection.csv
    └── q5_final_test_evaluation.csv
```

---

## 2. Hardware and Software Environment

- **Operating System:** Windows 11 64-bit (Build 10.0.26200)
- **Processor:** Intel Core x86_64 Processor (Family 6 Model 154 Stepping 3)
- **Python Version:** Python 3.13.16
- **Packages:** `numpy==2.5.5`, `pandas==3.1.1`, `scikit-learn==1.9.1`, `scipy==1.18.1`, `matplotlib==3.11.2`, `seaborn==0.13.2`
- **Fixed Random Seed:** `SEED = 42`

---

## 3. How to Reproduce the Results

### Step 1: Set Up the Virtual Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Step 2: Run the Experimental Script
The raw UCI files are already included in `data/`. To re-run all experiments for Questions 1–5 and regenerate every table in `tables/` and figure in `figures/`:
```powershell
python run_all_experiments.py
```

### Step 3: Run the Jupyter Notebook (Optional)
```powershell
jupyter lab CENG463_Midterm_Notebook.ipynb
```

### Step 4: Compile the LaTeX Report
```powershell
pdflatex CENG463_Midterm_Report.tex
pdflatex CENG463_Midterm_Report.tex
```
