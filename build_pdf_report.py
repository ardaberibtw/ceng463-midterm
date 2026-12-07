"""
Compiles CENG463_Midterm_Report.pdf matching the text, structure, tables, and figures
of CENG463_Midterm_Report.tex.
"""

import os
import textwrap
import matplotlib
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(BASE_DIR, ".mplconfig"))
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.image as mpimg

FIG_DIR = os.path.join(BASE_DIR, "figures")
PDF_PATH = os.path.join(BASE_DIR, "CENG463_Midterm_Report.pdf")

plt.rcParams["font.family"] = "serif"
plt.rcParams["mathtext.fontset"] = "cm"

PAGE_NUM = 0

def new_page(title_header="CENG 463 – Machine Learning Take-Home Midterm Report"):
    global PAGE_NUM
    PAGE_NUM += 1
    fig = plt.figure(figsize=(8.27, 11.69), dpi=150)  # A4 portrait
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    if PAGE_NUM > 1:
        ax.text(0.07, 0.962, title_header, fontsize=8.5, style="italic", color="#444444")
        ax.plot([0.07, 0.93], [0.955, 0.955], color="#888888", lw=0.6)
    ax.text(0.50, 0.035, f"{PAGE_NUM}", fontsize=9, ha="center", color="#333333")
    return fig, ax

def draw_paragraph(ax, y, text, width=98, fontsize=9.2, line_spacing=0.0172, indent=0.07):
    lines = textwrap.wrap(text, width=width)
    for line in lines:
        ax.text(indent, y, line, fontsize=fontsize, va="top", color="#111111")
        y -= line_spacing
    return y - 0.006

def draw_section_header(ax, y, title, level=1):
    if level == 1:
        y -= 0.010
        ax.text(0.07, y, title, fontsize=11.8, fontweight="bold", va="top", color="#111111")
        y -= 0.022
        ax.plot([0.07, 0.93], [y + 0.004, y + 0.004], color="#222222", lw=0.8)
        return y - 0.008
    else:
        y -= 0.006
        ax.text(0.07, y, title, fontsize=10.2, fontweight="bold", va="top", color="#111111")
        return y - 0.020

def draw_table(ax, y, caption, headers, rows, col_widths=None, fontsize=7.2, row_h=0.018):
    ax.text(0.07, y, caption, fontsize=8.4, fontweight="bold", va="top", color="#111111")
    y -= 0.018
    x0 = 0.07
    total_w = 0.86
    if col_widths is None:
        col_widths = [total_w / len(headers)] * len(headers)
    else:
        s = sum(col_widths)
        col_widths = [w * total_w / s for w in col_widths]

    ax.plot([x0, x0 + total_w], [y, y], color="black", lw=1.1)
    y -= row_h * 0.85
    cx = x0
    for h, w in zip(headers, col_widths):
        ax.text(cx + 0.004, y + row_h * 0.2, h, fontsize=fontsize, fontweight="bold", va="bottom")
        cx += w
    y -= 0.004
    ax.plot([x0, x0 + total_w], [y, y], color="black", lw=0.7)

    for r_idx, r in enumerate(rows):
        y -= row_h
        if r_idx % 2 == 1:
            rect = plt.Rectangle((x0, y - 0.003), total_w, row_h, facecolor="#f5f5f5", edgecolor="none")
            ax.add_patch(rect)
        cx = x0
        for cell, w in zip(r, col_widths):
            ax.text(cx + 0.004, y + 0.002, str(cell), fontsize=fontsize, va="bottom")
            cx += w
    y -= 0.004
    ax.plot([x0, x0 + total_w], [y, y], color="black", lw=1.1)
    return y - 0.016

def draw_image(fig, ax, y, img_filename, caption, height=0.24):
    img_path = os.path.join(FIG_DIR, img_filename)
    img = mpimg.imread(img_path)
    ax_img = fig.add_axes([0.08, y - height, 0.84, height])
    ax_img.imshow(img)
    ax_img.axis("off")
    y_cap = y - height - 0.008
    ax.text(0.50, y_cap, caption, fontsize=8.2, style="italic", ha="center", va="top", color="#222222")
    return y_cap - 0.022

with PdfPages(PDF_PATH) as pdf:
    # ================= PAGE 1: TITLE, ABSTRACT, SECTION 1 =================
    fig, ax = new_page()
    y = 0.93
    ax.text(0.50, y, "CENG 463 – Machine Learning", fontsize=15.5, fontweight="bold", ha="center")
    y -= 0.027
    ax.text(0.50, y, "Take-Home Midterm Examination Report", fontsize=13, fontweight="bold", ha="center")
    y -= 0.022
    ax.text(0.50, y, "Student Name: Arda Beri   |   Student ID: 300206011   |   Instructor: Prof. Dr. Aytuğ Onan", fontsize=9.2, ha="center")
    y -= 0.018
    ax.text(0.50, y, "Repository: https://github.com/ardaberibtw/ceng463-midterm", fontsize=8.8, ha="center", color="#333333")
    y -= 0.015
    ax.plot([0.07, 0.93], [y, y], color="black", lw=1.0)
    y -= 0.020

    ax.text(0.07, y, "Abstract", fontsize=10.5, fontweight="bold", va="top")
    y -= 0.018
    y = draw_paragraph(ax, y,
        "This report documents my experimental work and analysis for the five questions of the CENG 463 Take-Home Midterm Examination. "
        "For the classification tasks (Questions 1, 2, 4, and 5), I used the combined four-center UCI Heart Disease dataset (N = 920 raw rows, "
        "N = 918 after removing two duplicate rows) to predict moderate-to-severe coronary artery disease (num >= 2, which accounts for 26.47% of the cohort). "
        "During the initial data audit, I found 172 records where serum cholesterol was coded as 0 mg/dL and 1 record where resting blood pressure was coded as 0 mmHg, "
        "as well as strong prevalence differences across the four hospitals. I built an in-fold preprocessing pipeline to handle these issues without leaking validation information "
        "and ran controlled leakage tests to show how feature selection before splitting or target-derived columns distort cross-validation scores. "
        "For Question 3, I used the UCI Auto MPG dataset (N = 398) to compare OLS, Ridge, Lasso, polynomial regression, and tree regressors under strong predictor collinearity "
        "(r = 0.9507 between cylinders and displacement). In Question 5, I tested the finalized classifiers against additive Gaussian noise and missing-value dropout, "
        "calculated 10,000-sample paired bootstrap confidence intervals, compared the models in a multi-criteria sensitivity table, and evaluated the frozen models once on the "
        "held-out test set (N = 184). On the test split, cost-sensitive Logistic Regression achieved the highest Macro-F1 (0.7599, ROC-AUC = 0.8676, Class-1 Recall = 83.67%).")

    y = draw_section_header(ax, y, "1. Introduction, Research Questions, and Datasets", level=1)
    y = draw_paragraph(ax, y,
        "In practical machine learning, a high test score on its own does not guarantee that a model is valid or ready to use. Small mistakes in the pipeline, "
        "such as imputing missing values on the full table before splitting, keeping columns recorded after the diagnosis, or evaluating an imbalanced dataset only with accuracy, "
        "can make a broken model look strong during development. In this study, I built an end-to-end experimental pipeline in Python (scikit-learn) to investigate five questions:")
    y = draw_paragraph(ax, y, "1. Question 1 (Data Preparation and Leakage): How much do class proportions drift under ordinary random splitting compared to stratified splitting, how should disguised missing values (chol=0) be handled inside a pipeline, and how much artificial optimism is created when feature selection or target proxies leak across folds?", indent=0.085)
    y = draw_paragraph(ax, y, "2. Question 2 (Classification Models and Error Analysis): How do linear (Logistic Regression), probabilistic (Gaussian vs. discretized Bernoulli Naive Bayes), and distance-based (k-NN) classifiers behave on an imbalanced clinical dataset (26.47% positive class), and how do balanced class weights or training-only oversampling change class-wise recall?", indent=0.085)
    y = draw_paragraph(ax, y, "3. Question 3 (Numerical Regression and Regularization): How do model complexity (tree depth and polynomial degree) and regularization (L2 Ridge vs. L1 Lasso) affect training and validation error on a continuous target when several predictors are highly correlated?", indent=0.085)
    y = draw_paragraph(ax, y, "4. Question 4 (Decision Trees, Bagging, and Boosting): How do single decision trees compare against bagged (Random Forest) and sequentially boosted (AdaBoost, Gradient Boosting) ensembles in terms of Macro-F1, runtime, inter-tree correlation, and built-in versus permutation feature importance?", indent=0.085)
    y = draw_paragraph(ax, y, "5. Question 5 (Robustness, Statistical Comparison, and Model Selection): When we evaluate candidate models under simulated measurement noise and missing features, check pairwise differences with paired bootstrap confidence intervals, and weigh performance against interpretability and cost, which frozen model performs best on the untouched test set?", indent=0.085)

    y = draw_section_header(ax, y, "1.1 Classification Dataset (Questions 1, 2, 4, 5) and Regression Dataset (Question 3)", level=2)
    y = draw_paragraph(ax, y,
        "Classification Dataset (UCI Heart Disease, Janosi et al., 1988): Pools N_raw = 920 records from Cleveland (303), Hungary (294), Switzerland (123), and VA Long Beach (200). "
        "I defined the binary target as y = 1(num >= 2) to separate Moderate-to-Severe/Multivessel CAD (243 positive, 26.47%) from No/Mild CAD (675 negative, 73.53%) across N = 918 unique rows. "
        "After removing num, ca (66.4% missing fluoroscopy variable), and center (hospital confounder), 12 predictors remain: 5 numeric (age, trestbps, chol, thalach, oldpeak) and 7 categorical (sex, cp, fbs, restecg, exang, slope, thal).")
    y = draw_paragraph(ax, y,
        "Regression Dataset (UCI Auto MPG, Quinlan, 1993): Contains N = 398 cars (1970–1982) with continuous response mpg in [9.0, 46.6] MPG (mean 23.51, SD 7.82 MPG), 6 numeric predictors (cylinders, displacement, horsepower [6 missing], weight, acceleration, model_year), and 1 categorical variable (origin: 1=USA, 2=Europe, 3=Japan).")
    pdf.savefig(fig)
    plt.close(fig)

    # ================= PAGE 2: SECTION 2 (Q1 DATA AUDIT & PARTITIONS) =================
    fig, ax = new_page()
    y = 0.94
    y = draw_section_header(ax, y, "2. Data Audit, Preprocessing, and Leakage Controls (Question 1)", level=1)
    y = draw_table(ax, y,
        "Table 1: Dataset Audit Table for the Combined UCI Heart Disease Dataset (N_raw = 920, N_dedup = 918) [Q1a, Q1e]",
        ["Feature", "Type", "Units", "Miss (%)", "Summary Statistics", "Audit Notes and Potential Issues"],
        [
            ["age", "Numeric", "Years", "0 (0.0%)", "Mean=53.51, SD=9.42, [28, 77]", "No missing values; symmetric spread"],
            ["sex", "Categorical", "0=F,1=M", "0 (0.0%)", "2 levels; Mode=1 (Male: 726)", "78.9% of patients are male"],
            ["cp", "Categorical", "Code 1..4", "0 (0.0%)", "4 levels; Mode=4 (Asympt: 496)", "Chest pain type; no missing values"],
            ["trestbps", "Numeric", "mmHg", "59 (6.4%)", "Mean=132.1, SD=19.1, [0, 200]", "1 row has 0 mmHg (unrecorded); 20 rows >= 180"],
            ["chol", "Numeric", "mg/dL", "30 (3.3%)", "Mean=199.1, SD=110.8, [0, 603]", "172 rows have 0 mg/dL (unrecorded in Switz/VA)"],
            ["fbs", "Categorical", "0/1", "90 (9.8%)", "2 levels; Mode=0 (762)", "Fasting blood sugar > 120 mg/dL"],
            ["restecg", "Categorical", "0,1,2", "2 (0.2%)", "3 levels; Mode=0 (551)", "Only 2 missing entries"],
            ["thalach", "Numeric", "bpm", "55 (6.0%)", "Mean=137.6, SD=25.9, [60, 202]", "Peak exercise heart rate"],
            ["exang", "Categorical", "0/1", "55 (6.0%)", "2 levels; Mode=0 (528)", "Missing in the same 55 rows as thalach"],
            ["oldpeak", "Numeric", "mV", "62 (6.7%)", "Mean=0.88, SD=1.09, [-2.6, 6.2]", "12 negative values (ST elevation); right-skewed"],
            ["slope", "Categorical", "1,2,3", "309 (33.6%)", "3 levels; Mode=2 (Flat: 345)", "High missingness; imputed with training mode"],
            ["thal", "Categorical", "3,6,7", "486 (52.8%)", "3 levels; Mode=3 (Normal: 196)", "52.8% missing; code 7 (reversible defect) key"],
            ["ca", "Numeric", "0..3", "611 (66.4%)", "Mean=0.68, SD=0.94, [0, 3]", "Excluded: 66.4% missing & fluoroscopy variable"],
            ["center", "Categorical", "4 sites", "0 (0.0%)", "Clev, Hung, Switz, VA", "Excluded: Site confounder (12.6% to 48.0% pos rate)"],
            ["num", "Ordinal", "0..4", "0 (0.0%)", "0:411, 1:265, 2:109, 3:107, 4:28", "Excluded: Target source for y = 1(num>=2)"]
        ],
        col_widths=[0.10, 0.11, 0.08, 0.10, 0.25, 0.36], fontsize=7.0, row_h=0.0175
    )

    y = draw_table(ax, y,
        "Table 2: Stratified vs. Ordinary Random Partitioning on the Deduplicated Dataset (N = 918, Seed = 42) [Q1b]",
        ["Partition", "N", "Strat C0", "Strat C1", "Strat Pos%", "|Dev|%", "Rand C0", "Rand C1", "Rand Pos%", "|Dev|%"],
        [
            ["Full Deduplicated Dataset", "918", "675", "243", "26.471%", "0.000%", "675", "243", "26.471%", "0.000%"],
            ["Training Set (60%)", "550", "405", "145", "26.364%", "0.107%", "402", "148", "26.909%", "0.439%"],
            ["Validation Set (20%)", "184", "135", "49", "26.630%", "0.160%", "138", "46", "25.000%", "1.471%"],
            ["Held-Out Test Set (20%)", "184", "135", "49", "26.630%", "0.160%", "135", "49", "26.630%", "0.160%"],
            ["100-Seed Average Max Deviation", "—", "—", "—", "Mean:", "0.160%", "—", "—", "Mean/95th:", "3.28% / 5.83%"]
        ],
        col_widths=[0.24, 0.06, 0.09, 0.09, 0.10, 0.08, 0.09, 0.09, 0.10, 0.10], fontsize=7.2, row_h=0.018
    )

    y = draw_paragraph(ax, y,
        "Partitioning and Pipeline Design (Q1b, Q1c): Across 100 random seeds, ordinary random splitting had an average max class-proportion deviation of 3.283% (95th percentile 5.834%) "
        "compared to 0.160% for stratified splitting. Ordinary random sampling fails when N is small or classes are imbalanced because random fluctuations in the positive rate distort precision and PR-AUC. "
        "Stratified sampling on y fails when rows are grouped/clustered (e.g., multiple visits per patient or testing generalization to a new hospital via GroupKFold) or time-ordered (where stratifying across time leaks future data). "
        "Inside our ColumnTransformer, ClinicalZeroToNaN converts chol=0 and trestbps=0 to NaN, numeric columns receive training-fold median imputation + missingness indicators + StandardScaler, and categorical columns receive mode imputation + OneHotEncoder(handle_unknown='ignore').")

    y = draw_image(fig, ax, y, "q1_partition_and_leakage.png",
        "Figure 1: (a) Max class-1 proportion deviation across 100 seeds; (b) 5-fold CV vs. unseen validation Macro-F1 in the leakage test (Q1b, Q1d).", height=0.22)
    pdf.savefig(fig)
    plt.close(fig)

    # ================= PAGE 3: Q1d LEAKAGE TABLE & Q1e PROTOCOL DIAGRAM =================
    fig, ax = new_page()
    y = 0.94
    y = draw_section_header(ax, y, "2.1 Controlled Leakage Demonstration (Q1d) and Silent Failure Modes (Q1e)", level=2)
    y = draw_table(ax, y,
        "Table 3: Controlled Leakage Demonstration Comparing Valid and Invalid Procedures (Q1d)",
        ["Pipeline Variant", "Protocol Status", "CV Acc", "CV Macro-F1", "CV AUC", "Val F1", "Val AUC"],
        [
            ["1. Valid Baseline Pipeline", "VALID", "0.7636", "0.6727 ± 0.0373", "0.8434", "0.7285", "0.8429"],
            ["2. Valid In-Fold FS (+150 Noise Columns)", "VALID", "0.7836", "0.6873 ± 0.0609", "0.8231", "0.6915", "0.8233"],
            ["3. INVALID: Pre-CV Global Scaling & FS", "INVALID (LEAKED)", "0.7855", "0.6991 ± 0.0550", "0.8380", "0.6915", "0.8233"],
            ["4. INVALID: Target-Derived Proxy (num+e)", "INVALID (LEAKED)", "0.9691", "0.9594 ± 0.0167", "0.9959", "0.9659", "0.9964"]
        ],
        col_widths=[0.32, 0.16, 0.09, 0.15, 0.09, 0.09, 0.10], fontsize=7.2, row_h=0.019
    )
    y = draw_paragraph(ax, y,
        "Analysis of the Controlled Leakage Experiment (Q1d): In Variant 3, running StandardScaler and SelectKBest(k=20) on all 550 training rows before 5-fold CV uses the validation folds' target labels during feature selection, picking random noise columns that correlate with the labels across folds (+1.18% CV Macro-F1 and +1.49% CV ROC-AUC over Variant 2). "
        "When tested on the external validation set (N = 184), those noise features do not generalize and validation Macro-F1 drops back to 0.6915 (identical to Variant 2). In Variant 4, including a noisy copy of the angiographic vessel count (num + noise) raises CV Macro-F1 to 0.9594 (ROC-AUC 0.9959), which is unusable in practice because num is only known after performing the angiogram.")

    y = draw_image(fig, ax, y, "q1_protocol_diagram.png",
        "Figure 2: Experimental protocol diagram and three silent failure modes prevented by our pipeline (Q1e).", height=0.25)

    y = draw_section_header(ax, y, "3. Methods, Validation Scheme, and Tuning Grids (Questions 1–5)", level=1)
    y = draw_table(ax, y,
        "Table 4: Hyperparameter Search Grids, Selection Metrics, and Winning Configurations (SEED = 42)",
        ["Task", "Model Family", "Hyperparameter Search Space", "Winning Configuration", "CV Score"],
        [
            ["Q2 Clf", "Logistic Regression", "C in {0.01..50}, pen {l1,l2}, wt {None,bal}", "C=0.5, l2, wt=balanced", "0.7396 (F1)"],
            ["Q2 Clf", "Gaussian Naive Bayes", "var_smoothing in {1e-9..1.0} (9 values)", "var_smoothing=0.1", "0.7145 (F1)"],
            ["Q2 Clf", "Bernoulli NB (Disc.)", "KBins {3,4,5} (quantile), alpha {0.01..10}", "n_bins=3, alpha=5.0", "0.7161 (F1)"],
            ["Q2 Clf", "k-Nearest Neighbors", "k in {3..31}, weights {unif,dist}, p {1,2}", "k=3, distance, p=2", "0.6982 (F1)"],
            ["Q3 Reg", "Ridge / Lasso / Poly-2", "alpha in 10^[-3, 3] (37 log-spaced values)", "R:1.47; L:.022; P:.046", "2.921 MPG"],
            ["Q3 Reg", "DT / RF Regressor", "depth {2..12,None}, min_leaf {1,2,4,8}", "DT d=6,l=4; RF d=8,l=4", "2.836 MPG"],
            ["Q4 Tree", "Decision Tree Clf", "crit {gini,ent,log}, d, leaf, ccp_alpha", "gini, d=12, l=5, ccp=.005", "0.6949 (F1)"],
            ["Q4 Ens", "Random Forest Clf", "n_est {25..200}, d {3,5,8,None}, feat, leaf", "n=50, d=8, feat=.5, l=2", "0.7156 (F1)"],
            ["Q4 Ens", "AdaBoost / GradBoost", "n_est in {10..300}, lr in {0.01..1.0}", "Ada 300/1.0; GB 150/.05", "0.7181 (F1)"]
        ],
        col_widths=[0.09, 0.19, 0.36, 0.24, 0.12], fontsize=6.8, row_h=0.0175
    )
    pdf.savefig(fig)
    plt.close(fig)

    # ================= PAGE 4: QUESTION 2 RESULTS & IMBALANCE =================
    fig, ax = new_page()
    y = 0.94
    y = draw_section_header(ax, y, "4. Question 2 Results: Classification Models, Metrics & Class Imbalance", level=1)
    y = draw_table(ax, y,
        "Table 5: Validation Metrics for Question 2 Classifiers (N_val = 184: 135 Class 0, 49 Class 1) [Q2a–Q2c]",
        ["Model", "Acc", "Macro-F1", "C0 Prec", "C0 Rec", "C0 F1", "C1 Prec", "C1 Rec", "C1 F1", "ROC-AUC", "PR-AUC"],
        [
            ["Dummy Baseline (Majority)", "0.7337", "0.4232", "0.7337", "1.0000", "0.8464", "0.0000", "0.0000", "0.0000", "0.5000", "0.2663"],
            ["Logistic Regression (Tuned)", "0.7337", "0.7076", "0.9135", "0.7037", "0.7950", "0.5000", "0.8163", "0.6202", "0.8484", "0.6856"],
            ["Gaussian Naive Bayes (Tuned)", "0.7446", "0.7106", "0.8929", "0.7407", "0.8097", "0.5139", "0.7551", "0.6116", "0.8219", "0.6011"],
            ["Bernoulli NB (Discretized)", "0.7065", "0.6689", "0.8649", "0.7111", "0.7805", "0.4658", "0.6939", "0.5574", "0.7885", "0.5271"],
            ["k-NN (k=3, Distance, L2)", "0.7283", "0.6567", "0.8195", "0.8074", "0.8134", "0.4902", "0.5102", "0.5000", "0.7601", "0.4954"]
        ],
        col_widths=[0.24, 0.07, 0.08, 0.08, 0.07, 0.07, 0.08, 0.07, 0.07, 0.09, 0.08], fontsize=7.0, row_h=0.018
    )

    y = draw_table(ax, y,
        "Table 6: Effect of Class-Imbalance Interventions on Validation Performance (N_val = 184) [Q2d]",
        ["Intervention Strategy", "Acc", "Macro-F1", "C1 Prec", "C1 Rec", "C1 F1", "FNR", "FPR", "TN/FP/FN/TP", "PR-AUC"],
        [
            ["0. Majority Dummy Baseline", "0.7337", "0.4232", "0.0000", "0.0000", "0.0000", "100.0%", "0.0%", "135 / 0 / 49 / 0", "0.2663"],
            ["1. Logistic Reg. (Unweighted)", "0.7880", "0.7194", "0.6136", "0.5510", "0.5806", "44.90%", "12.59%", "118 / 17 / 22 / 27", "0.6926"],
            ["2. Logistic Reg. (Balanced Wt)", "0.7337", "0.7076", "0.5000", "0.8163", "0.6202", "18.37%", "29.63%", "95 / 40 / 9 / 40", "0.6856"],
            ["3. Logistic Reg. (Oversampled)", "0.7065", "0.6851", "0.4713", "0.8367", "0.6029", "16.33%", "34.07%", "89 / 46 / 8 / 41", "0.6521"]
        ],
        col_widths=[0.26, 0.07, 0.08, 0.08, 0.07, 0.07, 0.08, 0.08, 0.13, 0.08], fontsize=7.0, row_h=0.018
    )

    y = draw_paragraph(ax, y,
        "Metric Selection and Imbalance Analysis (Q2c, Q2d): Because 73.37% of the validation set is Class 0, the Dummy baseline gets 73.37% Accuracy while predicting zero positive cases "
        "(FN = 49, Class-1 Recall = 0%, Macro-F1 = 0.4232). Unweighted Logistic Regression gets 78.80% Accuracy, but misses 22 out of 49 severe CAD cases (FNR = 44.90%). "
        "Using class_weight='balanced' reduces missed severe CAD cases from 22 down to 9 (Class-1 Recall increases from 55.10% to 81.63%, and Class-1 F1 improves from 0.5806 to 0.6202). "
        "This shows that aggregate Accuracy hides high false-negative rates on the minority class, making Macro-F1 and PR-AUC (with Class-1 Recall) the most informative metrics here.")

    y = draw_image(fig, ax, y, "q2_confusion_matrices.png",
        "Figure 3: Validation confusion matrices for tuned Logistic Regression, Bernoulli Naive Bayes, and k-NN (Q2c).", height=0.185)
    y = draw_image(fig, ax, y, "q2_roc_pr_curves.png",
        "Figure 4: Validation (a) ROC curves and (b) Precision-Recall curves for Question 2 classifiers (Q2c).", height=0.19)
    pdf.savefig(fig)
    plt.close(fig)

    # ================= PAGE 5: QUESTION 2e ERROR ANALYSIS & QUESTION 3 METRICS =================
    fig, ax = new_page()
    y = 0.94
    y = draw_section_header(ax, y, "4.1 Error Analysis of Twelve Misclassified Validation Examples (Q2e)", level=2)
    y = draw_table(ax, y,
        "Table 7: Twelve Validation Examples Misclassified by Tuned Logistic Regression (N_val = 184) [Q2e]",
        ["Row", "Age/Sex", "BP/Chol*", "HR/Oldpk", "CP/Ex/Thal", "Center", "num", "True", "P(y=1)", "Error Pattern & Clinical Characteristics"],
        [
            ["756", "60 / M", "120 / 0*", "133 / 2.0", "4 / 1 / 7", "VA", "0", "0", "0.9311", "FP: Unrecorded chol=0 + Oldpk 2.0 + Thal 7"],
            ["703", "65 / M", "115 / 0*", "93 / 0.0", "4 / 1 / 7", "Switz", "1", "0", "0.9175", "FP: Single-vessel stenosis (num=1) with symptoms"],
            ["738", "60 / M", "152 / 0*", "118 / 0.0", "4 / 1 / 7", "VA", "0", "0", "0.9152", "FP: Asymptomatic CP=4 + Exercise Angina + Thal 7"],
            ["672", "59 / M", "135 / 0*", "115 / 1.0", "4 / 1 / 7", "Switz", "1", "0", "0.9077", "FP: Single-vessel CAD (num=1) flagged as positive"],
            ["9", "53 / M", "140 / 203", "155 / 3.1", "4 / 1 / 7", "Clev", "1", "0", "0.8990", "FP: Single-vessel num=1 with 3.1 mV ST depression"],
            ["742", "74 / M", "-- / 0*", "-- / --", "3 / -- / --", "VA", "0", "0", "0.8934", "FP: Missing stress-test features trigger indicators"],
            ["580", "66 / M", "140 / --", "94 / 1.0", "4 / 1 / --", "Hung", "1", "0", "0.8788", "FP: Single-vessel num=1 with low max HR (94 bpm)"],
            ["688", "62 / F", "140 / 0*", "143 / 0.0", "1 / 0 / 3", "Switz", "2", "1", "0.1205", "FN: Silent ischemia (Oldpk=0, Exang=0, Thal=3)"],
            ["52", "44 / M", "112 / 290", "153 / 0.0", "4 / 0 / 3", "Clev", "2", "1", "0.1225", "FN: Young patient (44) with normal exercise ECG"],
            ["211", "38 / M", "120 / 231", "182 / 3.8", "1 / 1 / 7", "Clev", "4", "1", "0.2540", "FN: Age 38 & high HR (182) offset Oldpk 3.8 mV"],
            ["248", "52 / M", "125 / 212", "168 / 1.0", "4 / 0 / 7", "Clev", "3", "1", "0.3316", "FN: High max HR (168 bpm) & no exercise angina"],
            ["104", "49 / M", "120 / 188", "139 / 2.0", "3 / 0 / 7", "Clev", "3", "1", "0.3980", "FN: Near decision threshold (CP=3, Exang=0)"]
        ],
        col_widths=[0.05, 0.08, 0.09, 0.09, 0.10, 0.06, 0.05, 0.05, 0.07, 0.36], fontsize=6.8, row_h=0.0175
    )
    y = draw_paragraph(ax, y,
        "Error Patterns and Proposed Improvements (Q2e): (1) 25 out of 40 False Positives are patients with single-vessel disease (num=1) who show real ischemic signs (CP=4, Exang=1, Thal=7); "
        "(2) False Negatives happen when patients have silent ECGs (Oldpk=0, Exang=0, e.g., rows 688 and 52) or when young age and high heart rate cancel out large ST depression in a linear sum (row 211: age 38, HR 182, Oldpk 3.8). "
        "Proposed improvements: add interaction features age * oldpeak and thalach / (220 - age), or model num as a 3-class ordinal target (0 vs. 1 vs. >=2).")

    y = draw_section_header(ax, y, "5. Question 3 Results: Numerical Regression, Regularization & Residuals", level=1)
    y = draw_table(ax, y,
        "Table 8: Regression Performance Across Train (n=238), Val (n=80), and Test (n=80) Splits (Units: MPG) [Q3b, Q3e]",
        ["Regression Model", "Tr MAE", "Tr RMSE", "Tr R2", "Va MAE", "Va RMSE", "Va R2", "Te MAE", "Te RMSE", "Te R2"],
        [
            ["Dummy Regressor (Mean)", "6.476", "7.637", "0.0000", "7.235", "8.729", "-0.0256", "5.944", "7.334", "-0.0003"],
            ["Ordinary Least Squares (OLS)", "2.502", "3.192", "0.8253", "2.942", "3.912", "0.7940", "2.333", "2.909", "0.8426"],
            ["Ridge Regression (alpha=1.47)", "2.495", "3.196", "0.8249", "2.948", "3.927", "0.7924", "2.337", "2.916", "0.8419"],
            ["Lasso Regression (alpha=0.0215)", "2.500", "3.203", "0.8241", "2.952", "3.912", "0.7940", "2.354", "2.940", "0.8392"],
            ["Polynomial Deg-2 + Ridge (a=0.046)", "1.824", "2.455", "0.8966", "2.443", "3.466", "0.8383", "1.809", "2.343", "0.8979"],
            ["Decision Tree (depth=6, leaf=4)", "1.471", "2.144", "0.9212", "2.908", "4.265", "0.7551", "2.091", "2.621", "0.8722"],
            ["Random Forest (depth=8, leaf=4)", "1.367", "1.984", "0.9325", "2.480", "3.560", "0.8294", "1.721", "2.167", "0.9126"]
        ],
        col_widths=[0.28, 0.08, 0.08, 0.08, 0.08, 0.08, 0.08, 0.08, 0.08, 0.08], fontsize=7.0, row_h=0.018
    )

    y = draw_table(ax, y,
        "Table 9: Standardized Coefficients for OLS, Ridge (L2), and Lasso (L1) Under Collinearity [Q3d]",
        ["Model", "cylinders", "displacement", "horsepower", "weight", "accel", "model_year", "origin_EU", "origin_JP"],
        [
            ["OLS (Unregularized)", "-0.4707", "+2.2343", "-1.2193", "-5.4388", "-0.0750", "+2.8751", "+3.0257", "+2.3077"],
            ["Ridge (CV alpha=1.47)", "-0.3653", "+1.6285", "-1.1799", "-5.1020", "-0.1257", "+2.8196", "+2.6680", "+2.0224"],
            ["Lasso (CV alpha=0.0215)", "0.0000", "+1.1217", "-0.8333", "-5.2872", "0.0000", "+2.8308", "+2.4604", "+1.7327"],
            ["Lasso (Sparse alpha=0.50)", "0.0000", "0.0000", "-0.4619", "-4.8216", "0.0000", "+2.3215", "0.0000", "0.0000"]
        ],
        col_widths=[0.24, 0.09, 0.11, 0.10, 0.09, 0.09, 0.10, 0.09, 0.09], fontsize=7.0, row_h=0.018
    )
    pdf.savefig(fig)
    plt.close(fig)

    # ================= PAGE 6: QUESTION 3 FIGURES & RESIDUALS =================
    fig, ax = new_page()
    y = 0.94
    y = draw_image(fig, ax, y, "q3_complexity_curves.png",
        "Figure 5: (a) Decision Tree Regressor depth curve; (b) Polynomial OLS validation error growth at high degrees (Q3c).", height=0.22)
    y = draw_image(fig, ax, y, "q3_regularization_paths.png",
        "Figure 6: Standardized coefficient paths across alpha for (a) Ridge (L2) and (b) Lasso (L1) (Q3d).", height=0.22)
    y = draw_image(fig, ax, y, "q3_residuals_analysis.png",
        "Figure 7: Validation (a) Predicted vs. Actual MPG and (b) Residuals vs. Predicted MPG (Q3e).", height=0.22)

    y = draw_table(ax, y,
        "Table 10: Six Largest Validation Set Residuals on UCI Auto MPG (N_val = 80) [Q3e]",
        ["Vehicle Name", "Year", "Cyl", "HP", "Weight", "Actual MPG", "OLS Pred", "OLS Residual", "RF Pred", "RF Residual"],
        [
            ["mazda glc", "80", "4", "65", "2110", "46.6", "32.76", "+13.84 MPG", "37.19", "+9.41 MPG"],
            ["vw dasher (diesel)", "80", "4", "48", "2335", "43.4", "32.51", "+10.89 MPG", "36.91", "+6.49 MPG"],
            ["honda civic 1500 gl", "80", "4", "67", "1850", "44.6", "34.58", "+10.02 MPG", "35.02", "+9.58 MPG"],
            ["toyota celica gt liftback", "78", "4", "95", "2515", "21.1", "28.67", "-7.57 MPG", "26.09", "-4.99 MPG"],
            ["ford maverick", "75", "6", "72", "3158", "15.0", "22.35", "-7.35 MPG", "19.18", "-4.18 MPG"],
            ["datsun 1200", "71", "4", "69", "1613", "35.0", "28.22", "+6.78 MPG", "30.56", "+4.44 MPG"]
        ],
        col_widths=[0.22, 0.06, 0.06, 0.06, 0.09, 0.10, 0.10, 0.11, 0.09, 0.11], fontsize=7.0, row_h=0.0175
    )
    pdf.savefig(fig)
    plt.close(fig)

    # ================= PAGE 7: QUESTION 4 TREES, BAGGING, BOOSTING =================
    fig, ax = new_page()
    y = 0.94
    y = draw_section_header(ax, y, "6. Question 4 Results: Decision Trees, Bagging, Boosting & Importance", level=1)
    y = draw_image(fig, ax, y, "q4_small_tree_visualization.png",
        "Figure 8: Visualized depth-3 Decision Tree (criterion='entropy', min_samples_leaf=10) trained on N_train = 550 (Q4b).", height=0.25)

    y = draw_paragraph(ax, y,
        "Interpretation of Three Decision Paths (Q4b): "
        "(1) Path 1 (Low Risk): age <= 54.5 -> cp_4 <= 0.5 (non-asymptomatic chest pain) -> oldpeak <= 0.325 mV => Class 0 (No/Mild CAD) with 100% purity (114/114 Class 0, entropy = 0.0). "
        "(2) Path 2 (High Risk): age > 54.5 -> oldpeak > 1.95 mV -> exang_1 > 0.5 (exercise angina present) => Class 1 (Severe CAD) with 80.0% precision (36 Class 1 vs. 9 Class 0, entropy = 0.722). "
        "(3) Path 3 (Older Female Low Risk): age > 54.5 -> oldpeak <= 1.95 mV -> sex_1 <= 0.5 (female) => Class 0 (No/Mild CAD) with 92.7% purity (38 Class 0 vs. 3 Class 1, entropy = 0.378).")

    y = draw_table(ax, y,
        "Table 11: Comparison of Question 4 Tree/Ensemble Models and the Q2 Logistic Regression Reference [Q4a, Q4e]",
        ["Model", "CV Macro-F1", "Val Acc", "Val F1", "Val C1 F1", "Val AUC", "Val PR", "Tr (ms)", "Inf (ms)"],
        [
            ["Logistic Regression (Q2 Ref.)", "0.7396 ± 0.0475", "0.7337", "0.7076", "0.6202", "0.8484", "0.6856", "10.60", "4.278"],
            ["Decision Tree (Tuned)", "0.6949 ± 0.0512", "0.7337", "0.6614", "0.5051", "0.7485", "0.4590", "9.95", "3.927"],
            ["Random Forest (Tuned)", "0.7156 ± 0.0496", "0.7446", "0.6517", "0.4719", "0.8212", "0.6532", "66.72", "6.694"],
            ["AdaBoost (Tuned)", "0.6725 ± 0.0488", "0.7717", "0.6957", "0.5435", "0.8157", "0.6345", "363.12", "31.504"],
            ["Gradient Boosting (Tuned)", "0.7181 ± 0.0512", "0.7717", "0.7079", "0.5714", "0.8361", "0.6706", "158.37", "4.231"]
        ],
        col_widths=[0.26, 0.15, 0.08, 0.08, 0.09, 0.09, 0.08, 0.09, 0.08], fontsize=7.0, row_h=0.018
    )

    y = draw_image(fig, ax, y, "q4_ensemble_complexity_curves.png",
        "Figure 9: Ensemble performance vs. n_estimators: (a) Random Forest and AdaBoost; (b) Gradient Boosting learning rates (Q4c, Q4d).", height=0.21)
    pdf.savefig(fig)
    plt.close(fig)

    # ================= PAGE 8: QUESTION 4e FEATURE IMPORTANCE & QUESTION 5 ROBUSTNESS/BOOTSTRAP =================
    fig, ax = new_page()
    y = 0.94
    y = draw_image(fig, ax, y, "q4_feature_importance_comparison.png",
        "Figure 10: Random Forest (a) training-set impurity importance (MDI) vs. (b) validation-set permutation importance (Q4e).", height=0.22)
    y = draw_paragraph(ax, y,
        "Two Cases Where Feature Importance Can Be Misleading (Q4e): (1) MDI Bias Toward Continuous Features: Built-in MDI gives high scores to thalach (0.1338) and chol (0.1258) because continuous columns allow many deep training splits that memorize noise; on held-out validation data, shuffling chol (-0.0338) or thalach (-0.0225) does not reduce Macro-F1. "
        "(2) Correlated Predictors: Overlapping ischemic predictors (cp, exang, oldpeak, slope) split MDI credit among themselves and substitute for each other when permuted one column at a time.")

    y = draw_section_header(ax, y, "7. Question 5 Results: Robustness, Paired Bootstrap CI & Final Selection", level=1)
    y = draw_image(fig, ax, y, "q5_robustness_curves.png",
        "Figure 11: Validation Macro-F1 under (a) additive numeric noise and (b) random missing-feature corruption (Q5b).", height=0.21)
    y = draw_image(fig, ax, y, "q5_bootstrap_ci.png",
        "Figure 12: (a) Paired bootstrap histogram for RF minus LR (B=10,000) and (b) 95% confidence interval forest plot (Q5c).", height=0.21)
    pdf.savefig(fig)
    plt.close(fig)

    # ================= PAGE 9: QUESTION 5 MULTI-CRITERIA TABLE, FINAL TEST & DISCLOSURE =================
    fig, ax = new_page()
    y = 0.94
    y = draw_table(ax, y,
        "Table 12: Multi-Criteria Selection Matrix and Weight Sensitivity Analysis (Scores on [0, 100]) [Q5d]",
        ["Candidate Model", "Perf", "Rob", "Intp", "Cost", "Simp", "W1 Base", "W2 Pred", "W3 Rob", "W4 Intp", "W5 Edge"],
        [
            ["Logistic Regression (Selected)", "72.36", "67.48", "90.0", "96.0", "92.0", "78.11 (#1)", "74.43 (#1)", "74.09 (#1)", "82.13 (#1)", "84.11 (#1)"],
            ["Decision Tree", "67.82", "63.81", "95.0", "97.0", "88.0", "75.83 (#2)", "70.84 (#3)", "71.20 (#3)", "81.67 (#2)", "82.63 (#2)"],
            ["Bernoulli Naive Bayes", "69.25", "67.94", "80.0", "98.0", "90.0", "75.48 (#3)", "72.00 (#2)", "72.21 (#2)", "77.77 (#3)", "82.00 (#3)"],
            ["k-Nearest Neighbors", "67.75", "63.03", "55.0", "75.0", "82.0", "66.81 (#4)", "67.24 (#5)", "65.43 (#6)", "64.73 (#4)", "69.79 (#4)"],
            ["Gradient Boosting", "71.30", "68.37", "45.0", "68.0", "62.0", "65.36 (#5)", "68.77 (#4)", "66.72 (#4)", "60.40 (#6)", "64.23 (#6)"],
            ["Random Forest", "68.37", "66.34", "50.0", "64.0", "70.0", "64.83 (#6)", "66.91 (#6)", "65.48 (#5)", "61.36 (#5)", "64.54 (#5)"]
        ],
        col_widths=[0.24, 0.06, 0.06, 0.06, 0.06, 0.06, 0.09, 0.09, 0.09, 0.09, 0.10], fontsize=6.9, row_h=0.018
    )

    y = draw_table(ax, y,
        "Table 13: Final Evaluation of Frozen Candidates on the Untouched Held-Out Test Set (N_test = 184) [Q5e]",
        ["Frozen Candidate Model", "Test Acc", "Macro-F1", "C0 Prec", "C0 Rec", "C1 Prec", "C1 Rec", "C1 F1", "ROC-AUC", "PR-AUC", "TN/FP/FN/TP"],
        [
            ["Dummy Baseline (Majority)", "0.7337", "0.4232", "0.7337", "1.0000", "0.0000", "0.0000", "0.0000", "0.5000", "0.2663", "135/0/49/0"],
            ["Logistic Regression (Selected)", "0.7880", "0.7599", "0.9286", "0.7704", "0.5694", "0.8367", "0.6777", "0.8676", "0.6639", "104/31/8/41"],
            ["Decision Tree (Tuned)", "0.7772", "0.7203", "0.8561", "0.8370", "0.5769", "0.6122", "0.5941", "0.7998", "0.5354", "113/22/19/30"],
            ["Bernoulli Naive Bayes", "0.7609", "0.7176", "0.8760", "0.7852", "0.5397", "0.6939", "0.6071", "0.8215", "0.5662", "106/29/15/34"],
            ["Random Forest (Tuned)", "0.8043", "0.7072", "0.8194", "0.9407", "0.7241", "0.4286", "0.5385", "0.8609", "0.6691", "127/8/28/21"],
            ["Gradient Boosting (Tuned)", "0.7826", "0.6746", "0.8065", "0.9259", "0.6552", "0.3878", "0.4872", "0.8656", "0.6230", "125/10/30/19"],
            ["k-Nearest Neighbors", "0.7446", "0.6280", "0.7895", "0.8889", "0.5312", "0.3469", "0.4198", "0.7544", "0.5415", "120/15/32/17"]
        ],
        col_widths=[0.24, 0.07, 0.08, 0.07, 0.07, 0.07, 0.07, 0.07, 0.08, 0.07, 0.11], fontsize=6.9, row_h=0.018
    )

    y = draw_paragraph(ax, y,
        "Final Test Evaluation and Limitations (Q5e): On the untouched test set (N = 184), frozen Cost-Sensitive Logistic Regression achieved the highest Test Macro-F1 (0.7599), "
        "highest Test ROC-AUC (0.8676), and highest Test Class-1 Recall (83.67%, catching 41/49 severe CAD cases). Random Forest achieved the highest Test Accuracy (80.43%) and Test PR-AUC (0.6691) "
        "with ROC-AUC = 0.8609, showing strong probability ranking but conservative default 0.50 thresholding on an imbalanced target. Study limitations include MNAR missingness across hospitals, "
        "grouping single-vessel disease (num=1) with healthy controls (num=0), historical dataset drift (1988 cardiac protocols), and finite holdout size (n=184).")

    y = draw_section_header(ax, y, "8. LLM Usage Disclosure & 9. Reproducibility Appendix", level=1)
    y = draw_paragraph(ax, y,
        "LLM Usage Disclosure (Coding, Debugging, and Environment Setup Only): In accordance with the CENG 463 academic integrity policy, LLM assistance was used solely for coding, debugging, and environment setup: "
        "(1) resolving an SSL certificate error in urllib.request and parsing quote-delimited car names in auto-mpg.data (Prompt: 'How to parse UCI auto-mpg.data in Python where numeric columns are whitespace-separated but car_name is in quotes?'); "
        "(2) implementing get_feature_names_out on the custom ClinicalZeroToNaN transformer inside ColumnTransformer (Prompt: 'AttributeError: Estimator zero_to_nan does not provide get_feature_names_out inside sklearn Pipeline...'); "
        "and (3) vectorizing the 10,000-resample paired bootstrap Macro-F1 calculation in NumPy (Prompt: 'How can I speed up a 10,000-iteration paired bootstrap CI for binary Macro-F1 in NumPy?'). "
        "All experiments were executed locally via run_all_experiments.py (SEED = 42), and all scientific interpretations were written from the actual experimental outputs.")
    y = draw_paragraph(ax, y,
        "Reproducibility Appendix: (1) python -m venv .venv && .\\.venv\\Scripts\\Activate.ps1 && pip install -r requirements.txt  "
        "(2) python run_all_experiments.py  (3) jupyter lab CENG463_Midterm_Notebook.ipynb  (4) pdflatex CENG463_Midterm_Report.tex. "
        "Environment: Windows 11 (10.0.26200), Intel Core x86_64 CPU, Python 3.13.16, scikit-learn 1.9.1, numpy 2.5.5, pandas 3.1.1, scipy 1.18.1.")
    pdf.savefig(fig)
    plt.close(fig)

print("Compiled PDF report successfully:", PDF_PATH)
