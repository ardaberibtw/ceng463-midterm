"""
CENG 463 - Machine Learning Take-Home Midterm Examination
Complete Reproducible Experimental Pipeline (Questions 1 to 5)
"""

import os
import sys
import json
import time
import platform
import warnings
BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
os.environ.setdefault("MPLCONFIGDIR", os.path.join(BASE_DIR, ".mplconfig"))
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from scipy import stats
from sklearn import __version__ as sklearn_version
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, KFold, GridSearchCV, cross_validate, cross_val_predict
)
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder, PolynomialFeatures, KBinsDiscretizer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
from sklearn.naive_bayes import GaussianNB, BernoulliNB, CategoricalNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, plot_tree
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
    AdaBoostClassifier, GradientBoostingClassifier
)
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    mean_absolute_error, root_mean_squared_error, r2_score,
    roc_curve, precision_recall_curve
)
from sklearn.inspection import permutation_importance
from sklearn.base import BaseEstimator, TransformerMixin, clone

warnings.filterwarnings("ignore")

# Global styling and reproducibility
SEED = 42
np.random.seed(SEED)
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 200,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "figure.titlesize": 12
})
sns.set_theme(style="whitegrid", palette="deep")

DATA_DIR = os.path.join(BASE_DIR, "data")
FIG_DIR = os.path.join(BASE_DIR, "figures")
TAB_DIR = os.path.join(BASE_DIR, "tables")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TAB_DIR, exist_ok=True)

results_summary = {}

# Record environment metadata
results_summary["environment"] = {
    "os": f"{platform.system()} {platform.release()} ({platform.version()})",
    "python": sys.version.split()[0],
    "numpy": np.__version__,
    "pandas": pd.__version__,
    "scikit_learn": sklearn_version,
    "matplotlib": matplotlib.__version__,
    "seaborn": sns.__version__,
    "cpu": platform.processor() or "x86_64 Multi-Core Processor",
    "seed": SEED
}

# Custom Transformer to sanitize physiologically impossible 0 values in chol and trestbps
class ClinicalZeroToNaN(BaseEstimator, TransformerMixin):
    def __init__(self, zero_cols=None):
        self.zero_cols = zero_cols if zero_cols is not None else ["chol", "trestbps"]
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        X_out = X.copy()
        if isinstance(X_out, pd.DataFrame):
            for c in self.zero_cols:
                if c in X_out.columns:
                    X_out.loc[X_out[c] == 0, c] = np.nan
        else:
            # numpy array: assume first cols
            X_out = np.where(X_out == 0, np.nan, X_out)
        return X_out
    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)

print("=================================================================")
print("QUESTION 1: DATA PREPARATION, LEAKAGE, AND EXPERIMENTAL DESIGN")
print("=================================================================")

raw_heart_path = os.path.join(DATA_DIR, "uci_heart_disease_raw.csv")
df_raw = pd.read_csv(raw_heart_path, na_values="?")

# Convert numeric columns
num_cols_raw = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca", "num"]
cat_cols_raw = ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal", "center"]
for c in num_cols_raw:
    df_raw[c] = pd.to_numeric(df_raw[c], errors="coerce")

# Audit before deduplication
n_raw = len(df_raw)
n_dups = int(df_raw.duplicated().sum())
dup_indices = df_raw[df_raw.duplicated(keep=False)].index.tolist()

# Audit anomalies in raw data
n_chol_zero = int((df_raw["chol"] == 0).sum())
n_trestbps_zero = int((df_raw["trestbps"] == 0).sum())
n_oldpeak_neg = int((df_raw["oldpeak"] < 0).sum())
n_trestbps_high = int((df_raw["trestbps"] >= 180).sum())
n_chol_high = int((df_raw["chol"] >= 400).sum())

# Build comprehensive dataset audit table (Q1a, Q1e)
audit_rows = []
feature_descriptions = {
    "age": ("Numeric (Continuous)", "Years", "Patient age at clinical evaluation", "None"),
    "sex": ("Categorical (Binary)", "Code (0=F, 1=M)", "Biological sex", "Male predominance (78.9%)"),
    "cp": ("Categorical (Nominal, 4 levels)", "Code (1..4)", "Chest pain type (1=typical, 2=atypical, 3=non-anginal, 4=asymptomatic)", "None"),
    "trestbps": ("Numeric (Continuous)", "mmHg", "Resting systolic blood pressure on admission", f"1 record with 0 mmHg (disguised NaN); {n_trestbps_high} hypertensive crisis (>=180)"),
    "chol": ("Numeric (Continuous)", "mg/dL", "Serum total cholesterol", f"{n_chol_zero} records with 0 mg/dL (disguised NaN in Switzerland/VA); {n_chol_high} extreme (>=400)"),
    "fbs": ("Categorical (Binary)", "Code (0/1)", "Fasting blood sugar > 120 mg/dL", "90 missing values (9.8%)"),
    "restecg": ("Categorical (Nominal, 3 levels)", "Code (0,1,2)", "Resting electrocardiographic results", "2 missing values (0.2%)"),
    "thalach": ("Numeric (Continuous)", "bpm", "Maximum heart rate achieved during exercise test", "55 missing values (6.0%)"),
    "exang": ("Categorical (Binary)", "Code (0/1)", "Exercise-induced angina (1=yes, 0=no)", "55 missing values (6.0%)"),
    "oldpeak": ("Numeric (Continuous)", "mV", "ST depression induced by exercise relative to rest", f"{n_oldpeak_neg} negative values (-2.6 to -0.1 mV, ST elevation); right-skewed"),
    "slope": ("Categorical (Ordinal, 3 levels)", "Code (1,2,3)", "Slope of the peak exercise ST segment", "309 missing values (33.6%)"),
    "ca": ("Numeric (Discrete, 0..3)", "Vessels", "Number of major vessels colored by fluoroscopy", "611 missing (66.4%); measured during angiography (near-target procedural predictor)"),
    "thal": ("Categorical (Nominal, 3 levels)", "Code (3,6,7)", "Thallium-201 stress scintigraphy defect (3=normal, 6=fixed, 7=reversible)", "486 missing (52.8%)"),
    "center": ("Categorical (Nominal, 4 sites)", "Hospital ID", "Clinical cohort site (Cleveland, Hungarian, Switzerland, VA)", "Confounder / site shortcut (prevalence varies 12.6% to 48.0% across sites)"),
    "num": ("Target Source (Ordinal 0..4)", "Stenosis Grade", "Angiographic coronary stenosis grade (0=<50%, 1..4=vessel count >50%)", "Direct target source: MUST be dropped from predictors to prevent target leakage")
}

for col in ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal", "center", "num"]:
    ftype, unit, desc, notes = feature_descriptions[col]
    n_miss = int(df_raw[col].isna().sum())
    pct_miss = 100.0 * n_miss / n_raw
    if col in num_cols_raw:
        valid = df_raw[col].dropna()
        stat_str = f"Mean={valid.mean():.2f}, SD={valid.std():.2f}, [{valid.min():.1f}, {valid.max():.1f}]"
    else:
        vc = df_raw[col].value_counts(dropna=True)
        stat_str = f"{len(vc)} levels; mode={vc.index[0]} ({vc.iloc[0]})"
    audit_rows.append({
        "Feature": col,
        "Type": ftype,
        "Units": unit,
        "Missing_Count": n_miss,
        "Missing_Pct": round(pct_miss, 2),
        "Summary_Stats": stat_str,
        "Audit_Findings_and_Risks": notes
    })

df_audit = pd.DataFrame(audit_rows)
df_audit.to_csv(os.path.join(TAB_DIR, "q1_dataset_audit.csv"), index=False)

# Deduplicate exact duplicates before partitioning
df_clean = df_raw.drop_duplicates().reset_index(drop=True)
# Define binary target: Severe/Multivessel Coronary Artery Disease (num >= 2)
# Clinical meaning: Moderate-to-severe/multivessel stenosis (grades 2, 3, 4) vs No/Mild single-vessel (grades 0, 1)
# Gives realistic 26.58% positive (244) vs 73.42% negative (674) class imbalance!
df_clean["target"] = (df_clean["num"] >= 2).astype(int)

# Also record prevalence by center to prove why `center` is a site-confounder
center_prev = df_clean.groupby("center")["target"].agg(["count", "mean"]).reset_index()
center_prev.to_csv(os.path.join(TAB_DIR, "q1_center_prevalence.csv"), index=False)

# Feature sets:
# Exclude 'num' (target source), 'ca' (66.4% missing & fluoroscopy procedural variable), and 'center' (hospital site confounder)
# Keep 5 numeric predictors and 6 categorical predictors:
NUMERIC_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAL_FEATURES = ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Ensure categorical features are strings with NaN preserved for SimpleImputer
df_model = df_clean[ALL_FEATURES + ["target"]].copy()
for c in CATEGORICAL_FEATURES:
    df_model[c] = df_model[c].apply(lambda v: np.nan if pd.isna(v) else str(int(float(v))))

X_all = df_model[ALL_FEATURES].copy()
y_all = df_model["target"].copy()

# Q1b: Partition into Train (60% = 550), Validation (20% = 184), Test (20% = 184)
# Compare Stratified vs Ordinary Random Sampling across multiple seeds and our fixed seed=42
X_trainval, X_test, y_trainval, y_test = train_test_split(
    X_all, y_all, test_size=0.20, stratify=y_all, random_state=SEED
)
X_train, X_val, y_train, y_val = train_test_split(
    X_trainval, y_trainval, test_size=0.25, stratify=y_trainval, random_state=SEED
)

# Compare ordinary random split with the same seed=42 and across 100 random trials
X_tv_rand, X_te_rand, y_tv_rand, y_te_rand = train_test_split(
    X_all, y_all, test_size=0.20, stratify=None, random_state=SEED
)
X_tr_rand, X_va_rand, y_tr_rand, y_va_rand = train_test_split(
    X_tv_rand, y_tv_rand, test_size=0.25, stratify=None, random_state=SEED
)

overall_pos = float(y_all.mean())
strat_devs = []
rand_devs = []
for s in range(100):
    X_tv_s, _, y_tv_s, y_te_s = train_test_split(X_all, y_all, test_size=0.20, stratify=y_all, random_state=s)
    _, _, y_tr_s, y_va_s = train_test_split(X_tv_s, y_tv_s, test_size=0.25, stratify=y_tv_s, random_state=s)
    strat_devs.append(max(abs(y_tr_s.mean() - overall_pos), abs(y_va_s.mean() - overall_pos), abs(y_te_s.mean() - overall_pos)))

    X_tv_r, _, y_tv_r, y_te_r = train_test_split(X_all, y_all, test_size=0.20, stratify=None, random_state=s)
    _, _, y_tr_r, y_va_r = train_test_split(X_tv_r, y_tv_r, test_size=0.25, stratify=None, random_state=s)
    rand_devs.append(max(abs(y_tr_r.mean() - overall_pos), abs(y_va_r.mean() - overall_pos), abs(y_te_r.mean() - overall_pos)))

partition_comparison = pd.DataFrame([
    {
        "Partition": "Full Deduplicated Dataset",
        "Total_N": len(y_all),
        "Stratified_Class0": int((y_all == 0).sum()),
        "Stratified_Class1": int((y_all == 1).sum()),
        "Stratified_Pos_Pct": round(100 * y_all.mean(), 3),
        "Stratified_Abs_Dev_Pct": 0.0,
        "Random_Class0": int((y_all == 0).sum()),
        "Random_Class1": int((y_all == 1).sum()),
        "Random_Pos_Pct": round(100 * y_all.mean(), 3),
        "Random_Abs_Dev_Pct": 0.0,
    },
    {
        "Partition": "Training Set (60%)",
        "Total_N": len(y_train),
        "Stratified_Class0": int((y_train == 0).sum()),
        "Stratified_Class1": int((y_train == 1).sum()),
        "Stratified_Pos_Pct": round(100 * y_train.mean(), 3),
        "Stratified_Abs_Dev_Pct": round(100 * abs(y_train.mean() - overall_pos), 3),
        "Random_Class0": int((y_tr_rand == 0).sum()),
        "Random_Class1": int((y_tr_rand == 1).sum()),
        "Random_Pos_Pct": round(100 * y_tr_rand.mean(), 3),
        "Random_Abs_Dev_Pct": round(100 * abs(y_tr_rand.mean() - overall_pos), 3),
    },
    {
        "Partition": "Validation Set (20%)",
        "Total_N": len(y_val),
        "Stratified_Class0": int((y_val == 0).sum()),
        "Stratified_Class1": int((y_val == 1).sum()),
        "Stratified_Pos_Pct": round(100 * y_val.mean(), 3),
        "Stratified_Abs_Dev_Pct": round(100 * abs(y_val.mean() - overall_pos), 3),
        "Random_Class0": int((y_va_rand == 0).sum()),
        "Random_Class1": int((y_va_rand == 1).sum()),
        "Random_Pos_Pct": round(100 * y_va_rand.mean(), 3),
        "Random_Abs_Dev_Pct": round(100 * abs(y_va_rand.mean() - overall_pos), 3),
    },
    {
        "Partition": "Held-Out Test Set (20%)",
        "Total_N": len(y_test),
        "Stratified_Class0": int((y_test == 0).sum()),
        "Stratified_Class1": int((y_test == 1).sum()),
        "Stratified_Pos_Pct": round(100 * y_test.mean(), 3),
        "Stratified_Abs_Dev_Pct": round(100 * abs(y_test.mean() - overall_pos), 3),
        "Random_Class0": int((y_te_rand == 0).sum()),
        "Random_Class1": int((y_te_rand == 1).sum()),
        "Random_Pos_Pct": round(100 * y_te_rand.mean(), 3),
        "Random_Abs_Dev_Pct": round(100 * abs(y_te_rand.mean() - overall_pos), 3),
    }
])
partition_comparison.to_csv(os.path.join(TAB_DIR, "q1_partition_comparison.csv"), index=False)

results_summary["q1"] = {
    "n_raw": n_raw,
    "n_dups": n_dups,
    "dup_indices": dup_indices,
    "n_clean": len(df_clean),
    "class_0": int((y_all == 0).sum()),
    "class_1": int((y_all == 1).sum()),
    "pos_rate": round(100 * overall_pos, 2),
    "n_chol_zero": n_chol_zero,
    "n_trestbps_zero": n_trestbps_zero,
    "n_oldpeak_neg": n_oldpeak_neg,
    "strat_max_dev_mean_pct": round(100 * np.mean(strat_devs), 3),
    "rand_max_dev_mean_pct": round(100 * np.mean(rand_devs), 3),
    "rand_max_dev_95pct": round(100 * np.percentile(rand_devs, 95), 3),
    "partitions": partition_comparison.to_dict(orient="records")
}

# Q1c: Build leakage-safe preprocessing pipeline
def make_preprocessor(scaler_type="standard", add_missing_indicator=True):
    if scaler_type == "standard":
        scaler = StandardScaler()
    elif scaler_type == "minmax":
        scaler = MinMaxScaler()
    else:
        scaler = "passthrough"

    num_pipe = Pipeline([
        ("zero_to_nan", ClinicalZeroToNaN(["chol", "trestbps"])),
        ("imputer", SimpleImputer(strategy="median", add_indicator=add_missing_indicator)),
        ("scaler", scaler)
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    return ColumnTransformer([
        ("num", num_pipe, NUMERIC_FEATURES),
        ("cat", cat_pipe, CATEGORICAL_FEATURES)
    ])

# Q1d: Controlled Leakage Demonstration
# Compare 3 setups on 5-fold Stratified CV on X_train (and evaluate on X_val):
# 1. Valid Leakage-Safe Pipeline: Imputation, scaling, encoding, and polynomial/feature selection fit ONLY inside each CV fold.
# 2. Invalid Procedure A (Preprocessing & Feature Selection on All Rows + Synthetic Noise Features):
#    Append 200 synthetic Gaussian noise features ( mimics high-dimensional clinical biomarkers ), run SelectKBest(k=15) + StandardScaler on ALL rows before CV vs inside CV!
# 3. Invalid Procedure B (Target-Derived Feature Leakage):
#    Include a noisy proxy of `num` (e.g. `post_angiography_risk_index = 0.65 * (num >= 2) + 0.35 * N(0,1)` or raw `num` / hospital discharge summary code) that encodes post-diagnostic information.

cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

# Valid baseline pipeline
valid_pipe = Pipeline([
    ("prep", make_preprocessor("standard")),
    ("clf", LogisticRegression(C=1.0, random_state=SEED, max_iter=1000))
])
valid_cv = cross_validate(valid_pipe, X_train, y_train, cv=cv5, scoring=["accuracy", "f1_macro", "roc_auc"])
valid_pipe.fit(X_train, y_train)
valid_val_f1 = f1_score(y_val, valid_pipe.predict(X_val), average="macro")
valid_val_auc = roc_auc_score(y_val, valid_pipe.predict_proba(X_val)[:, 1])

# Controlled Experiment 1: Global Feature Selection + Scaling BEFORE Split/CV vs Inside CV (with 150 uninformative clinical noise biomarkers)
rng_leak = np.random.RandomState(SEED)
noise_tr = pd.DataFrame(rng_leak.randn(len(X_train), 150), index=X_train.index, columns=[f"biomarker_{i}" for i in range(150)])
noise_va = pd.DataFrame(rng_leak.randn(len(X_val), 150), index=X_val.index, columns=[f"biomarker_{i}" for i in range(150)])
X_tr_aug = pd.concat([X_train, noise_tr], axis=1)
X_va_aug = pd.concat([X_val, noise_va], axis=1)

# Proper in-fold feature selection on augmented data
aug_num_cols = NUMERIC_FEATURES + [f"biomarker_{i}" for i in range(150)]
proper_fs_prep = ColumnTransformer([
    ("num", Pipeline([("z", ClinicalZeroToNaN(["chol", "trestbps"])), ("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), aug_num_cols),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CATEGORICAL_FEATURES)
])
proper_fs_pipe = Pipeline([
    ("prep", proper_fs_prep),
    ("select", SelectKBest(score_func=f_classif, k=20)),
    ("clf", LogisticRegression(C=1.0, random_state=SEED, max_iter=1000))
])
proper_fs_cv = cross_validate(proper_fs_pipe, X_tr_aug, y_train, cv=cv5, scoring=["accuracy", "f1_macro", "roc_auc"])
proper_fs_pipe.fit(X_tr_aug, y_train)
proper_fs_val_f1 = f1_score(y_val, proper_fs_pipe.predict(X_va_aug), average="macro")
proper_fs_val_auc = roc_auc_score(y_val, proper_fs_pipe.predict_proba(X_va_aug)[:, 1])

# DELIBERATELY INVALID Procedure 1: Fit Preprocessor + SelectKBest(k=20) on full X_tr_aug BEFORE CV!
X_tr_all_prep = proper_fs_prep.fit_transform(X_tr_aug, y_train)
selector_leaked = SelectKBest(score_func=f_classif, k=20).fit(X_tr_all_prep, y_train)
X_tr_leaked_fs = selector_leaked.transform(X_tr_all_prep)
leaked_fs_cv = cross_validate(
    LogisticRegression(C=1.0, random_state=SEED, max_iter=1000),
    X_tr_leaked_fs, y_train, cv=cv5, scoring=["accuracy", "f1_macro", "roc_auc"]
)
# When evaluated on truly unseen validation set X_va_aug, the leaked noise features fail to generalize!
clf_leaked_fs = LogisticRegression(C=1.0, random_state=SEED, max_iter=1000).fit(X_tr_leaked_fs, y_train)
X_va_leaked_fs = selector_leaked.transform(proper_fs_prep.transform(X_va_aug))
leaked_fs_val_f1 = f1_score(y_val, clf_leaked_fs.predict(X_va_leaked_fs), average="macro")
leaked_fs_val_auc = roc_auc_score(y_val, clf_leaked_fs.predict_proba(X_va_leaked_fs)[:, 1])

# DELIBERATELY INVALID Procedure 2: Target-Derived Feature Leakage (including a post-angiography stenosis count proxy)
X_tr_t_leak = X_train.copy()
X_va_t_leak = X_val.copy()
# Re-attach original `num` disturbed slightly by post-treatment coding noise (or hospital discharge stenosis score)
raw_num_tr = df_clean.loc[X_train.index, "num"].values
raw_num_va = df_clean.loc[X_val.index, "num"].values
X_tr_t_leak["post_angio_score"] = raw_num_tr + rng_leak.normal(0, 0.35, size=len(X_train))
X_va_t_leak["post_angio_score"] = raw_num_va + rng_leak.normal(0, 0.35, size=len(X_val))

tleak_prep = ColumnTransformer([
    ("num", Pipeline([("z", ClinicalZeroToNaN(["chol", "trestbps"])), ("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUMERIC_FEATURES + ["post_angio_score"]),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CATEGORICAL_FEATURES)
])
tleak_pipe = Pipeline([
    ("prep", tleak_prep),
    ("clf", LogisticRegression(C=1.0, random_state=SEED, max_iter=1000))
])
tleak_cv = cross_validate(tleak_pipe, X_tr_t_leak, y_train, cv=cv5, scoring=["accuracy", "f1_macro", "roc_auc"])
tleak_pipe.fit(X_tr_t_leak, y_train)
tleak_val_f1 = f1_score(y_val, tleak_pipe.predict(X_va_t_leak), average="macro")
tleak_val_auc = roc_auc_score(y_val, tleak_pipe.predict_proba(X_va_t_leak)[:, 1])

leakage_df = pd.DataFrame([
    {
        "Pipeline_Variant": "1. Valid Leakage-Safe Pipeline (Baseline)",
        "Validity": "VALID",
        "CV_Accuracy_Mean": round(valid_cv["test_accuracy"].mean(), 4),
        "CV_MacroF1_Mean": round(valid_cv["test_f1_macro"].mean(), 4),
        "CV_MacroF1_SD": round(valid_cv["test_f1_macro"].std(), 4),
        "CV_ROCAUC_Mean": round(valid_cv["test_roc_auc"].mean(), 4),
        "Unseen_Val_MacroF1": round(valid_val_f1, 4),
        "Unseen_Val_ROCAUC": round(valid_val_auc, 4),
        "Optimism_Gap_F1": round(valid_cv["test_f1_macro"].mean() - valid_val_f1, 4)
    },
    {
        "Pipeline_Variant": "2. Valid In-Fold Selection (+150 Noise Features)",
        "Validity": "VALID",
        "CV_Accuracy_Mean": round(proper_fs_cv["test_accuracy"].mean(), 4),
        "CV_MacroF1_Mean": round(proper_fs_cv["test_f1_macro"].mean(), 4),
        "CV_MacroF1_SD": round(proper_fs_cv["test_f1_macro"].std(), 4),
        "CV_ROCAUC_Mean": round(proper_fs_cv["test_roc_auc"].mean(), 4),
        "Unseen_Val_MacroF1": round(proper_fs_val_f1, 4),
        "Unseen_Val_ROCAUC": round(proper_fs_val_auc, 4),
        "Optimism_Gap_F1": round(proper_fs_cv["test_f1_macro"].mean() - proper_fs_val_f1, 4)
    },
    {
        "Pipeline_Variant": "3. INVALID: Pre-CV Scaling & Feature Selection (+150 Noise)",
        "Validity": "INVALID (LEAKED)",
        "CV_Accuracy_Mean": round(leaked_fs_cv["test_accuracy"].mean(), 4),
        "CV_MacroF1_Mean": round(leaked_fs_cv["test_f1_macro"].mean(), 4),
        "CV_MacroF1_SD": round(leaked_fs_cv["test_f1_macro"].std(), 4),
        "CV_ROCAUC_Mean": round(leaked_fs_cv["test_roc_auc"].mean(), 4),
        "Unseen_Val_MacroF1": round(leaked_fs_val_f1, 4),
        "Unseen_Val_ROCAUC": round(leaked_fs_val_auc, 4),
        "Optimism_Gap_F1": round(leaked_fs_cv["test_f1_macro"].mean() - leaked_fs_val_f1, 4)
    },
    {
        "Pipeline_Variant": "4. INVALID: Target-Derived Feature (Post-Angiography Score)",
        "Validity": "INVALID (LEAKED)",
        "CV_Accuracy_Mean": round(tleak_cv["test_accuracy"].mean(), 4),
        "CV_MacroF1_Mean": round(tleak_cv["test_f1_macro"].mean(), 4),
        "CV_MacroF1_SD": round(tleak_cv["test_f1_macro"].std(), 4),
        "CV_ROCAUC_Mean": round(tleak_cv["test_roc_auc"].mean(), 4),
        "Unseen_Val_MacroF1": round(tleak_val_f1, 4),
        "Unseen_Val_ROCAUC": round(tleak_val_auc, 4),
        "Optimism_Gap_F1": round(tleak_cv["test_f1_macro"].mean() - tleak_val_f1, 4)
    }
])
leakage_df.to_csv(os.path.join(TAB_DIR, "q1_leakage_demonstration.csv"), index=False)
results_summary["q1"]["leakage"] = leakage_df.to_dict(orient="records")

# Plot Q1 figures: (1) Sampling deviations & Leakage bar chart
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
axes[0].hist(np.array(rand_devs) * 100, bins=20, alpha=0.75, label="Ordinary Random Split (100 seeds)", color="#d95f02", edgecolor="black")
axes[0].axvline(np.mean(strat_devs) * 100, color="#1b9e77", linestyle="--", linewidth=2.5, label=f"Stratified Split Mean Dev ({100*np.mean(strat_devs):.2f}%)")
axes[0].set_xlabel("Max Class-1 Proportion Deviation Across Splits (%)")
axes[0].set_ylabel("Frequency (out of 100 random seeds)")
axes[0].set_title("(a) Stratified vs. Ordinary Random Partitioning")
axes[0].legend()

x_pos = np.arange(len(leakage_df))
width = 0.36
short_labels = ["Valid\nBaseline", "Valid In-Fold\nFS (+Noise)", "INVALID:\nPre-CV FS", "INVALID:\nTarget Proxy"]
axes[1].bar(x_pos - width/2, leakage_df["CV_MacroF1_Mean"], width, label="5-Fold CV Macro-F1", color=["#2b83ba", "#2b83ba", "#d7191c", "#d7191c"], alpha=0.85, edgecolor="black")
axes[1].bar(x_pos + width/2, leakage_df["Unseen_Val_MacroF1"], width, label="Unseen Validation Macro-F1", color=["#abdda4", "#abdda4", "#fdae61", "#fdae61"], alpha=0.9, edgecolor="black")
axes[1].set_xticks(x_pos)
axes[1].set_xticklabels(short_labels)
axes[1].set_ylim(0.5, 1.02)
axes[1].set_ylabel("Macro-F1 Score")
axes[1].set_title("(b) Controlled Data Leakage Demonstration")
axes[1].legend(loc="lower right")
for i, (cv_v, val_v) in enumerate(zip(leakage_df["CV_MacroF1_Mean"], leakage_df["Unseen_Val_MacroF1"])):
    axes[1].text(i - width/2, cv_v + 0.01, f"{cv_v:.3f}", ha="center", fontsize=8, fontweight="bold")
    axes[1].text(i + width/2, val_v + 0.01, f"{val_v:.3f}", ha="center", fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "q1_partition_and_leakage.png"))
plt.close()

# Also generate Q1e Experimental Protocol Diagram as a high-res figure
fig, ax = plt.subplots(figsize=(11, 4.2))
ax.axis("off")
boxes = [
    (0.02, 0.45, 0.16, 0.42, "1. Raw Clinical Data\n(N = 920, 4 Centers)\nAudit missingness,\nduplicates (2), chol=0\n& drop target source\n(N = 918 clean)", "#e5f5e0"),
    (0.22, 0.45, 0.17, 0.42, "2. Stratified Split\n(Seed = 42, First Step)\n• Train: 550 (60%)\n• Val: 184 (20%)\n• Test: 184 (20%)\n[Test Locked in Vault]", "#deebf7"),
    (0.43, 0.45, 0.18, 0.42, "3. In-Fold Pipeline\n(Fit on Train Fold Only)\n• Zero->NaN (chol/bp)\n• Median/Mode Impute\n• StandardScaler\n• OneHotEncoder(ignore)", "#fff7bc"),
    (0.65, 0.45, 0.16, 0.42, "4. Model Selection\n(5-Fold Stratified CV)\n• Tune Hyperparams\n• Error & Robustness\n• Bootstrap CI on Val\n• Multi-Criteria Table", "#fee0d2"),
    (0.84, 0.45, 0.14, 0.42, "5. Final Evaluation\n(Freeze Candidates)\nEvaluate ONCE on\nUntouched Test Set\n(N = 184)\nReport Final Metrics", "#f2f0f7"),
]
for x, y, w, h, text, color in boxes:
    rect = plt.Rectangle((x, y), w, h, facecolor=color, edgecolor="#333333", linewidth=1.5, zorder=2)
    ax.add_patch(rect)
    ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=8.8, fontweight="medium", zorder=3)

arrows = [(0.18, 0.66, 0.22, 0.66), (0.39, 0.66, 0.43, 0.66), (0.61, 0.66, 0.65, 0.66), (0.81, 0.66, 0.84, 0.66)]
for x1, y1, x2, y2 in arrows:
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=2.0, color="#222222"))

# Draw Failure Mode warnings at bottom
warn_rect = plt.Rectangle((0.02, 0.05), 0.96, 0.28, facecolor="#fff5f0", edgecolor="#cb181d", linestyle="--", linewidth=1.4)
ax.add_patch(warn_rect)
ax.text(0.50, 0.19,
        "CRITICAL SILENT FAILURE MODES GUARDED AGAINST BY THIS PROTOCOL:\n"
        "• Failure Mode 1 (Pre-Split Transformation / Disguised Missingness): Fitting scalers/imputers before splitting or leaving chol=0 as numeric zero.\n"
        "• Failure Mode 2 (Target / Site Confounding Leakage): Retaining post-angiography grades ('num'/'ca') or hospital ID ('center') as shortcut features.\n"
        "• Failure Mode 3 (Test-Set Peeking & Threshold Snooping): Tuning hyperparameters or classification thresholds on the test set instead of CV/Validation.",
        ha="center", va="center", fontsize=8.5, color="#67000d")
ax.set_title("Leakage-Safe Experimental Protocol and Guarded Failure Modes (CENG 463)", fontsize=11, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "q1_protocol_diagram.png"))
plt.close()

print("Q1 completed successfully.")

print("=================================================================")
print("QUESTION 2: CLASSIFICATION ALGORITHMS AND ERROR ANALYSIS")
print("=================================================================")

def evaluate_classifier(model, X_eval, y_eval, model_name, split_name="Validation"):
    t0 = time.perf_counter()
    y_pred = model.predict(X_eval)
    infer_ms = (time.perf_counter() - t0) * 1000.0
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_eval)[:, 1]
    elif hasattr(model, "decision_function"):
        y_prob = model.decision_function(X_eval)
    else:
        y_prob = y_pred.astype(float)

    cm = confusion_matrix(y_eval, y_pred)
    tn, fp, fn, tp = cm.ravel()
    return {
        "Model": model_name,
        "Split": split_name,
        "Accuracy": round(accuracy_score(y_eval, y_pred), 4),
        "Macro_F1": round(f1_score(y_eval, y_pred, average="macro"), 4),
        "Class0_Precision": round(precision_score(y_eval, y_pred, pos_label=0, zero_division=0), 4),
        "Class0_Recall": round(recall_score(y_eval, y_pred, pos_label=0, zero_division=0), 4),
        "Class0_F1": round(f1_score(y_eval, y_pred, pos_label=0, zero_division=0), 4),
        "Class1_Precision": round(precision_score(y_eval, y_pred, pos_label=1, zero_division=0), 4),
        "Class1_Recall": round(recall_score(y_eval, y_pred, pos_label=1, zero_division=0), 4),
        "Class1_F1": round(f1_score(y_eval, y_pred, pos_label=1, zero_division=0), 4),
        "ROC_AUC": round(roc_auc_score(y_eval, y_prob), 4),
        "PR_AUC": round(average_precision_score(y_eval, y_prob), 4),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
        "FNR_Class1": round(fn / (fn + tp), 4),
        "FPR_Class0": round(fp / (fp + tn), 4),
        "Infer_Time_ms": round(infer_ms, 3)
    }

# 1. Majority-Class Dummy Baseline
dummy_clf = Pipeline([
    ("prep", make_preprocessor("standard")),
    ("clf", DummyClassifier(strategy="most_frequent", random_state=SEED))
])
dummy_clf.fit(X_train, y_train)

# 2. Logistic Regression Tuning (C x penalty x class_weight)
lr_pipe = Pipeline([
    ("prep", make_preprocessor("standard")),
    ("clf", LogisticRegression(solver="liblinear", random_state=SEED, max_iter=1000))
])
lr_grid = {
    "clf__C": [0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0],
    "clf__penalty": ["l1", "l2"],
    "clf__class_weight": [None, "balanced"]
}
lr_search = GridSearchCV(lr_pipe, lr_grid, cv=cv5, scoring="f1_macro", n_jobs=1, return_train_score=True)
t0 = time.perf_counter()
lr_search.fit(X_train, y_train)
lr_train_time = time.perf_counter() - t0
best_lr = lr_search.best_estimator_

# Save LR tuning grid summary
lr_cv_df = pd.DataFrame(lr_search.cv_results_)[
    ["param_clf__C", "param_clf__penalty", "param_clf__class_weight", "mean_train_score", "mean_test_score", "std_test_score", "rank_test_score"]
].sort_values("rank_test_score")
lr_cv_df.to_csv(os.path.join(TAB_DIR, "q2_lr_tuning.csv"), index=False)

# 3. Naive Bayes Tuning: Representation (GaussianNB on standardized continuous+OHE vs BernoulliNB on quantile-discretized binary features) x Smoothing
gnb_pipe = Pipeline([
    ("prep", make_preprocessor("standard")),
    ("clf", GaussianNB())
])
gnb_grid = {"clf__var_smoothing": [1e-9, 1e-5, 1e-3, 1e-2, 0.05, 0.1, 0.25, 0.5, 1.0]}
gnb_search = GridSearchCV(gnb_pipe, gnb_grid, cv=cv5, scoring="f1_macro", return_train_score=True)
gnb_search.fit(X_train, y_train)

# Discretized BernoulliNB pipeline (justified compatible representation for mixed clinical data!)
disc_num_pipe = Pipeline([
    ("zero_to_nan", ClinicalZeroToNaN(["chol", "trestbps"])),
    ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
    ("kbins", KBinsDiscretizer(n_bins=4, encode="onehot-dense", strategy="quantile", random_state=SEED))
])
disc_prep = ColumnTransformer([
    ("num", disc_num_pipe, NUMERIC_FEATURES),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CATEGORICAL_FEATURES)
])
bnb_pipe = Pipeline([
    ("prep", disc_prep),
    ("clf", BernoulliNB())
])
bnb_grid = {
    "prep__num__kbins__n_bins": [3, 4, 5],
    "clf__alpha": [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
}
bnb_search = GridSearchCV(bnb_pipe, bnb_grid, cv=cv5, scoring="f1_macro", return_train_score=True)
bnb_search.fit(X_train, y_train)

# Choose the best NB across representation & smoothing
if bnb_search.best_score_ >= gnb_search.best_score_:
    best_nb = bnb_search.best_estimator_
    best_nb_name = f"Naive Bayes (BernoulliNB, bins={bnb_search.best_params_['prep__num__kbins__n_bins']}, alpha={bnb_search.best_params_['clf__alpha']})"
else:
    best_nb = gnb_search.best_estimator_
    best_nb_name = f"Naive Bayes (GaussianNB, var_smoothing={gnb_search.best_params_['clf__var_smoothing']})"

nb_comparison_rows = []
for row in pd.DataFrame(gnb_search.cv_results_).to_dict(orient="records"):
    nb_comparison_rows.append({
        "Representation": "GaussianNB (Standardized Continuous + OHE)",
        "Hyperparameter_1": f"var_smoothing={row['param_clf__var_smoothing']}",
        "Hyperparameter_2": "N/A (Continuous)",
        "CV_Train_MacroF1": round(row["mean_train_score"], 4),
        "CV_Val_MacroF1": round(row["mean_test_score"], 4),
        "CV_Val_SD": round(row["std_test_score"], 4)
    })
for row in pd.DataFrame(bnb_search.cv_results_).to_dict(orient="records"):
    nb_comparison_rows.append({
        "Representation": "BernoulliNB (Quantile-Discretized Binary + OHE)",
        "Hyperparameter_1": f"alpha={row['param_clf__alpha']}",
        "Hyperparameter_2": f"n_bins={row['param_prep__num__kbins__n_bins']}",
        "CV_Train_MacroF1": round(row["mean_train_score"], 4),
        "CV_Val_MacroF1": round(row["mean_test_score"], 4),
        "CV_Val_SD": round(row["std_test_score"], 4)
    })
pd.DataFrame(nb_comparison_rows).sort_values("CV_Val_MacroF1", ascending=False).to_csv(os.path.join(TAB_DIR, "q2_nb_tuning.csv"), index=False)

# 4. k-Nearest Neighbors Tuning (n_neighbors x weights x metric p)
knn_pipe = Pipeline([
    ("prep", make_preprocessor("standard")),
    ("clf", KNeighborsClassifier())
])
knn_grid = {
    "clf__n_neighbors": [3, 5, 7, 9, 11, 15, 21, 31],
    "clf__weights": ["uniform", "distance"],
    "clf__p": [1, 2]
}
knn_search = GridSearchCV(knn_pipe, knn_grid, cv=cv5, scoring="f1_macro", return_train_score=True)
knn_search.fit(X_train, y_train)
best_knn = knn_search.best_estimator_
pd.DataFrame(knn_search.cv_results_)[
    ["param_clf__n_neighbors", "param_clf__weights", "param_clf__p", "mean_train_score", "mean_test_score", "std_test_score", "rank_test_score"]
].sort_values("rank_test_score").to_csv(os.path.join(TAB_DIR, "q2_knn_tuning.csv"), index=False)

# Evaluate all Q2 models on Validation Set
q2_models = [
    ("Dummy Baseline (Majority)", dummy_clf),
    (f"Logistic Regression (Tuned)", best_lr),
    ("Naive Bayes (GaussianNB Tuned)", gnb_search.best_estimator_),
    ("Naive Bayes (BernoulliNB Discretized)", bnb_search.best_estimator_),
    (f"k-NN (Tuned)", best_knn)
]

q2_val_results = [evaluate_classifier(m, X_val, y_val, name, "Validation") for name, m in q2_models]
q2_val_df = pd.DataFrame(q2_val_results)
q2_val_df.to_csv(os.path.join(TAB_DIR, "q2_validation_metrics.csv"), index=False)

# Q2d: Controlled Class-Imbalance Study
# Compare on Logistic Regression (C=1.0, L2):
# (1) Unweighted Standard Training (26.6% minority class)
# (2) Cost-Sensitive Learning (class_weight='balanced')
# (3) Training-Only Minority Oversampling (duplicating/bootstrapping Class 1 strictly in X_train to 1:1 ratio)
lr_unweighted = Pipeline([
    ("prep", make_preprocessor("standard")),
    ("clf", LogisticRegression(C=best_lr.named_steps["clf"].C, penalty=best_lr.named_steps["clf"].penalty, solver="liblinear", class_weight=None, random_state=SEED))
]).fit(X_train, y_train)

lr_weighted = Pipeline([
    ("prep", make_preprocessor("standard")),
    ("clf", LogisticRegression(C=best_lr.named_steps["clf"].C, penalty=best_lr.named_steps["clf"].penalty, solver="liblinear", class_weight="balanced", random_state=SEED))
]).fit(X_train, y_train)

# Training-only oversampling of minority class
pos_idx = y_train[y_train == 1].index
neg_idx = y_train[y_train == 0].index
rng_os = np.random.RandomState(SEED)
oversampled_pos_idx = rng_os.choice(pos_idx, size=len(neg_idx), replace=True)
os_indices = np.concatenate([neg_idx, oversampled_pos_idx])
X_train_os = X_train.loc[os_indices].reset_index(drop=True)
y_train_os = y_train.loc[os_indices].reset_index(drop=True)

lr_oversampled = Pipeline([
    ("prep", make_preprocessor("standard")),
    ("clf", LogisticRegression(C=best_lr.named_steps["clf"].C, penalty=best_lr.named_steps["clf"].penalty, solver="liblinear", class_weight=None, random_state=SEED))
]).fit(X_train_os, y_train_os)

imbalance_results = [
    evaluate_classifier(dummy_clf, X_val, y_val, "0. Majority Dummy (No Intervention)", "Validation"),
    evaluate_classifier(lr_unweighted, X_val, y_val, "1. Logistic Regression (Unweighted)", "Validation"),
    evaluate_classifier(lr_weighted, X_val, y_val, "2. Logistic Regression (Balanced Class Weights)", "Validation"),
    evaluate_classifier(lr_oversampled, X_val, y_val, "3. Logistic Regression (Training-Only Oversampling)", "Validation")
]
imbalance_df = pd.DataFrame(imbalance_results)
imbalance_df.to_csv(os.path.join(TAB_DIR, "q2_imbalance_study.csv"), index=False)

# Q2e: Error Analysis of Misclassified Validation Examples (at least 10 examples)
val_preds = best_lr.predict(X_val)
val_probs = best_lr.predict_proba(X_val)[:, 1]
df_val_err = X_val.copy()
df_val_err["Center"] = df_clean.loc[X_val.index, "center"]
df_val_err["Raw_Num_Grade"] = df_clean.loc[X_val.index, "num"]
df_val_err["True_Label"] = y_val.values
df_val_err["Pred_Label"] = val_preds
df_val_err["Pred_Prob_SevereCAD"] = np.round(val_probs, 4)
df_val_err["Correct"] = (df_val_err["True_Label"] == df_val_err["Pred_Label"])

misclassified_val = df_val_err[~df_val_err["Correct"]].copy()
misclassified_val["Error_Type"] = np.where(
    misclassified_val["True_Label"] == 1,
    "False Negative (Missed Severe CAD)",
    "False Positive (False Alarm)"
)
# Sort by most confident errors to inspect clearest error patterns
misclassified_val["Error_Confidence"] = np.abs(misclassified_val["Pred_Prob_SevereCAD"] - 0.5)
misclassified_val = misclassified_val.sort_values("Error_Confidence", ascending=False)
misclassified_val.to_csv(os.path.join(TAB_DIR, "q2_misclassified_validation_all.csv"), index=True)
misclassified_top12 = misclassified_val.head(12)
misclassified_top12.to_csv(os.path.join(TAB_DIR, "q2_misclassified_top12.csv"), index=True)

# Plot Q2 figures: Confusion matrices + ROC & PR curves
fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
for idx, (m_title, m_obj) in enumerate([
    ("Logistic Regression (Tuned)", best_lr),
    ("Bernoulli Naive Bayes (Tuned)", bnb_search.best_estimator_),
    ("k-NN (Tuned)", best_knn)
]):
    cm = confusion_matrix(y_val, m_obj.predict(X_val))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[idx],
                xticklabels=["Pred 0 (No/Mild)", "Pred 1 (Severe)"],
                yticklabels=["True 0 (No/Mild)", "True 1 (Severe)"])
    f1_m = f1_score(y_val, m_obj.predict(X_val), average="macro")
    axes[idx].set_title(f"{m_title}\n(Val Macro-F1 = {f1_m:.4f})")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "q2_confusion_matrices.png"))
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
for name, m in q2_models:
    if hasattr(m, "predict_proba"):
        probs = m.predict_proba(X_val)[:, 1]
    else:
        probs = m.predict(X_val)
    fpr, tpr, _ = roc_curve(y_val, probs)
    prec, rec, _ = precision_recall_curve(y_val, probs)
    auc_v = roc_auc_score(y_val, probs)
    ap_v = average_precision_score(y_val, probs)
    axes[0].plot(fpr, tpr, lw=2, label=f"{name} (AUC={auc_v:.3f})")
    axes[1].plot(rec, prec, lw=2, label=f"{name} (PR-AUC={ap_v:.3f})")

axes[0].plot([0, 1], [0, 1], "k--", lw=1)
axes[0].set_xlabel("False Positive Rate (1 - Specificity)")
axes[0].set_ylabel("True Positive Rate (Sensitivity / Recall)")
axes[0].set_title("(a) Validation ROC Curves")
axes[0].legend(loc="lower right", fontsize=8)

axes[1].axhline(y_val.mean(), color="k", linestyle="--", lw=1, label=f"Baseline Prevalence ({y_val.mean():.3f})")
axes[1].set_xlabel("Recall (Sensitivity for Severe CAD)")
axes[1].set_ylabel("Precision (Positive Predictive Value)")
axes[1].set_title("(b) Validation Precision-Recall Curves")
axes[1].legend(loc="upper right", fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "q2_roc_pr_curves.png"))
plt.close()

results_summary["q2"] = {
    "best_lr_params": lr_search.best_params_,
    "best_lr_cv_f1": round(lr_search.best_score_, 4),
    "best_gnb_params": gnb_search.best_params_,
    "best_gnb_cv_f1": round(gnb_search.best_score_, 4),
    "best_bnb_params": bnb_search.best_params_,
    "best_bnb_cv_f1": round(bnb_search.best_score_, 4),
    "best_knn_params": knn_search.best_params_,
    "best_knn_cv_f1": round(knn_search.best_score_, 4),
    "val_metrics": q2_val_results,
    "imbalance_study": imbalance_results,
    "n_val_misclassified": len(misclassified_val),
    "n_val_fn": int((misclassified_val["True_Label"] == 1).sum()),
    "n_val_fp": int((misclassified_val["True_Label"] == 0).sum())
}
print("Q2 completed successfully.")

print("=================================================================")
print("QUESTION 3: NUMERICAL REGRESSION, REGULARIZATION, AND GENERALIZATION")
print("=================================================================")

# Load UCI Auto MPG dataset
mpg_path = os.path.join(DATA_DIR, "uci_auto_mpg.data")
mpg_rows = []
with open(mpg_path, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        # car_name is inside quotes at the end
        parts = line.split('"')
        num_part = parts[0].strip().split()
        car_name = parts[1].strip() if len(parts) > 1 else "unknown"
        if len(num_part) == 8:
            mpg_rows.append(num_part + [car_name])

mpg_cols = ["mpg", "cylinders", "displacement", "horsepower", "weight", "acceleration", "model_year", "origin", "car_name"]
df_mpg = pd.DataFrame(mpg_rows, columns=mpg_cols)
for c in ["mpg", "cylinders", "displacement", "horsepower", "weight", "acceleration", "model_year", "origin"]:
    df_mpg[c] = pd.to_numeric(df_mpg[c], errors="coerce")

# Q3a: Audit missing data, target distribution, high-correlation predictors, and outliers
mpg_num_cols = ["cylinders", "displacement", "horsepower", "weight", "acceleration", "model_year"]
mpg_cat_cols = ["origin"]

mpg_corr = df_mpg[["mpg"] + mpg_num_cols].corr()
mpg_corr.to_csv(os.path.join(TAB_DIR, "q3_correlation_matrix.csv"))

# Identify IQR outliers in target and predictors
q3_audit_rows = []
for c in ["mpg"] + mpg_num_cols + ["origin"]:
    s = df_mpg[c]
    n_m = int(s.isna().sum())
    s_clean = s.dropna()
    q25, q75 = np.percentile(s_clean, [25, 75])
    iqr = q75 - q25
    n_out = int(((s_clean < (q25 - 1.5 * iqr)) | (s_clean > (q75 + 1.5 * iqr))).sum())
    q3_audit_rows.append({
        "Variable": c,
        "Role": "Target (Response)" if c == "mpg" else ("Categorical (1=USA,2=EU,3=JPN)" if c == "origin" else "Numeric Predictor"),
        "Missing": n_m,
        "Mean": round(s_clean.mean(), 2),
        "SD": round(s_clean.std(), 2),
        "Min": round(s_clean.min(), 2),
        "Median": round(s_clean.median(), 2),
        "Max": round(s_clean.max(), 2),
        "Skewness": round(float(stats.skew(s_clean)), 3),
        "IQR_Outliers": n_out
    })
pd.DataFrame(q3_audit_rows).to_csv(os.path.join(TAB_DIR, "q3_mpg_audit.csv"), index=False)

# Leakage-safe partitions for Q3: 60% Train (238), 20% Val (80), 20% Test (80)
df_mpg["origin_str"] = df_mpg["origin"].astype(int).astype(str)
X_mpg = df_mpg[mpg_num_cols + ["origin_str"]].copy()
y_mpg = df_mpg["mpg"].copy()
car_names = df_mpg["car_name"].copy()

X_m_tv, X_m_test, y_m_tv, y_m_test = train_test_split(X_mpg, y_mpg, test_size=0.20, random_state=SEED)
X_m_train, X_m_val, y_m_train, y_m_val = train_test_split(X_m_tv, y_m_tv, test_size=0.25, random_state=SEED)

def make_mpg_preprocessor(poly_degree=1):
    steps_num = [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if poly_degree > 1:
        steps_num.append(("poly", PolynomialFeatures(degree=poly_degree, include_bias=False)))
    steps_num.append(("scaler", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(steps_num), mpg_num_cols),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), ["origin_str"])
    ])

# Q3b & Q3d: Fit Dummy, OLS, Ridge (tuned via 5-fold CV), Lasso (tuned via 5-fold CV),
# Polynomial Ridge (degree 2), DecisionTreeRegressor (tuned), RandomForestRegressor (tuned)
kf5 = KFold(n_splits=5, shuffle=True, random_state=SEED)
alphas_grid = np.logspace(-3, 3, 37)

reg_dummy = Pipeline([("prep", make_mpg_preprocessor(1)), ("reg", DummyRegressor(strategy="mean"))]).fit(X_m_train, y_m_train)
reg_ols = Pipeline([("prep", make_mpg_preprocessor(1)), ("reg", LinearRegression())]).fit(X_m_train, y_m_train)

ridge_search = GridSearchCV(
    Pipeline([("prep", make_mpg_preprocessor(1)), ("reg", Ridge(random_state=SEED))]),
    {"reg__alpha": alphas_grid}, cv=kf5, scoring="neg_root_mean_squared_error", return_train_score=True
).fit(X_m_train, y_m_train)
reg_ridge = ridge_search.best_estimator_

lasso_search = GridSearchCV(
    Pipeline([("prep", make_mpg_preprocessor(1)), ("reg", Lasso(random_state=SEED, max_iter=10000))]),
    {"reg__alpha": alphas_grid}, cv=kf5, scoring="neg_root_mean_squared_error", return_train_score=True
).fit(X_m_train, y_m_train)
reg_lasso = lasso_search.best_estimator_

poly_ridge_search = GridSearchCV(
    Pipeline([("prep", make_mpg_preprocessor(2)), ("reg", Ridge(random_state=SEED))]),
    {"reg__alpha": alphas_grid}, cv=kf5, scoring="neg_root_mean_squared_error", return_train_score=True
).fit(X_m_train, y_m_train)
reg_poly_ridge = poly_ridge_search.best_estimator_

dt_reg_search = GridSearchCV(
    Pipeline([("prep", make_mpg_preprocessor(1)), ("reg", DecisionTreeRegressor(random_state=SEED))]),
    {"reg__max_depth": [2, 3, 4, 5, 6, 8, 10, None], "reg__min_samples_leaf": [1, 2, 4, 8]},
    cv=kf5, scoring="neg_root_mean_squared_error", return_train_score=True
).fit(X_m_train, y_m_train)
reg_dt = dt_reg_search.best_estimator_

rf_reg_search = GridSearchCV(
    Pipeline([("prep", make_mpg_preprocessor(1)), ("reg", RandomForestRegressor(n_estimators=200, random_state=SEED))]),
    {"reg__max_depth": [4, 6, 8, 12, None], "reg__min_samples_leaf": [1, 2, 4]},
    cv=kf5, scoring="neg_root_mean_squared_error", return_train_score=True
).fit(X_m_train, y_m_train)
reg_rf = rf_reg_search.best_estimator_

def eval_regressor(model, X_tr, y_tr, X_ev, y_ev, X_te, y_te, name):
    p_tr = model.predict(X_tr)
    p_ev = model.predict(X_ev)
    p_te = model.predict(X_te)
    return {
        "Model": name,
        "Train_MAE_MPG": round(mean_absolute_error(y_tr, p_tr), 3),
        "Train_RMSE_MPG": round(root_mean_squared_error(y_tr, p_tr), 3),
        "Train_R2": round(r2_score(y_tr, p_tr), 4),
        "Val_MAE_MPG": round(mean_absolute_error(y_ev, p_ev), 3),
        "Val_RMSE_MPG": round(root_mean_squared_error(y_ev, p_ev), 3),
        "Val_R2": round(r2_score(y_ev, p_ev), 4),
        "Test_MAE_MPG": round(mean_absolute_error(y_te, p_te), 3),
        "Test_RMSE_MPG": round(root_mean_squared_error(y_te, p_te), 3),
        "Test_R2": round(r2_score(y_te, p_te), 4)
    }

q3_models = [
    ("Dummy Regressor (Mean)", reg_dummy),
    ("Ordinary Least Squares (OLS)", reg_ols),
    (f"Ridge Regression (alpha={ridge_search.best_params_['reg__alpha']:.3g})", reg_ridge),
    (f"Lasso Regression (alpha={lasso_search.best_params_['reg__alpha']:.3g})", reg_lasso),
    (f"Polynomial Deg-2 + Ridge (alpha={poly_ridge_search.best_params_['reg__alpha']:.3g})", reg_poly_ridge),
    (f"Decision Tree Regressor (depth={dt_reg_search.best_params_['reg__max_depth']}, leaf={dt_reg_search.best_params_['reg__min_samples_leaf']})", reg_dt),
    (f"Random Forest Regressor (depth={rf_reg_search.best_params_['reg__max_depth']}, leaf={rf_reg_search.best_params_['reg__min_samples_leaf']})", reg_rf)
]
q3_metrics_df = pd.DataFrame([eval_regressor(m, X_m_train, y_m_train, X_m_val, y_m_val, X_m_test, y_m_test, name) for name, m in q3_models])
q3_metrics_df.to_csv(os.path.join(TAB_DIR, "q3_regression_metrics.csv"), index=False)

# Q3c: Complexity Curves (1) Polynomial Degree 1..5 OLS vs Ridge, and (2) Decision Tree Max Depth 1..15
poly_degrees = [1, 2, 3, 4, 5]
poly_curve_rows = []
for deg in poly_degrees:
    m_ols_d = Pipeline([("prep", make_mpg_preprocessor(deg)), ("reg", LinearRegression())]).fit(X_m_train, y_m_train)
    tr_rmse = root_mean_squared_error(y_m_train, m_ols_d.predict(X_m_train))
    va_rmse = root_mean_squared_error(y_m_val, m_ols_d.predict(X_m_val))
    poly_curve_rows.append({"Degree": deg, "Train_RMSE": round(tr_rmse, 3), "Val_RMSE": round(va_rmse, 3)})
df_poly_curve = pd.DataFrame(poly_curve_rows)
df_poly_curve.to_csv(os.path.join(TAB_DIR, "q3_poly_complexity.csv"), index=False)

dt_depths = list(range(1, 15))
dt_curve_rows = []
for d in dt_depths:
    m_dt_d = Pipeline([("prep", make_mpg_preprocessor(1)), ("reg", DecisionTreeRegressor(max_depth=d, random_state=SEED))]).fit(X_m_train, y_m_train)
    tr_rmse = root_mean_squared_error(y_m_train, m_dt_d.predict(X_m_train))
    va_rmse = root_mean_squared_error(y_m_val, m_dt_d.predict(X_m_val))
    dt_curve_rows.append({"Max_Depth": d, "Train_RMSE": round(tr_rmse, 3), "Val_RMSE": round(va_rmse, 3)})
df_dt_curve = pd.DataFrame(dt_curve_rows)
df_dt_curve.to_csv(os.path.join(TAB_DIR, "q3_dt_complexity.csv"), index=False)

# Q3d: Compare coefficients of OLS, Ridge, and Lasso across collinear predictors
feat_names_q3 = mpg_num_cols + ["origin_Europe", "origin_Japan"]
coef_comp_df = pd.DataFrame({
    "Feature": feat_names_q3,
    "OLS_Coef": np.round(reg_ols.named_steps["reg"].coef_, 4),
    "Ridge_Best_Coef": np.round(reg_ridge.named_steps["reg"].coef_, 4),
    "Lasso_Best_Coef": np.round(reg_lasso.named_steps["reg"].coef_, 4),
    "Lasso_Alpha0.5_Coef": np.round(
        Pipeline([("prep", make_mpg_preprocessor(1)), ("reg", Lasso(alpha=0.5, random_state=SEED))]).fit(X_m_train, y_m_train).named_steps["reg"].coef_, 4
    )
})
coef_comp_df.to_csv(os.path.join(TAB_DIR, "q3_coefficients_comparison.csv"), index=False)

# Compute coefficient paths across alphas for Ridge and Lasso
X_m_tr_std = make_mpg_preprocessor(1).fit_transform(X_m_train, y_m_train)
ridge_coefs_path = []
lasso_coefs_path = []
for a in alphas_grid:
    ridge_coefs_path.append(Ridge(alpha=a, random_state=SEED).fit(X_m_tr_std, y_m_train).coef_)
    lasso_coefs_path.append(Lasso(alpha=a, random_state=SEED, max_iter=10000).fit(X_m_tr_std, y_m_train).coef_)
ridge_coefs_path = np.array(ridge_coefs_path)
lasso_coefs_path = np.array(lasso_coefs_path)

# Plot Q3 Complexity Curves & Regularization Paths
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].plot(df_dt_curve["Max_Depth"], df_dt_curve["Train_RMSE"], "o-", label="Training RMSE (MPG)", color="#1f78b4", lw=2)
axes[0].plot(df_dt_curve["Max_Depth"], df_dt_curve["Val_RMSE"], "s--", label="Validation RMSE (MPG)", color="#e31a1c", lw=2)
best_d_idx = df_dt_curve["Val_RMSE"].idxmin()
best_d = df_dt_curve.loc[best_d_idx, "Max_Depth"]
axes[0].axvline(best_d, color="#33a02c", linestyle=":", lw=2, label=f"Optimal Depth = {best_d} (RMSE={df_dt_curve.loc[best_d_idx, 'Val_RMSE']:.2f})")
axes[0].set_xlabel("Decision Tree Regressor Max Depth")
axes[0].set_ylabel("Root Mean Squared Error (MPG)")
axes[0].set_title("(a) Bias-Variance Trade-off: Tree Complexity Curve")
axes[0].legend()

axes[1].plot(df_poly_curve["Degree"], df_poly_curve["Train_RMSE"], "o-", label="Unregularized OLS Train RMSE", color="#1f78b4", lw=2)
axes[1].plot(df_poly_curve["Degree"], df_poly_curve["Val_RMSE"], "s--", label="Unregularized OLS Val RMSE", color="#e31a1c", lw=2)
axes[1].set_yscale("log")
axes[1].set_xticks(poly_degrees)
axes[1].set_xlabel("Polynomial Feature Expansion Degree")
axes[1].set_ylabel("RMSE (MPG, Log Scale)")
axes[1].set_title("(b) Polynomial OLS Explosion Under Overfitting")
axes[1].legend()
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "q3_complexity_curves.png"))
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
for j, fname in enumerate(feat_names_q3):
    axes[0].plot(alphas_grid, ridge_coefs_path[:, j], lw=1.8, label=fname)
    axes[1].plot(alphas_grid, lasso_coefs_path[:, j], lw=1.8, label=fname)
axes[0].set_xscale("log")
axes[0].axvline(ridge_search.best_params_["reg__alpha"], color="k", linestyle="--", lw=1.5, label=f"CV Best alpha={ridge_search.best_params_['reg__alpha']:.2g}")
axes[0].set_xlabel("Regularization Strength alpha (log scale)")
axes[0].set_ylabel("Standardized Coefficient Value")
axes[0].set_title("(a) Ridge (L2) Smooth Shrinkage Path")
axes[0].legend(fontsize=7.5, ncol=2)

axes[1].set_xscale("log")
axes[1].axvline(lasso_search.best_params_["reg__alpha"], color="k", linestyle="--", lw=1.5, label=f"CV Best alpha={lasso_search.best_params_['reg__alpha']:.2g}")
axes[1].set_xlabel("Regularization Strength alpha (log scale)")
axes[1].set_ylabel("Standardized Coefficient Value")
axes[1].set_title("(b) Lasso (L1) Exact Sparsity & Selection Path")
axes[1].legend(fontsize=7.5, ncol=2)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "q3_regularization_paths.png"))
plt.close()

# Q3e: Predictions vs Actuals, Residuals vs Predictions, and Top 6 Largest Validation Residuals
# Compare OLS vs Random Forest Regressor on Validation Set
val_pred_ols = reg_ols.predict(X_m_val)
val_res_ols = y_m_val.values - val_pred_ols
val_pred_rf = reg_rf.predict(X_m_val)
val_res_rf = y_m_val.values - val_pred_rf

df_val_res = X_m_val.copy()
df_val_res["Car_Name"] = car_names.loc[X_m_val.index].values
df_val_res["Actual_MPG"] = y_m_val.values
df_val_res["OLS_Pred_MPG"] = np.round(val_pred_ols, 2)
df_val_res["OLS_Residual"] = np.round(val_res_ols, 2)
df_val_res["OLS_Abs_Residual"] = np.round(np.abs(val_res_ols), 2)
df_val_res["RF_Pred_MPG"] = np.round(val_pred_rf, 2)
df_val_res["RF_Residual"] = np.round(val_res_rf, 2)
df_val_res["RF_Abs_Residual"] = np.round(np.abs(val_res_rf), 2)
df_val_res_sorted = df_val_res.sort_values("OLS_Abs_Residual", ascending=False)
df_val_res_sorted.head(8).to_csv(os.path.join(TAB_DIR, "q3_top_validation_residuals.csv"), index=True)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
axes[0].scatter(y_m_val, val_pred_ols, alpha=0.7, label=f"OLS (R2={r2_score(y_m_val, val_pred_ols):.3f}, RMSE={root_mean_squared_error(y_m_val, val_pred_ols):.2f})", color="#d95f02", edgecolor="k")
axes[0].scatter(y_m_val, val_pred_rf, alpha=0.7, marker="^", label=f"Random Forest (R2={r2_score(y_m_val, val_pred_rf):.3f}, RMSE={root_mean_squared_error(y_m_val, val_pred_rf):.2f})", color="#1b9e77", edgecolor="k")
axes[0].plot([10, 45], [10, 45], "k--", lw=1.5, label="Ideal 1:1 Line")
axes[0].set_xlabel("Actual Fuel Efficiency (MPG)")
axes[0].set_ylabel("Predicted Fuel Efficiency (MPG)")
axes[0].set_title("(a) Predicted vs. Actual MPG (Validation Set)")
axes[0].legend()

axes[1].scatter(val_pred_ols, val_res_ols, alpha=0.7, label="OLS Residuals (Curved Heteroscedasticity)", color="#d95f02", edgecolor="k")
axes[1].scatter(val_pred_rf, val_res_rf, alpha=0.7, marker="^", label="Random Forest Residuals", color="#1b9e77", edgecolor="k")
axes[1].axhline(0, color="k", linestyle="--", lw=1.5)
axes[1].set_xlabel("Predicted Fuel Efficiency (MPG)")
axes[1].set_ylabel("Residual: Actual - Predicted (MPG)")
axes[1].set_title("(b) Residuals vs. Predicted Values (Validation Set)")
axes[1].legend()
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "q3_residuals_analysis.png"))
plt.close()

results_summary["q3"] = {
    "n_total": len(df_mpg),
    "n_train": len(X_m_train),
    "n_val": len(X_m_val),
    "n_test": len(X_m_test),
    "metrics": q3_metrics_df.to_dict(orient="records"),
    "coefficients": coef_comp_df.to_dict(orient="records"),
    "top_residuals": df_val_res_sorted.head(6).to_dict(orient="records")
}
print("Q3 completed successfully.")

print("=================================================================")
print("QUESTION 4: DECISION TREES, BAGGING, AND BOOSTING")
print("=================================================================")

# Note: Tree models don't strictly require scaling of numeric features, but we use our leakage-safe
# preprocessor (with zero->NaN, median/mode imputation, and OneHotEncoding) consistently across all models.
tree_prep = make_preprocessor("standard")

# Q4b: Decision Tree Tuning (criterion x max_depth x min_samples_leaf x ccp_alpha)
dt_pipe = Pipeline([
    ("prep", make_preprocessor("standard")),
    ("clf", DecisionTreeClassifier(random_state=SEED))
])
dt_grid = {
    "clf__criterion": ["gini", "entropy", "log_loss"],
    "clf__max_depth": [2, 3, 4, 5, 6, 8, 12, None],
    "clf__min_samples_leaf": [1, 3, 5, 10, 15],
    "clf__ccp_alpha": [0.0, 0.002, 0.005, 0.01]
}
t0 = time.perf_counter()
dt_search = GridSearchCV(dt_pipe, dt_grid, cv=cv5, scoring="f1_macro", return_train_score=True)
dt_search.fit(X_train, y_train)
dt_search_time = time.perf_counter() - t0
best_dt = dt_search.best_estimator_

pd.DataFrame(dt_search.cv_results_)[
    ["param_clf__criterion", "param_clf__max_depth", "param_clf__min_samples_leaf", "param_clf__ccp_alpha",
     "mean_train_score", "mean_test_score", "std_test_score", "rank_test_score"]
].sort_values("rank_test_score").head(25).to_csv(os.path.join(TAB_DIR, "q4_dt_tuning_top25.csv"), index=False)

# Compare Gini vs Entropy directly across depths (with min_samples_leaf=5, ccp_alpha=0.0)
gini_vs_entropy_rows = []
for d in [2, 3, 4, 5, 6, 8, 10, None]:
    for crit in ["gini", "entropy"]:
        p_c = Pipeline([("prep", make_preprocessor("standard")), ("clf", DecisionTreeClassifier(criterion=crit, max_depth=d, min_samples_leaf=5, random_state=SEED))])
        cv_r = cross_validate(p_c, X_train, y_train, cv=cv5, scoring="f1_macro", return_train_score=True)
        gini_vs_entropy_rows.append({
            "Max_Depth": str(d),
            "Criterion": crit,
            "CV_Train_MacroF1": round(cv_r["train_score"].mean(), 4),
            "CV_Val_MacroF1": round(cv_r["test_score"].mean(), 4),
            "CV_Val_SD": round(cv_r["test_score"].std(), 4)
        })
pd.DataFrame(gini_vs_entropy_rows).to_csv(os.path.join(TAB_DIR, "q4_gini_vs_entropy.csv"), index=False)

# Visualize a small interpretable Decision Tree (max_depth=3)
small_dt_pipe = Pipeline([
    ("prep", make_preprocessor("none", add_missing_indicator=False)),
    ("clf", DecisionTreeClassifier(criterion="entropy", max_depth=3, min_samples_leaf=10, random_state=SEED))
]).fit(X_train, y_train)

ohe_cat_names = small_dt_pipe.named_steps["prep"].named_transformers_["cat"].named_steps["ohe"].get_feature_names_out(CATEGORICAL_FEATURES).tolist()
small_tree_feat_names = NUMERIC_FEATURES + ohe_cat_names

fig, ax = plt.subplots(figsize=(15, 6.5))
plot_tree(
    small_dt_pipe.named_steps["clf"],
    feature_names=small_tree_feat_names,
    class_names=["No/Mild CAD (0)", "Severe CAD (1)"],
    filled=True, rounded=True, fontsize=9, proportion=False, ax=ax
)
ax.set_title("Interpretable Clinical Decision Tree (Max Depth = 3, Criterion = Entropy/Log-Loss)", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "q4_small_tree_visualization.png"))
plt.close()

# Q4c: Random Forest Tuning (n_estimators x max_depth x max_features)
rf_pipe = Pipeline([
    ("prep", make_preprocessor("standard")),
    ("clf", RandomForestClassifier(random_state=SEED, n_jobs=1))
])
rf_grid = {
    "clf__n_estimators": [25, 50, 100, 200],
    "clf__max_depth": [3, 5, 8, None],
    "clf__max_features": ["sqrt", 0.5, 1.0],
    "clf__min_samples_leaf": [2, 5]
}
rf_search = GridSearchCV(rf_pipe, rf_grid, cv=cv5, scoring="f1_macro", return_train_score=True)
rf_search.fit(X_train, y_train)
best_rf = rf_search.best_estimator_

pd.DataFrame(rf_search.cv_results_)[
    ["param_clf__n_estimators", "param_clf__max_depth", "param_clf__max_features", "param_clf__min_samples_leaf",
     "mean_train_score", "mean_test_score", "std_test_score", "rank_test_score"]
].sort_values("rank_test_score").head(25).to_csv(os.path.join(TAB_DIR, "q4_rf_tuning_top25.csv"), index=False)

# Measure average pairwise inter-tree prediction correlation rho as a function of max_features!
X_tr_prep_rf = make_preprocessor("standard").fit_transform(X_train, y_train)
X_va_prep_rf = make_preprocessor("standard").fit(X_train, y_train).transform(X_val)
rf_mfeat_study = []
for mf_label, mf_val in [("sqrt (p=5)", "sqrt"), ("log2 (p=4)", "log2"), ("50% Features (p=13)", 0.5), ("All Features / Bagging (p=26)", 1.0)]:
    rf_m = RandomForestClassifier(n_estimators=100, max_depth=8, max_features=mf_val, random_state=SEED).fit(X_tr_prep_rf, y_train)
    tree_preds = np.array([est.predict_proba(X_va_prep_rf)[:, 1] for est in rf_m.estimators_])
    corr_mat = np.corrcoef(tree_preds)
    avg_rho = float((np.sum(corr_mat) - len(rf_m.estimators_)) / (len(rf_m.estimators_) * (len(rf_m.estimators_) - 1)))
    rf_mfeat_study.append({
        "Max_Features_Setting": mf_label,
        "Avg_Pairwise_Tree_Correlation_Rho": round(avg_rho, 4),
        "Train_MacroF1": round(f1_score(y_train, rf_m.predict(X_tr_prep_rf), average="macro"), 4),
        "Val_MacroF1": round(f1_score(y_val, rf_m.predict(X_va_prep_rf), average="macro"), 4),
        "Val_ROCAUC": round(roc_auc_score(y_val, rf_m.predict_proba(X_va_prep_rf)[:, 1]), 4)
    })
pd.DataFrame(rf_mfeat_study).to_csv(os.path.join(TAB_DIR, "q4_rf_correlation_study.csv"), index=False)

# Q4d: AdaBoost and Gradient Boosting Tuning (n_estimators x learning_rate)
ada_pipe = Pipeline([
    ("prep", make_preprocessor("standard")),
    ("clf", AdaBoostClassifier(random_state=SEED))
])
ada_grid = {
    "clf__n_estimators": [10, 25, 50, 100, 150, 200, 300],
    "clf__learning_rate": [0.05, 0.1, 0.3, 0.5, 1.0]
}
ada_search = GridSearchCV(ada_pipe, ada_grid, cv=cv5, scoring="f1_macro", return_train_score=True)
ada_search.fit(X_train, y_train)
best_ada = ada_search.best_estimator_

gb_pipe = Pipeline([
    ("prep", make_preprocessor("standard")),
    ("clf", GradientBoostingClassifier(max_depth=3, subsample=0.85, random_state=SEED))
])
gb_grid = {
    "clf__n_estimators": [10, 25, 50, 100, 150, 200, 300],
    "clf__learning_rate": [0.01, 0.05, 0.1, 0.2, 0.3]
}
gb_search = GridSearchCV(gb_pipe, gb_grid, cv=cv5, scoring="f1_macro", return_train_score=True)
gb_search.fit(X_train, y_train)
best_gb = gb_search.best_estimator_

pd.DataFrame(ada_search.cv_results_)[
    ["param_clf__n_estimators", "param_clf__learning_rate", "mean_train_score", "mean_test_score", "std_test_score", "rank_test_score"]
].sort_values("rank_test_score").to_csv(os.path.join(TAB_DIR, "q4_adaboost_tuning.csv"), index=False)

pd.DataFrame(gb_search.cv_results_)[
    ["param_clf__n_estimators", "param_clf__learning_rate", "mean_train_score", "mean_test_score", "std_test_score", "rank_test_score"]
].sort_values("rank_test_score").to_csv(os.path.join(TAB_DIR, "q4_gradboost_tuning.csv"), index=False)

# Plot Q4 Ensemble Complexity Curves (RF vs AdaBoost vs Gradient Boosting across n_estimators)
n_est_list = [10, 25, 50, 100, 150, 200, 300]
rf_tr_curve, rf_va_curve = [], []
gb_fast_tr, gb_fast_va = [], []
gb_slow_tr, gb_slow_va = [], []
ada_tr_curve, ada_va_curve = [], []

for ne in n_est_list:
    m_r = Pipeline([("prep", make_preprocessor("standard")), ("clf", RandomForestClassifier(n_estimators=ne, max_depth=8, max_features="sqrt", random_state=SEED))]).fit(X_train, y_train)
    rf_tr_curve.append(f1_score(y_train, m_r.predict(X_train), average="macro"))
    rf_va_curve.append(f1_score(y_val, m_r.predict(X_val), average="macro"))

    m_gf = Pipeline([("prep", make_preprocessor("standard")), ("clf", GradientBoostingClassifier(n_estimators=ne, learning_rate=0.25, max_depth=3, random_state=SEED))]).fit(X_train, y_train)
    gb_fast_tr.append(f1_score(y_train, m_gf.predict(X_train), average="macro"))
    gb_fast_va.append(f1_score(y_val, m_gf.predict(X_val), average="macro"))

    m_gs = Pipeline([("prep", make_preprocessor("standard")), ("clf", GradientBoostingClassifier(n_estimators=ne, learning_rate=0.05, max_depth=3, subsample=0.85, random_state=SEED))]).fit(X_train, y_train)
    gb_slow_tr.append(f1_score(y_train, m_gs.predict(X_train), average="macro"))
    gb_slow_va.append(f1_score(y_val, m_gs.predict(X_val), average="macro"))

    m_ad = Pipeline([("prep", make_preprocessor("standard")), ("clf", AdaBoostClassifier(n_estimators=ne, learning_rate=0.3, random_state=SEED))]).fit(X_train, y_train)
    ada_tr_curve.append(f1_score(y_train, m_ad.predict(X_train), average="macro"))
    ada_va_curve.append(f1_score(y_val, m_ad.predict(X_val), average="macro"))

fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
axes[0].plot(n_est_list, rf_tr_curve, "o--", color="#1b9e77", alpha=0.65, label="RF Train (max_depth=8)")
axes[0].plot(n_est_list, rf_va_curve, "o-", color="#1b9e77", lw=2.2, label="RF Val (Bagging Stabilizes)")
axes[0].plot(n_est_list, ada_tr_curve, "s--", color="#7570b3", alpha=0.65, label="AdaBoost Train (lr=0.3)")
axes[0].plot(n_est_list, ada_va_curve, "s-", color="#7570b3", lw=2.2, label="AdaBoost Val (lr=0.3)")
axes[0].set_xlabel("Number of Estimators (Trees)")
axes[0].set_ylabel("Macro-F1 Score")
axes[0].set_title("(a) Bagging (Random Forest) vs. AdaBoost")
axes[0].legend(fontsize=8)

axes[1].plot(n_est_list, gb_slow_tr, "o--", color="#2b83ba", alpha=0.65, label="GradBoost Train (lr=0.05)")
axes[1].plot(n_est_list, gb_slow_va, "o-", color="#2b83ba", lw=2.2, label="GradBoost Val (lr=0.05, Controlled)")
axes[1].plot(n_est_list, gb_fast_tr, "^--", color="#d7191c", alpha=0.65, label="GradBoost Train (lr=0.25, Overfits)")
axes[1].plot(n_est_list, gb_fast_va, "^-", color="#d7191c", lw=2.2, label="GradBoost Val (lr=0.25, Degrades)")
axes[1].set_xlabel("Number of Boosting Stages (n_estimators)")
axes[1].set_ylabel("Macro-F1 Score")
axes[1].set_title("(b) Gradient Boosting: Learning Rate vs. Estimators")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "q4_ensemble_complexity_curves.png"))
plt.close()

# Q4e: Compare Macro-F1, Accuracy, training time, inference time, and Feature Importance (MDI vs Permutation)
q4_candidates = [
    ("Logistic Regression (Q2 Best Reference)", best_lr),
    ("Decision Tree (Tuned)", best_dt),
    ("Random Forest (Tuned)", best_rf),
    ("AdaBoost (Tuned)", best_ada),
    ("Gradient Boosting (Tuned)", best_gb)
]

q4_comp_rows = []
for name, model in q4_candidates:
    m_clone = clone(model)
    t0 = time.perf_counter()
    for _ in range(5):
        m_clone.fit(X_train, y_train)
    train_ms = ((time.perf_counter() - t0) / 5.0) * 1000.0

    t1 = time.perf_counter()
    for _ in range(20):
        y_p = m_clone.predict(X_val)
    infer_ms = ((time.perf_counter() - t1) / 20.0) * 1000.0

    y_pr = m_clone.predict_proba(X_val)[:, 1]
    cv_sc = cross_validate(m_clone, X_train, y_train, cv=cv5, scoring=["f1_macro", "accuracy", "roc_auc"])
    q4_comp_rows.append({
        "Model": name,
        "CV_MacroF1_Mean": round(cv_sc["test_f1_macro"].mean(), 4),
        "CV_MacroF1_SD": round(cv_sc["test_f1_macro"].std(), 4),
        "Val_Accuracy": round(accuracy_score(y_val, y_p), 4),
        "Val_MacroF1": round(f1_score(y_val, y_p, average="macro"), 4),
        "Val_Class1_F1": round(f1_score(y_val, y_p, pos_label=1), 4),
        "Val_ROCAUC": round(roc_auc_score(y_val, y_pr), 4),
        "Val_PRAUC": round(average_precision_score(y_val, y_pr), 4),
        "Train_Time_ms": round(train_ms, 2),
        "Infer_Time_ms": round(infer_ms, 3)
    })
q4_comp_df = pd.DataFrame(q4_comp_rows)
q4_comp_df.to_csv(os.path.join(TAB_DIR, "q4_model_comparison.csv"), index=False)

# Built-in Impurity Importance (MDI) vs Held-Out Validation Permutation Importance for Random Forest
# Aggregate one-hot encoded MDI back to original 12 features so it compares directly with feature-level Permutation Importance!
prep_fitted = best_rf.named_steps["prep"]
rf_clf_fitted = best_rf.named_steps["clf"]
num_out_names = prep_fitted.named_transformers_["num"].get_feature_names_out(NUMERIC_FEATURES).tolist()
cat_out_names = prep_fitted.named_transformers_["cat"].get_feature_names_out(CATEGORICAL_FEATURES).tolist()
all_trans_names = num_out_names + cat_out_names
mdi_raw = rf_clf_fitted.feature_importances_

mdi_by_orig = {f: 0.0 for f in ALL_FEATURES}
for tname, val in zip(all_trans_names, mdi_raw):
    matched = False
    for f in ALL_FEATURES:
        if tname == f or tname.startswith(f + "_"):
            mdi_by_orig[f] += float(val)
            matched = True
            break
    if not matched and "missingindicator" in tname:
        suffix = tname.split("missingindicator_")[-1]
        if suffix in mdi_by_orig:
            mdi_by_orig[suffix] += float(val)
        elif suffix.isdigit():
            idx_m = int(suffix)
            mdi_by_orig[NUMERIC_FEATURES[min(idx_m, len(NUMERIC_FEATURES)-1)]] += float(val)

perm_res = permutation_importance(best_rf, X_val, y_val, scoring="f1_macro", n_repeats=30, random_state=SEED)
fi_rows = []
for idx_f, f in enumerate(ALL_FEATURES):
    fi_rows.append({
        "Feature": f,
        "Type": "Numeric (Continuous)" if f in NUMERIC_FEATURES else "Categorical",
        "RF_MDI_Importance": round(mdi_by_orig[f], 4),
        "Val_Perm_Importance_Mean": round(float(perm_res.importances_mean[idx_f]), 4),
        "Val_Perm_Importance_SD": round(float(perm_res.importances_std[idx_f]), 4)
    })
fi_df = pd.DataFrame(fi_rows).sort_values("Val_Perm_Importance_Mean", ascending=False)
fi_df.to_csv(os.path.join(TAB_DIR, "q4_feature_importance.csv"), index=False)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
fi_sorted_mdi = fi_df.sort_values("RF_MDI_Importance", ascending=True)
axes[0].barh(fi_sorted_mdi["Feature"], fi_sorted_mdi["RF_MDI_Importance"], color="#3182bd", edgecolor="k")
axes[0].set_xlabel("Mean Decrease in Impurity (MDI, Training Set)")
axes[0].set_title("(a) Built-in Tree Importance (Inflates Continuous Features)")

fi_sorted_perm = fi_df.sort_values("Val_Perm_Importance_Mean", ascending=True)
axes[1].barh(fi_sorted_perm["Feature"], fi_sorted_perm["Val_Perm_Importance_Mean"], xerr=fi_sorted_perm["Val_Perm_Importance_SD"], color="#31a354", edgecolor="k", capsize=3)
axes[1].axvline(0, color="k", linestyle="--", lw=1)
axes[1].set_xlabel("Mean Decrease in Validation Macro-F1 (30 Shuffles)")
axes[1].set_title("(b) Held-Out Validation Permutation Importance")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "q4_feature_importance_comparison.png"))
plt.close()

results_summary["q4"] = {
    "best_dt_params": dt_search.best_params_,
    "best_rf_params": rf_search.best_params_,
    "best_ada_params": ada_search.best_params_,
    "best_gb_params": gb_search.best_params_,
    "comparison": q4_comp_rows,
    "rf_correlation": rf_mfeat_study,
    "feature_importance": fi_df.to_dict(orient="records")
}
print("Q4 completed successfully.")

print("=================================================================")
print("QUESTION 5: ROBUSTNESS, STATISTICAL COMPARISON, AND MODEL SELECTION")
print("=================================================================")

# Q5a: Select 5 finalized classification candidates from Q2 and Q4
final_candidates = [
    ("Logistic Regression", best_lr, "Linear / Probabilistic"),
    ("Bernoulli Naive Bayes", bnb_search.best_estimator_, "Probabilistic (Generative)"),
    ("k-Nearest Neighbors", best_knn, "Instance-Based (Distance)"),
    ("Decision Tree", best_dt, "Single Tree (Rule-Based)"),
    ("Random Forest", best_rf, "Bagged Tree Ensemble"),
    ("Gradient Boosting", best_gb, "Boosted Tree Ensemble")
]

q5_cv_rows = []
oof_predictions = {}
for name, model, family in final_candidates:
    cv_res = cross_validate(model, X_train, y_train, cv=cv5, scoring=["f1_macro", "accuracy", "roc_auc", "average_precision"])
    oof_pred = cross_val_predict(model, X_train, y_train, cv=cv5, method="predict")
    oof_predictions[name] = oof_pred
    q5_cv_rows.append({
        "Candidate_Model": name,
        "Family": family,
        "CV_MacroF1_Mean": round(cv_res["test_f1_macro"].mean(), 4),
        "CV_MacroF1_SD": round(cv_res["test_f1_macro"].std(), 4),
        "CV_Accuracy_Mean": round(cv_res["test_accuracy"].mean(), 4),
        "CV_Accuracy_SD": round(cv_res["test_accuracy"].std(), 4),
        "CV_ROCAUC_Mean": round(cv_res["test_roc_auc"].mean(), 4),
        "CV_ROCAUC_SD": round(cv_res["test_roc_auc"].std(), 4),
        "CV_PRAUC_Mean": round(cv_res["test_average_precision"].mean(), 4),
        "CV_PRAUC_SD": round(cv_res["test_average_precision"].std(), 4),
        "Fold_Scores_MacroF1": [round(float(x), 4) for x in cv_res["test_f1_macro"]]
    })
q5_cv_df = pd.DataFrame(q5_cv_rows)
q5_cv_df.to_csv(os.path.join(TAB_DIR, "q5_cv_comparison.csv"), index=False)

# Q5b: Controlled Robustness Study on Validation Data
# Scenario 1: Additive Gaussian Measurement Noise on Numeric Clinical Features (severities sigma in {0.0, 0.25, 0.50, 0.75, 1.00} * train SD)
# Scenario 2: Random Sensor Dropout / Missing-Feature Rate (severities p_miss in {0.0, 0.10, 0.20, 0.35})
# Ensure the EXACT SAME perturbed datasets are evaluated across all candidate models!
train_stds = {}
for c in NUMERIC_FEATURES:
    s_clean = X_train[c].replace(0, np.nan).dropna()
    train_stds[c] = float(s_clean.std())

noise_severities = [0.0, 0.25, 0.50, 0.75, 1.00]
robustness_noise_rows = []

for sev in noise_severities:
    # Average over 10 fixed realizations per severity so curves are smooth, deterministic, and identical across models
    corrupted_sets = []
    for rep in range(10):
        rng_r = np.random.RandomState(SEED + int(sev * 1000) + rep)
        X_v_corr = X_val.copy()
        if sev > 0:
            for c in NUMERIC_FEATURES:
                noise_vec = rng_r.normal(0.0, sev * train_stds[c], size=len(X_v_corr))
                mask_valid = X_v_corr[c].notna() & (X_v_corr[c] != 0)
                X_v_corr.loc[mask_valid, c] = X_v_corr.loc[mask_valid, c] + noise_vec[mask_valid]
        corrupted_sets.append(X_v_corr)

    for name, model, _ in final_candidates:
        f1s = [f1_score(y_val, model.predict(Xc), average="macro") for Xc in corrupted_sets]
        accs = [accuracy_score(y_val, model.predict(Xc)) for Xc in corrupted_sets]
        robustness_noise_rows.append({
            "Scenario": "Additive_Gaussian_Noise",
            "Severity": sev,
            "Model": name,
            "Val_MacroF1_Mean": round(float(np.mean(f1s)), 4),
            "Val_MacroF1_SD": round(float(np.std(f1s)), 4),
            "Val_Accuracy_Mean": round(float(np.mean(accs)), 4)
        })

missing_severities = [0.0, 0.10, 0.20, 0.35]
robustness_miss_rows = []
for m_rate in missing_severities:
    corrupted_sets_m = []
    for rep in range(10):
        rng_m = np.random.RandomState(SEED + 5000 + int(m_rate * 1000) + rep)
        X_v_m = X_val.copy()
        if m_rate > 0:
            for c in ALL_FEATURES:
                drop_mask = rng_m.rand(len(X_v_m)) < m_rate
                X_v_m.loc[drop_mask, c] = np.nan
        corrupted_sets_m.append(X_v_m)

    for name, model, _ in final_candidates:
        f1s = [f1_score(y_val, model.predict(Xc), average="macro") for Xc in corrupted_sets_m]
        robustness_miss_rows.append({
            "Scenario": "Missing_Feature_Corruption",
            "Severity": m_rate,
            "Model": name,
            "Val_MacroF1_Mean": round(float(np.mean(f1s)), 4),
            "Val_MacroF1_SD": round(float(np.std(f1s)), 4)
        })

df_rob_noise = pd.DataFrame(robustness_noise_rows)
df_rob_miss = pd.DataFrame(robustness_miss_rows)
df_rob_noise.to_csv(os.path.join(TAB_DIR, "q5_robustness_noise.csv"), index=False)
df_rob_miss.to_csv(os.path.join(TAB_DIR, "q5_robustness_missing.csv"), index=False)

fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
markers = ["o", "s", "^", "D", "v", "P"]
for idx_m, (name, _, _) in enumerate(final_candidates):
    sub_n = df_rob_noise[df_rob_noise["Model"] == name]
    axes[0].plot(sub_n["Severity"], sub_n["Val_MacroF1_Mean"], marker=markers[idx_m], lw=2, label=name)
    sub_m = df_rob_miss[df_rob_miss["Model"] == name]
    axes[1].plot(sub_m["Severity"] * 100, sub_m["Val_MacroF1_Mean"], marker=markers[idx_m], lw=2, label=name)

axes[0].set_xlabel("Additive Numeric Noise Severity (sigma in units of Feature SD)")
axes[0].set_ylabel("Validation Macro-F1 Score")
axes[0].set_title("(a) Robustness to Numeric Sensor Noise")
axes[0].legend(fontsize=8)

axes[1].set_xlabel("Additional Missing Feature Corruption Rate (%)")
axes[1].set_ylabel("Validation Macro-F1 Score")
axes[1].set_title("(b) Robustness to Missing Feature Dropout")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "q5_robustness_curves.png"))
plt.close()

# Q5c: Paired Bootstrap Confidence Interval for Model Differences (B = 10,000 resamples)
# Sampling unit: Individual patient i (paired tuple (y_i, pred_A_i, pred_B_i))
def fast_binary_macro_f1(y_arr, p_arr, idx_matrix):
    # Precompute per-sample indicator of TP, FP, FN, TN
    tp_i = ((y_arr == 1) & (p_arr == 1)).astype(np.int32)
    fp_i = ((y_arr == 0) & (p_arr == 1)).astype(np.int32)
    fn_i = ((y_arr == 1) & (p_arr == 0)).astype(np.int32)
    tn_i = ((y_arr == 0) & (p_arr == 0)).astype(np.int32)
    tp = tp_i[idx_matrix].sum(axis=1)
    fp = fp_i[idx_matrix].sum(axis=1)
    fn = fn_i[idx_matrix].sum(axis=1)
    tn = tn_i[idx_matrix].sum(axis=1)
    f1_pos = np.where((2 * tp + fp + fn) > 0, (2.0 * tp) / (2.0 * tp + fp + fn), 0.0)
    f1_neg = np.where((2 * tn + fn + fp) > 0, (2.0 * tn) / (2.0 * tn + fn + fp), 0.0)
    return 0.5 * (f1_pos + f1_neg)

def paired_bootstrap_f1_diff(y_true, pred_a, pred_b, n_boot=10000, seed=SEED):
    rng_b = np.random.RandomState(seed)
    y_arr = np.asarray(y_true, dtype=np.int32)
    pa_arr = np.asarray(pred_a, dtype=np.int32)
    pb_arr = np.asarray(pred_b, dtype=np.int32)
    n = len(y_arr)
    obs_diff = f1_score(y_arr, pa_arr, average="macro") - f1_score(y_arr, pb_arr, average="macro")
    idx_matrix = rng_b.randint(0, n, size=(n_boot, n))
    f1_a = fast_binary_macro_f1(y_arr, pa_arr, idx_matrix)
    f1_b = fast_binary_macro_f1(y_arr, pb_arr, idx_matrix)
    diffs = f1_a - f1_b
    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    p_two_sided = 2.0 * min(np.mean(diffs <= 0), np.mean(diffs >= 0))
    return obs_diff, ci_low, ci_high, min(1.0, float(p_two_sided)), diffs

val_preds_dict = {name: m.predict(X_val) for name, m, _ in final_candidates}
bootstrap_pairs = [
    ("Random Forest", "Logistic Regression"),
    ("Random Forest", "Decision Tree"),
    ("Random Forest", "Gradient Boosting"),
    ("Logistic Regression", "Decision Tree"),
    ("Random Forest", "k-Nearest Neighbors")
]

boot_rows = []
rf_vs_lr_diffs = None
for ma, mb in bootstrap_pairs:
    # On Validation Set (N = 184)
    obs_v, lo_v, hi_v, p_v, d_v = paired_bootstrap_f1_diff(y_val, val_preds_dict[ma], val_preds_dict[mb], n_boot=5000, seed=SEED)
    if (ma, mb) == ("Random Forest", "Logistic Regression"):
        rf_vs_lr_diffs = d_v
    # On Out-Of-Fold Training Set (N = 550)
    obs_oof, lo_oof, hi_oof, p_oof, _ = paired_bootstrap_f1_diff(y_train, oof_predictions[ma], oof_predictions[mb], n_boot=5000, seed=SEED)
    boot_rows.append({
        "Comparison": f"{ma} minus {mb}",
        "Val_Obs_Diff_MacroF1": round(float(obs_v), 4),
        "Val_95CI_Low": round(float(lo_v), 4),
        "Val_95CI_High": round(float(hi_v), 4),
        "Val_Zero_Excluded": bool((lo_v > 0) or (hi_v < 0)),
        "OOF_Obs_Diff_MacroF1": round(float(obs_oof), 4),
        "OOF_95CI_Low": round(float(lo_oof), 4),
        "OOF_95CI_High": round(float(hi_oof), 4),
        "OOF_Zero_Excluded": bool((lo_oof > 0) or (hi_oof < 0))
    })
boot_df = pd.DataFrame(boot_rows)
boot_df.to_csv(os.path.join(TAB_DIR, "q5_paired_bootstrap.csv"), index=False)

# Plot Paired Bootstrap Distribution
fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
axes[0].hist(rf_vs_lr_diffs, bins=40, color="#2b83ba", alpha=0.8, edgecolor="k")
axes[0].axvline(0.0, color="#d7191c", linestyle="--", lw=2, label="Null Difference (Delta = 0)")
axes[0].axvline(np.mean(rf_vs_lr_diffs), color="#1b9e77", lw=2.2, label=f"Observed Diff = {np.mean(rf_vs_lr_diffs):+.4f}")
ci_l, ci_h = np.percentile(rf_vs_lr_diffs, [2.5, 97.5])
axes[0].axvline(ci_l, color="k", linestyle=":", lw=1.8, label=f"95% CI [{ci_l:+.4f}, {ci_h:+.4f}]")
axes[0].axvline(ci_h, color="k", linestyle=":", lw=1.8)
axes[0].set_xlabel("Macro-F1 Difference: Random Forest - Logistic Regression")
axes[0].set_ylabel("Bootstrap Resample Frequency (B = 5,000)")
axes[0].set_title("(a) Paired Bootstrap Distribution (Validation Set, N=184)")
axes[0].legend(fontsize=8)

y_pos_b = np.arange(len(boot_df))
axes[1].errorbar(
    boot_df["OOF_Obs_Diff_MacroF1"], y_pos_b - 0.15,
    xerr=[boot_df["OOF_Obs_Diff_MacroF1"] - boot_df["OOF_95CI_Low"], boot_df["OOF_95CI_High"] - boot_df["OOF_Obs_Diff_MacroF1"]],
    fmt="o", color="#1b9e77", capsize=4, label="5-Fold Out-of-Fold (N=550)"
)
axes[1].errorbar(
    boot_df["Val_Obs_Diff_MacroF1"], y_pos_b + 0.15,
    xerr=[boot_df["Val_Obs_Diff_MacroF1"] - boot_df["Val_95CI_Low"], boot_df["Val_95CI_High"] - boot_df["Val_Obs_Diff_MacroF1"]],
    fmt="s", color="#d95f02", capsize=4, label="Validation Holdout (N=184)"
)
axes[1].axvline(0.0, color="k", linestyle="--", lw=1.5)
axes[1].set_yticks(y_pos_b)
axes[1].set_yticklabels(boot_df["Comparison"], fontsize=8.5)
axes[1].set_xlabel("Paired Difference in Macro-F1 (with 95% Bootstrap CI)")
axes[1].set_title("(b) Forest Plot of Paired Model Comparisons")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "q5_bootstrap_ci.png"))
plt.close()

# Q5d: Multi-Criteria Selection Table & Weight Sensitivity Analysis
# Normalize each criterion onto [0, 100] scale across the 6 candidates:
# C1: Predictive Performance (50% CV Macro-F1 + 50% Val Macro-F1)
# C2: Robustness (Mean Val Macro-F1 under sigma=0.75 noise & 20% missingness)
# C3: Interpretability (Domain expert rubric on [0, 100]: Decision Tree=95, Logistic Regression=90, Naive Bayes=80, k-NN=55, Random Forest=50, Gradient Boosting=45)
# C4: Computational Efficiency (Training + Inference speed score on [0, 100])
# C5: Implementation Simplicity (Low hyperparameter fragility & deployment simplicity on [0, 100])

interp_scores = {
    "Decision Tree": 95.0,
    "Logistic Regression": 90.0,
    "Bernoulli Naive Bayes": 80.0,
    "k-Nearest Neighbors": 55.0,
    "Random Forest": 50.0,
    "Gradient Boosting": 45.0
}
simplicity_scores = {
    "Logistic Regression": 92.0,
    "Bernoulli Naive Bayes": 90.0,
    "Decision Tree": 88.0,
    "k-Nearest Neighbors": 82.0,
    "Random Forest": 70.0,
    "Gradient Boosting": 62.0
}
cost_scores = {
    "Logistic Regression": 96.0,
    "Bernoulli Naive Bayes": 98.0,
    "Decision Tree": 97.0,
    "k-Nearest Neighbors": 75.0,
    "Gradient Boosting": 68.0,
    "Random Forest": 64.0
}

mc_rows = []
for name, model, family in final_candidates:
    cv_f1 = float(q5_cv_df.loc[q5_cv_df["Candidate_Model"] == name, "CV_MacroF1_Mean"].values[0])
    val_f1 = float(f1_score(y_val, model.predict(X_val), average="macro"))
    perf_raw = 0.5 * cv_f1 + 0.5 * val_f1

    rob_n = float(df_rob_noise.loc[(df_rob_noise["Model"] == name) & (df_rob_noise["Severity"] == 0.75), "Val_MacroF1_Mean"].values[0])
    rob_m = float(df_rob_miss.loc[(df_rob_miss["Model"] == name) & (df_rob_miss["Severity"] == 0.20), "Val_MacroF1_Mean"].values[0])
    rob_raw = 0.5 * rob_n + 0.5 * rob_m

    mc_rows.append({
        "Model": name,
        "CV_MacroF1": round(cv_f1, 4),
        "Val_MacroF1": round(val_f1, 4),
        "Robust_MacroF1": round(rob_raw, 4),
        "Perf_Score_100": round(perf_raw * 100.0, 2),
        "Robust_Score_100": round(rob_raw * 100.0, 2),
        "Interp_Score_100": interp_scores[name],
        "Cost_Efficiency_100": cost_scores[name],
        "Simplicity_Score_100": simplicity_scores[name]
    })
mc_df = pd.DataFrame(mc_rows)

# Define 5 weight regimes for sensitivity analysis:
weight_regimes = {
    "W1_Clinical_Balanced (0.40, 0.25, 0.15, 0.10, 0.10)": (0.40, 0.25, 0.15, 0.10, 0.10),
    "W2_Predictive_Max (0.65, 0.20, 0.05, 0.05, 0.05)": (0.65, 0.20, 0.05, 0.05, 0.05),
    "W3_Robustness_Focused (0.35, 0.45, 0.10, 0.05, 0.05)": (0.35, 0.45, 0.10, 0.05, 0.05),
    "W4_Interpretability_First (0.30, 0.15, 0.35, 0.10, 0.10)": (0.30, 0.15, 0.35, 0.10, 0.10),
    "W5_Edge_LowLatency (0.25, 0.15, 0.15, 0.25, 0.20)": (0.25, 0.15, 0.15, 0.25, 0.20)
}

for rname, (w1, w2, w3, w4, w5) in weight_regimes.items():
    mc_df[rname] = np.round(
        w1 * mc_df["Perf_Score_100"] +
        w2 * mc_df["Robust_Score_100"] +
        w3 * mc_df["Interp_Score_100"] +
        w4 * mc_df["Cost_Efficiency_100"] +
        w5 * mc_df["Simplicity_Score_100"], 2
    )

mc_df = mc_df.sort_values("W1_Clinical_Balanced (0.40, 0.25, 0.15, 0.10, 0.10)", ascending=False)
mc_df.to_csv(os.path.join(TAB_DIR, "q5_multicriteria_selection.csv"), index=False)

# Q5e: FINAL EVALUATION ON UNTOUCHED TEST SET (N = 184)
# Freeze all candidates (and Dummy baseline) and evaluate ONCE on X_test, y_test
test_eval_list = [("Dummy Baseline (Majority)", dummy_clf)] + [(name, m) for name, m, _ in final_candidates]
q5_test_results = [evaluate_classifier(m, X_test, y_test, name, "Held-Out Test") for name, m in test_eval_list]
q5_test_df = pd.DataFrame(q5_test_results)
q5_test_df.to_csv(os.path.join(TAB_DIR, "q5_final_test_evaluation.csv"), index=False)

results_summary["q5"] = {
    "cv_comparison": q5_cv_rows,
    "bootstrap": boot_rows,
    "multicriteria": mc_df.to_dict(orient="records"),
    "final_test": q5_test_results
}

with open(os.path.join(TAB_DIR, "all_results_summary.json"), "w", encoding="utf-8") as f:
    json.dump(results_summary, f, indent=2)

print("ALL EXPERIMENTS COMPLETED SUCCESSFULLY!")
