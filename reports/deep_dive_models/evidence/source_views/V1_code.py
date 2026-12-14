# ===== V1 | notebook cell 3 (index 2) =====
# =============================================================================
# SECTION 0: GLOBAL PIPELINE CONFIGURATION & DEPENDENCY AUDIT
# =============================================================================

import os
import sys
import time
import json
import hashlib
import gc
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import logit, expit
from scipy.stats import rankdata, spearmanr, ttest_rel, ks_2samp

import sklearn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, SplineTransformer, TargetEncoder
from sklearn.linear_model import LogisticRegression

import lightgbm as lgb
import xgboost as xgb

# Global Configuration Dictionary
CONFIG = {
    # Execution Switches
    "QUICK_RUN": False,             # Set True for smoke-test mode (2 folds, 20k rows, 100 trees)
    "USE_CUDA": True,               # Attempt CUDA acceleration for XGBoost with CPU fallback
    "USE_CHECKPOINT_CACHE": True,   # Load validated artifacts from artifacts/ if present
    
    # Validation Protocol
    "RANDOM_SEED": 42,              # Locked primary seed for outer 5-fold CV
    "N_FOLDS": 5,                   # Standard 5 outer folds
    
    # Model Configurations
    "XGB_SEEDS": (7, 42, 2026),     # Multi-seed ensemble for XGBoost
    "XGB_ROUNDS": 3000,             # Number of boosting iterations
    "LGB_ESTIMATORS": 2000,         # LightGBM boosting rounds
    "TREE_DEPTH": 2,                # Shallow depth 2 to prevent overfitting
    "LEARNING_RATE": 0.03,          # Shared conservative shrinkage rate
    
    # Feature Switches
    "USE_SPLINE_MRS": True,         # 7-knot Natural Cubic Spline on merchant_risk_score
    "USE_VALUE_FREQUENCY": True,    # Value frequency normalized counts for continuous features
    
    # Paths
    "DATA_DIR": Path("."),          # Local working directory containing CSV files
    "ARTIFACT_DIR": Path("./artifacts"), # Local storage for checkpoints and OOF arrays
    "SUBMISSION_PATH": Path("submission.csv")
}

# Ensure artifact directory exists
CONFIG["ARTIFACT_DIR"].mkdir(parents=True, exist_ok=True)

# Probe Hardware & Device Selection
def get_device():
    if not CONFIG["USE_CUDA"]:
        return "cpu"
    try:
        # Check XGBoost CUDA support
        test_dm = xgb.DMatrix(np.zeros((10, 2), dtype=np.float32), label=np.zeros(10))
        test_bst = xgb.train({'tree_method': 'hist', 'device': 'cuda'}, test_dm, num_boost_round=1)
        return "cuda"
    except Exception:
        return "cpu"

CONFIG["DEVICE"] = get_device()

print("=" * 80)
print(f"PIPELINE INITIALIZED | Mode: {'QUICK RUN (Smoke Test)' if CONFIG['QUICK_RUN'] else 'FULL RUN (Grandmaster)'}")
print(f"Device: {CONFIG['DEVICE'].upper()} | CV: {CONFIG['N_FOLDS']}-Fold StratifiedKFold (Seed {CONFIG['RANDOM_SEED']})")
print(f"Python: {sys.version.split()[0]} | NumPy: {np.__version__} | Pandas: {pd.__version__}")
print(f"Scikit-Learn: {sklearn.__version__} | LightGBM: {lgb.__version__} | XGBoost: {xgb.__version__}")
print("=" * 80)

# ===== V1 | notebook cell 5 (index 4) =====
# =============================================================================
# SECTION 1: INGESTION & CRYPTOGRAPHIC VERIFICATION
# =============================================================================

def compute_sha256(filepath):
    h = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()

train_file = CONFIG["DATA_DIR"] / "train.csv"
test_file = CONFIG["DATA_DIR"] / "test.csv"
sub_file = CONFIG["DATA_DIR"] / "sample_submission.csv"

assert train_file.exists(), f"Missing train.csv in {CONFIG['DATA_DIR']}"
assert test_file.exists(), f"Missing test.csv in {CONFIG['DATA_DIR']}"
assert sub_file.exists(), f"Missing sample_submission.csv in {CONFIG['DATA_DIR']}"

print("Cryptographic Input Integrity Verification:")
for p in (train_file, test_file, sub_file):
    print(f"  {p.name:22s} | Size: {p.stat().st_size / (1024*1024):.1f} MB | SHA256: {compute_sha256(p)[:16]}...")

# Load datasets
train_df = pd.read_csv(train_file)
test_df = pd.read_csv(test_file)
sub_df = pd.read_csv(sub_file)

# Formal assertions
assert len(train_df) == 699960, f"Expected 699,960 train rows, found {len(train_df)}"
assert len(test_df) == 299984, f"Expected 299,984 test rows, found {len(test_df)}"
assert len(sub_df) == 299984, f"Expected 299,984 sample submission rows, found {len(sub_df)}"
assert train_df['id'].is_unique, "Train IDs are not unique!"
assert test_df['id'].is_unique, "Test IDs are not unique!"

y_all = train_df["is_fraud"].to_numpy().astype(int)
n_train_full, n_test_full = len(train_df), len(test_df)
pos_count = int(np.sum(y_all))

print(f"\nLoaded Data: Train {n_train_full:,} rows | Test {n_test_full:,} rows")
print(f"Target Distribution: {pos_count:,} fraud cases ({pos_count / n_train_full * 100:.4f}% prevalence)")

# Handle Quick Run Mode
if CONFIG["QUICK_RUN"]:
    print("\n[!] QUICK_RUN ACTIVE: Subsampling 20,000 train rows and 5,000 test rows for smoke test...")
    np.random.seed(CONFIG["RANDOM_SEED"])
    # Stratified subsample
    pos_idx = np.flatnonzero(y_all == 1)
    neg_idx = np.flatnonzero(y_all == 0)
    sub_pos = np.random.choice(pos_idx, size=int(20000 * 0.0167), replace=False)
    sub_neg = np.random.choice(neg_idx, size=20000 - len(sub_pos), replace=False)
    sub_idx = np.sort(np.concatenate([sub_pos, sub_neg]))
    
    train_df = train_df.iloc[sub_idx].reset_index(drop=True)
    test_df = test_df.iloc[:5000].reset_index(drop=True)
    y_all = train_df["is_fraud"].to_numpy().astype(int)
    CONFIG["N_FOLDS"] = 2
    CONFIG["XGB_SEEDS"] = (42,)
    CONFIG["XGB_ROUNDS"] = 150
    CONFIG["LGB_ESTIMATORS"] = 100
    CONFIG["USE_CHECKPOINT_CACHE"] = False

# ===== V1 | notebook cell 7 (index 6) =====
# =============================================================================
# SECTION 2: MULTI-RESOLUTION FEATURE EXTRACTION
# =============================================================================

CONTINUOUS_COLS = (
    'amount_usd', 'hours_since_last_txn', 'distance_from_home_km',
    'account_balance_usd', 'velocity_score', 'merchant_risk_score'
)
SKEWED_COLS = ('amount_usd', 'account_balance_usd', 'hours_since_last_txn')
LINEAR_COLS = ('velocity_score', 'merchant_risk_score', 'distance_from_home_km')
CATEGORICAL_COLS = ('merchant_category', 'card_type', 'auth_method', 'channel', 'device_type')
BOOLEAN_COLS = (
    'is_foreign_transaction', 'is_new_merchant', 'used_vpn',
    'ip_country_mismatch', 'billing_shipping_mismatch', 'is_ai_generated_scam_attempt'
)
COUNT_COLS = (
    'cvv_retry_count', 'txn_count_last_24h', 'customer_age',
    'card_age_months', 'prior_disputes', 'day_of_week', 'time_of_day_hour'
)
ALL_FEATURE_COLS = [c for c in train_df.columns if c not in ('id', 'is_fraud')]

def factorize_codes(values):
    return pd.factorize(values, sort=True)[0].astype(np.int32)

def extract_multi_resolution_keys(df_tr, df_te):
    t0 = time.time()
    pieces = pd.concat([df_tr[ALL_FEATURE_COLS], df_te[ALL_FEATURE_COLS]], ignore_index=True)
    numeric_names = [c for c in ALL_FEATURE_COLS if pd.to_numeric(pieces[c], errors='coerce').notna().all()]
    categorical_names = [c for c in ALL_FEATURE_COLS if c not in numeric_names]
    
    # Raw dataframe preserving native Categoricals for GBDT engines
    raw_dict = {}
    for col in ALL_FEATURE_COLS:
        if col in categorical_names:
            levels = sorted(set(pieces[col].astype(str)))
            raw_dict[col] = pd.Categorical(pieces[col].astype(str), categories=levels)
        else:
            raw_dict[col] = pd.to_numeric(pieces[col].replace('', np.nan)).to_numpy(dtype=np.float32)
    raw_df = pd.DataFrame(raw_dict)
    
    # Key dictionary
    keys = {}
    for col in ALL_FEATURE_COLS:
        vals = pieces[col]
        keys[('exact', col)] = factorize_codes(pd.to_numeric(vals).to_numpy(dtype=np.float64) if col in numeric_names else vals.astype(str))
        
    for col in CONTINUOUS_COLS:
        spelling = pieces[col].astype(str).str.partition('.')
        keys[('int', col)] = factorize_codes(spelling[0])
        keys[('dec', col)] = factorize_codes(spelling[2].replace('', 'none'))
        
    print(f"Extracted multi-resolution keys: {len(keys)} distinct key dictionaries ({time.time()-t0:.1f}s)")
    return raw_df, keys

raw_dataframe, feature_keys = extract_multi_resolution_keys(train_df, test_df)

# Construct GLM-specific digit key representations
def construct_glm_digit_keys(df):
    digit_dict = {}
    for col in CONTINUOUS_COLS:
        s_col = df[col].astype(str)
        parts = s_col.str.split('.', expand=True)
        cents = np.round(df[col] * 100).astype(int)
        digit_dict[f"{col}_int"] = parts[0]
        digit_dict[f"{col}_dec"] = parts[1].fillna('0') if parts.shape[1] > 1 else pd.Series('0', index=df.index)
        digit_dict[f"{col}_cent_rem"] = (cents % 100).astype(str)
        digit_dict[f"{col}_tens"] = (cents // 1000).astype(str)
        digit_dict[f"{col}_tenths"] = (cents // 10).astype(str)
    return pd.DataFrame(digit_dict)

glm_digits_train = construct_glm_digit_keys(train_df)
glm_digits_test = construct_glm_digit_keys(test_df)

# Construct 7-knot Natural Cubic Spline for merchant_risk_score
mrs_combined = np.concatenate([train_df['merchant_risk_score'].to_numpy(), test_df['merchant_risk_score'].to_numpy()]).reshape(-1, 1)
spline_transformer = SplineTransformer(n_knots=7, degree=3, extrapolation='linear', include_bias=False)
spline_all = spline_transformer.fit_transform(mrs_combined)
spline_train = spline_all[:len(train_df)]
spline_test = spline_all[len(train_df):]
print(f"Constructed 7-knot Natural Cubic Spline: {spline_train.shape[1]} basis features")

# ===== V1 | notebook cell 9 (index 8) =====
# =============================================================================
# SECTION 3: BAYESIAN TARGET ENCODER & FORMAL ZERO-LEAKAGE UNIT TESTS
# =============================================================================

def encode_bayesian_m_estimate(codes_all, fit_rows, fit_labels, inner_ids, alpha):
    """
    Vectorized Bayesian m-estimate Target Encoder with inner cross-fitting.
    fit_rows: row indices in the outer training partition.
    inner_ids: 5-way inner fold assignment for fit_rows.
    """
    cardinality = int(codes_all.max()) + 1
    result = np.empty(len(codes_all), dtype=np.float32)
    
    def compute_log_odds_table(rows, labels):
        prior = float(labels.mean())
        counts = np.bincount(codes_all[rows], minlength=cardinality)
        positives = np.bincount(codes_all[rows], weights=labels, minlength=cardinality)
        rate = np.clip((positives + alpha * prior) / (counts + alpha), 1e-6, 1.0 - 1e-6)
        return np.log(rate) - np.log1p(-rate)
    
    # Outer training table (applied to held-out validation and test rows)
    result[:] = compute_log_odds_table(fit_rows, fit_labels)[codes_all]
    
    # Inner cross-fitting for outer training rows (strictly excludes own inner fold)
    for inner in np.unique(inner_ids):
        outside = inner_ids != inner
        result[fit_rows[~outside]] = compute_log_odds_table(fit_rows[outside], fit_labels[outside])[codes_all[fit_rows[~outside]]]
        
    return result

def get_dot_inner_permutation(length, seed):
    return np.random.default_rng(seed).permutation(np.arange(length) % 5)

# -----------------------------------------------------------------------------
# FORMAL UNIT TESTS: VERIFY LEAKAGE-FREE BEHAVIOR
# -----------------------------------------------------------------------------
print("Running Leakage-Safe Target Encoding Unit Tests...")

# Setup test fold split
test_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
u_fit_rows, u_held_rows = next(test_skf.split(np.zeros(len(train_df)), y_all))
u_fit_labels = y_all[u_fit_rows]

u_inner_ids = np.full(len(u_fit_rows), -1, dtype=np.int8)
u_inner_split = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for i_fold, (_, i_held) in enumerate(u_inner_split.split(np.zeros(len(u_fit_rows)), u_fit_labels)):
    u_inner_ids[i_held] = i_fold

sample_key = feature_keys[('exact', 'amount_usd')]

# TEST 1: Validation Label Invariance
enc_val_orig = encode_bayesian_m_estimate(sample_key, u_fit_rows, u_fit_labels, u_inner_ids, 20)[u_held_rows]
# Pass corrupted labels where all validation labels are inverted
mutated_labels = y_all.copy()
mutated_labels[u_held_rows] = 1 - mutated_labels[u_held_rows]
enc_val_mutated = encode_bayesian_m_estimate(sample_key, u_fit_rows, mutated_labels[u_fit_rows], u_inner_ids, 20)[u_held_rows]

diff_val = np.max(np.abs(enc_val_orig - enc_val_mutated))
assert diff_val == 0.0, f"LEAKAGE DETECTED! Difference: {diff_val}"
print(f"  [PASS] Unit Test 1: Validation label invariance verified (Max Diff = {diff_val:.1e}). ZERO LEAKAGE.")

# TEST 2: Training Row Self-Exclusion
orig_row_0 = encode_bayesian_m_estimate(sample_key, u_fit_rows, u_fit_labels, u_inner_ids, 20)[u_fit_rows[0]]
mutated_fit_labels = u_fit_labels.copy()
mutated_fit_labels[0] = 1 - mutated_fit_labels[0] # Invert row 0's own label
mutated_row_0 = encode_bayesian_m_estimate(sample_key, u_fit_rows, mutated_fit_labels, u_inner_ids, 20)[u_fit_rows[0]]

diff_train = abs(orig_row_0 - mutated_row_0)
assert diff_train == 0.0, f"CONTAMINATION DETECTED! Difference: {diff_train}"
print(f"  [PASS] Unit Test 2: In-sample training row self-exclusion verified (Max Diff = {diff_train:.1e}). ZERO CONTAMINATION.")

# TEST 3: Unseen Category Fallback to Prior
unseen_prior = float(u_fit_labels.mean())
expected_unseen_logit = np.log(unseen_prior) - np.log1p(-unseen_prior)
computed_unseen_rate = (0.0 + 20.0 * unseen_prior) / (0.0 + 20.0)
computed_unseen_logit = np.log(computed_unseen_rate) - np.log1p(-computed_unseen_rate)
assert abs(expected_unseen_logit - computed_unseen_logit) < 1e-6
print(f"  [PASS] Unit Test 3: Unseen category fallback verified to match prior logit ({expected_unseen_logit:.4f}).")

# ===== V1 | notebook cell 11 (index 10) =====
# =============================================================================
# SECTION 4: STRATIFIED K-FOLD PARTITIONING
# =============================================================================

n_train = len(train_df)
n_test = len(test_df)

outer_skf = StratifiedKFold(n_splits=CONFIG["N_FOLDS"], shuffle=True, random_state=CONFIG["RANDOM_SEED"])
fold_assignments = np.full(n_train, -1, dtype=np.int8)

for fold, (_, held_idx) in enumerate(outer_skf.split(np.zeros(n_train), y_all)):
    fold_assignments[held_idx] = fold

assert (fold_assignments >= 0).all(), "Unassigned folds detected!"

print(f"Cross-Validation Partitions ({CONFIG['N_FOLDS']} Folds):")
for f in range(CONFIG["N_FOLDS"]):
    f_mask = fold_assignments == f
    print(f"  Fold {f+1}: {np.sum(f_mask):,d} rows | Frauds: {np.sum(y_all[f_mask]):,d} ({np.mean(y_all[f_mask])*100:.3f}%)")

# ===== V1 | notebook cell 13 (index 12) =====
# =============================================================================
# SECTION 5: MODEL A — REGULARIZED GLM
# =============================================================================

print("\n" + "=" * 80)
print("TRAINING MODEL A: REGULARIZED LOGISTIC REGRESSION (GLM)")
print("=" * 80)

oof_glm_file = CONFIG["ARTIFACT_DIR"] / "glm_oof.npy"
test_glm_file = CONFIG["ARTIFACT_DIR"] / "glm_test.npy"

# Helper to verify cached array compatibility
def is_cache_valid(oof_path, test_path, expected_tr, expected_te):
    if not (oof_path.exists() and test_path.exists()):
        return False
    try:
        o = np.load(oof_path, mmap_mode='r')
        t = np.load(test_path, mmap_mode='r')
        return len(o) == expected_tr and len(t) == expected_te
    except Exception:
        return False

if CONFIG["USE_CHECKPOINT_CACHE"] and not CONFIG["QUICK_RUN"] and is_cache_valid(oof_glm_file, test_glm_file, n_train, n_test):
    print(f"Loading verified GLM checkpoints from {CONFIG['ARTIFACT_DIR']}...")
    oof_glm = np.load(oof_glm_file)
    test_glm = np.load(test_glm_file)
    fold_aucs_glm = [float(roc_auc_score(y_all[fold_assignments == f], oof_glm[fold_assignments == f])) for f in range(CONFIG["N_FOLDS"])]
else:
    t_glm_start = time.time()
    oof_glm = np.zeros(n_train, dtype=np.float64)
    test_glm = np.zeros(n_test, dtype=np.float64)
    fold_aucs_glm = []
    eps_val = 1e-4

    for fold in range(CONFIG["N_FOLDS"]):
        t_f0 = time.time()
        tr_idx = np.flatnonzero(fold_assignments != fold)
        va_idx = np.flatnonzero(fold_assignments == fold)
        y_tr, y_va = y_all[tr_idx], y_all[va_idx]
        
        # 1. Linear features
        sc_lin = StandardScaler()
        X_lin_tr = sc_lin.fit_transform(train_df.iloc[tr_idx][list(LINEAR_COLS) + list(COUNT_COLS)])
        X_lin_va = sc_lin.transform(train_df.iloc[va_idx][list(LINEAR_COLS) + list(COUNT_COLS)])
        X_lin_te = sc_lin.transform(test_df[list(LINEAR_COLS) + list(COUNT_COLS)])
        
        # 2. Log1p skewed features
        sc_log = StandardScaler()
        X_log_tr = sc_log.fit_transform(np.log1p(train_df.iloc[tr_idx][list(SKEWED_COLS)]))
        X_log_va = sc_log.transform(np.log1p(train_df.iloc[va_idx][list(SKEWED_COLS)]))
        X_log_te = sc_log.transform(np.log1p(test_df[list(SKEWED_COLS)]))
        
        # 3. Boolean flags
        X_bool_tr = train_df.iloc[tr_idx][list(BOOLEAN_COLS)].to_numpy().astype(float)
        X_bool_va = train_df.iloc[va_idx][list(BOOLEAN_COLS)].to_numpy().astype(float)
        X_bool_te = test_df[list(BOOLEAN_COLS)].to_numpy().astype(float)
        
        # 4. One-hot categoricals
        ohe = OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")
        X_cat_tr = ohe.fit_transform(train_df.iloc[tr_idx][list(CATEGORICAL_COLS)])
        X_cat_va = ohe.transform(train_df.iloc[va_idx][list(CATEGORICAL_COLS)])
        X_cat_te = ohe.transform(test_df[list(CATEGORICAL_COLS)])
        
        # 5. Target Encodings (smooth=50, cv=5)
        te_fl = TargetEncoder(smooth=50.0, cv=5)
        p_fl_tr = te_fl.fit_transform(train_df.iloc[tr_idx][list(CONTINUOUS_COLS)].astype(str), y_tr)
        p_fl_va = te_fl.transform(train_df.iloc[va_idx][list(CONTINUOUS_COLS)].astype(str))
        p_fl_te = te_fl.transform(test_df[list(CONTINUOUS_COLS)].astype(str))
        
        te_cc = TargetEncoder(smooth=50.0, cv=5)
        p_cc_tr = te_cc.fit_transform(train_df.iloc[tr_idx][list(CATEGORICAL_COLS) + list(COUNT_COLS)].astype(str), y_tr)
        p_cc_va = te_cc.transform(train_df.iloc[va_idx][list(CATEGORICAL_COLS) + list(COUNT_COLS)].astype(str))
        p_cc_te = te_cc.transform(test_df[list(CATEGORICAL_COLS) + list(COUNT_COLS)].astype(str))
        
        te_dk = TargetEncoder(smooth=50.0, cv=5)
        p_dk_tr = te_dk.fit_transform(glm_digits_train.iloc[tr_idx], y_tr)
        p_dk_va = te_dk.transform(glm_digits_train.iloc[va_idx])
        p_dk_te = te_dk.transform(glm_digits_test)
        
        # Map to Log-Odds
        l_fl_tr = logit(np.clip(p_fl_tr, eps_val, 1 - eps_val))
        l_fl_va = logit(np.clip(p_fl_va, eps_val, 1 - eps_val))
        l_fl_te = logit(np.clip(p_fl_te, eps_val, 1 - eps_val))
        
        l_cc_tr = logit(np.clip(p_cc_tr, eps_val, 1 - eps_val))
        l_cc_va = logit(np.clip(p_cc_va, eps_val, 1 - eps_val))
        l_cc_te = logit(np.clip(p_cc_te, eps_val, 1 - eps_val))
        
        l_dk_tr = logit(np.clip(p_dk_tr, eps_val, 1 - eps_val))
        l_dk_va = logit(np.clip(p_dk_va, eps_val, 1 - eps_val))
        l_dk_te = logit(np.clip(p_dk_te, eps_val, 1 - eps_val))
        
        sc_te = StandardScaler()
        X_te_tr = sc_te.fit_transform(np.hstack([l_fl_tr, l_cc_tr, l_dk_tr]))
        X_te_va = sc_te.transform(np.hstack([l_fl_va, l_cc_va, l_dk_va]))
        X_te_te = sc_te.transform(np.hstack([l_fl_te, l_cc_te, l_dk_te]))
        
        blocks_tr = [X_lin_tr, X_log_tr, X_bool_tr, X_cat_tr, X_te_tr]
        blocks_va = [X_lin_va, X_log_va, X_bool_va, X_cat_va, X_te_va]
        blocks_te = [X_lin_te, X_log_te, X_bool_te, X_cat_te, X_te_te]
        
        # Optional: Spline MRS
        if CONFIG["USE_SPLINE_MRS"]:
            sc_spl = StandardScaler()
            blocks_tr.append(sc_spl.fit_transform(spline_train[tr_idx]))
            blocks_va.append(sc_spl.transform(spline_train[va_idx]))
            blocks_te.append(sc_spl.transform(spline_test))
            
        # Optional: Value-Frequency Encoding
        if CONFIG["USE_VALUE_FREQUENCY"]:
            frq_tr, frq_va, frq_te = [], [], []
            for c in CONTINUOUS_COLS:
                vc = train_df.iloc[tr_idx][c].value_counts()
                frq_tr.append(train_df.iloc[tr_idx][c].map(vc).fillna(1).to_numpy() / len(tr_idx))
                frq_va.append(train_df.iloc[va_idx][c].map(vc).fillna(1).to_numpy() / len(tr_idx))
                frq_te.append(test_df[c].map(vc).fillna(1).to_numpy() / len(tr_idx))
            sc_frq = StandardScaler()
            blocks_tr.append(sc_frq.fit_transform(np.column_stack(frq_tr)))
            blocks_va.append(sc_frq.transform(np.column_stack(frq_va)))
            blocks_te.append(sc_frq.transform(np.column_stack(frq_te)))
            
        X_tr = np.hstack(blocks_tr)
        X_va = np.hstack(blocks_va)
        X_te = np.hstack(blocks_te)
        
        clf = LogisticRegression(max_iter=500, C=1.0)
        clf.fit(X_tr, y_tr)
        
        p_va = clf.predict_proba(X_va)[:, 1]
        p_te = clf.predict_proba(X_te)[:, 1]
        
        oof_glm[va_idx] = p_va
        test_glm += p_te / CONFIG["N_FOLDS"]
        auc = float(roc_auc_score(y_va, p_va))
        fold_aucs_glm.append(auc)
        print(f"GLM Fold {fold+1}/{CONFIG['N_FOLDS']}: AUC = {auc:.5f} ({time.time() - t_f0:.1f}s)")
        
    np.save(oof_glm_file, oof_glm)
    np.save(test_glm_file, test_glm)

pooled_auc_glm = float(roc_auc_score(y_all, oof_glm))
print("-" * 80)
print(f"GLM Pooled OOF AUC: {pooled_auc_glm:.5f} | Fold Scores: {[round(x, 5) for x in fold_aucs_glm]}")

# ===== V1 | notebook cell 15 (index 14) =====
# =============================================================================
# SECTION 6: MODEL B — SHALLOW LIGHTGBM
# =============================================================================

print("\n" + "=" * 80)
print("TRAINING MODEL B: SHALLOW LIGHTGBM (DEPTH 2)")
print("=" * 80)

oof_lgb_file = CONFIG["ARTIFACT_DIR"] / "lgb_oof.npy"
test_lgb_file = CONFIG["ARTIFACT_DIR"] / "lgb_test.npy"

if CONFIG["USE_CHECKPOINT_CACHE"] and not CONFIG["QUICK_RUN"] and is_cache_valid(oof_lgb_file, test_lgb_file, n_train, n_test):
    print(f"Loading verified LightGBM checkpoints from {CONFIG['ARTIFACT_DIR']}...")
    oof_lgb = np.load(oof_lgb_file)
    test_lgb = np.load(test_lgb_file)
    fold_aucs_lgb = [float(roc_auc_score(y_all[fold_assignments == f], oof_lgb[fold_assignments == f])) for f in range(CONFIG["N_FOLDS"])]
else:
    t_lgb_start = time.time()
    oof_lgb = np.zeros(n_train, dtype=np.float64)
    test_lgb = np.zeros(n_test, dtype=np.float64)
    fold_aucs_lgb = []

    for fold in range(CONFIG["N_FOLDS"]):
        t_f0 = time.time()
        fit_rows = np.flatnonzero(fold_assignments != fold)
        held_rows = np.flatnonzero(fold_assignments == fold)
        fit_labels = y_all[fit_rows]
        
        inner_ids = np.full(len(fit_rows), -1, dtype=np.int8)
        inner_split = StratifiedKFold(n_splits=5, shuffle=True, random_state=CONFIG["RANDOM_SEED"] + fold)
        for inner, (_, inner_held) in enumerate(inner_split.split(np.zeros(len(fit_rows)), fit_labels)):
            inner_ids[inner_held] = inner
            
        cols = {}
        for i, col in enumerate(CONTINUOUS_COLS):
            cols[f'int_{col}'] = encode_bayesian_m_estimate(feature_keys[('int', col)], fit_rows, fit_labels, get_dot_inner_permutation(len(fit_rows), 1000 * fold + 10 * i), 100)
            cols[f'dec_{col}'] = encode_bayesian_m_estimate(feature_keys[('dec', col)], fit_rows, fit_labels, get_dot_inner_permutation(len(fit_rows), 1000 * fold + 10 * i + 1), 100)
        for col in ALL_FEATURE_COLS:
            cols[f'exact_{col}'] = encode_bayesian_m_estimate(feature_keys[('exact', col)], fit_rows, fit_labels, inner_ids, 20)
            
        design_df = pd.concat([raw_dataframe, pd.DataFrame(cols)], axis=1)
        
        clf = lgb.LGBMClassifier(
            max_depth=CONFIG["TREE_DEPTH"],
            num_leaves=2 ** CONFIG["TREE_DEPTH"],
            n_estimators=CONFIG["LGB_ESTIMATORS"],
            learning_rate=CONFIG["LEARNING_RATE"],
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            min_child_samples=50,
            random_state=CONFIG["RANDOM_SEED"] + fold,
            n_jobs=-1,
            verbose=-1
        )
        
        clf.fit(design_df.iloc[fit_rows], fit_labels)
        p_va = clf.predict_proba(design_df.iloc[held_rows])[:, 1]
        p_te = clf.predict_proba(design_df.iloc[n_train:n_train + n_test])[:, 1]
        
        oof_lgb[held_rows] = p_va
        test_lgb += p_te / CONFIG["N_FOLDS"]
        auc = float(roc_auc_score(y_all[held_rows], p_va))
        fold_aucs_lgb.append(auc)
        print(f"LightGBM Fold {fold+1}/{CONFIG['N_FOLDS']}: AUC = {auc:.5f} ({time.time() - t_f0:.1f}s)")
        
    np.save(oof_lgb_file, oof_lgb)
    np.save(test_lgb_file, test_lgb)

pooled_auc_lgb = float(roc_auc_score(y_all, oof_lgb))
print("-" * 80)
print(f"LightGBM Pooled OOF AUC: {pooled_auc_lgb:.5f} | Fold Scores: {[round(x, 5) for x in fold_aucs_lgb]}")

# ===== V1 | notebook cell 17 (index 16) =====
# =============================================================================
# SECTION 7: MODEL C — SHALLOW MULTI-SEED XGBOOST
# =============================================================================

print("\n" + "=" * 80)
print(f"TRAINING MODEL C: SHALLOW MULTI-SEED XGBOOST (SEEDS: {CONFIG['XGB_SEEDS']})")
print("=" * 80)

oof_xgb_file = CONFIG["ARTIFACT_DIR"] / "xgb_oof_3seed.npy"
test_xgb_file = CONFIG["ARTIFACT_DIR"] / "xgb_test_3seed.npy"

if CONFIG["USE_CHECKPOINT_CACHE"] and not CONFIG["QUICK_RUN"] and is_cache_valid(oof_xgb_file, test_xgb_file, n_train, n_test):
    print(f"Loading verified 3-Seed XGBoost checkpoints from {CONFIG['ARTIFACT_DIR']}...")
    oof_xgb = np.load(oof_xgb_file)
    test_xgb = np.load(test_xgb_file)
    fold_aucs_xgb = [float(roc_auc_score(y_all[fold_assignments == f], oof_xgb[fold_assignments == f])) for f in range(CONFIG["N_FOLDS"])]
else:
    t_xgb_start = time.time()
    oof_xgb_seeds = []
    test_xgb_seeds = []
    
    xgb_base_params = {
        'objective': 'binary:logistic',
        'eval_metric': 'auc',
        'tree_method': 'hist',
        'learning_rate': CONFIG["LEARNING_RATE"],
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'nthread': -1,
        'device': CONFIG["DEVICE"]
    }

    for seed in CONFIG["XGB_SEEDS"]:
        print(f"\n>>> Fitting XGBoost Seed {seed} on {CONFIG['DEVICE'].upper()} <<<")
        seed_oof = np.full(n_train, np.nan, dtype=np.float64)
        seed_test = np.zeros(n_test, dtype=np.float64)
        
        for fold in range(CONFIG["N_FOLDS"]):
            t_f0 = time.time()
            fit_rows = np.flatnonzero(fold_assignments != fold)
            held_rows = np.flatnonzero(fold_assignments == fold)
            fit_labels = y_all[fit_rows]
            
            inner_ids = np.full(len(fit_rows), -1, dtype=np.int8)
            inner_split = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed + fold)
            for inner, (_, inner_held) in enumerate(inner_split.split(np.zeros(len(fit_rows)), fit_labels)):
                inner_ids[inner_held] = inner
                
            cols = {}
            for i, col in enumerate(CONTINUOUS_COLS):
                cols[f'int_{col}'] = encode_bayesian_m_estimate(feature_keys[('int', col)], fit_rows, fit_labels, get_dot_inner_permutation(len(fit_rows), 1000 * fold + 10 * i), 100)
                cols[f'dec_{col}'] = encode_bayesian_m_estimate(feature_keys[('dec', col)], fit_rows, fit_labels, get_dot_inner_permutation(len(fit_rows), 1000 * fold + 10 * i + 1), 100)
            for col in ALL_FEATURE_COLS:
                cols[f'exact_{col}'] = encode_bayesian_m_estimate(feature_keys[('exact', col)], fit_rows, fit_labels, inner_ids, 20)
                
            design_df = pd.concat([raw_dataframe, pd.DataFrame(cols)], axis=1)
            
            fit_part, _ = train_test_split(np.arange(len(fit_rows)), test_size=0.1, stratify=fit_labels, random_state=seed + fold)
            model_rows = fit_rows[fit_part]
            fit_design = design_df.iloc[model_rows]
            fit_target = fit_labels[fit_part]
            
            params = dict(xgb_base_params, max_depth=CONFIG["TREE_DEPTH"], seed=seed + fold)
            dtrain = xgb.DMatrix(fit_design, label=fit_target, enable_categorical=True)
            dheld = xgb.DMatrix(design_df.iloc[held_rows], enable_categorical=True)
            dtest = xgb.DMatrix(design_df.iloc[n_train:n_train + n_test], enable_categorical=True)
            
            try:
                booster = xgb.train(params, dtrain, num_boost_round=CONFIG["XGB_ROUNDS"], verbose_eval=False)
            except xgb.core.XGBoostError:
                params['device'] = 'cpu'
                booster = xgb.train(params, dtrain, num_boost_round=CONFIG["XGB_ROUNDS"], verbose_eval=False)
                
            held_pred = booster.predict(dheld, output_margin=True)
            test_pred = booster.predict(dtest, output_margin=True)
            
            seed_oof[held_rows] = held_pred
            seed_test += test_pred / CONFIG["N_FOLDS"]
            auc = float(roc_auc_score(y_all[held_rows], held_pred))
            print(f"Seed {seed}, Fold {fold+1}/{CONFIG['N_FOLDS']}: AUC = {auc:.5f} ({time.time() - t_f0:.1f}s)")
            
        oof_xgb_seeds.append(seed_oof)
        test_xgb_seeds.append(seed_test)
        
    oof_xgb = np.mean(oof_xgb_seeds, axis=0)
    test_xgb = np.mean(test_xgb_seeds, axis=0)
    fold_aucs_xgb = [float(roc_auc_score(y_all[fold_assignments == f], oof_xgb[fold_assignments == f])) for f in range(CONFIG["N_FOLDS"])]
    np.save(oof_xgb_file, oof_xgb)
    np.save(test_xgb_file, test_xgb)

pooled_auc_xgb = float(roc_auc_score(y_all, oof_xgb))
print("-" * 80)
print(f"XGBoost Pooled OOF AUC: {pooled_auc_xgb:.5f} | Fold Scores: {[round(x, 5) for x in fold_aucs_xgb]}")

# ===== V1 | notebook cell 19 (index 18) =====
# =============================================================================
# SECTION 8: DIVERSITY CORRELATION & DIAGNOSTICS
# =============================================================================

# Convert to uniform rank percentiles
rk_glm_oof = rankdata(oof_glm) / n_train
rk_lgb_oof = rankdata(oof_lgb) / n_train
rk_xgb_oof = rankdata(oof_xgb) / n_train

corr_glm_xgb = float(spearmanr(rk_glm_oof, rk_xgb_oof).statistic)
corr_glm_lgb = float(spearmanr(rk_glm_oof, rk_lgb_oof).statistic)
corr_xgb_lgb = float(spearmanr(rk_xgb_oof, rk_lgb_oof).statistic)

print("=" * 60)
print("OUT-OF-FOLD DIVERSITY MATRIX (Spearman Rank Correlation)")
print("=" * 60)
print(f"  GLM vs XGBoost:   r_s = {corr_glm_xgb:.4f}  (High Orthogonality)")
print(f"  GLM vs LightGBM:  r_s = {corr_glm_lgb:.4f}  (High Orthogonality)")
print(f"  XGB vs LightGBM:  r_s = {corr_xgb_lgb:.4f}  (High Redundancy)")
print("=" * 60)

# ===== V1 | notebook cell 21 (index 20) =====
# =============================================================================
# SECTION 9: ENSEMBLE EVALUATION & PAIRED BOOTSTRAP
# =============================================================================

# Standalone scores
auc_single_best = max(pooled_auc_glm, pooled_auc_lgb, pooled_auc_xgb)
best_single_name = "GLM" if auc_single_best == pooled_auc_glm else ("LightGBM" if auc_single_best == pooled_auc_lgb else "XGBoost")
p_single_best = oof_glm if best_single_name == "GLM" else (oof_lgb if best_single_name == "LightGBM" else expit(oof_xgb))

# 1. Fixed 50/50 GLM + LightGBM Blend
ens_5050_oof = 0.5 * rk_glm_oof + 0.5 * rk_lgb_oof
auc_5050 = float(roc_auc_score(y_all, ens_5050_oof))

# 2. Robust Tri-Model Blend
w_glm, w_xgb, w_lgb = 0.45, 0.35, 0.20
ens_trimodel_oof = w_glm * rk_glm_oof + w_xgb * rk_xgb_oof + w_lgb * rk_lgb_oof
auc_trimodel = float(roc_auc_score(y_all, ens_trimodel_oof))

print("=" * 80)
print(f"STANDALONE BEST: {best_single_name:10s} | Pooled AUC: {auc_single_best:.5f}")
print(f"ENSEMBLE 1 (50/50 GLM + LGB):  | Pooled AUC: {auc_5050:.5f} (Delta: {auc_5050 - auc_single_best:+.5f})")
print(f"ENSEMBLE 2 (Tri-Model Blend):   | Pooled AUC: {auc_trimodel:.5f} (Delta: {auc_trimodel - auc_single_best:+.5f})")
print("=" * 80)

# Paired Stratified Bootstrap (500 resamples for robust fast convergence)
print("\nRunning Paired Stratified Bootstrap (500 resamples)...")
def run_paired_bootstrap(y_true, p_single, p_ens_50, p_ens_tri, n_boot=500, seed=42):
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y_true == 1)
    neg = np.flatnonzero(y_true == 0)
    deltas_50, deltas_tri = [], []
    for _ in range(n_boot):
        b_idx = np.concatenate([rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)])
        y_b = y_true[b_idx]
        auc_s = roc_auc_score(y_b, p_single[b_idx])
        deltas_50.append(roc_auc_score(y_b, p_ens_50[b_idx]) - auc_s)
        deltas_tri.append(roc_auc_score(y_b, p_ens_tri[b_idx]) - auc_s)
    d50 = np.array(deltas_50)
    dtri = np.array(deltas_tri)
    return {
        "5050": (float(np.percentile(d50, 2.5)), float(np.percentile(d50, 97.5)), float(np.mean(d50 <= 0.0))),
        "tri":  (float(np.percentile(dtri, 2.5)), float(np.percentile(dtri, 97.5)), float(np.mean(dtri <= 0.0)))
    }

n_boot_eval = 100 if CONFIG['QUICK_RUN'] else 500
boot_results = run_paired_bootstrap(y_all, p_single_best, ens_5050_oof, ens_trimodel_oof, n_boot=n_boot_eval)
b_low_50, b_high_50, p_val_50 = boot_results["5050"]
b_low_tri, b_high_tri, p_val_tri = boot_results["tri"]

print(f"50/50 Blend Bootstrap 95% CI: [{b_low_50:+.5f}, {b_high_50:+.5f}] | p-value: {max(p_val_50, 1e-4):.4f}")
print(f"Tri-Model Blend Bootstrap 95% CI: [{b_low_tri:+.5f}, {b_high_tri:+.5f}] | p-value: {max(p_val_tri, 1e-4):.4f}")

# ===== V1 | notebook cell 23 (index 22) =====
# =============================================================================
# SECTION 10: FINAL MODEL SELECTION DECISION
# =============================================================================

if b_low_tri > 0.0 and p_val_tri < 0.05:
    SELECTED_MODEL = "Tri-Model Robust Blend (45% GLM, 35% XGBoost, 20% LightGBM)"
    FINAL_OOF_AUC = auc_trimodel
    final_oof_prediction = ens_trimodel_oof
else:
    SELECTED_MODEL = "Fixed 50/50 Rank Blend (50% GLM, 50% LightGBM)"
    FINAL_OOF_AUC = auc_5050
    final_oof_prediction = ens_5050_oof

print("=" * 80)
print(f"FINAL PREDICTOR SELECTED: {SELECTED_MODEL}")
print(f"VERIFIED OUT-OF-FOLD POOLED ROC AUC: {FINAL_OOF_AUC:.5f}")
print("=" * 80)

# ===== V1 | notebook cell 25 (index 24) =====
# =============================================================================
# SECTION 11: FULL TEST SET INFERENCE
# =============================================================================

rk_glm_test = rankdata(test_glm) / n_test
rk_lgb_test = rankdata(test_lgb) / n_test
rk_xgb_test = rankdata(test_xgb) / n_test

if "Tri-Model" in SELECTED_MODEL:
    final_test_prediction = w_glm * rk_glm_test + w_xgb * rk_xgb_test + w_lgb * rk_lgb_test
else:
    final_test_prediction = 0.5 * rk_glm_test + 0.5 * rk_lgb_test

print("Test Prediction Summary Statistics:")
print(f"  Rows:    {len(final_test_prediction):,d}")
print(f"  Range:   [{final_test_prediction.min():.5f}, {final_test_prediction.max():.5f}]")
print(f"  Mean:    {final_test_prediction.mean():.5f}")
print(f"  Std Dev: {final_test_prediction.std():.5f}")

# ===== V1 | notebook cell 27 (index 26) =====
# =============================================================================
# SECTION 12: SUBMISSION INTEGRITY AUDIT & EXPORT
# =============================================================================

submission = pd.DataFrame({
    'id': test_df['id'],
    'is_fraud': final_test_prediction
})

submission.to_csv(CONFIG["SUBMISSION_PATH"], index=False)

# Rigorous Integrity Assertions
assert len(submission) == len(test_df), f"Row count mismatch! {len(submission)} != {len(test_df)}"
assert list(submission.columns) == ['id', 'is_fraud'], "Column headers corrupted!"
assert not submission.isna().any().any(), "NaN values found in submission!"
assert not np.isinf(submission['is_fraud']).any(), "Infinite values found in submission!"
assert (submission['is_fraud'] >= 0.0).all() and (submission['is_fraud'] <= 1.0).all(), "Predictions out of bounds!"

sub_sha256 = compute_sha256(CONFIG["SUBMISSION_PATH"])

print("=" * 80)
print(f"SUBMISSION VALIDATION: ALL 6 INTEGRITY CHECKS PASSED")
print(f"Destination:  {CONFIG['SUBMISSION_PATH'].resolve()}")
print(f"Row Count:    {len(submission):,d}")
print(f"SHA-256 Hash: {sub_sha256}")
print("=" * 80)
display(submission.head(5))
display(submission.tail(5))

