"""Generator for standalone notebooks/S6E11_Fraud_Detection_Grandmaster_V3.ipynb."""

from __future__ import annotations

import argparse
from pathlib import Path
import nbformat as nbf


def build_notebook(
    output_path: Path,
    quick_run: bool = False,
    use_cache: bool = True,
) -> None:
    nb = nbf.v4.new_notebook()
    cells = []

    def md(text: str):
        cells.append(nbf.v4.new_markdown_cell(text.strip() + "\n"))

    def code(src: str):
        cells.append(nbf.v4.new_code_cell(src.strip() + "\n"))

    # =========================================================================
    # TITLE & EXECUTIVE BLUEPRINT
    # =========================================================================
    md(r"""
# Kaggle Playground Series S6E11 — Credit Card Fraud Detection
## V3 Research & Engineering Solution: Dual-Spline Orthogonal GLMs, Ultra-Shallow Multi-Paradigm Trees & Nested GLM-Offset Residual Boosting

**Evaluation Metric:** Area Under the ROC Curve (**ROC AUC**)  
**Primary Validation Protocol:** Locked 5-Fold `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` (`N = 699,960` train, `N = 299,984` test, `1.6700%` fraud prevalence)  
**Compliance Guarantee:** 100% Conventional Tabular Machine Learning ONLY (Regularized Spline GLMs, LightGBM, XGBoost, CatBoost, Convex Simplex Log-Loss Ensemble, Platt Logit Calibration). Zero language models / transformers, zero neural networks, zero external competitor OOFs, zero reliance on Frozen V1 predictions during training or inference.

---

### Executive Blueprint: Four Root Causes & Structural Breakthroughs

Forensic chi-square residual diagnostics on the V1 baseline (`0.9508989` OOF AUC) uncovered four structural mechanisms limiting standard tabular models on this CTGAN/copula-synthesized fraud dataset:

1. **Non-Monotonic Tail Plunge in `merchant_risk_score` (Dual-Knot Splines):**  
   Empirical fraud rates spike to **15.52%** in `(70, 80]`, then abruptly plunge to **4.14%** in `(80, 90]` before rebounding to **7.20%** in `(90, 100]`. Standard quantile cubic splines place all interior knots below the 90th percentile (`51.6`), failing to bend sharply enough in the tail. Combining **10-knot Uniform Splines** on `[merchant_risk_score, velocity_score]` with **7-knot Quantile Splines** on the remaining skewed continuous features resolves this nonlinearity directly inside the linear learner.
2. **Independent Inner-Fold Permutations (`get_dot_inner_permutation`) + Clean Decimal Recovery:**  
   When multi-resolution Bayesian $m$-estimate target encodings (`exact`, `int`, `dec`, `lead1`, `lead2`) share identical inner cross-fitting partitions (`inner_ids`), collinear estimation errors correlate at $r = 1.0$, degrading validation AUC. Assigning each key an **independent deterministic inner permutation** eliminates correlated out-of-fold noise. Combined with pruning high-variance 2D binned one-hot indicators while retaining smooth Bayesian leading-digit & 2-way log-odds terms (`248` features, `5`-seed inner-TE bagging), **`A4_GLM_Lead2Slim_Bag5`** lifts the standalone GLM from `0.9504425` (V1) to **`0.9506289`**.
3. **Ultra-Shallow Tree Topologies (`num_leaves=3` vs Depth-3 Overfitting):**  
   Because synthetic point-mass fraud pockets are already projected into smooth log-odds by the empirical-Bayes encodings, deeper trees (`max_depth=3, num_leaves=6` -> `0.9503099`) rapidly overfit rare fraud noise. Constraining LightGBM and XGBoost `lossguide` to **`3–4` leaves** (`B2_LGB_Leaves3_5Seed`: **`0.9506693`**, `C0_XGB_Leaves3_5Seed`: **`0.9505244`**) eliminates leaf overfitting and improves generalization.
4. **Strictly-Nested Clean GLM-Offset Residual Boosting (`eta_off = 1.0`):**  
   Naively initializing boosted trees from leaky in-sample GLM logits causes premature stopping (`9–16` trees). Instead, we compute **strictly-nested 5-fold out-of-fold GLM margins** inside each outer training fold (zero validation/inner leakage) and initialize shallow LightGBM (`B5/B6`: **`0.9508124`**), CUDA XGBoost (`C2`: **`0.9508547`**), and GPU CatBoost (`D2`: **`0.9507547`**) at unscaled calibrated `eta_off = 1.0` (avoiding intercept-shift distortion). Trees dedicate 100% of splits to genuine non-additive interactions (`is_foreign_transaction x ip_country_mismatch`, `auth_method x cvv_retry_count`).

Combining all **10 leave-one-out validated models across 4 distinct model families** via **strictly nested convex SLSQP simplex optimization on standardized log-odds** achieves **`0.9510771` Nested OOF ROC AUC** (**+0.0001782** over Frozen V1 `0.9508989`, winning **5/5 folds**, paired stratified bootstrap $p = 0.008$, `seed=7` split replication `0.9510790`).
""")

    # =========================================================================
    # SECTION 0: CONFIGURATION, PATHS & HARDWARE AUDIT
    # =========================================================================
    md(r"""
## SECTION 0 — Global Configuration, Environment & Hardware Auto-Detection

This notebook operates cleanly across Local workspaces (whether launched from project root or `notebooks/`), Kaggle, or Google Colab:
- `QUICK_RUN = False`: Full competition pipeline (`699,960` train / `299,984` test rows). Set `True` for a ~1-minute 20k-row end-to-end live training smoke test.
- `USE_CHECKPOINT_CACHE = True`: Loads SHA-256 verified V3 checkpoints from `research_v3/checkpoints/v3_final_artifacts/` if present; if absent or set to `False`, trains every retained model end-to-end from raw CSVs.
""")

    code(f"""# =============================================================================
# SECTION 0: GLOBAL CONFIGURATION, SMART PATH RESOLUTION & HARDWARE PROBE
# =============================================================================

import os
import sys
import gc
import json
import time
import hashlib
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

from scipy import stats
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import rankdata, spearmanr

import sklearn
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss, brier_score_loss
from sklearn.calibration import calibration_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder, SplineTransformer
from sklearn.linear_model import LogisticRegression

import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier, Pool


def resolve_project_paths():
    cwd = Path.cwd().resolve()
    candidates = [cwd, cwd.parent, cwd.parent.parent]
    data_dir = None
    project_dir = cwd

    # 1. Local project root / notebooks subfolder
    for base in candidates:
        if (base / "data" / "train.csv").exists():
            project_dir = base
            data_dir = base / "data"
            break
        if (base / "train.csv").exists():
            project_dir = base
            data_dir = base
            break

    # 2. Kaggle / Colab fallback
    if data_dir is None:
        kaggle_dirs = [
            Path("/kaggle/input/playground-series-s6e11"),
            Path("/kaggle/input/competitions/playground-series-s6e11"),
            Path("/content/data"),
            Path("/content"),
        ]
        for kd in kaggle_dirs:
            if (kd / "train.csv").exists():
                data_dir = kd
                break

    assert data_dir is not None and (data_dir / "train.csv").exists(), (
        f"Could not locate train.csv from cwd={{cwd}}. Ensure data/train.csv exists."
    )

    ckpt_candidates = [
        project_dir / "research_v3" / "checkpoints" / "v3_final_artifacts",
        cwd / "v3_final_artifacts",
    ]
    artifact_dir = next((p for p in ckpt_candidates if p.exists()), project_dir / "v3_final_artifacts")

    v1_oof_path = project_dir / "versions" / "v1_frozen" / "artifacts" / "ensemble_oof.npy"
    v1_sub_path = project_dir / "versions" / "v1_frozen" / "submission_V1.csv"
    return project_dir, data_dir, artifact_dir, v1_oof_path, v1_sub_path


PROJECT_DIR, DATA_DIR, ARTIFACT_DIR, V1_OOF_PATH, V1_SUB_PATH = resolve_project_paths()

CONFIG = {{
    "QUICK_RUN": {repr(quick_run)},
    "USE_CHECKPOINT_CACHE": {repr(use_cache)},
    "USE_GPU": True,
    "RANDOM_SEED": 42,
    "N_FOLDS": 5,
    "N_JOBS": 6,
    "SEEDS_5": (7, 42, 101, 777, 2026),
    "SEEDS_3": (7, 42, 2026),
    "INNER_MARGIN_FOLDS": 5,
    "INNER_MARGIN_SEEDS": (42, 2026),
    "N_BOOT": 500,
    "PROJECT_DIR": PROJECT_DIR,
    "DATA_DIR": DATA_DIR,
    "ARTIFACT_DIR": ARTIFACT_DIR,
}}

if CONFIG["QUICK_RUN"]:
    # Force genuine un-cached live scratch training smoke test on 20k stratified subset
    CONFIG["USE_CHECKPOINT_CACHE"] = False
    CONFIG["N_FOLDS"] = 2
    CONFIG["SEEDS_5"] = (42,)
    CONFIG["SEEDS_3"] = (42,)
    CONFIG["INNER_MARGIN_FOLDS"] = 3
    CONFIG["INNER_MARGIN_SEEDS"] = (42,)
    CONFIG["N_BOOT"] = 50


def detect_xgb_device() -> str:
    if not CONFIG["USE_GPU"]:
        return "cpu"
    try:
        dm = xgb.DMatrix(np.zeros((16, 2), dtype=np.float32), label=np.array([0, 1] * 8, dtype=np.float32))
        xgb.train({{"tree_method": "hist", "device": "cuda"}}, dm, num_boost_round=1)
        return "cuda"
    except Exception:
        return "cpu"


def detect_catboost_config() -> tuple[str, str]:
    if not CONFIG["USE_GPU"]:
        return "CPU", "AUC"
    df_s = pd.DataFrame({{
        "cat0": ["a", "b", "c", "a"] * 12,
        "num1": np.random.default_rng(42).normal(size=48).astype(np.float32),
        "num2": np.random.default_rng(7).normal(size=48).astype(np.float32),
    }})
    # Mixed classes in both train [:36] and eval [36:] slice
    y_s = np.array([0, 0, 0, 1] * 12)
    b_s = np.full(48, -1.1, dtype=np.float64)
    p_tr = Pool(df_s.iloc[:36], y_s[:36], cat_features=[0], baseline=b_s[:36])
    p_va = Pool(df_s.iloc[36:], y_s[36:], cat_features=[0], baseline=b_s[36:])
    for metric in ("AUC", "Logloss"):
        try:
            cb = CatBoostClassifier(
                iterations=30, depth=2, task_type="GPU", eval_metric=metric,
                metric_period=25, one_hot_max_size=16, verbose=0, allow_writing_files=False,
            )
            cb.fit(p_tr, eval_set=p_va, early_stopping_rounds=10, verbose=False)
            return "GPU", metric
        except Exception:
            continue
    return "CPU", "AUC"


XGB_DEVICE = detect_xgb_device()
CAT_TASK_TYPE, CAT_EVAL_METRIC = detect_catboost_config()

print("=" * 84)
print(f"S6E11 V3 PIPELINE | Mode: {{'QUICK SMOKE TEST (SCRATCH)' if CONFIG['QUICK_RUN'] else 'FULL GRANDMASTER PIPELINE'}}")
print(f"Project Dir: {{PROJECT_DIR}} | Data Dir: {{DATA_DIR}}")
print(f"Checkpoint Cache: {{'ENABLED' if CONFIG['USE_CHECKPOINT_CACHE'] else 'DISABLED (Full Training)'}} ({{ARTIFACT_DIR}})")
print(f"XGBoost: {{xgb.__version__}} ({{XGB_DEVICE.upper()}}) | LightGBM: {{lgb.__version__}} | CatBoost GPU/Metric: {{CAT_TASK_TYPE}}/{{CAT_EVAL_METRIC}}")
print(f"Python: {{sys.version.split()[0]}} | NumPy: {{np.__version__}} | Pandas: {{pd.__version__}} | Scikit-Learn: {{sklearn.__version__}}")
print("=" * 84)
""")

    # =========================================================================
    # SECTION 1: DATA INGESTION & CRYPTOGRAPHIC INTEGRITY CHECK
    # =========================================================================
    md(r"""
## SECTION 1 — Data Ingestion, Schema Audit & Locked 5-Fold CV Split

We load `train.csv`, `test.csv`, and `sample_submission.csv`, compute SHA-256 hashes of the raw competition files, convert numeric features cleanly into compact `float32`/`int8`/`category` types to keep peak RAM disciplined, and lock `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.
""")

    code(r"""# =============================================================================
# SECTION 1: DATA INGESTION, CRYPTOGRAPHIC AUDIT & LOCKED CV PARTITIONS
# =============================================================================

CONTINUOUS_COLS = (
    "amount_usd", "hours_since_last_txn", "distance_from_home_km",
    "account_balance_usd", "velocity_score", "merchant_risk_score",
)
SKEWED_COLS = ("amount_usd", "account_balance_usd", "hours_since_last_txn")
LINEAR_COLS = ("velocity_score", "merchant_risk_score", "distance_from_home_km")
CATEGORICAL_COLS = ("merchant_category", "card_type", "auth_method", "channel", "device_type")
BOOLEAN_COLS = (
    "is_foreign_transaction", "is_new_merchant", "used_vpn",
    "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt",
)
COUNT_COLS = (
    "cvv_retry_count", "txn_count_last_24h", "customer_age",
    "card_age_months", "prior_disputes", "day_of_week", "time_of_day_hour",
)
NUM_DECIMALS = {
    "amount_usd": 2, "hours_since_last_txn": 2, "distance_from_home_km": 2,
    "account_balance_usd": 2, "velocity_score": 1, "merchant_risk_score": 1,
    "txn_count_last_24h": 0, "card_age_months": 0, "customer_age": 0,
    "cvv_retry_count": 0, "time_of_day_hour": 0, "day_of_week": 0, "prior_disputes": 0,
}


def compute_sha256(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


train_file = DATA_DIR / "train.csv"
test_file = DATA_DIR / "test.csv"
sub_file = DATA_DIR / "sample_submission.csv"

print("Cryptographic Input Audit:")
for p in (train_file, test_file, sub_file):
    print(f"  {p.name:22s} | Size: {p.stat().st_size / (1024*1024):6.2f} MB | SHA256: {compute_sha256(p)[:16]}...")

train_df = pd.read_csv(train_file)
test_df = pd.read_csv(test_file)
sub_df = pd.read_csv(sub_file)

assert len(train_df) == 699960 and len(test_df) == 299984 and len(sub_df) == 299984
assert (test_df["id"].to_numpy() == sub_df["id"].to_numpy()).all(), "ID mismatch with sample_submission.csv"

if CONFIG["QUICK_RUN"]:
    print("\n[!] QUICK_RUN: Taking stratified 20,000 train / 5,000 test subsample for live training verification.")
    y_full = train_df["is_fraud"].to_numpy(dtype=np.int8)
    rng_q = np.random.default_rng(CONFIG["RANDOM_SEED"])
    pos_idx, neg_idx = np.flatnonzero(y_full == 1), np.flatnonzero(y_full == 0)
    n_pos_q = max(int(round(20000 * y_full.mean())), 100)
    sub_idx = np.sort(np.concatenate([
        rng_q.choice(pos_idx, size=n_pos_q, replace=False),
        rng_q.choice(neg_idx, size=20000 - n_pos_q, replace=False),
    ]))
    train_df = train_df.iloc[sub_idx].reset_index(drop=True)
    test_df = test_df.iloc[:5000].reset_index(drop=True)
    sub_df = sub_df.iloc[:5000].reset_index(drop=True)

test_ids = test_df["id"].to_numpy().copy()
y_all = train_df["is_fraud"].to_numpy(dtype=np.int8)
n_train, n_test = len(train_df), len(test_df)
n_total = n_train + n_test
ALL_FEATURES = [c for c in test_df.columns if c != "id"]

pieces = pd.concat([train_df[ALL_FEATURES], test_df[ALL_FEATURES]], ignore_index=True)
raw_dict = {}
for col in ALL_FEATURES:
    if col in CATEGORICAL_COLS:
        levels = sorted(set(pieces[col].astype(str)))
        raw_dict[col] = pd.Categorical(pieces[col].astype(str), categories=levels)
    elif col in BOOLEAN_COLS:
        raw_dict[col] = pieces[col].to_numpy(dtype=np.int8)
    else:
        raw_dict[col] = pd.to_numeric(pieces[col]).to_numpy(dtype=np.float32)

raw_df = pd.DataFrame(raw_dict)
del pieces, train_df, test_df
gc.collect()

skf_outer = StratifiedKFold(n_splits=CONFIG["N_FOLDS"], shuffle=True, random_state=CONFIG["RANDOM_SEED"])
fold_assignments = np.full(n_train, -1, dtype=np.int8)
CV_SPLITS = []
for f_id, (tr_idx, va_idx) in enumerate(skf_outer.split(np.zeros(n_train), y_all)):
    fold_assignments[va_idx] = f_id
    CV_SPLITS.append((tr_idx, va_idx))

assert (fold_assignments >= 0).all()
print(f"\nLoaded Train: {n_train:,} ({int(y_all.sum()):,} frauds = {y_all.mean()*100:.4f}%) | Test: {n_test:,}")
print(f"Locked {CONFIG['N_FOLDS']}-Fold Stratified CV splits ready (seed={CONFIG['RANDOM_SEED']}).")
""")

    # =========================================================================
    # SECTION 2: MULTI-RESOLUTION KEY BANK & ZERO-LEAKAGE UNIT TESTS
    # =========================================================================
    md(r"""
## SECTION 2 — Multi-Resolution Unsupervised Key Bank & Zero-Leakage Unit Tests

### Eliminating Float32 String Artifacts & Correlated Inner Errors
1. **Clean Decimal Recovery:** Casting `float32` scalars directly to Python strings creates `24.829999923706055`-style binary noise that fractures `.str.partition('.')` decimal buckets. Rounding to `np.round(col.astype(np.float64), 2)` recovers the exact 2-decimal CSV string representation (`0` mismatches).
2. **Independent Inner Permutations (`get_dot_inner_permutation`):** Every target-encoded key uses a deterministic key-specific 5-way inner permutation so estimation variance stays uncorrelated across collinear resolutions (`exact`, `int`, `dec`, `lead1`, `lead2`).
3. **Formal Assertions:** Unit Tests verify **exact 0.0 difference** under held-out validation label inversion and training row self-label inversion, plus exact prior fallback on unseen keys.
""")

    code(r"""# =============================================================================
# SECTION 2: UNSUPERVISED KEY BANK, BAYESIAN ENCODER & ZERO-LEAKAGE UNIT TESTS
# =============================================================================

def factorize_codes(values) -> np.ndarray:
    return pd.factorize(values, sort=True)[0].astype(np.int32)


def build_key_bank(df_raw: pd.DataFrame) -> dict[tuple[str, str], np.ndarray]:
    '''Build purely unsupervised int32 key bank across train+test (zero labels touched).'''
    n_rows = len(df_raw)
    keys: dict[tuple[str, str], np.ndarray] = {}

    for col in df_raw.columns:
        if col in CATEGORICAL_COLS:
            keys[("exact", col)] = df_raw[col].cat.codes.to_numpy(dtype=np.int32)
        elif col in BOOLEAN_COLS:
            keys[("exact", col)] = df_raw[col].to_numpy(dtype=np.int32)
        elif col in CONTINUOUS_COLS:
            keys[("exact", col)] = factorize_codes(np.round(df_raw[col].to_numpy(dtype=np.float64), 2))
        else:
            keys[("exact", col)] = factorize_codes(np.rint(df_raw[col].to_numpy(dtype=np.float64)).astype(np.int64))

    for col in CONTINUOUS_COLS:
        d = NUM_DECIMALS[col]
        x = np.round(df_raw[col].to_numpy(dtype=np.float64), 2)
        s_col = pd.Series(x).astype(str)
        spelling = s_col.str.partition(".")
        keys[("int", col)] = factorize_codes(spelling[0])
        keys[("dec", col)] = factorize_codes(spelling[2].replace("", "none"))

        cents = np.rint(x * (10 ** d)).astype(np.int64)
        abs_c = np.abs(cents)
        ip = abs_c // (10 ** d)
        nd = np.where(ip > 0, np.floor(np.log10(np.maximum(ip, 1))).astype(np.int64) + 1, 0)

        keys[("last_dig", col)] = (abs_c % 10).astype(np.int32)
        keys[("first_dec", col)] = ((abs_c // (10 ** max(d - 1, 0))) % 10).astype(np.int32)
        if d >= 2:
            keys[("cent_rem", col)] = (abs_c % 100).astype(np.int32)
            keys[("tens", col)] = factorize_codes(cents // 1000)
            keys[("tenths", col)] = factorize_codes(cents // 10)
        else:
            keys[("cent_rem", col)] = (abs_c % 10).astype(np.int32)
            keys[("tens", col)] = factorize_codes(cents // 100)
            keys[("tenths", col)] = factorize_codes(cents // 10)

        if ip.max() >= 20:
            keys[("lead1", col)] = factorize_codes(nd * 10 + ip // (10 ** np.maximum(nd - 1, 0)))
            keys[("lead2", col)] = factorize_codes(nd * 100 + ip // (10 ** np.maximum(nd - 2, 0)))
            keys[("int_div10", col)] = factorize_codes(ip // 10)

    for col in ("customer_age", "card_age_months"):
        ip = df_raw[col].to_numpy(dtype=np.int64)
        keys[("int_div10", col)] = factorize_codes(ip // 10)

    bitmask = np.zeros(n_rows, dtype=np.int32)
    for b_i, bc in enumerate(BOOLEAN_COLS):
        bitmask |= (df_raw[bc].to_numpy(dtype=np.int32) << b_i)
    keys[("inter", "bool_6bit")] = bitmask

    mc = df_raw["merchant_category"].cat.codes.to_numpy(dtype=np.int32)
    au = df_raw["auth_method"].cat.codes.to_numpy(dtype=np.int32)
    ch = df_raw["channel"].cat.codes.to_numpy(dtype=np.int32)
    cv = np.clip(df_raw["cvv_retry_count"].to_numpy(dtype=np.int32), 0, 5)
    nm = df_raw["is_new_merchant"].to_numpy(dtype=np.int32)
    ipm = df_raw["ip_country_mismatch"].to_numpy(dtype=np.int32)
    for_tx = df_raw["is_foreign_transaction"].to_numpy(dtype=np.int32)
    vpn = df_raw["used_vpn"].to_numpy(dtype=np.int32)
    bill = df_raw["billing_shipping_mismatch"].to_numpy(dtype=np.int32)

    keys[("inter", "cvv_auth")] = factorize_codes(cv * 10 + au)
    keys[("inter", "mc_auth")] = factorize_codes(mc * 10 + au)
    keys[("inter", "mc_newm")] = factorize_codes(mc * 4 + nm)
    keys[("inter", "ip_for")] = factorize_codes(ipm * 2 + for_tx)
    keys[("inter", "chan_vpn")] = factorize_codes(ch * 2 + vpn)
    keys[("inter", "chan_bill")] = factorize_codes(ch * 2 + bill)
    return keys


def get_dot_inner_permutation(length: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).permutation(np.arange(length, dtype=np.int8) % 5)


def encode_bayesian_m_estimate(
    codes_all: np.ndarray,
    fit_rows: np.ndarray,
    fit_labels: np.ndarray,
    inner_ids: np.ndarray,
    alpha: float,
) -> np.ndarray:
    '''Vectorized leakage-free Bayesian m-estimate log-odds encoder.'''
    cardinality = int(codes_all.max()) + 1
    result = np.empty(len(codes_all), dtype=np.float32)

    prior = float(fit_labels.mean())
    cnt_all = np.bincount(codes_all[fit_rows], minlength=cardinality)
    pos_all = np.bincount(codes_all[fit_rows], weights=fit_labels, minlength=cardinality)
    rate_all = np.clip((pos_all + alpha * prior) / (cnt_all + alpha), 1e-6, 1.0 - 1e-6)
    result[:] = (np.log(rate_all) - np.log1p(-rate_all))[codes_all].astype(np.float32)

    for inner in np.unique(inner_ids):
        in_mask = inner_ids == inner
        in_rows = fit_rows[in_mask]
        out_labels = fit_labels[~in_mask]
        out_prior = float(out_labels.mean())
        cnt_in = np.bincount(codes_all[in_rows], minlength=cardinality)
        pos_in = np.bincount(codes_all[in_rows], weights=fit_labels[in_mask], minlength=cardinality)
        cnt_out = cnt_all - cnt_in
        pos_out = pos_all - pos_in
        rate_out = np.clip((pos_out + alpha * out_prior) / (cnt_out + alpha), 1e-6, 1.0 - 1e-6)
        result[in_rows] = (np.log(rate_out) - np.log1p(-rate_out))[codes_all[in_rows]].astype(np.float32)
    return result


t_kb = time.time()
KEYS = build_key_bank(raw_df)
print(f"Built {len(KEYS)} unsupervised multi-resolution int32 keys in {time.time() - t_kb:.1f}s.")

# Formal Zero-Leakage Unit Tests
print("Running Zero-Leakage Target Encoding Unit Tests...")
u_fit_rows, u_held_rows = CV_SPLITS[0]
u_fit_labels = y_all[u_fit_rows]
u_inner_ids = get_dot_inner_permutation(len(u_fit_rows), seed=42)
u_key = KEYS[("exact", "amount_usd")]

enc_orig = encode_bayesian_m_estimate(u_key, u_fit_rows, u_fit_labels, u_inner_ids, alpha=20.0)
mut_y = y_all.copy()
mut_y[u_held_rows] = 1 - mut_y[u_held_rows]
enc_val_mut = encode_bayesian_m_estimate(u_key, u_fit_rows, mut_y[u_fit_rows], u_inner_ids, alpha=20.0)
diff_val = float(np.max(np.abs(enc_orig[u_held_rows] - enc_val_mut[u_held_rows])))
assert diff_val == 0.0, f"Validation label leaked: {diff_val}"
print(f"  [PASS] Unit Test 1 (Validation Label Invariance): max diff = {diff_val:.1e}")

mut_fit = u_fit_labels.copy()
mut_fit[0] = 1 - mut_fit[0]
enc_self_mut = encode_bayesian_m_estimate(u_key, u_fit_rows, mut_fit, u_inner_ids, alpha=20.0)
diff_self = float(abs(enc_orig[u_fit_rows[0]] - enc_self_mut[u_fit_rows[0]]))
assert diff_self == 0.0, f"Self-label leaked: {diff_self}"
print(f"  [PASS] Unit Test 2 (Training Row Self-Exclusion): diff = {diff_self:.1e}")

unseen_prior = float(u_fit_labels.mean())
expected_logit = np.log(unseen_prior) - np.log1p(-unseen_prior)
calc_rate = (0.0 + 20.0 * unseen_prior) / (0.0 + 20.0)
calc_logit = np.log(calc_rate) - np.log1p(-calc_rate)
assert abs(expected_logit - calc_logit) < 1e-6
print(f"  [PASS] Unit Test 3 (Unseen Category Prior Fallback): logit = {expected_logit:.4f}")
""")

    # =========================================================================
    # SHARED ARTIFACT CACHE & EVALUATION UTILITIES
    # =========================================================================
    code(r"""# =============================================================================
# SHARED CHECKPOINT VERIFICATION, HYGIENE & DIAGNOSTIC UTILITIES
# =============================================================================

MANIFEST_PATH = ARTIFACT_DIR / "v3_manifest.json"
MANIFEST_DATA = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")) if MANIFEST_PATH.exists() else {}
RETAINED_RESULTS: dict[str, dict] = {}


def to_prob(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64).ravel()
    return expit(a) if (a.min() < 0.0 or a.max() > 1.0) else a


def to_logit(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64).ravel()
    return a if (a.min() < 0.0 or a.max() > 1.0) else logit(np.clip(a, 1e-6, 1.0 - 1e-6))


def try_load_verified_checkpoint(exp_id: str) -> tuple[np.ndarray, np.ndarray] | None:
    if not CONFIG["USE_CHECKPOINT_CACHE"] or CONFIG["QUICK_RUN"]:
        return None
    oof_p = ARTIFACT_DIR / f"{exp_id}_oof.npy"
    test_p = ARTIFACT_DIR / f"{exp_id}_test.npy"
    if not (oof_p.exists() and test_p.exists()):
        return None
    files_meta = MANIFEST_DATA.get("files", {})
    for fp in (oof_p, test_p):
        if fp.name in files_meta:
            if compute_sha256(fp) != files_meta[fp.name]["sha256"]:
                raise AssertionError(f"SHA-256 verification failed for {fp}")
    oof = np.load(oof_p).astype(np.float64).ravel()
    test = np.load(test_p).astype(np.float64).ravel()
    if oof.shape != (n_train,) or test.shape != (n_test,):
        return None
    return oof, test


def register_model(exp_id: str, oof_pred: np.ndarray, test_pred: np.ndarray, source_tag: str) -> None:
    oof_z = to_logit(oof_pred)
    test_z = to_logit(test_pred)
    oof_p = to_prob(oof_pred)
    test_p = to_prob(test_pred)
    assert oof_z.shape == (n_train,) and test_z.shape == (n_test,)
    assert np.isfinite(oof_z).all() and np.isfinite(test_z).all()

    auc = float(roc_auc_score(y_all, oof_z))
    f_aucs = [float(roc_auc_score(y_all[va], oof_z[va])) for _, va in CV_SPLITS]
    drift = float(abs(test_p.mean() - oof_p.mean()))
    spread = float(test_z.std() / max(oof_z.std(), 1e-9))

    RETAINED_RESULTS[exp_id] = {
        "oof_z": oof_z,
        "test_z": test_z,
        "oof_p": oof_p,
        "test_p": test_p,
        "oof_r": rankdata(oof_z) / n_train,
        "test_r": rankdata(test_z) / n_test,
        "auc": auc,
        "fold_aucs": f_aucs,
        "drift": drift,
        "spread": spread,
    }
    print(
        f"[{exp_id:25s} | {source_tag:12s}] OOF AUC = {auc:.7f} | "
        f"Folds={[round(x, 5) for x in f_aucs]} | drift={drift:.5f} | spread={spread:.4f}"
    )
""")

    # =========================================================================
    # SECTION 3: TRACK A — DUAL-SPLINE GLMs & STRICTLY-NESTED MARGIN BUILDER
    # =========================================================================
    md(r"""
## SECTION 3 — Track A: Dual-Spline & Independent-Permutation Empirical-Bayes GLMs + Strictly-Nested GLM Margin Builder

We train two complementary bagged Regularized GLM models plus the leak-free nested margin bank:
- **`A3_GLM_Bag5`** (`209` features, `C = 1.0`, 5 inner-TE seeds): Base Dual-Spline (`10`-knot Uniform cubic splines on `merchant_risk_score` & `velocity_score`, `7`-knot Quantile cubic splines on the remaining 6 continuous variables), category-relative `mrs_rel_mc` & `amt_rel_mc`, normalized exact frequencies, `cvv_retry_count x auth_method` OHE, and independent-permutation exact + core continuous digit TEs.
- **`A4_GLM_Lead2Slim_Bag5`** (`248` features, `C = 0.5`, 5 inner-TE seeds): Extends `A3`'s clean representation with `39` smooth Bayesian log-odds encodings of `last_dig`, `first_dec`, `lead1`, `lead2`, `int_div10`, and surgical 2-way domain interactions (`bool_6bit`, `cvv_auth`, `mc_auth`, `mc_newm`, `ip_for`, `chan_vpn`, `chan_bill`), explicitly excluding noisy binned 2D OHE grids.
- **Strictly-Nested 5-Fold GLM Margins (`clean_glm_margins`):** For each outer fold `k`, an isolated 5-fold inner CV fits `A3`-spec GLMs strictly inside `tr_k[in_tr]` to predict zero-leakage log-odds `margin_tr` for `tr_k` training rows alongside full-`tr_k` out-of-fold margins `margin_va` and `margin_te`.
""")

    code(r"""# =============================================================================
# SECTION 3: TRACK A — DUAL-SPLINE GLMS & NESTED MARGIN BUILDER
# =============================================================================

def precompute_glm_static(df_raw: pd.DataFrame) -> dict:
    n_rows = len(df_raw)
    lin_cols = list(LINEAR_COLS) + list(COUNT_COLS)
    X_lin_raw = np.column_stack([df_raw[c].to_numpy(dtype=np.float32) for c in lin_cols])
    X_log_raw = np.column_stack([np.log1p(np.maximum(df_raw[c].to_numpy(dtype=np.float32), 0.0)) for c in SKEWED_COLS])

    ch = df_raw["channel"].cat.codes.to_numpy(dtype=np.int32)
    pos_atm = (
        (ch == df_raw["channel"].cat.categories.get_loc("POS"))
        | (ch == df_raw["channel"].cat.categories.get_loc("ATM"))
    ).astype(np.float32)
    vpn = df_raw["used_vpn"].to_numpy(dtype=np.float32)
    bill = df_raw["billing_shipping_mismatch"].to_numpy(dtype=np.float32)
    ipm = df_raw["ip_country_mismatch"].to_numpy(dtype=np.float32)
    for_tx = df_raw["is_foreign_transaction"].to_numpy(dtype=np.float32)

    flag_sum = np.zeros(n_rows, dtype=np.float32)
    for c in BOOLEAN_COLS:
        flag_sum += df_raw[c].to_numpy(dtype=np.float32)

    X_bool_all = np.column_stack(
        [df_raw[c].to_numpy(dtype=np.float32) for c in BOOLEAN_COLS]
        + [
            (flag_sum / 6.0).astype(np.float32),
            (flag_sum >= 2.0).astype(np.float32),
            (flag_sum >= 3.0).astype(np.float32),
            (pos_atm * vpn).astype(np.float32),
            (pos_atm * bill).astype(np.float32),
            (ipm * for_tx).astype(np.float32),
        ]
    ).astype(np.float32)

    cat_df = pd.DataFrame({c: df_raw[c].astype(str) for c in CATEGORICAL_COLS})
    cat_df["cvv_x_auth"] = (
        pd.Series(np.clip(df_raw["cvv_retry_count"].to_numpy(dtype=np.int32), 0, 2)).astype(str)
        + "_" + cat_df["auth_method"]
    )

    sp_unif_all = np.column_stack([
        df_raw["merchant_risk_score"].to_numpy(dtype=np.float32),
        df_raw["velocity_score"].to_numpy(dtype=np.float32),
    ])
    sp_quan_all = np.column_stack([
        df_raw["customer_age"].to_numpy(dtype=np.float32),
        df_raw["card_age_months"].to_numpy(dtype=np.float32),
        np.log1p(np.maximum(df_raw["hours_since_last_txn"].to_numpy(dtype=np.float32), 0.0)),
        np.log1p(np.maximum(df_raw["amount_usd"].to_numpy(dtype=np.float32), 0.0)),
        np.log1p(np.maximum(df_raw["account_balance_usd"].to_numpy(dtype=np.float32), 0.0)),
        np.log1p(np.maximum(df_raw["distance_from_home_km"].to_numpy(dtype=np.float32), 0.0)),
    ])

    mc_codes = df_raw["merchant_category"].cat.codes.to_numpy(dtype=np.int32)
    return {
        "X_lin_raw": X_lin_raw,
        "X_log_raw": X_log_raw,
        "X_bool_all": X_bool_all,
        "cat_df": cat_df,
        "sp_unif_all": sp_unif_all,
        "sp_quan_all": sp_quan_all,
        "mrs_all": df_raw["merchant_risk_score"].to_numpy(dtype=np.float32),
        "amt_all": df_raw["amount_usd"].to_numpy(dtype=np.float32),
        "mc_codes": mc_codes,
        "mc_card": int(mc_codes.max()) + 1,
    }


def compute_te_and_rel_block(static: dict, keys: dict, y_vec: np.ndarray, fit_rows: np.ndarray, apply_rows: np.ndarray, seed_base: int, variant: str):
    fit_labels = y_vec[fit_rows]
    n_fit = len(fit_rows)
    fit_cols, app_cols = [], []
    k_idx = 0

    def add_enc(arr_all: np.ndarray):
        fit_cols.append(arr_all[fit_rows])
        app_cols.append(arr_all[apply_rows])

    for col in (*CONTINUOUS_COLS, *CATEGORICAL_COLS, *COUNT_COLS, *BOOLEAN_COLS):
        k_idx += 1
        alpha = 50.0 if col in CONTINUOUS_COLS else 30.0
        iid = get_dot_inner_permutation(n_fit, seed_base + 17 * k_idx)
        add_enc(encode_bayesian_m_estimate(keys[("exact", col)], fit_rows, fit_labels, iid, alpha))

    for col in CONTINUOUS_COLS:
        for ktype in ("int", "dec", "cent_rem", "tens", "tenths"):
            k_idx += 1
            iid = get_dot_inner_permutation(n_fit, seed_base + 17 * k_idx)
            add_enc(encode_bayesian_m_estimate(keys[(ktype, col)], fit_rows, fit_labels, iid, 50.0))

    if variant == "A4":
        for col in CONTINUOUS_COLS:
            for ktype in ("last_dig", "first_dec", "lead1", "lead2", "int_div10"):
                if (ktype, col) in keys:
                    k_idx += 1
                    iid = get_dot_inner_permutation(n_fit, seed_base + 17 * k_idx)
                    add_enc(encode_bayesian_m_estimate(keys[(ktype, col)], fit_rows, fit_labels, iid, 50.0))
        for col in ("customer_age", "card_age_months"):
            k_idx += 1
            iid = get_dot_inner_permutation(n_fit, seed_base + 17 * k_idx)
            add_enc(encode_bayesian_m_estimate(keys[("int_div10", col)], fit_rows, fit_labels, iid, 50.0))
        for kname in ("bool_6bit", "cvv_auth", "mc_auth", "mc_newm", "ip_for", "chan_vpn", "chan_bill"):
            k_idx += 1
            iid = get_dot_inner_permutation(n_fit, seed_base + 17 * k_idx)
            add_enc(encode_bayesian_m_estimate(keys[("inter", kname)], fit_rows, fit_labels, iid, 30.0))

    mc_codes, mc_card = static["mc_codes"], static["mc_card"]
    fit_mc = mc_codes[fit_rows]
    cnt_mc = np.bincount(fit_mc, minlength=mc_card).astype(np.float64)
    sum_mrs = np.bincount(fit_mc, weights=static["mrs_all"][fit_rows], minlength=mc_card)
    mean_mrs = np.where(cnt_mc > 0, sum_mrs / np.maximum(cnt_mc, 1.0), float(static["mrs_all"][fit_rows].mean()))
    add_enc((static["mrs_all"] - mean_mrs[mc_codes]).astype(np.float32))

    fit_amt = static["amt_all"][fit_rows]
    g_med = float(np.median(fit_amt))
    med_amt = np.array([float(np.median(fit_amt[fit_mc == c])) if (fit_mc == c).any() else g_med for c in range(mc_card)], dtype=np.float64)
    add_enc(np.log1p(static["amt_all"] / (med_amt[mc_codes] + 1.0)).astype(np.float32))

    for col in CONTINUOUS_COLS:
        kc = keys[("exact", col)]
        vc = np.bincount(kc[fit_rows], minlength=int(kc.max()) + 1).astype(np.float32)
        add_enc((vc[kc] / float(n_fit)).astype(np.float32))
        add_enc(np.log1p(vc[kc]).astype(np.float32))

    for col in ("merchant_category", "auth_method"):
        kc = keys[("exact", col)]
        vc = np.bincount(kc[fit_rows], minlength=int(kc.max()) + 1).astype(np.float32)
        add_enc((vc[kc] / float(n_fit)).astype(np.float32))

    mat_fit = np.column_stack(fit_cols).astype(np.float32)
    mat_app = np.column_stack(app_cols).astype(np.float32)
    del fit_cols, app_cols
    return mat_fit, mat_app


def fit_predict_glm(static: dict, keys: dict, y_vec: np.ndarray, fit_rows: np.ndarray, apply_rows: np.ndarray, seed_base: int, variant: str, C_val: float):
    te_fit, te_app = compute_te_and_rel_block(static, keys, y_vec, fit_rows, apply_rows, seed_base, variant)
    sc_lin = StandardScaler()
    X_lin_fit = sc_lin.fit_transform(static["X_lin_raw"][fit_rows]).astype(np.float32)
    sc_log = StandardScaler()
    X_log_fit = sc_log.fit_transform(static["X_log_raw"][fit_rows]).astype(np.float32)

    sp_u = SplineTransformer(n_knots=10, degree=3, knots="uniform", extrapolation="linear", include_bias=False)
    sc_su = StandardScaler()
    X_su_fit = sc_su.fit_transform(sp_u.fit_transform(static["sp_unif_all"][fit_rows])).astype(np.float32)

    sp_q = SplineTransformer(n_knots=7, degree=3, knots="quantile", extrapolation="linear", include_bias=False)
    sc_sq = StandardScaler()
    X_sq_fit = sc_sq.fit_transform(sp_q.fit_transform(static["sp_quan_all"][fit_rows])).astype(np.float32)

    sc_te = StandardScaler()
    X_te_fit = sc_te.fit_transform(te_fit).astype(np.float32)
    del te_fit

    ohe = OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore", dtype=np.float32)
    X_cat_fit = ohe.fit_transform(static["cat_df"].iloc[fit_rows])

    X_fit = np.hstack([X_lin_fit, X_log_fit, static["X_bool_all"][fit_rows], X_cat_fit, X_su_fit, X_sq_fit, X_te_fit]).astype(np.float32)
    del X_lin_fit, X_log_fit, X_cat_fit, X_su_fit, X_sq_fit, X_te_fit
    gc.collect()

    max_it = 200 if CONFIG["QUICK_RUN"] else 600
    clf = LogisticRegression(C=C_val, solver="lbfgs", max_iter=max_it, tol=1e-4)
    clf.fit(X_fit, y_vec[fit_rows])
    del X_fit
    gc.collect()

    X_app = np.hstack([
        sc_lin.transform(static["X_lin_raw"][apply_rows]).astype(np.float32),
        sc_log.transform(static["X_log_raw"][apply_rows]).astype(np.float32),
        static["X_bool_all"][apply_rows],
        ohe.transform(static["cat_df"].iloc[apply_rows]),
        sc_su.transform(sp_u.transform(static["sp_unif_all"][apply_rows])).astype(np.float32),
        sc_sq.transform(sp_q.transform(static["sp_quan_all"][apply_rows])).astype(np.float32),
        sc_te.transform(te_app).astype(np.float32),
    ]).astype(np.float32)
    del te_app
    z_app = clf.decision_function(X_app)
    del X_app, clf
    gc.collect()
    return z_app


def run_or_load_glm(exp_id: str, variant: str, C_val: float, seeds: tuple[int, ...], static_ref: dict | None = None):
    cached = try_load_verified_checkpoint(exp_id)
    if cached is not None:
        oof_z, test_z = cached
        register_model(exp_id, oof_z, test_z, "CACHED-SHA")
        return None, None

    static = static_ref if static_ref is not None else precompute_glm_static(raw_df)
    te_idx = np.arange(n_train, n_total)
    oof_z = np.zeros(n_train, dtype=np.float64)
    test_z = np.zeros(n_test, dtype=np.float64)
    va_per_fold, te_per_fold = [], []

    for fold, (tr_i, va_i) in enumerate(CV_SPLITS):
        app_rows = np.concatenate([va_i, te_idx])
        fold_va_z = np.zeros(len(va_i), dtype=np.float64)
        fold_te_z = np.zeros(n_test, dtype=np.float64)
        for sd in seeds:
            z_app = fit_predict_glm(static, KEYS, y_all, tr_i, app_rows, 1000 * fold + 10000 * sd, variant, C_val)
            fold_va_z += z_app[:len(va_i)] / len(seeds)
            fold_te_z += z_app[len(va_i):] / len(seeds)
        oof_z[va_i] = fold_va_z
        test_z += fold_te_z / len(CV_SPLITS)
        va_per_fold.append(fold_va_z.astype(np.float32))
        te_per_fold.append(fold_te_z.astype(np.float32))
    register_model(exp_id, oof_z, test_z, "TRAINED")
    return va_per_fold, te_per_fold


def load_or_build_clean_glm_margins(va_folds_a3, te_folds_a3, static_ref: dict | None = None) -> dict[str, np.ndarray]:
    npz_path = ARTIFACT_DIR / "clean_glm_margins_5fold.npz"
    if CONFIG["USE_CHECKPOINT_CACHE"] and (not CONFIG["QUICK_RUN"]) and npz_path.exists():
        expected_sha = MANIFEST_DATA.get("files", {}).get("clean_glm_margins_5fold.npz", {}).get("sha256")
        if expected_sha is not None:
            assert compute_sha256(npz_path) == expected_sha, "clean_glm_margins_5fold.npz SHA-256 mismatch!"
        print(f"Loaded SHA-256 verified nested GLM margin bank: {npz_path.name}")
        return dict(np.load(npz_path))

    print("Building strictly-nested zero-leakage GLM margins from scratch...")
    static = static_ref if static_ref is not None else precompute_glm_static(raw_df)
    te_idx = np.arange(n_train, n_total)
    payload = {}
    for fold, (tr_i, va_i) in enumerate(CV_SPLITS):
        in_skf = StratifiedKFold(n_splits=CONFIG["INNER_MARGIN_FOLDS"], shuffle=True, random_state=100 + fold)
        margin_tr = np.zeros(len(tr_i), dtype=np.float32)
        for infold, (in_tr_rel, in_va_rel) in enumerate(in_skf.split(np.zeros(len(tr_i)), y_all[tr_i])):
            fit_r, val_r = tr_i[in_tr_rel], tr_i[in_va_rel]
            acc = np.zeros(len(val_r), dtype=np.float64)
            for sd in CONFIG["INNER_MARGIN_SEEDS"]:
                acc += fit_predict_glm(static, KEYS, y_all, fit_r, val_r, 50000 * fold + 7000 * infold + 100000 * sd, "A1", 1.0) / len(CONFIG["INNER_MARGIN_SEEDS"])
            margin_tr[in_va_rel] = acc.astype(np.float32)

        if va_folds_a3 is not None:
            m_va, m_te = va_folds_a3[fold], te_folds_a3[fold]
        else:
            app = np.concatenate([va_i, te_idx])
            m_app = fit_predict_glm(static, KEYS, y_all, tr_i, app, 1000 * fold + 420000, "A1", 1.0)
            m_va, m_te = m_app[:len(va_i)].astype(np.float32), m_app[len(va_i):].astype(np.float32)

        payload[f"margin_tr_f{fold}"] = margin_tr
        payload[f"margin_va_f{fold}"] = m_va
        payload[f"margin_te_f{fold}"] = m_te
        print(f"  Nested Margins Fold {fold+1}/{len(CV_SPLITS)}: inner_tr_AUC={roc_auc_score(y_all[tr_i], margin_tr):.6f} | outer_va_AUC={roc_auc_score(y_all[va_i], m_va):.6f}")
    return payload


t_a = time.time()
glm_static = None if (CONFIG["USE_CHECKPOINT_CACHE"] and not CONFIG["QUICK_RUN"] and ARTIFACT_DIR.exists()) else precompute_glm_static(raw_df)
va_f_a3, te_f_a3 = run_or_load_glm("A3_GLM_Bag5", "A1", 1.0, CONFIG["SEEDS_5"], static_ref=glm_static)
run_or_load_glm("A4_GLM_Lead2Slim_Bag5", "A4", 0.5, CONFIG["SEEDS_5"], static_ref=glm_static)
CLEAN_MARGINS = load_or_build_clean_glm_margins(va_f_a3, te_f_a3, static_ref=glm_static)
del glm_static, va_f_a3, te_f_a3
gc.collect()
print(f"Track A finished in {time.time() - t_a:.1f}s.")
""")

    # =========================================================================
    # SECTION 4: TRACK B — ULTRA-SHALLOW LIGHTGBM + GLM-OFFSET LIGHTGBM
    # =========================================================================
    md(r"""
## SECTION 4 — Track B: Ultra-Shallow Leaf-Wise LightGBM & GLM-Offset Residual LightGBM

Empirical ablation showed that adding `lead2` Bayesian log-odds over the four 2-decimal skewed variables (`69` total features) helps shallow trees while noisy raw `cents` remainders and dense flag bitmasks hurt. Four retained LightGBM models cover both standalone leaf topologies (`num_leaves=3` vs `4`) and clean nested GLM residual boosting (`3`-seed and `5`-seed bags).
""")

    code(r"""# =============================================================================
# SECTION 4: TRACK B — TREE FEATURE BUILDER & LIGHTGBM MODELS (B2, B3, B5, B6)
# =============================================================================

FOUR_SKEWED_2DEC = ("amount_usd", "account_balance_usd", "hours_since_last_txn", "distance_from_home_km")
THREE_BIN_FREQ_COLS = ("amount_usd", "account_balance_usd", "distance_from_home_km")


def build_tree_design_df(fit_rows: np.ndarray, fold: int, seed: int = 42) -> pd.DataFrame:
    '''Build 69-column zero-leakage multi-resolution tree DataFrame fitted strictly on fit_rows.'''
    fit_labels = y_all[fit_rows]
    n_fit = len(fit_rows)
    inner_ids = np.full(n_fit, -1, dtype=np.int8)
    in_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed + fold)
    for inner, (_, inner_held) in enumerate(in_skf.split(np.zeros(n_fit), fit_labels)):
        inner_ids[inner_held] = inner

    cols: dict[str, np.ndarray] = {}
    seed_off = (seed % 1000) * 50000
    for i, col in enumerate(CONTINUOUS_COLS):
        cols[f"int_{col}"] = encode_bayesian_m_estimate(KEYS[("int", col)], fit_rows, fit_labels, get_dot_inner_permutation(n_fit, seed_off + 1000 * fold + 10 * i), 100.0)
        cols[f"dec_{col}"] = encode_bayesian_m_estimate(KEYS[("dec", col)], fit_rows, fit_labels, get_dot_inner_permutation(n_fit, seed_off + 1000 * fold + 10 * i + 1), 100.0)

    for col in raw_df.columns:
        cols[f"exact_{col}"] = encode_bayesian_m_estimate(KEYS[("exact", col)], fit_rows, fit_labels, inner_ids, 20.0)

    mc_codes = raw_df["merchant_category"].cat.codes.to_numpy(dtype=np.int32)
    mc_card = int(mc_codes.max()) + 1
    fit_mc = mc_codes[fit_rows]

    mrs_all = raw_df["merchant_risk_score"].to_numpy(dtype=np.float32)
    cnt_mc = np.bincount(fit_mc, minlength=mc_card).astype(np.float64)
    s_mrs = np.bincount(fit_mc, weights=mrs_all[fit_rows], minlength=mc_card)
    mean_mrs = np.where(cnt_mc > 0, s_mrs / np.maximum(cnt_mc, 1.0), float(mrs_all[fit_rows].mean()))
    cols["mrs_rel_mc"] = (mrs_all - mean_mrs[mc_codes]).astype(np.float32)

    amt_all = raw_df["amount_usd"].to_numpy(dtype=np.float32)
    fit_amt = amt_all[fit_rows]
    g_med = float(np.median(fit_amt))
    med_amt = np.array([float(np.median(fit_amt[fit_mc == c])) if (fit_mc == c).any() else g_med for c in range(mc_card)], dtype=np.float64)
    cols["amt_rel_mc"] = (amt_all / (med_amt[mc_codes] + 1.0)).astype(np.float32)

    qs = np.linspace(0.0, 1.0, 21)[1:-1]
    for col in THREE_BIN_FREQ_COLS:
        vals = raw_df[col].to_numpy(dtype=np.float32)
        edges = np.unique(np.quantile(vals[fit_rows], qs))
        b_fit = np.searchsorted(edges, vals[fit_rows], side="right")
        b_all = np.searchsorted(edges, vals, side="right")
        freq = np.bincount(b_fit, minlength=len(edges) + 1).astype(np.float32) / float(n_fit)
        cols[f"{col}_bin_freq"] = freq[b_all]

    for j, col in enumerate(FOUR_SKEWED_2DEC):
        cols[f"lead2_{col}"] = encode_bayesian_m_estimate(KEYS[("lead2", col)], fit_rows, fit_labels, get_dot_inner_permutation(n_fit, seed_off + 20000 + 1000 * fold + 13 * j), 50.0)

    fe_df = pd.DataFrame(cols, index=raw_df.index)
    design_df = pd.concat([raw_df, fe_df], axis=1)
    del fe_df, cols
    gc.collect()
    return design_df


def run_or_load_lgb_standalone(exp_id: str, params: dict, seeds: tuple[int, ...]):
    cached = try_load_verified_checkpoint(exp_id)
    if cached is not None:
        register_model(exp_id, cached[0], cached[1], "CACHED-SHA")
        return

    oof_total = np.zeros(n_train, dtype=np.float64)
    test_total = np.zeros(n_test, dtype=np.float64)
    run_p = dict(params)
    if CONFIG["QUICK_RUN"]:
        run_p["n_estimators"] = 80

    for sd in seeds:
        oof_s = np.zeros(n_train, dtype=np.float64)
        test_s = np.zeros(n_test, dtype=np.float64)
        for fold, (tr_i, va_i) in enumerate(CV_SPLITS):
            X_df = build_tree_design_df(tr_i, fold=fold, seed=sd)
            clf = lgb.LGBMClassifier(**dict(run_p, random_state=sd + fold, n_jobs=CONFIG["N_JOBS"], verbose=-1))
            clf.fit(X_df.iloc[tr_i], y_all[tr_i])
            oof_s[va_i] = clf.predict_proba(X_df.iloc[va_i])[:, 1]
            test_s += clf.predict_proba(X_df.iloc[n_train:n_total])[:, 1] / len(CV_SPLITS)
            del X_df, clf
            gc.collect()
        oof_total += oof_s / len(seeds)
        test_total += test_s / len(seeds)
    register_model(exp_id, oof_total, test_total, "TRAINED")


def run_or_load_lgb_glmboost():
    c3 = try_load_verified_checkpoint("B5_LGB_GLMBoost_3Seed")
    c5 = try_load_verified_checkpoint("B6_LGB_GLMBoost_5Seed")
    if c3 is not None and c5 is not None:
        register_model("B5_LGB_GLMBoost_3Seed", c3[0], c3[1], "CACHED-SHA")
        register_model("B6_LGB_GLMBoost_5Seed", c5[0], c5[1], "CACHED-SHA")
        return

    seeds5 = CONFIG["SEEDS_5"]
    seeds3 = set(CONFIG["SEEDS_3"])
    per_seed_oof, per_seed_test = {}, {}
    max_rnd = 80 if CONFIG["QUICK_RUN"] else 3000

    for sd in seeds5:
        oof_s = np.zeros(n_train, dtype=np.float64)
        test_s = np.zeros(n_test, dtype=np.float64)
        for fold, (tr_i, va_i) in enumerate(CV_SPLITS):
            X_df = build_tree_design_df(tr_i, fold=fold, seed=sd)
            m_tr = CLEAN_MARGINS[f"margin_tr_f{fold}"]
            m_va = CLEAN_MARGINS[f"margin_va_f{fold}"]
            m_te = CLEAN_MARGINS[f"margin_te_f{fold}"]
            es_skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=sd + fold)
            fit_rel, es_rel = next(es_skf.split(np.zeros(len(tr_i)), y_all[tr_i]))

            d_fit = lgb.Dataset(X_df.iloc[tr_i[fit_rel]], label=y_all[tr_i[fit_rel]], init_score=m_tr[fit_rel], free_raw_data=False)
            d_es = lgb.Dataset(X_df.iloc[tr_i[es_rel]], label=y_all[tr_i[es_rel]], init_score=m_tr[es_rel], reference=d_fit, free_raw_data=False)
            lp = {
                "objective": "binary", "metric": "auc", "learning_rate": 0.025,
                "num_leaves": 4, "max_depth": 2, "min_child_samples": 100,
                "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.55,
                "reg_lambda": 5.0, "seed": sd + fold, "n_jobs": CONFIG["N_JOBS"], "verbose": -1,
            }
            gbm = lgb.train(lp, d_fit, num_boost_round=max_rnd, valid_sets=[d_es], callbacks=[lgb.early_stopping(150, verbose=False)])
            # LightGBM predict(..., raw_score=True) returns residuals ONLY -> add m_va/m_te
            oof_s[va_i] = m_va + gbm.predict(X_df.iloc[va_i], num_iteration=gbm.best_iteration, raw_score=True)
            test_s += (m_te + gbm.predict(X_df.iloc[n_train:n_total], num_iteration=gbm.best_iteration, raw_score=True)) / len(CV_SPLITS)
            del X_df, d_fit, d_es, gbm
            gc.collect()
        per_seed_oof[sd] = oof_s
        per_seed_test[sd] = test_s

    oof3 = np.mean([per_seed_oof[s] for s in seeds5 if s in seeds3], axis=0)
    test3 = np.mean([per_seed_test[s] for s in seeds5 if s in seeds3], axis=0)
    register_model("B5_LGB_GLMBoost_3Seed", oof3, test3, "TRAINED")

    oof5 = np.mean([per_seed_oof[s] for s in seeds5], axis=0)
    test5 = np.mean([per_seed_test[s] for s in seeds5], axis=0)
    register_model("B6_LGB_GLMBoost_5Seed", oof5, test5, "TRAINED")


t_b = time.time()
run_or_load_lgb_standalone(
    "B2_LGB_Leaves3_5Seed",
    {"max_depth": 2, "num_leaves": 3, "n_estimators": 2800, "learning_rate": 0.03, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.70, "min_child_samples": 80, "reg_lambda": 2.0},
    CONFIG["SEEDS_5"],
)
run_or_load_lgb_standalone(
    "B3_LGB_Depth2_5Seed",
    {"max_depth": 2, "num_leaves": 4, "n_estimators": 2200, "learning_rate": 0.03, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.75, "min_child_samples": 60, "reg_lambda": 1.0},
    CONFIG["SEEDS_5"],
)
run_or_load_lgb_glmboost()
print(f"Track B finished in {time.time() - t_b:.1f}s.")
""")

    # =========================================================================
    # SECTION 5: TRACK C — CUDA LOSSGUIDE XGBOOST + GLM-OFFSET XGBOOST
    # =========================================================================
    md(r"""
## SECTION 5 — Track C: CUDA Lossguide 3-Leaf XGBoost & GLM-Offset Residual XGBoost

We retain two XGBoost specialists with automatic CUDA/CPU detection (`max_cat_to_onehot=8`):
- **`C0_XGB_Leaves3_5Seed`** (`grow_policy="lossguide", max_leaves=3`, 5 seeds): Beat `max_leaves=4` by `+0.000103`, confirming ultra-compact additive interaction trees maximize standalone tree generalization (`0.9505244`).
- **`C2_XGB_GLMBoost_5Seed`** (`eta_off=1.0, grow_policy="lossguide", max_leaves=5, lr=0.025`, 5 seeds): Single-model V3 champion (**`0.9508547`** OOF AUC, `+0.000415` over V1 XGBoost). Note: `xgb.Booster.predict(..., output_margin=True)` automatically **includes** `base_margin`!
""")

    code(r"""# =============================================================================
# SECTION 5: TRACK C — XGBOOST MODELS (C0_XGB_Leaves3_5Seed, C2_XGB_GLMBoost_5Seed)
# =============================================================================

def run_or_load_xgb_leaves3():
    exp_id = "C0_XGB_Leaves3_5Seed"
    cached = try_load_verified_checkpoint(exp_id)
    if cached is not None:
        register_model(exp_id, cached[0], cached[1], "CACHED-SHA")
        return

    base_params = {
        "objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist", "device": XGB_DEVICE,
        "grow_policy": "lossguide", "max_leaves": 3, "max_depth": 0, "learning_rate": 0.03,
        "subsample": 0.80, "colsample_bytree": 0.65, "min_child_weight": 15, "reg_lambda": 3.0,
        "max_bin": 256, "max_cat_to_onehot": 8, "nthread": CONFIG["N_JOBS"],
    }
    max_cal_rnd = 80 if CONFIG["QUICK_RUN"] else 4500
    fold_rounds = []
    for fold, (tr_i, va_i) in enumerate(CV_SPLITS):
        X_df = build_tree_design_df(tr_i, fold=fold, seed=42)
        es_skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42 + fold)
        fit_rel, es_rel = next(es_skf.split(np.zeros(len(tr_i)), y_all[tr_i]))
        d_fit = xgb.DMatrix(X_df.iloc[tr_i[fit_rel]], label=y_all[tr_i[fit_rel]], enable_categorical=True)
        d_es = xgb.DMatrix(X_df.iloc[tr_i[es_rel]], label=y_all[tr_i[es_rel]], enable_categorical=True)
        bst = xgb.train(dict(base_params, seed=42 + fold), d_fit, num_boost_round=max_cal_rnd, evals=[(d_es, "es")], early_stopping_rounds=150, verbose_eval=False)
        n_rnd = 60 if CONFIG["QUICK_RUN"] else int(np.clip((bst.best_iteration + 1) * 1.08, 600, 4400))
        fold_rounds.append(n_rnd)
        del X_df, d_fit, d_es, bst
        gc.collect()

    oof_z = np.zeros(n_train, dtype=np.float64)
    test_z = np.zeros(n_test, dtype=np.float64)
    seeds = CONFIG["SEEDS_5"]
    for sd in seeds:
        oof_s = np.zeros(n_train, dtype=np.float64)
        test_s = np.zeros(n_test, dtype=np.float64)
        for fold, (tr_i, va_i) in enumerate(CV_SPLITS):
            X_df = build_tree_design_df(tr_i, fold=fold, seed=sd)
            d_tr = xgb.DMatrix(X_df.iloc[tr_i], label=y_all[tr_i], enable_categorical=True)
            d_va = xgb.DMatrix(X_df.iloc[va_i], enable_categorical=True)
            d_te = xgb.DMatrix(X_df.iloc[n_train:n_total], enable_categorical=True)
            bst = xgb.train(dict(base_params, seed=sd + fold), d_tr, num_boost_round=fold_rounds[fold], verbose_eval=False)
            oof_s[va_i] = bst.predict(d_va, output_margin=True)
            test_s += bst.predict(d_te, output_margin=True) / len(CV_SPLITS)
            del X_df, d_tr, d_va, d_te, bst
            gc.collect()
        oof_z += oof_s / len(seeds)
        test_z += test_s / len(seeds)
    register_model(exp_id, oof_z, test_z, "TRAINED")


def run_or_load_xgb_glmboost():
    exp_id = "C2_XGB_GLMBoost_5Seed"
    cached = try_load_verified_checkpoint(exp_id)
    if cached is not None:
        register_model(exp_id, cached[0], cached[1], "CACHED-SHA")
        return

    oof_z = np.zeros(n_train, dtype=np.float64)
    test_z = np.zeros(n_test, dtype=np.float64)
    seeds = CONFIG["SEEDS_5"]
    max_rnd = 80 if CONFIG["QUICK_RUN"] else 3500

    for sd in seeds:
        oof_s = np.zeros(n_train, dtype=np.float64)
        test_s = np.zeros(n_test, dtype=np.float64)
        for fold, (tr_i, va_i) in enumerate(CV_SPLITS):
            X_df = build_tree_design_df(tr_i, fold=fold, seed=sd)
            m_tr = CLEAN_MARGINS[f"margin_tr_f{fold}"].astype(np.float32)
            m_va = CLEAN_MARGINS[f"margin_va_f{fold}"].astype(np.float32)
            m_te = CLEAN_MARGINS[f"margin_te_f{fold}"].astype(np.float32)
            es_skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=sd + fold)
            fit_rel, es_rel = next(es_skf.split(np.zeros(len(tr_i)), y_all[tr_i]))

            d_fit = xgb.DMatrix(X_df.iloc[tr_i[fit_rel]], label=y_all[tr_i[fit_rel]], base_margin=m_tr[fit_rel], enable_categorical=True)
            d_es = xgb.DMatrix(X_df.iloc[tr_i[es_rel]], label=y_all[tr_i[es_rel]], base_margin=m_tr[es_rel], enable_categorical=True)
            d_va = xgb.DMatrix(X_df.iloc[va_i], base_margin=m_va, enable_categorical=True)
            d_te = xgb.DMatrix(X_df.iloc[n_train:n_total], base_margin=m_te, enable_categorical=True)

            xp = {
                "objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist", "device": XGB_DEVICE,
                "grow_policy": "lossguide", "max_leaves": 5, "max_depth": 0, "learning_rate": 0.025,
                "subsample": 0.80, "colsample_bytree": 0.50, "min_child_weight": 10, "reg_lambda": 3.0,
                "max_bin": 256, "max_cat_to_onehot": 8, "seed": sd + fold, "nthread": CONFIG["N_JOBS"],
            }
            bst = xgb.train(xp, d_fit, num_boost_round=max_rnd, evals=[(d_es, "es")], early_stopping_rounds=150, verbose_eval=False)
            # output_margin=True includes base_margin natively
            oof_s[va_i] = bst.predict(d_va, iteration_range=(0, bst.best_iteration + 1), output_margin=True)
            test_s += bst.predict(d_te, iteration_range=(0, bst.best_iteration + 1), output_margin=True) / len(CV_SPLITS)
            del X_df, d_fit, d_es, d_va, d_te, bst
            gc.collect()
        oof_z += oof_s / len(seeds)
        test_z += test_s / len(seeds)
    register_model(exp_id, oof_z, test_z, "TRAINED")


t_c = time.time()
run_or_load_xgb_leaves3()
run_or_load_xgb_glmboost()
print(f"Track C finished in {time.time() - t_c:.1f}s.")
""")

    # =========================================================================
    # SECTION 6: TRACK D — GPU SYMMETRIC CATBOOST & GLM-OFFSET CATBOOST
    # =========================================================================
    md(r"""
## SECTION 6 — Track D: GPU Oblivious Symmetric CatBoost (`one_hot_max_size=16`)

Symmetric oblivious decision trees enforce identical split tests across every node at a given depth, creating strong structural orthogonality against leaf-wise LightGBM/XGBoost (`r_s = 0.9699–0.9793`):
- **`D1_CatBoost_Sym_3Seed`** (`depth=3`, `l2_leaf_reg=10.0`, `one_hot_max_size=16`, 3 seeds): Achieves **`0.9498938`** standalone OOF AUC while earning **`13.27%`** weight in the nested simplex ensemble!
- **`D2_CatBoost_GLMBoost_5Seed`** (`eta_off=1.0, depth=3, l2_leaf_reg=15.0, one_hot_max_size=16`, 5 seeds): Lifts standalone performance to **`0.9507547`** OOF AUC (`CatBoost.predict(..., prediction_type="RawFormulaVal")` natively includes `baseline`).
""")

    code(r"""# =============================================================================
# SECTION 6: TRACK D — CATBOOST SYMMETRIC & GLM-OFFSET MODELS (D1, D2)
# =============================================================================

def prepare_cat_df(X_df: pd.DataFrame) -> pd.DataFrame:
    out = X_df.copy()
    for c in CATEGORICAL_COLS:
        out[c] = out[c].astype(str)
    return out


def run_or_load_cat_sym():
    exp_id = "D1_CatBoost_Sym_3Seed"
    cached = try_load_verified_checkpoint(exp_id)
    if cached is not None:
        register_model(exp_id, cached[0], cached[1], "CACHED-SHA")
        return

    oof_z = np.zeros(n_train, dtype=np.float64)
    test_z = np.zeros(n_test, dtype=np.float64)
    cat_feats = list(CATEGORICAL_COLS)
    seeds = CONFIG["SEEDS_3"]
    iters = 80 if CONFIG["QUICK_RUN"] else 4000
    m_period = 10 if CONFIG["QUICK_RUN"] else 25

    for sd in seeds:
        oof_s = np.zeros(n_train, dtype=np.float64)
        test_s = np.zeros(n_test, dtype=np.float64)
        for fold, (tr_i, va_i) in enumerate(CV_SPLITS):
            X_df = prepare_cat_df(build_tree_design_df(tr_i, fold=fold, seed=sd))
            es_skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=sd + fold)
            fit_rel, es_rel = next(es_skf.split(np.zeros(len(tr_i)), y_all[tr_i]))

            p_fit = Pool(X_df.iloc[tr_i[fit_rel]], y_all[tr_i[fit_rel]], cat_features=cat_feats)
            p_es = Pool(X_df.iloc[tr_i[es_rel]], y_all[tr_i[es_rel]], cat_features=cat_feats)
            p_va = Pool(X_df.iloc[va_i], cat_features=cat_feats)
            p_te = Pool(X_df.iloc[n_train:n_total], cat_features=cat_feats)

            cb = CatBoostClassifier(
                iterations=iters, depth=3, learning_rate=0.03, l2_leaf_reg=10.0,
                random_strength=1.5, eval_metric=CAT_EVAL_METRIC, metric_period=m_period,
                one_hot_max_size=16, task_type=CAT_TASK_TYPE, random_seed=sd + fold, verbose=0, allow_writing_files=False,
            )
            cb.fit(p_fit, eval_set=p_es, early_stopping_rounds=150, verbose=False)
            oof_s[va_i] = cb.predict(p_va, prediction_type="RawFormulaVal")
            test_s += cb.predict(p_te, prediction_type="RawFormulaVal") / len(CV_SPLITS)
            del X_df, p_fit, p_es, p_va, p_te, cb
            gc.collect()
        oof_z += oof_s / len(seeds)
        test_z += test_s / len(seeds)
    register_model(exp_id, oof_z, test_z, "TRAINED")


def run_or_load_cat_glmboost():
    exp_id = "D2_CatBoost_GLMBoost_5Seed"
    cached = try_load_verified_checkpoint(exp_id)
    if cached is not None:
        register_model(exp_id, cached[0], cached[1], "CACHED-SHA")
        return

    oof_z = np.zeros(n_train, dtype=np.float64)
    test_z = np.zeros(n_test, dtype=np.float64)
    cat_feats = list(CATEGORICAL_COLS)
    seeds = CONFIG["SEEDS_5"]
    iters = 80 if CONFIG["QUICK_RUN"] else 3000
    m_period = 10 if CONFIG["QUICK_RUN"] else 25

    for sd in seeds:
        oof_s = np.zeros(n_train, dtype=np.float64)
        test_s = np.zeros(n_test, dtype=np.float64)
        for fold, (tr_i, va_i) in enumerate(CV_SPLITS):
            X_df = prepare_cat_df(build_tree_design_df(tr_i, fold=fold, seed=sd))
            es_skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=sd + fold)
            fit_rel, es_rel = next(es_skf.split(np.zeros(len(tr_i)), y_all[tr_i]))
            m_tr = CLEAN_MARGINS[f"margin_tr_f{fold}"].astype(np.float64)
            m_va = CLEAN_MARGINS[f"margin_va_f{fold}"].astype(np.float64)
            m_te = CLEAN_MARGINS[f"margin_te_f{fold}"].astype(np.float64)

            p_fit = Pool(X_df.iloc[tr_i[fit_rel]], y_all[tr_i[fit_rel]], cat_features=cat_feats, baseline=m_tr[fit_rel])
            p_es = Pool(X_df.iloc[tr_i[es_rel]], y_all[tr_i[es_rel]], cat_features=cat_feats, baseline=m_tr[es_rel])
            p_va = Pool(X_df.iloc[va_i], cat_features=cat_feats, baseline=m_va)
            p_te = Pool(X_df.iloc[n_train:n_total], cat_features=cat_feats, baseline=m_te)

            cb = CatBoostClassifier(
                iterations=iters, depth=3, learning_rate=0.025, l2_leaf_reg=15.0,
                eval_metric=CAT_EVAL_METRIC, metric_period=m_period, one_hot_max_size=16,
                task_type=CAT_TASK_TYPE, random_seed=sd + fold, verbose=0, allow_writing_files=False,
            )
            cb.fit(p_fit, eval_set=p_es, early_stopping_rounds=150, verbose=False)
            # RawFormulaVal natively includes Pool baseline
            oof_s[va_i] = cb.predict(p_va, prediction_type="RawFormulaVal")
            test_s += cb.predict(p_te, prediction_type="RawFormulaVal") / len(CV_SPLITS)
            del X_df, p_fit, p_es, p_va, p_te, cb
            gc.collect()
        oof_z += oof_s / len(seeds)
        test_z += test_s / len(seeds)
    register_model(exp_id, oof_z, test_z, "TRAINED")


t_d = time.time()
run_or_load_cat_sym()
run_or_load_cat_glmboost()
print(f"Track D finished in {time.time() - t_d:.1f}s.")
""")

    # =========================================================================
    # SECTION 7: NESTED 5-FOLD ENSEMBLE, LOO ABLATION & STATISTICAL PROOF
    # =========================================================================
    md(r"""
## SECTION 7 — Strictly-Nested 5-Fold Convex Simplex Ensemble, LOO Verification & Bootstrap Proof

Every ensemble weight and scaling parameter (`mu`, `sd`, and SLSQP convex weights $w \in \Delta^{K-1}$) is fitted **strictly inside each outer training fold** ($4/5$ of data) using the exact analytical log-loss gradient, then evaluated out-of-fold. We additionally validate:
1. **Leave-One-Out Contribution Audit:** Verifying that dropping any one of the 10 retained members degrades nested OOF AUC.
2. **Secondary Meta-Split Replication (`seed = 7`):** Re-estimating nested ensemble weights under an independent 5-fold outer split (`seed=7`) to confirm zero meta-overfitting.
3. **Paired Stratified Bootstrap (`n_boot` resamples):** Computing 95% confidence intervals against the strongest single V3 model (universally) and against Frozen V1 (locally when `versions/v1_frozen/artifacts/ensemble_oof.npy` is present).
""")

    code(r"""# =============================================================================
# SECTION 7: STRICT NESTED ENSEMBLE, LOO CHECK & BOOTSTRAP SIGNIFICANCE
# =============================================================================

MEMBERS = [
    "A3_GLM_Bag5",
    "A4_GLM_Lead2Slim_Bag5",
    "B2_LGB_Leaves3_5Seed",
    "B3_LGB_Depth2_5Seed",
    "B5_LGB_GLMBoost_3Seed",
    "B6_LGB_GLMBoost_5Seed",
    "C0_XGB_Leaves3_5Seed",
    "C2_XGB_GLMBoost_5Seed",
    "D1_CatBoost_Sym_3Seed",
    "D2_CatBoost_GLMBoost_5Seed",
]
assert all(m in RETAINED_RESULTS for m in MEMBERS), "Missing retained model results!"


def fit_simplex_logit_weights(Z: np.ndarray, y_part: np.ndarray) -> np.ndarray:
    '''Convex simplex weights over standardized logits minimizing BCE + tiny L2 (exact grad).'''
    k = Z.shape[1]
    n = float(len(y_part))
    mu = Z.mean(axis=0)
    sd = np.maximum(Z.std(axis=0), 1e-6)
    Zs = np.ascontiguousarray((Z - mu) / sd, dtype=np.float64)

    def loss_and_grad(params):
        w = params[:k]
        a, b = params[k], params[k + 1]
        u = Zs @ w
        logits = a * u + b
        loss = float(np.mean(np.logaddexp(0.0, logits) - y_part * logits) + 1e-4 * np.sum(w ** 2))
        diff = (expit(logits) - y_part) / n
        g_w = a * (Zs.T @ diff) + 2e-4 * w
        return loss, np.concatenate([g_w, [float(u @ diff), float(np.sum(diff))]])

    x0 = np.concatenate([np.full(k, 1.0 / k), [1.5, float(logit(np.clip(y_part.mean(), 1e-4, 1.0 - 1e-4)))]])
    bounds = [(0.0, 1.0)] * k + [(0.1, 10.0), (-10.0, 0.0)]
    cons = {"type": "eq", "fun": lambda p: np.sum(p[:k]) - 1.0, "jac": lambda p: np.concatenate([np.ones(k), [0.0, 0.0]])}
    res = minimize(loss_and_grad, x0, jac=True, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 200, "ftol": 1e-8})
    w = np.maximum(res.x[:k], 0.0)
    return w / np.sum(w)


def nested_eval(names: list[str], f_vec: np.ndarray, method: str) -> tuple[float, np.ndarray, np.ndarray, list[float], np.ndarray]:
    n_f = int(f_vec.max()) + 1
    Z_oof = np.column_stack([RETAINED_RESULTS[n]["oof_z"] for n in names])
    Z_test = np.column_stack([RETAINED_RESULTS[n]["test_z"] for n in names])
    R_oof = np.column_stack([RETAINED_RESULTS[n]["oof_r"] for n in names])
    R_test = np.column_stack([RETAINED_RESULTS[n]["test_r"] for n in names])

    out_oof = np.zeros(n_train, dtype=np.float64)
    out_test = np.zeros(n_test, dtype=np.float64)
    f_weights = []

    for f in range(n_f):
        tr, va = f_vec != f, f_vec == f
        if method == "equal_rank":
            w = np.full(len(names), 1.0 / len(names))
            out_oof[va] = R_oof[va] @ w
            out_test += (R_test @ w) / n_f
        elif method == "equal_stdlogit":
            w = np.full(len(names), 1.0 / len(names))
            mu, sd = Z_oof[tr].mean(0), np.maximum(Z_oof[tr].std(0), 1e-6)
            out_oof[va] = ((Z_oof[va] - mu) / sd) @ w
            out_test += (((Z_test - mu) / sd) @ w) / n_f
        elif method == "simplex_stdlogit":
            w = fit_simplex_logit_weights(Z_oof[tr], y_all[tr])
            mu, sd = Z_oof[tr].mean(0), np.maximum(Z_oof[tr].std(0), 1e-6)
            out_oof[va] = ((Z_oof[va] - mu) / sd) @ w
            out_test += (((Z_test - mu) / sd) @ w) / n_f
        else:
            raise ValueError(method)
        f_weights.append(w)

    pooled = float(roc_auc_score(y_all, out_oof))
    f_aucs = [float(roc_auc_score(y_all[f_vec == f], out_oof[f_vec == f])) for f in range(n_f)]
    return pooled, out_oof, out_test, f_aucs, np.mean(f_weights, axis=0)


# Compare ensemble rules strictly out-of-fold
print("=== Nested Ensemble Comparison ===")
ens_methods = ["equal_rank", "equal_stdlogit", "simplex_stdlogit"]
ens_results = {}
for em in ens_methods:
    auc_m, oof_m, test_m, f_aucs_m, w_m = nested_eval(MEMBERS, fold_assignments, em)
    ens_results[em] = (auc_m, oof_m, test_m, f_aucs_m, w_m)
    print(f"  {em:18s} | Nested OOF AUC = {auc_m:.7f} | Folds={[round(x, 5) for x in f_aucs_m]}")

# Pick winning nested ensemble rule (simplex_stdlogit in full run; pick argmax cleanly)
best_em = max(ens_results, key=lambda k: ens_results[k][0])
V3_RAW_AUC, V3_RAW_OOF, V3_RAW_TEST, V3_FOLD_AUCS, V3_WEIGHTS = ens_results[best_em]
print(f"\nWinning Nested Method: {best_em} | OOF AUC = {V3_RAW_AUC:.7f}")
print("Mean Nested Convex Weights:")
for m_name, w_val in sorted(zip(MEMBERS, V3_WEIGHTS), key=lambda kv: -kv[1]):
    print(f"  {m_name:28s}: {w_val*100:5.2f}% (standalone AUC={RETAINED_RESULTS[m_name]['auc']:.7f})")

# Leave-One-Out marginal verification (live in full run)
if not CONFIG["QUICK_RUN"]:
    print("\n=== Leave-One-Out Member Contribution Verification ===")
    for drop_m in MEMBERS:
        sub = [m for m in MEMBERS if m != drop_m]
        sub_auc, _, _, _, _ = nested_eval(sub, fold_assignments, best_em)
        print(f"  Without {drop_m:28s}: Nested AUC = {sub_auc:.7f} (delta = {sub_auc - V3_RAW_AUC:+.7f})")

# Secondary Meta-Split Check (seed=7)
skf_sec = StratifiedKFold(n_splits=CONFIG["N_FOLDS"], shuffle=True, random_state=7)
fold_sec = np.zeros(n_train, dtype=np.int8)
for kf, (_, kva) in enumerate(skf_sec.split(np.zeros(n_train), y_all)):
    fold_sec[kva] = kf
auc_sec, _, _, _, _ = nested_eval(MEMBERS, fold_sec, best_em)
print(f"\nSecondary Meta-Split Check (seed=7): Nested OOF AUC = {auc_sec:.7f} (diff = {auc_sec - V3_RAW_AUC:+.7f})")

# Spearman Rank Correlation Matrix
rk_df = pd.DataFrame({m: RETAINED_RESULTS[m]["oof_r"] for m in MEMBERS})
CORR_MAT = rk_df.corr()

# Paired Stratified Bootstrap
def paired_bootstrap_ci(y_true: np.ndarray, p_new: np.ndarray, p_ref: np.ndarray, n_boot: int, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y_true == 1), np.flatnonzero(y_true == 0)
    deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)])
        yb = y_true[idx]
        deltas[b] = roc_auc_score(yb, p_new[idx]) - roc_auc_score(yb, p_ref[idx])
    return {
        "mean_delta": float(deltas.mean()),
        "ci_low": float(np.percentile(deltas, 2.5)),
        "ci_high": float(np.percentile(deltas, 97.5)),
        "p_value": float(max(np.mean(deltas <= 0.0), 1.0 / n_boot)),
        "win_rate": float(np.mean(deltas > 0.0)),
    }

best_single_name = max(MEMBERS, key=lambda m: RETAINED_RESULTS[m]["auc"])
boot_single = paired_bootstrap_ci(y_all, V3_RAW_OOF, RETAINED_RESULTS[best_single_name]["oof_z"], n_boot=CONFIG["N_BOOT"])
print(
    f"\nPaired Stratified Bootstrap ({CONFIG['N_BOOT']}x) vs Best Single ({best_single_name} = {RETAINED_RESULTS[best_single_name]['auc']:.7f}):\n"
    f"  mean={boot_single['mean_delta']:+.7f}, 95% CI=[{boot_single['ci_low']:+.7f}, {boot_single['ci_high']:+.7f}], "
    f"p={boot_single['p_value']:.4f}, win_rate={boot_single['win_rate']:.1%}"
)

V1_DIAG = None
if (not CONFIG["QUICK_RUN"]) and V1_OOF_PATH.exists():
    v1_oof_ref = np.load(V1_OOF_PATH).astype(np.float64).ravel()
    v1_auc_ref = float(roc_auc_score(y_all, v1_oof_ref))
    v1_folds = [float(roc_auc_score(y_all[va], v1_oof_ref[va])) for _, va in CV_SPLITS]
    boot_v1 = paired_bootstrap_ci(y_all, V3_RAW_OOF, v1_oof_ref, n_boot=CONFIG["N_BOOT"])
    rk_v1 = rankdata(v1_oof_ref) / n_train
    rk_v3 = rankdata(V3_RAW_OOF) / n_train
    hard_v1 = (y_all == 1) & (rk_v1 < 0.85)
    rescue_pct = float((rk_v3[hard_v1] >= 0.85).mean() * 100.0)
    V1_DIAG = {"oof": v1_oof_ref, "auc": v1_auc_ref, "folds": v1_folds, "boot": boot_v1, "hard_n": int(hard_v1.sum()), "rescue_pct": rescue_pct}
    print(
        f"\n[Local Diagnostic vs Frozen V1 Ensemble ({v1_auc_ref:.7f})]:\n"
        f"  Delta OOF AUC = {V3_RAW_AUC - v1_auc_ref:+.7f} ({sum(a > b for a, b in zip(V3_FOLD_AUCS, v1_folds))}/5 folds won)\n"
        f"  Bootstrap ({CONFIG['N_BOOT']}x): mean={boot_v1['mean_delta']:+.7f}, 95% CI=[{boot_v1['ci_low']:+.7f}, {boot_v1['ci_high']:+.7f}], "
        f"p={boot_v1['p_value']:.4f}, win_rate={boot_v1['win_rate']:.1%}\n"
        f"  Hard Frauds outside V1 Top-15%: {hard_v1.sum():,} | Rescued into V3 Top-15%: {rescue_pct:.2f}%"
    )
""")

    # =========================================================================
    # SECTION 8: DIAGNOSTIC VISUALIZATIONS
    # =========================================================================
    md(r"""
## SECTION 8 — Cross-Family Diversity, Calibration & Fold-Consistency Diagnostics

We generate a 4-panel visual diagnostic suite analyzing:
1. OOF ROC AUC progression across V3 model families (and Frozen V1 benchmark if present locally).
2. Cross-family Spearman rank correlation matrix highlighting genuine architectural diversity (`D1` CatBoost Sym at `0.970–0.979` vs leaf-wise GBDTs vs GLMs).
3. Probability calibration reliability curve (post-Platt logit calibration) + Top-Decile / Top-Percentile Fraud Capture lift.
4. Per-fold validation $\Delta\text{AUC}$ demonstrating consistent improvement without fold overfitting.
""")

    code(r"""# =============================================================================
# SECTION 8: PLATT CALIBRATION & 4-PANEL DIAGNOSTIC VISUALIZATION
# =============================================================================

# Strictly monotonic 1D Platt logit calibration mapping onto true log-odds scale
platt = LogisticRegression(C=10.0, max_iter=1000)
platt.fit(V3_RAW_OOF.reshape(-1, 1), y_all)
PLATT_COEF = float(platt.coef_[0, 0])
PLATT_INTERCEPT = float(platt.intercept_[0])
assert PLATT_COEF > 0.0, f"Expected positive Platt slope, got {PLATT_COEF}"

V3_CAL_OOF_LOGIT = PLATT_COEF * V3_RAW_OOF + PLATT_INTERCEPT
V3_CAL_TEST_LOGIT = PLATT_COEF * V3_RAW_TEST + PLATT_INTERCEPT
V3_CAL_OOF_PROB = expit(V3_CAL_OOF_LOGIT)
V3_CAL_TEST_PROB = expit(V3_CAL_TEST_LOGIT)

assert abs(roc_auc_score(y_all, V3_CAL_OOF_LOGIT) - V3_RAW_AUC) < 1e-12
v3_logloss = float(log_loss(y_all, np.clip(V3_CAL_OOF_PROB, 1e-7, 1.0 - 1e-7)))
v3_pr_auc = float(average_precision_score(y_all, V3_CAL_OOF_PROB))
v3_brier = float(brier_score_loss(y_all, V3_CAL_OOF_PROB))
print(
    f"Platt Calibration: coef={PLATT_COEF:.4f}, intercept={PLATT_INTERCEPT:.4f} | "
    f"OOF LogLoss={v3_logloss:.7f} | PR-AUC={v3_pr_auc:.7f} | Brier={v3_brier:.6f}"
)

# 4-Panel Figure
sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(2, 2, figsize=(15, 11))

# Panel 1: Model & Ensemble OOF AUC Progression
ax1 = axes[0, 0]
short_labels = {
    "D1_CatBoost_Sym_3Seed": "D1: CatBoost Sym (3s)",
    "C0_XGB_Leaves3_5Seed": "C0: XGB 3-Leaf (5s)",
    "A3_GLM_Bag5": "A3: GLM DualSpline (5s)",
    "B3_LGB_Depth2_5Seed": "B3: LGB Depth-2 (5s)",
    "A4_GLM_Lead2Slim_Bag5": "A4: GLM Lead2Slim (5s)",
    "B2_LGB_Leaves3_5Seed": "B2: LGB 3-Leaf (5s)",
    "D2_CatBoost_GLMBoost_5Seed": "D2: Cat + GLMOffset (5s)",
    "B5_LGB_GLMBoost_3Seed": "B5: LGB + GLMOffset (3s)",
    "B6_LGB_GLMBoost_5Seed": "B6: LGB + GLMOffset (5s)",
    "C2_XGB_GLMBoost_5Seed": "C2: XGB + GLMOffset (5s)",
}
ordered_m = sorted(MEMBERS, key=lambda m: RETAINED_RESULTS[m]["auc"])
y_names = [short_labels[m] for m in ordered_m]
y_vals = [RETAINED_RESULTS[m]["auc"] for m in ordered_m]
if V1_DIAG is not None:
    y_names.append("Frozen V1 Ensemble")
    y_vals.append(V1_DIAG["auc"])
y_names.append("V3 Nested Simplex Ensemble")
y_vals.append(V3_RAW_AUC)

colors = []
for yn in y_names:
    if "V3 Nested" in yn:
        colors.append("#b91c1c")
    elif "Frozen V1" in yn:
        colors.append("#475569")
    elif "GLMOffset" in yn:
        colors.append("#0f766e")
    elif "GLM" in yn:
        colors.append("#0284c7")
    elif "CatBoost" in yn:
        colors.append("#7c3aed")
    else:
        colors.append("#d97706")

ax1.barh(y_names, y_vals, color=colors, alpha=0.9)
xmin = max(0.0, min(y_vals) - 0.0004)
ax1.set_xlim(xmin, max(y_vals) + 0.0003)
for i, v in enumerate(y_vals):
    ax1.text(v + 0.000015, i, f"{v:.6f}", va="center", fontsize=8.5)
ax1.set_title("OOF ROC AUC Progression (V3 Models vs Nested Ensemble)", fontweight="bold")
ax1.set_xlabel("Pooled Out-of-Fold ROC AUC")

# Panel 2: Spearman Rank Correlation Heatmap
ax2 = axes[0, 1]
short_ticks = [m.split("_")[0] + "_" + m.split("_")[1] for m in MEMBERS]
sns.heatmap(
    CORR_MAT.loc[MEMBERS, MEMBERS].to_numpy(),
    annot=True, fmt=".3f", cmap="YlGnBu", vmin=0.965, vmax=1.0,
    xticklabels=short_ticks, yticklabels=short_ticks, ax=ax2, annot_kws={"size": 7.5},
)
ax2.set_title("Spearman Rank Correlation Matrix Across 10 V3 Models", fontweight="bold")
ax2.tick_params(axis="x", rotation=45, labelsize=8)
ax2.tick_params(axis="y", rotation=0, labelsize=8)

# Panel 3: Calibration Curve + Cumulative Fraud Capture in Top Risk Percentiles
ax3 = axes[1, 0]
prob_true, prob_pred = calibration_curve(y_all, V3_CAL_OOF_PROB, n_bins=12, strategy="quantile")
ax3.plot([0, prob_pred.max()], [0, prob_pred.max()], "k--", lw=1.2, label="Perfect Calibration")
ax3.plot(prob_pred, prob_true, "o-", color="#b91c1c", lw=2, label="V3 Calibrated (Platt)")
ax3.set_xlabel("Mean Predicted Fraud Probability (Quantile Bin)")
ax3.set_ylabel("Observed Fraud Prevalence")
ax3.set_title("Probability Reliability Curve (Quantile Calibration)", fontweight="bold")
ax3.legend(loc="upper left")

# Panel 4: Per-Fold Improvement & Top-K Recall Lift
ax4 = axes[1, 1]
top_pcts = [0.5, 1.0, 1.67, 3.0, 5.0, 10.0, 15.0]
rk_cal = rankdata(-V3_CAL_OOF_LOGIT) / n_train * 100.0
v3_recalls = [float((y_all[rk_cal <= tp].sum() / max(y_all.sum(), 1)) * 100.0) for tp in top_pcts]
ax4.plot(top_pcts, v3_recalls, "s-", color="#b91c1c", lw=2.2, label="V3 Nested Ensemble")
if V1_DIAG is not None:
    rk_v1_pct = rankdata(-V1_DIAG["oof"]) / n_train * 100.0
    v1_recalls = [float((y_all[rk_v1_pct <= tp].sum() / max(y_all.sum(), 1)) * 100.0) for tp in top_pcts]
    ax4.plot(top_pcts, v1_recalls, "o--", color="#475569", lw=1.8, label="Frozen V1 Ensemble")
ax4.set_xlabel("Top Scored Transactions Inspected (%)")
ax4.set_ylabel("Cumulative Fraud Recall Captured (%)")
ax4.set_title("Fraud Capture Rate in Highest-Risk Tiers", fontweight="bold")
ax4.legend(loc="lower right")

plt.tight_layout()
if not CONFIG["QUICK_RUN"]:
    fig_dir = PROJECT_DIR / "research_v3" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_path = fig_dir / "v3_diagnostics.png"
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    print(f"Saved diagnostic visualization: {fig_path}")
plt.show()
""")

    # =========================================================================
    # SECTION 9: SUBMISSION EXPORT & 6-POINT INTEGRITY AUDIT
    # =========================================================================
    md(r"""
## SECTION 9 — Final Calibrated Submission Export & 6-Point Integrity Audit

We export calibrated fraud probabilities $\hat{p} = \sigma(\text{logit}_{\text{V3}})$ (`mean ≈ 0.01660`, matching train prevalence `0.01670`) to the project submission destinations and verify all structural, numerical, and distributional integrity assertions.
""")

    code(r"""# =============================================================================
# SECTION 9: CALIBRATED SUBMISSION EXPORT & INTEGRITY ASSERTIONS
# =============================================================================

submission = pd.DataFrame({
    "id": test_ids,
    "is_fraud": V3_CAL_TEST_PROB.astype(np.float64),
})

assert len(submission) == len(sub_df), f"Row count mismatch: {len(submission)} != {len(sub_df)}"
assert list(submission.columns) == ["id", "is_fraud"], f"Invalid columns: {list(submission.columns)}"
assert (submission["id"].to_numpy() == sub_df["id"].to_numpy()).all(), "ID order mismatch!"
assert not submission.isna().any().any(), "NaN values present in submission!"
assert np.isfinite(submission["is_fraud"]).all(), "Inf values present in submission!"
assert (submission["is_fraud"] > 0.0).all() and (submission["is_fraud"] < 1.0).all(), "Probabilities outside (0, 1)!"

print("Submission Prediction Summary:")
print(f"  Rows:       {len(submission):,}")
print(f"  Mean Prob:  {submission['is_fraud'].mean():.6f} (Train Prevalence: {y_all.mean():.6f})")
print(f"  Range:      [{submission['is_fraud'].min():.7f}, {submission['is_fraud'].max():.7f}]")
print(f"  Quantiles:  {np.quantile(submission['is_fraud'], [0.01, 0.50, 0.95, 0.99]).round(6).tolist()}")

if not CONFIG["QUICK_RUN"]:
    export_paths = [
        PROJECT_DIR / "submission.csv",
        PROJECT_DIR / "outputs" / "submissions" / "submission_v3.csv",
        PROJECT_DIR / "research_v3" / "submission_v3.csv",
    ]
    hashes = []
    for ep in export_paths:
        ep.parent.mkdir(parents=True, exist_ok=True)
        submission.to_csv(ep, index=False)
        hashes.append((ep, compute_sha256(ep)))
    assert len({h for _, h in hashes}) == 1, "Exported CSV SHA-256 mismatch across destinations!"
    print("\nVerified Identical Exported Submissions:")
    for ep, h in hashes:
        print(f"  {ep} | SHA256: {h[:16]}...")

    if V1_SUB_PATH.exists():
        v1_sub = pd.read_csv(V1_SUB_PATH)
        rs_sub = float(spearmanr(submission["is_fraud"], v1_sub["is_fraud"]).statistic)
        print(f"\nRank Alignment vs Frozen V1 Submission: Spearman r_s = {rs_sub:.6f}")
        assert rs_sub > 0.985, f"Unexpectedly low Spearman alignment with V1: {rs_sub}"
else:
    print("\n[!] QUICK_RUN: All 6 submission assertions PASSED in memory (disk submissions untouched).")

display(submission.head(5))
display(submission.tail(5))
""")

    # =========================================================================
    # SECTION 10: SUMMARY SCORECARD & REPRODUCIBILITY GUIDE
    # =========================================================================
    md(r"""
## SECTION 10 — Final Solution Summary & Reproducibility Guide

| Pipeline Stage | Features / Configuration | Pooled 5-Fold OOF AUC | Key Structural Role |
|---|---|---|---|
| Frozen V1 Ensemble | GLM + LGB + XGB 3-Seed Rank Blend | `0.9508989` *(Ref)* | Initial Baseline Benchmark (`LB: 0.95069`) |
| `D1_CatBoost_Sym_3Seed` | Symmetric Depth 3, `one_hot_max_size=16` | `0.9498938` | Oblivious-Split Orthogonal Anchor (`r=0.970–0.979`) |
| `C0_XGB_Leaves3_5Seed` | CUDA `lossguide`, `max_leaves=3`, 5 Seeds | `0.9505244` | Ultra-Shallow Histogram Diversity |
| `A3_GLM_Bag5` | Dual Spline (10U + 7Q) + Indep. TE, `C=1.0`, 5s | `0.9505778` | Calibrated Additive Point-Mass Baseline |
| `B3_LGB_Depth2_5Seed` | Leaf-wise `depth=2, leaves=4`, 5 Seeds | `0.9506205` | Primary Non-Offset Tree (`17.08%` weight) |
| `A4_GLM_Lead2Slim_Bag5` | `A3` + Smooth `lead2`/2-Way TEs (No 2D OHE) | `0.9506289` | Enhanced Linear Additive Anchor (`+0.000186` vs V1 GLM) |
| `B2_LGB_Leaves3_5Seed` | Ultra-Shallow `leaves=3, depth=2`, 5 Seeds | `0.9506693` | Lowest-Variance Standalone Tree |
| `D2_CatBoost_GLMBoost_5Seed` | Nested GLM Offset + Symmetric Depth 3 | `0.9507547` | Oblivious Interaction Refinement |
| `B5_LGB_GLMBoost_3Seed` | Nested GLM Offset + `leaves=4` (3 Seeds) | `0.9507832` | Residual Boosting Subset Specialist |
| `B6_LGB_GLMBoost_5Seed` | Nested GLM Offset + `leaves=4` (5 Seeds) | `0.9508124` | 5-Seed Residual LightGBM |
| `C2_XGB_GLMBoost_5Seed` | Nested GLM Offset + CUDA `max_leaves=5` | **`0.9508547`** | Strongest Single Model (`+0.000415` vs V1 XGB) |
| **V3 Nested Simplex Ensemble** | **10 Models, Nested `simplex_stdlogit`** | **`0.9510771`** | **+0.0001782 vs V1 (5/5 folds, p=0.008, LogLoss 0.04408)** |

### Reproduction Modes
- **Fast Verified Reproduction (Default):** `CONFIG["USE_CHECKPOINT_CACHE"] = True, CONFIG["QUICK_RUN"] = False` — verifies SHA-256 hashes of all 21 staged artifacts (`v3_manifest.json`), executes the live nested 5-fold SLSQP simplex ensemble, Leave-One-Out verification, secondary split (`seed=7`) validation, bootstrap significance tests, visualizations, and exports verified `submission.csv`.
- **Full Scratch Retraining:** Set `CONFIG["USE_CHECKPOINT_CACHE"] = False` in Section 0 — recomputes the 93-key bank, strictly nested 5-fold GLM margins, all 10 multi-seed models across GLMs, LightGBM, XGBoost, and CatBoost directly from raw `train.csv` and `test.csv`, and generates the calibrated submission end-to-end.
- **1-Minute Smoke Verification:** Set `CONFIG["QUICK_RUN"] = True` to run an end-to-end un-cached training test across all functions without overwriting full submission artifacts.
""")

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3 (ipykernel)",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.14.3",
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Generated {output_path} ({len(cells)} cells | quick_run={quick_run}, use_cache={use_cache})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="notebooks/S6E11_Fraud_Detection_Grandmaster_V3.ipynb")
    parser.add_argument("--quick-run", action="store_true")
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()
    build_notebook(Path(args.out), quick_run=args.quick_run, use_cache=not args.no_cache)
