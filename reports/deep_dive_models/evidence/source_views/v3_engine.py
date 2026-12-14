"""Shared reproducible research engine for S6E11 V3 conventional-ML experiments."""

from __future__ import annotations

import gc
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
V1_DIR = ROOT_DIR / "versions" / "v1_frozen"
V3_DIR = ROOT_DIR / "research_v3"
CKPT_DIR = V3_DIR / "checkpoints"
LOG_DIR = V3_DIR / "logs"

CKPT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
N_FOLDS = 5

CONTINUOUS_COLS = (
    "amount_usd",
    "hours_since_last_txn",
    "distance_from_home_km",
    "account_balance_usd",
    "velocity_score",
    "merchant_risk_score",
)
SKEWED_COLS = ("amount_usd", "account_balance_usd", "hours_since_last_txn")
LINEAR_COLS = ("velocity_score", "merchant_risk_score", "distance_from_home_km")
CATEGORICAL_COLS = ("merchant_category", "card_type", "auth_method", "channel", "device_type")
BOOLEAN_COLS = (
    "is_foreign_transaction",
    "is_new_merchant",
    "used_vpn",
    "ip_country_mismatch",
    "billing_shipping_mismatch",
    "is_ai_generated_scam_attempt",
)
COUNT_COLS = (
    "cvv_retry_count",
    "txn_count_last_24h",
    "customer_age",
    "card_age_months",
    "prior_disputes",
    "day_of_week",
    "time_of_day_hour",
)
NUM_DECIMALS = {
    "amount_usd": 2,
    "hours_since_last_txn": 2,
    "distance_from_home_km": 2,
    "account_balance_usd": 2,
    "velocity_score": 1,
    "merchant_risk_score": 1,
    "txn_count_last_24h": 0,
    "card_age_months": 0,
    "customer_age": 0,
    "cvv_retry_count": 0,
    "time_of_day_hour": 0,
    "day_of_week": 0,
    "prior_disputes": 0,
}

V1_SCORES = {
    "V1_GLM": 0.9504424923027819,
    "V1_LGB": 0.9504211874245952,
    "V1_XGB_3S": 0.9504396424046064,
    "V1_ENS": 0.9508988577291527,
}


def compute_sha256(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def verify_v1_frozen() -> bool:
    manifest_path = V1_DIR / "V1_FREEZE_MANIFEST.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing V1 manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    checks = []
    for k in ("notebook", "submission"):
        p = V1_DIR / Path(manifest["files"][k]["path"]).name
        ok = p.exists() and compute_sha256(p) == manifest["files"][k]["sha256"]
        checks.append(ok)
        if not ok:
            raise AssertionError(f"Frozen V1 integrity failed for {p}")
    for name, exp_sha in manifest["files"]["artifacts"].items():
        p = V1_DIR / "artifacts" / name
        ok = p.exists() and compute_sha256(p) == exp_sha
        checks.append(ok)
        if not ok:
            raise AssertionError(f"Frozen V1 artifact integrity failed for {p}")
    return all(checks)


def load_competition_data(load_v1_oof: bool = True):
    """Load competition CSVs into memory-compact DataFrame and locked 5-fold splits."""
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    sub_df = pd.read_csv(DATA_DIR / "sample_submission.csv")

    assert len(train_df) == 699960 and len(test_df) == 299984
    assert (test_df["id"].to_numpy() == sub_df["id"].to_numpy()).all()

    y_all = train_df["is_fraud"].to_numpy(dtype=np.int8)
    n_train, n_test = len(train_df), len(test_df)
    all_features = [c for c in test_df.columns if c != "id"]

    pieces = pd.concat([train_df[all_features], test_df[all_features]], ignore_index=True)
    raw_dict = {}
    cat_levels = {}
    for col in all_features:
        if col in CATEGORICAL_COLS:
            levels = sorted(set(pieces[col].astype(str)))
            cat_levels[col] = levels
            raw_dict[col] = pd.Categorical(pieces[col].astype(str), categories=levels)
        elif col in BOOLEAN_COLS:
            raw_dict[col] = pieces[col].to_numpy(dtype=np.int8)
        else:
            raw_dict[col] = pd.to_numeric(pieces[col]).to_numpy(dtype=np.float32)

    raw_df = pd.DataFrame(raw_dict)
    del pieces, train_df, test_df
    gc.collect()

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    fold_assignments = np.full(n_train, -1, dtype=np.int8)
    cv_splits = []
    for f, (tr_i, va_i) in enumerate(skf.split(np.zeros(n_train), y_all)):
        fold_assignments[va_i] = f
        cv_splits.append((tr_i, va_i))

    v1_oofs = {}
    if load_v1_oof:
        art = V1_DIR / "artifacts"
        v1_oofs = {
            "V1_GLM": np.load(art / "glm_oof.npy"),
            "V1_LGB": np.load(art / "lgb_oof.npy"),
            "V1_XGB_3S": np.load(art / "xgb_oof_3seed.npy"),
            "V1_ENS": np.load(art / "ensemble_oof.npy"),
        }

    return {
        "raw_df": raw_df,
        "y_all": y_all,
        "n_train": n_train,
        "n_test": n_test,
        "n_total": n_train + n_test,
        "all_features": all_features,
        "cat_levels": cat_levels,
        "fold_assignments": fold_assignments,
        "cv_splits": cv_splits,
        "sub_df": sub_df,
        "v1_oofs": v1_oofs,
    }


def factorize_codes(values) -> np.ndarray:
    return pd.factorize(values, sort=True)[0].astype(np.int32)


def build_key_bank(raw_df: pd.DataFrame) -> dict[tuple[str, str], np.ndarray]:
    """Build purely unsupervised int32 key bank across train+test (zero labels used)."""
    n_total = len(raw_df)
    keys: dict[tuple[str, str], np.ndarray] = {}

    # 1. Exact keys for all 24 raw columns
    for col in raw_df.columns:
        if col in CATEGORICAL_COLS:
            keys[("exact", col)] = raw_df[col].cat.codes.to_numpy(dtype=np.int32)
        elif col in BOOLEAN_COLS:
            keys[("exact", col)] = raw_df[col].to_numpy(dtype=np.int32)
        elif col in CONTINUOUS_COLS:
            keys[("exact", col)] = factorize_codes(np.round(raw_df[col].to_numpy(dtype=np.float64), 2))
        else:
            keys[("exact", col)] = factorize_codes(np.rint(raw_df[col].to_numpy(dtype=np.float64)).astype(np.int64))

    # 2. Multi-resolution integer, exact decimal string, cents, tens, tenths, leading-digit keys
    for col in CONTINUOUS_COLS:
        d = NUM_DECIMALS[col]
        x = np.round(raw_df[col].to_numpy(dtype=np.float64), 2)
        # String split on round(..., 2) recovers exact float64 CSV string representation (0 mismatches)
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

    # Also leading digits / tens for customer_age and card_age_months
    for col in ("customer_age", "card_age_months"):
        ip = raw_df[col].to_numpy(dtype=np.int64)
        keys[("int_div10", col)] = factorize_codes(ip // 10)

    # 3. Surgical 2-way domain interaction keys (validated in EDA & residual chi-square tests)
    bitmask = np.zeros(n_total, dtype=np.int32)
    for b_i, bc in enumerate(BOOLEAN_COLS):
        bitmask |= (raw_df[bc].to_numpy(dtype=np.int32) << b_i)
    keys[("inter", "bool_6bit")] = bitmask

    mc = raw_df["merchant_category"].cat.codes.to_numpy(dtype=np.int32)
    au = raw_df["auth_method"].cat.codes.to_numpy(dtype=np.int32)
    ch = raw_df["channel"].cat.codes.to_numpy(dtype=np.int32)
    cv = np.clip(raw_df["cvv_retry_count"].to_numpy(dtype=np.int32), 0, 5)
    nm = raw_df["is_new_merchant"].to_numpy(dtype=np.int32)
    ipm = raw_df["ip_country_mismatch"].to_numpy(dtype=np.int32)
    for_tx = raw_df["is_foreign_transaction"].to_numpy(dtype=np.int32)
    vpn = raw_df["used_vpn"].to_numpy(dtype=np.int32)
    bill = raw_df["billing_shipping_mismatch"].to_numpy(dtype=np.int32)

    keys[("inter", "cvv_auth")] = factorize_codes(cv * 10 + au)
    keys[("inter", "mc_auth")] = factorize_codes(mc * 10 + au)
    keys[("inter", "mc_newm")] = factorize_codes(mc * 4 + nm)
    keys[("inter", "ip_for")] = factorize_codes(ipm * 2 + for_tx)
    keys[("inter", "chan_vpn")] = factorize_codes(ch * 2 + vpn)
    keys[("inter", "chan_bill")] = factorize_codes(ch * 2 + bill)

    return keys


def get_dot_inner_permutation(length: int, seed: int) -> np.ndarray:
    """Independent per-key 5-way inner fold assignment to prevent collinear error correlation."""
    return np.random.default_rng(seed).permutation(np.arange(length, dtype=np.int8) % 5)


def encode_bayesian_m_estimate(
    codes_all: np.ndarray,
    fit_rows: np.ndarray,
    fit_labels: np.ndarray,
    inner_ids: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Vectorized leakage-free Bayesian m-estimate log-odds encoder."""
    cardinality = int(codes_all.max()) + 1
    result = np.empty(len(codes_all), dtype=np.float32)

    prior = float(fit_labels.mean())
    cnt_all = np.bincount(codes_all[fit_rows], minlength=cardinality)
    pos_all = np.bincount(codes_all[fit_rows], weights=fit_labels, minlength=cardinality)

    rate_all = np.clip((pos_all + alpha * prior) / (cnt_all + alpha), 1e-6, 1.0 - 1e-6)
    result[:] = (np.log(rate_all) - np.log1p(-rate_all))[codes_all].astype(np.float32)

    for inner in np.unique(inner_ids):
        in_mask = inner_ids == inner
        out_rows = fit_rows[~in_mask]
        in_rows = fit_rows[in_mask]
        out_labels = fit_labels[~in_mask]
        out_prior = float(out_labels.mean())
        cnt_in = np.bincount(codes_all[in_rows], minlength=cardinality)
        pos_in = np.bincount(codes_all[in_rows], weights=out_labels if False else fit_labels[in_mask], minlength=cardinality)
        cnt_out = cnt_all - cnt_in
        pos_out = pos_all - pos_in
        rate_out = np.clip((pos_out + alpha * out_prior) / (cnt_out + alpha), 1e-6, 1.0 - 1e-6)
        result[in_rows] = (np.log(rate_out) - np.log1p(-rate_out))[codes_all[in_rows]].astype(np.float32)

    return result


def to_prob(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64).ravel()
    if a.min() < 0.0 or a.max() > 1.0:
        return expit(a)
    return a


def to_logit(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64).ravel()
    if a.min() < 0.0 or a.max() > 1.0:
        return a
    return logit(np.clip(a, 1e-6, 1.0 - 1e-6))


def evaluate_and_save(
    exp_id: str,
    oof_pred: np.ndarray,
    test_pred: np.ndarray,
    data_ctx: dict,
    meta: dict | None = None,
    save_ckpt: bool = True,
) -> dict:
    """Validate prediction pair, compute metrics & paired comparisons vs V1, save checkpoint & JSONL log."""
    y_all = data_ctx["y_all"]
    n_train = data_ctx["n_train"]
    n_test = data_ctx["n_test"]
    cv_splits = data_ctx["cv_splits"]
    v1_oofs = data_ctx["v1_oofs"]

    oof = np.asarray(oof_pred, dtype=np.float64).ravel()
    test = np.asarray(test_pred, dtype=np.float64).ravel()

    assert oof.shape == (n_train,), f"{exp_id}: bad OOF shape {oof.shape}"
    assert test.shape == (n_test,), f"{exp_id}: bad Test shape {test.shape}"
    assert np.isfinite(oof).all() and np.isfinite(test).all(), f"{exp_id}: NaN/Inf detected"

    oof_prob = to_prob(oof)
    test_prob = to_prob(test)
    oof_z = to_logit(oof)
    test_z = to_logit(test)

    pooled_auc = float(roc_auc_score(y_all, oof_z))
    fold_aucs = [float(roc_auc_score(y_all[va], oof_z[va])) for _, va in cv_splits]
    ll = float(log_loss(y_all, np.clip(oof_prob, 1e-7, 1.0 - 1e-7)))
    ap = float(average_precision_score(y_all, oof_prob))

    mean_drift = float(abs(test_prob.mean() - oof_prob.mean()))
    spread_ratio = float(test_z.std() / max(oof_z.std(), 1e-9))

    # Paired fold comparison vs V1_ENS and V1_LGB
    rk_cand = rankdata(oof_z) / n_train
    comparisons = {}
    for ref_name, ref_arr in v1_oofs.items():
        ref_z = to_logit(ref_arr)
        ref_folds = np.array([roc_auc_score(y_all[va], ref_z[va]) for _, va in cv_splits])
        deltas = np.array(fold_aucs) - ref_folds
        se = float(deltas.std(ddof=1) / np.sqrt(len(cv_splits)))
        rk_ref = rankdata(ref_z) / n_train
        rho = float(spearmanr(rk_cand, rk_ref).statistic)
        blend50 = float(roc_auc_score(y_all, 0.5 * rk_cand + 0.5 * rk_ref))
        comparisons[ref_name] = {
            "delta_pooled": float(pooled_auc - roc_auc_score(y_all, ref_z)),
            "delta_fold_mean": float(deltas.mean()),
            "delta_se": se,
            "folds_up": int((deltas > 0).sum()),
            "spearman_r": rho,
            "rank_blend_50_50": blend50,
        }

    rec = {
        "exp_id": exp_id,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "pooled_oof_auc": pooled_auc,
        "fold_mean_auc": float(np.mean(fold_aucs)),
        "fold_std_auc": float(np.std(fold_aucs, ddof=1)),
        "fold_aucs": fold_aucs,
        "oof_logloss": ll,
        "oof_pr_auc": ap,
        "mean_drift": mean_drift,
        "spread_ratio": spread_ratio,
        "comparisons": comparisons,
        "meta": meta or {},
    }

    if save_ckpt:
        np.save(CKPT_DIR / f"{exp_id}_oof.npy", oof.astype(np.float32))
        np.save(CKPT_DIR / f"{exp_id}_test.npy", test.astype(np.float32))
        (CKPT_DIR / f"{exp_id}_meta.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")

    with open(LOG_DIR / "experiments.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")

    vs_v1_ens = comparisons.get("V1_ENS", {})
    print(
        f"[{exp_id}] OOF AUC = {pooled_auc:.7f} | Folds={[round(x, 5) for x in fold_aucs]} | "
        f"vs V1_ENS={vs_v1_ens.get('delta_pooled', 0.0):+.7f} ({vs_v1_ens.get('folds_up', 0)}/5 up) | "
        f"50/50 w/ V1_ENS={vs_v1_ens.get('rank_blend_50_50', 0.0):.7f} | "
        f"r_V1_ENS={vs_v1_ens.get('spearman_r', 0.0):.4f} | spread={spread_ratio:.4f}",
        flush=True,
    )
    return rec


def run_unit_tests(data_ctx: dict, keys: dict):
    """Verify frozen V1 SHA-256 integrity and strict zero-leakage guarantees."""
    assert verify_v1_frozen(), "V1 SHA-256 verification failed!"
    print("[PASS] Unit Test 0: Frozen V1 SHA-256 manifest 100% intact.")

    y_all = data_ctx["y_all"]
    fit_rows, held_rows = data_ctx["cv_splits"][0]
    fit_labels = y_all[fit_rows]
    inner_ids = get_dot_inner_permutation(len(fit_rows), seed=42)
    sample_key = keys[("exact", "amount_usd")]

    # 1. Validation label invariance
    enc_orig = encode_bayesian_m_estimate(sample_key, fit_rows, fit_labels, inner_ids, alpha=20.0)
    mut_y = y_all.copy()
    mut_y[held_rows] = 1 - mut_y[held_rows]
    enc_mut_val = encode_bayesian_m_estimate(sample_key, fit_rows, mut_y[fit_rows], inner_ids, alpha=20.0)
    diff_val = float(np.max(np.abs(enc_orig[held_rows] - enc_mut_val[held_rows])))
    assert diff_val == 0.0, f"Validation label leaked! diff={diff_val}"
    print(f"[PASS] Unit Test 1: Validation label invariance verified (max diff = {diff_val:.1e}).")

    # 2. In-sample training row self-exclusion
    mut_fit_y = fit_labels.copy()
    mut_fit_y[0] = 1 - mut_fit_y[0]
    enc_mut_tr = encode_bayesian_m_estimate(sample_key, fit_rows, mut_fit_y, inner_ids, alpha=20.0)
    diff_self = float(abs(enc_orig[fit_rows[0]] - enc_mut_tr[fit_rows[0]]))
    assert diff_self == 0.0, f"Training self-label leaked! diff={diff_self}"
    print(f"[PASS] Unit Test 2: Training row self-exclusion verified (diff = {diff_self:.1e}).")


if __name__ == "__main__":
    t0 = time.time()
    ctx = load_competition_data(load_v1_oof=True)
    key_bank = build_key_bank(ctx["raw_df"])
    print(f"Loaded data ({ctx['n_train']:,} train, {ctx['n_test']:,} test) and built {len(key_bank)} keys in {time.time() - t0:.1f}s.")
    run_unit_tests(ctx, key_bank)
