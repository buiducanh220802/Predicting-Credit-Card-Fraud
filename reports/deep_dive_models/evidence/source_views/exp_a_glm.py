"""Track A: Multi-Resolution Dual-Spline + Leading-Digit + Interaction GLM/GAM Experiments."""

from __future__ import annotations

import gc
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v3_engine as eng


def precompute_glm_static(raw_df: pd.DataFrame) -> dict:
    """Precompute label-free raw/categorical/spline-input arrays to keep fold memory tight."""
    n_total = len(raw_df)

    lin_cols = list(eng.LINEAR_COLS) + list(eng.COUNT_COLS)
    X_lin_raw = np.column_stack([raw_df[c].to_numpy(dtype=np.float32) for c in lin_cols])
    X_log_raw = np.column_stack([np.log1p(np.maximum(raw_df[c].to_numpy(dtype=np.float32), 0.0)) for c in eng.SKEWED_COLS])

    ch = raw_df["channel"].cat.codes.to_numpy(dtype=np.int32)
    pos_atm = (
        (ch == raw_df["channel"].cat.categories.get_loc("POS"))
        | (ch == raw_df["channel"].cat.categories.get_loc("ATM"))
    ).astype(np.float32)
    vpn = raw_df["used_vpn"].to_numpy(dtype=np.float32)
    bill = raw_df["billing_shipping_mismatch"].to_numpy(dtype=np.float32)
    ipm = raw_df["ip_country_mismatch"].to_numpy(dtype=np.float32)
    for_tx = raw_df["is_foreign_transaction"].to_numpy(dtype=np.float32)

    flag_sum = np.zeros(n_total, dtype=np.float32)
    for c in eng.BOOLEAN_COLS:
        flag_sum += raw_df[c].to_numpy(dtype=np.float32)

    X_bool_all = np.column_stack(
        [raw_df[c].to_numpy(dtype=np.float32) for c in eng.BOOLEAN_COLS]
        + [
            (flag_sum / 6.0).astype(np.float32),
            (flag_sum >= 2.0).astype(np.float32),
            (flag_sum >= 3.0).astype(np.float32),
            (pos_atm * vpn).astype(np.float32),
            (pos_atm * bill).astype(np.float32),
            (ipm * for_tx).astype(np.float32),
        ]
    ).astype(np.float32)

    cat_df = pd.DataFrame({c: raw_df[c].astype(str) for c in eng.CATEGORICAL_COLS})
    cat_df["cvv_x_auth"] = (
        pd.Series(np.clip(raw_df["cvv_retry_count"].to_numpy(dtype=np.int32), 0, 2)).astype(str)
        + "_"
        + cat_df["auth_method"]
    )

    sp_unif_all = np.column_stack([
        raw_df["merchant_risk_score"].to_numpy(dtype=np.float32),
        raw_df["velocity_score"].to_numpy(dtype=np.float32),
    ])
    sp_quan_all = np.column_stack([
        raw_df["customer_age"].to_numpy(dtype=np.float32),
        raw_df["card_age_months"].to_numpy(dtype=np.float32),
        np.log1p(np.maximum(raw_df["hours_since_last_txn"].to_numpy(dtype=np.float32), 0.0)),
        np.log1p(np.maximum(raw_df["amount_usd"].to_numpy(dtype=np.float32), 0.0)),
        np.log1p(np.maximum(raw_df["account_balance_usd"].to_numpy(dtype=np.float32), 0.0)),
        np.log1p(np.maximum(raw_df["distance_from_home_km"].to_numpy(dtype=np.float32), 0.0)),
    ])

    mrs_all = raw_df["merchant_risk_score"].to_numpy(dtype=np.float32)
    vel_all = raw_df["velocity_score"].to_numpy(dtype=np.float32)
    amt_all = raw_df["amount_usd"].to_numpy(dtype=np.float32)
    txn_all = np.clip(raw_df["txn_count_last_24h"].to_numpy(dtype=np.int32), 0, 7)
    mc_codes = raw_df["merchant_category"].cat.codes.to_numpy(dtype=np.int32)
    au_codes = raw_df["auth_method"].cat.codes.to_numpy(dtype=np.int32)

    return {
        "X_lin_raw": X_lin_raw,
        "X_log_raw": X_log_raw,
        "X_bool_all": X_bool_all,
        "cat_df": cat_df,
        "sp_unif_all": sp_unif_all,
        "sp_quan_all": sp_quan_all,
        "mrs_all": mrs_all,
        "vel_all": vel_all,
        "amt_all": amt_all,
        "txn_all": txn_all,
        "mc_codes": mc_codes,
        "mc_card": int(mc_codes.max()) + 1,
        "au_codes": au_codes,
    }


def compute_te_and_rel_block(
    static: dict,
    keys: dict,
    y_all: np.ndarray,
    fit_rows: np.ndarray,
    apply_rows: np.ndarray,
    seed_base: int,
    variant: str = "A2",
) -> tuple[np.ndarray, np.ndarray]:
    """Compute leakage-free TE + frequency + category-relative block strictly fitted on fit_rows."""
    fit_labels = y_all[fit_rows]
    n_fit = len(fit_rows)

    fit_cols, app_cols = [], []
    k_idx = 0

    def add_enc(arr_all: np.ndarray):
        fit_cols.append(arr_all[fit_rows])
        app_cols.append(arr_all[apply_rows])

    # 1. Exact keys for all 24 raw features
    for col in (*eng.CONTINUOUS_COLS, *eng.CATEGORICAL_COLS, *eng.COUNT_COLS, *eng.BOOLEAN_COLS):
        k_idx += 1
        alpha = 50.0 if col in eng.CONTINUOUS_COLS else 30.0
        iid = eng.get_dot_inner_permutation(n_fit, seed_base + 17 * k_idx)
        add_enc(eng.encode_bayesian_m_estimate(keys[("exact", col)], fit_rows, fit_labels, iid, alpha))

    # 2. Core V1 continuous digit keys
    for col in eng.CONTINUOUS_COLS:
        for ktype in ("int", "dec", "cent_rem", "tens", "tenths"):
            k_idx += 1
            iid = eng.get_dot_inner_permutation(n_fit, seed_base + 17 * k_idx)
            add_enc(eng.encode_bayesian_m_estimate(keys[(ktype, col)], fit_rows, fit_labels, iid, 50.0))

    # 3. Extended V3 keys: leading digits + 2-way domain interactions
    if variant in ("A2", "A3", "A4"):
        for col in eng.CONTINUOUS_COLS:
            for ktype in ("last_dig", "first_dec", "lead1", "lead2", "int_div10"):
                if (ktype, col) in keys:
                    k_idx += 1
                    iid = eng.get_dot_inner_permutation(n_fit, seed_base + 17 * k_idx)
                    add_enc(eng.encode_bayesian_m_estimate(keys[(ktype, col)], fit_rows, fit_labels, iid, 50.0))
        for col in ("customer_age", "card_age_months"):
            k_idx += 1
            iid = eng.get_dot_inner_permutation(n_fit, seed_base + 17 * k_idx)
            add_enc(eng.encode_bayesian_m_estimate(keys[("int_div10", col)], fit_rows, fit_labels, iid, 50.0))

        for ktype, kname in [
            ("inter", "bool_6bit"),
            ("inter", "cvv_auth"),
            ("inter", "mc_auth"),
            ("inter", "mc_newm"),
            ("inter", "ip_for"),
            ("inter", "chan_vpn"),
            ("inter", "chan_bill"),
        ]:
            k_idx += 1
            iid = eng.get_dot_inner_permutation(n_fit, seed_base + 17 * k_idx)
            add_enc(eng.encode_bayesian_m_estimate(keys[(ktype, kname)], fit_rows, fit_labels, iid, 30.0))

    # 4. Category-relative mrs & amt + normalized exact frequencies on fit_rows
    mc_codes = static["mc_codes"]
    mc_card = static["mc_card"]
    fit_mc = mc_codes[fit_rows]
    cnt_mc = np.bincount(fit_mc, minlength=mc_card).astype(np.float64)
    sum_mrs = np.bincount(fit_mc, weights=static["mrs_all"][fit_rows], minlength=mc_card)
    mean_mrs = np.where(cnt_mc > 0, sum_mrs / np.maximum(cnt_mc, 1.0), float(static["mrs_all"][fit_rows].mean()))
    rel_mrs = (static["mrs_all"] - mean_mrs[mc_codes]).astype(np.float32)
    add_enc(rel_mrs)

    fit_amt = static["amt_all"][fit_rows]
    g_med = float(np.median(fit_amt))
    med_amt = np.array([float(np.median(fit_amt[fit_mc == c])) if (fit_mc == c).any() else g_med for c in range(mc_card)], dtype=np.float64)
    rel_amt = np.log1p(static["amt_all"] / (med_amt[mc_codes] + 1.0)).astype(np.float32)
    add_enc(rel_amt)

    for col in eng.CONTINUOUS_COLS:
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


def fit_and_predict_glm(
    static: dict,
    keys: dict,
    y_all: np.ndarray,
    fit_rows: np.ndarray,
    apply_rows: np.ndarray,
    seed_base: int,
    variant: str,
    C_val: float,
) -> tuple[np.ndarray, int]:
    """Fit LogisticRegression strictly on fit_rows and predict logits on apply_rows, keeping peak RAM low."""
    te_fit, te_app = compute_te_and_rel_block(static, keys, y_all, fit_rows, apply_rows, seed_base, variant)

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

    blocks_fit = [X_lin_fit, X_log_fit, static["X_bool_all"][fit_rows], X_cat_fit, X_su_fit, X_sq_fit, X_te_fit]

    if variant in ("A2", "A3"):
        mrs_edges = np.unique(np.quantile(static["mrs_all"][fit_rows], np.linspace(0, 1, 9)[1:-1]))
        vel_edges = np.unique(np.quantile(static["vel_all"][fit_rows], np.linspace(0, 1, 9)[1:-1]))

        def make_2d_df(rows):
            mb = np.searchsorted(mrs_edges, static["mrs_all"][rows], side="right")
            vb = np.searchsorted(vel_edges, static["vel_all"][rows], side="right")
            return pd.DataFrame({
                "mrs_x_vel": mb * 10 + vb,
                "mrs_x_au": mb * 10 + static["au_codes"][rows],
                "vel_x_tx": vb * 10 + static["txn_all"][rows],
            })

        ohe2 = OneHotEncoder(drop="first", min_frequency=30, sparse_output=False, handle_unknown="ignore", dtype=np.float32)
        blocks_fit.append(ohe2.fit_transform(make_2d_df(fit_rows)))

    X_fit = np.hstack(blocks_fit).astype(np.float32)
    del blocks_fit, X_lin_fit, X_log_fit, X_cat_fit, X_su_fit, X_sq_fit, X_te_fit
    gc.collect()

    n_cols = X_fit.shape[1]
    clf = LogisticRegression(C=C_val, solver="lbfgs", max_iter=600, tol=1e-4)
    clf.fit(X_fit, y_all[fit_rows])
    del X_fit
    gc.collect()

    blocks_app = [
        sc_lin.transform(static["X_lin_raw"][apply_rows]).astype(np.float32),
        sc_log.transform(static["X_log_raw"][apply_rows]).astype(np.float32),
        static["X_bool_all"][apply_rows],
        ohe.transform(static["cat_df"].iloc[apply_rows]),
        sc_su.transform(sp_u.transform(static["sp_unif_all"][apply_rows])).astype(np.float32),
        sc_sq.transform(sp_q.transform(static["sp_quan_all"][apply_rows])).astype(np.float32),
        sc_te.transform(te_app).astype(np.float32),
    ]
    del te_app
    if variant in ("A2", "A3"):
        blocks_app.append(ohe2.transform(make_2d_df(apply_rows)))

    X_app = np.hstack(blocks_app).astype(np.float32)
    del blocks_app
    z_app = clf.decision_function(X_app)
    del X_app, clf
    gc.collect()
    return z_app, n_cols


def run_glm_5fold(
    ctx: dict,
    static: dict,
    keys: dict,
    exp_id: str,
    variant: str,
    C_val: float,
    seeds: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], list[np.ndarray]]:
    n_train, n_test = ctx["n_train"], ctx["n_test"]
    y_all = ctx["y_all"]
    te_idx = np.arange(n_train, n_train + n_test)
    oof_z = np.zeros(n_train, dtype=np.float64)
    test_z = np.zeros(n_test, dtype=np.float64)
    va_per_fold, te_per_fold = [], []

    t0 = time.time()
    for fold, (tr_i, va_i) in enumerate(ctx["cv_splits"]):
        t_f = time.time()
        app_rows = np.concatenate([va_i, te_idx])
        fold_va_z = np.zeros(len(va_i), dtype=np.float64)
        fold_te_z = np.zeros(n_test, dtype=np.float64)
        n_cols = 0

        for sd in seeds:
            seed_base = 1000 * fold + 10000 * sd
            z_app, n_cols = fit_and_predict_glm(static, keys, y_all, tr_i, app_rows, seed_base, variant, C_val)
            fold_va_z += z_app[:len(va_i)] / len(seeds)
            fold_te_z += z_app[len(va_i):] / len(seeds)

        oof_z[va_i] = fold_va_z
        test_z += fold_te_z / len(ctx["cv_splits"])
        va_per_fold.append(fold_va_z.astype(np.float32))
        te_per_fold.append(fold_te_z.astype(np.float32))
        print(f"  {exp_id} Fold {fold+1}/5 (cols={n_cols}, seeds={len(seeds)}, C={C_val}): AUC={roc_auc_score(y_all[va_i], fold_va_z):.6f} ({time.time()-t_f:.1f}s)", flush=True)

    print(f"  {exp_id} total runtime: {time.time()-t0:.1f}s")
    eng.evaluate_and_save(exp_id, oof_z, test_z, ctx, meta={"variant": variant, "C": C_val, "seeds": list(seeds), "n_cols": n_cols})
    return oof_z, test_z, va_per_fold, te_per_fold


def build_clean_nested_margins(
    ctx: dict,
    static: dict,
    keys: dict,
    variant: str,
    C_val: float,
    va_per_fold: list[np.ndarray],
    te_per_fold: list[np.ndarray],
    inner_seeds: tuple[int, ...] = (42, 2026),
):
    """Strictly nested 5-fold inner GLM margins so residual trees receive zero inner-label leakage."""
    ckpt_path = eng.CKPT_DIR / "clean_glm_margins_5fold.npz"
    if ckpt_path.exists():
        print(f"[SKIP] Found cached {ckpt_path}")
        return

    print("\n=== Computing Strictly-Nested Leak-Free 5-Fold GLM Margins ===")
    t0 = time.time()
    y_all = ctx["y_all"]
    payload = {}

    for fold, (tr_i, va_i) in enumerate(ctx["cv_splits"]):
        t_f = time.time()
        in_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=100 + fold)
        margin_tr = np.zeros(len(tr_i), dtype=np.float32)

        for infold, (in_tr_rel, in_va_rel) in enumerate(in_skf.split(np.zeros(len(tr_i)), y_all[tr_i])):
            fit_r = tr_i[in_tr_rel]
            val_r = tr_i[in_va_rel]
            acc = np.zeros(len(val_r), dtype=np.float64)
            for sd in inner_seeds:
                seed_base = 50000 * fold + 7000 * infold + 100000 * sd
                z_in, _ = fit_and_predict_glm(static, keys, y_all, fit_r, val_r, seed_base, variant, C_val)
                acc += z_in / len(inner_seeds)
            margin_tr[in_va_rel] = acc.astype(np.float32)

        m_va = va_per_fold[fold]
        m_te = te_per_fold[fold]
        tr_auc = roc_auc_score(y_all[tr_i], margin_tr)
        va_auc = roc_auc_score(y_all[va_i], m_va)
        print(f"  Nested Margins Fold {fold+1}/5: inner_tr_AUC={tr_auc:.6f} | outer_va_AUC={va_auc:.6f} | diff={tr_auc-va_auc:+.6f} ({time.time()-t_f:.1f}s)", flush=True)
        payload[f"margin_tr_f{fold}"] = margin_tr
        payload[f"margin_va_f{fold}"] = m_va
        payload[f"margin_te_f{fold}"] = m_te

    np.savez(ckpt_path, **payload)
    print(f"Saved clean nested GLM margins to {ckpt_path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    ctx = eng.load_competition_data(load_v1_oof=True)
    keys = eng.build_key_bank(ctx["raw_df"])
    static = precompute_glm_static(ctx["raw_df"])
    del ctx["raw_df"]
    gc.collect()

    print("=== Step 2.1: A1_GLM_BaseInd (1-seed Dual Spline + Independent Permutations) ===")
    oof_a1, _, _, _ = run_glm_5fold(ctx, static, keys, "A1_GLM_BaseInd", variant="A1", C_val=0.5, seeds=(42,))

    print("\n=== Step 2.2: A2_GLM_Lead2Inter (+ Leading Digits + 2-Way Interactions + 2D Tensor OHE) ===")
    oof_a2, _, _, _ = run_glm_5fold(ctx, static, keys, "A2_GLM_Lead2Inter", variant="A2", C_val=0.5, seeds=(42,))

    best_var = "A2" if roc_auc_score(ctx["y_all"], oof_a2) > roc_auc_score(ctx["y_all"], oof_a1) else "A1"
    print(f"\n=== Step 2.3: Tuning C on Fold 0 + Fold 4 for {best_var} ===")
    best_C, best_c_score = 0.5, -1.0
    for c_cand in (0.1, 0.25, 0.5, 1.0):
        f_scores = []
        for f_chk in (0, 4):
            tr_i, va_i = ctx["cv_splits"][f_chk]
            z_va, _ = fit_and_predict_glm(static, keys, ctx["y_all"], tr_i, va_i, seed_base=1000 * f_chk + 420000, variant=best_var, C_val=c_cand)
            f_scores.append(roc_auc_score(ctx["y_all"][va_i], z_va))
        avg_s = float(np.mean(f_scores))
        print(f"  C={c_cand:<4} -> F0/F4 Mean AUC = {avg_s:.6f} ({[round(x, 6) for x in f_scores]})", flush=True)
        if avg_s > best_c_score:
            best_c_score, best_C = avg_s, c_cand

    print(f"\n=== Step 2.4: A3_GLM_Bag5 ({best_var}, C={best_C}, 5 inner-TE seeds) ===")
    _, _, va_folds, te_folds = run_glm_5fold(ctx, static, keys, "A3_GLM_Bag5", variant=best_var, C_val=best_C, seeds=(7, 42, 101, 777, 2026))

    build_clean_nested_margins(ctx, static, keys, variant=best_var, C_val=best_C, va_per_fold=va_folds, te_per_fold=te_folds, inner_seeds=(42, 2026))
