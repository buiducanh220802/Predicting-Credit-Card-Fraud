"""Track C: CUDA Multi-Seed Lossguide XGBoost & Clean GLM-Offset Residual XGBoost."""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v3_engine as eng
import v3_tree_features as tf


def get_xgb_device() -> str:
    try:
        dm = xgb.DMatrix(np.zeros((16, 2), dtype=np.float32), label=np.zeros(16, dtype=np.float32))
        xgb.train({"tree_method": "hist", "device": "cuda"}, dm, num_boost_round=1)
        return "cuda"
    except Exception:
        return "cpu"


def run_xgb_lossguide(
    ctx: dict,
    keys: dict,
    fe_flags: dict,
    device: str,
    exp_id: str,
    base_params: dict,
    seeds: tuple[int, ...] = (7, 42, 101, 777, 2026),
):
    n_train, n_test, n_total = ctx["n_train"], ctx["n_test"], ctx["n_total"]
    y_all = ctx["y_all"]
    raw_df = ctx["raw_df"]

    # Step 1: Determine optimal num_boost_round per fold using seed-42 10% inner split, then scale 1.08x
    fold_rounds = []
    print(f"=== {exp_id} Step 1: Calibrating optimal rounds per fold on isolated 10% inner split ===")
    for fold, (tr_i, va_i) in enumerate(ctx["cv_splits"]):
        X_df = tf.build_tree_design_df(raw_df, keys, y_all, tr_i, fold=fold, seed=42, **fe_flags)
        es_skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42 + fold)
        fit_rel, es_rel = next(es_skf.split(np.zeros(len(tr_i)), y_all[tr_i]))
        d_fit = xgb.DMatrix(X_df.iloc[tr_i[fit_rel]], label=y_all[tr_i[fit_rel]], enable_categorical=True)
        d_es = xgb.DMatrix(X_df.iloc[tr_i[es_rel]], label=y_all[tr_i[es_rel]], enable_categorical=True)
        bst = xgb.train(dict(base_params, seed=42 + fold), d_fit, num_boost_round=4500, evals=[(d_es, "es")], early_stopping_rounds=150, verbose_eval=False)
        n_rnd = int(np.clip((bst.best_iteration + 1) * 1.08, 600, 4400))
        fold_rounds.append(n_rnd)
        print(f"  Fold {fold+1}/5 best_it={bst.best_iteration + 1} -> full-tr rounds={n_rnd}", flush=True)
        del X_df, d_fit, d_es, bst
        gc.collect()

    # Step 2: Train 5 seeds on 100% of tr_i per fold
    oof_z = np.zeros(n_train, dtype=np.float64)
    test_z = np.zeros(n_test, dtype=np.float64)
    t0 = time.time()
    n_cols = 0

    for sd in seeds:
        oof_s = np.zeros(n_train, dtype=np.float64)
        test_s = np.zeros(n_test, dtype=np.float64)
        for fold, (tr_i, va_i) in enumerate(ctx["cv_splits"]):
            X_df = tf.build_tree_design_df(raw_df, keys, y_all, tr_i, fold=fold, seed=sd, **fe_flags)
            n_cols = X_df.shape[1]
            d_tr = xgb.DMatrix(X_df.iloc[tr_i], label=y_all[tr_i], enable_categorical=True)
            d_va = xgb.DMatrix(X_df.iloc[va_i], enable_categorical=True)
            d_te = xgb.DMatrix(X_df.iloc[n_train:n_total], enable_categorical=True)
            bst = xgb.train(dict(base_params, seed=sd + fold), d_tr, num_boost_round=fold_rounds[fold], verbose_eval=False)
            oof_s[va_i] = bst.predict(d_va, output_margin=True)
            test_s += bst.predict(d_te, output_margin=True) / len(ctx["cv_splits"])
            del X_df, d_tr, d_va, d_te, bst
            gc.collect()
        print(f"  {exp_id} seed {sd}: OOF AUC={roc_auc_score(y_all, oof_s):.6f} ({time.time()-t0:.1f}s)", flush=True)
        oof_z += oof_s / len(seeds)
        test_z += test_s / len(seeds)

    eng.evaluate_and_save(
        exp_id, oof_z, test_z, ctx,
        meta={"params": base_params, "fold_rounds": fold_rounds, "seeds": list(seeds), "n_cols": n_cols, **fe_flags},
    )


def scale_margin(m: np.ndarray, mu: float, eta: float) -> np.ndarray:
    """Mean-preserving margin scaling so prior base rate (~1.67%) stays calibrated."""
    return (mu + eta * (m - mu)).astype(np.float32)


def screen_c2_glm_offset_xgb(ctx: dict, keys: dict, margins: dict, fe_flags: dict, device: str) -> tuple[float, int]:
    y_all = ctx["y_all"]
    raw_df = ctx["raw_df"]

    best_score, best_cfg = -1.0, (1.0, 4)
    print("\n=== C2 Screening (mean-preserving eta_off x max_leaves) on Fold 0 + Fold 4 ===")
    grid_scores = {}

    for fold in (0, 4):
        tr_i, va_i = ctx["cv_splits"][fold]
        X_df = tf.build_tree_design_df(raw_df, keys, y_all, tr_i, fold=fold, seed=42, **fe_flags)
        es_skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42 + fold)
        fit_rel, es_rel = next(es_skf.split(np.zeros(len(tr_i)), y_all[tr_i]))
        m_tr = margins[f"margin_tr_f{fold}"]
        m_va = margins[f"margin_va_f{fold}"]
        mu_m = float(m_tr.mean())

        for eta_off in (0.90, 1.0):
            bm_tr = scale_margin(m_tr, mu_m, eta_off)
            bm_va = scale_margin(m_va, mu_m, eta_off)
            d_fit = xgb.DMatrix(X_df.iloc[tr_i[fit_rel]], label=y_all[tr_i[fit_rel]], base_margin=bm_tr[fit_rel], enable_categorical=True)
            d_es = xgb.DMatrix(X_df.iloc[tr_i[es_rel]], label=y_all[tr_i[es_rel]], base_margin=bm_tr[es_rel], enable_categorical=True)
            d_va = xgb.DMatrix(X_df.iloc[va_i], base_margin=bm_va, enable_categorical=True)

            for ml in (3, 4, 5):
                xp = {
                    "objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist", "device": device,
                    "grow_policy": "lossguide", "max_leaves": ml, "max_depth": 0, "learning_rate": 0.025,
                    "subsample": 0.80, "colsample_bytree": 0.50, "min_child_weight": 10, "reg_lambda": 3.0,
                    "max_bin": 256, "max_cat_to_onehot": 8, "seed": 42 + fold, "nthread": 6,
                }
                bst = xgb.train(xp, d_fit, num_boost_round=3500, evals=[(d_es, "es")], early_stopping_rounds=150, verbose_eval=False)
                # XGBoost output_margin=True ALREADY includes base_margin
                z_va = bst.predict(d_va, iteration_range=(0, bst.best_iteration + 1), output_margin=True)
                auc = float(roc_auc_score(y_all[va_i], z_va))
                grid_scores.setdefault((eta_off, ml), []).append((auc, bst.best_iteration + 1))
                del bst
            del d_fit, d_es, d_va
        del X_df
        gc.collect()

    for (eta_off, ml), vals in grid_scores.items():
        mean_auc = float(np.mean([v[0] for v in vals]))
        its = [v[1] for v in vals]
        print(f"  eta_off={eta_off}, max_leaves={ml}, best_its={its} -> F0/F4 Mean AUC={mean_auc:.6f}", flush=True)
        if mean_auc > best_score:
            best_score, best_cfg = mean_auc, (eta_off, ml)

    return best_cfg


def run_c2_glm_offset_xgb(ctx: dict, keys: dict, margins: dict, fe_flags: dict, eta_off: float, max_leaves: int, device: str):
    n_train, n_test, n_total = ctx["n_train"], ctx["n_test"], ctx["n_total"]
    y_all = ctx["y_all"]
    raw_df = ctx["raw_df"]
    seeds = (7, 42, 101, 777, 2026)

    oof_z = np.zeros(n_train, dtype=np.float64)
    test_z = np.zeros(n_test, dtype=np.float64)
    t0 = time.time()
    n_cols = 0

    for sd in seeds:
        oof_s = np.zeros(n_train, dtype=np.float64)
        test_s = np.zeros(n_test, dtype=np.float64)
        for fold, (tr_i, va_i) in enumerate(ctx["cv_splits"]):
            X_df = tf.build_tree_design_df(raw_df, keys, y_all, tr_i, fold=fold, seed=sd, **fe_flags)
            n_cols = X_df.shape[1]
            m_tr = margins[f"margin_tr_f{fold}"]
            m_va = margins[f"margin_va_f{fold}"]
            m_te = margins[f"margin_te_f{fold}"]
            mu_m = float(m_tr.mean())
            bm_tr = scale_margin(m_tr, mu_m, eta_off)
            bm_va = scale_margin(m_va, mu_m, eta_off)
            bm_te = scale_margin(m_te, mu_m, eta_off)

            es_skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=sd + fold)
            fit_rel, es_rel = next(es_skf.split(np.zeros(len(tr_i)), y_all[tr_i]))

            d_fit = xgb.DMatrix(X_df.iloc[tr_i[fit_rel]], label=y_all[tr_i[fit_rel]], base_margin=bm_tr[fit_rel], enable_categorical=True)
            d_es = xgb.DMatrix(X_df.iloc[tr_i[es_rel]], label=y_all[tr_i[es_rel]], base_margin=bm_tr[es_rel], enable_categorical=True)
            d_va = xgb.DMatrix(X_df.iloc[va_i], base_margin=bm_va, enable_categorical=True)
            d_te = xgb.DMatrix(X_df.iloc[n_train:n_total], base_margin=bm_te, enable_categorical=True)

            xp = {
                "objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist", "device": device,
                "grow_policy": "lossguide", "max_leaves": max_leaves, "max_depth": 0, "learning_rate": 0.025,
                "subsample": 0.80, "colsample_bytree": 0.50, "min_child_weight": 10, "reg_lambda": 3.0,
                "max_bin": 256, "max_cat_to_onehot": 8, "seed": sd + fold, "nthread": 6,
            }
            bst = xgb.train(xp, d_fit, num_boost_round=3500, evals=[(d_es, "es")], early_stopping_rounds=150, verbose_eval=False)
            oof_s[va_i] = bst.predict(d_va, iteration_range=(0, bst.best_iteration + 1), output_margin=True)
            test_s += bst.predict(d_te, iteration_range=(0, bst.best_iteration + 1), output_margin=True) / len(ctx["cv_splits"])
            del X_df, d_fit, d_es, d_va, d_te, bst
            gc.collect()
        print(f"  C2_XGB_GLMBoost seed {sd}: OOF AUC={roc_auc_score(y_all, oof_s):.6f} ({time.time()-t0:.1f}s)", flush=True)
        oof_z += oof_s / len(seeds)
        test_z += test_s / len(seeds)

    eng.evaluate_and_save(
        "C2_XGB_GLMBoost_5Seed", oof_z, test_z, ctx,
        meta={"eta_off": eta_off, "max_leaves": max_leaves, "device": device, "seeds": list(seeds), "n_cols": n_cols, "mean_preserving": True, **fe_flags},
    )


if __name__ == "__main__":
    device = get_xgb_device()
    print("XGBoost device:", device)
    ctx = eng.load_competition_data(load_v1_oof=True)
    keys = eng.build_key_bank(ctx["raw_df"])
    fe_flags = json.loads((eng.CKPT_DIR / "winning_tree_fe_flags.json").read_text(encoding="utf-8"))
    print("Using winning Tree FE flags:", fe_flags)

    c0_params = {
        "objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist", "device": device,
        "grow_policy": "lossguide", "max_leaves": 3, "max_depth": 0, "learning_rate": 0.03,
        "subsample": 0.80, "colsample_bytree": 0.65, "min_child_weight": 15, "reg_lambda": 3.0,
        "max_bin": 256, "max_cat_to_onehot": 8, "nthread": 6,
    }
    run_xgb_lossguide(ctx, keys, fe_flags, device=device, exp_id="C0_XGB_Leaves3_5Seed", base_params=c0_params)

    c1_params = {
        "objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist", "device": device,
        "grow_policy": "lossguide", "max_leaves": 4, "max_depth": 0, "learning_rate": 0.03,
        "subsample": 0.80, "colsample_bytree": 0.65, "min_child_weight": 10, "reg_lambda": 2.0,
        "max_bin": 256, "max_cat_to_onehot": 8, "nthread": 6,
    }
    run_xgb_lossguide(ctx, keys, fe_flags, device=device, exp_id="C1_XGB_Lossguide_5Seed", base_params=c1_params)

    margins = np.load(eng.CKPT_DIR / "clean_glm_margins_5fold.npz")
    eta_off, max_leaves = screen_c2_glm_offset_xgb(ctx, keys, margins, fe_flags, device=device)
    run_c2_glm_offset_xgb(ctx, keys, margins, fe_flags, eta_off=eta_off, max_leaves=max_leaves, device=device)
