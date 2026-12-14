"""Targeted Upgrades: A4_GLM_Lead2Slim_Bag5 (no 2D OHE) & B6_LGB_GLMBoost_5Seed."""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v3_engine as eng
import v3_tree_features as tf
import exp_a_glm as glm_mod


def run_a4(ctx: dict, keys: dict):
    print("\n=== Step 1A: A4_GLM_Lead2Slim_Bag5 (Screening C on Fold 0 + Fold 4, without 2D bin OHE) ===")
    static = glm_mod.precompute_glm_static(ctx["raw_df"])
    del ctx["raw_df"]
    gc.collect()
    y_all = ctx["y_all"]

    best_C, best_score = 1.0, -1.0
    for c_cand in (0.5, 1.0):
        f_scores = []
        n_cols = 0
        for f_chk in (0, 4):
            tr_i, va_i = ctx["cv_splits"][f_chk]
            z_va, n_cols = glm_mod.fit_and_predict_glm(
                static, keys, y_all, tr_i, va_i,
                seed_base=1000 * f_chk + 420000, variant="A4", C_val=c_cand,
            )
            f_scores.append(roc_auc_score(y_all[va_i], z_va))
        avg_s = float(np.mean(f_scores))
        print(f"  A4 (cols={n_cols}) C={c_cand:<4} -> F0/F4 Mean AUC = {avg_s:.6f} ({[round(x, 6) for x in f_scores]})", flush=True)
        if avg_s > best_score:
            best_score, best_C = avg_s, c_cand

    print(f"\n=== Running Full 5-Seed A4_GLM_Lead2Slim_Bag5 (C={best_C}) ===", flush=True)
    glm_mod.run_glm_5fold(
        ctx, static, keys, "A4_GLM_Lead2Slim_Bag5",
        variant="A4", C_val=best_C, seeds=(7, 42, 101, 777, 2026),
    )
    del static
    gc.collect()


def screen_b6_leaves(ctx: dict, keys: dict, margins: dict, fe_flags: dict) -> int:
    print("\n=== Step 1B: B6_LGB_GLMBoost Screening num_leaves in (3, 4) at eta_off=1.0 on Fold 0 + Fold 4 ===")
    y_all = ctx["y_all"]
    raw_df = ctx["raw_df"]
    grid_scores = {3: [], 4: []}

    for fold in (0, 4):
        tr_i, va_i = ctx["cv_splits"][fold]
        X_df = tf.build_tree_design_df(raw_df, keys, y_all, tr_i, fold=fold, seed=42, **fe_flags)
        es_skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42 + fold)
        fit_rel, es_rel = next(es_skf.split(np.zeros(len(tr_i)), y_all[tr_i]))
        m_tr = margins[f"margin_tr_f{fold}"]
        m_va = margins[f"margin_va_f{fold}"]

        d_fit = lgb.Dataset(X_df.iloc[tr_i[fit_rel]], label=y_all[tr_i[fit_rel]], init_score=m_tr[fit_rel], free_raw_data=False)
        d_es = lgb.Dataset(X_df.iloc[tr_i[es_rel]], label=y_all[tr_i[es_rel]], init_score=m_tr[es_rel], reference=d_fit, free_raw_data=False)
        for nl in (3, 4):
            lp = {
                "objective": "binary", "metric": "auc", "learning_rate": 0.025,
                "num_leaves": nl, "max_depth": 2, "min_child_samples": 100,
                "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.55,
                "reg_lambda": 5.0, "seed": 42 + fold, "n_jobs": 6, "verbose": -1,
            }
            gbm = lgb.train(lp, d_fit, num_boost_round=3000, valid_sets=[d_es], callbacks=[lgb.early_stopping(150, verbose=False)])
            z_va = m_va + gbm.predict(X_df.iloc[va_i], num_iteration=gbm.best_iteration, raw_score=True)
            auc = float(roc_auc_score(y_all[va_i], z_va))
            grid_scores[nl].append((auc, gbm.best_iteration))
            del gbm
        del X_df, d_fit, d_es
        gc.collect()

    best_nl, best_s = 4, -1.0
    for nl, vals in grid_scores.items():
        mean_auc = float(np.mean([v[0] for v in vals]))
        its = [v[1] for v in vals]
        print(f"  num_leaves={nl}, best_its={its} -> F0/F4 Mean AUC = {mean_auc:.6f}", flush=True)
        if mean_auc > best_s:
            best_s, best_nl = mean_auc, nl
    return best_nl


def run_b6_5seed(ctx: dict, keys: dict, margins: dict, fe_flags: dict, num_leaves: int):
    n_train, n_test, n_total = ctx["n_train"], ctx["n_test"], ctx["n_total"]
    y_all = ctx["y_all"]
    raw_df = ctx["raw_df"]
    seeds = (7, 42, 101, 777, 2026)

    oof_z = np.zeros(n_train, dtype=np.float64)
    test_z = np.zeros(n_test, dtype=np.float64)
    t0 = time.time()
    print(f"\n=== Running B6_LGB_GLMBoost_5Seed (eta_off=1.0, num_leaves={num_leaves}, 5 seeds) ===", flush=True)

    for sd in seeds:
        oof_s = np.zeros(n_train, dtype=np.float64)
        test_s = np.zeros(n_test, dtype=np.float64)
        for fold, (tr_i, va_i) in enumerate(ctx["cv_splits"]):
            X_df = tf.build_tree_design_df(raw_df, keys, y_all, tr_i, fold=fold, seed=sd, **fe_flags)
            m_tr = margins[f"margin_tr_f{fold}"]
            m_va = margins[f"margin_va_f{fold}"]
            m_te = margins[f"margin_te_f{fold}"]

            es_skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=sd + fold)
            fit_rel, es_rel = next(es_skf.split(np.zeros(len(tr_i)), y_all[tr_i]))

            d_fit = lgb.Dataset(X_df.iloc[tr_i[fit_rel]], label=y_all[tr_i[fit_rel]], init_score=m_tr[fit_rel], free_raw_data=False)
            d_es = lgb.Dataset(X_df.iloc[tr_i[es_rel]], label=y_all[tr_i[es_rel]], init_score=m_tr[es_rel], reference=d_fit, free_raw_data=False)
            lp = {
                "objective": "binary", "metric": "auc", "learning_rate": 0.025,
                "num_leaves": num_leaves, "max_depth": 2, "min_child_samples": 100,
                "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.55,
                "reg_lambda": 5.0, "seed": sd + fold, "n_jobs": 6, "verbose": -1,
            }
            gbm = lgb.train(lp, d_fit, num_boost_round=3000, valid_sets=[d_es], callbacks=[lgb.early_stopping(150, verbose=False)])

            oof_s[va_i] = m_va + gbm.predict(X_df.iloc[va_i], num_iteration=gbm.best_iteration, raw_score=True)
            test_s += (m_te + gbm.predict(X_df.iloc[n_train:n_total], num_iteration=gbm.best_iteration, raw_score=True)) / len(ctx["cv_splits"])
            del X_df, d_fit, d_es, gbm
            gc.collect()
        print(f"  B6_LGB_GLMBoost seed {sd}: OOF AUC={roc_auc_score(y_all, oof_s):.6f} ({time.time()-t0:.1f}s)", flush=True)
        oof_z += oof_s / len(seeds)
        test_z += test_s / len(seeds)

    eng.evaluate_and_save(
        "B6_LGB_GLMBoost_5Seed", oof_z, test_z, ctx,
        meta={"eta_off": 1.0, "num_leaves": num_leaves, "seeds": list(seeds), **fe_flags},
    )


if __name__ == "__main__":
    ctx = eng.load_competition_data(load_v1_oof=True)
    keys = eng.build_key_bank(ctx["raw_df"])
    fe_flags = json.loads((eng.CKPT_DIR / "winning_tree_fe_flags.json").read_text(encoding="utf-8"))
    margins = np.load(eng.CKPT_DIR / "clean_glm_margins_5fold.npz")

    best_nl = screen_b6_leaves(ctx, keys, margins, fe_flags)
    run_b6_5seed(ctx, keys, margins, fe_flags, num_leaves=best_nl)

    del margins
    gc.collect()
    run_a4(ctx, keys)
