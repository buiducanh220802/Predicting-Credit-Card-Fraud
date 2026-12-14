"""Track B: Multi-Topology Shallow LightGBM & Clean GLM-Offset Residual LightGBM."""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v3_engine as eng
import v3_tree_features as tf


def run_lgb_5fold(
    ctx: dict,
    keys: dict,
    exp_id: str,
    lgb_params: dict,
    seeds: tuple[int, ...],
    use_lead2: bool,
    use_cents: bool,
    use_bool6bit: bool,
) -> tuple[np.ndarray, np.ndarray]:
    n_train, n_test, n_total = ctx["n_train"], ctx["n_test"], ctx["n_total"]
    y_all = ctx["y_all"]
    raw_df = ctx["raw_df"]

    oof_total = np.zeros(n_train, dtype=np.float64)
    test_total = np.zeros(n_test, dtype=np.float64)
    t0 = time.time()
    n_cols = 0

    for sd in seeds:
        oof_s = np.zeros(n_train, dtype=np.float64)
        test_s = np.zeros(n_test, dtype=np.float64)
        for fold, (tr_i, va_i) in enumerate(ctx["cv_splits"]):
            t_f = time.time()
            X_df = tf.build_tree_design_df(
                raw_df, keys, y_all, tr_i, fold, seed=sd,
                use_lead2=use_lead2, use_cents=use_cents, use_bool6bit=use_bool6bit
            )
            n_cols = X_df.shape[1]
            params = dict(lgb_params, random_state=sd + fold, n_jobs=6, verbose=-1)
            clf = lgb.LGBMClassifier(**params)
            clf.fit(X_df.iloc[tr_i], y_all[tr_i])
            p_va = clf.predict_proba(X_df.iloc[va_i])[:, 1]
            p_te = clf.predict_proba(X_df.iloc[n_train:n_total])[:, 1]
            oof_s[va_i] = p_va
            test_s += p_te / len(ctx["cv_splits"])
            del X_df, clf
            gc.collect()
        print(f"  {exp_id} seed {sd}: OOF AUC={roc_auc_score(y_all, oof_s):.6f} ({time.time()-t0:.1f}s elapsed)", flush=True)
        oof_total += oof_s / len(seeds)
        test_total += test_s / len(seeds)

    eng.evaluate_and_save(
        exp_id, oof_total, test_total, ctx,
        meta={
            "params": lgb_params, "seeds": list(seeds), "n_cols": n_cols,
            "use_lead2": use_lead2, "use_cents": use_cents, "use_bool6bit": use_bool6bit,
        },
    )
    return oof_total, test_total


def screen_glm_offset_lgb(ctx: dict, keys: dict, margins: dict, fe_flags: dict) -> tuple[float, int]:
    """Screen eta_off and num_leaves on Fold 0 with isolated 10% early stopping."""
    tr_i, va_i = ctx["cv_splits"][0]
    y_all = ctx["y_all"]
    raw_df = ctx["raw_df"]

    X_df = tf.build_tree_design_df(raw_df, keys, y_all, tr_i, fold=0, seed=42, **fe_flags)
    es_skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    fit_rel, es_rel = next(es_skf.split(np.zeros(len(tr_i)), y_all[tr_i]))

    m_tr = margins["margin_tr_f0"]
    m_va = margins["margin_va_f0"]

    best_auc, best_cfg = -1.0, (0.85, 3)
    print("\n=== Fold 0 Screening for Clean GLM-Offset LightGBM ===")
    for eta_off in (0.85, 1.0):
        d_fit = lgb.Dataset(X_df.iloc[tr_i[fit_rel]], label=y_all[tr_i[fit_rel]], init_score=eta_off * m_tr[fit_rel], free_raw_data=False)
        d_es = lgb.Dataset(X_df.iloc[tr_i[es_rel]], label=y_all[tr_i[es_rel]], init_score=eta_off * m_tr[es_rel], reference=d_fit, free_raw_data=False)
        for n_leaves in (3, 4):
            lp = {
                "objective": "binary", "metric": "auc", "learning_rate": 0.025,
                "num_leaves": n_leaves, "max_depth": 2 if n_leaves <= 4 else 3,
                "min_child_samples": 100, "subsample": 0.8, "subsample_freq": 1,
                "colsample_bytree": 0.55, "reg_lambda": 5.0, "seed": 42, "n_jobs": 6, "verbose": -1,
            }
            gbm = lgb.train(lp, d_fit, num_boost_round=3000, valid_sets=[d_es], callbacks=[lgb.early_stopping(150, verbose=False)])
            z_va = eta_off * m_va + gbm.predict(X_df.iloc[va_i], num_iteration=gbm.best_iteration, raw_score=True)
            auc = float(roc_auc_score(y_all[va_i], z_va))
            print(f"  eta_off={eta_off}, num_leaves={n_leaves}, best_it={gbm.best_iteration:4d} -> Fold0 AUC={auc:.6f}", flush=True)
            if auc > best_auc:
                best_auc, best_cfg = auc, (eta_off, n_leaves)
        del d_fit, d_es
    del X_df
    gc.collect()
    return best_cfg


def run_glm_offset_lgb_5fold(
    ctx: dict,
    keys: dict,
    margins: dict,
    fe_flags: dict,
    eta_off: float,
    num_leaves: int,
    seeds: tuple[int, ...],
):
    n_train, n_test, n_total = ctx["n_train"], ctx["n_test"], ctx["n_total"]
    y_all = ctx["y_all"]
    raw_df = ctx["raw_df"]

    oof_z = np.zeros(n_train, dtype=np.float64)
    test_z = np.zeros(n_test, dtype=np.float64)
    t0 = time.time()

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

            d_fit = lgb.Dataset(X_df.iloc[tr_i[fit_rel]], label=y_all[tr_i[fit_rel]], init_score=eta_off * m_tr[fit_rel], free_raw_data=False)
            d_es = lgb.Dataset(X_df.iloc[tr_i[es_rel]], label=y_all[tr_i[es_rel]], init_score=eta_off * m_tr[es_rel], reference=d_fit, free_raw_data=False)
            lp = {
                "objective": "binary", "metric": "auc", "learning_rate": 0.025,
                "num_leaves": num_leaves, "max_depth": 2 if num_leaves <= 4 else 3,
                "min_child_samples": 100, "subsample": 0.8, "subsample_freq": 1,
                "colsample_bytree": 0.55, "reg_lambda": 5.0, "seed": sd + fold, "n_jobs": 6, "verbose": -1,
            }
            gbm = lgb.train(lp, d_fit, num_boost_round=3000, valid_sets=[d_es], callbacks=[lgb.early_stopping(150, verbose=False)])

            oof_s[va_i] = eta_off * m_va + gbm.predict(X_df.iloc[va_i], num_iteration=gbm.best_iteration, raw_score=True)
            test_s += (eta_off * m_te + gbm.predict(X_df.iloc[n_train:n_total], num_iteration=gbm.best_iteration, raw_score=True)) / len(ctx["cv_splits"])
            del X_df, d_fit, d_es, gbm
            gc.collect()
        print(f"  B5_LGB_GLMBoost seed {sd}: OOF AUC={roc_auc_score(y_all, oof_s):.6f} ({time.time()-t0:.1f}s)", flush=True)
        oof_z += oof_s / len(seeds)
        test_z += test_s / len(seeds)

    eng.evaluate_and_save(
        "B5_LGB_GLMBoost_3Seed", oof_z, test_z, ctx,
        meta={"eta_off": eta_off, "num_leaves": num_leaves, "seeds": list(seeds), **fe_flags},
    )


if __name__ == "__main__":
    ctx = eng.load_competition_data(load_v1_oof=True)
    keys = eng.build_key_bank(ctx["raw_df"])

    base_d2_params = {
        "max_depth": 2, "num_leaves": 4, "n_estimators": 2200, "learning_rate": 0.03,
        "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8, "min_child_samples": 50,
    }

    print("=== Step 3.1: Feature Ablation (Control E5.1e vs B1_LGB_LeadCent) ===")
    oof_b0, _ = run_lgb_5fold(ctx, keys, "B0_LGB_E51e_Ctrl", base_d2_params, seeds=(42,), use_lead2=False, use_cents=False, use_bool6bit=False)
    oof_b1, _ = run_lgb_5fold(ctx, keys, "B1_LGB_LeadCent", base_d2_params, seeds=(42,), use_lead2=True, use_cents=True, use_bool6bit=True)

    auc_b0 = roc_auc_score(ctx["y_all"], oof_b0)
    auc_b1 = roc_auc_score(ctx["y_all"], oof_b1)
    best_fe = {"use_lead2": True, "use_cents": True, "use_bool6bit": True}

    if auc_b1 <= auc_b0:
        print("\n[Ablation] B1 <= B0; testing individual surgical components on Fold 0 + Fold 4...")
        best_fe = {"use_lead2": False, "use_cents": False, "use_bool6bit": False}
        y_all, raw_df = ctx["y_all"], ctx["raw_df"]

        def f04_auc(u_l, u_c, u_b):
            sc = []
            for fold in (0, 4):
                tr_i, va_i = ctx["cv_splits"][fold]
                X_df = tf.build_tree_design_df(raw_df, keys, y_all, tr_i, fold, seed=42, use_lead2=u_l, use_cents=u_c, use_bool6bit=u_b)
                clf = lgb.LGBMClassifier(**base_d2_params, random_state=42 + fold, n_jobs=6, verbose=-1)
                clf.fit(X_df.iloc[tr_i], y_all[tr_i])
                sc.append(roc_auc_score(y_all[va_i], clf.predict_proba(X_df.iloc[va_i])[:, 1]))
                del X_df, clf
                gc.collect()
            return float(np.mean(sc))

        ctrl_04 = f04_auc(False, False, False)
        print(f"  Control F0/F4: {ctrl_04:.6f}")
        for name, flags in [("lead2_only", (True, False, False)), ("cents_only", (False, True, False)), ("bool6bit_only", (False, False, True))]:
            s04 = f04_auc(*flags)
            print(f"  {name:15s}: {s04:.6f} ({s04 - ctrl_04:+.6f})")
            if s04 > ctrl_04 + 2e-5:
                if flags[0]: best_fe["use_lead2"] = True
                if flags[1]: best_fe["use_cents"] = True
                if flags[2]: best_fe["use_bool6bit"] = True

    (eng.CKPT_DIR / "winning_tree_fe_flags.json").write_text(json.dumps(best_fe, indent=2), encoding="utf-8")
    print("Winning Tree FE flags:", best_fe)

    print("\n=== Step 3.2: Multi-Seed Topology Specialists ===")
    leaves3_params = {
        "max_depth": 2, "num_leaves": 3, "n_estimators": 2800, "learning_rate": 0.03,
        "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.70, "min_child_samples": 80, "reg_lambda": 2.0,
    }
    run_lgb_5fold(ctx, keys, "B2_LGB_Leaves3_5Seed", leaves3_params, seeds=(7, 42, 101, 777, 2026), **best_fe)

    depth2_params = {
        "max_depth": 2, "num_leaves": 4, "n_estimators": 2200, "learning_rate": 0.03,
        "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.75, "min_child_samples": 60, "reg_lambda": 1.0,
    }
    run_lgb_5fold(ctx, keys, "B3_LGB_Depth2_5Seed", depth2_params, seeds=(7, 42, 101, 777, 2026), **best_fe)

    depth3_params = {
        "max_depth": 3, "num_leaves": 6, "n_estimators": 1800, "learning_rate": 0.025,
        "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.55, "min_child_samples": 180, "reg_alpha": 2.0, "reg_lambda": 10.0,
    }
    run_lgb_5fold(ctx, keys, "B4_LGB_Depth3_3Seed", depth3_params, seeds=(7, 42, 2026), **best_fe)

    print("\n=== Step 3.3: Clean GLM-Offset Residual LightGBM ===")
    margins = np.load(eng.CKPT_DIR / "clean_glm_margins_5fold.npz")
    eta_off, nl = screen_glm_offset_lgb(ctx, keys, margins, best_fe)
    run_glm_offset_lgb_5fold(ctx, keys, margins, best_fe, eta_off=eta_off, num_leaves=nl, seeds=(7, 42, 2026))
