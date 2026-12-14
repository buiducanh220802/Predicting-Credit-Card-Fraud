"""Track D: GPU Symmetric CatBoost & HistGBDT/EBM Conventional Diversity Models."""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v3_engine as eng
import v3_tree_features as tf


def get_cat_config() -> tuple[str, str]:
    """Verify CatBoost GPU + cat_features + one_hot_max_size=16 + baseline + eval_metric compatibility."""
    df_s = pd.DataFrame({
        "cat0": ["a", "b", "c", "a"] * 12,
        "num1": np.random.randn(48).astype(np.float32),
        "num2": np.random.randn(48).astype(np.float32),
    })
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


def scale_margin(m: np.ndarray, mu: float, eta: float) -> np.ndarray:
    """Mean-preserving margin scaling so prior base rate (~1.67%) stays calibrated."""
    return (mu + eta * (m - mu)).astype(np.float64)


def prepare_catboost_df(X_df: pd.DataFrame) -> pd.DataFrame:
    out = X_df.copy()
    for c in eng.CATEGORICAL_COLS:
        out[c] = out[c].astype(str)
    return out


def screen_d1_catboost(ctx: dict, keys: dict, fe_flags: dict, task_type: str, eval_metric: str) -> int:
    y_all = ctx["y_all"]
    cat_feats = list(eng.CATEGORICAL_COLS)
    grid_scores = {2: [], 3: [], 4: []}
    print("\n=== D1 CatBoost Fold 0 + Fold 4 Depth Screening (depth in 2, 3, 4) ===")

    for fold in (0, 4):
        tr_i, va_i = ctx["cv_splits"][fold]
        X_df = prepare_catboost_df(tf.build_tree_design_df(ctx["raw_df"], keys, y_all, tr_i, fold=fold, seed=42, **fe_flags))
        es_skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42 + fold)
        fit_rel, es_rel = next(es_skf.split(np.zeros(len(tr_i)), y_all[tr_i]))

        p_fit = Pool(X_df.iloc[tr_i[fit_rel]], y_all[tr_i[fit_rel]], cat_features=cat_feats)
        p_es = Pool(X_df.iloc[tr_i[es_rel]], y_all[tr_i[es_rel]], cat_features=cat_feats)
        p_va = Pool(X_df.iloc[va_i], cat_features=cat_feats)

        for depth in (2, 3, 4):
            cb = CatBoostClassifier(
                iterations=4000, depth=depth, learning_rate=0.03, l2_leaf_reg=10.0,
                random_strength=1.5, eval_metric=eval_metric, metric_period=25,
                one_hot_max_size=16, task_type=task_type, random_seed=42 + fold, verbose=0, allow_writing_files=False,
            )
            cb.fit(p_fit, eval_set=p_es, early_stopping_rounds=150, verbose=False)
            z_va = cb.predict(p_va, prediction_type="RawFormulaVal")
            auc = float(roc_auc_score(y_all[va_i], z_va))
            grid_scores[depth].append((auc, cb.get_best_iteration()))
            del cb
        del X_df, p_fit, p_es, p_va
        gc.collect()

    best_auc, best_depth = -1.0, 3
    for depth, vals in grid_scores.items():
        mean_auc = float(np.mean([v[0] for v in vals]))
        its = [v[1] for v in vals]
        print(f"  depth={depth}, best_its={its} -> F0/F4 Mean AUC={mean_auc:.6f}", flush=True)
        if mean_auc > best_auc:
            best_auc, best_depth = mean_auc, depth
    return best_depth


def run_d1_catboost_5fold(ctx: dict, keys: dict, fe_flags: dict, depth: int, task_type: str, eval_metric: str):
    n_train, n_test, n_total = ctx["n_train"], ctx["n_test"], ctx["n_total"]
    y_all = ctx["y_all"]
    cat_feats = list(eng.CATEGORICAL_COLS)
    seeds = (7, 42, 2026)

    oof_z = np.zeros(n_train, dtype=np.float64)
    test_z = np.zeros(n_test, dtype=np.float64)
    t0 = time.time()
    n_cols = 0

    for sd in seeds:
        oof_s = np.zeros(n_train, dtype=np.float64)
        test_s = np.zeros(n_test, dtype=np.float64)
        for fold, (tr_i, va_i) in enumerate(ctx["cv_splits"]):
            X_df = prepare_catboost_df(tf.build_tree_design_df(ctx["raw_df"], keys, y_all, tr_i, fold=fold, seed=sd, **fe_flags))
            n_cols = X_df.shape[1]
            es_skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=sd + fold)
            fit_rel, es_rel = next(es_skf.split(np.zeros(len(tr_i)), y_all[tr_i]))

            p_fit = Pool(X_df.iloc[tr_i[fit_rel]], y_all[tr_i[fit_rel]], cat_features=cat_feats)
            p_es = Pool(X_df.iloc[tr_i[es_rel]], y_all[tr_i[es_rel]], cat_features=cat_feats)
            p_va = Pool(X_df.iloc[va_i], cat_features=cat_feats)
            p_te = Pool(X_df.iloc[n_train:n_total], cat_features=cat_feats)

            cb = CatBoostClassifier(
                iterations=4000, depth=depth, learning_rate=0.03, l2_leaf_reg=10.0,
                random_strength=1.5, eval_metric=eval_metric, metric_period=25,
                one_hot_max_size=16, task_type=task_type, random_seed=sd + fold, verbose=0, allow_writing_files=False,
            )
            cb.fit(p_fit, eval_set=p_es, early_stopping_rounds=150, verbose=False)
            oof_s[va_i] = cb.predict(p_va, prediction_type="RawFormulaVal")
            test_s += cb.predict(p_te, prediction_type="RawFormulaVal") / len(ctx["cv_splits"])
            del X_df, p_fit, p_es, p_va, p_te, cb
            gc.collect()
        print(f"  D1_CatBoost_Sym seed {sd}: OOF AUC={roc_auc_score(y_all, oof_s):.6f} ({time.time()-t0:.1f}s)", flush=True)
        oof_z += oof_s / len(seeds)
        test_z += test_s / len(seeds)

    eng.evaluate_and_save(
        "D1_CatBoost_Sym_3Seed", oof_z, test_z, ctx,
        meta={"depth": depth, "task_type": task_type, "eval_metric": eval_metric, "seeds": list(seeds), "n_cols": n_cols, **fe_flags},
    )


def run_d2_catboost_glm_offset(ctx: dict, keys: dict, margins: dict, fe_flags: dict, task_type: str, eval_metric: str):
    n_train, n_test, n_total = ctx["n_train"], ctx["n_test"], ctx["n_total"]
    y_all = ctx["y_all"]
    cat_feats = list(eng.CATEGORICAL_COLS)

    # Fold 0 + Fold 4 screening
    grid_scores = {}
    glm_f04_aucs = []
    print("\n=== D2 CatBoost GLM-Offset Fold 0 + Fold 4 Screening (mean-preserving eta_off x depth) ===")

    for fold in (0, 4):
        tr_i, va_i = ctx["cv_splits"][fold]
        X_df = prepare_catboost_df(tf.build_tree_design_df(ctx["raw_df"], keys, y_all, tr_i, fold=fold, seed=42, **fe_flags))
        es_skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42 + fold)
        fit_rel, es_rel = next(es_skf.split(np.zeros(len(tr_i)), y_all[tr_i]))
        m_tr, m_va = margins[f"margin_tr_f{fold}"], margins[f"margin_va_f{fold}"]
        glm_f04_aucs.append(float(roc_auc_score(y_all[va_i], m_va)))
        mu_m = float(m_tr.mean())

        for eta_off in (0.90, 1.0):
            bm_tr = scale_margin(m_tr, mu_m, eta_off)
            bm_va = scale_margin(m_va, mu_m, eta_off)
            p_fit = Pool(X_df.iloc[tr_i[fit_rel]], y_all[tr_i[fit_rel]], cat_features=cat_feats, baseline=bm_tr[fit_rel])
            p_es = Pool(X_df.iloc[tr_i[es_rel]], y_all[tr_i[es_rel]], cat_features=cat_feats, baseline=bm_tr[es_rel])
            p_va = Pool(X_df.iloc[va_i], cat_features=cat_feats, baseline=bm_va)
            for depth in (2, 3, 4):
                cb = CatBoostClassifier(
                    iterations=3000, depth=depth, learning_rate=0.025, l2_leaf_reg=15.0,
                    eval_metric=eval_metric, metric_period=25, one_hot_max_size=16, task_type=task_type,
                    random_seed=42 + fold, verbose=0, allow_writing_files=False,
                )
                cb.fit(p_fit, eval_set=p_es, early_stopping_rounds=150, verbose=False)
                # CatBoost prediction_type="RawFormulaVal" ALREADY includes baseline
                z_va = cb.predict(p_va, prediction_type="RawFormulaVal")
                auc = float(roc_auc_score(y_all[va_i], z_va))
                grid_scores.setdefault((eta_off, depth), []).append((auc, cb.get_best_iteration()))
                del cb
            del p_fit, p_es, p_va
        del X_df
        gc.collect()

    glm_f04_mean = float(np.mean(glm_f04_aucs))
    best_auc, best_cfg = -1.0, (1.0, 2)
    for (eta_off, depth), vals in grid_scores.items():
        mean_auc = float(np.mean([v[0] for v in vals]))
        its = [v[1] for v in vals]
        print(f"  eta_off={eta_off}, depth={depth}, best_its={its} -> F0/F4 Mean AUC={mean_auc:.6f} (vs GLM {glm_f04_mean:.6f})", flush=True)
        if mean_auc > best_auc:
            best_auc, best_cfg = mean_auc, (eta_off, depth)

    eta_off, depth = best_cfg
    if best_auc <= glm_f04_mean:
        print(f"  [REJECT D2] F0/F4 Mean AUC ({best_auc:.6f}) did not improve over standalone GLM margin ({glm_f04_mean:.6f}). Skipping 5-fold.")
        return

    seeds = (7, 42, 101, 777, 2026) if task_type == "GPU" else (7, 42, 2026)
    exp_name = f"D2_CatBoost_GLMBoost_{len(seeds)}Seed"
    oof_z = np.zeros(n_train, dtype=np.float64)
    test_z = np.zeros(n_test, dtype=np.float64)
    t0 = time.time()

    for sd in seeds:
        oof_s = np.zeros(n_train, dtype=np.float64)
        test_s = np.zeros(n_test, dtype=np.float64)
        for fold, (tr_i, va_i) in enumerate(ctx["cv_splits"]):
            X_df = prepare_catboost_df(tf.build_tree_design_df(ctx["raw_df"], keys, y_all, tr_i, fold=fold, seed=sd, **fe_flags))
            es_skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=sd + fold)
            fit_rel, es_rel = next(es_skf.split(np.zeros(len(tr_i)), y_all[tr_i]))
            m_tr = margins[f"margin_tr_f{fold}"]
            m_va = margins[f"margin_va_f{fold}"]
            m_te = margins[f"margin_te_f{fold}"]
            mu_m = float(m_tr.mean())
            bm_tr = scale_margin(m_tr, mu_m, eta_off)
            bm_va = scale_margin(m_va, mu_m, eta_off)
            bm_te = scale_margin(m_te, mu_m, eta_off)

            p_fit = Pool(X_df.iloc[tr_i[fit_rel]], y_all[tr_i[fit_rel]], cat_features=cat_feats, baseline=bm_tr[fit_rel])
            p_es = Pool(X_df.iloc[tr_i[es_rel]], y_all[tr_i[es_rel]], cat_features=cat_feats, baseline=bm_tr[es_rel])
            p_va = Pool(X_df.iloc[va_i], cat_features=cat_feats, baseline=bm_va)
            p_te = Pool(X_df.iloc[n_train:n_total], cat_features=cat_feats, baseline=bm_te)

            cb = CatBoostClassifier(
                iterations=3000, depth=depth, learning_rate=0.025, l2_leaf_reg=15.0,
                eval_metric=eval_metric, metric_period=25, one_hot_max_size=16, task_type=task_type,
                random_seed=sd + fold, verbose=0, allow_writing_files=False,
            )
            cb.fit(p_fit, eval_set=p_es, early_stopping_rounds=150, verbose=False)
            oof_s[va_i] = cb.predict(p_va, prediction_type="RawFormulaVal")
            test_s += cb.predict(p_te, prediction_type="RawFormulaVal") / len(ctx["cv_splits"])
            del X_df, p_fit, p_es, p_va, p_te, cb
            gc.collect()
        print(f"  {exp_name} seed {sd}: OOF AUC={roc_auc_score(y_all, oof_s):.6f} ({time.time()-t0:.1f}s)", flush=True)
        oof_z += oof_s / len(seeds)
        test_z += test_s / len(seeds)

    eng.evaluate_and_save(
        exp_name, oof_z, test_z, ctx,
        meta={"eta_off": eta_off, "depth": depth, "task_type": task_type, "eval_metric": eval_metric, "seeds": list(seeds), "mean_preserving": True, **fe_flags},
    )


def run_d3_histgbdt(ctx: dict, keys: dict, fe_flags: dict):
    """Fast shallow HistGradientBoostingClassifier with native categoricals and V3 multi-res features."""
    print("\n=== D3: Shallow HistGradientBoostingClassifier (3-Seed 5-Fold, decision_function logits) ===")
    n_train, n_test, n_total = ctx["n_train"], ctx["n_test"], ctx["n_total"]
    y_all = ctx["y_all"]
    cat_cols = list(eng.CATEGORICAL_COLS)
    seeds = (7, 42, 2026)

    oof_z = np.zeros(n_train, dtype=np.float64)
    test_z = np.zeros(n_test, dtype=np.float64)
    t0 = time.time()

    for sd in seeds:
        oof_s = np.zeros(n_train, dtype=np.float64)
        test_s = np.zeros(n_test, dtype=np.float64)
        for fold, (tr_i, va_i) in enumerate(ctx["cv_splits"]):
            X_df = tf.build_tree_design_df(ctx["raw_df"], keys, y_all, tr_i, fold=fold, seed=sd, **fe_flags)
            hgb = HistGradientBoostingClassifier(
                max_iter=1500, learning_rate=0.03, max_leaf_nodes=4, max_depth=2,
                min_samples_leaf=80, l2_regularization=5.0, early_stopping=True,
                validation_fraction=0.1, n_iter_no_change=50, categorical_features=cat_cols,
                random_state=sd + fold,
            )
            hgb.fit(X_df.iloc[tr_i], y_all[tr_i])
            oof_s[va_i] = hgb.decision_function(X_df.iloc[va_i])
            test_s += hgb.decision_function(X_df.iloc[n_train:n_total]) / len(ctx["cv_splits"])
            del X_df, hgb
            gc.collect()
        print(f"  D3_HistGBDT seed {sd}: OOF AUC={roc_auc_score(y_all, oof_s):.6f} ({time.time()-t0:.1f}s)", flush=True)
        oof_z += oof_s / len(seeds)
        test_z += test_s / len(seeds)

    eng.evaluate_and_save("D3_HistGBDT_3Seed", oof_z, test_z, ctx, meta={"seeds": list(seeds), "output": "decision_function_logits", **fe_flags})


if __name__ == "__main__":
    task_type, eval_metric = get_cat_config()
    print(f"CatBoost config: task_type={task_type}, eval_metric={eval_metric}")
    ctx = eng.load_competition_data(load_v1_oof=True)
    keys = eng.build_key_bank(ctx["raw_df"])
    fe_flags = json.loads((eng.CKPT_DIR / "winning_tree_fe_flags.json").read_text(encoding="utf-8"))
    print("Using winning Tree FE flags:", fe_flags)

    best_depth = screen_d1_catboost(ctx, keys, fe_flags, task_type=task_type, eval_metric=eval_metric)
    run_d1_catboost_5fold(ctx, keys, fe_flags, depth=best_depth, task_type=task_type, eval_metric=eval_metric)

    margins = np.load(eng.CKPT_DIR / "clean_glm_margins_5fold.npz")
    run_d2_catboost_glm_offset(ctx, keys, margins, fe_flags, task_type=task_type, eval_metric=eval_metric)

    run_d3_histgbdt(ctx, keys, fe_flags)
