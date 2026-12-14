"""Step 6: Rigorous Nested Ensemble Construction, Parsimony Pruning & Statistical Validation."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v3_engine as eng


def load_v3_candidates(ctx: dict) -> dict[str, dict]:
    """Load and pre-flight verify all V3 checkpoint OOF/Test pairs."""
    n_train, n_test = ctx["n_train"], ctx["n_test"]
    y_all = ctx["y_all"]
    candidates = {}

    for meta_path in sorted(eng.CKPT_DIR.glob("*_meta.json")):
        exp_id = meta_path.stem.replace("_meta", "")
        if exp_id == "V3_Final_Ensemble":
            continue
        oof_path = eng.CKPT_DIR / f"{exp_id}_oof.npy"
        test_path = eng.CKPT_DIR / f"{exp_id}_test.npy"
        if not (oof_path.exists() and test_path.exists()):
            continue
        oof = np.load(oof_path).astype(np.float64).ravel()
        test = np.load(test_path).astype(np.float64).ravel()

        assert oof.shape == (n_train,) and test.shape == (n_test,)
        assert np.isfinite(oof).all() and np.isfinite(test).all()

        oof_p = eng.to_prob(oof)
        test_p = eng.to_prob(test)
        oof_z = eng.to_logit(oof)
        test_z = eng.to_logit(test)

        drift = float(abs(test_p.mean() - oof_p.mean()))
        spread = float(test_z.std() / max(oof_z.std(), 1e-9))
        auc = float(roc_auc_score(y_all, oof_z))

        ok = drift < 0.005 and (0.90 <= spread <= 1.10)
        print(f"  Candidate {exp_id:24s}: AUC={auc:.7f} | drift={drift:.5f} | spread={spread:.4f} | hygiene={'PASS' if ok else 'FAIL'}")
        if ok:
            candidates[exp_id] = {
                "oof_z": oof_z,
                "test_z": test_z,
                "oof_p": oof_p,
                "test_p": test_p,
                "oof_r": rankdata(oof_z) / n_train,
                "test_r": rankdata(test_z) / n_test,
                "oof_g": stats.norm.ppf(np.clip(rankdata(oof_z) / (n_train + 1.0), 1e-6, 1.0 - 1e-6)),
                "test_g": stats.norm.ppf(np.clip(rankdata(test_z) / (n_test + 1.0), 1e-6, 1.0 - 1e-6)),
                "auc": auc,
                "spread": spread,
                "drift": drift,
            }
    return candidates


def hill_climb_ranks(R: np.ndarray, y_part: np.ndarray, max_steps: int = 100, tol: float = 1e-6) -> np.ndarray:
    scores = [roc_auc_score(y_part, R[:, j]) for j in range(R.shape[1])]
    counts = np.zeros(R.shape[1], dtype=int)
    best_j = int(np.argmax(scores))
    counts[best_j] = 1
    blend = R[:, best_j].copy()
    best = scores[best_j]
    for _ in range(max_steps):
        total = int(counts.sum())
        trial = [roc_auc_score(y_part, (blend * total + R[:, j]) / (total + 1)) for j in range(R.shape[1])]
        j = int(np.argmax(trial))
        if trial[j] - best < tol:
            break
        counts[j] += 1
        blend = (blend * total + R[:, j]) / (total + 1)
        best = trial[j]
    return counts / counts.sum()


def fit_simplex_logit_weights(Z: np.ndarray, y_part: np.ndarray) -> np.ndarray:
    """Convex non-negative simplex weights minimizing binary log-loss over standardized logits (exact analytical grad)."""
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
        g_a = float(u @ diff)
        g_b = float(np.sum(diff))
        return loss, np.concatenate([g_w, [g_a, g_b]])

    x0 = np.concatenate([np.full(k, 1.0 / k), [1.5, float(logit(y_part.mean()))]])
    bounds = [(0.0, 1.0)] * k + [(0.1, 10.0), (-10.0, 0.0)]
    cons = {"type": "eq", "fun": lambda p: np.sum(p[:k]) - 1.0, "jac": lambda p: np.concatenate([np.ones(k), [0.0, 0.0]])}
    res = minimize(loss_and_grad, x0, jac=True, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 200, "ftol": 1e-8})
    w = np.maximum(res.x[:k], 0.0)
    return w / np.sum(w)


def nested_eval(
    names: list[str],
    cands: dict[str, dict],
    y_all: np.ndarray,
    fold_vec: np.ndarray,
    method: str,
    C_lr: float = 0.05,
) -> tuple[float, np.ndarray, np.ndarray, list[float], np.ndarray]:
    """Strictly nested 5-fold evaluation of an ensemble method."""
    n_train = len(y_all)
    n_test = len(cands[names[0]]["test_z"])
    R_oof = np.column_stack([cands[n]["oof_r"] for n in names])
    R_test = np.column_stack([cands[n]["test_r"] for n in names])
    Z_oof = np.column_stack([cands[n]["oof_z"] for n in names])
    Z_test = np.column_stack([cands[n]["test_z"] for n in names])
    G_oof = np.column_stack([cands[n]["oof_g"] for n in names])
    G_test = np.column_stack([cands[n]["test_g"] for n in names])

    out_oof = np.zeros(n_train, dtype=np.float64)
    out_test = np.zeros(n_test, dtype=np.float64)
    fold_weights = []

    for f in range(5):
        tr, va = fold_vec != f, fold_vec == f
        if method == "equal_rank":
            w = np.full(len(names), 1.0 / len(names))
            out_oof[va] = R_oof[va] @ w
            out_test += (R_test @ w) / 5.0
        elif method == "equal_stdlogit":
            w = np.full(len(names), 1.0 / len(names))
            mu, sd = Z_oof[tr].mean(0), np.maximum(Z_oof[tr].std(0), 1e-6)
            out_oof[va] = ((Z_oof[va] - mu) / sd) @ w
            out_test += (((Z_test - mu) / sd) @ w) / 5.0
        elif method == "equal_gaussrank":
            w = np.full(len(names), 1.0 / len(names))
            out_oof[va] = G_oof[va] @ w
            out_test += (G_test @ w) / 5.0
        elif method == "hc_rank":
            w = hill_climb_ranks(R_oof[tr], y_all[tr], max_steps=100, tol=1e-7)
            out_oof[va] = R_oof[va] @ w
            out_test += (R_test @ w) / 5.0
        elif method == "hc_stdlogit":
            mu, sd = Z_oof[tr].mean(0), np.maximum(Z_oof[tr].std(0), 1e-6)
            w = hill_climb_ranks((Z_oof[tr] - mu) / sd, y_all[tr], max_steps=100, tol=1e-7)
            out_oof[va] = ((Z_oof[va] - mu) / sd) @ w
            out_test += (((Z_test - mu) / sd) @ w) / 5.0
        elif method == "hc_gaussrank":
            w = hill_climb_ranks(G_oof[tr], y_all[tr], max_steps=100, tol=1e-7)
            out_oof[va] = G_oof[va] @ w
            out_test += (G_test @ w) / 5.0
        elif method == "simplex_stdlogit":
            w = fit_simplex_logit_weights(Z_oof[tr], y_all[tr])
            mu, sd = Z_oof[tr].mean(0), np.maximum(Z_oof[tr].std(0), 1e-6)
            out_oof[va] = ((Z_oof[va] - mu) / sd) @ w
            out_test += (((Z_test - mu) / sd) @ w) / 5.0
        elif method == "lr_stdlogit":
            sc = StandardScaler()
            Xtr = sc.fit_transform(Z_oof[tr])
            Xva = sc.transform(Z_oof[va])
            Xte = sc.transform(Z_test)
            clf = LogisticRegression(C=C_lr, max_iter=1000)
            clf.fit(Xtr, y_all[tr])
            out_oof[va] = clf.decision_function(Xva)
            out_test += clf.decision_function(Xte) / 5.0
            w = clf.coef_[0] / max(np.sum(np.abs(clf.coef_[0])), 1e-9)
        else:
            raise ValueError(method)
        fold_weights.append(w)

    pooled = float(roc_auc_score(y_all, out_oof))
    f_aucs = [float(roc_auc_score(y_all[fold_vec == f], out_oof[fold_vec == f])) for f in range(5)]
    mean_w = np.mean(fold_weights, axis=0)
    return pooled, out_oof, out_test, f_aucs, mean_w


def paired_bootstrap_ci(y_true: np.ndarray, p_new: np.ndarray, p_ref: np.ndarray, n_boot: int = 1000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y_true == 1)
    neg = np.flatnonzero(y_true == 0)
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


def platt_calibrate_logits(win_oof: np.ndarray, win_test: np.ndarray, y_all: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Monotonic 1D Platt calibrator returning calibrated log-odds (avoids probability clipping in to_logit)."""
    cal = LogisticRegression(C=10.0, max_iter=1000)
    cal.fit(win_oof.reshape(-1, 1), y_all)
    coef = float(cal.coef_[0, 0])
    intercept = float(cal.intercept_[0])
    assert coef > 0.0, f"Platt slope must be positive, got {coef}"
    cal_oof_logit = coef * win_oof + intercept
    cal_test_logit = coef * win_test + intercept
    assert abs(roc_auc_score(y_all, cal_oof_logit) - roc_auc_score(y_all, win_oof)) < 1e-12
    return cal_oof_logit, cal_test_logit, coef, intercept


if __name__ == "__main__":
    ctx = eng.load_competition_data(load_v1_oof=True)
    y_all = ctx["y_all"]
    fold_vec = ctx["fold_assignments"]
    n_train = ctx["n_train"]

    print("=== Step 6.1: Pre-Flight Hygiene Audit of All V3 Candidates ===")
    cands = load_v3_candidates(ctx)
    all_names = sorted(cands.keys())

    # Select strongest non-redundant representative per model family/topology (and check full pool vs pruned)
    print("\n=== Step 6.2: Candidate Ranking & Correlation Structure ===")
    sorted_names = sorted(all_names, key=lambda k: cands[k]["auc"], reverse=True)
    for n in sorted_names:
        print(f"  {n:26s} | OOF AUC = {cands[n]['auc']:.7f}")

    pref_families = [
        "A3_GLM_Bag5",
        "A4_GLM_Lead2Slim_Bag5",
        "B2_LGB_Leaves3_5Seed",
        "B3_LGB_Depth2_5Seed",
        "B5_LGB_GLMBoost_3Seed",
        "B6_LGB_GLMBoost_5Seed",
        "C0_XGB_Leaves3_5Seed",
        "C1_XGB_Lossguide_5Seed",
        "C2_XGB_GLMBoost_5Seed",
        "D1_CatBoost_Sym_3Seed",
        "D2_CatBoost_GLMBoost_5Seed",
        "D2_CatBoost_GLMBoost_3Seed",
        "D3_HistGBDT_3Seed",
    ]
    pool_names = [n for n in pref_families if n in cands]
    print("\nDiverse Family Pool:", pool_names)

    # Print Spearman Rank Correlation Matrix of the Diverse Family Pool
    rk_df = pd.DataFrame({n: cands[n]["oof_r"] for n in pool_names})
    corr_mat = rk_df.corr()
    print("\n=== Spearman Rank Correlation Matrix ===")
    print(corr_mat.round(4).to_string())

    print("\n=== Step 6.3: Nested 5-Fold Ensemble Method Comparison (Full Pool) ===")
    methods = [
        ("equal_rank", 0.0),
        ("equal_stdlogit", 0.0),
        ("equal_gaussrank", 0.0),
        ("hc_rank", 0.0),
        ("hc_stdlogit", 0.0),
        ("hc_gaussrank", 0.0),
        ("simplex_stdlogit", 0.0),
        ("lr_stdlogit", 0.01),
        ("lr_stdlogit", 0.05),
        ("lr_stdlogit", 0.20),
    ]
    best_m, best_auc, best_res = None, -1.0, None
    for m, c_lr in methods:
        label = f"{m}(C={c_lr})" if m == "lr_stdlogit" else m
        auc, oof_e, test_e, f_aucs, mw = nested_eval(pool_names, cands, y_all, fold_vec, m, C_lr=c_lr)
        print(f"  {label:24s} | Nested OOF AUC={auc:.7f} | Folds={[round(x, 5) for x in f_aucs]}")
        if auc > best_auc:
            best_auc, best_m, best_res = auc, (m, c_lr, label), (oof_e, test_e, f_aucs, mw)

    # Parsimony Leave-One-Out Pruning on the best nested method
    print(f"\n=== Step 6.4: Parsimony Leave-One-Out Pruning (Starting from {best_m[2]} = {best_auc:.7f}) ===")
    active = list(pool_names)
    cur_auc = best_auc
    while len(active) > 3:
        loo_results = []
        for rem in active:
            sub = [n for n in active if n != rem]
            auc_sub, _, _, f_sub, _ = nested_eval(sub, cands, y_all, fold_vec, best_m[0], C_lr=best_m[1])
            loo_results.append((auc_sub - cur_auc, auc_sub, rem))
        loo_results.sort(reverse=True)
        best_drop_delta, new_auc, drop_name = loo_results[0]
        # Prune if removing does not hurt (> -0.000003)
        if best_drop_delta >= -3e-6:
            print(f"  [PRUNE] Dropping {drop_name:24s} -> Nested AUC becomes {new_auc:.7f} (delta={best_drop_delta:+.7f})", flush=True)
            active.remove(drop_name)
            cur_auc = new_auc
        else:
            print("  [STOP PRUNING] Every remaining member adds > +0.000003 Nested OOF AUC:", flush=True)
            for d_auc, a_sub, r_name in loo_results:
                print(f"    Removing {r_name:24s} changes AUC by {d_auc:+.7f}", flush=True)
            break

    print("\nFinal Selected V3 Ensemble Members:", active)
    # Re-evaluate all methods on final pruned active set!
    final_records = {}
    pruned_methods = [
        ("equal_rank", 0.0),
        ("equal_stdlogit", 0.0),
        ("equal_gaussrank", 0.0),
        ("hc_rank", 0.0),
        ("hc_stdlogit", 0.0),
        ("hc_gaussrank", 0.0),
        ("simplex_stdlogit", 0.0),
        ("lr_stdlogit", 0.05),
        ("lr_stdlogit", 0.20),
    ]
    for m, c_lr in pruned_methods:
        label = f"{m}(C={c_lr})" if m == "lr_stdlogit" else m
        auc, oof_e, test_e, f_aucs, mw = nested_eval(active, cands, y_all, fold_vec, m, C_lr=c_lr)
        final_records[label] = (auc, oof_e, test_e, f_aucs, mw, m, c_lr)
        print(f"  Pruned {label:22s} | Nested OOF AUC={auc:.7f} | Weights={dict(zip(active, [round(float(x), 4) for x in mw]))}")

    win_label = max(final_records, key=lambda k: final_records[k][0])
    win_auc, win_oof, win_test, win_folds, win_w, win_m, win_c = final_records[win_label]

    # Calibrate winning score strictly monotonically onto calibrated log-odds
    cal_oof_logit, cal_test_logit, cal_coef, cal_intercept = platt_calibrate_logits(win_oof, win_test, y_all)
    cal_oof_p, cal_test_p = expit(cal_oof_logit), expit(cal_test_logit)
    cal_auc = float(roc_auc_score(y_all, cal_oof_logit))
    print(f"\n[Platt Logit Calibration] coef={cal_coef:.4f}, intercept={cal_intercept:.4f} | mean_oof_p={cal_oof_p.mean():.5f} | mean_test_p={cal_test_p.mean():.5f} | AUC diff={cal_auc - win_auc:+.2e}")

    # Secondary Meta-Split Check (seed=7)
    skf7 = StratifiedKFold(n_splits=5, shuffle=True, random_state=7)
    fold7 = np.zeros(n_train, dtype=np.int8)
    for k, (_, va) in enumerate(skf7.split(np.zeros(n_train), y_all)):
        fold7[va] = k
    auc_seed7, _, _, f_seed7, _ = nested_eval(active, cands, y_all, fold7, win_m, C_lr=win_c)
    print(f"[Secondary Split Check seed=7] Nested OOF AUC = {auc_seed7:.7f} (diff vs seed=42: {auc_seed7 - win_auc:+.7f})")

    # Paired comparisons & 1,000-resample Bootstrap vs Frozen V1
    v1_ens_oof = ctx["v1_oofs"]["V1_ENS"]
    v1_folds = [float(roc_auc_score(y_all[fold_vec == f], v1_ens_oof[fold_vec == f])) for f in range(5)]
    f_deltas = np.array(win_folds) - np.array(v1_folds)
    t_stat, p_ttest = stats.ttest_rel(win_folds, v1_folds)

    print("\n=== Step 6.5: Statistical Proof vs Frozen V1 Ensemble (0.9508989) ===")
    print(f"  V3_Final ({win_label}) Pooled OOF AUC: {cal_auc:.7f}")
    print(f"  Frozen V1 Ensemble Pooled OOF AUC:      {roc_auc_score(y_all, v1_ens_oof):.7f}")
    print(f"  Delta OOF AUC:                          {cal_auc - roc_auc_score(y_all, v1_ens_oof):+.7f}")
    print(f"  Per-Fold Deltas:                        {[round(float(x), 7) for x in f_deltas]} ({int((f_deltas>0).sum())}/5 folds won, paired-t p={p_ttest:.5f})")

    boot = paired_bootstrap_ci(y_all, cal_oof_logit, v1_ens_oof, n_boot=1000, seed=42)
    print(f"  Paired Stratified Bootstrap (1000x):    mean={boot['mean_delta']:+.7f}, 95% CI=[{boot['ci_low']:+.7f}, {boot['ci_high']:+.7f}], p={boot['p_value']:.4f}, win_rate={boot['win_rate']:.1%}")

    # Hard-fraud rescue forensics
    rk_v1 = rankdata(v1_ens_oof) / n_train
    rk_v3 = rankdata(cal_oof_logit) / n_train
    fraud_mask = y_all == 1
    hard_v1 = fraud_mask & (rk_v1 < 0.85)
    print(f"  Hard frauds outside V1 Top-15%: {hard_v1.sum():,} | V3 rescues into Top-15%: {((rk_v3[hard_v1] >= 0.85).mean()*100):.2f}%")

    # Save calibrated logit V3_Final_Ensemble checkpoint & summary JSON
    eng.evaluate_and_save(
        "V3_Final_Ensemble", cal_oof_logit, cal_test_logit, ctx,
        meta={
            "method": win_label,
            "members": active,
            "mean_weights": {n: float(w) for n, w in zip(active, win_w)},
            "platt_coef": cal_coef,
            "platt_intercept": cal_intercept,
            "seed7_nested_auc": auc_seed7,
            "bootstrap_1000": boot,
            "per_fold_deltas_vs_v1": [float(x) for x in f_deltas],
            "paired_ttest_p": float(p_ttest),
        },
    )
    summary = {
        "winning_method": win_label,
        "final_oof_auc": cal_auc,
        "v1_ens_oof_auc": float(roc_auc_score(y_all, v1_ens_oof)),
        "delta_vs_v1": float(cal_auc - roc_auc_score(y_all, v1_ens_oof)),
        "seed7_nested_auc": auc_seed7,
        "members": active,
        "mean_weights": {n: float(w) for n, w in zip(active, win_w)},
        "platt_coef": cal_coef,
        "platt_intercept": cal_intercept,
        "win_folds": win_folds,
        "v1_folds": v1_folds,
        "bootstrap_1000": boot,
        "spearman_corr_matrix": corr_mat.to_dict(),
        "all_candidates": {k: {"auc": v["auc"], "spread": v["spread"], "drift": v["drift"]} for k, v in cands.items()},
    }
    (eng.V3_DIR / "final_ensemble_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
