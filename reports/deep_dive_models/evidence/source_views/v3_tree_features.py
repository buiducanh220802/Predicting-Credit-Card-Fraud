"""Shared leakage-free multi-resolution tree feature builder for Tracks B, C, D."""

from __future__ import annotations

import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v3_engine as eng

FOUR_SKEWED_2DEC = ("amount_usd", "account_balance_usd", "hours_since_last_txn", "distance_from_home_km")
THREE_BIN_FREQ_COLS = ("amount_usd", "account_balance_usd", "distance_from_home_km")


def build_tree_design_df(
    raw_df: pd.DataFrame,
    keys: dict,
    y_all: np.ndarray,
    fit_rows: np.ndarray,
    fold: int,
    seed: int = 42,
    use_lead2: bool = True,
    use_cents: bool = True,
    use_bool6bit: bool = True,
) -> pd.DataFrame:
    """
    Build leakage-free multi-resolution tree DataFrame across all 999,944 rows
    with all statistics and Bayesian TEs computed strictly from fit_rows.
    """
    fit_labels = y_all[fit_rows]
    n_fit = len(fit_rows)

    # Stratified 5-fold inner split for exact-value keys (matches V1 / E5.1e)
    inner_ids = np.full(n_fit, -1, dtype=np.int8)
    in_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed + fold)
    for inner, (_, inner_held) in enumerate(in_skf.split(np.zeros(n_fit), fit_labels)):
        inner_ids[inner_held] = inner

    cols: dict[str, np.ndarray] = {}

    # 1. V1 Base Multi-Resolution TEs (int, dec with independent permutations; exact with stratified inner_ids)
    seed_off = (seed % 1000) * 50000
    for i, col in enumerate(eng.CONTINUOUS_COLS):
        cols[f"int_{col}"] = eng.encode_bayesian_m_estimate(
            keys[("int", col)],
            fit_rows,
            fit_labels,
            eng.get_dot_inner_permutation(n_fit, seed_off + 1000 * fold + 10 * i),
            100.0,
        )
        cols[f"dec_{col}"] = eng.encode_bayesian_m_estimate(
            keys[("dec", col)],
            fit_rows,
            fit_labels,
            eng.get_dot_inner_permutation(n_fit, seed_off + 1000 * fold + 10 * i + 1),
            100.0,
        )

    for col in raw_df.columns:
        cols[f"exact_{col}"] = eng.encode_bayesian_m_estimate(
            keys[("exact", col)],
            fit_rows,
            fit_labels,
            inner_ids,
            20.0,
        )

    # 2. E5.1e Category-relative mrs & amt (strictly fit on fit_rows)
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
    med_amt = np.array(
        [float(np.median(fit_amt[fit_mc == c])) if (fit_mc == c).any() else g_med for c in range(mc_card)],
        dtype=np.float64,
    )
    cols["amt_rel_mc"] = (amt_all / (med_amt[mc_codes] + 1.0)).astype(np.float32)

    # 3. E4.3 20-quantile bin frequencies (strictly fit on fit_rows)
    qs = np.linspace(0.0, 1.0, 21)[1:-1]
    n_f = float(n_fit)
    for col in THREE_BIN_FREQ_COLS:
        vals = raw_df[col].to_numpy(dtype=np.float32)
        edges = np.unique(np.quantile(vals[fit_rows], qs))
        b_fit = np.searchsorted(edges, vals[fit_rows], side="right")
        b_all = np.searchsorted(edges, vals, side="right")
        freq = np.bincount(b_fit, minlength=len(edges) + 1).astype(np.float32) / n_f
        cols[f"{col}_bin_freq"] = freq[b_all]

    # 4. V3 Surgical Additions
    if use_lead2:
        for j, col in enumerate(FOUR_SKEWED_2DEC):
            cols[f"lead2_{col}"] = eng.encode_bayesian_m_estimate(
                keys[("lead2", col)],
                fit_rows,
                fit_labels,
                eng.get_dot_inner_permutation(n_fit, seed_off + 20000 + 1000 * fold + 13 * j),
                50.0,
            )

    if use_cents:
        for col in FOUR_SKEWED_2DEC:
            # Cents remainder 0..99
            cols[f"cents_{col}"] = keys[("cent_rem", col)].astype(np.float32)

    if use_bool6bit:
        cols["te_bool_6bit"] = eng.encode_bayesian_m_estimate(
            keys[("inter", "bool_6bit")],
            fit_rows,
            fit_labels,
            eng.get_dot_inner_permutation(n_fit, seed_off + 30000 + 1000 * fold + 97),
            30.0,
        )

    fe_df = pd.DataFrame(cols, index=raw_df.index)
    design_df = pd.concat([raw_df, fe_df], axis=1)
    del fe_df, cols
    gc.collect()
    return design_df
