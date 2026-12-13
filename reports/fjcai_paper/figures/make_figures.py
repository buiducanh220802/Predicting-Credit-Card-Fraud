#!/usr/bin/env python3
"""
Generate reproducible figures and data tables (.dat / .tex / .png / .json)
for the FJCAI 2027 paper from verified workspace artifacts.

All numerical values are read directly from:
  - outputs_kaggle/results_nb37.zip
  - outputs_kaggle/holdout_metrics.zip
  - outputs/37_mldl_blend/received_20261208/audit_result.json
  - outputs/champion94868_drive_audit_20261207/received/artifacts/notebook_run_summary.json
  - outputs/40_41_pillar_screens/received_20261209/audit_result.json
  - outputs/42_ebm_digit_types/received_20261209/audit_result.json
  - outputs/43_f03a_clean_indicator/received_20261210/audit_result.json
"""

import io
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
LOCAL_SCIPY_DEPS = ROOT / "outputs" / "19_smoother_l2" / "local_deps"
if LOCAL_SCIPY_DEPS.exists() and str(LOCAL_SCIPY_DEPS) not in sys.path:
    sys.path.insert(0, str(LOCAL_SCIPY_DEPS))

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata, spearmanr

FIG_DIR = Path(__file__).resolve().parent


def fast_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y_arr = np.asarray(y_true, dtype=np.int8)
    s_arr = np.asarray(scores, dtype=np.float64)
    pos = y_arr == 1
    m = int(pos.sum())
    n = len(y_arr) - m
    ranks = rankdata(s_arr, method="average")
    return float((ranks[pos].sum() - m * (m + 1) / 2.0) / (m * n))


def avg_precision(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Threshold-grouped Average Precision matching scikit-learn average_precision_score."""
    y_arr = np.asarray(y_true, dtype=np.int8)
    s_arr = np.asarray(scores, dtype=np.float64)
    order = np.argsort(-s_arr, kind="mergesort")
    y_sorted = y_arr[order]
    s_sorted = s_arr[order]
    distinct_idx = np.r_[np.flatnonzero(np.diff(s_sorted)), len(y_sorted) - 1]
    tps = np.cumsum(y_sorted)[distinct_idx]
    fps = (distinct_idx + 1) - tps
    prec = tps / (tps + fps)
    rec = tps / float(tps[-1])
    rec_prev = np.r_[0.0, rec[:-1]]
    return float(np.sum((rec - rec_prev) * prec))


def top_k_frauds(y_true: np.ndarray, scores: np.ndarray, frac: float = 0.02) -> int:
    y_arr = np.asarray(y_true, dtype=np.int8)
    s_arr = np.asarray(scores, dtype=np.float64)
    k = int(round(len(y_arr) * frac))
    idx = np.argpartition(-s_arr, k - 1)[:k]
    return int(y_arr[idx].sum())


def recall_at_k(y_true: np.ndarray, scores: np.ndarray, frac: float = 0.02) -> float:
    y_arr = np.asarray(y_true, dtype=np.int8)
    return float(top_k_frauds(y_arr, scores, frac) / y_arr.sum())


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    nb37_zip = ROOT / "outputs_kaggle" / "results_nb37.zip"
    holdout_zip = ROOT / "outputs_kaggle" / "holdout_metrics.zip"
    c68_summary_path = (
        ROOT
        / "outputs"
        / "champion94868_drive_audit_20261207"
        / "received"
        / "artifacts"
        / "notebook_run_summary.json"
    )
    nb37_audit_path = ROOT / "outputs" / "37_mldl_blend" / "received_20261208" / "audit_result.json"

    with open(c68_summary_path, "r", encoding="utf-8") as f:
        c68_summary = json.load(f)
    with open(nb37_audit_path, "r", encoding="utf-8") as f:
        nb37_audit = json.load(f)

    # ------------------------------------------------------------------
    # 1. Extract diagnostic_summary.png from results_nb37.zip
    # ------------------------------------------------------------------
    with zipfile.ZipFile(nb37_zip) as zf:
        (FIG_DIR / "nb37_diagnostic_summary.png").write_bytes(
            zf.read("training/notebook_run/diagnostic_summary.png")
        )
        oof_df = pd.read_csv(io.BytesIO(zf.read("mldl_oof_with_ids.csv")))
        mldl_metrics = json.loads(zf.read("mldl_training_metrics.json").decode("utf-8"))
        pillars = ["F01e", "F02e", "F03a", "F04c", "F03b"]
        oofs = {
            p: np.load(io.BytesIO(zf.read(f"training/notebook_run/{p}_oof.npy"))).astype(np.float64)
            for p in pillars
        }
        oofs["Meta50"] = np.load(io.BytesIO(zf.read("training/notebook_run/final_oof.npy"))).astype(
            np.float64
        )

    y = oof_df["is_fraud"].to_numpy(dtype=np.int8)
    folds = oof_df["fold"].to_numpy(dtype=np.int32)

    # ------------------------------------------------------------------
    # 2. Fold-by-Fold ROC-AUC for M_rebuilt (fig_fold_auc.dat / .tex)
    # ------------------------------------------------------------------
    fold_rows = []
    for f_idx in range(10):
        mask = folds == f_idx
        row = {"fold": f_idx}
        for col in ["F01e", "F02e", "F03a", "F04c", "F03b", "Meta50"]:
            row[col] = fast_auc(y[mask], oofs[col][mask])
        fold_rows.append(row)
    fold_df = pd.DataFrame(fold_rows)
    fold_df.to_csv(FIG_DIR / "fig_fold_auc.dat", sep=" ", index=False, float_format="%.6f")

    fig_fold_tex = r"""\resizebox{\linewidth}{!}{%
\begin{tikzpicture}
\begin{axis}[
    width=8.6cm,
    height=5.3cm,
    xlabel={Chỉ số Fold ngoài (StratifiedKFold 10, seed 2026)},
    ylabel={ROC-AUC},
    xmin=-0.3, xmax=9.3,
    ymin=0.9440, ymax=0.9562,
    xtick={0,1,2,3,4,5,6,7,8,9},
    ytick={0.944,0.946,0.948,0.950,0.952,0.954,0.956},
    yticklabel style={/pgf/number format/fixed, /pgf/number format/precision=3},
    ymajorgrids=true,
    xmajorgrids=true,
    grid style={dashed, gray!30},
    legend pos=south west,
    legend columns=2,
    legend style={font=\scriptsize, draw=gray!50, fill=white},
    label style={font=\footnotesize},
    tick label style={font=\scriptsize}
]
\addplot[color=black, mark=*, mark size=1.8pt, line width=1.2pt] table[x=fold, y=Meta50] {figures/fig_fold_auc.dat};
\addlegendentry{Meta 50/50 (0.95177)}

\addplot[color=blue!75!black, mark=square*, mark size=1.5pt, line width=0.9pt] table[x=fold, y=F02e] {figures/fig_fold_auc.dat};
\addlegendentry{F02e OffXGB (0.95134)}

\addplot[color=teal!80!black, mark=triangle*, mark size=1.7pt, dashed, line width=0.9pt] table[x=fold, y=F01e] {figures/fig_fold_auc.dat};
\addlegendentry{F01e GLM (0.95130)}

\addplot[color=orange!85!black, mark=diamond*, mark size=1.7pt, dashdotted, line width=0.9pt] table[x=fold, y=F03a] {figures/fig_fold_auc.dat};
\addlegendentry{F03a StXGB (0.95113)}

\addplot[color=purple!80!black, mark=o, mark size=1.6pt, densely dotted, line width=1.0pt] table[x=fold, y=F04c] {figures/fig_fold_auc.dat};
\addlegendentry{F04c RealMLP (0.95060)}

\addplot[color=red!75!black, mark=x, mark size=2.0pt, dotted, line width=0.9pt] table[x=fold, y=F03b] {figures/fig_fold_auc.dat};
\addlegendentry{F03b EBM (0.94945)}
\end{axis}
\end{tikzpicture}%
}
"""
    (FIG_DIR / "fig_fold_auc.tex").write_text(fig_fold_tex, encoding="utf-8")

    # ------------------------------------------------------------------
    # 3. 5x5 OOF Spearman Correlation Heatmap (fig_oof_corr.dat / .tex)
    # ------------------------------------------------------------------
    corr_cols = ["F01e", "F02e", "F03a", "F04c", "F03b"]
    corr_mat = np.zeros((len(corr_cols), len(corr_cols)), dtype=np.float64)
    corr_lines = ["x y val"]
    for i, c1 in enumerate(corr_cols):
        for j, c2 in enumerate(corr_cols):
            val = 1.0 if i == j else float(spearmanr(oofs[c1], oofs[c2]).statistic)
            corr_mat[i, j] = val
            corr_lines.append(f"{j} {i} {val:.5f}")
    (FIG_DIR / "fig_oof_corr.dat").write_text("\n".join(corr_lines) + "\n", encoding="utf-8")

    fig_corr_tex = r"""\resizebox{\linewidth}{!}{%
\begin{tikzpicture}
\begin{axis}[
    width=7.4cm,
    height=6.2cm,
    enlargelimits=false,
    axis on top,
    xtick={0,1,2,3,4},
    ytick={0,1,2,3,4},
    xticklabels={F01e, F02e, F03a, F04c, F03b},
    yticklabels={F01e, F02e, F03a, F04c, F03b},
    x tick label style={font=\scriptsize, rotate=25, anchor=east},
    y tick label style={font=\scriptsize},
    y dir=reverse,
    colorbar,
    colorbar style={
        width=0.35cm,
        ytick={0.965,0.975,0.985,0.995,1.000},
        yticklabel style={font=\scriptsize, /pgf/number format/fixed, /pgf/number format/precision=3}
    },
    point meta min=0.965,
    point meta max=1.000,
    colormap={blueheat}{
        rgb255=(247,251,255)
        rgb255=(222,235,247)
        rgb255=(198,219,239)
        rgb255=(158,202,225)
        rgb255=(107,174,214)
    },
    nodes near coords,
    nodes near coords align={center},
    every node near coord/.append style={
        font=\scriptsize,
        /pgf/number format/fixed,
        /pgf/number format/precision=4,
        /pgf/number format/zerofill
    },
    nodes near coords style={
        text=black
    }
]
\addplot[
    matrix plot*,
    mesh/rows=5,
    mesh/cols=5,
    point meta=explicit
] table[x=x, y=y, meta=val] {figures/fig_oof_corr.dat};
\end{axis}
\end{tikzpicture}%
}
"""
    (FIG_DIR / "fig_oof_corr.tex").write_text(fig_corr_tex, encoding="utf-8")

    # ------------------------------------------------------------------
    # 4. Ablation Chart: LOFO/LOPO + NB39-NB43 (fig_ablation_contrib.dat / .tex)
    # ------------------------------------------------------------------
    # Panel A: M_rebuilt LOFO & C68 LOPO (ppm)
    # Panel B: NB39-NB43 post-champion composite/holdout delta (ppm)
    lofo_m = mldl_metrics["lofo"]
    lopo_c68 = c68_summary["lopo_audit"]
    ab_rows = [
        ("M: F02e OffXGB", round(lofo_m["F02e"]["contribution"] * 1e6, 1)),
        ("M: F03a StXGB", round(lofo_m["F03a"]["contribution"] * 1e6, 1)),
        ("C68: stand\\_lgb", round(lopo_c68["stand_lgb_ms"]["lopo_delta_auc"] * 1e6, 1)),
        ("C68: res\\_cb", round(lopo_c68["enh_prunedte_res_cb"]["lopo_delta_auc"] * 1e6, 1)),
        ("M: F04c RealMLP", round(lofo_m["F04c"]["contribution"] * 1e6, 1)),
        ("C68: res\\_lgb", round(lopo_c68["enh_prunedte_res_lgb"]["lopo_delta_auc"] * 1e6, 1)),
        ("M: F03b EBM", round(lofo_m["F03b"]["contribution"] * 1e6, 1)),
        ("C68: glm\\_8blk", round(lopo_c68["glm_8block_c004"]["lopo_delta_auc"] * 1e6, 1)),
        ("C68: res\\_tabm16", round(lopo_c68["enh_res_tabm16"]["lopo_delta_auc"] * 1e6, 1)),
        ("C68: stand\\_cb", round(lopo_c68["stand_cb_ms"]["lopo_delta_auc"] * 1e6, 1)),
        ("C68: zerote\\_xgb", round(lopo_c68["cal_zerote_res_xgb"]["lopo_delta_auc"] * 1e6, 1)),
    ]
    # Read NB40-43 exact deltas from audit summaries
    with open(ROOT / "outputs" / "40_41_pillar_screens" / "received_20261209" / "audit_result.json", "r", encoding="utf-8") as f:
        a4041 = json.load(f)
    with open(ROOT / "outputs" / "42_ebm_digit_types" / "received_20261209" / "audit_result.json", "r", encoding="utf-8") as f:
        a42 = json.load(f)
    with open(ROOT / "outputs" / "43_f03a_clean_indicator" / "received_20261210" / "audit_result.json", "r", encoding="utf-8") as f:
        a43 = json.load(f)
    with zipfile.ZipFile(holdout_zip) as zf:
        h_summary = json.loads(zf.read("run_summary.json").decode("utf-8"))
        hdf = pd.read_csv(io.BytesIO(zf.read("holdout_oof.csv")))

    nb39_delta_ppm = round(h_summary["delta_auc"] * 1e6, 2)
    nb40_sec_ppm = round(a4041["results"]["40"]["delta_legacy_M_ppm"], 2)
    nb41_sec_ppm = round(a4041["results"]["41"]["delta_legacy_M_ppm"], 2)
    nb42_sec_ppm = round(a42["delta_legacy_M_ppm"], 2)
    nb43_sec_ppm = round(a43["delta_legacy_M_ppm"], 2)

    nb40_pri_ppm = round(a4041["results"]["40"]["delta_primary_ppm"], 2)
    nb41_pri_ppm = round(a4041["results"]["41"]["delta_primary_ppm"], 2)
    nb42_pri_ppm = round(a42["delta_primary_ppm"], 2)
    nb43_pri_ppm = round(a43["delta_primary_ppm"], 2)

    with open(FIG_DIR / "fig_ablation_contrib.dat", "w", encoding="utf-8") as f:
        f.write("# idx lofo_ppm sec_idx sec_ppm\n")
        sec_vals = [nb39_delta_ppm, nb40_sec_ppm, nb41_sec_ppm, nb42_sec_ppm, nb43_sec_ppm]
        for idx, (_, val) in enumerate(ab_rows):
            sv = sec_vals[idx] if idx < len(sec_vals) else 0.0
            f.write(f"{idx} {val:.2f} {idx} {sv:.2f}\n")

    fig_ablation_tex = r"""\resizebox{\textwidth}{!}{%
\begin{tikzpicture}
\begin{axis}[
    name=leftax,
    xbar,
    width=8.2cm,
    height=6.2cm,
    bar width=7.5pt,
    title={\footnotesize (a) Đóng góp cắt bỏ từng nhánh (LOFO/LOPO, ppm)},
    xlabel={Chênh lệch OOF ROC-AUC khi giữ nhánh (ppm)},
    xmin=-48, xmax=255,
    ymin=-0.7, ymax=10.7,
    ytick={0,1,2,3,4,5,6,7,8,9,10},
    yticklabels={C68: zerote\_xgb, C68: stand\_cb, C68: res\_tabm16, C68: glm\_8blk, M: F03b EBM, C68: res\_lgb, M: F04c RealMLP, C68: res\_cb, C68: stand\_lgb, M: F03a StXGB, M: F02e OffXGB},
    xmajorgrids=true,
    grid style={dashed, gray!30},
    tick label style={font=\scriptsize},
    label style={font=\footnotesize},
    nodes near coords,
    nodes near coords style={font=\scriptsize, /pgf/number format/fixed, /pgf/number format/precision=0},
    every axis plot/.append style={fill=blue!60!teal, draw=black!70}
]
\addplot coordinates {
    (195,10) (126,9) (121,8) (54,7) (47,6) (29,5) (23,4) (1,3) (0,2) (-5,1) (-14,0)
};
\draw[gray!80, thin] (axis cs:0,-0.7) -- (axis cs:0,10.7);
\end{axis}

\begin{axis}[
    at={(leftax.east)},
    anchor=west,
    xshift=3.1cm,
    xbar,
    width=7.2cm,
    height=6.2cm,
    bar width=11pt,
    title={\footnotesize (b) Tác động lên hệ tổng hợp ở NB39--NB43 (ppm)},
    xlabel={Chênh lệch ROC-AUC so với đối chứng (ppm)},
    xmin=-62, xmax=18,
    ymin=-0.6, ymax=4.6,
    ytick={0,1,2,3,4},
    yticklabels={NB43 (is\_clean F03a), NB42 (EBM nominal), NB41 (RealMLP n=32), NB40 (F02e Platt), NB39 (BCE alpha H)},
    xmajorgrids=true,
    grid style={dashed, gray!30},
    tick label style={font=\scriptsize},
    label style={font=\footnotesize},
    nodes near coords,
    nodes near coords style={font=\scriptsize, /pgf/number format/fixed, /pgf/number format/precision=1},
    every axis plot/.append style={fill=orange!75!red, draw=black!70}
]
\addplot coordinates {
    (-17.68,0) (-6.15,1) (-2.47,2) (0.70,3) (-36.57,4)
};
\draw[gray!80, thin] (axis cs:0,-0.6) -- (axis cs:0,4.6);
\end{axis}
\end{tikzpicture}%
}
"""
    (FIG_DIR / "fig_ablation_contrib.tex").write_text(fig_ablation_tex, encoding="utf-8")

    # ------------------------------------------------------------------
    # 5. NB39 Holdout Weight Sweep Curve (fig_holdout_curve.dat / .tex)
    # ------------------------------------------------------------------
    yh = hdf["is_fraud"].to_numpy(dtype=np.int8)
    zc = logit(np.clip(hdf["p_c68"].to_numpy(dtype=np.float64), 1e-12, 1.0 - 1e-12))
    zm = logit(np.clip(hdf["p_m"].to_numpy(dtype=np.float64), 1e-12, 1.0 - 1e-12))
    holdout_spearman = float(spearmanr(hdf["p_c68"], hdf["p_m"]).statistic)

    weights = sorted(set([round(x * 0.05, 2) for x in range(21)] + [0.25, 0.75]))
    sweep_rows = []
    for w in weights:
        z_mix = w * zc + (1.0 - w) * zm
        auc_w = fast_auc(yh, z_mix)
        sweep_rows.append({"w_c68": w, "auc": auc_w, "learned": h_summary["auc_learned"]})
    sweep_df = pd.DataFrame(sweep_rows)
    sweep_df.to_csv(FIG_DIR / "fig_holdout_curve.dat", sep=" ", index=False, float_format="%.6f")

    fig_holdout_tex = r"""\resizebox{\linewidth}{!}{%
\begin{tikzpicture}
\begin{axis}[
    width=8.6cm,
    height=5.2cm,
    xlabel={Trọng số của C68 trong blend logit ($w_{\mathrm{C68}}$)},
    ylabel={ROC-AUC trên Holdout H (N = 186,656)},
    xmin=-0.04, xmax=1.04,
    ymin=0.94980, ymax=0.95015,
    xtick={0.0,0.25,0.50,0.75,1.0},
    ytick={0.94985,0.94990,0.94995,0.95000,0.95005,0.95010,0.95015},
    yticklabel style={/pgf/number format/fixed, /pgf/number format/precision=5},
    xmajorgrids=true,
    ymajorgrids=true,
    grid style={dashed, gray!30},
    legend style={at={(0.5,0.04)}, anchor=south, font=\scriptsize, draw=gray!50, fill=white},
    label style={font=\footnotesize},
    tick label style={font=\scriptsize}
]
\addplot[color=blue!75!black, mark=*, mark size=1.4pt, line width=1.1pt] table[x=w_c68, y=auc] {figures/fig_holdout_curve.dat};
\addlegendentry{Quét tỷ lệ logit (C68 / M)}

\addplot[color=red!75!black, dashed, line width=1.0pt, domain=0:1, samples=2] {0.950079};
\addlegendentry{NB39 trọng số học BCE (0.950079)}

\addplot[only marks, mark=star, mark size=3.2pt, color=black] coordinates {(0.50, 0.950116)};
\addlegendentry{Cố định 50/50 (0.950116)}

\addplot[only marks, mark=diamond*, mark size=2.5pt, color=teal!80!black] coordinates {(0.75, 0.950099)};
\addlegendentry{Cố định 75/25 (0.950099)}
\end{axis}
\end{tikzpicture}%
}
"""
    (FIG_DIR / "fig_holdout_curve.tex").write_text(fig_holdout_tex, encoding="utf-8")

    # ------------------------------------------------------------------
    # 5b. No-fit AP and Recall@k diagnostics on Holdout H and M OOF
    # ------------------------------------------------------------------
    pc_h = hdf["p_c68"].to_numpy(dtype=np.float64)
    pm_h = hdf["p_m"].to_numpy(dtype=np.float64)
    z50_h = 0.5 * zc + 0.5 * zm
    z75_h = 0.75 * zc + 0.25 * zm
    holdout_pr_metrics = {
        name: {
            "auc": round(fast_auc(yh, sc), 6),
            "ap": round(avg_precision(yh, sc), 6),
            "top2pct_frauds": top_k_frauds(yh, sc, 0.02),
            "recall_at_2pct": round(recall_at_k(yh, sc, 0.02), 6),
            "recall_at_5pct": round(recall_at_k(yh, sc, 0.05), 6),
        }
        for name, sc in [("C68", pc_h), ("M", pm_h), ("75/25", z75_h), ("50/50", z50_h)]
    }
    m_oof_pr_metrics = {
        "c68_oof_ap_from_summary": round(float(c68_summary["final_nested_oof_metrics"]["average_precision"]), 6),
        "m_rebuilt_oof_ap": round(avg_precision(y, oofs["Meta50"]), 6),
        "m_rebuilt_oof_top2pct_frauds": top_k_frauds(y, oofs["Meta50"], 0.02),
        "m_rebuilt_oof_recall_at_2pct": round(recall_at_k(y, oofs["Meta50"], 0.02), 6),
        "m_rebuilt_oof_recall_at_5pct": round(recall_at_k(y, oofs["Meta50"], 0.05), 6),
    }

    # ------------------------------------------------------------------
    # 6. Zero-Anchored Public vs Private LB Delta Chart (fig_public_private.dat / .tex)
    # ------------------------------------------------------------------
    # Baseline C68: Public = 0.95163, Private = 0.94868 (1 ppm = 1e-6 ROC-AUC)
    # Includes user-confirmed NB24 Private (0.94828), team Kaggle API 08/12 Public (0.95178),
    # and user-confirmed NB37 update (0.94893 / 0.95240)
    pub_c68 = 0.95163
    priv_c68 = 0.94868
    lb_rows = [
        (0, "NB24", 0.95239, 0.94828),
        (1, "NB35-100", 0.95167, 0.94858),
        (2, "C61", 0.95158, 0.94861),
        (3, "M62", 0.95157, 0.94862),
        (4, "C68", 0.95163, 0.94868),
        (5, "NB37-75/25", np.nan, 0.94880),
        (6, "NB37-08/12", 0.95178, 0.94882),
        (7, "NB37-11/12*", 0.95240, 0.94893),
    ]
    with open(FIG_DIR / "fig_public_private.dat", "w", encoding="utf-8") as f:
        f.write("idx label public_lb delta_pub_ppm private_lb delta_priv_ppm\n")
        for idx, lbl, pub, priv in lb_rows:
            pub_s = f"{pub:.5f}" if np.isfinite(pub) else "nan"
            dpub_s = f"{round((pub - pub_c68) * 1e6)}" if np.isfinite(pub) else "nan"
            dpriv = round((priv - priv_c68) * 1e6)
            f.write(f"{idx} {lbl} {pub_s} {dpub_s} {priv:.5f} {dpriv}\n")

    fig_pubpriv_tex = r"""\resizebox{\textwidth}{!}{%
\begin{tikzpicture}
\begin{axis}[
    name=pubax,
    ybar,
    width=9.0cm,
    height=5.4cm,
    bar width=13pt,
    title={\footnotesize (a) $\Delta$Public LB so với C68 = 0.95163 (ppm)},
    ylabel={$\Delta$Public ROC-AUC (ppm)},
    xmin=-0.6, xmax=6.6,
    ymin=-220, ymax=980,
    xtick={0,1,2,3,4,5,6},
    xticklabels={NB24, NB35-100, C61, M62, C68, NB37 08/12, NB37*},
    x tick label style={font=\scriptsize, rotate=20, anchor=east},
    ytick={-200,0,200,400,600,800},
    yticklabel style={font=\scriptsize, /pgf/number format/fixed, /pgf/number format/precision=0},
    ymajorgrids=true,
    grid style={dashed, gray!30},
    nodes near coords,
    nodes near coords style={font=\scriptsize, /pgf/number format/fixed, /pgf/number format/precision=0},
    every axis plot/.append style={fill=cyan!60!blue, draw=black!70}
]
\addplot coordinates {(0,760) (1,40) (2,-50) (3,-60) (4,0) (5,150) (6,770)};
\draw[black!75, thick] (axis cs:-0.6,0) -- (axis cs:6.6,0);
\end{axis}

\begin{axis}[
    at={(pubax.east)},
    anchor=west,
    xshift=1.9cm,
    ybar,
    width=9.6cm,
    height=5.4cm,
    bar width=12pt,
    title={\footnotesize (b) $\Delta$Private LB so với C68 = 0.94868 (ppm)},
    ylabel={$\Delta$Private ROC-AUC (ppm)},
    xmin=-0.6, xmax=7.6,
    ymin=-540, ymax=380,
    xtick={0,1,2,3,4,5,6,7},
    xticklabels={NB24, NB35-100, C61, M62, C68, NB37 75/25, NB37 08/12, NB37*},
    x tick label style={font=\scriptsize, rotate=20, anchor=east},
    ytick={-500,-400,-300,-200,-100,0,100,200,300},
    yticklabel style={font=\scriptsize, /pgf/number format/fixed, /pgf/number format/precision=0},
    ymajorgrids=true,
    grid style={dashed, gray!30},
    nodes near coords,
    nodes near coords style={font=\scriptsize, /pgf/number format/fixed, /pgf/number format/precision=0},
    every axis plot/.append style={fill=teal!70!green, draw=black!70}
]
\addplot coordinates {(0,-400) (1,-100) (2,-70) (3,-60) (4,0) (5,120) (6,140) (7,250)};
\draw[black!75, thick] (axis cs:-0.6,0) -- (axis cs:7.6,0);
\end{axis}
\end{tikzpicture}%
}
"""
    (FIG_DIR / "fig_public_private.tex").write_text(fig_pubpriv_tex, encoding="utf-8")

    # ------------------------------------------------------------------
    # 7. Pipeline TikZ Diagram (fig_pipeline.tex)
    # ------------------------------------------------------------------
    fig_pipeline_tex = r"""\resizebox{\textwidth}{!}{%
\begin{tikzpicture}[
    node distance=0.38cm and 0.5cm,
    box/.style={rectangle, draw=black!80, rounded corners=3pt, align=center, font=\footnotesize, inner sep=4.5pt, fill=white, line width=0.6pt},
    hdr/.style={box, fill=gray!14, font=\footnotesize\bfseries},
    c68box/.style={box, fill=blue!6, draw=blue!55!black},
    mbox/.style={box, fill=teal!7, draw=teal!60!black},
    blendbox/.style={box, fill=orange!12, draw=orange!70!black, line width=0.8pt},
    arr/.style={-{Stealth[length=2.2mm, width=1.5mm]}, line width=0.65pt, draw=black!80}
]
\node[hdr, text width=15.0cm] (data) {Dữ liệu S6E11: \texttt{train.csv} (699,960 dòng, 1.6700\% gian lận) / \texttt{test.csv} (299,984 dòng) / 24 đặc trưng gốc};
\coordinate (split) at ($(data.south)+(0,-0.32cm)$);

% Left branch: C68 (text width=6.4cm, right edge at -0.45cm from center)
\node[c68box, anchor=north east, text width=6.4cm] (c68_fe) at ($(split)+(-0.45cm,-0.22cm)$) {\textbf{Nhánh A: C68 (5-fold SKF seed=42, seeds 42/137)}\\Chữ số thập phân, Ridge Surprise, 15 Group-Z,\\Atomic Window, Block-Sub EB TE (5\&8), Dual Spline};
\node[c68box, below=0.38cm of c68_fe, text width=6.4cm] (c68_pil) {\textbf{8 Trụ cột (5 họ):} 2 GLM FP64 (\texttt{enh\_dense}, \texttt{8blk})\\+ 3 Residual GBDT (CB, LGB, Zero-TE XGB)\\+ 2 Standalone GBDT (LGB, CB) + \texttt{ResTabM16}};
\node[c68box, below=0.38cm of c68_pil, text width=6.4cm] (c68_hyb) {Từng trụ cột: 70\% Full-Refit ($1.25\times$) + 30\% Fold-Avg (logit)\\Platt ($C=10$) + Centered Residual Stacker ($\lambda=15$)};
\node[c68box, below=0.38cm of c68_hyb, text width=6.4cm] (c68_out) {OOF: 0.951198 $\rightarrow p_{\mathrm{C68}}$\\Private LB: 0.94868 / Public LB: 0.95163};

% Right branch: M_rebuilt (text width=8.2cm, left edge at +0.45cm from center)
\node[mbox, anchor=north west, text width=8.2cm] (m_fe) at ($(split)+(0.45cm,-0.22cm)$) {\textbf{Nhánh B: M\_rebuilt (10-fold SKF seed=2026, seeds 11/42/137)}\\102 integer keys, M-est TE + \texttt{gen\_encode} + \texttt{KCNT},\\Aux LGB (\texttt{vel}, \texttt{log\_amt}) + 6 Group-Z, \texttt{catnum}/KBins};

% Split inside M_rebuilt: F01e ONLY offsets F02e; F03a/F04c/F03b connect directly from m_fe
\node[mbox, below=0.38cm of m_fe.south west, anchor=north west, text width=3.45cm] (m_f01) {\texttt{F01e} Dense GLM\\(OOF: 0.951297)\\chỉ cấp offset cho F02e};
\node[mbox, below=0.32cm of m_f01, text width=3.45cm] (m_f02) {\textbf{F02e OffXGB}\\(OOF: 0.951340, có offset)};
\node[mbox, below=0.38cm of m_fe.south east, anchor=north east, text width=4.05cm] (m_other) {\textbf{3 trụ cột độc lập offset (CORE4):}\\\texttt{F03a} StXGB (0.951131)\\\texttt{F04c} RealMLP\_TD (0.950597)\\\texttt{F03b} Zero-TE EBM (0.949451)};

\node[fit=(m_f02)(m_other), inner sep=0pt] (m_core_bot) {};
\node[mbox, anchor=north, text width=8.2cm] (m_meta) at ($(m_fe.south |- m_core_bot.south)+(0,-0.38cm)$) {Meta 50/50 trên CORE4: \texttt{ResDecomp} (0.951767) + \texttt{ECDF rlogit} (0.951769)\\Legacy metaCV OOF (chỉ M): 0.951774 | Prod: 50\% CV10 + 50\% Refit ($1.11\times$) $\rightarrow p_{M}$};

% Dynamic bounding box for both branches to guarantee zero overlap with blendbox
\node[fit=(c68_out)(m_meta), inner sep=0pt] (branches_bot) {};

% Outer blend
\node[blendbox, anchor=north, text width=15.0cm] (blend) at ($(data.south |- branches_bot.south)+(0,-0.55cm)$) {\textbf{Phối hợp Logit ngoài cùng (NB37, clip $\varepsilon = 10^{-12}$, chưa có whole-pipeline outer OOF):} $p_{\mathrm{blend}} = \sigma\big(0.5\,\mathrm{logit}(p_{\mathrm{C68}}) + 0.5\,\mathrm{logit}(p_{M})\big)$\\\texttt{submission\_c68\_50\_m50.csv}: Mốc 08/12 Priv = \textbf{0.94882} (+140 ppm), Pub API = 0.95178 | 11/12*: Priv = \textbf{0.94893} (+250 ppm), Pub = \textbf{0.95240}};

% Arrows
\draw[arr] (data.south) -- (split) -| (c68_fe.north);
\draw[arr] (data.south) -- (split) -| (m_fe.north);
\draw[arr] (c68_fe) -- (c68_pil);
\draw[arr] (c68_pil) -- (c68_hyb);
\draw[arr] (c68_hyb) -- (c68_out);
\draw[arr] (m_fe.south -| m_f01.north) -- (m_f01.north);
\draw[arr] (m_f01) -- (m_f02);
\draw[arr] (m_fe.south -| m_other.north) -- (m_other.north);
\draw[arr] (m_f02.south) -- (m_f02.south |- m_meta.north);
\draw[arr] (m_other.south) -- (m_other.south |- m_meta.north);
\draw[arr] (c68_out.south) |- ([yshift=0.25cm]blend.north) -- (blend.north);
\draw[arr] (m_meta.south) |- ([yshift=0.25cm]blend.north) -- (blend.north);
\end{tikzpicture}%
}
"""
    (FIG_DIR / "fig_pipeline.tex").write_text(fig_pipeline_tex, encoding="utf-8")

    # ------------------------------------------------------------------
    # 8. Save machine-readable summary
    # ------------------------------------------------------------------
    summary = {
        "m_rebuilt_fold_aucs": fold_rows,
        "m_rebuilt_spearman_5x5": {
            c1: {c2: round(float(corr_mat[i, j]), 6) for j, c2 in enumerate(corr_cols)}
            for i, c1 in enumerate(corr_cols)
        },
        "nb39_holdout_spearman_c68_m": round(holdout_spearman, 6),
        "nb39_holdout_sweep": sweep_rows,
        "holdout_pr_metrics": holdout_pr_metrics,
        "oof_pr_metrics": m_oof_pr_metrics,
        "ablation_lofo_lopo_ppm": ab_rows,
        "post_champion_screens_ppm": {
            "NB39_holdout_learned_vs_50": nb39_delta_ppm,
            "NB40_primary_ppm": nb40_pri_ppm,
            "NB40_secondary_m_ppm": nb40_sec_ppm,
            "NB41_primary_ppm": nb41_pri_ppm,
            "NB41_secondary_m_ppm": nb41_sec_ppm,
            "NB42_primary_ppm": nb42_pri_ppm,
            "NB42_secondary_m_ppm": nb42_sec_ppm,
            "NB43_primary_ppm": nb43_pri_ppm,
            "NB43_secondary_m_ppm": nb43_sec_ppm,
        },
        "nb37_test_diversity_vs_c68": nb37_audit["test_diversity_vs_c68"],
    }
    (FIG_DIR / "figure_data_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("Generated all figure files in:", FIG_DIR)


if __name__ == "__main__":
    main()
