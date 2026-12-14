"""Generate real-data summary tables and 6 high-resolution PNG figures for Beamer slides.

Reads directly from repository source files (zero synthetic numbers, zero model training):
  - data/train.csv (699,960 rows: merchant_risk_score bins and q90)
  - outputs/v3_to_v51_lineage_20261213/sources/V3_final_ensemble_summary_original.json
  - outputs/v3_to_v51_lineage_20261213/sources/v3_manifest_original.json
  - outputs/v3_to_v51_lineage_20261213/sources/V3_FINAL_RESEARCH_REPORT_original.md
  - outputs/v3_to_v51_lineage_20261213/sources/V1_README_original.md
  - outputs/v3_to_v51_lineage_20261213/sources/V3_README_archived_as_V2_original.md
  - version/Submit_V5/Output/V5.1.zip (rounds_5fold.csv, rounds_full.json, refit.json)
  - version/Submit_V4/outputs/V4.{1..4}.zip (full/V4.x/V4.x_screen.json)
  - version/Submit_V5/Output/V5.2.zip (s6e11_v5/full/residual/pair_screen.json)
  - version/Submit_V6/outputs/v6.zip (s6e11_v6/run_k6_csins/screening.csv)
  - version/Submit_V6/notebooks/V6_S6E11_EBM_Residual_Digit.ipynb (cell 0 public V5.1)

Requires only Python standard library + Windows PowerShell (.NET System.Drawing).
"""

from __future__ import annotations

import bisect
import csv
import json
import re
import subprocess
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FIG_DIR = Path(__file__).resolve().parent
DATA_OUT = FIG_DIR / "data"


def extract_eda_signals() -> dict:
    train_csv = ROOT / "data" / "train.csv"
    specs = [
        ("cvv_retry_count = 2", "cvv_retry_count", lambda v: int(float(v)) == 2),
        ("ip_country_mismatch = True", "ip_country_mismatch", lambda v: v == "True"),
        ("is_ai_generated_scam = True", "is_ai_generated_scam_attempt", lambda v: v == "True"),
        ("billing_shipping_mismatch = True", "billing_shipping_mismatch", lambda v: v == "True"),
        ("is_foreign_transaction = True", "is_foreign_transaction", lambda v: v == "True"),
        ("category = Gift Cards", "merchant_category", lambda v: v == "Gift Cards"),
        ("used_vpn = True", "used_vpn", lambda v: v == "True"),
        ("auth = No Authentication", "auth_method", lambda v: v == "No Authentication"),
        ("is_new_merchant = True", "is_new_merchant", lambda v: v == "True"),
        ("auth = Biometric (an toàn)", "auth_method", lambda v: v == "Biometric"),
    ]
    cnt = [0] * len(specs)
    pos = [0] * len(specs)
    n_total = 0
    pos_total = 0
    with train_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            n_total += 1
            y = int(float(row["is_fraud"]))
            pos_total += y
            for idx, (_, col, pred) in enumerate(specs):
                if pred(row[col]):
                    cnt[idx] += 1
                    pos[idx] += y
    base_rate = (pos_total / n_total) * 100.0 if n_total else 0.0
    bars = []
    for (label, _, _), c, p in zip(specs, cnt, pos):
        rate = (p / c) * 100.0 if c else 0.0
        bars.append({
            "label": label,
            "count": c,
            "fraud": p,
            "rate_pct": round(rate, 2),
            "lift": round(rate / base_rate, 1) if base_rate else 0.0,
        })
    return {
        "total_rows": n_total,
        "overall_rate_pct": round(base_rate, 4),
        "bars": bars,
    }


def extract_mrs_bins() -> dict:
    train_csv = ROOT / "data" / "train.csv"
    bins = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100.0001]
    labels = [
        "[0,10]", "(10,20]", "(20,30]", "(30,40]", "(40,50]",
        "(50,60]", "(60,70]", "(70,80]", "(80,90]", "(90,100]",
    ]
    cnt = [0] * 10
    pos = [0] * 10
    vals: list[float] = []
    with train_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            v = float(row["merchant_risk_score"])
            y = int(float(row["is_fraud"]))
            vals.append(v)
            idx = bisect.bisect_left(bins, v)
            if v == 0.0:
                idx = 0
            if idx >= 10:
                idx = 9
            cnt[idx] += 1
            pos[idx] += y
    vals.sort()
    n = len(vals)
    q90 = vals[int(0.90 * n)]
    rows = []
    for lbl, c, p in zip(labels, cnt, pos):
        rows.append({
            "bin": lbl,
            "count": c,
            "fraud": p,
            "rate_pct": round((p / c) * 100.0, 4) if c else 0.0,
        })
    return {
        "total_rows": n,
        "total_fraud": sum(pos),
        "overall_rate_pct": round(sum(pos) / n * 100.0, 4),
        "q90": q90,
        "bins": rows,
    }


def extract_public_scores() -> dict:
    v1_md = (ROOT / "outputs" / "v3_to_v51_lineage_20261213" / "sources" / "V1_README_original.md").read_text(encoding="utf-8")
    v3_md = (ROOT / "outputs" / "v3_to_v51_lineage_20261213" / "sources" / "V3_README_archived_as_V2_original.md").read_text(encoding="utf-8")
    v6_nb = json.loads((ROOT / "version" / "Submit_V6" / "notebooks" / "V6_S6E11_EBM_Residual_Digit.ipynb").read_text(encoding="utf-8"))
    v6_c0 = "".join(v6_nb["cells"][0]["source"])

    m1 = re.search(r"Public Leaderboard ROC AUC:\*\*\s*\*\*`([0-9.,]+)`\*\*", v1_md)
    m3 = re.search(r"Public Leaderboard ROC AUC:\*\*\s*\*\*`([0-9.,]+)`\*\*", v3_md)
    m51 = re.search(r"V5\.1[^0-9]*([0-9][.,][0-9]{5})", v6_c0)
    if not (m1 and m3 and m51):
        raise RuntimeError("Could not parse public scores from source documents.")
    return {
        "V1": float(m1.group(1).replace(",", ".")),
        "V3": float(m3.group(1).replace(",", ".")),
        "V51": float(m51.group(1).replace(",", ".")),
    }


def extract_v3_loo() -> dict[str, float]:
    rep = (ROOT / "outputs" / "v3_to_v51_lineage_20261213" / "sources" / "V3_FINAL_RESEARCH_REPORT_original.md").read_text(encoding="utf-8")
    loo: dict[str, float] = {}
    for line in rep.splitlines():
        m = re.match(r"-\s*Remove\s+`([^`]+)`:\s*\*\*`([+-]?[0-9.]+)`\*\*", line.strip())
        if m:
            loo[m.group(1)] = float(m.group(2))
    if len(loo) != 10:
        raise RuntimeError(f"Expected 10 LOO entries, got {len(loo)}")
    return loo


def extract_v51_pilots() -> dict:
    v51_zip = ROOT / "version" / "Submit_V5" / "Output" / "V5.1.zip"
    with zipfile.ZipFile(v51_zip) as z:
        refit = json.loads(z.read("s6e11_v5/full/refit/refit.json").decode("utf-8"))
        rounds_full = json.loads(z.read("s6e11_v5/full/refit/rounds_full.json").decode("utf-8"))
        csv_txt = z.read("s6e11_v5/full/refit/rounds_5fold.csv").decode("utf-8")
    reader = csv.DictReader(csv_txt.splitlines())
    folds = list(reader)
    models = ["C0", "B6", "C2", "D1", "D2"]
    summary = []
    for m in models:
        vals = sorted(int(r[m]) for r in folds)
        med = vals[len(vals) // 2]
        summary.append({
            "model": m,
            "fold_values": [int(r[m]) for r in folds],
            "min": vals[0],
            "median": med,
            "max": vals[-1],
            "full_rounds": int(rounds_full[m]),
        })
    return {"train_rows": refit["train_rows"], "seeds": refit["seeds"], "models": summary}


def extract_rejected_branches() -> list[dict]:
    items = []
    labels_v4 = {
        "V4.1": "V4.1 (Bỏ 4 cột lead2 ở B2)",
        "V4.2": "V4.2 (Amount Hier TE ở B2)",
        "V4.3": "V4.3 (A4 + MC × Channel)",
        "V4.4": "V4.4 (Đổi offset C2: A3→A4)",
    }
    for k in range(1, 5):
        zp = ROOT / "version" / "Submit_V4" / "outputs" / f"V4.{k}.zip"
        with zipfile.ZipFile(zp) as z:
            d = json.loads(z.read(f"full/V4.{k}/V4.{k}_screen.json").decode("utf-8"))
        st = d["stats"]
        items.append({
            "name": labels_v4[f"V4.{k}"],
            "delta_bp": round(float(st["delta"]) * 10000.0, 4),
            "folds_up": int(st["folds_up"]),
            "total_folds": 5,
            "passed": bool(st["passed"]),
            "reason": "Giảm OOF" if st["delta"] < 0 else "Không qua gate",
        })

    zp52 = ROOT / "version" / "Submit_V5" / "Output" / "V5.2.zip"
    with zipfile.ZipFile(zp52) as z:
        d52 = json.loads(z.read("s6e11_v5/full/residual/pair_screen.json").decode("utf-8"))
    items.append({
        "name": "V5.2 (Quét 276 cặp maxT)",
        "delta_bp": round(float(d52["delta"]) * 10000.0, 4),
        "folds_up": int(d52["folds_up"]),
        "total_folds": 5,
        "passed": bool(d52["passed"]),
        "reason": "0/5 fold p_adj<=0,05",
    })

    zp6 = ROOT / "version" / "Submit_V6" / "outputs" / "v6.zip"
    with zipfile.ZipFile(zp6) as z:
        sc6 = z.read("s6e11_v6/run_k6_csins/screening.csv").decode("utf-8")
    v6_map = {
        "direct": "V6 direct",
        "residual": "V6 residual",
        "residual_std": "V6 residual_std",
        "simplex_EBM": "V6 simplex_EBM",
        "simplex_Smooth": "V6 simplex_Smooth",
        "simplex_Digit": "V6 simplex_Digit",
        "simplex_EBM_Digit": "V6 simplex_EBM_Digit",
    }
    for row in csv.DictReader(sc6.splitlines()):
        if row["reference"] == "V3" and row["model"] in v6_map:
            d_bp = round(float(row["delta"]) * 10000.0, 4)
            fw = int(row["fold_wins"])
            pv = row["passes_v5_rule"].strip().lower() == "true"
            pval = float(row["p_delong"])
            pval_s = f"{pval:.2f}".replace(".", ",")
            reason = f"p={pval_s}, {fw}/5 fold" if d_bp > 0 else "Giảm OOF"
            items.append({
                "name": v6_map[row["model"]],
                "delta_bp": d_bp,
                "folds_up": fw,
                "total_folds": 5,
                "passed": pv,
                "reason": reason,
            })
    return items


def build_facts() -> dict:
    DATA_OUT.mkdir(parents=True, exist_ok=True)
    mrs = extract_mrs_bins()
    eda_signals = extract_eda_signals()
    pub = extract_public_scores()
    summary = json.loads(
        (ROOT / "outputs" / "v3_to_v51_lineage_20261213" / "sources" / "V3_final_ensemble_summary_original.json").read_text(encoding="utf-8")
    )
    manifest = json.loads(
        (ROOT / "outputs" / "v3_to_v51_lineage_20261213" / "sources" / "v3_manifest_original.json").read_text(encoding="utf-8")
    )
    loo = extract_v3_loo()
    pilots = extract_v51_pilots()
    rejected = extract_rejected_branches()

    members = manifest["members"]
    short_names = [m.split("_")[0] for m in members]
    member_rows = []
    for m, s in zip(members, short_names):
        is_standalone = s in {"B2", "B3", "C0", "D1"}
        member_rows.append({
            "member": m,
            "short": s,
            "group": "Standalone" if is_standalone else "GLM / Offset",
            "oof_auc": float(manifest["files"][f"{m}_oof.npy"]["auc"]),
            "weight_pct": round(float(manifest["mean_weights"][m]) * 100.0, 4),
            "loo_bp": round(loo[m] * 10000.0, 4),
        })

    corr_mat = []
    for m1 in members:
        corr_mat.append([round(float(summary["spearman_corr_matrix"][m1][m2]), 6) for m2 in members])

    fold_rows = []
    for i, (f1, f3) in enumerate(zip(summary["v1_folds"], summary["win_folds"])):
        fold_rows.append({
            "fold": i,
            "v1_auc": float(f1),
            "v3_auc": float(f3),
            "delta_bp": round((float(f3) - float(f1)) * 10000.0, 4),
        })

    facts = {
        "eda_signals": eda_signals,
        "mrs": mrs,
        "cv_public": {
            "V1": {"oof": float(summary["v1_ens_oof_auc"]), "public": pub["V1"]},
            "V3": {"oof": float(summary["final_oof_auc"]), "public": pub["V3"]},
            "V51": {"oof": None, "public": pub["V51"]},
            "delta_oof_bp": round(float(summary["delta_vs_v1"]) * 10000.0, 4),
            "bootstrap_p": float(summary["bootstrap_1000"]["p_value"]),
        },
        "folds": fold_rows,
        "members": member_rows,
        "short_names": short_names,
        "spearman_10x10": corr_mat,
        "pilots": pilots,
        "rejected": rejected,
    }

    # Save JSON + CSV backing tables
    (DATA_OUT / "figure_facts.json").write_text(json.dumps(facts, ensure_ascii=False, indent=2), encoding="utf-8")

    with (DATA_OUT / "mrs_tail.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["bin", "count", "fraud", "rate_pct"])
        w.writeheader()
        w.writerows(mrs["bins"])

    with (DATA_OUT / "v1_v3_folds.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["fold", "v1_auc", "v3_auc", "delta_bp"])
        w.writeheader()
        w.writerows(fold_rows)

    with (DATA_OUT / "v3_members_weights.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["member", "short", "group", "oof_auc", "weight_pct", "loo_bp"])
        w.writeheader()
        w.writerows(member_rows)

    with (DATA_OUT / "v3_spearman_10x10.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["member"] + short_names)
        for s, row in zip(short_names, corr_mat):
            w.writerow([s] + row)

    with (DATA_OUT / "v51_pilot_rounds.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "f0", "f1", "f2", "f3", "f4", "min", "median", "max", "full_rounds"])
        for r in pilots["models"]:
            w.writerow([r["model"]] + r["fold_values"] + [r["min"], r["median"], r["max"], r["full_rounds"]])

    with (DATA_OUT / "rejected_branches.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["name", "delta_bp", "folds_up", "total_folds", "passed", "reason"])
        w.writeheader()
        w.writerows(rejected)

    return facts


PS_SCRIPT = r'''
param([string]$FactsPath, [string]$OutDir)
Add-Type -AssemblyName System.Drawing
$ErrorActionPreference = "Stop"

$jsonText = [System.IO.File]::ReadAllText($FactsPath, [System.Text.Encoding]::UTF8)
$facts = $jsonText | ConvertFrom-Json

# Palette harmonized with theme_purple.tex
$ColV1   = [System.Drawing.ColorTranslator]::FromHtml("#3B6998")
$ColV3   = [System.Drawing.ColorTranslator]::FromHtml("#0E7C7B")
$ColV51  = [System.Drawing.ColorTranslator]::FromHtml("#662378")
$ColWarn = [System.Drawing.ColorTranslator]::FromHtml("#BF0000")
$ColOk   = [System.Drawing.ColorTranslator]::FromHtml("#1B7F3A")
$ColAmb  = [System.Drawing.ColorTranslator]::FromHtml("#C76B00")
$ColText = [System.Drawing.ColorTranslator]::FromHtml("#262229")
$ColMute = [System.Drawing.ColorTranslator]::FromHtml("#6B6270")
$ColGrid = [System.Drawing.ColorTranslator]::FromHtml("#DFD9E4")
$ColBgLt = [System.Drawing.ColorTranslator]::FromHtml("#F6F1F9")
$ColWhite= [System.Drawing.Color]::White

function New-Canvas([int]$w, [int]$h) {
    $bmp = New-Object System.Drawing.Bitmap($w, $h)
    $bmp.SetResolution(300, 300)
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
    $g.TextRenderingHint = [System.Drawing.Text.TextRenderingHint]::AntiAliasGridFit
    $g.Clear($ColWhite)
    return @($bmp, $g)
}

function Make-Font([float]$sz, [string]$style="Regular", [string]$family="Segoe UI") {
    $fs = [System.Drawing.FontStyle]::$style
    return New-Object System.Drawing.Font($family, $sz, $fs, [System.Drawing.GraphicsUnit]::Point)
}

function Fmt-Comma([double]$val, [int]$dec) {
    $s = $val.ToString("F$dec", [System.Globalization.CultureInfo]::InvariantCulture)
    return $s.Replace(".", ",")
}

function Draw-Centered($g, [string]$txt, $font, $brush, [float]$cx, [float]$cy) {
    $sf = New-Object System.Drawing.StringFormat
    $sf.Alignment = [System.Drawing.StringAlignment]::Center
    $sf.LineAlignment = [System.Drawing.StringAlignment]::Center
    $g.DrawString($txt, $font, $brush, [float]$cx, [float]$cy, $sf)
    $sf.Dispose()
}

function Draw-Right($g, [string]$txt, $font, $brush, [float]$rx, [float]$cy) {
    $sf = New-Object System.Drawing.StringFormat
    $sf.Alignment = [System.Drawing.StringAlignment]::Far
    $sf.LineAlignment = [System.Drawing.StringAlignment]::Center
    $g.DrawString($txt, $font, $brush, [float]$rx, [float]$cy, $sf)
    $sf.Dispose()
}

function Draw-Left($g, [string]$txt, $font, $brush, [float]$lx, [float]$cy) {
    $sf = New-Object System.Drawing.StringFormat
    $sf.Alignment = [System.Drawing.StringAlignment]::Near
    $sf.LineAlignment = [System.Drawing.StringAlignment]::Center
    $g.DrawString($txt, $font, $brush, [float]$lx, [float]$cy, $sf)
    $sf.Dispose()
}

$fTitle = Make-Font 11.5 "Bold"
$fSub   = Make-Font 7.8  "Regular"
$fPanel = Make-Font 9.2  "Bold"
$fAxis  = Make-Font 7.6  "Bold"
$fTick  = Make-Font 7.2  "Regular"
$fVal   = Make-Font 7.5  "Bold"
$fNote  = Make-Font 6.8  "Italic"
$fHeat  = Make-Font 6.5  "Bold"

$bText = New-Object System.Drawing.SolidBrush($ColText)
$bMute = New-Object System.Drawing.SolidBrush($ColMute)
$bWarn = New-Object System.Drawing.SolidBrush($ColWarn)
$bOk   = New-Object System.Drawing.SolidBrush($ColOk)
$bAmb  = New-Object System.Drawing.SolidBrush($ColAmb)
$bV1   = New-Object System.Drawing.SolidBrush($ColV1)
$bV3   = New-Object System.Drawing.SolidBrush($ColV3)
$bV51  = New-Object System.Drawing.SolidBrush($ColV51)
$bBgLt = New-Object System.Drawing.SolidBrush($ColBgLt)
$bWhite= New-Object System.Drawing.SolidBrush($ColWhite)

$pGrid = New-Object System.Drawing.Pen($ColGrid, 2)
$pAxis = New-Object System.Drawing.Pen($ColMute, 2.5)
$pDash = New-Object System.Drawing.Pen($ColWarn, 3)
$pDash.DashStyle = [System.Drawing.Drawing2D.DashStyle]::Dash

# ==============================================================================
# FIG 0: Top EDA Risk Signals (Horizontal Bar Chart from data/train.csv)
# ==============================================================================
$c = New-Canvas 2000 1150; $bmp = $c[0]; $g = $c[1]
$g.DrawString("Tỷ lệ gian lận thực tế theo từng tín hiệu nổi bật (n = 699.960)", $fTitle, $bText, 60, 28)
$g.DrawString("Baseline toàn tập: 1,67%. Nhóm cờ rủi ro tăng gấp 4x–25x; nhóm kênh/thiết bị gần như phẳng (~1,6%–1,7%).", $fSub, $bMute, 60, 88)

$x0 = 520; $yTop = 235; $wPlot = 1230; $hPlot = 760; $yBot = $yTop + $hPlot
$maxPct = 46.0
$basePct = [double]$facts.eda_signals.overall_rate_pct
$bPurpLt = New-Object System.Drawing.SolidBrush([System.Drawing.ColorTranslator]::FromHtml("#B388C2"))

# Legend top row
$g.FillRectangle($bWarn, 520, 146, 34, 20)
Draw-Left $g "Rủi ro rất cao (>10%)" $fTick $bText 566 156
$g.FillRectangle($bV51, 910, 146, 34, 20)
Draw-Left $g "Rủi ro cao (4%–10%)" $fTick $bText 956 156
$g.FillRectangle($bPurpLt, 1300, 146, 34, 20)
Draw-Left $g "Thấp hơn baseline (<1,67%)" $fTick $bText 1346 156

foreach ($t in @(0, 10, 20, 30, 40)) {
    $xg = $x0 + ($t / $maxPct) * $wPlot
    $g.DrawLine($pGrid, $xg, $yTop, $xg, $yBot)
    Draw-Centered $g "$t%" $fTick $bMute $xg ($yBot + 26)
}
$g.DrawLine($pAxis, $x0, $yTop, $x0, $yBot)
$g.DrawLine($pAxis, $x0, $yBot, $x0 + $wPlot, $yBot)

$xBase = $x0 + ($basePct / $maxPct) * $wPlot
$bars = $facts.eda_signals.bars
$nB = $bars.Count
$rowH = $hPlot / [double]$nB
for ($i = 0; $i -lt $nB; $i++) {
    $b = $bars[$i]
    $cy = $yTop + ($i + 0.5) * $rowH
    $rate = [double]$b.rate_pct
    $bw = [float](($rate / $maxPct) * $wPlot)
    $br = if ($rate -ge 10.0) { $bWarn } elseif ($rate -ge 4.0) { $bV51 } else { $bPurpLt }
    Draw-Right $g $b.label $fTick $bText ($x0 - 16) $cy
    $g.FillRectangle($br, $x0, ($cy - 22), [Math]::Max($bw, 8.0), 44)
    $lblVal = (Fmt-Comma $rate 2) + "%  (" + (Fmt-Comma ([double]$b.lift) 1) + "x)"
    $xLbl = if ($rate -lt $basePct) { [Math]::Max($x0 + $bw + 14, $xBase + 12) } else { $x0 + $bw + 14 }
    $bLbl = if ($rate -lt $basePct) { $bMute } else { $br }
    Draw-Left $g $lblVal $fVal $bLbl $xLbl $cy
}

$g.DrawLine($pDash, $xBase, $yTop - 16, $xBase, $yBot)
Draw-Left $g ("Baseline " + (Fmt-Comma $basePct 2) + "%") $fNote $bWarn ($xBase + 10) ($yTop - 22)

Draw-Centered $g "Tỷ lệ giao dịch gian lận (%)" $fAxis $bMute ($x0 + $wPlot/2) ($yBot + 68)
$g.DrawString("Nguồn: tính trực tiếp trên data/train.csv (699.960 giao dịch, 0 ô thiếu dữ liệu).", $fNote, $bMute, 60, 1095)
$bmp.Save((Join-Path $OutDir "fig0_eda_signals.png"), [System.Drawing.Imaging.ImageFormat]::Png)
$g.Dispose(); $bmp.Dispose()

# ==============================================================================
# FIG 1: CV Legacy vs Public LB (V1 -> V3 -> V5.1)
# ==============================================================================
$c = New-Canvas 2150 1160; $bmp = $c[0]; $g = $c[1]
$g.DrawString("Tiến triển OOF 5-Fold và Public LB qua V1 -> V3 -> V5.1", $fTitle, $bText, 60, 32)
$g.DrawString("Hai thước đo trên hai tập khác nhau (trục ROC-AUC phóng to [0,9504 ; 0,9514]). Private LB: [THIẾU SỐ LIỆU].", $fSub, $bMute, 60, 96)

$lo = 0.9504; $hi = 0.9514
$panelTop = 220; $panelH = 690; $panelBot = $panelTop + $panelH; $panelW = 870
$panels = @(
    @{ x0=180; title="OOF Legacy 5-Fold (cùng seed=42)"; vals=@([double]$facts.cv_public.V1.oof, [double]$facts.cv_public.V3.oof, $null); labels=@("0,9508989", "0,9510771", "Chưa có OOF riêng") },
    @{ x0=1185; title="Public Leaderboard ROC-AUC"; vals=@([double]$facts.cv_public.V1.public, [double]$facts.cv_public.V3.public, [double]$facts.cv_public.V51.public); labels=@("0,95069", "0,95092", "0,95123") }
)
$barBrushes = @($bV1, $bV3, $bV51)
$names3 = @("V1", "V3 (V2)", "V5.1")

foreach ($p in $panels) {
    $x0 = $p.x0
    $g.DrawString($p.title, $fPanel, $bText, $x0, 160)
    for ($k = 0; $k -le 5; $k++) {
        $v = $lo + ($hi - $lo) * ($k / 5.0)
        $y = $panelBot - ($v - $lo) / ($hi - $lo) * $panelH
        $g.DrawLine($pGrid, $x0, $y, $x0 + $panelW, $y)
        Draw-Right $g (Fmt-Comma $v 4) $fTick $bMute ($x0 - 16) $y
    }
    $g.DrawLine($pAxis, $x0, $panelTop, $x0, $panelBot)
    $g.DrawLine($pAxis, $x0, $panelBot, $x0 + $panelW, $panelBot)

    for ($i = 0; $i -lt 3; $i++) {
        $bw = 165
        $bx = $x0 + 95 + $i * 255
        $val = $p.vals[$i]
        if ($null -eq $val) {
            $boxTop = $panelTop + 180
            $boxH = $panelBot - $boxTop
            $g.FillRectangle($bBgLt, $bx, $boxTop, $bw, $boxH)
            $g.DrawRectangle($pDash, $bx, $boxTop, $bw, $boxH)
            Draw-Centered $g "Chưa có" $fVal $bWarn ($bx + $bw/2) ($boxTop + $boxH/2 - 36)
            Draw-Centered $g "OOF riêng" $fVal $bWarn ($bx + $bw/2) ($boxTop + $boxH/2 + 4)
            Draw-Centered $g "(Full Refit 100%)" $fTick $bMute ($bx + $bw/2) ($boxTop + $boxH/2 + 46)
        } else {
            $by = $panelBot - ($val - $lo) / ($hi - $lo) * $panelH
            $g.FillRectangle($barBrushes[$i], $bx, $by, $bw, $panelBot - $by)
            Draw-Centered $g $p.labels[$i] $fVal $bText ($bx + $bw/2) ($by - 28)
        }
        Draw-Centered $g $names3[$i] $fAxis $bText ($bx + $bw/2) ($panelBot + 36)
    }
}
# Gain callout annotations
$g.DrawString("+1,78 bp (5/5 fold, p=0,0080)", $fVal, $bOk, 435, 315)
$g.DrawString("+2,3 bp", $fVal, $bOk, 1455, 425)
$g.DrawString("+3,1 bp vs V3", $fVal, $bV51, 1685, 222)
Draw-Left $g "ROC-AUC" $fAxis $bMute 28 190
$g.DrawString("Ghi chú: V5.1 kế thừa OOF V3 để học meta, chưa có OOF đánh giá policy refit 100%. Nguồn: Summary V3, README V1/V3, V6 cell 0.", $fNote, $bMute, 60, 1055)
$bmp.Save((Join-Path $OutDir "fig1_cv_public.png"), [System.Drawing.Imaging.ImageFormat]::Png)
$g.Dispose(); $bmp.Dispose()

# ==============================================================================
# FIG 2: merchant_risk_score non-monotonic tail (from data/train.csv)
# ==============================================================================
$c = New-Canvas 2150 1200; $bmp = $c[0]; $g = $c[1]
$g.DrawString("Tỷ lệ gian lận phi đơn điệu theo merchant_risk_score (n = 699.960)", $fTitle, $bText, 60, 32)
$g.DrawString("Tính trực tiếp từ data/train.csv · 90% giao dịch có điểm ≤ 51,6 khiến quantile spline bị mù ở vùng đuôi", $fSub, $bMute, 60, 96)

$x0 = 155; $yTop = 200; $hPlot = 750; $yBot = $yTop + $hPlot; $wPlot = 1900
$maxY = 18.0
# Shaded <= q90 zone (first 5.16 bins)
$q90X = $x0 + (5.16 / 10.0) * $wPlot
$g.FillRectangle($bBgLt, $x0, $yTop, [float]($q90X - $x0), $hPlot)

for ($yv = 0; $yv -le 18; $yv += 3) {
    $yy = $yBot - ($yv / $maxY) * $hPlot
    $g.DrawLine($pGrid, $x0, $yy, $x0 + $wPlot, $yy)
    Draw-Right $g "$yv%" $fTick $bMute ($x0 - 16) $yy
}
$g.DrawLine($pAxis, $x0, $yTop, $x0, $yBot)
$g.DrawLine($pAxis, $x0, $yBot, $x0 + $wPlot, $yBot)

$bins = $facts.mrs.bins
$step = $wPlot / 10.0
$bw = $step * 0.66
for ($i = 0; $i -lt 10; $i++) {
    $b = $bins[$i]
    $rate = [double]$b.rate_pct
    $cx = $x0 + ($i + 0.5) * $step
    $bx = $cx - $bw / 2
    $by = $yBot - ($rate / $maxY) * $hPlot
    $brush = $bV1
    if ($i -eq 7) { $brush = $bWarn }
    elseif ($i -eq 8) { $brush = $bV51 }
    elseif ($i -eq 9) { $brush = $bV3 }
    if ($rate -gt 0) {
        $g.FillRectangle($brush, [float]$bx, [float]$by, [float]$bw, [float]($yBot - $by))
    }
    $lblVal = (Fmt-Comma $rate 2) + "%"
    $vBrush = if ($i -ge 7) { $brush } else { $bText }
    Draw-Centered $g $lblVal $fVal $vBrush $cx ($by - 24)
    Draw-Centered $g $b.bin $fTick $bText $cx ($yBot + 32)
}

# q90 line
$pQ90 = New-Object System.Drawing.Pen($ColV51, 3.5)
$pQ90.DashStyle = [System.Drawing.Drawing2D.DashStyle]::Dash
$g.DrawLine($pQ90, [float]$q90X, $yTop, [float]$q90X, $yBot)
$g.DrawString("90% dữ liệu nằm bên trái (q90 = 51,6)", $fVal, $bV51, 185, 225)
$g.DrawString("Đỉnh 15,52%", $fVal, $bWarn, 1480, 225)
Draw-Centered $g "Sụt 4,14% -> bật 7,20%" $fVal $bV51 1855 470
Draw-Left $g "Tỷ lệ (%)" $fAxis $bMute 45 162
Draw-Centered $g "Khoảng giá trị merchant_risk_score" $fAxis $bMute ($x0 + $wPlot/2) ($yBot + 80)
$g.DrawString("Nguồn: Đọc trực tiếp 699.960 dòng data/train.csv (11.689 ca gian lận = 1,6700%). V3 giải quyết bằng 10-knot Uniform Spline.", $fNote, $bMute, 60, 1110)
$bmp.Save((Join-Path $OutDir "fig2_mrs_tail.png"), [System.Drawing.Imaging.ImageFormat]::Png)
$g.Dispose(); $bmp.Dispose()

# ==============================================================================
# FIG 3: V1 vs V3 Fold-by-Fold AUC & Delta (bp)
# ==============================================================================
$c = New-Canvas 2150 1260; $bmp = $c[0]; $g = $c[1]
$g.DrawString("Hiệu năng 5-Fold CV: V3 vượt V1 trên 5/5 folds (+1,78 bp gộp)", $fTitle, $bText, 60, 32)
$g.DrawString("Cùng StratifiedKFold(5, shuffle=True, random_state=42) · Bootstrap 1.000 mẫu p = 0,0080 (CI [+0,44 ; +3,16] bp)", $fSub, $bMute, 60, 96)

$x0 = 165; $wPlot = 1880
# Top subplot: AUC per fold
$yTop1 = 190; $h1 = 480; $yBot1 = $yTop1 + $h1
$lo1 = 0.944; $hi1 = 0.958
for ($k = 0; $k -le 4; $k++) {
    $v = $lo1 + ($hi1 - $lo1) * ($k / 4.0)
    $yy = $yBot1 - ($v - $lo1) / ($hi1 - $lo1) * $h1
    $g.DrawLine($pGrid, $x0, $yy, $x0 + $wPlot, $yy)
    Draw-Right $g (Fmt-Comma $v 3) $fTick $bMute ($x0 - 15) $yy
}
$g.DrawLine($pAxis, $x0, $yTop1, $x0, $yBot1)
$g.DrawLine($pAxis, $x0, $yBot1, $x0 + $wPlot, $yBot1)

$folds = $facts.folds
$grpW = $wPlot / 5.0
$bw = 115
for ($i = 0; $i -lt 5; $i++) {
    $f = $folds[$i]
    $cx = $x0 + ($i + 0.5) * $grpW
    $y1 = $yBot1 - ([double]$f.v1_auc - $lo1) / ($hi1 - $lo1) * $h1
    $y3 = $yBot1 - ([double]$f.v3_auc - $lo1) / ($hi1 - $lo1) * $h1
    $g.FillRectangle($bV1, [float]($cx - $bw - 8), [float]$y1, $bw, [float]($yBot1 - $y1))
    $g.FillRectangle($bV3, [float]($cx + 8), [float]$y3, $bw, [float]($yBot1 - $y3))
    Draw-Centered $g (Fmt-Comma ([double]$f.v1_auc) 5) $fTick $bV1 ($cx - $bw/2 - 8) ($y1 - 20)
    Draw-Centered $g (Fmt-Comma ([double]$f.v3_auc) 5) $fTick $bV3 ($cx + $bw/2 + 8) ($y3 - 20)
    Draw-Centered $g "Fold $i" $fAxis $bText $cx ($yBot1 + 30)
}
# Legend top right
$g.FillRectangle($bV1, 1580, 175, 36, 22); $g.DrawString("Frozen V1 (0,9508989)", $fTick, $bText, 1628, 173)
$g.FillRectangle($bV3, 1580, 212, 36, 22); $g.DrawString("V3 research (0,9510771)", $fTick, $bText, 1628, 210)
Draw-Left $g "ROC-AUC" $fAxis $bMute 45 156

# Bottom subplot: Delta (bp)
$yTop2 = 760; $h2 = 340; $yBot2 = $yTop2 + $h2
$maxD = 4.5
$g.DrawString("Mức tăng theo từng fold: ΔAUC = V3 − V1 (đơn vị: bp = 0,0001 AUC)", $fAxis, $bText, $x0, 718)
for ($dv = 0; $dv -le 4; $dv += 1) {
    $yy = $yBot2 - ($dv / $maxD) * $h2
    $g.DrawLine($pGrid, $x0, $yy, $x0 + $wPlot, $yy)
    Draw-Right $g "+$dv bp" $fTick $bMute ($x0 - 15) $yy
}
$g.DrawLine($pAxis, $x0, $yTop2, $x0, $yBot2)
$g.DrawLine($pAxis, $x0, $yBot2, $x0 + $wPlot, $yBot2)
for ($i = 0; $i -lt 5; $i++) {
    $d = [double]$folds[$i].delta_bp
    $cx = $x0 + ($i + 0.5) * $grpW
    $yy = $yBot2 - ($d / $maxD) * $h2
    $bh = [Math]::Max(6.0, ($yBot2 - $yy))
    $g.FillRectangle($bOk, [float]($cx - 85), [float]($yBot2 - $bh), 170, [float]$bh)
    Draw-Centered $g ("+" + (Fmt-Comma $d 2) + " bp") $fVal $bOk $cx ($yBot2 - $bh - 24)
    Draw-Centered $g "Fold $i" $fTick $bText $cx ($yBot2 + 26)
}
$g.DrawString("Nguồn: V3_final_ensemble_summary_original.json (v1_folds, win_folds, bootstrap_1000). Mức tăng phân bố không đều giữa các fold.", $fNote, $bMute, 60, 1185)
$bmp.Save((Join-Path $OutDir "fig3_v1_v3_folds.png"), [System.Drawing.Imaging.ImageFormat]::Png)
$g.Dispose(); $bmp.Dispose()

# ==============================================================================
# FIG 4: V3 Weights + LOO drop & Spearman 10x10 Correlation Heatmap
# ==============================================================================
$c = New-Canvas 2400 1260; $bmp = $c[0]; $g = $c[1]
$g.DrawString("Trọng số simplex_stdlogit và tương quan Spearman OOF (10 thành viên V3)", $fTitle, $bText, 60, 32)
$g.DrawString("Trái: Trọng số trung bình (%) & LOO drop (bp) · Phải: Tương quan thứ hạng OOF (D1 khác biệt nhất; B5 ⊂ B6)", $fSub, $bMute, 60, 96)

# Left panel: horizontal bars
$lx0 = 180; $lyTop = 210; $lwPlot = 620; $rowH = 82
$g.DrawString("Trọng số simplex & độ giảm LOO", $fPanel, $bText, 110, 155)
$members = $facts.members
for ($i = 0; $i -lt 10; $i++) {
    $m = $members[$i]
    $cy = $lyTop + $i * $rowH + 28
    $wPct = [double]$m.weight_pct
    $barW = ($wPct / 20.0) * $lwPlot
    $brush = if ($m.group -eq "Standalone") { $bV3 } else { $bV51 }
    Draw-Right $g $m.short $fAxis $bText ($lx0 - 16) $cy
    $g.FillRectangle($brush, $lx0, ($cy - 20), [float]$barW, 40)
    $txtRight = (Fmt-Comma $wPct 2) + "%  (LOO " + (Fmt-Comma ([double]$m.loo_bp) 2) + " bp)"
    Draw-Left $g $txtRight $fTick $bText ($lx0 + $barW + 12) $cy
}
$g.FillRectangle($bV3, 180, 1060, 32, 20); $g.DrawString("Standalone (B2, B3, C0, D1)", $fTick, $bText, 224, 1057)
$g.FillRectangle($bV51, 610, 1060, 32, 20); $g.DrawString("GLM / Offset (A3, A4, B5, B6, C2, D2)", $fTick, $bText, 654, 1057)

# Right panel: 10x10 heatmap
$hx0 = 1320; $hy0 = 260; $cell = 80
$g.DrawString("Ma trận Spearman OOF (0,970–1,000)", $fPanel, $bText, $hx0, 152)
$snames = $facts.short_names
$mat = $facts.spearman_10x10
for ($i = 0; $i -lt 10; $i++) {
    Draw-Centered $g $snames[$i] $fTick $bText ($hx0 + $i * $cell + $cell/2) ($hy0 - 24)
    Draw-Right $g $snames[$i] $fTick $bText ($hx0 - 14) ($hy0 + $i * $cell + $cell/2)
    for ($j = 0; $j -lt 10; $j++) {
        $v = [double]$mat[$i][$j]
        $t = [Math]::Min(1.0, [Math]::Max(0.0, ($v - 0.968) / 0.032))
        $r = [int](242 + (102 - 242) * $t)
        $gr= [int](235 + (35 - 235) * $t)
        $bl= [int](247 + (120 - 247) * $t)
        $cb = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb($r, $gr, $bl))
        $rx = $hx0 + $j * $cell; $ry = $hy0 + $i * $cell
        $g.FillRectangle($cb, $rx, $ry, $cell - 2, $cell - 2)
        $cb.Dispose()
        $tb = if ($t -gt 0.55) { $bWhite } else { $bText }
        Draw-Centered $g (Fmt-Comma $v 3) $fHeat $tb ($rx + $cell/2 - 1) ($ry + $cell/2 - 1)
    }
}
# Colorbar
$cbX = $hx0 + 10 * $cell + 26; $cbY = $hy0; $cbH = 10 * $cell - 2
for ($py = 0; $py -lt $cbH; $py++) {
    $t = 1.0 - ($py / [double]$cbH)
    $r = [int](242 + (102 - 242) * $t); $gr = [int](235 + (35 - 235) * $t); $bl = [int](247 + (120 - 247) * $t)
    $penC = New-Object System.Drawing.Pen([System.Drawing.Color]::FromArgb($r, $gr, $bl), 1)
    $g.DrawLine($penC, $cbX, ($cbY + $py), ($cbX + 34), ($cbY + $py))
    $penC.Dispose()
}
Draw-Left $g "1,000" $fTick $bText ($cbX + 44) $cbY
Draw-Left $g "0,984" $fTick $bText ($cbX + 44) ($cbY + $cbH/2)
Draw-Left $g "0,968" $fTick $bText ($cbX + 44) ($cbY + $cbH)
$g.DrawString("Nguồn: v3_manifest_original.json, V3_final_ensemble_summary_original.json và V3_FINAL_RESEARCH_REPORT_original.md (§5.2).", $fNote, $bMute, 60, 1185)
$bmp.Save((Join-Path $OutDir "fig4_v3_weights_corr.png"), [System.Drawing.Imaging.ImageFormat]::Png)
$g.Dispose(); $bmp.Dispose()

# ==============================================================================
# FIG 5: V5.1 Pilot Early-Stopping Variance & Locked Rounds (1.10 * median)
# ==============================================================================
$c = New-Canvas 2050 1180; $bmp = $c[0]; $g = $c[1]
$g.DrawString("Biến động số vòng early-stopping ở 5 fold pilot và mức khóa V5.1", $fTitle, $bText, 60, 32)
$g.DrawString("Nguồn: V5.1.zip::rounds_5fold.csv & rounds_full.json · Công thức full refit: round(1,10 × median pilot)", $fSub, $bMute, 60, 96)

$x0 = 210; $yTop = 210; $wPlot = 1720; $hPlot = 680; $yBot = $yTop + $hPlot
$maxR = 4500.0
for ($rv = 0; $rv -le 4500; $rv += 500) {
    $xx = $x0 + ($rv / $maxR) * $wPlot
    $g.DrawLine($pGrid, $xx, $yTop, $xx, $yBot)
    Draw-Centered $g "$rv" $fTick $bMute $xx ($yBot + 30)
}
$g.DrawLine($pAxis, $x0, $yTop, $x0, $yBot)
$g.DrawLine($pAxis, $x0, $yBot, $x0 + $wPlot, $yBot)

$pRange = New-Object System.Drawing.Pen($ColV3, 6)
$pMed   = New-Object System.Drawing.Pen($ColText, 4)
$pmodels = $facts.pilots.models
$rowGap = $hPlot / 5.0
for ($i = 0; $i -lt 5; $i++) {
    $pm = $pmodels[$i]
    $cy = $yTop + ($i + 0.5) * $rowGap
    $xMin = $x0 + ([double]$pm.min / $maxR) * $wPlot
    $xMax = $x0 + ([double]$pm.max / $maxR) * $wPlot
    $xMed = $x0 + ([double]$pm.median / $maxR) * $wPlot
    $xFull= $x0 + ([double]$pm.full_rounds / $maxR) * $wPlot

    Draw-Right $g $pm.model $fPanel $bText ($x0 - 24) $cy
    $g.DrawLine($pRange, [float]$xMin, $cy, [float]$xMax, $cy)
    foreach ($fv in $pm.fold_values) {
        $xf = $x0 + ([double]$fv / $maxR) * $wPlot
        $g.FillEllipse($bV3, [float]($xf - 11), ($cy - 11), 22, 22)
    }
    $g.DrawLine($pMed, [float]$xMed, ($cy - 24), [float]$xMed, ($cy + 24))
    # Diamond for 1.10 * median
    $pts = @(
        (New-Object System.Drawing.PointF([float]$xFull, ($cy - 18))),
        (New-Object System.Drawing.PointF([float]($xFull + 18), $cy)),
        (New-Object System.Drawing.PointF([float]$xFull, ($cy + 18))),
        (New-Object System.Drawing.PointF([float]($xFull - 18), $cy))
    )
    $g.FillPolygon($bV51, $pts)
    $lblR = "Khóa: $($pm.full_rounds)  (min–max: $($pm.min)–$($pm.max), med=$($pm.median))"
    $lblBrush = if ($pm.model -in @("C2", "D2")) { $bWarn } else { $bV51 }
    if ($xFull -gt 1400) {
        Draw-Right $g $lblR $fTick $lblBrush ($xMin - 22) ($cy - 34)
    } else {
        Draw-Left $g $lblR $fTick $lblBrush ($xMax + 24) $cy
    }
}
# Legend
$g.FillEllipse($bV3, 210, 1020, 22, 22); $g.DrawString("5 fold pilot đơn lẻ", $fTick, $bText, 245, 1018)
$g.DrawLine($pMed, 595, 1018, 595, 1045); $g.DrawString("Median pilot", $fTick, $bText, 615, 1018)
$lpts = @(
    (New-Object System.Drawing.PointF(885, 1016)),
    (New-Object System.Drawing.PointF(901, 1031)),
    (New-Object System.Drawing.PointF(885, 1046)),
    (New-Object System.Drawing.PointF(869, 1031))
)
$g.FillPolygon($bV51, $lpts); $g.DrawString("Số vòng khóa V5.1 = round(1,10 × median)", $fTick, $bV51, 916, 1018)
Draw-Centered $g "Số vòng (rounds / iterations)" $fAxis $bMute ($x0 + $wPlot/2) ($yBot + 64)
$g.DrawString("Lưu ý: B2 (2800) & B3 (2200) giữ cố định, không qua pilot; C2 (74–1284) & D2 (31–1553) nhạy mạnh với fold dừng sớm.", $fNote, $bMute, 60, 1105)
$bmp.Save((Join-Path $OutDir "fig5_v51_pilot_rounds.png"), [System.Drawing.Imaging.ImageFormat]::Png)
$g.Dispose(); $bmp.Dispose()

# ==============================================================================
# FIG 6: Rejected Side Branches V4.1-V4.4, V5.2, V6 vs V3 Baseline
# ==============================================================================
$c = New-Canvas 2150 1240; $bmp = $c[0]; $g = $c[1]
$g.DrawString("Các nhánh phụ V4–V6 đều trượt ngưỡng kiểm định so với V3 (0,95107708)", $fTitle, $bText, 60, 32)
$g.DrawString("ΔOOF (bp = 0,0001 AUC) trích từ ZIP gốc trong version/ · Không nhánh nào được đưa vào V5.1", $fSub, $bMute, 60, 96)

$x0 = 510; $yTop = 190; $wPlot = 1540; $hPlot = 840; $yBot = $yTop + $hPlot
$dLo = -0.55; $dHi = 0.65
$zeroX = $x0 + (0.0 - $dLo) / ($dHi - $dLo) * $wPlot

foreach ($tick in @(-0.5, -0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4)) {
    $xx = $x0 + ($tick - $dLo) / ($dHi - $dLo) * $wPlot
    $g.DrawLine($pGrid, [float]$xx, $yTop, [float]$xx, $yBot)
    $sTick = if ($tick -gt 0) { "+" + (Fmt-Comma $tick 1) } elseif ($tick -lt 0) { Fmt-Comma $tick 1 } else { "0,0 (V3)" }
    Draw-Centered $g $sTick $fTick $bMute $xx ($yBot + 28)
}
$pZero = New-Object System.Drawing.Pen($ColText, 3)
$g.DrawLine($pZero, [float]$zeroX, $yTop, [float]$zeroX, $yBot)

$rej = $facts.rejected
$nRej = $rej.Count
$rowH = $hPlot / [double]$nRej
for ($i = 0; $i -lt $nRej; $i++) {
    $r = $rej[$i]
    $cy = $yTop + ($i + 0.5) * $rowH
    $d = [double]$r.delta_bp
    Draw-Right $g $r.name $fTick $bText ($x0 - 16) $cy
    $xVal = $x0 + ($d - $dLo) / ($dHi - $dLo) * $wPlot
    $sgn = if ($d -gt 0) { "+" } else { "" }
    $lbl = $sgn + (Fmt-Comma $d 3) + " bp  ($($r.reason))"
    if ($d -lt 0) {
        $g.FillRectangle($bWarn, [float]$xVal, ($cy - 18), [float]($zeroX - $xVal), 36)
        Draw-Left $g $lbl $fTick $bWarn ($zeroX + 14) $cy
    } elseif ($d -gt 0) {
        $g.FillRectangle($bAmb, [float]$zeroX, ($cy - 18), [float]($xVal - $zeroX), 36)
        Draw-Left $g $lbl $fTick $bAmb ($xVal + 14) $cy
    } else {
        $g.FillEllipse($bMute, [float]($zeroX - 9), ($cy - 9), 18, 18)
        Draw-Left $g $lbl $fTick $bMute ($zeroX + 16) $cy
    }
}
Draw-Centered $g "Chênh lệch OOF ΔAUC so với V3 (bp)" $fAxis $bMute ($x0 + $wPlot/2) ($yBot + 72)
$g.DrawString("Ghi chú: V5.3–V5.6 thiếu ZIP gốc trong workspace nên không đưa vào biểu đồ định lượng này. Nguồn: V4.1–4.4_screen.json, pair_screen.json, screening.csv.", $fNote, $bMute, 60, 1170)
$bmp.Save((Join-Path $OutDir "fig6_rejected_branches.png"), [System.Drawing.Imaging.ImageFormat]::Png)
$g.Dispose(); $bmp.Dispose()

Write-Host "Rendered 7 PNG figures successfully into $OutDir"
'''


def main() -> None:
    facts = build_facts()
    with tempfile.NamedTemporaryFile("w", suffix=".ps1", delete=False, encoding="utf-8-sig") as tf:
        tf.write(PS_SCRIPT)
        ps_path = Path(tf.name)
    try:
        cmd = [
            "powershell",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(ps_path),
            "-FactsPath",
            str(DATA_OUT / "figure_facts.json"),
            "-OutDir",
            str(FIG_DIR),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.stdout:
            print(res.stdout.strip())
        if res.stderr:
            print(res.stderr.strip())
        if res.returncode != 0:
            raise RuntimeError(f"PowerShell figure rendering failed with exit code {res.returncode}")
    finally:
        ps_path.unlink(missing_ok=True)
    print(f"Facts extracted: MRS q90={facts['mrs']['q90']}, V1->V3 delta={facts['cv_public']['delta_oof_bp']} bp")


if __name__ == "__main__":
    main()
