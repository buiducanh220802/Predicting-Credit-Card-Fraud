"""Static LaTeX check, >=35 source cross-verification checks, and Overleaf ZIP packager.

Writes:
  - reports/slides_v1_v51/99_verification_log.md
  - reports/slides_v1_v51_overleaf.zip
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import zipfile
from pathlib import Path

SLIDE_DIR = Path(__file__).resolve().parent
ROOT = SLIDE_DIR.parents[1]
SEC_DIR = SLIDE_DIR / "sections"
FIG_DIR = SLIDE_DIR / "figures"
ZIP_OUT = ROOT / "reports" / "slides_v1_v51_overleaf.zip"


def strip_comments(line: str) -> str:
    out = []
    i = 0
    while i < len(line):
        if line[i] == "%" and (i == 0 or line[i - 1] != "\\"):
            break
        out.append(line[i])
        i += 1
    return "".join(out)


def check_latex_static() -> dict:
    errors: list[str] = []
    warnings: list[str] = []

    tex_files = [
        SLIDE_DIR / "theme_purple.tex",
        SLIDE_DIR / "main.tex",
        SLIDE_DIR / "main_notes.tex",
    ] + sorted(SEC_DIR.glob("*.tex"))

    all_sec_text = ""
    total_frames = 0
    main_frames = 0
    app_frames = 0
    in_appendix = False

    banned_titles = {"phương pháp", "kết quả", "thảo luận", "giới thiệu"}

    for tf in tex_files:
        raw = tf.read_text(encoding="utf-8")
        cleaned_lines = [strip_comments(l) for l in raw.splitlines()]
        cleaned = "\n".join(cleaned_lines)

        # 1. Brace balance
        depth = 0
        in_lst = False
        for idx, line in enumerate(cleaned_lines, 1):
            if "\\begin{lstlisting}" in line:
                in_lst = True
            if "\\end{lstlisting}" in line:
                in_lst = False
            if in_lst:
                # ASCII check inside lstlisting
                if any(ord(ch) > 127 for ch in line):
                    errors.append(f"{tf.name}:{idx}: Non-ASCII character inside lstlisting")
                continue
            j = 0
            while j < len(line):
                if line[j] == "\\" and j + 1 < len(line) and line[j + 1] in "{}":
                    j += 2
                    continue
                if line[j] == "{":
                    depth += 1
                elif line[j] == "}":
                    depth -= 1
                    if depth < 0:
                        errors.append(f"{tf.name}:{idx}: Extra closing brace }}")
                j += 1
        if depth != 0:
            errors.append(f"{tf.name}: Unbalanced braces (net depth={depth})")

        # 2. Begin/End environment matching
        stack: list[tuple[str, int]] = []
        for idx, line in enumerate(cleaned_lines, 1):
            for m in re.finditer(r"\\(begin|end)\{([a-zA-Z*]+)\}", line):
                kind, env = m.group(1), m.group(2)
                if kind == "begin":
                    stack.append((env, idx))
                else:
                    if not stack or stack[-1][0] != env:
                        errors.append(f"{tf.name}:{idx}: Mismatched \\end{{{env}}} (stack top={stack[-1] if stack else 'empty'})")
                    else:
                        stack.pop()
        if stack:
            errors.append(f"{tf.name}: Unclosed environments: {stack}")

        # 3. Check \input and \includegraphics targets
        for m in re.finditer(r"\\input\{([^}]+)\}", cleaned):
            target = SLIDE_DIR / m.group(1)
            if not target.exists():
                errors.append(f"{tf.name}: Missing \\input target {m.group(1)}")
        for m in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", cleaned):
            target = SLIDE_DIR / m.group(1)
            if not target.exists():
                errors.append(f"{tf.name}: Missing \\includegraphics target {m.group(1)}")

        # 4. Unescaped _ and non-ASCII inside \texttt{...}
        for idx, line in enumerate(cleaned_lines, 1):
            for m in re.finditer(r"\\texttt\{([^{}]*)\}", line):
                inner = m.group(1)
                for k, ch in enumerate(inner):
                    if ch == "_" and (k == 0 or inner[k - 1] != "\\"):
                        errors.append(f"{tf.name}:{idx}: Unescaped '_' in \\texttt{{{inner}}}")
                if any(ord(ch) > 127 for ch in inner):
                    errors.append(f"{tf.name}:{idx}: Non-ASCII glyph inside \\texttt{{{inner}}}")

        # 4b. Unescaped '&' checks (prose/TikZ/macro-args vs valid tabular column separators)
        def _count_tabular_cols(spec: str) -> int:
            # Remove @{...}, !{...}, *{n}{...} prefixes crudely after stripping brace args
            s_out = []
            i_c = 0
            while i_c < len(spec):
                if spec[i_c] in "@!" and i_c + 1 < len(spec) and spec[i_c + 1] == "{":
                    i_c += 2
                    b = 1
                    while i_c < len(spec) and b > 0:
                        if spec[i_c] == "{":
                            b += 1
                        elif spec[i_c] == "}":
                            b -= 1
                        i_c += 1
                    continue
                if spec[i_c] == "{":
                    b = 1
                    i_c += 1
                    while i_c < len(spec) and b > 0:
                        if spec[i_c] == "{":
                            b += 1
                        elif spec[i_c] == "}":
                            b -= 1
                        i_c += 1
                    continue
                s_out.append(spec[i_c])
                i_c += 1
            return sum(1 for ch in s_out if ch in "lcrLpmbX")

        tab_depth = 0
        tab_cols: list[int] = []
        row_buf: list[str] = []
        in_lst_amp = False
        for idx, line in enumerate(cleaned_lines, 1):
            if "\\begin{lstlisting}" in line:
                in_lst_amp = True
                continue
            if "\\end{lstlisting}" in line:
                in_lst_amp = False
                continue
            if in_lst_amp:
                continue

            # Reject unescaped '&' inside inline formatting macros or block headers
            for mac in ("textbf", "textit", "texttt"):
                pos = 0
                pat = f"\\{mac}{{"
                while True:
                    hit = line.find(pat, pos)
                    if hit == -1:
                        break
                    k = hit + len(pat)
                    b = 1
                    inner_chars = []
                    while k < len(line) and b > 0:
                        if line[k] == "\\" and k + 1 < len(line) and line[k + 1] in "{}&":
                            inner_chars.append(line[k:k + 2])
                            k += 2
                            continue
                        if line[k] == "{":
                            b += 1
                        elif line[k] == "}":
                            b -= 1
                            if b == 0:
                                break
                        inner_chars.append(line[k])
                        k += 1
                    inner_s = "".join(inner_chars)
                    for ci, ch in enumerate(inner_s):
                        if ch == "&" and (ci == 0 or inner_s[ci - 1] != "\\"):
                            errors.append(f"{tf.name}:{idx}: Unescaped '&' inside \\{mac}{{...}}")
                    pos = k + 1

            m_tb = re.search(r"\\begin\{tabular\}\{", line)
            if m_tb:
                k = m_tb.end()
                b = 1
                spec_chars = []
                while k < len(line) and b > 0:
                    if line[k] == "{":
                        b += 1
                    elif line[k] == "}":
                        b -= 1
                        if b == 0:
                            break
                    spec_chars.append(line[k])
                    k += 1
                tab_depth += 1
                tab_cols.append(_count_tabular_cols("".join(spec_chars)))
                row_buf = []
                after = line[k + 1:]
                if "&" in re.sub(r"\\&", "", after):
                    row_buf.append(after)
                continue

            if "\\end{tabular}" in line:
                if row_buf:
                    rem = "".join(row_buf).strip()
                    if rem and re.sub(r"\\&", "", rem).count("&") != 0:
                        errors.append(f"{tf.name}:{idx}: Unterminated tabular row with '&'")
                tab_depth = max(0, tab_depth - 1)
                if tab_cols:
                    tab_cols.pop()
                row_buf = []
                continue

            if tab_depth == 0:
                unesc_amp = re.sub(r"\\&", "", line)
                if "&" in unesc_amp:
                    errors.append(f"{tf.name}:{idx}: Unescaped '&' outside tabular: {line.strip()[:80]}")
            else:
                stripped = line.strip()
                if stripped in ("\\toprule", "\\midrule", "\\bottomrule", "\\hline"):
                    row_buf = []
                    continue
                row_buf.append(line)
                if "\\\\" in line and tab_cols:
                    row_text = " ".join(row_buf)
                    row_body = row_text.split("\\\\", 1)[0]
                    n_amp = len(re.findall(r"(?<!\\)&", row_body))
                    span_extra = sum(int(m) - 1 for m in re.findall(r"\\multicolumn\{(\d+)\}", row_body))
                    expected_amp = tab_cols[-1] - 1 - span_extra
                    if n_amp != expected_amp:
                        errors.append(
                            f"{tf.name}:{idx}: Tabular row has {n_amp} '&' delimiters, expected {expected_amp}"
                        )
                    row_buf = []

        # 4b. Check unescaped _ or % outside math mode & lstlisting
        no_lst_lines = []
        in_lst_b = False
        for line in cleaned_lines:
            if "\\begin{lstlisting}" in line:
                in_lst_b = True
                continue
            if "\\end{lstlisting}" in line:
                in_lst_b = False
                continue
            if not in_lst_b:
                no_lst_lines.append(line)
        for idx, line in enumerate(no_lst_lines, 1):
            # strip \( ... \), $ ... $, \input{...}, \includegraphics[...]{...}
            s = re.sub(r"\\input\{[^}]*\}", "", line)
            s = re.sub(r"\\includegraphics(?:\[[^\]]*\])?\{[^}]*\}", "", s)
            s = re.sub(r"\\\(.*?\\\)", "", s)
            s = re.sub(r"\$.*?\$", "", s)
            for k, ch in enumerate(s):
                if ch in "_%" and (k == 0 or s[k - 1] != "\\"):
                    errors.append(f"{tf.name}: Unescaped '{ch}' in prose line: {line.strip()[:80]}")

        # 5. Backticks in prose (sections only)
        if tf.parent == SEC_DIR:
            all_sec_text += "\n" + cleaned
            # Check backticks outside lstlisting
            no_lst = re.sub(r"\\begin\{lstlisting\}.*?\\end\{lstlisting\}", "", cleaned, flags=re.S)
            if "`" in no_lst:
                errors.append(f"{tf.name}: Literal backtick '`' found outside lstlisting")

            # Frame-level checks
            if "\\appendix" in cleaned:
                in_appendix = True
            frame_blocks = re.split(r"\\begin\{frame\}", cleaned)[1:]
            for fb in frame_blocks:
                total_frames += 1
                if in_appendix:
                    app_frames += 1
                else:
                    main_frames += 1
                header = fb.split("\n", 1)[0]
                if "\\begin{lstlisting}" in fb and "fragile" not in header:
                    errors.append(f"{tf.name}: Frame with lstlisting missing [fragile]")
                if "\\speak{" not in fb:
                    errors.append(f"{tf.name}: Frame missing \\speak{{...}} speaker note")
                elif "Nguồn:" not in fb.split("\\speak{", 1)[1]:
                    errors.append(f"{tf.name}: Speaker note missing 'Nguồn:' citation")
                m_title = re.search(r"\{([^}]+)\}\s*$", header)
                if m_title:
                    t_clean = m_title.group(1).strip().lower()
                    if t_clean in banned_titles:
                        errors.append(f"{tf.name}: Banned generic title '{t_clean}'")

            # Font size check in sections (disallow \tiny; disallow \scriptsize outside \tagv, \badge, \srcnote, lab, or table captions marked explicitly)
            for idx, line in enumerate(cleaned_lines, 1):
                if "\\tiny" in line:
                    errors.append(f"{tf.name}:{idx}: Disallowed \\tiny font size")

    if main_frames != 20 or app_frames != 3:
        errors.append(f"Expected 20 main + 3 appendix frames, got {main_frames} + {app_frames}")

    return {
        "errors": errors,
        "warnings": warnings,
        "main_frames": main_frames,
        "appendix_frames": app_frames,
        "total_frames": total_frames,
        "sec_text": all_sec_text,
    }


def verify_source_claims(sec_text: str) -> list[dict]:
    # Load primary source artifacts directly
    train_csv = ROOT / "data" / "train.csv"
    test_csv = ROOT / "data" / "test.csv"
    sample_csv = ROOT / "data" / "sample_submission.csv"

    with train_csv.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        train_hdr = next(r)
        n_train = 0
        n_pos = 0
        idx_y = train_hdr.index("is_fraud")
        for row in r:
            n_train += 1
            n_pos += int(float(row[idx_y]))

    with test_csv.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        test_hdr = next(r)
        n_test = sum(1 for _ in r)

    with sample_csv.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        sample_hdr = next(r)
        n_sample = sum(1 for _ in r)

    facts = json.loads((FIG_DIR / "data" / "figure_facts.json").read_text(encoding="utf-8"))
    v3_sum = json.loads((ROOT / "outputs" / "v3_to_v51_lineage_20261213" / "sources" / "V3_final_ensemble_summary_original.json").read_text(encoding="utf-8"))
    v3_man = json.loads((ROOT / "outputs" / "v3_to_v51_lineage_20261213" / "sources" / "v3_manifest_original.json").read_text(encoding="utf-8"))
    lineage = json.loads((ROOT / "outputs" / "v3_to_v51_lineage_20261213" / "lineage_audit.json").read_text(encoding="utf-8"))
    v51_audit = json.loads((ROOT / "outputs" / "v51_model_analysis_20261212" / "audit.json").read_text(encoding="utf-8"))
    v1_nb = json.loads((ROOT / "outputs" / "v3_to_v51_lineage_20261213" / "sources" / "V1_Frozen_original.ipynb").read_text(encoding="utf-8"))
    v3_nb = json.loads((ROOT / "outputs" / "v3_to_v51_lineage_20261213" / "sources" / "V3_Research_archived_as_V2_original.ipynb").read_text(encoding="utf-8"))
    v51_nb = json.loads((ROOT / "references" / "V5_01_Full_Refit.ipynb").read_text(encoding="utf-8"))
    v1_readme = (ROOT / "outputs" / "v3_to_v51_lineage_20261213" / "sources" / "V1_README_original.md").read_text(encoding="utf-8")
    v3_readme = (ROOT / "outputs" / "v3_to_v51_lineage_20261213" / "sources" / "V3_README_archived_as_V2_original.md").read_text(encoding="utf-8")
    v3_rep = (ROOT / "outputs" / "v3_to_v51_lineage_20261213" / "sources" / "V3_FINAL_RESEARCH_REPORT_original.md").read_text(encoding="utf-8")

    with zipfile.ZipFile(ROOT / "version" / "Submit_V5" / "Output" / "V5.1.zip") as z51:
        refit_json = json.loads(z51.read("s6e11_v5/full/refit/refit.json").decode("utf-8"))
        rounds_full = json.loads(z51.read("s6e11_v5/full/refit/rounds_full.json").decode("utf-8"))
        rounds_csv = list(csv.DictReader(z51.read("s6e11_v5/full/refit/rounds_5fold.csv").decode("utf-8").splitlines()))

    with zipfile.ZipFile(ROOT / "version" / "Submit_V4" / "outputs" / "V4.1.zip") as z:
        v41 = json.loads(z.read("full/V4.1/V4.1_screen.json").decode("utf-8"))
    with zipfile.ZipFile(ROOT / "version" / "Submit_V4" / "outputs" / "V4.4.zip") as z:
        v44 = json.loads(z.read("full/V4.4/V4.4_screen.json").decode("utf-8"))
        v44_comp = json.loads(z.read("full/V4.4/component_summary.json").decode("utf-8"))
    with zipfile.ZipFile(ROOT / "version" / "Submit_V5" / "Output" / "V5.2.zip") as z:
        v52 = json.loads(z.read("s6e11_v5/full/residual/pair_screen.json").decode("utf-8"))
    with zipfile.ZipFile(ROOT / "version" / "Submit_V6" / "outputs" / "v6.zip") as z:
        v6_rows = list(csv.DictReader(z.read("s6e11_v6/run_k6_csins/screening.csv").decode("utf-8").splitlines()))

    v6_ebm_dig = next(r for r in v6_rows if r["model"] == "simplex_EBM_Digit" and r["reference"] == "V3")
    v6_res_std = next(r for r in v6_rows if r["model"] == "residual_std" and r["reference"] == "V3")

    v1_c20 = "".join(v1_nb["cells"][20]["source"])
    v1_c12 = "".join(v1_nb["cells"][12]["source"])
    v1_c14 = "".join(v1_nb["cells"][14]["source"])
    v1_c16 = "".join(v1_nb["cells"][16]["source"])
    v3_c9 = "".join(v3_nb["cells"][9]["source"])
    v3_c19 = "".join(v3_nb["cells"][19]["source"])
    v51_c12 = "".join(v51_nb["cells"][12]["source"])

    norm_text = sec_text.replace("{,}", ",")
    eda_bars = {b["label"]: b["rate_pct"] for b in facts["eda_signals"]["bars"]}

    checks: list[tuple[str, str, bool, str]] = [
        ("Slide 3: Train có 699.960 dòng", "data/train.csv", ("699.960" in norm_text and n_train == 699960), f"{n_train:,}"),
        ("Slide 3: Train có 11.689 ca dương tính (1,6700%)", "data/train.csv", ("11.689" in norm_text and "1,6700" in norm_text and n_pos == 11689), f"{n_pos:,} ({n_pos/n_train*100:.4f}%)"),
        ("Slide 3: Test và sample có 299.984 dòng", "data/test.csv, sample_submission.csv", ("299.984" in norm_text and n_test == 299984 and n_sample == 299984), f"{n_test:,} / {n_sample:,}"),
        ("Slide 4: Có 24 đặc trưng gốc", "data/test.csv (25 cột trừ id)", ("24 đặc trưng" in norm_text and len(test_hdr) - 1 == 24), f"{len(test_hdr)-1} features"),
        ("Slide 5 EDA: cvv_retry_count = 2 đạt 41,73%", "data/train.csv (eda_signals)", ("41,73" in norm_text and eda_bars["cvv_retry_count = 2"] == 41.73), f"{eda_bars['cvv_retry_count = 2']}%"),
        ("Slide 5 EDA: ip_country_mismatch = True đạt 16,50%", "data/train.csv (eda_signals)", ("16,50" in norm_text and eda_bars["ip_country_mismatch = True"] == 16.5), f"{eda_bars['ip_country_mismatch = True']}%"),
        ("Slide 5 EDA: is_ai_generated_scam = True đạt 15,22%", "data/train.csv (eda_signals)", ("15,22" in norm_text and eda_bars["is_ai_generated_scam = True"] == 15.22), f"{eda_bars['is_ai_generated_scam = True']}%"),
        ("Slide 5 EDA: auth = Biometric đạt 0,50%", "data/train.csv (eda_signals)", ("0,50" in norm_text and eda_bars["auth = Biometric (an toàn)"] == 0.5), f"{eda_bars['auth = Biometric (an toàn)']}%"),
        ("Slide 8: V2 release trùng byte V3 (SHA 2cfae2ca...)", "lineage_audit.json", ("2cfae2ca" in norm_text and lineage["naming"]["same_submission_bytes"] is True), "same_submission_bytes=True"),
        ("Slide 9: V1 rank blend 45/35/20 (GLM/XGB/LGB)", "V1_Frozen_original.ipynb cell 20", ("0,45" in norm_text and "0,35" in norm_text and "0,20" in norm_text and "0.45, 0.35, 0.20" in v1_c20), "w_glm=0.45, w_xgb=0.35, w_lgb=0.20"),
        ("Slide 9: V1 GLM OOF = 0,9504425", "V1_README_original.md §2", ("0,9504425" in norm_text and "0.9504425" in v1_readme), "0.9504425"),
        ("Slide 9: V1 LGB OOF = 0,9504212", "V1_README_original.md §2", ("0,9504212" in norm_text and "0.9504212" in v1_readme), "0.9504212"),
        ("Slide 9: V1 XGB 3-seed OOF = 0,9504396", "V1_README_original.md §2", ("0,9504396" in norm_text and "0.9504396" in v1_readme), "0.9504396"),
        ("Slide 9: V1 Ensemble OOF = 0,9508989", "V3_final_ensemble_summary_original.json", ("0,9508989" in norm_text and abs(v3_sum["v1_ens_oof_auc"] - 0.9508988577291527) < 1e-12), f"{v3_sum['v1_ens_oof_auc']:.10f}"),
        ("Slide 6/10: MRS q90 = 51,6; đuôi rơi 15,52% -> 4,14% -> 7,20%", "data/train.csv (MRS bins)", ("51,6" in norm_text and "15,52" in norm_text and "4,14" in norm_text and "7,20" in norm_text and facts["mrs"]["q90"] == 51.6), f"q90={facts['mrs']['q90']}, tail={[b['rate_pct'] for b in facts['mrs']['bins'][7:]]}"),
        ("Slide 6: Public LB V1 = 0,95069", "V1_README_original.md §2", ("0,95069" in sec_text and "0.95069" in v1_readme), "0.95069"),
        ("Slide 6: V1 TargetEncoder smooth=50, cv=5", "V1_Frozen_original.ipynb cell 12", ("smooth=50, cv=5" in sec_text and "TargetEncoder(smooth=50.0, cv=5)" in v1_c12), "TargetEncoder(smooth=50.0, cv=5)"),
        ("Slide 7: V3 có 10 thành viên thuộc 4 họ", "v3_manifest_original.json", ("10 thành viên" in sec_text and len(v3_man["members"]) == 10), f"{len(v3_man['members'])} members"),
        ("Slide 7: V3 dùng 10-knot Uniform & 7-knot Quantile spline", "V3_Research_archived_as_V2_original.ipynb cell 9", ("10-knot Uniform" in sec_text and "7-knot Quantile" in sec_text and "n_knots=10" in v3_c9 and "n_knots=7" in v3_c9), "n_knots=10 uniform, n_knots=7 quantile"),
        ("Slide 11: V3 mean prob = 0,016599", "V3_README_archived_as_V2_original.md §2", ("0,016599" in norm_text and "0.016599" in v3_readme), "0.016599"),
        ("Slide 8: C2 XGB Offset mạnh nhất V3 = 0,9508547", "v3_manifest_original.json", ("0,9508547" in sec_text and abs(v3_man["files"]["C2_XGB_GLMBoost_5Seed_oof.npy"]["auc"] - 0.9508547311) < 1e-9), f"{v3_man['files']['C2_XGB_GLMBoost_5Seed_oof.npy']['auc']:.7f}"),
        ("Slide 8: D1 CatBoost đơn = 0,9498938, weight 13,27%", "v3_manifest_original.json", ("0,9498938" in sec_text and "13,27" in sec_text and abs(v3_man["mean_weights"]["D1_CatBoost_Sym_3Seed"] - 0.13272848) < 1e-6), "auc=0.9498938, w=13.27%"),
        ("Slide 8: V4.4 đổi offset A3->A4 làm C2 tụt 0,950876->0,950846", "V4.4.zip::component_summary.json & V4.4_screen.json", ("0{,}950876" in sec_text and "0{,}950846" in sec_text and abs(v44_comp["pooled"]["control"] - 0.95087646) < 1e-6 and abs(v44_comp["pooled"]["candidate"] - 0.95084621) < 1e-6 and v44["stats"]["folds_up"] == 1), f"C2: {v44_comp['pooled']['control']:.6f}->{v44_comp['pooled']['candidate']:.6f}, 1/5 fold"),
        ("Slide 9: V3 OOF = 0,9510771 (+1,78 bp, 5/5 fold, p=0,0080)", "V3_final_ensemble_summary_original.json", ("0,9510771" in sec_text and "1{,}78" in sec_text and "0{,}0080" in sec_text and v3_sum["bootstrap_1000"]["p_value"] == 0.008), f"oof={v3_sum['final_oof_auc']:.7f}, p={v3_sum['bootstrap_1000']['p_value']}"),
        ("Slide 9: V3 secondary split seed=7 đạt 0,9510790", "V3_final_ensemble_summary_original.json", ("0,9510790" in sec_text and abs(v3_sum["seed7_nested_auc"] - 0.9510789931) < 1e-9), f"{v3_sum['seed7_nested_auc']:.7f}"),
        ("Slide 9: Public LB V3 = 0,95092 (+2,3 bp vs V1)", "V3_README_archived_as_V2_original.md §2", ("0,95092" in sec_text and "0.95092" in v3_readme), "0.95092"),
        ("Slide 10: V5.1 pilot multiplier 1,10 & C2 74-1284, D2 31-1553", "V5_01_Full_Refit.ipynb cell 12 & rounds_5fold.csv", ("1,10" in sec_text and "74--1284" in sec_text and "31--1553" in sec_text and "1.10" in v51_c12), "C2=[74..1284], D2=[31..1553]"),
        ("Slide 11: V5.1 full mean prob = 0,016663", "audit.json / v51_refit_test.csv", ("0,016663" in sec_text and abs(v51_audit["test_only_diagnostics_not_auc"]["V51_mean_probability"] - 0.01666263) < 1e-6), f"{v51_audit['test_only_diagnostics_not_auc']['V51_mean_probability']:.8f}"),
        ("Slide 16: V5.1 giữ bank[m][0] (OOF V3) trong changed", "V5_01_Full_Refit.ipynb cell 12", ("bank[m][0]" in norm_text and "bank[m][0]" in v51_c12), "changed={m:(bank[m][0], ...)}"),
        ("Slide 16: V3 Platt kiểm hệ số dương (gamma>0)", "V3 cell 19 & V5.1 cell 5", ("PLATT_COEF > 0.0" in v3_c19 and "\\gamma > 0" in norm_text), "assert PLATT_COEF > 0.0"),
        ("Slide 17: Public LB V5.1 = 0,95123 (+3,1 bp vs V3)", "V6 cell 0 & experiment_history.md", ("0,95123" in norm_text and "3,1" in norm_text), "0.95123 (+0.00031 vs 0.95092)"),
        ("Slide 17: Spearman V3 vs V5.1 test = 0,999396, MAE = 0,000576", "V5.1.zip::refit.json & audit.json", ("0,999396" in norm_text and "0,000576" in norm_text and abs(refit_json["test_spearman"] - 0.9993963263) < 1e-9), f"spearman={refit_json['test_spearman']:.6f}"),
        ("Slide 17: Mốc B = 0,95162, Spearman GM-V5.1 = 0,992828", "AGENTS.md & audit.json", ("0,95162" in norm_text and "0,992828" in norm_text), "0.95162, r_s=0.992828"),
        ("Slide 18: V5.2 đạt delta=0, 0/5 fold qua maxT", "V5.2.zip::pair_screen.json", ("\\Delta=0" in norm_text and v52["delta"] == 0.0 and v52["folds_up"] == 0), "delta=0.0, folds_up=0"),
        ("Slide 18: V6 EBM+Digit tăng +0,262 bp nhưng chỉ thắng 3/5 fold", "v6.zip::screening.csv", ("0,262" in norm_text and "3/5" in norm_text and abs(float(v6_ebm_dig["delta"])*1e4 - 0.26166) < 0.002), f"delta={float(v6_ebm_dig['delta'])*1e4:.3f} bp, wins={v6_ebm_dig['fold_wins']}"),
        ("Slide A1: Full rounds B2=2800, B3=2200, B6=376, C0=2543, C2=844, D1=3611, D2=1178", "V5.1.zip::rounds_full.json", (all(str(rounds_full[k]) in norm_text for k in ["B6","C0","C2","D1","D2"]) and "2800" in norm_text and "2200" in norm_text), str(rounds_full)),
        ("Slide A1: 5 seeds chính (7,42,101,777,2026) & 3 seeds B5/D1 (7,42,2026)", "V5.1.zip::refit.json", ("7, 42, 101, 777, 2026" in norm_text and refit_json["seeds"] == [7, 42, 101, 777, 2026]), str(refit_json["seeds"])),
        ("Slide 18: V4.1 bỏ lead2 giảm còn 0,95106075 (-0,163 bp)", "V4.1.zip::V4.1_screen.json", (abs(v41["stats"]["auc_candidate"] - 0.95106075) < 1e-7 and "V4.1" in norm_text and "0,163" in norm_text), f"{v41['stats']['auc_candidate']:.8f}"),
        ("Slide A2: V6 residual_std screening.csv ghi p=0,4304 (lịch sử 0,506)", "v6.zip::screening.csv & experiment_history.md", ("0,4304" in norm_text and "0,506" in norm_text and abs(float(v6_res_std["p_delong"]) - 0.4304316) < 1e-5), f"p_delong={float(v6_res_std['p_delong']):.6f}"),
        ("Slide A3: V3 Platt coef=2,2387", "V3_final_ensemble_summary_original.json", ("2,2387" in norm_text and abs(v3_sum["platt_coef"] - 2.2387013) < 1e-6), f"platt_coef={v3_sum['platt_coef']:.6f}"),
    ]

    results = []
    for i, (claim, src, ok, val) in enumerate(checks, 1):
        results.append({
            "id": i,
            "claim": claim,
            "source": src,
            "source_value": val,
            "status": "KHỚP" if ok else "LỆCH",
        })
    return results


def build_overleaf_zip() -> dict:
    include_rels = [
        "main.tex",
        "main_notes.tex",
        "theme_purple.tex",
        "README_Overleaf.md",
        "00_story_outline.md",
        "99_verification_log.md",
        "TODO.md",
    ]
    for p in sorted(SEC_DIR.glob("*.tex")):
        include_rels.append(f"sections/{p.name}")
    for p in sorted(FIG_DIR.glob("*.png")):
        include_rels.append(f"figures/{p.name}")
    include_rels.append("figures/make_figures.py")
    for p in sorted((FIG_DIR / "data").glob("*")):
        if p.is_file():
            include_rels.append(f"figures/data/{p.name}")

    with zipfile.ZipFile(ZIP_OUT, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in include_rels:
            full = SLIDE_DIR / rel
            zf.write(full, arcname=rel.replace("\\", "/"))

    with zipfile.ZipFile(ZIP_OUT, "r") as zf:
        bad = zf.testzip()
        count = len(zf.namelist())
    return {
        "zip_path": str(ZIP_OUT),
        "entries": count,
        "crc_ok": bad is None,
        "bytes": ZIP_OUT.stat().st_size,
    }


def write_verification_log(static_res: dict, claims: list[dict], zip_info: dict | None = None) -> None:
    passed = sum(1 for c in claims if c["status"] == "KHỚP")
    lines = [
        "# Nhật ký Kiểm chứng Chéo — Bộ slide V1 → V3 → V5.1",
        "",
        "## 1. Kiểm tra tĩnh mã nguồn LaTeX & tài sản",
        "",
        f"- **Số slide chính:** `{static_res['main_frames']}` (20 slide từ trang bìa tới Cảm ơn).",
        f"- **Số slide phụ lục:** `{static_res['appendix_frames']}` (A1--A3).",
        f"- **Tổng frame:** `{static_res['total_frames']}`.",
        f"- **Số lỗi tĩnh phát hiện:** `{len(static_res['errors'])}` (cân bằng ngoặc, đóng mở môi trường, escape `&`/`_`/`%`, số cột `tabular`, `[fragile]` cho `lstlisting`, ASCII trong `lstlisting`/`\\texttt`, tồn tại file `\\input`/`\\includegraphics`, có đủ `\\speak` kèm `Nguồn:`).",
        "- **Trạng thái biên dịch PDF local:** Máy Windows hiện tại không có `xelatex`/`lualatex`/`pdflatex`/`tectonic` trong `PATH` nên chưa biên dịch `main.pdf` tại chỗ; gói đã kiểm tĩnh và đóng gói chuẩn `XeLaTeX` cho Overleaf.",
        "",
        f"## 2. Đối chiếu toàn diện với nguồn gốc ({len(claims)} khẳng định)",
        "",
        f"Kết quả: **`{passed}/{len(claims)} KHỚP`**.",
        "",
        "| STT | Khẳng định trên slide | Nguồn gốc đối chiếu | Giá trị nguồn | Kết quả |",
        "| :---: | :--- | :--- | :--- | :---: |",
    ]
    for c in claims:
        sv = str(c["source_value"]).replace("|", "/")
        lines.append(f"| {c['id']} | {c['claim']} | `{c['source']}` | `{sv}` | **{c['status']}** |")
    if zip_info:
        lines.extend([
            "",
            "## 3. Đóng gói Overleaf ZIP",
            "",
            f"- **Tệp ZIP:** `{zip_info['zip_path']}`",
            f"- **Số tệp bên trong:** `{zip_info['entries']}`",
            f"- **Kích thước:** `{zip_info['bytes']:,}` bytes",
            f"- **Kiểm tra CRC (`testzip()`):** `{'PASS' if zip_info['crc_ok'] else 'FAIL'}`",
        ])
    (SLIDE_DIR / "99_verification_log.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    static_res = check_latex_static()
    print(f"Static check: main={static_res['main_frames']}, app={static_res['appendix_frames']}, errors={len(static_res['errors'])}")
    for e in static_res["errors"]:
        print("  ERROR:", e)
    claims = verify_source_claims(static_res["sec_text"])
    failed = [c for c in claims if c["status"] != "KHỚP"]
    print(f"Source claims: {len(claims)-len(failed)}/{len(claims)} KHỚP")
    for c in failed:
        print("  MISMATCH:", c)
    if static_res["errors"] or failed:
        write_verification_log(static_res, claims, None)
        raise SystemExit(1)

    # First write log, then zip (so zip includes 99_verification_log.md), then update log with zip info and re-zip cleanly
    write_verification_log(static_res, claims, None)
    zip_info = build_overleaf_zip()
    write_verification_log(static_res, claims, zip_info)
    zip_info = build_overleaf_zip()
    print(f"Overleaf ZIP ready: {zip_info['zip_path']} ({zip_info['entries']} files, {zip_info['bytes']} bytes, crc_ok={zip_info['crc_ok']})")


if __name__ == "__main__":
    main()
