"""Kiểm chứng bước 1: nguồn, artifact và notebook00; không huấn luyện mô hình.

Chỉ dùng NumPy/pandas đã có trong Python đi kèm Codex. Notebook00 và runner
được sao nguyên byte vào một workspace tạm BÊN TRONG thư mục báo cáo, để
không ghi đè output cũ. Bản tạm được dọn sau khi giữ lại log và CSV smoke.
"""

from collections import Counter
from pathlib import Path
import ast
import hashlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "reports/deep_dive_models"
EVIDENCE = OUT / "evidence"
VIEWS = EVIDENCE / "source_views"
DOWNLOADS = Path("C:/Users/ADMIN/Downloads")
RESEARCH = DOWNLOADS / "research_v3.zip"
RELEASE = DOWNLOADS / "S6E11_Three_Submitted_Solutions_Archive.zip"
V51_ZIP = ROOT / "version/Submit_V5/Output/V5.1.zip"
PINS = {
    "gm_test.csv": "de75abde42048336046c2400f320ff4deaab00f4194985479f919da2375e9a22",
    "v51_refit_test.csv": "10bb0a14b8a9bb8788e11966e566cc2f5b0fd526d92f633d20b9bfb563ba8816",
}
CHECKS = []
CLAIMS = []
SOURCE_MANIFEST = json.loads((EVIDENCE / "source_manifest.json").read_text(encoding="utf8"))


def digest(path):
    with path.open("rb") as f:
        h = hashlib.file_digest(f, "sha256")
    return h.hexdigest()


def check(name, ok, detail=None):
    CHECKS.append({"name": name, "status": "PASS" if bool(ok) else "FAIL", "detail": detail})
    if not ok:
        raise AssertionError(name)


def source_claim(key, cell1, token, fact):
    entry = SOURCE_MANIFEST["notebooks"][key]
    nb = json.loads(Path(entry["source"]).read_text(encoding="utf8"))
    source = "".join(nb["cells"][cell1 - 1]["source"])
    check(f"code:{key}:c{cell1}:{fact}", token in source)
    pos = source.index(token)
    line = source[:pos].count("\n") + 1
    view_line = entry["cells"][cell1 - 1]["view_start_line"] + line - 1
    CLAIMS.append({"fact": fact, "file": entry["source"], "cell1": cell1, "cell_line": line, "token": token,
                   "view": entry["view"], "view_line": view_line})


def script_claim(filename, token, fact):
    path = VIEWS / filename
    source = path.read_text(encoding="utf-8-sig")
    check(f"code:{filename}:{fact}", token in source)
    line = source[:source.index(token)].count("\n") + 1
    CLAIMS.append({"fact": fact, "file": f"research_v3.zip!research_v3/scripts/{filename}", "cell1": None,
                   "cell_line": line, "token": token, "view": str(path), "view_line": line})


def static_claims():
    facts = [
        ("V1", 3, '"N_FOLDS": 5', "V1 khai báo 5 outer folds"),
        ("V1", 3, '"RANDOM_SEED": 42', "V1 khóa seed chia outer folds bằng 42"),
        ("V1", 3, '"XGB_SEEDS": (7, 42, 2026)', "V1 XGBoost dùng ba seed 7, 42, 2026"),
        ("V1", 13, 'TargetEncoder(smooth=50.0, cv=5)', "GLM V1 dùng TargetEncoder sklearn smooth=50, cv=5"),
        ("V1", 13, 'LogisticRegression(max_iter=500, C=1.0)', "GLM V1 dùng LogisticRegression C=1, max_iter=500"),
        ("V1", 7, 'spline_all = spline_transformer.fit_transform(mrs_combined)', "Spline V1 được fit trước CV trên merchant risk của train+test"),
        ("V1", 15, 'num_leaves=2 ** CONFIG["TREE_DEPTH"]', "LightGBM V1 đặt số lá theo 2 mũ depth"),
        ("V1", 17, 'test_size=0.1', "XGBoost V1 bỏ 10% outer train theo seed khi fit"),
        ("V1", 17, 'booster.predict(dheld, output_margin=True)', "XGBoost V1 xuất margin để lấy trung bình"),
        ("V1", 21, 'w_glm, w_xgb, w_lgb = 0.45, 0.35, 0.20', "V1 có trọng số rank blend 45/35/20"),
        ("V1", 23, 'if b_low_tri > 0.0 and p_val_tri < 0.05:', "V1 dùng gate bootstrap để chọn tri-model hoặc fallback 50/50"),
        ("V1", 25, 'rankdata(test_glm) / n_test', "Output V1 là blend percentile rank"),
        ("V3", 10, 'run_or_load_glm("A3_GLM_Bag5", "A1", 1.0', "Thành viên A3 V3 gọi recipe A1 với C=1"),
        ("V3", 10, 'run_or_load_glm("A4_GLM_Lead2Slim_Bag5", "A4", 0.5', "A4 V3 gọi recipe A4 với C=0,5"),
        ("V3", 10, 'SplineTransformer(n_knots=10, degree=3, knots="uniform"', "GLM V3 có spline cubic uniform 10 knots"),
        ("V3", 10, 'SplineTransformer(n_knots=7, degree=3, knots="quantile"', "GLM V3 có spline cubic quantile 7 knots"),
        ("V3", 10, 'for infold, (in_tr_rel, in_va_rel)', "Margin train V3 được dựng qua inner folds"),
        ("V3", 12, '"num_leaves": 3, "n_estimators": 2800', "B2 V3 là LightGBM 3 lá, 2800 vòng"),
        ("V3", 12, '"num_leaves": 4, "n_estimators": 2200', "B3 V3 là LightGBM 4 lá, 2200 vòng"),
        ("V3", 12, 'oof3 = np.mean([per_seed_oof[s] for s in seeds5 if s in seeds3]', "B5 V3 dùng tập con seed của B6"),
        ("V3", 12, 'oof_s[va_i] = m_va + gbm.predict', "LightGBM offset cộng lại GLM margin khi dự đoán"),
        ("V3", 14, '"grow_policy": "lossguide", "max_leaves": 3', "C0 V3 là XGBoost lossguide tối đa 3 lá"),
        ("V3", 14, 'base_margin=m_tr[fit_rel]', "C2 V3 truyền GLM margin vào DMatrix"),
        ("V3", 16, 'iterations=iters, depth=3, learning_rate=0.03', "D1 V3 là CatBoost depth 3, lr 0,03"),
        ("V3", 16, 'cat_features=cat_feats, baseline=m_tr[fit_rel]', "D2 V3 truyền GLM baseline qua Pool"),
        ("V3", 18, 'method="SLSQP"', "Simplex V3 dùng optimizer SLSQP của SciPy"),
        ("V3", 18, 'a, b = params[k], params[k + 1]', "Fit simplex V3 còn tối ưu scale a và intercept b"),
        ("V3", 18, 'return w / np.sum(w)', "Hàm simplex V3 chỉ trả lại vector trọng số"),
        ("V3", 18, 'best_em = max(ens_results', "V3 chọn cách ensemble theo OOF đã tính"),
        ("V3", 20, 'platt = LogisticRegression(C=10.0, max_iter=1000)', "Platt V3 là logistic regression một đầu vào C=10"),
        ("V3", 20, 'assert PLATT_COEF > 0.0', "V3 yêu cầu slope calibration dương"),
        ("V51", 4, "TASK = 'refit'", "Notebook V5.1 mặc định chạy TASK refit"),
        ("V51", 6, 'if m in ("B2","B3"): a=logit', "Meta V5.1 đổi riêng B2/B3 từ probability sang logit"),
        ("V51", 6, 'w=fit_simplex_logit_weights(x,y_all[tr])', "Meta V5.1 fit weights từ OOF V3"),
        ("V51", 6, 'cal=LogisticRegression(C=10.,max_iter=1000).fit', "V5.1 dùng cùng dạng Platt calibration"),
        ("V51", 11, 'inner_seeds=(42,) if SMOKE else (42,2026)', "Margin full V5.1 dùng hai inner seeds khi FULL"),
        ("V51", 13, 'round(1.10*pilots[m].median())', "Số vòng V5.1 bằng round của 1,10 nhân median pilot"),
        ("V51", 13, 'pred["B5"].append(values["B6"])', "V5.1 tái dùng prediction B6 để dựng B5"),
        ("V51", 13, 'changed={m:(bank[m][0],np.mean(pred[m],axis=0))', "V5.1 giữ nguyên OOF V3 và thay phần test bằng full refit"),
        ("V51", 16, 'full_refit(); return', "Nhánh refit V5.1 return trước all_variants"),
    ]
    for args in facts:
        source_claim(*args)
    script_claim("exp_d_cat_ebm.py", 'hgb = HistGradientBoostingClassifier(', "D3 thực sự là HistGradientBoosting sklearn, không phải EBM interpret")
    script_claim("exp_e_ensemble.py", 'clf = LogisticRegression(C=C_lr, max_iter=1000)', "V3 research có logistic stacking thay thế simplex")
    script_claim("exp_e_ensemble.py", 'def hill_climb_ranks(', "V3 research có greedy hill climbing trọng số")
    script_claim("exp_e_ensemble.py", '"oof_g": stats.norm.ppf', "V3 research có Gaussian rank transform")
    script_claim("exp_e_ensemble.py", 'if best_drop_delta >= -3e-6:', "Pruning research cho phép loại thành viên nếu delta ít nhất -3e-6")


def source_integrity():
    protected = [ROOT / "AGENTS.md", ROOT / "START_HERE.md", ROOT / "reports/V1_V3_V51_Canonical_Flow_20261213.md",
                 ROOT / "notebooks/run_smoke.py", ROOT / "S6E11_Final_Results_95.237.zip", RESEARCH, RELEASE, V51_ZIP]
    protected.extend(Path(e["source"]) for e in SOURCE_MANIFEST["notebooks"].values())
    protected.extend(ROOT / "kaggle_inputs" / x for x in PINS)
    before = {str(p): digest(p) for p in protected}
    for name, entry in SOURCE_MANIFEST["notebooks"].items():
        check(f"source snapshot:{name}", before[entry["source"]] == entry["sha256"])
    for name, pin in PINS.items():
        check(f"pinned CSV:{name}", before[str(ROOT / "kaggle_inputs" / name)] == pin)
    return before


def audit_artifacts():
    records = {}
    with zipfile.ZipFile(RESEARCH) as z:
        manifest = json.loads(z.read("research_v3/checkpoints/v3_final_artifacts/v3_manifest.json"))
        summary = json.loads(z.read("research_v3/final_ensemble_summary.json"))
        check("manifest members = summary members", manifest["members"] == summary["members"])
        nb3 = json.loads(Path(SOURCE_MANIFEST["notebooks"]["V3"]["source"]).read_text(encoding="utf8"))
        tree = ast.parse("".join(nb3["cells"][17]["source"]))
        members = next(ast.literal_eval(a.value) for a in tree.body if isinstance(a, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "MEMBERS" for t in a.targets))
        check("V3 code members = manifest members", members == manifest["members"] and len(members) == 10)
        nb51 = json.loads(Path(SOURCE_MANIFEST["notebooks"]["V51"]["source"]).read_text(encoding="utf8"))
        tree = ast.parse("".join(nb51["cells"][3]["source"]))
        short = next(ast.literal_eval(a.value) for a in tree.body if isinstance(a, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "SHORT" for t in a.targets))
        check("V51 SHORT = V3 members", short == [m.split("_")[0] for m in members])
        for name, meta in manifest["files"].items():
            raw = z.read("research_v3/checkpoints/v3_final_artifacts/" + name)
            check(f"bank SHA:{name}", hashlib.sha256(raw).hexdigest() == meta["sha256"])
            if name.endswith(".npy"):
                a = np.load(io.BytesIO(raw), allow_pickle=False)
                check(f"bank shape/finite:{name}", a.shape == (699960 if "_oof" in name else 299984,) and np.isfinite(a).all())
                scale = "probability" if name.startswith(("B2_", "B3_")) else "margin"
                if scale == "probability":
                    check(f"bank probability:{name}", ((a >= 0) & (a <= 1)).all())
                records[name] = {"shape": list(a.shape), "dtype": str(a.dtype), "scale_from_code": scale, "min": float(a.min()), "max": float(a.max())}
            else:
                with np.load(io.BytesIO(raw), allow_pickle=False) as f:
                    expected = {f"margin_{part}_f{fold}" for fold in range(5) for part in ("tr", "va", "te")}
                    check("clean margins has 15 fold arrays", set(f.files) == expected)
                    check("clean margins all finite", all(np.isfinite(f[k]).all() for k in f.files))
        logs = [json.loads(x) for x in z.read("research_v3/logs/experiments.jsonl").decode("utf-8-sig").splitlines() if x.strip()]
        base_logs = [x for x in logs if x["exp_id"] != "V3_Final_Ensemble"]
        check("17 research base variants recorded", len(base_logs) == len({x["exp_id"] for x in base_logs}) == 17)
        check("D3 historical checkpoint exists", "research_v3/checkpoints/D3_HistGBDT_3Seed_oof.npy" in z.namelist())
        check("C1/D3 absent final members", not any(m.startswith(("C1_", "D3_")) for m in members))
        records["research_log"] = [{"exp_id": x["exp_id"], "pooled_oof_auc_recorded": x["pooled_oof_auc"], "source_line": i + 1} for i, x in enumerate(logs)]
        records["manifest_final_oof_auc_recorded"] = manifest["final_oof_auc"]
        records["members"] = members
        v3_csv = z.read("research_v3/submission_v3.csv")
        with zipfile.ZipFile(RELEASE) as rel:
            check("research V3 CSV = release V2 CSV bytes", v3_csv == rel.read("final_release/V2/submission.csv"))
            check("release GM CSV = pinned A bytes", hashlib.sha256(rel.read("final_release/Grandmaster/submission.csv")).hexdigest() == PINS["gm_test.csv"])
            records["V1_submission"] = audit_csv(rel.read("final_release/V1/submission.csv"), "V1 final CSV")
        records["V3_submission"] = audit_csv(v3_csv, "V3 final CSV")
    with zipfile.ZipFile(V51_ZIP) as z:
        raw = z.read("s6e11_v5/full/refit/submission_v5_full_refit.csv")
        check("V51 full CSV matches pin", hashlib.sha256(raw).hexdigest() == PINS["v51_refit_test.csv"])
        records["V51_submission"] = audit_csv(raw, "V51 full CSV")
        rounds = json.loads(z.read("s6e11_v5/full/refit/rounds_full.json"))
        pilots = pd.read_csv(io.BytesIO(z.read("s6e11_v5/full/refit/rounds_5fold.csv")), index_col=0)
        computed = {m: int(max(1, round(1.10 * pilots[m].median()))) for m in pilots}
        check("V51 stored rounds = formula from five pilots", computed == rounds)
        meta = json.loads(z.read("s6e11_v5/full/refit/refit.json"))
        check("V51 run records full train and five seeds", meta["train_rows"] == 699960 and meta["seeds"] == [7, 42, 101, 777, 2026] and meta["smoke"] is False)
        records["full_rounds"] = rounds
        seed_counts = Counter()
        seed_files = [x for x in z.namelist() if "/refit100_seed_" in x]
        check("five refit seed checkpoints", len(seed_files) == 5)
        for name in seed_files:
            with np.load(io.BytesIO(z.read(name)), allow_pickle=False) as f:
                check(f"refit seed finite/shape:{Path(name).name}", all(f[k].shape == (299984,) and np.isfinite(f[k]).all() for k in f.files))
                seed_counts.update(f.files)
        check("refit member seed counts", dict(seed_counts) == {"A4": 5, "B2": 5, "B3": 5, "B6": 5, "C0": 5, "C2": 5, "D1": 3, "D2": 5})
        records["refit_seed_array_counts"] = dict(seed_counts)
        records["V51_has_own_oof_artifact"] = any("oof" in x.lower() for x in z.namelist())
    return records


def audit_csv(raw, label):
    frame = pd.read_csv(io.BytesIO(raw), float_precision="round_trip")
    ids = pd.read_csv(ROOT / "data/sample_submission.csv", usecols=["id"]).id
    check(f"CSV schema/ID/probability:{label}", list(frame.columns) == ["id", "is_fraud"] and len(frame) == 299984
          and frame.id.is_unique and frame.id.notna().all() and np.array_equal(frame.id, ids)
          and np.isfinite(frame.is_fraud).all() and frame.is_fraud.between(0, 1).all())
    return {"rows": len(frame), "columns": list(frame.columns), "min": float(frame.is_fraud.min()), "max": float(frame.is_fraud.max()),
            "mean": float(frame.is_fraud.mean()), "sha256": hashlib.sha256(raw).hexdigest()}


def smoke00():
    target = EVIDENCE / "smoke"
    target.mkdir(exist_ok=True)
    started = time.perf_counter()
    env = dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="", FORCE_CPU="1",
               OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2", NUMEXPR_NUM_THREADS="2")
    with tempfile.TemporaryDirectory(prefix="_temporary_smoke_", dir=EVIDENCE) as temp:
        shadow = Path(temp).resolve()
        check("temporary smoke stays in report folder", shadow.is_relative_to(OUT.resolve()))
        (shadow / "notebooks").mkdir()
        (shadow / "smoke_inputs").mkdir()
        for rel in ["notebooks/run_smoke.py", "notebooks/00_GM80_V51_20.ipynb", "smoke_inputs/gm_test.csv", "smoke_inputs/v51_refit_test.csv", "smoke_inputs/sample_submission.csv"]:
            shutil.copyfile(ROOT / rel, shadow / rel)
            check(f"smoke copy same bytes:{rel}", digest(ROOT / rel) == digest(shadow / rel))
        cmd = [sys.executable, "-X", "utf8", str(shadow / "notebooks/run_smoke.py"), str(shadow / "notebooks/00_GM80_V51_20.ipynb"), "--timeout", "300"]
        result = subprocess.run(cmd, cwd=shadow, env=env, capture_output=True, text=True, encoding="utf8", timeout=310)
        (target / "smoke_stdout.txt").write_text(result.stdout + result.stderr, encoding="utf8")
        check("baseline00 fresh process EXIT0 and mode SMOKE", result.returncode == 0 and "Mode: SMOKE" in result.stdout)
        for file in (shadow / "outputs/smoke").glob("*.csv"):
            shutil.copyfile(file, target / file.name)
    sample = pd.read_csv(ROOT / "smoke_inputs/sample_submission.csv")
    gm = pd.read_csv(ROOT / "smoke_inputs/gm_test.csv", float_precision="round_trip").set_index("id").loc[sample.id, "is_fraud"].to_numpy()
    raw_v51 = pd.read_csv(ROOT / "smoke_inputs/v51_refit_test.csv", float_precision="round_trip")
    check("V51 fixture is shuffled", not np.array_equal(raw_v51.id, sample.id))
    v51 = raw_v51.set_index("id").loc[sample.id, "is_fraud"].to_numpy()
    eps = 1e-10
    def z(p):
        p = np.clip(p, eps, 1 - eps)
        return np.log(p) - np.log1p(-p)
    b = 1 / (1 + np.exp(-(0.8 * z(gm) + 0.2 * z(v51))))
    expected = {"baseline_grandmaster": gm, "submission": b, "candidate_probability_80_20": 0.8 * gm + 0.2 * v51}
    errors = {}
    for name, pred in expected.items():
        f = pd.read_csv(target / f"smoke_{name}.csv", float_precision="round_trip")
        check(f"smoke CSV schema/ID/range:{name}", list(f.columns) == ["id", "is_fraud"] and len(f) == 512 and f.id.is_unique
              and f.id.notna().all() and np.array_equal(f.id, sample.id) and np.isfinite(f.is_fraud).all() and f.is_fraud.between(0, 1).all())
        err = float(np.max(np.abs(f.is_fraud.to_numpy() - pred)))
        check(f"smoke CSV formula:{name}", err < 1e-12)
        errors[name] = err
    return {"rows": 512, "mode": "SMOKE", "accelerator": "CPU", "models_fit": 0, "elapsed_seconds": time.perf_counter() - started,
            "formula_max_abs_errors": errors, "runner_copied_byte_for_byte": True, "notebook_copied_byte_for_byte": True,
            "output_directory": str(target)}


def write_report(result):
    report = OUT / "99_verification_log.md"
    rows = ["# Kiểm chứng cho bước 1 — kiểm kê mô hình", "",
            "**[Từ repo]** Phạm vi hiện tại là bảng kiểm kê; các bài giảng, bài tính và bộ tự kiểm tra của bước 2–5 chưa được tạo. `PASS` dưới đây chỉ xác nhận đúng phép đọc/đối chiếu đã chạy, không xác nhận train FULL hoặc validation không leakage.", "",
            "Mục lục: [Khẳng định code](#source-claims) · [Artifact và smoke](#artifact-smoke) · [Lệnh tái lập](#commands) · [Giới hạn](#limits). Đọc cùng [bảng kiểm kê](00_model_inventory.md) và [danh sách file](README.md).", "",
            "**[Từ repo]** Quy ước cell: bắt đầu từ 1, tính cả Markdown. Dòng tính trong source của cell. Bản `source_views` chỉ nối code với tiêu đề cell để mở và tìm kiếm; không chạy các bản này.", "",
            '<a id="source-claims"></a>',
            "## Khẳng định đối chiếu trực tiếp với code", "",
            "| STT | Khẳng định | Nguồn gốc và liên kết đến bản code có số dòng | Kiểm tra |", "| ---: | --- | --- | --- |"]
    for i, c in enumerate(CLAIMS, 1):
        path = Path(c["view"])
        rel = path.relative_to(OUT).as_posix()
        locator = f"cell {c['cell1']}, dòng {c['cell_line']}" if c["cell1"] else f"dòng {c['cell_line']}"
        rows.append(f"| {i} | [Từ repo] {c['fact']} | `{Path(c['file']).name}`, {locator}; [bản đọc]({rel}#L{c['view_line']}) | PASS — source |")
    rows += ["", '<a id="artifact-smoke"></a>', "## Kiểm tra artifact và baseline smoke thực sự đã chạy", "",
             f"**[Từ repo]** Process audit kết thúc EXIT0; {len(CHECKS)} phép kiểm PASS, gồm {len(CLAIMS)} khẳng định code. File máy đọc được: [inventory_audit.json](evidence/inventory_audit.json). Tổng thời gian script: {result['elapsed_seconds']:.3f} giây.", "",
             "**[Từ repo]** Đối chiếu đúng 21 file frozen bank theo SHA manifest; 20 vector OOF/test có shape lần lượt 699.960/299.984, finite; bốn vector B2/B3 ở [0,1]. Margin bank có đủ 15 array cho 5 folds. Chỉ đọc artifact, không fit meta và không tính lại ROC-AUC.", "",
             "**[Từ repo]** Research V3 và release V2 có submission trùng byte. CSV V1/V3/V5.1 đều có 299.984 ID duy nhất, đúng thứ tự/tập ID của sample_submission và hai cột id,is_fraud, finite, trong [0,1]. Hai SHA pin A/V5.1 được xác nhận. CSV V1 là rank score theo code; kiểm tra khoảng [0,1] không biến nó thành xác suất đã hiệu chuẩn.", "",
             f"**[Từ repo]** Notebook00 chạy trên bản sao nguyên byte bằng runner nguyên byte trong process mới; CPU, 512 ID test thật, không train; {result['smoke']['elapsed_seconds']:.3f} giây gồm sao chép/đọc lại. Cả ba CSV smoke đã đọc lại và kiểm schema/ID/thứ tự/finite/range/công thức. Max sai số logit blend: {result['smoke']['formula_max_abs_errors']['submission']:.17g}. Fixture V5.1 bị xáo thứ tự thật. [stdout](evidence/smoke/smoke_stdout.txt).", "",
             "**[Từ repo]** Tất cả bản sao tạm và output của lượt này nằm trong reports/deep_dive_models/. Không sửa notebook, CSV, ZIP hoặc report cũ. Trước/sau các nguồn được bảo vệ khớp SHA. Workspace tạm của smoke được tự dọn; chỉ giữ log và output CSV.", "",
             '<a id="commands"></a>', "## Lệnh tái lập", "", "**[Từ repo]** Hai lệnh dưới đây là lệnh đã chạy, mỗi lệnh là process mới. Python mặc định C:/Python314 không có NumPy/pandas; script audit dùng Python đi kèm Codex có sẵn hai package này. Không cài package.", "", "```powershell",
             "python -X utf8 reports/deep_dive_models/labs/inspect_sources.py",
             f"& '{Path(sys.executable).as_posix()}' -X utf8 reports/deep_dive_models/labs/verify_inventory.py",
             "```", "", '<a id="limits"></a>', "## Phần chưa chạy / thiếu dữ liệu", "",
             "**[Từ repo]** Không chạy notebook tham chiếu, model training, optimizer simplex, calibration hoặc bootstrap mới; không tạo OOF mới. Không gọi Kaggle CLI/API/browser. Không có runs/; lịch sử đọc từ ZIP, outputs/ và reports/. Không dùng smoke AUC để chọn mô hình.", "",
             "**[Từ repo]** ⚠️ KHÔNG TÌM THẤY source gốc các nhánh legacy E0–E7 trong research_v3.zip; E3.2/E4.3/E5.1e/E6/E7 chỉ được xác nhận ở cấp tài liệu audit. ⚠️ KHÔNG TÌM THẤY OOF riêng của policy V5.1 full refit trong V5.1.zip. Chi tiết và phân biệt phạm vi tại [00_model_inventory.md](00_model_inventory.md).", "",
             "**[Từ repo]** Lần chạy đầu inspect_sources.py lỗi tên encoding `utf8-sig`; đã sửa thành `utf-8-sig` và chạy lại process mới EXIT0. Chỉ lần thành công được ghi PASS. Đây là lỗi công cụ đọc nguồn mới, không phải lỗi notebook gốc.", ""]
    report.write_text("\n".join(rows), encoding="utf8")


def main():
    started = time.perf_counter()
    protected_before = source_integrity()
    static_claims()
    artifacts = audit_artifacts()
    smoke = smoke00()
    for name, old in protected_before.items():
        check(f"protected unchanged:{name}", digest(Path(name)) == old)
    result = {"phase": "step1_inventory", "status": "PASS", "models_fit": 0, "oof_auc_recomputed": False,
              "elapsed_seconds": time.perf_counter() - started, "python": sys.executable,
              "packages_available": {k: bool(importlib.util.find_spec(k)) for k in ["numpy", "pandas", "scipy", "sklearn", "lightgbm", "xgboost", "catboost"]},
              "claims": CLAIMS, "checks": CHECKS, "artifacts": artifacts, "smoke": smoke, "protected_before_sha256": protected_before}
    (EVIDENCE / "inventory_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    write_report(result)
    print(json.dumps({"status": "PASS", "checks": len(CHECKS), "source_claims": len(CLAIMS), "models_fit": 0,
                      "smoke_rows": smoke["rows"], "elapsed_seconds": result["elapsed_seconds"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
