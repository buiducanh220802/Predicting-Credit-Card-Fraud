# ===== baseline00 | notebook cell 2 (index 1) =====
from pathlib import Path
import numpy as np
import pandas as pd

# AUTO dùng SMOKE trên máy cá nhân và FULL trong Kaggle Notebook.
MODE = "AUTO"
KAGGLE_INPUT = Path("/kaggle/input")
KAGGLE_WORK = Path("/kaggle/working")
in_kaggle = KAGGLE_INPUT.is_dir() and KAGGLE_WORK.is_dir()
if MODE not in {"AUTO", "SMOKE", "FULL"}:
    raise ValueError("MODE phải là AUTO, SMOKE hoặc FULL.")
full = MODE == "FULL" or (MODE == "AUTO" and in_kaggle)
if full and not in_kaggle:
    raise RuntimeError("Chế độ FULL dành cho Kaggle. Trên máy cá nhân hãy dùng SMOKE.")

# Nếu Kaggle gắn nhiều bộ đầu vào trùng tên, điền đường dẫn chính xác bên dưới.
GM_PATH = None
V51_PATH = None
SAMPLE_PATH = None
# Tùy chọn: CSV 80/20 đã nộp, dùng để đối chiếu chênh lệch số học.
HISTORICAL_BLEND_PATH = None
WEIGHT_GM = 0.80
EXPECTED_TEST_ROWS = 299_984
SMOKE_ROWS = 512
EPS = 1e-10
mode_name = "FULL" if full else "SMOKE"
dest = KAGGLE_WORK if full else Path("outputs/smoke")
print("Mode:", mode_name)

# ===== baseline00 | notebook cell 3 (index 2) =====
def locate(filename, override=None, competition_only=False):
    if override is not None:
        file = Path(override)
        if not file.is_file():
            raise FileNotFoundError(file)
        return file
    if not full:
        return Path("smoke_inputs") / filename
    matches = sorted(KAGGLE_INPUT.rglob(filename))
    if competition_only:
        matches = [p for p in matches if "playground-series-s6e11" in p.parts]
    if len(matches) != 1:
        raise ValueError(f"Cần đúng một {filename}, tìm thấy {matches}. "
                         "Gắn đúng input hoặc điền đường dẫn ở cell cấu hình.")
    return matches[0]


def read_csv(path):
    # Smoke inputs phải là những file đã cắt nhỏ. Giới hạn cả khi người dùng trỏ nhầm.
    frame = pd.read_csv(path, nrows=None if full else SMOKE_ROWS + 1,
                        float_precision="round_trip")
    if list(frame.columns) != ["id", "is_fraud"]:
        raise ValueError(f"{path}: cần đúng hai cột id,is_fraud.")
    if frame.empty or frame.id.isna().any() or not frame.id.is_unique:
        raise ValueError(f"{path}: ID trống hoặc trùng.")
    expected = EXPECTED_TEST_ROWS if full else SMOKE_ROWS
    if len(frame) != expected:
        raise ValueError(f"{path}: có {len(frame)} dòng, cần {expected}.")
    return frame


def align(frame, sample_ids):
    values = frame.set_index("id").is_fraud
    if not values.index.difference(sample_ids).empty or not sample_ids.difference(values.index).empty:
        raise ValueError("Tập ID giữa dự đoán và submission mẫu không khớp.")
    aligned = pd.to_numeric(values.reindex(sample_ids), errors="raise").to_numpy(dtype=float)
    if not (np.isfinite(aligned) & (aligned >= 0) & (aligned <= 1)).all():
        raise ValueError("Xác suất không hữu hạn hoặc ngoài đoạn [0,1].")
    return aligned


sample_path = locate("sample_submission.csv", SAMPLE_PATH, competition_only=True)
gm_path = locate("gm_test.csv", GM_PATH)
v51_path = locate("v51_refit_test.csv", V51_PATH)
sample = read_csv(sample_path)
ids = pd.Index(sample.id)
gm = align(read_csv(gm_path), ids)
v51 = align(read_csv(v51_path), ids)
print(f"{len(ids):,} ID duy nhất. Đã căn hai bản theo thứ tự của submission mẫu.")

# ===== baseline00 | notebook cell 4 (index 3) =====
def logit(p):
    clipped = np.clip(p, EPS, 1.0 - EPS)
    return np.log(clipped) - np.log1p(-clipped)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


blend = sigmoid(WEIGHT_GM * logit(gm) + (1.0 - WEIGHT_GM) * logit(v51))
candidate = WEIGHT_GM * gm + (1.0 - WEIGHT_GM) * v51

if HISTORICAL_BLEND_PATH is not None:
    saved = align(read_csv(Path(HISTORICAL_BLEND_PATH)), ids)
    print("Sai khác tuyệt đối lớn nhất so với file 80/20 đã nộp:", np.max(np.abs(blend-saved)))
    np.testing.assert_allclose(blend, saved, rtol=1e-8, atol=1e-10,
                               err_msg="Kiểm tra đầu vào, thang blend và ngưỡng clip lịch sử.")

# ===== baseline00 | notebook cell 5 (index 4) =====
# Mọi bảng và CSV dùng cùng thứ tự ID như sample_submission.csv.
def top_ids(scores, n):
    # mergesort giữ thứ tự mẫu để phá hòa nhất quán.
    return set(ids.take(np.argsort(-scores, kind="mergesort")[:n]))


top_n = max(1, round(0.01 * len(ids)))
outputs = {
    "baseline_grandmaster": gm,
    "submission": blend,  # Mốc logit 80/20
    "candidate_probability_80_20": candidate,
}
rows = []
for name, values in outputs.items():
    if not (np.isfinite(values) & (values >= 0) & (values <= 1)).all():
        raise ValueError(f"{name}: dự đoán không hợp lệ.")
    rows.append({
        "variant": name,
        "rows": len(values),
        "top_n": top_n,
        "top_n_replacements_vs_logit80": len(top_ids(values, top_n) - top_ids(blend, top_n)),
        "max_abs_change_vs_logit80": np.max(np.abs(values - blend)),
    })

diagnostics = pd.DataFrame(rows)
dest.mkdir(parents=True, exist_ok=True)
prefix = "" if full else "smoke_"
for name, values in outputs.items():
    result = sample.assign(is_fraud=values)
    result.to_csv(dest / f"{prefix}{name}.csv", index=False)
diagnostics.to_csv(dest / f"{prefix}diagnostics.csv", index=False)
print(diagnostics.to_string(index=False))
print("Tệp kết quả:", dest.resolve())

