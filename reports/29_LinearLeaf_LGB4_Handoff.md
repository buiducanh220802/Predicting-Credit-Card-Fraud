# Bàn giao NB29 — Linear-leaf LightGBM4

Notebook: `notebooks/29_Experimental_LinearLeaf_LGB4.ipynb`.
SHA-256: `68b134f63ff4d8db8949508412f40e7e485db7ae335942e50685ff5a3b027d45`.

NB29 kiểm một thay đổi kiến trúc: lá hằng số A so với lá tuyến tính B trong nhánh standalone LGB4. Cả hai dùng D03-TE24 + AtomicV2 (128 cột), cùng scaler fit-only, seed 42 và tham số cây gốc. FULL giữ 1.600 vòng, 4 lá, learning rate 0.05; `linear_lambda=40` cố định ở cả hai arm. Chỉ tham số `linear_tree` khác nhau.

Candidate: `z29 = zNB24 + 0.20 × (zB − zA)`. Năm nhánh còn lại và smoother NB24 giữ nguyên. LGB4 không dùng L1 base_margin. Drift A so cached LGB4 được báo riêng vì chuẩn hóa có thể làm A khác control thô. Không thêm LocalRisk mới, không sửa smoother hoặc quét tham số/weights.

## Kiểm tra local

**Smoke PASS**, runner `notebooks/run_smoke.py`, process mới, exit 0, **2.717 giây**. Dùng 2.048 dòng train (34 fraud), 512 test, CPU, 2 threads, seed 42, hai outer/inner folds và 12 cây.

- **REAL:** D03 cross-fit, AtomicV2, scaler fit-only, LightGBM A/B.
- **PROXY:** các score L1/anchor sáu nhánh trong fixture smoke có sẵn. Không train nền.
- **NOT_RUN:** FULL Outer3 seed 2027, inner5 seed 2026, 1.600 vòng và full refit trên Kaggle; Public/Private NB29. Thời gian và bộ nhớ FULL chưa benchmark.

Đã kiểm native linear coefficients khác 0 của B ở ba scope: 87/63/67; A không có hệ số tuyến tính. Model text lưu rồi nạp lại tái lập logits. Arm A khớp helper LGB4 gốc trong technical test. A/B dùng cùng matrix hash/scaler, chỉ khác `linear_tree`. Kiểm D03 inner-held label isolation với assignment cố định, fit/query ID tách biệt, OOF đủ coverage, công thức paired, bốn CSV đúng schema/ID/order/range, default giữ byte NB24 và ZIP CRC đều đạt. Test sai source/nhãn/ID/archive hoặc thiếu model cha bị chặn trước fit/CSV; backend không có linear coefficients cũng dừng, không proxy.

Các test dùng mảng tổng hợp nhỏ chỉ để kiểm kỹ thuật. Không chọn winner từ smoke. Kiểm readiness ZIP19/24 thật chỉ đọc manifest, không chạy feature/model FULL local. Không có reviewer độc lập mới.

## Chạy trên Kaggle

1. Import notebook NB29.
2. Gắn competition **playground-series-s6e11**, **results_h19.zip** và **results_h24.zip** nguyên bản.
3. Chọn **CPU / Accelerator None**, Internet Off, giữ `MODE='AUTO'`.
4. Cần NumPy, pandas, SciPy, scikit-learn và LightGBM 4.6+. Toàn bộ source cần thiết đã nhúng; không cần XGB/Cat/MLP/EBM. Nếu input trùng tên, chỉ định `DATA_DIR`, `CACHE19_INPUT`, `PARENT24_INPUT`.

Thiếu/sai cache hoặc không xác minh được linear backend thì dừng, không train lại L1. ZIP input chỉ được đọc dữ liệu, không thực thi source từ ZIP.

## File cần mang về

- Default **`submission.csv`** giữ NB24 Public 0.95239 nguyên byte, SHA `aa8c00df509ac0d7cc64886e61bbfc61443899a3e98aa2bd4bd1ec99f5e8d709`.
- Candidate riêng: **`submission_h29_linear_leaf.csv`**.
- Mang về **`/kaggle/working/h29_linear_leaf/results_h29.zip`** trước khi quyết định submit. ZIP có OOF, fold metrics, paired NPZ, scaler, native model A/B, drift, source và environment.

Gate so NB24: pooled ≥15 ppm, macro ≥10 ppm, ≥2 folds dương, worst ≥−25 ppm, delta logloss ≤2e−6, delta AP ≥−1e−4. Không qua thì giữ NB24. Nhãn development đã dùng nhiều lần; chưa có bảo đảm Private. A/B lịch sử và baseline 10 folds giữ riêng. Người dùng tự chạy FULL và submit; không Kaggle API/CLI/browser/push/token, không LLM trong pipeline.

Bằng chứng: `outputs/29_linear_leaf/smoke_verification.json`, `smoke_stdout.txt`, `smoke_stderr.txt`, `smoke_model_checks.csv`, `build_manifest.json`; kết quả smoke trong `outputs/smoke/29_Linear_Leaf/`.
